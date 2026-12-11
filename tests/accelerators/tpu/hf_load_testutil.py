# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Test helpers for the HF range reader: a fake GCS server and a multi-process (gloo) torchtitan-style HF load."""

from __future__ import annotations

import json
import os
import socket
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import torch

TOKEN_PATH = "/computeMetadata/v1/instance/service-accounts/default/token"


class FakeGcsServer:
    """Serves the files under ``root`` as ``gs://<bucket>/<object>`` over the GCS XML API, plus a metadata token server.

    ``GET /<bucket>/<object>`` honors ``Range: bytes=a-b`` (206 + ``Content-Range``), ``x-goog-if-generation-match``
    and requires ``Authorization: Bearer <issued, not revoked token>``. ``injector(n, object, first, last)`` can return
    an HTTP status to answer with, ``"truncate"`` (send half the body, then drop the connection) or ``None``.
    """

    def __init__(self, root: str, bucket: str):
        self.root = root
        self.bucket = bucket
        self.lock = threading.Lock()
        self.object_requests: list[tuple[str, int, int, int]] = []  # (object, first, last, status)
        self.token_requests = 0
        self.gets = 0  # object GETs, whatever the answer
        self.object_connections: set[int] = set()
        self.issued: set[str] = set()
        self.revoked: set[str] = set()
        self.connections = 0
        self.injector: Callable[[int, str, int, int], Any] | None = None
        self.deny: set[str] = set()  # objects answered with 403
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                with server.lock:
                    server.connections += 1

            def log_message(self, *args):
                pass

            def _send(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):  # noqa: N802
                url = urllib.parse.urlsplit(self.path)
                if url.path == TOKEN_PATH:
                    if self.headers.get("Metadata-Flavor") != "Google":
                        return self._send(403, b"missing Metadata-Flavor")
                    with server.lock:
                        server.token_requests += 1
                        token = f"tok{server.token_requests}"
                        server.issued.add(token)
                    body = json.dumps({"access_token": token, "expires_in": 3600, "token_type": "Bearer"}).encode()
                    return self._send(200, body, {"Content-Type": "application/json"})
                parts = url.path.lstrip("/").split("/", 1)
                if len(parts) != 2 or parts[0] != server.bucket:
                    return self._send(404, b"no such bucket")
                name = urllib.parse.unquote(parts[1])
                with server.lock:
                    server.gets += 1
                    server.object_connections.add(id(self))
                auth = self.headers.get("Authorization", "")
                token = auth[len("Bearer ") :] if auth.startswith("Bearer ") else None
                with server.lock:
                    authorized = token in server.issued and token not in server.revoked
                if not authorized:
                    return self._send(401, b"<Error><Code>AuthenticationRequired</Code></Error>")
                if name in server.deny:
                    return self._send(403, b"<Error><Code>AccessDenied</Code></Error>")
                path = os.path.join(server.root, name)
                if not os.path.isfile(path):
                    return self._send(404, b"<Error><Code>NoSuchKey</Code></Error>")
                size = os.path.getsize(path)
                generation = str(int(os.stat(path).st_mtime_ns))
                want_gen = self.headers.get("x-goog-if-generation-match")
                if want_gen is not None and want_gen != generation:
                    return self._send(412, b"<Error><Code>PreconditionFailed</Code></Error>")
                rng = self.headers.get("Range", "")
                if not rng.startswith("bytes="):
                    first, last = 0, size - 1
                else:
                    a, _, b = rng[len("bytes=") :].partition("-")
                    first, last = int(a), min(int(b), size - 1)
                    if first >= size or first > last:
                        return self._send(416, b"<Error><Code>InvalidRange</Code></Error>")
                with server.lock:
                    n = len(server.object_requests)
                    server.object_requests.append((name, first, last, 0))
                action = server.injector(n, name, first, last) if server.injector else None
                if isinstance(action, int):
                    with server.lock:
                        server.object_requests[n] = (name, first, last, action)
                    return self._send(action, b"<Error><Code>Injected</Code></Error>")
                with open(path, "rb") as f:
                    f.seek(first)
                    body = f.read(last - first + 1)
                with server.lock:
                    server.object_requests[n] = (name, first, last, 206)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("x-goog-generation", generation)
                self.end_headers()
                if action == "truncate":
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    @property
    def token_url(self) -> str:
        return f"{self.endpoint}{TOKEN_PATH}"

    def served_bytes(self) -> int:
        with self.lock:
            return sum(last - first + 1 for _, first, last, status in self.object_requests if status == 206)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


# ----------------------------------------------------------------------------------------------------------------------
# A small Qwen3.5-like model for multi-process loads: same fusions as torchtitan's Qwen35StateDictAdapter.

E, F, D, VOCAB = 8, 4, 32, 10  # experts, expert hidden, model dim, vocab (does not divide the 4 ranks)
KD, VD = 8, 16  # GatedDeltaNet key / value dims
Q_ROWS, KV_ROWS = 32, 8  # fused QKV rows of q and of k / v
P = "model.layers.0."
# canonical (checkpoint) expert name -> kernel-native name (torchtitan tpu/components/grouped_experts.py)
NATIVE = {"w1_EFD": "w1_EDF", "w3_EFD": "w3_EDF", "w2_EDF": "w2_EFD"}


def ground_truth() -> dict[str, torch.Tensor]:
    """torchtitan-name -> full tensor (what the model must hold after the load)."""
    g = torch.Generator().manual_seed(1234)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    return {
        "tok_embeddings.weight": rnd(VOCAB, D),
        "norm.weight": rnd(D),
        "layers.0.attn.wqkv.weight": rnd(Q_ROWS + 2 * KV_ROWS, D),
        "layers.0.attn.in_proj_q.weight": rnd(KD, D),
        "layers.0.attn.in_proj_k.weight": rnd(KD, D),
        "layers.0.attn.in_proj_v.weight": rnd(VD, D),
        "layers.0.attn.conv_q.weight": rnd(KD, 1, 4),
        "layers.0.attn.conv_k.weight": rnd(KD, 1, 4),
        "layers.0.attn.conv_v.weight": rnd(VD, 1, 4),
        "layers.0.moe.router.gate.weight": rnd(2, D),
        "layers.0.moe.routed_experts.inner_experts.w1_EFD": rnd(E, F, D),
        "layers.0.moe.routed_experts.inner_experts.w3_EFD": rnd(E, F, D),
        "layers.0.moe.routed_experts.inner_experts.w2_EDF": rnd(E, D, F),
    }


def hf_checkpoint(truth: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """HF file name -> {HF name: tensor}, as Qwen3.5 stores it (fused gate_up_proj / in_proj_qkv / conv1d)."""
    t = truth
    wqkv = t["layers.0.attn.wqkv.weight"]
    pre = "layers.0.attn."
    exp = "layers.0.moe.routed_experts.inner_experts."
    return {
        "model-00001-of-00003.safetensors": {
            "model.embed_tokens.weight": t["tok_embeddings.weight"],
            P + "self_attn.q_proj.weight": wqkv[:Q_ROWS].clone(),
            P + "self_attn.k_proj.weight": wqkv[Q_ROWS : Q_ROWS + KV_ROWS].clone(),
            P + "self_attn.v_proj.weight": wqkv[Q_ROWS + KV_ROWS :].clone(),
        },
        "model-00002-of-00003.safetensors": {
            P + "linear_attn.in_proj_qkv.weight": torch.cat(
                [t[pre + "in_proj_q.weight"], t[pre + "in_proj_k.weight"], t[pre + "in_proj_v.weight"]]
            ),
            P + "linear_attn.conv1d.weight": torch.cat(
                [t[pre + "conv_q.weight"], t[pre + "conv_k.weight"], t[pre + "conv_v.weight"]]
            ),
            P + "mlp.gate.weight": t["layers.0.moe.router.gate.weight"],
            "model.norm.weight": t["norm.weight"],
        },
        "model-00003-of-00003.safetensors": {
            P + "mlp.experts.gate_up_proj": torch.cat([t[exp + "w1_EFD"], t[exp + "w3_EFD"]], dim=-2),
            P + "mlp.experts.down_proj": t[exp + "w2_EDF"],
        },
    }


def write_hf_checkpoint(directory: str, truth: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file

    weight_map = {}
    for file_name, tensors in hf_checkpoint(truth).items():
        save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(directory, file_name))
        weight_map.update(dict.fromkeys(tensors, file_name))
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


class ToyQwen35Adapter:
    """The conversions of torchtitan's ``Qwen35StateDictAdapter`` (text-only) for the keys of ``ground_truth``."""

    RENAMES = {
        "tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "layers.0.attn.wq.weight": P + "self_attn.q_proj.weight",
        "layers.0.attn.wk.weight": P + "self_attn.k_proj.weight",
        "layers.0.attn.wv.weight": P + "self_attn.v_proj.weight",
        "layers.0.moe.router.gate.weight": P + "mlp.gate.weight",
        "layers.0.moe.routed_experts.inner_experts.w2_EDF": P + "mlp.experts.down_proj",
    }

    def to_hf(self, state_dict):
        out = {self.RENAMES[k]: v for k, v in state_dict.items() if k in self.RENAMES}
        exp = "layers.0.moe.routed_experts.inner_experts."
        if exp + "w1_EFD" in state_dict:
            out[P + "mlp.experts.gate_up_proj"] = torch.cat(
                [state_dict[exp + "w1_EFD"], state_dict[exp + "w3_EFD"]], -2
            )
        a = "layers.0.attn."
        if all(a + f"in_proj_{x}.weight" in state_dict for x in "qkv"):
            out[P + "linear_attn.in_proj_qkv.weight"] = torch.cat(
                [state_dict[a + f"in_proj_{x}.weight"] for x in "qkv"]
            )
        if all(a + f"conv_{x}.weight" in state_dict for x in "qkv"):
            out[P + "linear_attn.conv1d.weight"] = torch.cat([state_dict[a + f"conv_{x}.weight"] for x in "qkv"])
        return out

    def from_hf(self, hf_state_dict):
        inverse = {v: k for k, v in self.RENAMES.items()}
        out = {inverse[k]: v for k, v in hf_state_dict.items() if k in inverse}
        exp = "layers.0.moe.routed_experts.inner_experts."
        if P + "mlp.experts.gate_up_proj" in hf_state_dict:
            out[exp + "w1_EFD"], out[exp + "w3_EFD"] = hf_state_dict[P + "mlp.experts.gate_up_proj"].chunk(2, dim=-2)
        if P + "linear_attn.in_proj_qkv.weight" in hf_state_dict:
            q, k, v = hf_state_dict[P + "linear_attn.in_proj_qkv.weight"].split([KD, KD, VD], dim=0)
            out.update({"layers.0.attn.in_proj_q.weight": q, "layers.0.attn.in_proj_k.weight": k})
            out["layers.0.attn.in_proj_v.weight"] = v
        if P + "linear_attn.conv1d.weight" in hf_state_dict:
            q, k, v = hf_state_dict[P + "linear_attn.conv1d.weight"].split([KD, KD, VD], dim=0)
            out.update({"layers.0.attn.conv_q.weight": q, "layers.0.attn.conv_k.weight": k})
            out["layers.0.attn.conv_v.weight"] = v
        return out

    def get_hf_storage_reader(self, path, from_quantized=False):
        from torch.distributed.checkpoint import HuggingFaceStorageReader

        return HuggingFaceStorageReader(path)


class FakeModel:
    """torchtitan ``ModelWrapper`` stand-in: DTensor params; ``wqkv`` saved / loaded like ``FusedQKVLinear``.

    Expert params stored under a native name (``NATIVE``) are exposed transposed in the canonical layout, like
    ``TpuGroupedExperts._canonical_weights_on_save`` / ``_native_weights_on_load``.
    """

    def __init__(self, params: dict[str, Any]):
        self.params = params

    def canonical_full(self, key: str) -> torch.Tensor:
        for canonical, native in NATIVE.items():
            if key.endswith(canonical) and key[: -len(canonical)] + native in self.params:
                return self.params[key[: -len(canonical)] + native].full_tensor().transpose(-2, -1)
        return self.params[key].full_tensor()

    def state_dict(self) -> dict[str, Any]:
        from torch.distributed.tensor import Replicate

        sd = {}
        for key, p in self.params.items():
            native = next((c for c, n in NATIVE.items() if key.endswith(n)), None)
            if native is not None:  # _canonical_weights_on_save
                sd[key[: -len(NATIVE[native])] + native] = p.transpose(-2, -1).contiguous()
            elif key.endswith("wqkv.weight"):  # FusedQKVLinear._split_qkv_on_save: gather to Replicate, then split
                rep = p.redistribute(p.device_mesh, [Replicate()] * p.device_mesh.ndim)
                pre = key[: -len("wqkv.weight")]
                sd[pre + "wq.weight"] = rep[:Q_ROWS].contiguous()
                sd[pre + "wk.weight"] = rep[Q_ROWS : Q_ROWS + KV_ROWS].contiguous()
                sd[pre + "wv.weight"] = rep[Q_ROWS + KV_ROWS :].contiguous()
            else:
                sd[key] = p.detach()
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # strict=False, like ModelWrapper
        state_dict = dict(state_dict)
        with torch.no_grad():
            for key, p in self.params.items():
                pre = key[: -len("wqkv.weight")]
                if key.endswith("wqkv.weight") and all(pre + f"w{x}.weight" in state_dict for x in "qkv"):
                    # FusedQKVLinear._merge_qkv_on_load
                    state_dict[key] = torch.cat([state_dict.pop(pre + f"w{x}.weight") for x in "qkv"], dim=0)
                for canonical, native in NATIVE.items():  # _native_weights_on_load
                    ckey = key[: -len(native)] + canonical
                    if key.endswith(native) and ckey in state_dict:
                        state_dict[key] = state_dict.pop(ckey).transpose(-2, -1).contiguous()
                if key in state_dict:
                    p.copy_(state_dict[key])


class FakeCheckpointer:
    """The HF branch of torchtitan's DCP ``CheckpointManager._load_checkpoint``, verbatim."""

    def __init__(self, model: FakeModel, sd_adapter: Any):
        self.states = {"model": model}
        self.sd_adapter = sd_adapter

    def _load_checkpoint(self, states, checkpoint_id, *, from_hf, from_quantized):
        import torch.distributed.checkpoint as dcp

        state_dict = dict(states["model"].state_dict())
        if from_hf:
            hf_state_dict = self.sd_adapter.to_hf(state_dict)
            hf_storage_reader = self.sd_adapter.get_hf_storage_reader(checkpoint_id, from_quantized)
            dcp.load(hf_state_dict, storage_reader=hf_storage_reader)
            state_dict = self.sd_adapter.from_hf(hf_state_dict)
            states["model"].load_state_dict(state_dict)
        else:
            dcp.load(state_dict, checkpoint_id=checkpoint_id)

    def load(self, checkpoint_id: str) -> None:
        self._load_checkpoint(self.states, checkpoint_id, from_hf=True, from_quantized=False)


def build_params(world: int, native_experts: bool = False) -> dict[str, Any]:
    """Zero DTensor params with the placements SimpleFSDP gives the 2.4T model (scaled down to ``world`` ranks).

    ``native_experts`` stores the experts like torchtitan's TPU grouped experts with the kernel-native layout:
    transposed (``w1/w3`` ``[E, D, F]``, ``w2`` ``[E, F, D]``) and efsdp-sharded on native dim 1, i.e. HF dim 2.
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    dense = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
    sparse = init_device_mesh("cpu", (world // 2, 2), mesh_dim_names=("efsdp", "ep"))
    placements = {
        "tok_embeddings.weight": (dense, (Shard(1),)),  # vocab does not divide the ranks: hidden dim
        "norm.weight": (dense, (Shard(0),)),
        "layers.0.attn.wqkv.weight": (dense, (Shard(0),)),
        "layers.0.attn.in_proj_q.weight": (dense, (Shard(0),)),
        "layers.0.attn.in_proj_k.weight": (dense, (Shard(0),)),
        "layers.0.attn.in_proj_v.weight": (dense, (Shard(0),)),
        "layers.0.attn.conv_q.weight": (dense, (Shard(0),)),
        "layers.0.attn.conv_k.weight": (dense, (Shard(0),)),
        "layers.0.attn.conv_v.weight": (dense, (Shard(0),)),
        "layers.0.moe.router.gate.weight": (dense, (Replicate(),)),  # fewer rows than ranks: replicated
        "layers.0.moe.routed_experts.inner_experts.w1_EFD": (sparse, (Shard(1), Shard(0))),
        "layers.0.moe.routed_experts.inner_experts.w3_EFD": (sparse, (Shard(1), Shard(0))),
        "layers.0.moe.routed_experts.inner_experts.w2_EDF": (sparse, (Shard(1), Shard(0))),
    }
    params = {k: distribute_tensor(torch.zeros_like(v), *placements[k]) for k, v in ground_truth().items()}
    if native_experts:
        for canonical, native in NATIVE.items():
            key = "layers.0.moe.routed_experts.inner_experts." + canonical
            shape = params.pop(key).shape
            native_shape = (shape[0], shape[2], shape[1])
            params[key[: -len(canonical)] + native] = distribute_tensor(
                torch.zeros(native_shape, dtype=torch.bfloat16), sparse, (Shard(1), Shard(0))
            )
    return params


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def flaky_injector(errors=(503, 429, "truncate", 500, 502)) -> Callable[[int, str, int, int], Any]:
    """Fails the first attempt of every other distinct range request (rotating ``errors``); retries succeed."""
    lock = threading.Lock()
    attempts: dict[tuple[str, int, int], int] = {}
    order: dict[tuple[str, int, int], int] = {}

    def injector(n: int, obj: str, first: int, last: int) -> Any:
        key = (obj, first, last)
        with lock:
            index = order.setdefault(key, len(order))
            attempt = attempts.get(key, 0)
            attempts[key] = attempt + 1
        if attempt == 0 and index % 2 == 0:
            return errors[(index // 2) % len(errors)]
        return None

    return injector


_PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_ADAPTER_IMPORTS = (
    "from torchtitan.protocols.state_dict_adapter import StateDictAdapter",
    "from .model import Qwen35Model",
)


def real_qwen35_adapter() -> Any:
    """An instance of torchtitan's real ``Qwen35StateDictAdapter`` (text-only, sized like ``ground_truth``), or None.

    Uses the installed torchtitan if it imports, else execs ``state_dict_adapter.py`` from the torchtitan source tree
    next to this repo (or ``$TORCHTITAN_SRC``) with its two torchtitan imports stubbed (no ``sys.modules`` changes).
    """
    from types import SimpleNamespace

    from torch.distributed.checkpoint import HuggingFaceStorageReader

    cls = None
    try:
        from torchtitan.models.qwen3_5.state_dict_adapter import Qwen35StateDictAdapter as cls  # noqa: N813
    except Exception:  # noqa: BLE001
        src = os.environ.get("TORCHTITAN_SRC") or os.path.join(_PLUGIN_ROOT, "..", "torchtitan")
        path = os.path.join(src, "torchtitan", "models", "qwen3_5", "state_dict_adapter.py")
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            source = f.read()
        if not all(line in source for line in _ADAPTER_IMPORTS):
            return None
        for line in _ADAPTER_IMPORTS:
            source = source.replace(line, "")

        class StateDictAdapter:  # the bits of torchtitan.protocols.state_dict_adapter.StateDictAdapter it uses
            def __init__(self, model_config, hf_assets_path):
                self.model_config = model_config
                self.hf_assets_path = hf_assets_path
                self.fqn_to_index_mapping = None

            def get_hf_storage_reader(self, path, from_quantized=False):
                return HuggingFaceStorageReader(path)

        namespace = {
            "StateDictAdapter": StateDictAdapter,
            "Qwen35Model": SimpleNamespace(Config=object),
            "__name__": "qwen35_state_dict_adapter_from_source",
        }
        exec(compile(source, path, "exec"), namespace)  # noqa: S102
        cls = namespace["Qwen35StateDictAdapter"]
    delta_net = SimpleNamespace(in_proj_q=SimpleNamespace(out_features=KD), in_proj_v=SimpleNamespace(out_features=VD))
    config = SimpleNamespace(vision_encoder=None, layers=[SimpleNamespace(delta_net=delta_net)])
    return cls(config, None)


def mp_load_worker(rank: int, world: int, port: int, ckpt_dir: str, env: dict[str, str], results: Any) -> None:
    """One rank of a gloo world: build the params, load the HF checkpoint through the fast loader, check the shards."""
    os.environ.update(env)
    import torch.distributed as dist

    from verl_hardware_plugin.accelerators.tpu.engines import hf_range_reader

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        params = build_params(world, native_experts=env.get("HF_TEST_NATIVE_EXPERTS") == "1")
        adapter = real_qwen35_adapter() if env.get("HF_TEST_ADAPTER") == "real" else ToyQwen35Adapter()
        model = FakeModel(params)
        checkpointer = FakeCheckpointer(model, adapter)
        hf_range_reader.install_fast_hf_load(checkpointer, threads=2)
        checkpointer.load(ckpt_dir)
        mismatches = [k for k, v in ground_truth().items() if not torch.equal(model.canonical_full(k), v)]
        stats = hf_range_reader._LAST_READ_STATS
        leftover = [n for n in ("to_hf", "from_hf") if n in vars(checkpointer.sd_adapter)]
        results.put((rank, mismatches, stats, leftover))
    except Exception as e:  # noqa: BLE001
        import traceback

        results.put((rank, ["EXCEPTION " + "".join(traceback.format_exception(e))], None, []))
    finally:
        dist.destroy_process_group()


def run_mp_load(ckpt_dir: str, env: dict[str, str], world: int = 4, timeout: float = 240.0) -> list[tuple]:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    results = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target=mp_load_worker, args=(r, world, port, ckpt_dir, env, results), daemon=True)
        for r in range(world)
    ]
    for p in procs:
        p.start()
    out = [results.get(timeout=timeout) for _ in procs]
    for p in procs:
        p.join(timeout=30)
    return sorted(out, key=lambda r: r[0])
