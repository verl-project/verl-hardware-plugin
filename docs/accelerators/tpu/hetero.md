# GPU Trainer with TPU (and GPU) Samplers

`trainer.v1.trainer_mode=hetero_sync` runs on-policy PPO / GRPO with a GPU (CUDA, FSDP2) trainer and dedicated
rollout samplers on TPU, optionally next to GPU samplers. Every step the samplers generate, the trainer updates, and a
blocking weight sync installs the new weights on every sampler. The code is in
`verl_hardware_plugin/accelerators/tpu/hetero/`, plus the CUDA trainer side of `tpu-sync` in
`weight_sync/gpu_trainer.py`.

| Samplers | Weight sync (`actor_rollout_ref.rollout.checkpoint_engine.backend`) |
|---|---|
| TPU only | `tpu-sync` (peer to peer, recommended) or `ray-plasma-store` |
| TPU + GPU | `ray-plasma-store` (GPU samplers have no `tpu-sync` receive path yet; `tpu-sync` is rejected) |

## Cluster layout

One Ray cluster spans three kinds of nodes:

| Node | Runs | Ray resources |
|---|---|---|
| Head (a CPU VM is enough) | The driver (`TaskRunner`), the `tpu-sync` controller, the agent loop and reward workers, TransferQueue | CPUs (e.g. `--num-cpus=16 --num-gpus=0`) |
| GPU nodes | The trainer's FSDP2 workers and any GPU samplers | GPUs, CPUs |
| TPU nodes | The TPU vLLM samplers (vllm-torchtpu) | `TPU` (detected by Ray); join with `--num-cpus=0` |

The driver sits on the head as in the TPU recipes, but runs verl's CUDA platform (`VERL_PLATFORM=nvidia`), because the
trainer workers it creates are CUDA workers. verl sizes every placement group and worker environment from the driver's
platform, so the TPU samplers are `HeteroTPUvLLMReplica`s (`hetero/rollout.py`): the plugin's `TPUvLLMReplica` with only
its placement redone, as one `{"TPU": 1}` bundle per rank (`STRICT_PACK` on one TPU host) and the TPU platform's
environment (`VERL_PLATFORM=tpu`, `PJRT_DEVICE=TPU`, `LIBTPU_INIT_ARGS`) on its actors. Its actors ask for no CPU, so
TPU nodes can join with `--num-cpus=0`, which keeps the driver's CPU-only actors on the head. Such a replica spans one
TPU host (its tensor parallel size is at most the chips of one host).

## Delta weight sync (`ray-plasma-store`)

For large models or slower links (e.g. mixed TPU + GPU samplers over `ray-plasma-store`), opt-in delta weight sync
transmits sparse and/or int8-quantized weight deltas and accumulates them in-place on the samplers' live weights, with
error feedback on the trainer, periodic full-weight resyncs, and optional L2 norm drift checks:

```bash
++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.ray-plasma-store.delta_sync=True \
++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.ray-plasma-store.delta_mode=sparse_int8 \
++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.ray-plasma-store.delta_full_sync_interval=20 \
++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.ray-plasma-store.delta_verify_interval=10
```

Supported `delta_mode` values: `sparse_bf16` (lossless when `delta_threshold=0`), `sparse_int8` (default), and `int8`.
If a sampler misses a step (`base_mismatch`) or exceeds `delta_max_drift_tol`, the driver automatically falls back to
a full resync.

## Node setup

- **Every node**: verl and this plugin, the same model at the same absolute path, and network reach to every other
  node (Ray ports, the `tpu-sync` controller port on the head, and the trainer's and samplers' `tpu-sync` data ports).
- **TPU nodes**: the TPU image of the [installation guide](./install_guidance.md) (`torch_tpu`, `libtpu`, `tpu-sync`,
  vLLM + vllm-torchtpu).
- **Head and GPU nodes**: CUDA vLLM and torch, plus `tpu_sync` and `torch_tpu` importable (the controller runs in the
  driver; the trainer workers register with it). `libtpu` must **not** be importable as a Python package there, or
  vLLM selects its TPU platform; point `TPU_LIBRARY_PATH` at a `libtpu.so` instead (`torch_tpu` needs it on import).

## Start the cluster

```bash
# Head (CPU VM)
TPU_LIBRARY_PATH=/path/to/libtpu.so ray start --head --port=6379 --num-cpus=16 --num-gpus=0 --dashboard-host=0.0.0.0

# Each GPU node
TPU_LIBRARY_PATH=/path/to/libtpu.so ray start --address=<head-ip>:6379 --num-gpus=<n>

# Each TPU node (inside the TPU image)
ray start --address=<head-ip>:6379 --num-cpus=0
```

`ray status` should list the GPUs of the GPU nodes and the `TPU` chips of the TPU nodes.

## Run

Recipes for Qwen3-0.6B GRPO on GSM8K (`scripts/accelerators/tpu/`; the header of each has its `ray job submit` line):

| Recipe | Samplers | Weight sync |
|---|---|---|
| `run_qwen3_0p6b_gsm8k_gpu_trainer_tpu_sampler.sh` | 2 TPU replicas | `tpu-sync` |
| `run_qwen3_0p6b_gsm8k_gpu_trainer_tpu_gpu_samplers.sh` | 1 TPU + 1 GPU replica (`TPU_REPLICAS=0 GPU_REPLICAS=2`: GPU-only baseline) | `ray-plasma-store` |

In general, submit from the head, with the plugin enabled and the CUDA platform:

```bash
ray job submit --working-dir . --runtime-env-json '{
  "py_modules": ["/path/to/verl_hardware_plugin"],
  "env_vars": {"VERL_USE_EXTERNAL_MODULES": "verl_hardware_plugin", "VERL_PLATFORM": "nvidia",
               "VERL_TPU_SYNC_GPU_LOCAL_SHARDS": "1"}}' -- \
  python3 -m verl.trainer.main_ppo \
    trainer.v1.trainer_mode=hetero_sync \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.checkpoint_engine.backend=tpu-sync \
    +hetero.tpu.num_replicas=1 \
    +hetero.tpu.tensor_parallel_size=1 \
    +hetero.gpu.num_replicas=0 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    ...  # model, data and algorithm options as for any GRPO run
```

- `hetero.tpu.*` / `hetero.gpu.*` (`num_replicas`, `tensor_parallel_size`, `gpu_memory_utilization`) size each
  sampler kind; each gets a copy of `actor_rollout_ref.rollout` resized to its tensor parallelism. GPU samplers use
  GPUs of the GPU nodes that the trainer does not use.
- `VERL_TPU_SYNC_GPU_LOCAL_SHARDS=1` makes the FSDP2 engine register each GPU rank's local `Shard(0)` blocks with
  `tpu-sync` instead of full tensors. It is required for CUDA trainers over `tpu-sync`.
- `tpu-sync` options go under `actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.tpu-sync`, as in
  [Weight Sync](./weight_sync.md) (e.g. `verify_parity=all` checks the first sync bit-exactly and the later ones by
  norm).
- With TransferQueue enabled, `+transfer_queue.backend.SimpleStorage.required_node_resource=<resource>` pins its
  storage to a node that advertises `<resource>` (e.g. a custom resource of the head).

## Limitations

- The CUDA trainer stages its weights through the pinned host buffers of a host-only `tpu-sync` synchronizer, and the
  rollout hosts retile the row-major bytes for TPU. Both go away once `tpu-sync` supports CUDA natively.
- One `tpu-sync` endpoint per GPU rank: transfers between distant regions are slow; they need several connections per
  peer.
- MoE GPU trainers need the expert-stack wire format in the GPU weight export.
- Mixed TPU + GPU samplers over `tpu-sync` need a GPU receive path.

## See also

- [vLLM Rollout](./rollout.md)
- [Weight Sync](./weight_sync.md)
