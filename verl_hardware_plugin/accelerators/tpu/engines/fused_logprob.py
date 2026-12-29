# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Per-token LM-head log-probs on TPU without materializing the ``[T, V]`` logits."""

import importlib
import inspect
from typing import Any, Optional

import torch
import torch.nn.functional as F


def _loss_module() -> Any:
    """torchtitan's TPU loss-kernel module (it imports tokamax, working around tokamax#240)."""
    return importlib.import_module("torchtitan.experiments.tpu.kernels.linear_softmax_cross_entropy_loss")


def require_tokamax() -> None:
    """Raises a ``RuntimeError`` if torchtitan's TPU loss kernels, tokamax or torch_tpu's Pallas bridge is missing."""
    try:
        _loss_module()
        importlib.import_module("torch_tpu._internal.pallas.pallas")
    except Exception as e:  # ImportError, or a jax / tokamax version mismatch at import time
        raise RuntimeError(
            f"the fused LM-head log-prob needs torchtitan's TPU kernels, tokamax and torch_tpu's Pallas bridge: {e!r}"
        ) from e


def fused_linear_logprobs_tpu(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    weight_t: torch.Tensor,
    *,
    temperature: float = 1.0,
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    fwd_block_sizes: Optional[tuple[int, int, int]] = None,
) -> torch.Tensor:
    """Per-token ``log_softmax(hidden_states @ weight_t / temperature)[labels]`` in FP32, shape ``(T,)``.

    ``hidden_states`` ``(..., H)`` and ``labels`` ``(...)`` are flattened to ``T`` tokens; ``weight_t`` is the
    ``(H, V)`` transposed LM-head weight (BF16), passed as is. ``T`` is zero-padded to whole ``b_block_size`` row
    blocks for the kernel; padded rows get no gradient. ``fwd_block_sizes`` gives the forward ``(b, h, v)`` tiles
    when they differ from the backward ones (default: the same); it needs a torchtitan whose
    ``linear_softmax_cross_entropy_loss`` takes ``fwd_block_sizes`` (google-pytorch/torchtitan#283).
    """
    loss_fn = _loss_module().linear_softmax_cross_entropy_loss
    fwd_kwargs: dict[str, Any] = {}
    if fwd_block_sizes is not None:
        if "fwd_block_sizes" not in inspect.signature(loss_fn).parameters:
            raise RuntimeError(
                "engine_kwargs.tpu.lce_fwd_block_sizes needs a torchtitan whose linear_softmax_cross_entropy_loss "
                "takes fwd_block_sizes (google-pytorch/torchtitan#283)"
            )
        fwd_kwargs["fwd_block_sizes"] = tuple(int(b) for b in fwd_block_sizes)
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    if temperature != 1.0:
        x = x * (1.0 / float(temperature))  # logits / t == (x / t) @ W
    x, labels = x.to(weight_t.dtype), labels.reshape(-1).to(torch.int32)
    num_tokens, pad = x.shape[0], -x.shape[0] % b_block_size
    if pad:
        x, labels = F.pad(x, (0, 0, 0, pad)), F.pad(labels, (0, pad))
    # Single-buffered H>=2048 Mosaic backward fits TPU7x 64 MiB VMEM in bf16 (~51.9 MiB vs ~69.9 MiB in fp32).
    if h_block_size >= 2048 and weight_t.dtype == torch.float32:
        x_in, w_in = x.to(torch.bfloat16), weight_t.to(torch.bfloat16)
    else:
        x_in, w_in = x, weight_t
    loss = loss_fn(
        x_in.contiguous(),
        labels.contiguous(),
        w_in,
        reduction="none",
        implementation="mosaic_tpu",
        b_block_size=b_block_size,
        h_block_size=h_block_size,
        v_block_size=v_block_size,
        **fwd_kwargs,
    )
    return -loss[:num_tokens]
