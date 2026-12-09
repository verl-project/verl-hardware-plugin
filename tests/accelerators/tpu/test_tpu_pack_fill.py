# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the static-bin micro-batch fill log (``[tpu_pack]``, ``log_micro_batch_fill``)."""

from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict
from tensordict.tensorclass import NonTensorData

from verl.utils.tensor import tensordict_utils as tu
from verl_hardware_plugin.accelerators.tpu.engines.tpu_utils import log_micro_batch_fill


def _nested_batch(lengths: list[int]) -> TensorDict:
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()])
    tokens = torch.arange(int(offsets[-1]), dtype=torch.int64)
    return TensorDict(
        {"input_ids": torch.nested.nested_tensor_from_jagged(tokens, offsets)},
        batch_size=[len(lengths)],
    )


def test_log_micro_batch_fill_local_tokens(capsys):
    fill = log_micro_batch_fill(
        _nested_batch([100, 50, 30]), num_micro_batches=2, static_len=128, dp_group=None, tag="t"
    )
    assert fill == pytest.approx(180 / 256)
    out = capsys.readouterr().out
    assert out.startswith("[tpu_pack] t ")
    assert "micro_batches/rank=2" in out and "real_tokens=180" in out and "fill=0.703" in out


def test_log_micro_batch_fill_uses_global_token_num():
    data = _nested_batch([100, 50, 30])
    # As the actor worker stores it (engine_workers.train_mini_batch): NonTensorData of all DP ranks' lengths.
    tu.assign_non_tensor(data, global_token_num=NonTensorData([100, 50, 30, 200]))
    assert log_micro_batch_fill(data, 2, 128, None) == pytest.approx(380 / 256)


def test_log_micro_batch_fill_skips_without_row_length(capsys):
    assert log_micro_batch_fill(_nested_batch([10, 20]), 1, 0, None) is None
    assert capsys.readouterr().out == ""
