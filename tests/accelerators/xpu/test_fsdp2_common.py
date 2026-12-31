# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""The oneCCL AVG workaround shared by the XPU engines reaches every FSDP2 module."""

import torch

from verl_hardware_plugin.accelerators.xpu.engines._fsdp2_common import force_sum_reduction_on_all_fsdp_modules


class _FakeFSDP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.forced = False

    def set_force_sum_reduction_for_comms(self, value):
        self.forced = value


def test_reaches_every_fsdp_module_under_every_root():
    part_a = _FakeFSDP()
    part_a.add_module("layer", _FakeFSDP())
    part_a.add_module("plain", torch.nn.Linear(2, 2))
    part_b = torch.nn.Sequential(_FakeFSDP())  # the root itself is not wrapped
    assert force_sum_reduction_on_all_fsdp_modules([part_a, part_b]) == 3
    assert part_a.forced and part_a.layer.forced and part_b[0].forced


def test_model_without_fsdp_is_left_alone():
    assert force_sum_reduction_on_all_fsdp_modules([torch.nn.Linear(2, 2)]) == 0
