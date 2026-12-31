# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""GPU trainer with dedicated TPU (and optionally GPU) vLLM samplers: ``hetero_sync`` and ``hetero_async``.

* ``trainer.py``: ``PPOTrainerHeteroSync`` (``hetero_sync``) and ``PPOTrainerHeteroAsync`` (``hetero_async``).
* ``server_manager.py``: ``HeteroLLMServerManager`` over the TPU and GPU replicas (``hetero.tpu`` / ``hetero.gpu``).
* ``rollout.py``: ``HeteroTPUvLLMReplica`` (TPU replica built by a CUDA driver) and ``GPUSamplerReplica``.
* ``worker_extensions.py``: GPU sampler weight install for ``ray-plasma-store``.
"""
