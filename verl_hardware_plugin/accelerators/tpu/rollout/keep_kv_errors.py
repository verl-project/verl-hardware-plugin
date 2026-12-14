# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Errors of the ``keep_kv_across_sync`` pause, shared by the rollout server and the tpu-sync driver.

They live in a module without heavy imports so the driver can tell them apart without importing the server.
"""


class KeepKVUnsupportedError(RuntimeError):
    """The rollout cannot pause in vLLM's ``keep`` mode (vLLM older than 0.32, or a verl without the submission
    gate). The sync may fall back to aborting the in-flight requests."""


class SubmissionGateTimeoutError(RuntimeError):
    """An admission did not land in the engine before the gate barrier timed out under
    ``external_kv_cache_invalidation="salt"``. A straggler would run on the new weights under the old salt, so the
    weight update must not proceed."""
