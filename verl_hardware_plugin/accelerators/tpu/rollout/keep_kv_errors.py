# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Errors and light helpers of the ``keep_kv_across_sync`` pause, shared by the rollout server and the tpu-sync driver.

They live in a module without heavy imports so the driver can tell them apart without importing the server.
"""


class KeepKVUnsupportedError(RuntimeError):
    """The rollout cannot pause in vLLM's ``keep`` mode (vLLM older than 0.32, or a verl without the submission
    gate). The sync may fall back to aborting the in-flight requests."""


class SubmissionGateTimeoutError(RuntimeError):
    """An admission did not land in the engine before the gate barrier timed out while prefix-cache salting is active
    (``prefix_cache_salt.enable=True`` or ``external_kv_cache_invalidation="salt"``). A straggler would run on the new
    weights under the old salt, so the weight update must not proceed."""


def prefix_cache_salting_enabled(config: object) -> bool:
    """Whether rollout requests carry a weight-version ``cache_salt``.

    Delegates to ``verl.workers.rollout.replica.prefix_cache_salting_enabled`` when available (covering both
    ``rollout.prefix_cache_salt.enable=True`` and ``external_kv_cache_invalidation="salt"``). On an older verl
    without the predicate, falls back fail-closed to ``external_kv_cache_invalidation == "salt"`` only, because
    older verl does not salt requests for ``prefix_cache_salt.enable``.
    """
    try:
        from verl.workers.rollout.replica import prefix_cache_salting_enabled as verl_prefix_cache_salting_enabled

        return bool(verl_prefix_cache_salting_enabled(config))
    except ImportError:
        return getattr(config, "external_kv_cache_invalidation", "reset") == "salt"
