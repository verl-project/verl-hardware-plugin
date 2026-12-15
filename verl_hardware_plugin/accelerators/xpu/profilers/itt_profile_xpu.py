# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Intel VTune (ITT) profiling backend for verl.

Three pieces, wired up separately:

- The tracing markers below are returned by ``PlatformXPU.profiler_markers()``,
  which verl core asks for when it resolves its own marker functions.
- :class:`VtuneProfiler` serves ``profiler.tool: vtune``, registered by
  ``profilers/register_vtune.py``.
- :func:`collection_resume` / :func:`collection_pause` back
  ``PlatformXPU.profiler_start()`` / ``profiler_stop()``: ITT collection control,
  the VTune counterpart of ``cudaProfilerStart``/``cudaProfilerStop``. With the
  collector launched as ``vtune ... -start-paused``, only the profiled steps are
  recorded, as with Nsight's ``capture-range=cudaProfilerApi``.
"""

import functools
import inspect
import logging
import os
from contextlib import contextmanager
from typing import Callable, Optional

import torch.profiler.itt as _itt

from verl.plugin.platform import get_platform
from verl.utils.profiler.config import NsightToolConfig
from verl.utils.profiler.profile import DistProfiler, ProfilerConfig

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# torch's ITT bindings (torch.profiler.itt) expose ranges and marks only, not
# __itt_resume/__itt_pause, so collection control goes through Intel's `ittapi`
# package. Resolved lazily and cached; False means "not installed, warned once".
_ittapi = None


def _collection_control():
    global _ittapi
    if _ittapi is None:
        try:
            import ittapi

            _ittapi = ittapi
        except ImportError:
            _ittapi = False
            logger.warning(
                "[verl_hardware_plugin] `ittapi` is not installed, so profiler start/stop cannot "
                "resume/pause a VTune collection: a collection launched with -start-paused records "
                "nothing, and one launched without it records the whole run. pip install ittapi"
            )
    return _ittapi or None


def collection_resume() -> None:
    """Resume a paused VTune collection. A no-op when no collector is attached."""
    ittapi = _collection_control()
    if ittapi is not None:
        ittapi.resume()


def collection_pause() -> None:
    """Pause a running VTune collection. A no-op when no collector is attached."""
    ittapi = _collection_control()
    if ittapi is not None:
        ittapi.pause()


def mark_start_range(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> int:
    """Push an ITT range onto the stack. Returns the stack depth (used as range_id).

    color/domain/category are accepted for API compatibility but ignored — ITT does not
    support them.
    """
    return _itt.range_push(message or "")


def mark_end_range(range_id: int) -> None:
    """Pop the innermost ITT range. range_id is accepted for API compatibility.

    Unlike NVTX, which returns an opaque handle that can be ended in any order,
    ITT's push/pop is a thread-local LIFO stack: `range_pop()` always closes the
    most recent `range_push()` on this thread and `range_id` cannot steer it.
    That is safe for every verl-core call site today, because they all enter and
    leave the range in strict nesting -- either `with marked_timer(...)` or the
    `@mark_annotate` decorator, both synchronous. A future caller that holds a
    range open across a yield, or ends ranges out of order, would mis-nest here.
    """
    _itt.range_pop()


def mark_annotate(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> Callable:
    """Decorate a function to wrap its execution in an ITT range."""

    def decorator(func):
        profile_message = message or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _itt.range_push(profile_message)
            try:
                return func(*args, **kwargs)
            finally:
                _itt.range_pop()

        return wrapper

    return decorator


@contextmanager
def marked_timer(
    name: str,
    timing_raw: dict[str, float],
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
):
    """Context manager for timing with ITT ranges (Intel VTune).

    Measures execution time, accumulates into timing_raw, and emits an ITT range
    visible in VTune when the process runs under a collector.
    """
    mark_range = mark_start_range(message=name)
    from verl.utils.profiler.performance import _timer

    yield from _timer(name, timing_raw)
    mark_end_range(mark_range)


class VtuneProfiler(DistProfiler):
    """Intel VTune profiler. Installed in a worker to control ITT ranges and collection.

    VTune attaches as an external collector and observes the ITT ranges emitted by
    mark_start_range/mark_end_range. ``PlatformXPU.profiler_start``/``profiler_stop``
    resume and pause that collection, so the shape matches Nsight's: launch the
    collector paused, and only the window between start and stop is recorded.

    ``tool_config.discrete`` follows Nsight's meaning: False keeps the collection
    resumed for the whole profiled step (start..stop), True resumes it only around
    each annotated task. verl core has no ``tool_config.vtune`` schema entry, so a
    missing tool_config is not an error here.
    """

    def __init__(self, rank: int, config: Optional[ProfilerConfig], tool_config: Optional[NsightToolConfig], **kwargs):
        if not config:
            config = ProfilerConfig(ranks=[])
        # verl core has no `tool_config.vtune` schema entry, so `tool_config.get("vtune")`
        # resolves to None and DistProfiler then substitutes the whole tool_config mapping
        # (verl/utils/profiler/profile.py: `if tool_config is None: tool_config = config.tool_config`).
        # That mapping is truthy but has no `discrete`, so read it defensively — the same way
        # core itself does, defaulting to False (one window per profiled step).
        self.discrete: bool = getattr(tool_config, "discrete", False)

    def start(self, **kwargs):
        if not self.discrete:
            get_platform().profiler_start()

    def stop(self):
        if not self.discrete:
            get_platform().profiler_stop()

    def step(self):
        return

    def annotate(
        self,
        message: Optional[str] = None,
        color: Optional[str] = None,
        domain: Optional[str] = None,
        category: Optional[str] = None,
        **kwargs_outer,
    ) -> Callable:
        def decorator(func):
            profile_name = message or func.__name__

            def enter():
                if self.discrete:
                    get_platform().profiler_start()
                return mark_start_range(message=profile_name)

            def leave(mark_range):
                # Close the range and pause even if the stage raises: in discrete mode
                # stop() is a no-op, so nothing else would pause the collection.
                mark_end_range(mark_range)
                if self.discrete:
                    get_platform().profiler_stop()

            if inspect.iscoroutinefunction(func):
                # Async stages (e.g. update_weights): keep the range open, and the
                # collection resumed, until the coroutine has finished, not just been created.
                @functools.wraps(func)
                async def wrapper(*args, **kwargs_inner):
                    mark_range = enter()
                    try:
                        return await func(*args, **kwargs_inner)
                    finally:
                        leave(mark_range)

            else:

                @functools.wraps(func)
                def wrapper(*args, **kwargs_inner):
                    mark_range = enter()
                    try:
                        return func(*args, **kwargs_inner)
                    finally:
                        leave(mark_range)

            return wrapper

        return decorator
