# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Pin each Ray-launched XPU worker to the device Ray assigned it.

``Worker._setup_env_cuda_visible_devices()`` only calls ``set_device()`` when
a ``RAY_EXPERIMENTAL_NOSET_*_VISIBLE_DEVICES`` var is set. By default verl
relies on Ray's per-actor visibility mask. Ray narrows the worker's
``ZE_AFFINITY_MASK`` to its card only after the process has started, and
torch-xpu keeps the devices of the mask the process started with: an actor
started under ``2,3`` and assigned card 3 sees two devices (``xpu:0`` =
card 2, ``xpu:1`` = card 3), not one. Without a ``set_device()`` every rank
lands on ``xpu:0``. The collision does not raise; it surfaces later as OOM or
as collectives silently sharing a device.

Ray's accelerator id is a physical card number (an entry of the mask), while
``set_device()`` takes a position among the devices torch enumerated. The two
are equal only when the visible cards are ``0..n-1``; ``_torch_device_index()``
converts one into the other, for the mask torch actually enumerated (the one
at process start today, Ray's per-worker mask if torch-xpu ever honours it).
Level Zero enumerates the selected cards in card order, not in mask order
(under ``3,1``, ``xpu:0`` is card 1), so the position is taken in the sorted
mask. Ray hands out card numbers only when its Intel GPU manager owns the
``GPU`` resource (it needs ``dpctl``); otherwise ``GPU`` is NVIDIA-managed,
Ray leaves ``ZE_AFFINITY_MASK`` alone and its ids are already positions.

Patches ``Worker`` from the plugin side; the core-side alternative is
``PlatformBase.ray_device_index()`` (verl-project/verl#8145).

Which target ``apply()`` patches depends on timing relative to
``Worker.__init__``:

- Before it (the usual case: ``PlatformXPU.__init__`` runs during
  ``import verl``, ahead of any ``Worker``): wraps
  ``Worker._setup_env_cuda_visible_devices``.
- From inside ``Worker.__init__``, after that method already ran: wraps
  ``Worker._configure_with_store`` instead, writing ``store["_local_rank"]``
  directly.
- From inside an in-flight ``_configure_with_store`` call (its own
  ``env_keys()`` can trigger platform construction): neither wrap can still
  take effect for this worker, so it is patched directly from the call
  frame. The platform singleton is itself under construction on the stack
  above at this point, so this path can't call anything that resolves it
  (``_xpu_selected()``, ``get_resource_name()``) without recursing; it
  checks ``torch.xpu`` directly and only pins when ``VERL_PLATFORM=intel``
  is set, leaving the worker unpinned otherwise rather than guess on a
  mixed-hardware host.

Both core targets are private API. ``_reset()`` is for tests only.
"""

import logging
import os
import sys
import threading
from collections.abc import Callable
from types import FrameType
from typing import Optional

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_applied = False
_apply_lock = threading.Lock()

# Saved so _reset() can restore them. apply() can run from a platform
# detection probe on a host where XPU is not the selected platform, so
# "installed" and "active" are tracked separately via _xpu_selected().
_originals: dict[str, Callable] = {}


def _xpu_selected() -> bool:
    """Whether XPU is the platform verl selected for this process."""
    from verl.plugin.platform import get_platform

    try:
        return get_platform().device_name == "xpu"
    except Exception:  # pragma: no cover - platform not resolvable yet
        return False


def _device_module():
    import torch

    return torch.xpu


def _split_mask(mask: Optional[str]) -> list[str]:
    return [entry.strip() for entry in (mask or "").split(",") if entry.strip()]


def _startup_affinity_mask() -> Optional[str]:
    """``ZE_AFFINITY_MASK`` as it was when this process was exec'd, before Ray
    rewrote ``os.environ`` for the worker. None if it was unset; raises
    ``OSError`` if ``/proc/self/environ`` cannot be read, since an unknown
    startup mask must not be mistaken for an absent one."""
    with open("/proc/self/environ", "rb") as f:
        for entry in f.read().split(b"\0"):
            if entry.startswith(b"ZE_AFFINITY_MASK="):
                return entry.split(b"=", 1)[1].decode()
    return None


def _ray_manages_ze_affinity_mask() -> bool:
    """Whether Ray's ``GPU`` resource is owned by its Intel GPU manager, i.e.
    Ray's accelerator ids are ``ZE_AFFINITY_MASK`` entries. Without ``dpctl``
    Ray's Intel manager detects no device and ``GPU`` falls to the NVIDIA one,
    which sets ``CUDA_VISIBLE_DEVICES`` and hands out positions ``0..n-1``."""
    try:
        from ray._private.accelerators import get_accelerator_manager_for_resource

        manager = get_accelerator_manager_for_resource("GPU")
        return manager.get_visible_accelerator_ids_env_var() == "ZE_AFFINITY_MASK"
    except Exception:  # pragma: no cover - private Ray API moved
        return True


def _torch_device_index(physical: int) -> int:
    """Torch device index of the card Ray assigned (``physical``, an entry of
    ``ZE_AFFINITY_MASK``).

    Torch numbers the devices of the mask it enumerated from 0, so the index is
    the card's position in that mask. Which mask that is cannot be read from
    torch, so it is the one whose length equals ``device_count()``: Ray's
    current per-worker mask (if torch honours it) or the mask at process
    start (what torch-xpu does today). With no mask, every card is visible
    and the index is the card number. Raises if the card cannot be mapped,
    instead of pinning a wrong or out-of-range device.
    """
    device = _device_module()
    # Before initialization device_count() follows the current mask, not the
    # devices torch will use.
    device.init()
    count = device.device_count()
    if not _ray_manages_ze_affinity_mask():
        # Ray's id is a position among the devices torch sees, never a card
        # number: one past the end is a misconfiguration (Ray told about more
        # GPUs than torch enumerates), not a card to look up in the mask.
        if 0 <= physical < count:
            return physical
        raise RuntimeError(
            f"[verl_hardware_plugin] Ray assigned GPU {physical}, but this process sees {count} XPU device(s); "
            "Ray's GPU resource is not managed by its Intel GPU manager, so the id is a device position "
            "and must be below the device count."
        )
    current = os.environ.get("ZE_AFFINITY_MASK")
    masks = [_split_mask(current)]
    try:
        startup: Optional[str] = _startup_affinity_mask()
        startup_known = True
    except OSError:
        startup, startup_known = None, False
    if startup_known:
        masks.append(_split_mask(startup))
    for mask in masks:
        if len(mask) == count and str(physical) in mask:
            # Level Zero enumerates the selected cards in card order, not in mask order.
            if all(entry.isdigit() for entry in mask):
                mask = sorted(mask, key=int)
            return mask.index(str(physical))
    # Nothing masked at start: torch sees every card, in card order. (Ray's
    # per-worker mask may still be set; torch did not apply it.) Only when
    # the startup mask is known to be absent, not merely unreadable.
    if startup_known and not _split_mask(startup) and 0 <= physical < count:
        return physical
    startup_desc = repr(startup) if startup_known else "unreadable"
    raise RuntimeError(
        f"[verl_hardware_plugin] Ray assigned XPU card {physical}, but this process sees {count} device(s) "
        f"and neither ZE_AFFINITY_MASK={current!r} (current) nor {startup_desc} (at process start) "
        "lists that many cards including it, so the card's torch device index is unknown."
    )


def _xpu_hardware_present() -> bool:
    """Direct ``torch.xpu`` check for the in-flight fallback, which cannot
    call ``_xpu_selected()`` (would recurse into platform construction)."""
    try:
        import torch

        return hasattr(torch, "xpu") and torch.xpu.is_available()
    except Exception:  # pragma: no cover - torch not importable
        return False


def _xpu_confirmed_selected_without_detection() -> bool:
    """Whether ``VERL_PLATFORM=intel`` is set -- the one selection outcome
    core resolves with a plain env read, before any platform is probed or
    constructed. False does not mean XPU loses, only that the in-flight
    fallback can't tell without recursing into the detection still running
    above it on the stack, and so leaves the worker unpinned rather than
    guess on a mixed-hardware host."""
    return os.environ.get("VERL_PLATFORM", "").strip().lower() == "intel"


def _ray_physical_index():
    """Physical device index Ray assigned to this actor, or None.

    None covers in-process ``Worker`` construction with no Ray (e.g.
    ``SFTTrainer._build_engine()`` under torchrun), CPU-only actors, and any
    unexpected error talking to Ray -- failing open (unpinned) rather than
    raising out of ``Worker.__init__``, consistent with every other gating
    helper in this module.
    """
    try:
        import ray

        if not ray.is_initialized():
            return None

        try:
            from verl.utils.distributed.device import get_resource_name
        except ImportError:  # verl v0.10.0 and older: verl/utils/device.py
            from verl.utils.device import get_resource_name

        accelerator_ids = ray.get_runtime_context().get_accelerator_ids().get(get_resource_name())
        if not accelerator_ids:
            return None
        return int(accelerator_ids[0])
    except Exception:
        logger.warning("[verl_hardware_plugin] Could not read Ray's accelerator assignment", exc_info=True)
        return None


def _ray_physical_index_no_platform_lookup():
    """Same as ``_ray_physical_index()``, for the in-flight fallback: reads
    Ray's accelerator ids under the literal ``"GPU"`` key instead of calling
    ``get_resource_name()`` (= ``get_platform().ray_resource_name()``,
    recursive here). Not a guess -- ``PlatformXPU.ray_resource_name()`` is
    hardcoded to ``"GPU"``."""
    try:
        import ray

        if not ray.is_initialized():
            return None

        accelerator_ids = ray.get_runtime_context().get_accelerator_ids().get("GPU")
        if not accelerator_ids:
            return None
        return int(accelerator_ids[0])
    except Exception:
        logger.warning("[verl_hardware_plugin] Could not read Ray's accelerator assignment", exc_info=True)
        return None


def _worker_init_running() -> bool:
    """Whether a ``Worker.__init__`` frame is already on the call stack."""
    from verl.single_controller.base.worker import Worker

    target = Worker.__init__.__code__
    frame: Optional[FrameType] = sys._getframe(1)
    while frame is not None:
        if frame.f_code is target:
            return True
        frame = frame.f_back
    return False


def _configure_with_store_frame() -> Optional[FrameType]:
    """The in-flight ``Worker._configure_with_store`` frame, if any -- its
    ``env_keys() -> get_platform()`` can trigger platform construction mid-call,
    too late for reinstalling the method on the class to affect this call."""
    from verl.single_controller.base.worker import Worker

    target = Worker._configure_with_store.__code__
    frame: Optional[FrameType] = sys._getframe(1)
    while frame is not None:
        if frame.f_code is target:
            return frame
        frame = frame.f_back
    return None


def _pin_in_flight_configure_call(frame: FrameType) -> None:
    """Fix up a ``_configure_with_store`` call that is already running.

    Mutates ``store`` before the caller's dict comprehension reads
    ``store["_local_rank"]``, since ``env_keys()`` -- the only thing that can
    have triggered this -- runs before that comprehension's body does.
    """
    if not _xpu_confirmed_selected_without_detection():
        logger.warning(
            "[verl_hardware_plugin] apply() triggered from inside an in-flight "
            "Worker._configure_with_store call, with no VERL_PLATFORM override: cannot confirm "
            "XPU will be selected without recursing into the auto-detection still running on the "
            "stack above this call. Leaving this worker unpinned; later workers in this process "
            "use the class-level patch installed below."
        )
        return
    if not _xpu_hardware_present():
        logger.warning(
            "[verl_hardware_plugin] apply() triggered from inside an in-flight "
            "Worker._configure_with_store call, with VERL_PLATFORM=intel set, but torch.xpu is not "
            "available on this host. Leaving this worker unpinned; later workers in this process "
            "use the class-level patch installed below."
        )
        return
    store = frame.f_locals.get("store")
    if store is None:
        return
    card = _ray_physical_index_no_platform_lookup()
    if card is None:
        return
    index = _torch_device_index(card)
    store["_local_rank"] = index
    _device_module().set_device(index)
    logger.warning(
        "[verl_hardware_plugin] Pinned xpu:%d (card %d) in-flight: apply() was triggered from inside an "
        "already-running Worker._configure_with_store call (via env_keys() -> get_platform()), after "
        "_setup_env_cuda_visible_devices had already run without pinning. Patched this call's store "
        "directly; later workers in this process use the class-level patch installed below.",
        index,
        card,
    )


def apply() -> None:
    global _applied

    # Guards the check-then-act below: two threads racing into apply() before
    # either sets _applied could otherwise both read the same "original" and
    # both install a wrapper, double-wrapping Worker._configure_with_store /
    # _setup_env_cuda_visible_devices and corrupting _originals for _reset().
    with _apply_lock:
        if _applied:
            return

        from verl.single_controller.base.worker import Worker

        configure_frame = _configure_with_store_frame()
        if configure_frame is not None:
            _pin_in_flight_configure_call(configure_frame)

        late = _worker_init_running()

        if not late:
            original_setup = Worker._setup_env_cuda_visible_devices

            def _patched_setup(self):
                original_setup(self)
                if not _xpu_selected():
                    return
                card = _ray_physical_index()
                if card is None:
                    return
                index = _torch_device_index(card)
                os.environ["LOCAL_RANK"] = str(index)
                _device_module().set_device(index)
                logger.info(
                    "[verl_hardware_plugin] Pinned xpu:%d (card %d) from Ray's accelerator assignment", index, card
                )

            Worker._setup_env_cuda_visible_devices = _patched_setup
            _originals["_setup_env_cuda_visible_devices"] = original_setup
        else:
            # Preferred target already ran for this instance. Fix up at the
            # next core entry point in the same __init__: _configure_with_store
            # re-exports store["_local_rank"] to the LOCAL_RANK env var.
            original_configure = Worker._configure_with_store

            def _patched_configure(self, store: dict):
                if _xpu_selected():
                    card = _ray_physical_index()
                    if card is not None:
                        index = _torch_device_index(card)
                        store["_local_rank"] = index
                        _device_module().set_device(index)
                        logger.info(
                            "[verl_hardware_plugin] Late-pinned xpu:%d (card %d) from Ray's accelerator assignment "
                            "(patch was installed after _setup_env_cuda_visible_devices had run)",
                            index,
                            card,
                        )
                return original_configure(self, store=store)

            Worker._configure_with_store = _patched_configure
            _originals["_configure_with_store"] = original_configure
            logger.warning(
                "[verl_hardware_plugin] Ray device pinning patched at _configure_with_store: this plugin was "
                "loaded after Worker.__init__ had already started, so the preferred patch target had already "
                "run. Device pinning now depends on core's private store keys."
            )

        _applied = True


def _reset() -> None:
    """Restore the patched methods. Test-only; a real run never un-patches."""
    global _applied

    from verl.single_controller.base.worker import Worker

    for name, original in _originals.items():
        setattr(Worker, name, original)
    _originals.clear()
    _applied = False
