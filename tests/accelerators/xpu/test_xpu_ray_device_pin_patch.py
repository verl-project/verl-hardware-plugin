# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Tests for the plugin-only Ray device pinning patch.

Mock only -- no accelerator, no Ray cluster. These cover what the patch does
*and* why it depends on import order rather than a documented contract: the
patch is only ever installed ahead of ``Worker.__init__`` by accident, and
"late" is not one failure mode but three, of increasing severity --
``_configure_with_store`` still runs in time (warns, still correct), the
fallback target is itself already running (fixed up directly from the frame,
warns), or the fallback was removed entirely (silently wrong, the worst case).
"""

import os

import pytest

from verl.single_controller.base.worker import Worker
from verl_hardware_plugin.accelerators.xpu.patches import ray_device_pin_patch as patch


class _DeviceRecorder:
    """Stand-in for ``torch.xpu``."""

    def __init__(self):
        self.pinned = []
        self.count = 2  # devices torch enumerates after init()

    def init(self):
        pass

    def device_count(self):
        return self.count

    def set_device(self, index):
        if not 0 <= index < self.count:
            # What torch.xpu.set_device() raises for an index it does not have.
            raise RuntimeError(f"The device index is out of range. It must be in [0, {self.count}), but got {index}")
        self.pinned.append(index)


@pytest.fixture
def recorder(monkeypatch):
    rec = _DeviceRecorder()
    monkeypatch.setattr(patch, "_device_module", lambda: rec)
    monkeypatch.setattr(patch, "_xpu_selected", lambda: True)
    monkeypatch.setattr(patch, "_xpu_hardware_present", lambda: True)

    from verl.single_controller.base.worker import Worker

    # Snapshot the real pre-test state before resetting to pristine below, so
    # teardown can restore it exactly. On this CPU-only host, with no XPU and
    # "nvidia" the selected platform, ``import verl`` has *already* installed
    # this patch on core's ``Worker`` -- platform detection constructs
    # ``PlatformXPU()`` to probe it, and ``PlatformXPU.__init__`` is where the
    # patch is applied. Tearing down to ``patch._reset()``'s plain "pristine
    # core" instead of this snapshot would leave ``Worker`` unpatched for
    # every test running later in the same process, including outside this
    # file -- the opposite of what ``import verl`` actually did.
    pre_test_setup = Worker._setup_env_cuda_visible_devices
    pre_test_configure = Worker._configure_with_store
    pre_test_applied = patch._applied
    pre_test_originals = dict(patch._originals)

    patch._reset()
    yield rec
    patch._reset()

    Worker._setup_env_cuda_visible_devices = pre_test_setup
    Worker._configure_with_store = pre_test_configure
    patch._applied = pre_test_applied
    patch._originals.clear()
    patch._originals.update(pre_test_originals)


@pytest.fixture
def ray_actor(monkeypatch):
    """Fake a Ray actor that holds accelerator ids, plus the worker env."""

    # startup_mask: ZE_AFFINITY_MASK when the process was exec'd (None = unset,
    # an OSError instance = /proc/self/environ unreadable).
    # ray_manages_ze: Ray's Intel GPU manager owns "GPU" (dpctl installed), so its ids are card numbers.
    state = {
        "ids": ["1"],
        "initialized": True,
        "runtime_context_calls": 0,
        "startup_mask": None,
        "ray_manages_ze": True,
    }

    class _RuntimeContext:
        def get_accelerator_ids(self):
            return {"GPU": state["ids"]} if state["ids"] else {}

    import ray

    def _get_runtime_context():
        state["runtime_context_calls"] += 1
        return _RuntimeContext()

    monkeypatch.setattr(ray, "is_initialized", lambda: state["initialized"])
    monkeypatch.setattr(ray, "get_runtime_context", _get_runtime_context)
    monkeypatch.setattr("verl.utils.distributed.device.get_resource_name", lambda: "GPU")

    for key, val in {
        "WORLD_SIZE": "2",
        "RANK": "1",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "12355",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)

    # Never read the test runner's own /proc/self/environ.
    def _startup_affinity_mask():
        if isinstance(state["startup_mask"], OSError):
            raise state["startup_mask"]
        return state["startup_mask"]

    monkeypatch.setattr(patch, "_startup_affinity_mask", _startup_affinity_mask)
    monkeypatch.setattr(patch, "_ray_manages_ze_affinity_mask", lambda: state["ray_manages_ze"])
    # Ray's default: it masks the actor itself, so no NOSET variable is set.
    for key in list(os.environ):
        if key.startswith("RAY_EXPERIMENTAL_NOSET_"):
            monkeypatch.delenv(key, raising=False)

    return state


def test_core_alone_leaves_every_rank_on_device_zero(ray_actor, recorder):
    """The bug, with no patch applied: Ray assigned physical device 1 and core
    pins nothing, so this rank uses the process default -- device 0."""
    worker = Worker()

    assert recorder.pinned == []
    assert worker._local_rank == 0


def test_patch_pins_rays_card_when_nothing_is_masked(ray_actor, recorder):
    """No mask at process start: torch sees every card in card order, so the
    card number Ray assigned is also its torch index."""
    patch.apply()

    worker = Worker()

    assert recorder.pinned == [1]
    assert os.environ["LOCAL_RANK"] == "1"
    assert worker._local_rank == 1


def test_cpu_only_actor_is_not_pinned(ray_actor, recorder):
    ray_actor["ids"] = []
    patch.apply()

    worker = Worker()

    assert recorder.pinned == []
    assert worker._local_rank == 0


def test_in_process_worker_never_queries_ray(ray_actor, recorder):
    """``Worker`` is also built outside Ray (``SFTTrainer._build_engine()``
    under torchrun). Querying Ray there would start a local Ray instance."""
    ray_actor["initialized"] = False
    patch.apply()

    Worker()

    assert recorder.pinned == []
    assert ray_actor["runtime_context_calls"] == 0


def test_patch_applied_too_late_falls_back_to_private_store_key(ray_actor, recorder, caplog, monkeypatch):
    """Simulate the ordering this patch is not entitled to assume: the platform
    singleton -- and so ``apply()`` -- is first built by the
    ``get_resource_name()`` call *inside*
    ``Worker._setup_env_cuda_visible_devices``, i.e. after the method the patch
    wants has already started."""
    original_setup = Worker._setup_env_cuda_visible_devices

    def _setup_that_builds_the_platform(self):
        patch.apply()  # stands in for get_resource_name() -> PlatformXPU()
        return original_setup(self)

    # Scoped locally rather than via the shared `monkeypatch` fixture: `recorder`
    # and `ray_actor` both depend on that fixture, so it is set up before them and
    # torn down after them. Reverting through it here would run after `recorder`
    # has already restored the real patched method, clobbering that restore back
    # to pristine and leaking an unpatched Worker into every test that runs later
    # in the same process.
    with monkeypatch.context() as m:
        m.setattr(Worker, "_setup_env_cuda_visible_devices", _setup_that_builds_the_platform)
        with caplog.at_level("WARNING"):
            worker = Worker()

    # Still correct, but only because of the second patch target.
    assert recorder.pinned == [1]
    assert worker._local_rank == 1
    assert any("_configure_with_store" in rec.message for rec in caplog.records)


def test_patch_applied_too_late_without_the_fallback_is_silently_wrong(ray_actor, recorder, monkeypatch):
    """What the late case costs if the fallback is not there: patching the
    method that is already running changes nothing for this worker, and nothing
    reports it. Two ranks share a device; the run dies later, out of memory."""
    monkeypatch.setattr(patch, "_worker_init_running", lambda: False)
    original_setup = Worker._setup_env_cuda_visible_devices

    def _setup_that_builds_the_platform(self):
        patch.apply()
        return original_setup(self)

    # See the comment in test_patch_applied_too_late_falls_back_to_private_store_key:
    # must be scoped locally, not via the shared `monkeypatch` fixture.
    with monkeypatch.context() as m:
        m.setattr(Worker, "_setup_env_cuda_visible_devices", _setup_that_builds_the_platform)
        worker = Worker()

    assert recorder.pinned == []
    assert worker._local_rank == 0


def test_patch_triggered_from_inside_configure_with_store_still_pins_this_worker(
    ray_actor, recorder, caplog, monkeypatch
):
    """Deeper than the fallback above: ``_configure_with_store`` calls
    ``type(self).env_keys()``, which calls ``get_visible_devices_keyword()``,
    which calls ``get_platform()`` -- so the platform singleton, and therefore
    ``apply()``, can be built from *inside* an in-flight ``_configure_with_store``
    call. At that point even the fallback target has already been looked up
    for this call; reinstalling it on the class cannot change what this call
    is already running. This worker must be pinned directly from the frame.

    ``VERL_PLATFORM=intel`` is set explicitly here: that is the one case the
    in-flight fallback can confirm XPU will be selected without recursing
    into detection (see ``test_in_flight_fallback_leaves_unconfirmed_worker_unpinned``
    for the auto-detect case, where it must not guess).
    """
    monkeypatch.setenv("VERL_PLATFORM", "intel")
    original_env_keys = Worker.env_keys.__func__

    def _env_keys_that_builds_the_platform(cls):
        patch.apply()  # stands in for get_visible_devices_keyword() -> PlatformXPU()
        return original_env_keys(cls)

    monkeypatch.setattr(Worker, "env_keys", classmethod(_env_keys_that_builds_the_platform))

    with caplog.at_level("WARNING"):
        worker = Worker()

    assert recorder.pinned == [1]
    assert worker._local_rank == 1


def test_in_flight_fallback_leaves_unconfirmed_worker_unpinned(ray_actor, recorder, monkeypatch, caplog):
    """Mixed-hardware host, no ``VERL_PLATFORM`` override: XPU hardware being
    present does not mean XPU will be the platform auto-detection selects --
    this exact construction could be a losing probe candidate, and there is
    no way to know yet without recursing into the detection still running on
    the stack above this call (see ``_xpu_confirmed_selected_without_detection``).
    The in-flight fallback must leave this worker unpinned rather than guess,
    the same outcome as the undocumented "late, no fallback" case.
    """
    monkeypatch.delenv("VERL_PLATFORM", raising=False)
    original_env_keys = Worker.env_keys.__func__

    def _env_keys_that_builds_the_platform(cls):
        patch.apply()
        return original_env_keys(cls)

    monkeypatch.setattr(Worker, "env_keys", classmethod(_env_keys_that_builds_the_platform))

    with caplog.at_level("WARNING"):
        worker = Worker()

    assert recorder.pinned == []
    assert worker._local_rank == 0
    assert any("cannot confirm" in rec.message for rec in caplog.records)


def test_in_flight_fallback_never_resolves_get_platform(ray_actor, recorder, monkeypatch):
    """Regression test: ``get_platform()`` must never be called from the
    in-flight fallback, neither directly (``_xpu_selected()``) nor via
    ``get_resource_name() -> get_platform().ray_resource_name()``. At that
    point ``PlatformXPU`` is still under construction, so the platform
    singleton either call would resolve is the one currently being built on
    the stack above it -- recursing into that same construction and growing
    the stack without bound until ``RecursionError``, which verl's own
    detection loop can swallow via a bare ``except Exception``, silently
    selecting the wrong platform instead of pinning this worker.
    """

    def _must_not_be_called(*args, **kwargs):
        raise AssertionError("in-flight fallback must not resolve get_platform()")

    monkeypatch.setattr(patch, "_xpu_selected", _must_not_be_called)
    monkeypatch.setattr("verl.utils.distributed.device.get_resource_name", _must_not_be_called)
    monkeypatch.setenv("VERL_PLATFORM", "intel")

    original_env_keys = Worker.env_keys.__func__

    def _env_keys_that_builds_the_platform(cls):
        patch.apply()
        return original_env_keys(cls)

    monkeypatch.setattr(Worker, "env_keys", classmethod(_env_keys_that_builds_the_platform))

    worker = Worker()

    assert recorder.pinned == [1]
    assert worker._local_rank == 1


def test_import_verl_already_installs_the_patch_on_any_host(tmp_path):
    """Both halves of what makes this a demonstration, in one subprocess.

    1. ``import verl`` alone -- no worker, no Ray -- already replaces core's
       ``Worker._setup_env_cuda_visible_devices`` with this module's function
       once XPU is selected, because platform detection constructs
       ``PlatformXPU()`` to probe or select it.
    2. That is also the only reason the patch is ever in time: it has to be
       installed before the first ``Worker`` is built, and nothing in core
       promises that the platform singleton exists by then.

    ``VERL_PLATFORM=intel`` is set rather than left to auto-detection.
    ``_detect_platform_name()`` walks the other registered platforms first
    and returns the first one whose ``is_platform_available()`` reports
    ``True``; on a host with a real NVIDIA/NPU/AMD device recognized earlier
    in that order, detection would return there and ``PlatformXPU`` would
    never be constructed in this run at all -- not a bug in the patch, just
    an outcome this test doesn't control for free. (An attempt to force that
    by monkeypatching every other platform's ``is_platform_available`` after
    ``import verl`` does not work either: ``import verl`` itself already
    resolves and caches the platform singleton as a side effect -- this
    plugin's own ``register_all_engines()`` pulls in a core engine module
    that calls ``get_device_name()`` -- before any of our own code in this
    script gets to run. There is no point after ``import verl`` returns
    where the decision is still open to influence.) Forcing the env var
    is the only input checked *before* any of that resolution happens, so
    it is the one lever this test can actually pull deterministically.
    """
    import subprocess
    import sys

    script = (
        "import verl\n"
        "from verl.single_controller.base.worker import Worker\n"
        "from verl.plugin.platform import get_platform\n"
        "print(get_platform().device_name, Worker._setup_env_cuda_visible_devices.__module__)\n"
    )
    # Entry-point discovery stays whatever the parent suite's fixtures set
    # for themselves; VERL_PLATFORM is forced so platform selection does not
    # depend on what hardware this test happens to run on.
    env = {k: v for k, v in os.environ.items() if k != "VERL_USE_EXTERNAL_PLUGINS"}
    env["VERL_PLATFORM"] = "intel"

    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.split()

    device_name, patched_from = out
    assert device_name == "xpu"
    assert patched_from == "verl_hardware_plugin.accelerators.xpu.patches.ray_device_pin_patch"


def test_apply_is_idempotent(ray_actor, recorder):
    patch.apply()
    patch.apply()

    Worker()

    assert recorder.pinned == [1]


# Ray's accelerator id is a card number from ZE_AFFINITY_MASK; set_device()
# takes a position among the devices torch enumerated. Ray narrows the worker's
# mask to its card only after the process started, and torch-xpu keeps the
# devices of the mask at start, so the index is the card's position there --
# or 0 in Ray's one-card mask, if torch ever honours it.
@pytest.mark.parametrize(
    "startup_mask, ray_mask, count, card, expected",
    [
        (None, "3", 8, "3", 3),  # nothing masked at start: every card visible
        ("0,1", "1", 2, "1", 1),  # mask starting at 0: card number == index
        ("2,3", "2", 2, "2", 0),
        ("2,3", "3", 2, "3", 1),  # used to call set_device(3): out of range
        ("1", "1", 1, "1", 0),  # used to call set_device(1): out of range
        ("4,6", "6", 2, "6", 1),  # not contiguous
        ("2,3", "3", 1, "3", 0),  # torch honours Ray's mask: one device
        ("3,1", "3", 2, "3", 1),  # Level Zero lists cards in card order, not mask order
        ("3,1", "1", 2, "1", 0),
        ("2,0,3", "2", 3, "2", 1),
        ("3,2,1,0", "3", 4, "3", 3),
    ],
)
def test_patch_pins_the_cards_position_in_the_mask_torch_enumerated(
    ray_actor, recorder, monkeypatch, startup_mask, ray_mask, count, card, expected
):
    ray_actor["startup_mask"] = startup_mask
    ray_actor["ids"] = [card]
    monkeypatch.setenv("ZE_AFFINITY_MASK", ray_mask)
    recorder.count = count
    patch.apply()

    worker = Worker()

    assert recorder.pinned == [expected]
    assert os.environ["LOCAL_RANK"] == str(expected)
    assert worker._local_rank == expected


def test_two_ranks_on_cards_2_and_3_get_different_devices(ray_actor, recorder, monkeypatch):
    """The regression that mapping in Ray's current mask would cause: card 2 in
    ["2"] and card 3 in ["3"] are both 0, so every rank lands on one card."""
    ray_actor["startup_mask"] = "2,3"
    patch.apply()

    for card in ("2", "3"):
        ray_actor["ids"] = [card]
        monkeypatch.setenv("ZE_AFFINITY_MASK", card)
        Worker()

    assert recorder.pinned == [0, 1]


def test_card_outside_every_mask_raises_instead_of_pinning_a_wrong_device(ray_actor, recorder, monkeypatch):
    ray_actor["startup_mask"] = "2,3"
    ray_actor["ids"] = ["5"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "5")

    patch.apply()

    with pytest.raises(RuntimeError, match="card 5"):
        Worker()
    assert recorder.pinned == []


def test_late_fallback_maps_the_card_too(ray_actor, recorder, monkeypatch):
    """Same conversion on the ``_configure_with_store`` fallback path."""
    ray_actor["startup_mask"] = "2,3"
    ray_actor["ids"] = ["3"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "3")
    original_setup = Worker._setup_env_cuda_visible_devices

    def _setup_that_builds_the_platform(self):
        patch.apply()
        return original_setup(self)

    with monkeypatch.context() as m:
        m.setattr(Worker, "_setup_env_cuda_visible_devices", _setup_that_builds_the_platform)
        worker = Worker()

    assert recorder.pinned == [1]
    assert worker._local_rank == 1


def test_in_flight_fallback_maps_the_card_too(ray_actor, recorder, monkeypatch):
    """Same conversion on the in-flight ``_configure_with_store`` path."""
    monkeypatch.setenv("VERL_PLATFORM", "intel")
    ray_actor["startup_mask"] = "2,3"
    ray_actor["ids"] = ["3"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "3")
    original_env_keys = Worker.env_keys.__func__

    def _env_keys_that_builds_the_platform(cls):
        patch.apply()
        return original_env_keys(cls)

    monkeypatch.setattr(Worker, "env_keys", classmethod(_env_keys_that_builds_the_platform))

    worker = Worker()

    assert recorder.pinned == [1]
    assert worker._local_rank == 1


def test_startup_affinity_mask_reads_the_exec_environment(tmp_path):
    """``_startup_affinity_mask()`` returns the mask the process was started
    with, not a later ``os.environ`` change (what Ray does in a worker)."""
    import subprocess
    import sys

    script = (
        "import os\n"
        "from verl_hardware_plugin.accelerators.xpu.patches import ray_device_pin_patch as p\n"
        "os.environ['ZE_AFFINITY_MASK'] = '1'\n"
        "print(p._startup_affinity_mask())\n"
    )
    # Card 0 exists on every XPU host. A startup mask naming only absent cards (e.g. "2,3" on a 2-card host)
    # leaves no visible device, and on some setups the child then segfaults in the import chain before the
    # code under test runs, so keep the mask to a card that is always there.
    env = dict(os.environ, ZE_AFFINITY_MASK="0")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)

    assert out.stdout.split()[-1] == "0"


def test_without_rays_intel_manager_the_id_is_already_the_index(ray_actor, recorder, monkeypatch):
    """No dpctl: Ray's "GPU" is NVIDIA-managed, it leaves ZE_AFFINITY_MASK at the
    startup value and hands out positions 0..n-1, which must not be looked up as
    card numbers (card 0 is not in "2,3")."""
    ray_actor["ray_manages_ze"] = False
    ray_actor["startup_mask"] = "2,3"
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,3")
    patch.apply()

    for position in ("0", "1"):
        ray_actor["ids"] = [position]
        Worker()

    assert recorder.pinned == [0, 1]


def test_without_rays_intel_manager_an_out_of_range_id_raises(ray_actor, recorder, monkeypatch):
    """Ray told about more GPUs than torch sees: position 2 of 2 devices must
    not be looked up as card 2 in "2,3" (index 0, already rank 0's device)."""
    ray_actor["ray_manages_ze"] = False
    ray_actor["startup_mask"] = "2,3"
    ray_actor["ids"] = ["2"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2,3")
    patch.apply()

    with pytest.raises(RuntimeError, match="GPU 2"):
        Worker()
    assert recorder.pinned == []


def test_unreadable_startup_mask_is_not_taken_as_unset(ray_actor, recorder, monkeypatch):
    """Started under "1,3", Ray narrowed to "1", torch sees 2 devices: if the
    startup mask cannot be read, card 1 must not fall back to index 1 (card 3)."""
    ray_actor["startup_mask"] = OSError("no /proc")
    ray_actor["ids"] = ["1"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1")
    patch.apply()

    with pytest.raises(RuntimeError, match="unreadable"):
        Worker()
    assert recorder.pinned == []


def test_unreadable_startup_mask_still_maps_through_the_current_mask(ray_actor, recorder, monkeypatch):
    """NOSET case: Ray left the mask alone, so the current one is what torch enumerated."""
    ray_actor["startup_mask"] = OSError("no /proc")
    ray_actor["ids"] = ["3"]
    monkeypatch.setenv("ZE_AFFINITY_MASK", "1,3")
    patch.apply()

    Worker()

    assert recorder.pinned == [1]


def test_startup_affinity_mask_raises_when_environ_is_unreadable(monkeypatch):
    import builtins

    real_open = builtins.open

    def _open(path, *args, **kwargs):
        if path == "/proc/self/environ":
            raise PermissionError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _open)

    with pytest.raises(OSError):
        patch._startup_affinity_mask()


@pytest.mark.parametrize("env_var, expected", [("ZE_AFFINITY_MASK", True), ("CUDA_VISIBLE_DEVICES", False)])
def test_ray_manages_ze_affinity_mask_asks_rays_gpu_manager(monkeypatch, env_var, expected):
    import ray._private.accelerators as accelerators

    class _Manager:
        @staticmethod
        def get_visible_accelerator_ids_env_var():
            return env_var

    monkeypatch.setattr(accelerators, "get_accelerator_manager_for_resource", lambda name: _Manager)

    assert patch._ray_manages_ze_affinity_mask() is expected
