# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""RL performance explorer: one self-contained HTML page for one or more ``VERL_TPU_TIMELINE=1`` TPU job logs.

Where ``make_report`` draws one run's raw timeline, the explorer answers "where does a step go and how do two runs
differ" with five views (in the spirit of trellis' ``rl-perf-explorer``):

1. **Runs**: per-run summary tiles and a per-step table (step time, exposed rollout wait ``gen``, ``update_actor``,
   ``old_log_prob`` / ``ref``, ``update_weights`` and its ``sync.*`` phases, other; trainer rank-0 chip use; rollout
   generating / paused / idle time; tokens and tok/s; rollout-correction metrics), with means and medians over a step
   range.
2. **Timeline**: zoomable Gantt of the trainer loop, the weight sync phases, trainer rank work and, per rollout
   replica, the number of in-flight requests (heat strip), requests parked at the admit gate, drain / paused windows,
   idle (bubble) time and weight-version changes.
3. **Samplers**: per replica requests, prompt / generated tokens, TTFT and decode tok/s quantiles, gate queueing,
   concurrency, and the tail requests that end each step's rollout.
4. **Compare**: two runs side by side, every delta B minus A (summary and per step).
5. **What-if**: first-order step time / throughput if a phase were scaled (e.g. no exposed rollout wait).

Every number is tagged **M** (measured: printed by verl or the plugin) or **D** (derived by this tool), and its
tooltip names the source. The input is the plain job log: ``VERL_TIMELINE{...}`` lines (see ``timeline.py``) and
verl's ``step:N - ...`` metric lines; nothing else is required. Request ids (``sid``) and prefix-cache hits
(``cached``) are used when the server prints them.

For long or still-running jobs, ``--serve-dir`` writes a page plus per-step data shards for an HTTP server instead,
and updates them incrementally from the growing logs (see ``explorer_serve.py``).

Examples::

    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.explorer job.log -o explorer.html
    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.explorer tp2.log --label TP2 tp1.log --label TP1 \\
        -o compare.html --steps 2-44
    # served / live: one incremental update (cron), or --watch to keep updating
    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.explorer --serve-dir www/run1 \\
        --run TP2=tp2/job.log --run TP1=tp1/job.log [--watch --interval 180]
"""

import argparse
import json
import math
import os
import sys
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Optional, cast

from verl_hardware_plugin.accelerators.tpu.profilers import make_report as mr
from verl_hardware_plugin.accelerators.tpu.profilers.timeline import TRAINER, TRAINER_WORKERS

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "explorer.html")
EMBED_TAG = '<script id="rx-data" type="application/json"></script>'
# Downsample a replica's concurrency series above this many change points (keeps big runs' pages small).
MAX_SERIES_POINTS = 60000
TAIL_PER_STEP = 8
# A request counts as parked at the admit gate above this wait (the open gate itself costs ~1-2 ms).
GATE_WAIT_MIN = 0.01

_M, _D = "M", "D"


def _metric_src(key: str) -> str:
    return f"verl step metric {key} (trainer 'step:N - {key}:...' log line)"


# (key, label, group, tag, source). Rows only show columns that have a value in some step.
STEP_COLUMNS: list[tuple[str, str, str, str, str]] = [
    ("step_s", "step", "loop", _M, _metric_src("timing_s/step")),
    (
        "period_s",
        "start→next",
        "loop",
        _D,
        "next step's start − this step's start; each step ends at its "
        "update_weights span (VERL_TIMELINE trainer/loop) and lasts timing_s/step; includes testing/validation",
    ),
    ("gen_s", "gen wait", "loop", _M, _metric_src("timing_s/gen") + "; exposed wait of the trainer for rollouts"),
    ("reward_s", "reward", "loop", _M, _metric_src("timing_s/reward")),
    ("old_log_prob_s", "old_log_prob", "loop", _M, _metric_src("timing_s/old_log_prob")),
    ("ref_s", "ref", "loop", _M, _metric_src("timing_s/ref")),
    ("values_s", "values", "loop", _M, _metric_src("timing_s/values")),
    ("adv_s", "adv", "loop", _M, _metric_src("timing_s/adv")),
    ("update_critic_s", "update_critic", "loop", _M, _metric_src("timing_s/update_critic")),
    ("update_actor_s", "update_actor", "loop", _M, _metric_src("timing_s/update_actor")),
    ("update_weights_s", "update_weights", "loop", _M, _metric_src("timing_s/update_weights")),
    ("save_checkpoint_s", "save_ckpt", "loop", _M, _metric_src("timing_s/save_checkpoint")),
    (
        "trainer_s",
        "trainer compute",
        "loop",
        _D,
        "sum of timing_s/{reward, old_log_prob, ref, values, adv, "
        "update_critic, update_actor}: trainer busy time of the step (excludes gen wait and update_weights)",
    ),
    (
        "other_s",
        "other",
        "loop",
        _D,
        "timing_s/step − sum of the timing_s/* phases above (prepare_step, batch balancing, metrics, ...)",
    ),
    ("testing_s", "testing", "loop", _M, _metric_src("timing_s/testing")),
    # weight sync (filled from the VERL_TIMELINE trainer/loop sync.* spans of the step)
    (
        "sync_total_s",
        "sync span",
        "sync",
        _M,
        "VERL_TIMELINE trainer/loop update_weights span: driver-side weight "
        "sync wall time, incl. the part that runs in the background (async sync) while the trainer goes on",
    ),
    (
        "uw_own_s",
        "blocking: own sync",
        "sync",
        _D,
        "part of the trainer-blocking update_weights interval "
        "(timing_s/update_weights, ending at the sync.trainer_send hand-off) covered by this step's driver sync span",
    ),
    (
        "uw_prev_s",
        "blocking: wait prev sync",
        "sync",
        _D,
        "part of the blocking interval covered only by an earlier "
        "step's driver sync span (waiting for the previous async sync; compare timing_s/tpu-sync/wait_previous_sync)",
    ),
    (
        "uw_uncovered_s",
        "blocking: not covered",
        "sync",
        _D,
        "part of the blocking interval no trainer/loop sync span covers: unexplained sync blocking",
    ),
    ("rollout_paused_s", "rollout paused", "sync", _M, "args.rollout_paused of the trainer/loop update_weights span"),
    (
        "timing_s/tpu-sync/wait_previous_sync",
        "wait prev sync",
        "sync",
        _M,
        _metric_src("timing_s/tpu-sync/wait_previous_sync") + " (trainer waits for the previous async sync)",
    ),
    ("timing_s/tpu-sync/trainer_d2h", "trainer d2h", "sync", _M, _metric_src("timing_s/tpu-sync/trainer_d2h")),
    ("timing_s/tpu-sync/p2p_transfer", "p2p (metric)", "sync", _M, _metric_src("timing_s/tpu-sync/p2p_transfer")),
    ("timing_s/tpu-sync/total_sync", "total sync (metric)", "sync", _M, _metric_src("timing_s/tpu-sync/total_sync")),
    # trainer rank chips
    (
        "r_actor_s",
        "actor",
        "rank",
        _D,
        "union of VERL_TIMELINE trainer_workers/<rank> update_actor spans inside the step window (start→next)",
    ),
    ("r_logp_s", "log_prob", "rank", _D, "union of trainer_workers/<rank> compute_log_prob spans in the step window"),
    ("r_ref_s", "ref", "rank", _D, "union of trainer_workers/<rank> compute_ref_log_prob spans in the step window"),
    (
        "r_sync_s",
        "sync",
        "rank",
        _D,
        "union of trainer_workers/<rank> update_weights + release_tpu_sync spans in the step window",
    ),
    ("r_idle_s", "idle", "rank", _D, "step window − union of all of the rank's top-level spans"),
    ("r_busy_pct", "busy %", "rank", _D, "rank busy time / step window"),
    # rollout replicas
    (
        "ro_gen_s",
        "generating",
        "rollout",
        _D,
        "mean over replicas of time with ≥1 admitted request in the engine "
        "(VERL_TIMELINE rollout_replica_<i>/requests spans from admit to end), minus paused; step window",
    ),
    (
        "ro_paused_s",
        "paused",
        "rollout",
        _D,
        "mean over replicas of rollout_replica_<i>/server paused spans (plus "
        "drain with nothing in flight); step window",
    ),
    ("ro_idle_s", "idle", "rollout", _D, "step window − generating − paused (bubble: replica up, no request)"),
    ("ro_busy_pct", "busy %", "rollout", _D, "generating / step window, mean over replicas"),
    (
        "ro_conc",
        "in-flight",
        "rollout",
        _D,
        "time-weighted mean number of admitted requests per replica over the step window",
    ),
    (
        "ro_conc_total",
        "in-flight (all)",
        "rollout",
        _D,
        "time-weighted mean number of admitted requests summed over all replicas over the step window",
    ),
    ("ro_req", "requests", "rollout", _D, "count of request spans that end inside the step window (all replicas)"),
    ("ro_aborted", "aborted", "rollout", _D, "requests with stop=abort (resumed after a weight sync) in the window"),
    ("ro_in_tok", "in tok", "rollout", _D, "sum of request args.in (prompt tokens) of requests ending in the window"),
    ("ro_out_tok", "out tok", "rollout", _D, "sum of request args.out (generated tokens) ending in the window"),
    ("ro_tok_s", "gen tok/s", "rollout", _D, "out tok / step window (all replicas)"),
    ("ro_tok_s_rep", "gen tok/s / replica", "rollout", _D, "gen tok/s / number of rollout replicas"),
    (
        "ro_tok_s_dev",
        "gen tok/s / TP device",
        "rollout",
        _D,
        "gen tok/s / total rollout TP devices (Σ tp × nnodes over "
        "replicas, from the ph=M rollout_replica records); on TPU v7x a device is one TensorCore",
    ),
    ("ro_out_tok_dev", "out tok / TP device", "rollout", _D, "out tok / total rollout TP devices"),
    (
        "ro_tail_s",
        "tail",
        "rollout",
        _D,
        "last request end − 90th-percentile request end, requests ending in the "
        "window: how long the slowest 10% keep the step's rollout open",
    ),
    # tokens / throughput (verl)
    ("perf/total_num_tokens", "tokens", "tokens", _M, _metric_src("perf/total_num_tokens")),
    (
        "perf/throughput",
        "tok/s/chip",
        "tokens",
        _M,
        _metric_src("perf/throughput") + " (tokens / step time / trainer world size)",
    ),
    ("response_length/mean", "resp len", "tokens", _M, _metric_src("response_length/mean")),
    ("response_length/max", "resp max", "tokens", _M, _metric_src("response_length/max")),
    ("prompt_length/mean", "prompt len", "tokens", _M, _metric_src("prompt_length/mean")),
    ("num_turns/mean", "turns", "tokens", _M, _metric_src("num_turns/mean")),
    ("response/aborted_ratio", "aborted ratio", "tokens", _M, _metric_src("response/aborted_ratio")),
    ("perf/mfu/actor", "MFU actor", "tokens", _M, _metric_src("perf/mfu/actor")),
    # quality / rollout correction (verl)
    ("actor/rollout_corr/kl", "corr KL", "corr", _M, _metric_src("actor/rollout_corr/kl")),
    (
        "actor/rollout_corr/log_ppl_abs_diff",
        "|Δlog ppl|",
        "corr",
        _M,
        _metric_src("actor/rollout_corr/log_ppl_abs_diff"),
    ),
    ("actor/rollout_corr/ppl_ratio", "ppl ratio", "corr", _M, _metric_src("actor/rollout_corr/ppl_ratio")),
    ("actor/rollout_corr/rollout_is_mean", "IS mean", "corr", _M, _metric_src("actor/rollout_corr/rollout_is_mean")),
    (
        "actor/rollout_corr/rollout_is_eff_sample_size",
        "IS ESS",
        "corr",
        _M,
        _metric_src("actor/rollout_corr/rollout_is_eff_sample_size"),
    ),
    (
        "actor/rollout_corr/rollout_rs_masked_fraction",
        "RS masked",
        "corr",
        _M,
        _metric_src("actor/rollout_corr/rollout_rs_masked_fraction"),
    ),
    ("actor/rollout_corr/chi2_token", "χ² token", "corr", _M, _metric_src("actor/rollout_corr/chi2_token")),
    ("actor/ppo_kl", "ppo KL", "corr", _M, _metric_src("actor/ppo_kl")),
    ("actor/grad_norm", "grad norm", "corr", _M, _metric_src("actor/grad_norm")),
    ("critic/score/mean", "score", "corr", _M, _metric_src("critic/score/mean")),
    (
        "training/off_policy/trajectory_staleness/mean",
        "staleness",
        "corr",
        _M,
        _metric_src("training/off_policy/trajectory_staleness/mean"),
    ),
]
COLUMN_GROUPS = {
    "loop": "Trainer loop (timing_s, seconds)",
    "sync": "Weight sync (seconds)",
    "rank": "Trainer rank chips (seconds)",
    "rollout": "Rollout replicas",
    "tokens": "Tokens / throughput",
    "corr": "Quality & rollout correction",
}
SYNC_PHASE_ORDER = [
    "sync.quiesce",
    "sync.trainer_send",
    "sync.sampler_init",
    "sync.barrier",
    "sync.p2p_transfer",
    "sync.sampler_install",
    "sync.finalize",
    "sync.resume",
    "sync.trainer_release",
]

Intervals = list[tuple[float, float]]


# ----------------------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------------------
def quantile(values: list[float], q: float) -> Optional[float]:
    """Linear-interpolated quantile (``q`` in [0, 1]) of ``values``; ``None`` if empty."""
    xs = sorted(v for v in values if v is not None and not math.isnan(v))
    if not xs:
        return None
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def change_points(intervals: list[tuple[float, float]]) -> tuple[list[float], list[int]]:
    """Step function ``n(t)`` = number of ``[a, b)`` intervals covering ``t``, as change points ``(ts, ns)``."""
    deltas: dict[float, int] = defaultdict(int)
    for a, b in intervals:
        if b > a:
            deltas[a] += 1
            deltas[b] -= 1
    ts, ns, n = [], [], 0
    for t in sorted(deltas):
        if deltas[t] == 0:
            continue
        n += deltas[t]
        ts.append(t)
        ns.append(n)
    return ts, ns


def series_mean(ts: list[float], ns: Sequence[float], a: float, b: float) -> float:
    """Time-weighted mean of the step function given by change points ``(ts, ns)`` over ``[a, b]`` (0 before ts[0])."""
    if b <= a or not ts:
        return 0.0
    i = bisect_left(ts, a)
    cur = ns[i - 1] if i > 0 and ts[i - 1] <= a else 0
    if i < len(ts) and ts[i] == a:
        cur = ns[i]
        i += 1
    total, t = 0.0, a
    while i < len(ts) and ts[i] < b:
        total += cur * (ts[i] - t)
        t, cur = ts[i], ns[i]
        i += 1
    total += cur * (b - t)
    return total / (b - a)


def series_max(ts: list[float], ns: list[float], a: float, b: float) -> float:
    if not ts:
        return 0.0
    i = bisect_left(ts, a)
    best = ns[i - 1] if i > 0 else 0
    while i < len(ts) and ts[i] < b:
        best = max(best, ns[i])
        i += 1
    return best


def downsample_series(ts: list[float], ns: Sequence[float], max_points: int) -> tuple[list[float], list[float]]:
    """Bin a step function into at most ``max_points`` bins of its time-weighted mean (exact if already small)."""
    if len(ts) <= max_points or len(ts) < 2:
        return ts, [float(v) for v in ns]
    a, b = ts[0], ts[-1]
    width = (b - a) / max_points
    out_t, out_n = [], []
    for k in range(max_points):
        lo = a + k * width
        out_t.append(lo)
        out_n.append(round(series_mean(ts, ns, lo, lo + width), 2))
    out_t.append(b)
    out_n.append(ns[-1])
    return out_t, out_n


def _span(e: dict) -> tuple[float, float]:
    return e["ts"], e["ts"] + e.get("dur", 0.0)


# ----------------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------------
def _anchors(events: list[dict]) -> dict[int, dict]:
    return {
        e["step"]: e
        for e in events
        if e.get("name") == "update_weights" and e.get("group") == TRAINER and e.get("step") is not None
    }


def blocking_intervals(events: list[dict], metrics: dict[int, dict[str, float]]) -> dict[int, dict]:
    """Per step, the interval in which the trainer loop is blocked in ``update_weights``, and how it was found.

    The trainer returns from ``update_weights`` when the driver hands the weights off: the end of the step's
    ``sync.trainer_send`` span (the rest of the driver span - p2p, install, parity check - runs in the background).
    It blocks for ``timing_s/update_weights``, so the blocking interval is ``[end - timing_s/update_weights, end]``.
    That can start well before the driver span when the call first waits for the previous asynchronous sync to
    finish (``timing_s/tpu-sync/wait_previous_sync``). Without a ``sync.trainer_send`` span the hand-off is placed at
    ``span start + timing_s/update_weights - wait_previous_sync``; without ``timing_s/update_weights``, at the span end.
    """
    anchors = _anchors(events)
    send_end: dict[int, float] = {}
    for e in events:
        if e.get("name") == "sync.trainer_send" and e.get("group") == TRAINER and e.get("step") is not None:
            send_end[e["step"]] = max(send_end.get(e["step"], 0.0), e["ts"] + e.get("dur", 0.0))
    out: dict[int, dict] = {}
    for k, uw in anchors.items():
        m = metrics.get(k, {})
        blocking = m.get("timing_s/update_weights")
        if blocking is None or blocking < 0:
            end, how = uw["ts"] + uw.get("dur", 0.0), "end of the trainer/loop update_weights span"
            blocking = uw.get("dur", 0.0)
        elif k in send_end:
            end, how = send_end[k], "end of the step's sync.trainer_send span (hand-off to the background sync)"
        else:
            wait = m.get("timing_s/tpu-sync/wait_previous_sync", 0.0) or 0.0
            end = uw["ts"] + max(0.0, blocking - wait)
            how = "update_weights span start + timing_s/update_weights - timing_s/tpu-sync/wait_previous_sync"
        out[k] = {"a": end - blocking, "b": end, "how": how, "span": uw}
    return out


def step_windows(events: list[dict], metrics: dict[int, dict[str, float]]) -> list[dict]:
    """Steps on the wall clock: ``[t0, t1]`` lasts ``timing_s/step`` and ends when ``update_weights`` returns.

    See :func:`blocking_intervals`. ``t_next`` is the next step's start (the last step: its end plus
    ``timing_s/testing``). Unlike ``make_report.step_windows`` this handles the asynchronous weight sync, whose
    driver span outlives the step.
    """
    blocks = blocking_intervals(events, metrics)
    steps = []
    for k in sorted(metrics):
        dur = metrics[k].get("timing_s/step")
        if not dur or k not in blocks:
            continue
        end = blocks[k]["b"]
        steps.append({"step": k, "t0": end - dur, "t1": end, "metrics": metrics[k]})
    for i, cur in enumerate(steps):
        nxt = steps[i + 1] if i + 1 < len(steps) else None
        cur["t_next"] = max(nxt["t0"], cur["t1"]) if nxt else cur["t1"] + cur["metrics"].get("timing_s/testing", 0.0)
    return steps


def _covered(a: float, b: float, spans: list[tuple[float, float]]) -> float:
    return mr.length(mr.union(spans), a, b)


def blocking_breakdown(events: list[dict], metrics: dict[int, dict[str, float]]) -> dict[int, dict]:
    """Where each step's blocking ``update_weights`` time goes, from the driver's ``trainer/loop`` sync spans.

    ``own`` = covered by the step's own ``update_weights`` span, ``prev`` = covered only by other steps' (the
    previous asynchronous sync still running), ``uncovered`` = no driver sync span at all. ``on`` lists the
    ``sync.*`` phases (any step) that overlap the blocking interval, longest first.
    """
    blocks = blocking_intervals(events, metrics)
    uw_spans = {k: (v["span"]["ts"], v["span"]["ts"] + v["span"].get("dur", 0.0)) for k, v in blocks.items()}
    phases = [e for e in events if e.get("group") == TRAINER and str(e.get("name", "")).startswith("sync.")]
    out = {}
    for k, blk in blocks.items():
        a, b = blk["a"], blk["b"]
        own = _covered(a, b, [uw_spans[k]])
        allc = _covered(a, b, list(uw_spans.values()))
        on = []
        for e in phases:
            ov = max(0.0, min(b, e["ts"] + e.get("dur", 0.0)) - max(a, e["ts"]))
            if ov > 0.01:
                on.append((ov, f"{e['name']} (step {e.get('step')}) {ov:.2f}s"))
        out[k] = {
            "a": a,
            "b": b,
            "how": blk["how"],
            "own": own,
            "prev": allc - own,
            "uncovered": max(0.0, (b - a) - allc),
            "on": [t for _, t in sorted(on, reverse=True)[:4]],
        }
    return out


def synthesize_loop(events: list[dict], metrics: dict[int, dict[str, float]]) -> list[dict]:
    """Trainer-loop phases on the wall clock (the layout of ``index.html``'s ``synthesizeLoop``).

    Each step ends when ``update_weights`` returns (:func:`blocking_intervals`); ``update_weights`` is split into
    the part covered by the step's own driver sync span, the part spent waiting for the previous sync (covered by
    its span) and the part no span covers. The ``timing_s/*`` phases are laid out backwards from the start of the
    blocking interval in the order verl runs them. Durations are measured, positions are derived.
    """
    blocks = blocking_breakdown(events, metrics)
    anchors = _anchors(events)
    spans: list[dict] = []
    for k in sorted(metrics):
        m = metrics[k]
        step_dur = m.get("timing_s/step")
        if not step_dur or k not in blocks:
            continue
        blk = blocks[k]
        end, phase_end = blk["b"], blk["a"]
        t0 = end - step_dur
        uw = anchors[k]
        own_a = max(phase_end, uw["ts"])
        on = "; overlaps " + ", ".join(blk["on"]) if blk["on"] else ""
        base = f"update_weights: trainer blocked {end - phase_end:.2f}s (timing_s/update_weights); ends at {blk['how']}"
        if own_a - phase_end > 0.01:
            prev = blk["prev"]
            spans.append(
                {
                    "n": "update_weights.wait_prev",
                    "a": phase_end,
                    "b": own_a,
                    "s": k,
                    "src": base + f"; "
                    f"{prev:.2f}s before this step's sync span starts, covered by an earlier sync span{on}",
                }
            )
            unc = (own_a - phase_end) - prev
            if unc > 0.01:
                spans.append(
                    {
                        "n": "update_weights.uncovered",
                        "a": phase_end,
                        "b": phase_end + unc,
                        "s": k,
                        "src": base + f"; {unc:.2f}s sync blocking not covered by any driver sync span",
                    }
                )
        spans.append({"n": "update_weights", "a": own_a, "b": end, "s": k, "src": base + on})
        t = phase_end
        for ph in reversed(mr.LOOP_PHASES):
            d = m.get("timing_s/" + ph)
            if not d or d <= 0:
                continue
            a = max(t0, t - d)
            spans.append({"n": ph, "a": a, "b": t, "s": k, "src": "timing_s/" + ph})
            t = a
        if t - t0 > 0.02:
            spans.append({"n": "other", "a": t0, "b": t, "s": k, "src": "untimed part of timing_s/step"})
        if m.get("timing_s/testing", 0) > 0:
            spans.append(
                {"n": "testing", "a": end, "b": end + m["timing_s/testing"], "s": k, "src": "timing_s/testing"}
            )
    return spans


def _assign_depth(spans: list[dict]) -> None:
    """Nesting depth by time containment (spans of one lane)."""
    stack: list[dict] = []
    for s in sorted(spans, key=lambda s: (s["a"], -s["b"])):
        while stack and stack[-1]["b"] <= s["a"] + 1e-6:
            stack.pop()
        s["d"] = len(stack)
        stack.append(s)


LOOP_KEYS = ("step", *mr.LOOP_PHASES, "update_weights", "testing")
TRAINER_COMPUTE = ("reward", "old_log_prob", "ref", "values", "adv", "update_critic", "update_actor")


def _loop_cells(m: dict[str, float]) -> dict[str, Optional[float]]:
    """Trainer-loop columns of a step from its ``timing_s/*`` metrics, plus derived ``trainer_s`` and ``other_s``."""
    row: dict[str, Optional[float]] = {}
    for key in LOOP_KEYS:
        if "timing_s/" + key in m:
            row[key + "_s"] = _r(m["timing_s/" + key])
    if "timing_s/step" in m:
        row["trainer_s"] = _r(sum(m.get("timing_s/" + p, 0.0) for p in TRAINER_COMPUTE))
        phase_sum = sum(m.get("timing_s/" + p, 0.0) for p in (*mr.LOOP_PHASES, "update_weights"))
        row["other_s"] = _r(max(0.0, m["timing_s/step"] - phase_sum))
    return row


def _replica_index(group: str) -> int:
    try:
        return int(group.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


# Compact request records: one tuple per ``request`` span, sorted by end time where it matters. Index constants:
R_END, R_TS, R_DUR, R_ADMIT, R_FIRST, R_IN, R_OUT, R_STOP, R_WV, R_SID, R_RID, R_CACHED, R_REP = range(13)


def compact_request(e: dict) -> tuple:
    """``request`` span event -> compact tuple (see the ``R_*`` indices)."""
    args = e.get("args") or {}
    ts, dur = e["ts"], e.get("dur", 0.0)
    return (
        ts + dur,
        ts,
        dur,
        args.get("admit"),
        args.get("first"),
        args.get("in"),
        args.get("out"),
        args.get("stop"),
        args.get("wv"),
        args.get("sid"),
        args.get("rid"),
        args.get("cached"),
        _replica_index(e["group"]),
    )


def is_request(e: dict) -> bool:
    return (
        e.get("name") == "request"
        and e.get("ph", "X") == "X"
        and str(e.get("group", "")).startswith("rollout_replica_")
        and isinstance(e.get("ts"), int | float)
    )


def split_requests(events: list[dict]) -> tuple[list[dict], list[tuple]]:
    """(non-request events, compact request tuples) of a parsed log."""
    others, reqs = [], []
    for e in events:
        if is_request(e):
            reqs.append(compact_request(e))
        else:
            others.append(e)
    return others, reqs


class IntervalIndex:
    """Merged, sorted intervals with O(log n) total length inside any ``[a, b]``."""

    def __init__(self, intervals: Intervals):
        self.iv = mr.union(intervals)
        self.starts = [x for x, _ in self.iv]
        self.ends = [y for _, y in self.iv]
        self.cum = [0.0]
        for x, y in self.iv:
            self.cum.append(self.cum[-1] + (y - x))

    def length(self, a: float, b: float) -> float:
        if b <= a or not self.iv:
            return 0.0
        i = bisect_left(self.ends, a)  # first interval ending after a
        j = bisect_left(self.starts, b)  # intervals [i, j) may overlap
        if j <= i:
            return 0.0
        total = self.cum[j] - self.cum[i]
        total -= max(0.0, a - self.starts[i])
        total -= max(0.0, self.ends[j - 1] - b)
        return max(0.0, total)


def replica_intervals(reqs: list[tuple], server: list[dict]) -> dict[str, Intervals]:
    """Generating / gate_closed / paused intervals of one replica (the rules of ``make_report.sampler_intervals``)."""
    in_engine = [(r[R_TS] + min(r[R_ADMIT] or 0.0, r[R_DUR]), r[R_END]) for r in reqs]
    drain = [(e["ts"], e["ts"] + e.get("dur", 0.0)) for e in server if e.get("name") == "drain"]
    paused = [(e["ts"], e["ts"] + e.get("dur", 0.0)) for e in server if e.get("name") == "paused"]
    busy, drain_u = mr.union(in_engine), mr.union(drain)
    paused_all = mr.union(mr.union(paused) + mr.subtract(drain_u, busy))
    return {
        "generating": mr.subtract(busy, paused_all),
        "gate_closed": mr.subtract(mr.intersect(busy, drain_u), paused_all),
        "paused": paused_all,
    }


def _end_key(r: tuple) -> float:
    return r[R_END]


def _sel(reqs: list[tuple], ends: list[float], a: float, b: float) -> list[tuple]:
    """Requests (sorted by end, with their ``ends``) that end in ``[a, b)``."""
    return reqs[bisect_left(ends, a) : bisect_left(ends, b)]


def replica_stats(
    reqs: list[tuple], ends: list[float], ivs: dict[str, IntervalIndex], conc: tuple[list, list], a: float, b: float
) -> dict:
    """Summary of one replica (``reqs`` = its compact requests sorted by end) over requests ending in ``[a, b)``."""
    sel = _sel(reqs, ends, a, b)
    window = max(b - a, 1e-9)
    ttft, gate, decode, lat, tpot = [], [], [], [], []
    n_in = n_out = n_cached = 0
    has_cached = False
    n_abort = n_gated = 0
    for r in sel:
        admit, first = r[R_ADMIT] or 0.0, r[R_FIRST] or 0.0
        out, dur = r[R_OUT] or 0, r[R_DUR]
        n_in += r[R_IN] or 0
        n_out += out
        if r[R_CACHED] is not None:
            has_cached = True
            n_cached += r[R_CACHED]
        aborted = r[R_STOP] == "abort"
        if aborted:
            n_abort += 1
        else:
            ttft.append(first)
        if admit > GATE_WAIT_MIN:
            n_gated += 1
        gate.append(admit)
        lat.append(dur)
        dec_t = dur - first
        if out > 1 and dec_t > 1e-3:
            decode.append((out - 1) / dec_t)
            tpot.append(1000.0 * dec_t / (out - 1))
    gen = ivs["generating"].length(a, b)
    paused = ivs["paused"].length(a, b)
    ts, ns = conc
    conc_mean = series_mean(ts, ns, a, b)
    return {
        "requests": len(sel),
        "aborted": n_abort,
        "in_tok": n_in,
        "out_tok": n_out,
        "cached_tok": n_cached if has_cached else None,
        "cache_hit_pct": _r(100.0 * n_cached / n_in, 2) if has_cached and n_in else None,
        "ttft_p50": _r(quantile(ttft, 0.5)),
        "ttft_p90": _r(quantile(ttft, 0.9)),
        "gate_p50": _r(quantile(gate, 0.5)),
        "gate_max": _r(max(gate) if gate else None),
        "gated": n_gated,
        "decode_p50": _r(quantile(decode, 0.5), 2),
        "decode_p10": _r(quantile(decode, 0.1), 2),
        "tpot_p50": _r(quantile(tpot, 0.5), 2),
        "lat_p50": _r(quantile(lat, 0.5)),
        "lat_p90": _r(quantile(lat, 0.9)),
        "lat_max": _r(max(lat) if lat else None),
        "gen_s": _r(gen),
        "paused_s": _r(paused),
        "idle_s": _r(window - gen - paused),
        "busy_pct": _r(100.0 * gen / window, 2),
        "conc_mean": _r(conc_mean, 2),
        "conc_busy": _r(conc_mean * window / gen, 2) if gen > 0 else None,
        "conc_max": series_max(ts, ns, a, b),
        "tok_s": _r(n_out / window, 2),
        "window_s": _r(window),
    }


REPLICA_STAT_DOCS: dict[str, tuple[str, str, str]] = {
    "requests": ("requests", _D, "count of VERL_TIMELINE rollout_replica_<i>/requests spans ending in the range"),
    "aborted": ("aborted", _D, "requests with args.stop=abort (cut by a weight sync, resumed by the agent loop)"),
    "in_tok": ("in tok", _D, "sum of request args.in (prompt tokens, incl. multi-turn history)"),
    "out_tok": ("out tok", _D, "sum of request args.out (generated tokens)"),
    "cached_tok": ("cached tok", _D, "sum of request args.cached (prefix-cache hit tokens; only if printed)"),
    "cache_hit_pct": ("cache hit %", _D, "cached tok / in tok"),
    "ttft_p50": (
        "TTFT p50 s",
        _D,
        "p50 of request args.first (submit → first token, incl. gate wait and prefill); aborted requests excluded",
    ),
    "ttft_p90": ("TTFT p90 s", _D, "p90 of request args.first"),
    "gate_p50": ("gate p50 s", _D, "p50 of request args.admit (time parked at the closed submission gate)"),
    "gate_max": ("gate max s", _D, "max of request args.admit"),
    "gated": ("gated", _D, "requests parked > 10 ms at the admit gate"),
    "decode_p50": ("decode tok/s p50", _D, "p50 over requests of (out − 1) / (dur − first)"),
    "decode_p10": ("decode tok/s p10", _D, "p10 (slow requests) of (out − 1) / (dur − first)"),
    "tpot_p50": ("TPOT p50 ms", _D, "p50 of 1000 × (dur − first) / (out − 1)"),
    "lat_p50": ("latency p50 s", _D, "p50 of request span dur (submit → end)"),
    "lat_p90": ("latency p90 s", _D, "p90 of request span dur"),
    "lat_max": ("latency max s", _D, "max request span dur"),
    "gen_s": ("generating s", _D, "time with ≥1 admitted request in the engine, minus paused"),
    "paused_s": ("paused s", _D, "server paused spans (+ drain with nothing in flight)"),
    "idle_s": ("idle s", _D, "range − generating − paused (bubble)"),
    "busy_pct": ("busy %", _D, "generating / range"),
    "conc_mean": ("in-flight mean", _D, "time-weighted mean of admitted requests in the engine over the range"),
    "conc_busy": ("in-flight while busy", _D, "time-weighted mean in-flight while generating"),
    "conc_max": ("in-flight max", _D, "max admitted requests in the engine at once"),
    "tok_s": ("gen tok/s", _D, "out tok / range"),
    "devices": (
        "TP devices",
        _D,
        "tp × nnodes of the replica (ph=M rollout_replica record); all: total rollout devices",
    ),
    "tok_s_dev": (
        "gen tok/s per TP device",
        _D,
        "gen tok/s / (tp × nnodes); all: mean over replicas = total gen tok/s / "
        "total devices when every replica has the same tp. On TPU v7x a device is one TensorCore (2 per chip)",
    ),
    "out_tok_dev": ("out tok per TP device", _D, "out tok / (tp × nnodes)"),
    "window_s": ("range s", _D, "length of the time range (step windows of the selected steps)"),
}


def _codes(values: list, names: list, index: dict) -> list[int]:
    out = []
    for v in values:
        if v is None:
            out.append(-1)
            continue
        if v not in index:
            index[v] = len(names)
            names.append(v)
        out.append(index[v])
    return out


BATCH_DOC = (
    "Batch = the weight version (wv, M) of the trajectory's first turn: the policy the trajectory was generated "
    "for. The runs use verl's separate_async rollouts with prompt refill, so trajectories do not start in clean "
    "per-step dispatches and no log line names the training step that consumed a trajectory; the step that trains "
    "on it is a later one (>= wv + 1, bounded by the staleness limit). Trajectory ids session-sample-<i>-rollout-<j> "
    "carry the prompt slot and rollout index, not the batch. Trajectories with no wv get no batch."
)


def infer_batches(requests: list[tuple]) -> tuple[dict[str, int], list[dict]]:
    """Map trajectory id -> batch = weight version of its first turn (see :data:`BATCH_DOC`)."""
    first: dict[str, tuple[float, Any]] = {}
    for r in requests:
        sid = r[R_SID]
        if not sid:
            continue
        cur = first.get(sid)
        if cur is None or r[R_TS] < cur[0]:
            first[sid] = (r[R_TS], r[R_WV])
    batch_of = {sid: int(wv) for sid, (_, wv) in first.items() if isinstance(wv, int | float)}
    return batch_of, [{"batch": b} for b in sorted(set(batch_of.values()))]


def batch_stats(requests: list[tuple], batch_of: dict[str, int], origin: float) -> tuple[list[dict], dict]:
    """Per inferred batch trajectory statistics, and per-trajectory columns (batch, start, span, turns, server)."""
    by_sid: dict[str, list[tuple]] = defaultdict(list)
    for r in requests:
        if r[R_SID] in batch_of:
            by_sid[r[R_SID]].append(r)
    per_batch: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    cols: dict[str, list] = {"b": [], "t0": [], "span": [], "turns": [], "server": [], "abort": []}
    for sid, rs in by_sid.items():
        b = batch_of[sid]
        t_a = min(r[R_TS] for r in rs)
        t_b = max(r[R_END] for r in rs)
        server = sum(r[R_DUR] for r in rs)
        aborted = sum(1 for r in rs if r[R_STOP] == "abort")
        cols["b"].append(b)
        cols["t0"].append(round(t_a - origin, 3))
        cols["span"].append(round(t_b - t_a, 3))
        cols["turns"].append(len(rs))
        cols["server"].append(round(server, 3))
        cols["abort"].append(aborted)
        pb = per_batch[b]
        pb["span"].append(t_b - t_a)
        pb["turns"].append(len(rs))
        pb["server"].append(server)
        pb["tool"].append(max(0.0, (t_b - t_a) - server))
        pb["t_a"].append(t_a)
        pb["t_b"].append(t_b)
        for r in rs:
            pb["gate"].append(r[R_ADMIT] or 0.0)
            if r[R_STOP] != "abort" and r[R_FIRST] is not None:
                pb["ttft"].append(r[R_FIRST])
            dec_t = r[R_DUR] - (r[R_FIRST] or 0.0)
            if (r[R_OUT] or 0) > 1 and dec_t > 1e-3:
                pb["decode"].append((r[R_OUT] - 1) / dec_t)
            pb["in"].append(r[R_IN] or 0)
            pb["cached"].append(r[R_CACHED] or 0)
        pb["aborted"].append(aborted)
    out = []
    for b in sorted(per_batch):
        pb = per_batch[b]
        n_in = sum(pb["in"])
        out.append(
            {
                "batch": b,
                "n_traj": len(pb["span"]),
                "n_turns": len(pb["gate"]),
                "t_first": _r(min(pb["t_a"]) - origin),
                "t_last": _r(max(pb["t_b"]) - origin),
                "turns_p50": _r(quantile(pb["turns"], 0.5), 1),
                "turns_p90": _r(quantile(pb["turns"], 0.9), 1),
                "span_p50": _r(quantile(pb["span"], 0.5)),
                "span_p90": _r(quantile(pb["span"], 0.9)),
                "span_max": _r(max(pb["span"])),
                "server_p50": _r(quantile(pb["server"], 0.5)),
                "tool_p50": _r(quantile(pb["tool"], 0.5)),
                "gate_p50": _r(quantile(pb["gate"], 0.5)),
                "ttft_p50": _r(quantile(pb["ttft"], 0.5)),
                "decode_p50": _r(quantile(pb["decode"], 0.5), 2),
                "aborted_turns": sum(pb["aborted"]),
                "cache_hit_pct": _r(100.0 * sum(pb["cached"]) / n_in, 2) if n_in else None,
            }
        )
    return out, cols


# Agent-side spans (VERL_TIMELINE group "agent", lane = trajectory session id): trajectory / sandbox / setup / agent /
# reward / turn / model / tool. Compact tuples, indices:
A_END, A_TS, A_DUR, A_NAME, A_SID, A_TOOL, A_STATUS, A_TURN = range(8)
AGENT_DRAWN = ("tool", "sandbox", "setup", "reward")  # drawn in the gaps between the model turns
AGENT_COMPONENTS = ("sandbox", "setup", "model", "tool", "overhead", "reward", "other")
AGENT_DOC = (
    "From the agent-side VERL_TIMELINE spans of each finished trajectory (lane = session id; M): trajectory = whole "
    "trajectory, sandbox = sandbox pod startup / acquire, setup = environment setup, agent = the agent loop, model = "
    "one LLM call as the agent sees it (includes the rollout server time), tool = one tool call, reward = reward "
    "computation. Derived (D): agent overhead = agent loop − model − tool (agent-side time between model calls that "
    "is not a tool call: prompt building, parsing, scheduling); other = trajectory − sandbox − setup − agent loop − "
    "reward (outside those phases); server = sum of the trajectory's request spans on the rollout replicas; "
    "model − server = time a model call spends outside the rollout server (queueing in the client / gateway, "
    "transport). A trajectory belongs to the step window its trajectory span ends in."
)


def agent_spans(events: list[dict]) -> list[tuple]:
    """Agent-side span events -> compact tuples (see the ``A_*`` indices)."""
    out = []
    for e in events:
        if e.get("group") != "agent" or e.get("ph", "X") != "X" or not isinstance(e.get("ts"), int | float):
            continue
        a = e.get("args") or {}
        status = a.get("status")
        if status is None and "resolved" in a:
            status = "resolved" if a.get("resolved") else "unresolved"
        dur = e.get("dur", 0.0) or 0.0
        out.append((e["ts"] + dur, e["ts"], dur, e.get("name"), e.get("lane"), a.get("tool"), status, a.get("turn")))
    return out


def agent_table(spans: list[tuple], origin: float) -> dict:
    """Column table of the drawn agent spans (tool / sandbox / setup / reward) for the page."""
    rows = [s for s in spans if s[A_NAME] in AGENT_DRAWN]
    t: dict[str, Any] = {
        "n": len(rows),
        "ts": [round(s[A_TS] - origin, 3) for s in rows],
        "dur": [round(s[A_DUR], 4) for s in rows],
        "turn": [s[A_TURN] for s in rows],
        "name_names": [],
        "sid_names": [],
        "tool_names": [],
        "status_names": [],
    }
    t["name"] = _codes([s[A_NAME] for s in rows], t["name_names"], {})
    t["sid"] = _codes([s[A_SID] for s in rows], t["sid_names"], {})
    t["tool"] = _codes([str(s[A_TOOL])[:48] if s[A_TOOL] is not None else None for s in rows], t["tool_names"], {})
    t["status"] = _codes([s[A_STATUS] for s in rows], t["status_names"], {})
    return t


def agent_breakdown(spans: list[tuple], requests: list[tuple], windows: list[dict], origin: float) -> dict:
    """Per finished trajectory: where its time goes (see :data:`AGENT_DOC`), plus per-step quantiles and sums."""
    by_sid: dict[str, list[tuple]] = defaultdict(list)
    for sp in spans:
        if sp[A_SID]:
            by_sid[sp[A_SID]].append(sp)
    server: dict[str, float] = defaultdict(float)
    for r in requests:
        if r[R_SID]:
            server[r[R_SID]] += r[R_DUR]
    starts = [w["t0"] for w in windows]
    steps = [w["step"] for w in windows]
    keys = ("step", "t0", "total", *AGENT_COMPONENTS, "server", "n_tool", "n_tool_err", "resolved")
    cols: dict[str, list] = {k: [] for k in ("sid", *keys)}
    in_progress = 0
    for sid, ss in by_sid.items():
        traj = next((x for x in ss if x[A_NAME] == "trajectory"), None)
        if traj is None:
            in_progress += 1
            continue
        sums: dict[str, float] = defaultdict(float)
        n_tool = n_err = 0
        resolved = None
        for x in ss:
            sums[x[A_NAME]] += x[A_DUR]
            if x[A_NAME] == "tool":
                n_tool += 1
                if x[A_STATUS] not in (None, "ok"):
                    n_err += 1
            elif x[A_NAME] == "reward" and x[A_STATUS] is not None:
                resolved = x[A_STATUS] == "resolved"
        total = traj[A_DUR]
        srv = server.get(sid, 0.0)
        model_s = sums["model"] if sums["model"] > 0 else srv
        agent = sums["agent"]
        if agent <= 0:  # no agent span: the stretch from the first to the last model call
            models = [x for x in ss if x[A_NAME] == "model"]
            agent = (max(x[A_END] for x in models) - min(x[A_TS] for x in models)) if models else 0.0
        comp = {
            "sandbox": sums["sandbox"],
            "setup": sums["setup"],
            "model": model_s,
            "tool": sums["tool"],
            "overhead": max(0.0, agent - model_s - sums["tool"]),
            "reward": sums["reward"],
            "other": max(0.0, total - sums["sandbox"] - sums["setup"] - agent - sums["reward"]),
        }
        end = traj[A_END]
        step = steps[max(0, bisect_left(starts, end + 1e-9) - 1)] if steps else None
        cols["sid"].append(sid)
        cols["step"].append(step)
        cols["t0"].append(round(traj[A_TS] - origin, 3))
        cols["total"].append(round(total, 3))
        for k in AGENT_COMPONENTS:
            cols[k].append(round(comp[k], 3))
        cols["server"].append(round(server.get(sid, 0.0), 3))
        cols["n_tool"].append(n_tool)
        cols["n_tool_err"].append(n_err)
        cols["resolved"].append(resolved)
    per_step: dict[Any, list[int]] = defaultdict(list)
    for i, st in enumerate(cols["step"]):
        per_step[st].append(i)
    step_rows = []
    for st in sorted(per_step, key=lambda x: (x is None, x)):
        idx = per_step[st]
        row: dict[str, Any] = {"step": st, "n": len(idx)}
        for k in ("total", *AGENT_COMPONENTS, "server"):
            xs = [cols[k][i] for i in idx]
            row[k + "_p50"] = _r(quantile(xs, 0.5))
            row[k + "_p90"] = _r(quantile(xs, 0.9))
            row[k + "_sum"] = _r(sum(xs), 1)
        step_rows.append(row)
    return {"cols": cols, "steps": step_rows, "in_progress": in_progress, "doc": AGENT_DOC}


def request_table(
    reqs: list,
    origin: float,
    with_sid: bool,
    with_rid: bool,
    with_cached: bool,
    batch_of: Optional[dict[str, int]] = None,
) -> dict:
    """Column-oriented request table for the page (one entry per ``request`` span, any order).

    ``reqs`` are ``request`` span events or compact tuples (:func:`compact_request`). Times are relative to
    ``origin``; strings (``stop``, ``sid``, ``rid``) are dictionary-encoded (``-1`` = missing) so that runs with
    millions of turns stay loadable.
    """
    rows = [r if isinstance(r, tuple) else compact_request(r) for r in reqs]
    table: dict[str, Any] = {
        "n": len(rows),
        "rep": [r[R_REP] for r in rows],
        "ts": [round(r[R_TS] - origin, 3) for r in rows],
        "dur": [round(r[R_DUR], 4) for r in rows],
        "admit": [r[R_ADMIT] for r in rows],
        "first": [r[R_FIRST] for r in rows],
        "in": [r[R_IN] for r in rows],
        "out": [r[R_OUT] for r in rows],
        "wv": [r[R_WV] for r in rows],
        "stop_names": [],
    }
    table["stop"] = _codes([r[R_STOP] for r in rows], table["stop_names"], {})
    if with_sid:
        table["sid_names"] = []
        table["sid"] = _codes([r[R_SID] for r in rows], table["sid_names"], {})
    if with_rid:
        table["rid_names"] = []
        table["rid"] = _codes([r[R_RID] for r in rows], table["rid_names"], {})
    if with_cached:
        table["cached"] = [r[R_CACHED] for r in rows]
    if batch_of:  # batch (first-turn weight version) of each turn's trajectory; None unknown
        table["bt"] = [batch_of.get(r[R_SID]) if r[R_SID] else None for r in rows]
    return table


def build_run(
    events: list[dict],
    metrics: dict[int, dict[str, float]],
    label: str,
    source: str,
    step_range: Optional[tuple[int, int]] = None,
    requests: Optional[list[tuple]] = None,
    origin: Optional[float] = None,
    with_requests: bool = True,
) -> dict:
    """Everything the page shows for one run, with times relative to ``origin`` (default: the first step start).

    ``requests`` (compact tuples) may be passed separately from ``events`` (the served mode keeps them apart);
    ``with_requests=False`` leaves the per-request table out (the served mode writes it as per-step shards).
    """
    agent_n = sum(1 for e in events if e.get("group") == "agent")
    aspans = agent_spans(events)
    events = [e for e in events if e.get("group") != "agent" and isinstance(e.get("ts"), int | float)]
    if requests is None:
        events, requests = split_requests(events)
    else:
        events = [e for e in events if not is_request(e)]
    windows = step_windows(events, metrics)
    if origin is None:
        span_ts = [e["ts"] for e in events if e.get("ph", "X") == "X"] + [r[R_TS] for r in requests[:1]]
        origin = windows[0]["t0"] if windows else (min(span_ts) if span_ts else 0.0)
    rel = lambda t: round(t - origin, 4)  # noqa: E731

    steps_all = sorted(metrics)
    if step_range is None:
        win_steps = [w["step"] for w in windows] or steps_all
        if len(win_steps) > 1:
            step_range = (win_steps[1], win_steps[-1])
        else:
            step_range = (win_steps[0], win_steps[0]) if win_steps else (0, 0)

    by_group: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        by_group[str(e.get("group", ""))].append(e)

    # --- trainer loop, weight sync, ranks -----------------------------------------------------------------------
    trainer_events = by_group.get(TRAINER, [])
    loop = synthesize_loop(trainer_events, metrics)
    breakdown = blocking_breakdown(trainer_events, metrics)
    sync_spans: list[dict] = []
    rank_spans: dict[str, list[dict]] = defaultdict(list)
    sync_by_step: dict[int, dict[str, float]] = defaultdict(dict)
    uw_by_step: dict[int, dict] = {}
    for e in trainer_events + by_group.get(TRAINER_WORKERS, []):
        if e.get("ph", "X") != "X":
            continue
        grp, name = e.get("group"), e.get("name")
        a, b = _span(e)
        if grp == TRAINER:
            sync_spans.append({"n": name, "a": rel(a), "b": rel(b), "s": e.get("step"), "args": e.get("args")})
            if isinstance(name, str) and name.startswith("sync.") and e.get("step") is not None:
                sd = sync_by_step[e["step"]]
                sd[name] = sd.get(name, 0.0) + e.get("dur", 0.0)
            if name == "update_weights" and e.get("step") is not None:
                uw_by_step[e["step"]] = e
        else:
            rank_spans[e.get("lane", "rank0")].append(
                {"n": name, "a": rel(a), "b": rel(b), "s": e.get("step"), "args": e.get("args")}
            )
    for lane in rank_spans.values():
        _assign_depth(lane)
    rank_lanes = sorted(rank_spans, key=lambda s: (len(s), s))
    rank_lane = "rank0" if "rank0" in rank_spans else (rank_lanes[0] if rank_lanes else None)
    rank_cls: dict[str, Intervals] = defaultdict(list)
    rank_top: Intervals = []
    for s in rank_spans.get(rank_lane, []) if rank_lane else []:
        cls = mr.RANK_CLASS.get(s["n"])
        if cls:
            rank_cls[cls].append((s["a"] + origin, s["b"] + origin))
        if s["d"] == 0:
            rank_top.append((s["a"] + origin, s["b"] + origin))
    rank_cls_i = {k: IntervalIndex(rank_cls.get(k, [])) for k in ("actor", "logp", "ref", "sync")}
    rank_top_i = IntervalIndex(rank_top)

    # --- rollout replicas ---------------------------------------------------------------------------------------
    reqs_by_rep: dict[int, list[tuple]] = defaultdict(list)
    for r in requests:
        reqs_by_rep[r[R_REP]].append(r)
    rep_ids = sorted(set(reqs_by_rep) | {_replica_index(g) for g in by_group if g.startswith("rollout_replica_")})
    replicas: list[dict] = []
    rep_internal: dict[int, dict] = {}
    for idx in rep_ids:
        g = f"rollout_replica_{idx}"
        reqs = sorted(reqs_by_rep.get(idx, []), key=_end_key)
        ends = [r[R_END] for r in reqs]
        meta: dict[str, Any] = {}
        weights, server, server_ev = [], [], []
        for e in by_group.get(g, []):
            ph = e.get("ph", "X")
            if ph == "M":
                meta.update(e.get("args") or {})
            elif ph == "i" and e.get("name") == "weights":
                weights.append([rel(e["ts"]), (e.get("args") or {}).get("wv")])
            elif ph == "X":
                a, b = _span(e)
                server.append({"n": e["name"], "a": rel(a), "b": rel(b), "args": e.get("args")})
                server_ev.append(e)
        weights.sort(key=lambda w: cast(float, w[0]))
        ivs = replica_intervals(reqs, server_ev)
        in_engine, queued = [], []
        for r in reqs:
            admit = min(r[R_ADMIT] or 0.0, r[R_DUR])
            in_engine.append((r[R_TS] + admit, r[R_END]))
            if admit > GATE_WAIT_MIN:
                queued.append((r[R_TS], r[R_TS] + admit))
        conc = change_points(in_engine)
        queue = change_points(queued)
        rep_internal[idx] = {
            "reqs": reqs,
            "ends": ends,
            "ivs": {k: IntervalIndex(v) for k, v in ivs.items()},
            "conc": conc,
        }
        ct, cn = downsample_series([rel(t) for t in conc[0]], conc[1], MAX_SERIES_POINTS)
        qt, qn = downsample_series([rel(t) for t in queue[0]], queue[1], MAX_SERIES_POINTS)
        replicas.append(
            {
                "group": g,
                "index": idx,
                "meta": meta,
                "server": server,
                "weights": weights,
                "conc": [ct, cn],
                "queue": [qt, qn],
                "ivs": {k: [[rel(x), rel(y)] for x, y in v] for k, v in ivs.items()},
            }
        )

    has_sid = any(r[R_SID] is not None for r in requests)
    has_cached = any(r[R_CACHED] is not None for r in requests)
    has_rid = any(r[R_RID] is not None for r in requests)
    batch_of, batch_meta = infer_batches(requests) if has_sid else ({}, [])
    batches, traj_cols = batch_stats(requests, batch_of, origin) if batch_of else ([], {})
    all_reqs = sorted(requests, key=_end_key)
    all_ends = [r[R_END] for r in all_reqs]

    # rollout devices: tp x nnodes per replica (from the ph=M rollout_replica records; 1 if not printed)
    rep_devices = {
        r["index"]: max(1, int(r["meta"].get("tp") or 1) * int(r["meta"].get("nnodes") or 1)) for r in replicas
    }
    n_devices = sum(rep_devices.values()) or 1

    def stats_of(idx: int, a: float, b: float) -> dict:
        ri = rep_internal[idx]
        return replica_stats(ri["reqs"], ri["ends"], ri["ivs"], ri["conc"], a, b)

    # --- per-step rows ------------------------------------------------------------------------------------------
    rows: list[dict] = []
    tails: dict[int, list[list]] = {}
    sync_phase_names: set[str] = set()
    for w in windows:
        k, a, b, m = w["step"], w["t0"], w["t_next"], w["metrics"]
        win = max(b - a, 1e-9)
        row: dict[str, Any] = {"step": k, "t0": rel(a), "t1": rel(w["t1"]), "tn": rel(b)}
        row.update(_loop_cells(m))
        row["period_s"] = _r(b - a)
        blk = breakdown.get(k)
        if blk:
            row["uw_own_s"] = _r(blk["own"])
            row["uw_prev_s"] = _r(blk["prev"])
            row["uw_uncovered_s"] = _r(blk["uncovered"])
            row["uw_on"] = "; ".join(blk["on"])
        uw = uw_by_step.get(k)
        if uw:
            row["sync_total_s"] = _r(uw["dur"])
            if "rollout_paused" in (uw.get("args") or {}):
                row["rollout_paused_s"] = _r(uw["args"]["rollout_paused"])
        for ph, dur in sync_by_step.get(k, {}).items():
            row[ph] = _r(dur)
            sync_phase_names.add(ph)
        for key, *_ in STEP_COLUMNS:
            if "/" in key and key in m:
                row[key] = _r(m[key], 6)
        if rank_lane:
            row["r_actor_s"] = _r(rank_cls_i["actor"].length(a, b))
            row["r_logp_s"] = _r(rank_cls_i["logp"].length(a, b))
            row["r_ref_s"] = _r(rank_cls_i["ref"].length(a, b))
            row["r_sync_s"] = _r(rank_cls_i["sync"].length(a, b))
            busy = rank_top_i.length(a, b)
            row["r_idle_s"] = _r(win - busy)
            row["r_busy_pct"] = _r(100.0 * busy / win, 2)
        if rep_ids:
            stats = [stats_of(idx, a, b) for idx in rep_ids]
            n = len(stats)
            row["ro_gen_s"] = _r(sum(s["gen_s"] for s in stats) / n)
            row["ro_paused_s"] = _r(sum(s["paused_s"] for s in stats) / n)
            row["ro_idle_s"] = _r(sum(s["idle_s"] for s in stats) / n)
            row["ro_busy_pct"] = _r(sum(s["busy_pct"] for s in stats) / n, 2)
            row["ro_conc"] = _r(sum(s["conc_mean"] for s in stats) / n, 2)
            row["ro_conc_total"] = _r(sum(s["conc_mean"] for s in stats), 2)
            row["ro_req"] = sum(s["requests"] for s in stats)
            row["ro_aborted"] = sum(s["aborted"] for s in stats)
            row["ro_in_tok"] = sum(s["in_tok"] for s in stats)
            row["ro_out_tok"] = sum(s["out_tok"] for s in stats)
            row["ro_tok_s"] = _r(row["ro_out_tok"] / win, 2)
            row["ro_tok_s_rep"] = _r(row["ro_out_tok"] / win / n, 2)
            row["ro_tok_s_dev"] = _r(row["ro_out_tok"] / win / n_devices, 2)
            row["ro_out_tok_dev"] = _r(row["ro_out_tok"] / n_devices, 1)
            sel = _sel(all_reqs, all_ends, a, b)
            if sel:
                ends = [r[R_END] for r in sel]
                row["ro_tail_s"] = _r(ends[-1] - (quantile(ends, 0.9) or ends[-1]))
            tails[k] = [
                [
                    r[R_REP],
                    rel(r[R_TS]),
                    round(r[R_DUR], 4),
                    r[R_FIRST],
                    r[R_ADMIT],
                    r[R_IN],
                    r[R_OUT],
                    r[R_STOP],
                    r[R_WV],
                    r[R_SID],
                ]
                for r in reversed(sel[-TAIL_PER_STEP:])
            ]
        rows.append(row)
    # steps with metrics but no timeline anchor (e.g. VERL_TPU_TIMELINE unset): metrics-only rows
    have = {r["step"] for r in rows}
    for k in steps_all:
        if k in have or "timing_s/step" not in metrics[k]:
            continue
        m = metrics[k]
        row = {"step": k, **_loop_cells(m)}
        for key, *_ in STEP_COLUMNS:
            if "/" in key and key in m:
                row[key] = _r(m[key], 6)
        rows.append(row)
    rows.sort(key=lambda r: r["step"])

    # --- per-replica summaries over the whole run and over the summary step range --------------------------------
    win_by_step = {w["step"]: w for w in windows}
    ranges = {}
    if windows:
        ranges["all"] = (windows[0]["t0"], windows[-1]["t_next"])
        lo, hi = step_range
        in_rng = [w for w in windows if lo <= w["step"] <= hi]
        if in_rng:
            ranges["range"] = (in_rng[0]["t0"], in_rng[-1]["t_next"])
    elif all_reqs:
        ranges["all"] = (min(r[R_TS] for r in all_reqs), all_ends[-1] + 1e-6)
    for rep in replicas:
        idx = rep["index"]
        rep["stats"] = {name: stats_of(idx, a, b) for name, (a, b) in ranges.items()}
        for st in rep["stats"].values():
            st["devices"] = rep_devices[idx]
            st["tok_s_dev"] = _r(st["tok_s"] / rep_devices[idx], 2)
            st["out_tok_dev"] = _r(st["out_tok"] / rep_devices[idx], 1)

    # --- trajectories (only when requests carry a session id) ---------------------------------------------------
    trajectories = []
    if has_sid:
        by_sid: dict[str, list[tuple]] = defaultdict(list)
        for r in requests:
            if r[R_SID]:
                by_sid[r[R_SID]].append(r)
        for sid, rs in by_sid.items():
            t_a = min(r[R_TS] for r in rs)
            t_b = max(r[R_END] for r in rs)
            trajectories.append(
                [
                    sid,
                    len(rs),
                    rel(t_a),
                    round(t_b - t_a, 3),
                    round(sum(r[R_DUR] for r in rs), 3),
                    sum(r[R_OUT] or 0 for r in rs),
                    sorted({r[R_REP] for r in rs}),
                ]
            )
        trajectories.sort(key=lambda x: -cast(float, x[3]))

    # --- HBM ----------------------------------------------------------------------------------------------------
    hbm: dict[str, list] = defaultdict(lambda: [[], [], None])
    for e in events:
        if e.get("ph") == "C" and e.get("name") == "hbm":
            args = e.get("args") or {}
            used = args.get("used") or []
            if not used:
                continue
            h = hbm[e.get("group", "?")]
            h[0].append(rel(e["ts"]))
            h[1].append(round(max(used), 2))
            h[2] = args.get("cap")
    hbm_out = {}
    for g, (ts, vs, cap) in hbm.items():
        order = sorted(range(len(ts)), key=ts.__getitem__)
        hbm_out[g] = {"t": [ts[i] for i in order], "v": [vs[i] for i in order], "cap": cap}

    for s in loop:
        s["a"], s["b"] = rel(s["a"]), rel(s["b"])
    n_abort = sum(1 for r in requests if r[R_STOP] == "abort")
    sync_cols = [p for p in SYNC_PHASE_ORDER if p in sync_phase_names] + sorted(
        sync_phase_names - set(SYNC_PHASE_ORDER)
    )
    out = {
        "label": label,
        "source": source,
        "origin": origin,
        "range": list(step_range),
        "steps": rows,
        "windows": {k: [rel(w["t0"]), rel(w["t1"]), rel(w["t_next"])] for k, w in win_by_step.items()},
        "sync_cols": sync_cols,
        "loop": loop,
        "sync": sync_spans,
        "ranks": {k: rank_spans[k] for k in rank_lanes},
        "rank_lane": rank_lane,
        "replicas": replicas,
        "tails": tails,
        "trajectories": trajectories[:200],
        "batches": batches,
        "traj_cols": traj_cols,
        "batch_doc": BATCH_DOC,
        "agent": agent_breakdown(aspans, requests, windows, origin) if aspans else None,
        "n_trajectories": len(trajectories),
        "hbm": hbm_out,
        "info": {
            "n_events": len(events) + len(requests),
            "n_requests": len(requests),
            "n_aborted": n_abort,
            "n_replicas": len(rep_ids),
            "n_rollout_devices": n_devices if rep_ids else 0,
            "n_steps": len(rows),
            "n_agent_events": agent_n,
            "has_sid": has_sid,
            "has_cached": has_cached,
            "has_rid": has_rid,
            "has_timeline": bool(windows),
        },
    }
    if with_requests:
        out["req"] = request_table(
            all_reqs,
            origin,
            with_sid=has_sid,
            with_rid=has_rid and not has_sid,
            with_cached=has_cached,
            batch_of=batch_of,
        )
    if with_requests and aspans:
        out["agent_spans"] = agent_table(aspans, origin)
    out["_batch_of"] = batch_of  # for the served mode's shards; dropped before serialisation
    out["_agent_spans"] = aspans
    return out


def column_specs() -> dict:
    return {
        "steps": [list(c) for c in STEP_COLUMNS],
        "groups": COLUMN_GROUPS,
        "replica": {k: list(v) for k, v in REPLICA_STAT_DOCS.items()},
    }


def build_page(runs: list[dict], template: Optional[str] = None) -> str:
    if template is None:
        with open(TEMPLATE) as f:
            template = f.read()
    if EMBED_TAG not in template:
        raise ValueError("explorer.html has no empty rx-data <script> tag to fill")
    payload = {"runs": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs], "columns": column_specs()}
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False, default=str).replace("</", "<\\/")
    return template.replace(EMBED_TAG, f'<script id="rx-data" type="application/json">{data}</script>', 1)


def load_run(path: str, label: Optional[str] = None, step_range: Optional[tuple[int, int]] = None) -> dict:
    with sys.stdin if path == "-" else open(path, errors="replace") as fh:
        events, metrics, _ = mr.parse_log_lines(fh)
    return build_run(events, metrics, label or os.path.basename(path), os.path.abspath(path), step_range)


def _split_runs(argv: list[str]) -> tuple[list[tuple[str, Optional[str]]], list[str]]:
    """Pair every log path with the ``--label`` that follows it; return (runs, remaining args)."""
    runs: list[tuple[str, Optional[str]]] = []
    rest: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--label" or arg.startswith("--label="):
            value = arg.split("=", 1)[1] if "=" in arg else (argv[i + 1] if i + 1 < len(argv) else None)
            if value is None or not runs:
                raise SystemExit("--label must follow a log file")
            runs[-1] = (runs[-1][0], value)
            i += 1 if "=" in arg else 2
            continue
        if arg in ("-o", "--output", "--steps", "--template", "--serve-dir", "--run", "--interval", "--state-dir"):
            rest += argv[i : i + 2]
            i += 2
            continue
        if arg.startswith("-") and arg != "-":
            rest.append(arg)
        else:
            runs.append((arg, None))
        i += 1
    return runs, rest


def main(argv: Optional[list[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", help="output HTML file (single self-contained page)")
    ap.add_argument("--serve-dir", help="served mode: write a page + per-step shards here and update incrementally")
    ap.add_argument("--run", action="append", default=[], metavar="LABEL=LOG", help="served mode: a run (repeat)")
    ap.add_argument(
        "--state-dir",
        help="served mode: parser state, outside the served dir (default: $VERL_EXPLORER_STATE_DIR/<serve-dir name> "
        "or ~/.cache/verl_explorer_state/<serve-dir name>)",
    )
    ap.add_argument("--watch", action="store_true", help="served mode: keep updating every --interval seconds")
    ap.add_argument("--interval", type=float, default=180.0, help="served mode: seconds between updates")
    ap.add_argument("--steps", help="step range for means/medians, e.g. 2-44 (default: all but the first step)")
    ap.add_argument("--template", default=TEMPLATE)
    ap.usage = (
        "%(prog)s runA.log [--label A] [runB.log [--label B] ...] -o explorer.html [--steps 2-44]\n"
        "       %(prog)s --serve-dir DIR --run A=a.log [--run B=b.log ...] [--watch [--interval 180]] [--steps 2-44]"
    )
    runs, rest = _split_runs(argv)
    args = ap.parse_args(rest)
    if args.serve_dir:
        from verl_hardware_plugin.accelerators.tpu.profilers import explorer_serve

        args.run += [f"{label}={path}" if label else path for path, label in runs]
        return explorer_serve.serve_main(args)
    if not args.output:
        ap.error("give -o/--output (single page) or --serve-dir (served mode)")
    if not runs:
        ap.error("give at least one job log")
    step_range = mr.parse_step_range(args.steps) if args.steps else None
    built = [load_run(path, label, step_range) for path, label in runs]
    with open(args.template) as f:
        template = f.read()
    html = build_page(built, template)
    with open(args.output, "w") as f:
        f.write(html)
    for r in built:
        print(
            f"{r['label']}: {r['info']['n_steps']} steps, {r['info']['n_requests']} requests, "
            f"{r['info']['n_replicas']} replicas",
            file=sys.stderr,
        )
    print(f"wrote {args.output} ({len(html) / 1e6:.1f} MB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
