# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Rebuild every agent trajectory of a ``VERL_TPU_TIMELINE=1`` run: per-turn, per-tool-call and per-trajectory times.

The vLLM rollout server prints one ``request`` span per ``generate`` call (see ``profilers/timeline.py``), tagged with
the vLLM request id (``rid``) and the caller's session id (``sid``). uni-agent uses its gateway session id
(``session-sample-<i>-rollout-<j>-<uuid>``) as the caller id of every turn of a trajectory, so grouping the request
spans by ``sid`` gives each trajectory's turns. (verl's ``LLMServerClient`` passes a fresh uuid per turn as the vLLM
request id, so ``rid`` alone only groups turns under ``rollout.full_determinism`` or in logs rewritten by
``remap_rids.py``; spans without ``sid``, from plugins before this change, fall back to ``rid``.) Per turn: queueing
at the submission gate, time to first token, decode time, prompt / cached / generated tokens and the replica that
served it. The gap between two turns is the time the agent spent outside the model
(tool calls, environment, gateway). When the agent framework also prints ``agent`` spans (uni-agent with
``DEBUG_INFERENCE_LOGS=1``), those gaps are split into the individual tool calls, and each trajectory gets its sandbox
startup, setup, agent loop and reward phases.

A ``request`` that a weight sync aborted (``stop=abort``) is resumed by verl under the same ``rid``; the resumed
request is merged into the same turn (``resumes`` counts them, ``paused_s`` is the time between the two).

Outputs:

* ``--summary`` (default): text summary of turn / tool / trajectory latencies, prefix-cache hit rates and the slowest
  trajectories.
* ``--trajectories out.jsonl``: turn + trajectory records in the format of vllm-torchtpu's agentic benchmark
  (``scripts/vllm/benchmarking/agentic_benchmark``), so ``visualize_trajectories.py out.jsonl -o waterfall.html``
  draws the RL run's trajectory waterfall.
* ``--trace out.jsonl``: the measured trajectories as a ``benchmark_agentic.py --trace-file`` (prompt / output /
  observation lengths and tool times per turn), to replay the RL rollout workload against a standalone vLLM server.

Examples::

    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.agent_trajectories job.log --steps 2-44 \\
        --trajectories trajectories.jsonl --trace trace.jsonl
"""

import argparse
import gzip
import json
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Optional

from verl_hardware_plugin.accelerators.tpu.profilers.make_report import parse_log_lines, parse_step_range

AGENT_GROUP = "agent"
TRAJECTORY_PHASES = ("sandbox", "setup", "agent", "reward")
_RID_RE = re.compile(r"session-sample-(\d+)-rollout-(\d+)-")


def _pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, max(0, round(q / 100.0 * (len(values) - 1))))]


def _group_stream(rid: str) -> tuple[Optional[int], Optional[int]]:
    m = _RID_RE.search(rid or "")
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def build_trajectories(events: Iterable[dict]) -> list[dict]:
    """Group request spans (and optional ``agent`` spans) by trajectory id into trajectories with per-turn records.

    The trajectory id of a request span is its ``sid`` (caller session id) when present, else its ``rid``.

    Returns:
        One dict per trajectory, sorted by start time, with a ``turns`` list. Times are epoch seconds.
    """
    requests: dict[str, list[dict]] = defaultdict(list)
    agent: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        a = e.get("args") or {}
        if e.get("name") == "request" and (a.get("sid") or a.get("rid")) is not None:
            requests[str(a.get("sid") or a["rid"])].append(e)
        elif e.get("group") == AGENT_GROUP and e.get("lane"):
            agent[str(e["lane"])].append(e)

    trajectories = []
    for rid in sorted(set(requests) | set(agent)):
        reqs = sorted(requests.get(rid, []), key=lambda r: r["ts"])
        turns: list[dict] = []
        for r in reqs:
            a = r.get("args") or {}
            end = r["ts"] + r["dur"]
            out = int(a.get("out") or 0)
            if turns and turns[-1]["stop"] == "abort":
                # verl resumes a request aborted by a weight sync under the same rid: same turn.
                t = turns[-1]
                t["paused_s"] += max(0.0, r["ts"] - t["end"])
                t["resumes"] += 1
                t["end"] = end
                t["decode_s"] += max(0.0, r["dur"] - float(a.get("first") or 0.0))
                t["out"] += out
                t["stop"] = a.get("stop") or "none"
                t["wv_end"] = a.get("wv")
                t["rids"].append(a.get("rid"))
                continue
            first = float(a.get("first") or 0.0)
            turns.append(
                {
                    "start": r["ts"],
                    "end": end,
                    "queue_s": float(a.get("admit") or 0.0),
                    "ttft_s": first,
                    "decode_s": max(0.0, r["dur"] - first),
                    "in": int(a.get("in") or 0),
                    "cached": a.get("cached"),
                    "out": out,
                    "stop": a.get("stop") or "none",
                    "replica": r.get("group"),
                    "wv": a.get("wv"),
                    "wv_end": a.get("wv"),
                    "resumes": 0,
                    "paused_s": 0.0,
                    "rids": [a.get("rid")],
                }
            )

        spans = sorted(agent.get(rid, []), key=lambda s: s["ts"])
        tools_by_turn: dict[int, list[dict]] = defaultdict(list)
        agent_turns: dict[int, dict] = {}
        phases: dict[str, float] = {}
        traj_span = None
        for s in spans:
            a = s.get("args") or {}
            if s["name"] == "tool":
                tools_by_turn[int(a.get("turn", 0))].append(
                    {"tool": a.get("tool"), "status": a.get("status"), "start": s["ts"], "dur": s["dur"]}
                )
            elif s["name"] == "turn":
                agent_turns[int(a.get("turn", 0))] = s
            elif s["name"] in TRAJECTORY_PHASES:
                phases[s["name"]] = phases.get(s["name"], 0.0) + s["dur"]
            elif s["name"] == "trajectory":
                traj_span = s

        for i, t in enumerate(turns):
            t["turn"] = i + 1
            t["model_s"] = t["end"] - t["start"]
            t["tools"] = tools_by_turn.get(i + 1, [])
            if t["tools"]:
                t["tool_s"] = sum(x["dur"] for x in t["tools"])
            elif i + 1 < len(turns):
                t["tool_s"] = max(0.0, turns[i + 1]["start"] - t["end"])
            else:
                t["tool_s"] = 0.0
            # Agent-side time outside the model and the tools (gateway, prompt rendering, scheduling).
            nxt = turns[i + 1]["start"] if i + 1 < len(turns) else None
            t["other_s"] = max(0.0, nxt - t["end"] - t["tool_s"]) if nxt is not None else 0.0

        group, stream = _group_stream(rid)
        ta = (traj_span or {}).get("args") or {}
        if traj_span is not None:
            start, end = traj_span["ts"], traj_span["ts"] + traj_span["dur"]
        elif turns:
            start, end = turns[0]["start"], turns[-1]["end"] + turns[-1]["tool_s"]
        else:
            continue
        trajectories.append(
            {
                "rid": rid,
                "group": group if group is not None else ta.get("sample_index"),
                "stream": stream,
                "start": start,
                "end": end,
                "total_s": end - start,
                "turns": turns,
                "num_turns": len(turns),
                "model_s": sum(t["model_s"] for t in turns),
                "tool_s": sum(t["tool_s"] for t in turns),
                "queue_s": sum(t["queue_s"] for t in turns),
                "paused_s": sum(t["paused_s"] for t in turns),
                "num_tool_calls": sum(len(t["tools"]) for t in turns),
                "in": sum(t["in"] for t in turns),
                "cached": sum(t["cached"] or 0 for t in turns),
                "out": sum(t["out"] for t in turns),
                "wv": turns[0]["wv"] if turns else None,
                "phases": phases,
                "reward": ta.get("reward"),
                "termination": ta.get("termination"),
                "instance_id": ta.get("instance_id"),
                "has_agent_spans": bool(spans),
            }
        )
    trajectories.sort(key=lambda tr: tr["start"])
    return trajectories


def filter_steps(trajectories: list[dict], steps: Optional[tuple[int, int]]) -> list[dict]:
    """Keep trajectories whose first turn was generated with a weight version in ``steps`` (inclusive)."""
    if steps is None:
        return trajectories
    lo, hi = steps
    return [tr for tr in trajectories if tr["wv"] is not None and lo <= int(tr["wv"]) <= hi]


def _row(name: str, values: list[float], scale: float = 1.0, unit: str = "s") -> str:
    if not values:
        return f"  {name:<34} n=0"
    v = [x * scale for x in values]
    return (
        f"  {name:<34} n={len(v):<7} mean={statistics.fmean(v):9.3f}{unit}  p50={_pct(v, 50):9.3f}{unit}  "
        f"p90={_pct(v, 90):9.3f}{unit}  p99={_pct(v, 99):9.3f}{unit}  max={max(v):9.3f}{unit}"
    )


def _hit(cached: float, prompt: float) -> str:
    return f"{100.0 * cached / prompt:5.1f}%" if prompt else "  n/a"


def text_summary(trajectories: list[dict], top: int = 10) -> str:
    """Per-turn, per-tool-call and per-trajectory latency summary plus prefix-cache hit rates."""
    turns = [t for tr in trajectories for t in tr["turns"]]
    tools = [x for t in turns for x in t["tools"]]
    out = [f"{len(trajectories)} trajectories, {len(turns)} turns, {len(tools)} timed tool calls"]
    if not turns:
        return "\n".join(out)

    out.append("\nPer turn (one model call; tool time = tool spans, or the gap to the next turn):")
    out.append(_row("model time (submit -> last token)", [t["model_s"] for t in turns]))
    out.append(_row("  queue at submission gate", [t["queue_s"] for t in turns]))
    out.append(_row("  time to first token", [t["ttft_s"] for t in turns]))
    out.append(_row("  decode", [t["decode_s"] for t in turns]))
    tpot = [t["decode_s"] / (t["out"] - 1) for t in turns if t["out"] > 1]
    out.append(_row("  TPOT", tpot, 1000.0, "ms"))
    out.append(_row("prompt tokens", [t["in"] for t in turns], unit=""))
    out.append(_row("generated tokens", [t["out"] for t in turns], unit=""))
    out.append(_row("tool / env time after the turn", [t["tool_s"] for t in turns if t["turn"] < len(turns)]))
    out.append(_row("agent overhead (not model, not tool)", [t["other_s"] for t in turns if t["other_s"] > 0]))
    resumed = [t for t in turns if t["resumes"]]
    paused = sum(t["paused_s"] for t in resumed)
    out.append(f"  turns resumed after a weight-sync abort: {len(resumed)} ({paused:.1f}s paused)")

    if tools:
        out.append("\nPer tool call:")
        by_tool: dict[str, list[float]] = defaultdict(list)
        for x in tools:
            by_tool[str(x["tool"])].append(x["dur"])
        for name, durs in sorted(by_tool.items(), key=lambda kv: -sum(kv[1])):
            out.append(_row(name, durs))
        bad: dict[str, int] = defaultdict(int)
        for x in tools:
            if x["status"] not in (None, "ok"):
                bad[str(x["status"])] += 1
        if bad:
            out.append("  non-ok statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(bad.items())))

    out.append("\nPer trajectory:")
    out.append(_row("total", [tr["total_s"] for tr in trajectories]))
    out.append(_row("  model (sum of turns)", [tr["model_s"] for tr in trajectories]))
    out.append(_row("  tools / env (sum)", [tr["tool_s"] for tr in trajectories]))
    for phase in TRAJECTORY_PHASES:
        vals = [tr["phases"][phase] for tr in trajectories if phase in tr["phases"]]
        if vals:
            out.append(_row(f"  phase: {phase}", vals))
    out.append(_row("turns", [tr["num_turns"] for tr in trajectories], unit=""))
    out.append(_row("generated tokens", [tr["out"] for tr in trajectories], unit=""))

    with_cached = [t for t in turns if t["cached"] is not None]
    if with_cached:
        out.append("\nPrefix cache (cached prompt tokens / prompt tokens):")

        def rate(sel) -> str:
            ts = [t for t in with_cached if sel(t)]
            return _hit(sum(t["cached"] for t in ts), sum(t["in"] for t in ts))

        out.append(
            f"  all turns {rate(lambda t: True)}   turn 1 {rate(lambda t: t['turn'] == 1)}"
            f"   turns 2+ {rate(lambda t: t['turn'] > 1)}"
        )
        by_replica: dict[str, list[dict]] = defaultdict(list)
        for t in with_cached:
            by_replica[str(t["replica"])].append(t)
        rates = [
            (rep, sum(t["cached"] for t in ts), sum(t["in"] for t in ts))
            for rep, ts in sorted(by_replica.items(), key=lambda kv: int(re.sub(r"\D", "", kv[0]) or 0))
        ]
        per_replica = "  ".join(f"{rep.rsplit('_', 1)[-1]}:{_hit(c, p).strip()}" for rep, c, p in rates)
        out.append("  per replica: " + per_replica)
    else:
        out.append("\nPrefix cache: no 'cached' field in the request spans (plugin older than this change?)")

    out.append(f"\nSlowest {min(top, len(trajectories))} trajectories:")
    for tr in sorted(trajectories, key=lambda tr: -tr["total_s"])[:top]:
        phases = " ".join(f"{k}={v:.1f}s" for k, v in tr["phases"].items())
        out.append(
            f"  {tr['rid'][:60]:<60} total={tr['total_s']:7.1f}s turns={tr['num_turns']:3d} "
            f"model={tr['model_s']:7.1f}s "
            f"queue={tr['queue_s']:6.1f}s tools={tr['tool_s']:6.1f}s paused={tr['paused_s']:5.1f}s out={tr['out']:6d} "
            f"{phases}"
        )
    return "\n".join(out)


def to_waterfall_records(trajectories: list[dict], run_name: str = "") -> list[dict]:
    """Records for vllm-torchtpu's ``agentic_benchmark/visualize_trajectories.py`` (times relative to the first)."""
    if not trajectories:
        return []
    t0 = min(tr["start"] for tr in trajectories)
    batches = sorted({int(tr["wv"]) for tr in trajectories if tr["wv"] is not None})
    batch_idx = {wv: i for i, wv in enumerate(batches)}
    launch: dict[int, float] = {}
    for tr in trajectories:
        if tr["wv"] is not None:
            b = batch_idx[int(tr["wv"])]
            launch[b] = min(launch.get(b, float("inf")), tr["start"] - t0)
    records: list[dict[str, Any]] = [
        {
            "type": "benchmark_meta",
            "run_name": run_name,
            "num_batches": len(batches),
            "total_trajectories": len(trajectories),
            "total_turns": sum(tr["num_turns"] for tr in trajectories),
            "total_duration_sec": round(max(tr["end"] for tr in trajectories) - t0, 3),
            "batch_launch_times": [round(launch[b], 3) for b in sorted(launch)],
            "batch_policy_versions": batches,
        }
    ]
    for tr in trajectories:
        b = batch_idx.get(int(tr["wv"]), 0) if tr["wv"] is not None else 0
        common = {
            "traj_id": tr["rid"],
            "batch_idx": b,
            "group_idx": tr["group"] if tr["group"] is not None else 0,
            "stream_idx": tr["stream"] if tr["stream"] is not None else 0,
        }
        records.append(
            {
                "type": "trajectory",
                **common,
                "num_turns": tr["num_turns"],
                "start_time_s": round(tr["start"] - t0, 4),
                "end_time_s": round(tr["end"] - t0, 4),
                "total_time_s": round(tr["total_s"], 4),
                "model_time_s": round(tr["model_s"], 4),
                "tool_time_s": round(tr["tool_s"], 4),
                "prompt_tokens": tr["turns"][0]["in"] if tr["turns"] else 0,
                "output_tokens": tr["out"],
                "reward": tr["reward"],
                "phases": {k: round(v, 4) for k, v in tr["phases"].items()},
                "success": all(t["stop"] != "abort" for t in tr["turns"]),
            }
        )
        for t in tr["turns"]:
            records.append(
                {
                    "type": "turn",
                    **common,
                    "turn": t["turn"],
                    "num_turns": tr["num_turns"],
                    "start_time_s": round(t["start"] - t0, 4),
                    "end_time_s": round(t["end"] - t0, 4),
                    "model_time_s": round(t["model_s"], 4),
                    "tool_time_s": round(t["tool_s"], 4),
                    "prompt_tokens": t["in"],
                    "cached_tokens": t["cached"],
                    "output_tokens": t["out"],
                    "queue_ms": round(t["queue_s"] * 1000, 2),
                    "ttft_ms": round(t["ttft_s"] * 1000, 2),
                    "tpot_ms": round(t["decode_s"] * 1000 / (t["out"] - 1), 3) if t["out"] > 1 else None,
                    "total_time_ms": round(t["model_s"] * 1000, 2),
                    "replica": t["replica"],
                    "policy_version": t["wv"],
                    "resumes": t["resumes"],
                    "tools": [
                        {"tool": x["tool"], "status": x["status"], "dur_s": round(x["dur"], 4)} for x in t["tools"]
                    ],
                    "success": t["stop"] != "abort",
                }
            )
    return records


def to_trace_records(trajectories: list[dict]) -> list[dict]:
    """``benchmark_agentic.py --trace-file`` lines: one per trajectory, grouped by (policy version, sample)."""

    def key(tr: dict) -> tuple[int, int]:
        return (-1 if tr["wv"] is None else int(tr["wv"]), -1 if tr["group"] is None else int(tr["group"]))

    group_of = {k: i for i, k in enumerate(sorted({key(tr) for tr in trajectories}))}
    streams: dict[int, int] = defaultdict(int)
    out = []
    for tr in sorted(trajectories, key=lambda tr: (*key(tr), tr["stream"] or 0)):
        turns = tr["turns"]
        if not turns:
            continue
        g = group_of[key(tr)]
        obs = [max(0, turns[i + 1]["in"] - turns[i]["in"] - turns[i]["out"]) for i in range(len(turns) - 1)]
        out.append(
            {
                "group": g,
                "stream": streams[g],
                "prompt_len": turns[0]["in"],
                "out_lens": [t["out"] for t in turns],
                "obs_lens": obs + [0],
                "tool_times": [round(t["tool_s"], 4) for t in turns],
            }
        )
        streams[g] += 1
    return out


def _read_lines(path: str) -> Iterable[str]:
    if path == "-":
        yield from sys.stdin
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        yield from fh


def _write_jsonl(path: str, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="Ray job log of a VERL_TPU_TIMELINE=1 run (.gz ok, '-' for stdin)")
    ap.add_argument("--steps", help="only trajectories started with weight versions in this range, e.g. 2-44")
    ap.add_argument("--trajectories", help="write turn + trajectory records (agentic_benchmark waterfall format)")
    ap.add_argument("--trace", help="write a benchmark_agentic.py --trace-file of the measured trajectories")
    ap.add_argument("--run-name", default="", help="run name shown in the waterfall")
    ap.add_argument("--top", type=int, default=10, help="number of slowest trajectories to list")
    ap.add_argument("--no-summary", action="store_true", help="do not print the text summary")
    args = ap.parse_args(argv)

    events, _, _ = parse_log_lines(_read_lines(args.log))
    trajectories = filter_steps(build_trajectories(events), parse_step_range(args.steps) if args.steps else None)
    if not trajectories:
        print("no request spans with a request id ('rid') found (plugin without this change?)", file=sys.stderr)
        return 1
    if args.trajectories:
        _write_jsonl(args.trajectories, to_waterfall_records(trajectories, args.run_name or args.log))
    if args.trace:
        _write_jsonl(args.trace, to_trace_records(trajectories))
    if not args.no_summary:
        print(text_summary(trajectories, top=args.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
