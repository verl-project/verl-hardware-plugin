# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for ``profilers.agent_trajectories``: per-turn / per-tool / per-trajectory times from timeline spans."""

import json

import pytest

from verl_hardware_plugin.accelerators.tpu.profilers import agent_trajectories, timeline

RID = "session-sample-3-rollout-7-0123abcd"


def _req(ts, dur, rid=RID, *, first=0.5, admit=0.1, n_in=100, cached=None, out=11, stop="stop", wv=4, replica=2):
    args = {"admit": admit, "first": first, "out": out, "stop": stop, "wv": wv, "in": n_in, "rid": rid}
    if cached is not None:
        args["cached"] = cached
    group = f"rollout_replica_{replica}"
    return {"name": "request", "group": group, "lane": "requests", "ts": ts, "dur": dur, "args": args}


def _agent(name, ts, dur, rid=RID, **args):
    return {"name": name, "group": "agent", "lane": rid, "ts": ts, "dur": dur, "args": args}


def _line(event: dict) -> str:
    return "(TPUvLLMHttpServer pid=1, ip=10.0.0.1) " + timeline.MARKER + json.dumps(event, separators=(",", ":"))


REQUESTS_ONLY = [
    _req(10.0, 2.0, n_in=100, cached=0, out=11),
    # turn 2 is aborted by a weight sync after 1 s and resumed 3 s later under the same rid
    _req(14.0, 1.0, n_in=150, cached=96, out=5, stop="abort"),
    _req(18.0, 2.0, n_in=155, cached=150, out=21, wv=5, replica=4),
    _req(23.0, 1.0, n_in=200, cached=176, out=6),
    _req(11.0, 1.0, rid="session-sample-3-rollout-8-ffff", n_in=100, cached=96, out=3),
]


def test_turns_are_rebuilt_from_request_spans_and_aborts_are_merged():
    trajs = agent_trajectories.build_trajectories(REQUESTS_ONLY)
    assert [tr["rid"] for tr in trajs] == [RID, "session-sample-3-rollout-8-ffff"]
    tr = trajs[0]
    assert (tr["group"], tr["stream"], tr["num_turns"], tr["wv"]) == (3, 7, 3, 4)
    t1, t2, t3 = tr["turns"]
    assert (t1["model_s"], t1["tool_s"]) == (2.0, 2.0)  # tool time = gap to the next turn without agent spans
    # turn 2 = aborted request + its resumption: 14.0 -> 20.0, 3 s paused, generated tokens added up
    assert (t2["start"], t2["end"], t2["resumes"], t2["paused_s"], t2["out"]) == (14.0, 20.0, 1, 3.0, 26)
    assert (t2["stop"], t2["wv_end"], t2["tool_s"]) == ("stop", 5, 3.0)
    assert t3["tool_s"] == 0.0  # last turn: no next request
    assert tr["total_s"] == pytest.approx(14.0) and tr["cached"] == 0 + 96 + 176


def test_agent_spans_split_the_gap_into_tool_calls_and_add_phases():
    events = REQUESTS_ONLY + [
        _agent("trajectory", 5.0, 25.0, reward=1.0, termination="finished", sample_index=3),
        _agent("sandbox", 5.0, 3.0),
        _agent("setup", 8.0, 1.5),
        _agent("agent", 9.5, 15.0),
        _agent("reward", 24.5, 5.5),
        _agent("tool", 12.2, 0.5, turn=1, tool="stateful_shell", status="ok"),
        _agent("tool", 12.8, 0.7, turn=1, tool="str_replace_editor", status="ok"),
        _agent("tool", 20.1, 2.5, turn=2, tool="stateful_shell", status="timeout"),
    ]
    tr = agent_trajectories.build_trajectories(events)[0]
    assert (tr["start"], tr["end"], tr["reward"], tr["termination"]) == (5.0, 30.0, 1.0, "finished")
    assert tr["phases"] == {"sandbox": 3.0, "setup": 1.5, "agent": 15.0, "reward": 5.5}
    t1, t2, _ = tr["turns"]
    assert [x["tool"] for x in t1["tools"]] == ["stateful_shell", "str_replace_editor"]
    assert t1["tool_s"] == pytest.approx(1.2) and t1["other_s"] == pytest.approx(0.8)  # gap 2.0 = 1.2 tools + 0.8
    assert t2["tool_s"] == pytest.approx(2.5) and tr["num_tool_calls"] == 3
    summary = agent_trajectories.text_summary([tr])
    assert "stateful_shell" in summary and "timeout=1" in summary and "phase: reward" in summary


def test_waterfall_and_trace_records():
    trajs = agent_trajectories.build_trajectories(REQUESTS_ONLY)
    records = agent_trajectories.to_waterfall_records(trajs, run_name="run")
    meta, *rest = records
    assert meta["type"] == "benchmark_meta" and meta["total_trajectories"] == 2 and meta["batch_policy_versions"] == [4]
    turns = [r for r in rest if r["type"] == "turn" and r["traj_id"] == RID]
    assert [r["turn"] for r in turns] == [1, 2, 3] and turns[0]["start_time_s"] == 0.0
    assert (turns[1]["group_idx"], turns[1]["stream_idx"], turns[1]["resumes"]) == (3, 7, 1)
    assert turns[0]["tpot_ms"] == pytest.approx(150.0)  # (2.0 - 0.5) s / 10 tokens
    trace = agent_trajectories.to_trace_records(trajs)
    assert [(t["group"], t["stream"]) for t in trace] == [(0, 0), (0, 1)]
    first = trace[0]
    assert first["out_lens"] == [11, 26, 6] and first["prompt_len"] == 100
    assert first["obs_lens"] == [150 - 100 - 11, 200 - 150 - 26, 0] and first["tool_times"] == [2.0, 3.0, 0.0]


def test_cli_reads_a_job_log(tmp_path, capsys):
    log = tmp_path / "job.log"
    log.write_text("\n".join(_line(e) for e in REQUESTS_ONLY) + "\nunrelated line\n")
    waterfall, trace = tmp_path / "w.jsonl", tmp_path / "t.jsonl"
    argv = [str(log), "--trajectories", str(waterfall), "--trace", str(trace), "--steps", "4"]
    assert agent_trajectories.main(argv) == 0
    out = capsys.readouterr().out
    assert "2 trajectories, 4 turns" in out and "turns 2+" in out
    assert len(trace.read_text().splitlines()) == 2 and waterfall.read_text().startswith('{"type":"benchmark_meta"')
    assert agent_trajectories.main([str(log), "--steps", "9-10"]) == 1  # nothing in that range


def test_turns_are_grouped_by_session_id_when_rids_differ_per_turn():
    """verl gives every turn a fresh vLLM request id; ``sid`` (the uni-agent session id) ties the turns together."""
    events = []
    for i, r in enumerate(REQUESTS_ONLY):
        r = json.loads(json.dumps(r))
        r["args"]["sid"] = r["args"]["rid"]
        r["args"]["rid"] = f"uuid-{i}"
        events.append(r)
    events.append(_req(30.0, 1.0, rid="uuid-legacy"))  # span without sid (older plugin): its own trajectory
    trajs = agent_trajectories.build_trajectories(events)
    assert [tr["rid"] for tr in trajs] == [RID, "session-sample-3-rollout-8-ffff", "uuid-legacy"]
    tr = trajs[0]
    assert (tr["group"], tr["stream"], tr["num_turns"]) == (3, 7, 3)
    assert [t["rids"] for t in tr["turns"]] == [["uuid-0"], ["uuid-1", "uuid-2"], ["uuid-3"]]
    assert tr["turns"][1]["resumes"] == 1
