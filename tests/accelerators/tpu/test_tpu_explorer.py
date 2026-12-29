# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests for the RL perf explorer page builder (``profilers/explorer.py``) on a small synthetic job log."""

import json

import pytest

from verl_hardware_plugin.accelerators.tpu.profilers import explorer, make_report, timeline


def _line(prefix: str, **event) -> str:
    return f"\x1b[36m({prefix} pid=1, ip=10.0.0.1)\x1b[0m {timeline.MARKER}" + json.dumps(event, separators=(",", ":"))


def _req(group: str, ts: float, dur: float, **args) -> str:
    base = {"admit": 0.0, "first": 1.0, "out": 10, "in": 100, "stop": "stop", "wv": 0}
    return _line(
        "TPUvLLMHttpServer", name="request", group=group, lane="requests", ts=ts, dur=dur, args={**base, **args}
    )


def _step(k: int, **m: float) -> str:
    return f"(TaskRunnerV1 pid=1) step:{k} - " + " - ".join(f"{key}:{v}" for key, v in m.items())


R0, R1 = "rollout_replica_0", "rollout_replica_1"
# Step 1: [101, 201] (ends at update_weights start 200 + timing_s/update_weights 1.0; the async sync span runs to 208).
# Step 2: [201.5, 231.5], then 10 s of testing -> its window ends at 241.5.
LOG = [
    _line(
        "TPUvLLMHttpServer",
        ph="M",
        name="rollout_replica",
        group=R0,
        lane="meta",
        ts=90.0,
        args={"max_num_seqs": 8, "tp": 2, "nnodes": 1, "host": "h0"},
    ),
    _line(
        "TPUvLLMHttpServer",
        ph="M",
        name="rollout_replica",
        group=R1,
        lane="meta",
        ts=90.0,
        args={"max_num_seqs": 8, "tp": 2, "nnodes": 1, "host": "h0"},
    ),
    _line("TaskRunnerV1", name="initial_weight_sync", group="trainer", lane="loop", ts=95.0, dur=4.0, step=0),
    _req(R0, 101.0, 50.0, first=1.0, out=491, **{"in": 100}),
    _req(R0, 105.0, 40.0, admit=2.0, first=3.0, out=371),
    _req(R1, 102.0, 60.0, first=2.0, out=581, **{"in": 50}),
    _req(R1, 199.0, 2.0, first=0.4, out=10, stop="abort"),
    _req(R0, 202.0, 10.0, admit=0.002, first=0.5, out=96, wv=1, **{"in": 200}),
    _line("WorkerDict", name="compute_log_prob", group="trainer_workers", lane="rank0", ts=161.0, dur=2.0),
    _line("WorkerDict", name="update_actor", group="trainer_workers", lane="rank0", ts=165.0, dur=30.0),
    _line("WorkerDict", name="fwd_bwd", group="trainer_workers", lane="rank0", ts=165.0, dur=20.0),
    _line("WorkerDict", name="update_weights", group="trainer_workers", lane="rank0", ts=200.0, dur=0.5, step=1),
    _line("WorkerDict", name="compute_log_prob", group="trainer_workers", lane="rank0", ts=203.0, dur=2.0),
    _line("WorkerDict", name="update_actor", group="trainer_workers", lane="rank0", ts=206.0, dur=20.0),
    _line("WorkerDict", name="update_weights", group="trainer_workers", lane="rank0", ts=230.0, dur=0.4, step=2),
    _line(
        "WorkerDict",
        ph="C",
        name="hbm",
        group="trainer_workers",
        lane="hbm",
        ts=150.0,
        args={"used": [10.0, 12.5], "cap": 95.0, "duty": [1.0, 1.0]},
    ),
    _line(
        "TaskRunnerV1",
        name="update_weights",
        group="trainer",
        lane="loop",
        ts=200.0,
        dur=8.0,
        step=1,
        args={"rollout_paused": 2.0},
    ),
    _line("TaskRunnerV1", name="sync.trainer_send", group="trainer", lane="loop", ts=200.0, dur=1.0, step=1),
    _line("TaskRunnerV1", name="sync.p2p_transfer", group="trainer", lane="loop", ts=201.0, dur=5.0, step=1),
    _line("TaskRunnerV1", name="sync.sampler_install", group="trainer", lane="loop", ts=206.0, dur=2.0, step=1),
    _line("TPUvLLMHttpServer", name="drain", group=R0, lane="server", ts=205.9, dur=0.1),
    _line("TPUvLLMHttpServer", name="paused", group=R0, lane="server", ts=206.0, dur=2.0),
    _line("TPUvLLMHttpServer", ph="i", name="weights", group=R0, lane="server", ts=208.0, args={"wv": 1}),
    _line("TPUvLLMHttpServer", name="paused", group=R1, lane="server", ts=206.0, dur=2.0),
    _line("TaskRunnerV1", name="update_weights", group="trainer", lane="loop", ts=230.0, dur=8.0, step=2),
    _line("TaskRunnerV1", name="sync.p2p_transfer", group="trainer", lane="loop", ts=231.0, dur=5.0, step=2),
    _step(
        1,
        **{
            "timing_s/gen": 60.0,
            "timing_s/old_log_prob": 2.0,
            "timing_s/adv": 1.0,
            "timing_s/update_actor": 30.0,
            "timing_s/update_weights": 1.0,
            "timing_s/step": 100.0,
            "perf/total_num_tokens": 5000.0,
            "response_length/mean": 400.0,
            "actor/rollout_corr/kl": "np.float64(0.002)",
        },
    ),
    _step(
        2,
        **{
            "timing_s/gen": 5.0,
            "timing_s/old_log_prob": 2.0,
            "timing_s/adv": 1.0,
            "timing_s/update_actor": 20.0,
            "timing_s/update_weights": 1.5,
            "timing_s/step": 30.0,
            "timing_s/testing": 10.0,
            "perf/total_num_tokens": 4000.0,
        },
    ),
    # lines from other features that the explorer must ignore
    _line("AgentFrameworkWorker", name="turn", group="agent", lane="session-0", ts=120.0, dur=3.0),
    '(TPUvLLMHttpServer pid=1) VERL_STEPS{"eng":"rollout_replica_0","t0":1.0,"cols":{"ts":[0.0]}}',
]


@pytest.fixture
def run() -> dict:
    events, metrics, bad = make_report.parse_log_lines(LOG)
    assert bad == 0
    return explorer.build_run(events, metrics, "A", "synthetic.log")


def _row(run: dict, k: int) -> dict:
    return next(r for r in run["steps"] if r["step"] == k)


def test_helpers():
    assert explorer.quantile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert explorer.quantile([0.0, 10.0], 0.9) == pytest.approx(9.0)
    assert explorer.quantile([], 0.5) is None
    ts, ns = explorer.change_points([(0.0, 4.0), (2.0, 6.0)])
    assert (ts, ns) == ([0.0, 2.0, 4.0, 6.0], [1, 2, 1, 0])
    assert explorer.series_mean(ts, ns, 0.0, 6.0) == pytest.approx((2 * 1 + 2 * 2 + 2 * 1) / 6)
    assert explorer.series_mean(ts, ns, -2.0, 0.0) == 0.0
    assert explorer.series_max(ts, ns, 1.0, 3.0) == 2
    dt, dn = explorer.downsample_series(list(range(100)), [i % 2 for i in range(100)], 10)
    assert len(dt) == 11 and all(0 <= v <= 1 for v in dn)


def test_step_windows_end_at_the_trainer_blocking_part_of_an_async_sync(run):
    assert run["origin"] == 101.0
    assert run["windows"][1] == [0.0, 100.0, 100.5]  # relative to the first step's start
    assert run["windows"][2] == [100.5, 130.5, 140.5]  # last step: + timing_s/testing
    # make_report anchors at the end of the sync span instead (and returns no windows without anchors)
    assert make_report.step_windows([], {1: {"timing_s/step": 1.0}}) == []
    loop = {(s["n"], s["s"]): s for s in run["loop"]}
    assert (loop["update_weights", 1]["a"], loop["update_weights", 1]["b"]) == (99.0, 100.0)
    assert loop["update_actor", 1]["b"] == 99.0 and loop["update_actor", 1]["a"] == 69.0
    assert loop["gen", 1]["a"] == pytest.approx(6.0)  # other (6 s) is the untimed start of the step
    assert loop["testing", 2]["b"] == pytest.approx(140.5)


def test_step_rows_have_loop_sync_rank_and_rollout_columns(run):
    s1, s2 = _row(run, 1), _row(run, 2)
    assert s1["step_s"] == 100.0 and s1["gen_s"] == 60.0 and s1["update_weights_s"] == 1.0
    assert s1["trainer_s"] == 33.0 and s1["other_s"] == 6.0
    assert s1["period_s"] == 100.5
    assert s2["testing_s"] == 10.0 and s2["other_s"] == 0.5
    # weight sync: the whole (async) span and its phases
    assert s1["sync_total_s"] == 8.0 and s1["rollout_paused_s"] == 2.0
    assert (s1["sync.trainer_send"], s1["sync.p2p_transfer"], s1["sync.sampler_install"]) == (1.0, 5.0, 2.0)
    assert run["sync_cols"] == ["sync.trainer_send", "sync.p2p_transfer", "sync.sampler_install"]
    # trainer rank0 chips inside the step windows
    assert (s1["r_actor_s"], s1["r_logp_s"], s1["r_sync_s"]) == (30.0, 2.0, 0.5)
    assert s1["r_idle_s"] == pytest.approx(100.5 - 32.5)
    assert s2["r_actor_s"] == 20.0 and s2["r_idle_s"] == pytest.approx(40.0 - 22.4)
    # rollout: requests ending in the window
    assert s1["ro_req"] == 4 and s1["ro_aborted"] == 1
    assert s1["ro_out_tok"] == 491 + 371 + 581 + 10
    assert s1["ro_tok_s"] == pytest.approx(1453 / 100.5, abs=0.01)
    # normalised for runs with different replica counts / TP: 2 replicas x tp=2 = 4 rollout TP devices
    assert run["info"]["n_rollout_devices"] == 4
    assert s1["ro_tok_s_rep"] == pytest.approx(1453 / 100.5 / 2, abs=0.01)
    assert s1["ro_tok_s_dev"] == pytest.approx(1453 / 100.5 / 4, abs=0.01)
    assert run["replicas"][0]["stats"]["all"]["devices"] == 2
    assert s1["ro_tail_s"] == pytest.approx(201.0 - (162.0 + 0.7 * 39.0), abs=1e-3)
    # replica 0 generates [101, 151], replica 1 [102, 162] + [199, 201]; nothing paused in step 1
    assert s1["ro_gen_s"] == pytest.approx((50.0 + 62.0) / 2)
    assert s1["ro_idle_s"] == pytest.approx(100.5 - 56.0)
    assert s2["ro_paused_s"] == pytest.approx(2.0, abs=0.11)  # drain with nothing in flight counts as paused
    # verl metrics pass through
    assert s1["perf/total_num_tokens"] == 5000.0 and s1["actor/rollout_corr/kl"] == 0.002
    assert [t[0] for t in run["tails"][1]][:1] == [1]  # the aborted request on replica 1 ends step 1's rollout


def test_replica_stats_and_series(run):
    r0, r1 = run["replicas"]
    assert r0["meta"]["tp"] == 2 and r0["weights"] == [[107.0, 1]]
    st = r0["stats"]["all"]
    assert st["requests"] == 3 and st["out_tok"] == 491 + 371 + 96
    assert st["gated"] == 1 and st["gate_max"] == 2.0
    assert st["ttft_p50"] == 1.0  # firsts 1.0, 3.0, 0.5
    assert st["decode_p50"] == pytest.approx(10.0)  # (491-1)/(50-1) = (371-1)/(40-3) = 10
    assert st["conc_max"] == 2
    assert st["cached_tok"] is None and st["cache_hit_pct"] is None
    # the summary range defaults to all steps but the first
    assert run["range"] == [2, 2] and r0["stats"]["range"]["requests"] == 1
    assert r1["stats"]["all"]["aborted"] == 1 and r1["stats"]["all"]["ttft_p50"] == 2.0  # aborted excluded
    ts, ns = r0["conc"]
    assert ts[:3] == [0.0, 6.0, 44.0] and ns[:3] == [1, 2, 1]  # second request admitted 2 s after submit
    assert r0["queue"] == [[4.0, 6.0], [1, 0]]  # parked at the gate for 2 s (the 2 ms wait is not counted)
    assert run["hbm"]["trainer_workers"] == {"t": [49.0], "v": [12.5], "cap": 95.0}


def test_optional_and_foreign_lines(run):
    info = run["info"]
    assert info["n_agent_events"] == 1 and info["n_requests"] == 5 and info["n_replicas"] == 2
    assert not info["has_sid"] and not info["has_cached"] and run["trajectories"] == []
    req = run["req"]  # column table for the page's turn / trajectory views
    assert req["n"] == 5 and "sid" not in req and "rid" not in req and "cached" not in req
    assert {k for k in req if isinstance(req[k], list) and k != "stop_names"} == {
        "rep",
        "ts",
        "dur",
        "admit",
        "first",
        "in",
        "out",
        "wv",
        "stop",
    }
    assert all(len(req[k]) == 5 for k in ("rep", "ts", "dur", "admit", "first", "in", "out", "wv", "stop"))
    assert req["stop_names"] == ["stop", "abort"] and sorted(req["stop"]) == [0, 0, 0, 0, 1]
    first = req["ts"].index(0.0)  # replica 0's first request starts the run
    assert (req["rep"][first], req["dur"][first], req["out"][first]) == (0, 50.0, 491)
    # request session ids and prefix-cache hits are used when the server prints them
    extra = [
        _req(R0, 101.0, 5.0, sid="s1", cached=60, **{"in": 100}),
        _req(R0, 107.0, 5.0, sid="s1", cached=0, **{"in": 100}),
    ]
    events, metrics, _ = make_report.parse_log_lines(LOG[:3] + extra + LOG[5:])
    r = explorer.build_run(events, metrics, "B", "x")
    assert r["info"]["has_sid"] and r["req"]["sid_names"] == ["s1"] and r["req"]["cached"][:2] == [60, 0]
    assert r["req"]["sid"][:2] == [0, 0] and r["req"]["sid"].count(-1) == r["req"]["n"] - 2
    assert r["trajectories"][0][:2] == ["s1", 2] and r["trajectories"][0][3] == 11.0
    assert r["replicas"][0]["stats"]["all"]["cache_hit_pct"] == pytest.approx(100.0 * 60 / 400)


def test_blocking_update_weights_that_waits_for_the_previous_async_sync():
    """Step 2 blocks 8.9 s in update_weights but its own driver span is short: it waited for step 1's sync."""

    def ev(name, ts, dur, step):
        return {"name": name, "group": "trainer", "lane": "loop", "ts": ts, "dur": dur, "step": step}

    events = [
        ev("update_weights", 30.0, 10.8, 1),
        ev("sync.trainer_send", 30.0, 0.6, 1),
        ev("sync.parity_check", 31.9, 8.9, 1),
        ev("update_weights", 40.8, 2.1, 2),
        ev("sync.trainer_send", 40.8, 0.6, 2),
    ]
    metrics = {
        1: {"timing_s/step": 20.0, "timing_s/update_weights": 0.6, "timing_s/update_actor": 15.0},
        2: {
            "timing_s/step": 10.7,
            "timing_s/update_weights": 8.9,
            "timing_s/update_actor": 1.6,
            "timing_s/tpu-sync/wait_previous_sync": 8.3,
        },
    }
    w = {s["step"]: s for s in explorer.step_windows(events, metrics)}
    assert w[1]["t1"] == pytest.approx(30.6) and w[2]["t1"] == pytest.approx(41.4)  # sync.trainer_send ends
    assert w[2]["t0"] == pytest.approx(41.4 - 10.7)
    b = explorer.blocking_breakdown(events, metrics)[2]
    assert b["a"] == pytest.approx(32.5)
    assert b["own"] == pytest.approx(0.6) and b["prev"] == pytest.approx(8.3) and b["uncovered"] == pytest.approx(0.0)
    assert b["on"][0].startswith("sync.parity_check (step 1)")
    loop = {s["n"]: s for s in explorer.synthesize_loop(events, metrics) if s["s"] == 2}
    assert (loop["update_weights.wait_prev"]["a"], loop["update_weights"]["a"]) == pytest.approx((32.5, 40.8))
    assert loop["update_actor"]["b"] == pytest.approx(32.5)
    # a sync blocking gap that no driver span covers is reported, not hidden
    metrics[2]["timing_s/update_weights"] = 12.0
    b = explorer.blocking_breakdown(events, metrics)[2]
    assert b["uncovered"] == pytest.approx(0.6)  # [29.4, 30.0]: before step 1's sync span starts
    assert "update_weights.uncovered" in {s["n"] for s in explorer.synthesize_loop(events, metrics)}


def test_parsing_survives_lines_glued_by_ray():
    """Ray can glue worker outputs into one physical line: every event and the step metrics must survive."""
    a, b = LOG[3], LOG[4]  # two request lines
    step_line = next(line for line in LOG if "step:1 - " in line)
    bare = b[b.index(timeline.MARKER) :]  # the request event without its Ray prefix
    glued = [
        a + "trailing junk}" + b,  # junk after an event, then a second event
        step_line + bare,  # a step-metric line with an event glued to its end
        bare + "(TaskRunnerV1 pid=1) " + step_line.split(") ", 1)[1].replace("step:1", "step:7"),
        "x VERL_TIMELINE{broken VERL_TIMELINE" + '{"name":"ok","group":"g","lane":"l","ts":1.0,"dur":1.0}',
    ]
    events, metrics, bad = make_report.parse_log_lines(glued)
    assert [e["name"] for e in events] == ["request", "request", "request", "request", "ok"]
    assert bad == 1
    assert metrics[1]["timing_s/step"] == 100.0 and metrics[1]["actor/rollout_corr/kl"] == 0.002
    assert metrics[7]["timing_s/update_actor"] == 30.0
    # the explorer reads logs through the same parser: trailing junk on every event line changes nothing
    clean = explorer.build_run(*make_report.parse_log_lines(LOG)[:2], "A", "x")
    noisy_log = [line + "(WorkerDict pid=2) junk" if timeline.MARKER in line else line for line in LOG]
    noisy = explorer.build_run(*make_report.parse_log_lines(noisy_log)[:2], "A", "x")
    assert noisy["steps"] == clean["steps"] and noisy["info"] == clean["info"]


def test_request_table_dictionary_encodes_strings():
    reqs = [
        {"group": "rollout_replica_3", "ts": 10.5, "dur": 2.0, "args": {"rid": "a", "stop": "stop", "in": 5, "out": 7}},
        {"group": "rollout_replica_3", "ts": 13.0, "dur": 1.0, "args": {"rid": "a", "stop": "abort", "wv": 2}},
        {"group": "rollout_replica_1", "ts": 11.0, "dur": 1.0, "args": {"rid": "b"}},
    ]
    t = explorer.request_table(reqs, 10.0, with_sid=False, with_rid=True, with_cached=False)
    assert t["n"] == 3 and t["rep"] == [3, 3, 1] and t["ts"] == [0.5, 3.0, 1.0]
    assert t["rid_names"] == ["a", "b"] and t["rid"] == [0, 0, 1]
    assert t["stop_names"] == ["stop", "abort"] and t["stop"] == [0, 1, -1]
    assert t["in"] == [5, None, None] and t["wv"] == [None, 2, None]


def test_metrics_only_log_still_builds():
    events, metrics, _ = make_report.parse_log_lines([line for line in LOG if timeline.MARKER not in line])
    r = explorer.build_run(events, metrics, "C", "x")
    assert not r["info"]["has_timeline"] and [s["step"] for s in r["steps"]] == [1, 2]
    assert r["steps"][0]["update_actor_s"] == 30.0 and "ro_req" not in r["steps"][0]


def test_cli_builds_a_compare_page(tmp_path):
    log = tmp_path / "a.log"
    log.write_text("\n".join(LOG) + "\n")
    out = tmp_path / "page.html"
    assert explorer.main([str(log), "--label", "TP2", str(log), "--label=TP1", "-o", str(out), "--steps", "1-2"]) == 0
    html = out.read_text()
    assert explorer.EMBED_TAG not in html
    start = html.index('<script id="rx-data" type="application/json">') + len(
        '<script id="rx-data" type="application/json">'
    )
    payload = json.loads(html[start : html.index("</script>", start)])
    assert [r["label"] for r in payload["runs"]] == ["TP2", "TP1"]
    assert payload["runs"][0]["range"] == [1, 2]
    keys = [c[0] for c in payload["columns"]["steps"]]
    assert {"gen_s", "update_weights_s", "sync_total_s", "ro_tok_s"} <= set(keys)
    assert all(c[3] in ("M", "D") and c[4] for c in payload["columns"]["steps"])  # every column: tag + source
    assert all(v[1] in ("M", "D") and v[2] for v in payload["columns"]["replica"].values())
    with pytest.raises(ValueError):
        explorer.build_page([], "<html></html>")
    with pytest.raises(SystemExit):
        explorer.main(["--label", "x", "-o", str(out)])


# ----------------------------------------------------------------------------------------------------------------------
# Served mode: per-step shards, incremental updates of a growing log
# ----------------------------------------------------------------------------------------------------------------------
def _read_gz_json(path):
    import gzip

    with gzip.open(path, "rt") as f:
        return json.load(f)


def _site(serve_dir, label="A"):
    index = json.loads((serve_dir / "index.json").read_text())
    (entry,) = [e for e in index["runs"] if e["label"] == label]
    summary = _read_gz_json(serve_dir / entry["summary"])
    turns = []
    for s in entry["shards"]:
        t = _read_gz_json(serve_dir / s["file"])
        assert t["n"] + t.get("agent", {}).get("n", 0) == s["n"]
        turns += [(t["rep"][i], t["ts"][i], t["dur"][i], t["out"][i]) for i in range(t["n"])]
    return index, entry, summary, sorted(turns)


def test_served_mode_updates_a_growing_log_incrementally(tmp_path, monkeypatch):
    from verl_hardware_plugin.accelerators.tpu.profilers import explorer_serve

    monkeypatch.setenv("VERL_EXPLORER_STATE_DIR", str(tmp_path / "state"))

    text = ("\n".join(LOG) + "\n").encode()
    log = tmp_path / "job.log"
    live, fresh = tmp_path / "live", tmp_path / "fresh"
    # append in chunks that end mid-line (and mid-step: the first cut is before step 1's metrics)
    cuts = [len(text) // 5, len(text) // 2 + 7, len(text) - 40, len(text)]
    stats, prev = [], 0
    for cut in cuts:
        with open(log, "ab") as f:
            f.write(text[prev:cut])
        prev = cut
        index = explorer_serve.update_site(str(live), [("A", str(log))])
        stats.append(index["runs"][0]["update"])
        if cut == cuts[0]:
            first = index["runs"][0]
            assert first["latest_step"] is None and [s["key"] for s in first["shards"]] == ["live"]
    assert sum(s["parsed_bytes"] for s in stats) == len(text) and not any(s["reset"] for s in stats)
    assert (live / "index.html").exists() and (live / "run_A.html").exists() and not (live / "compare.html").exists()
    # the parser state stays outside the served directory
    assert explorer_serve.default_state_dir(str(live)) == str(tmp_path / "state" / "live")
    assert (tmp_path / "state/live/A/state.pkl").exists() and not list(live.rglob("*.pkl"))
    page = (live / "index.html").read_text()
    assert '"mode": "served"' in page and '"index": "index.json"' in page

    explorer_serve.update_site(str(fresh), [("A", str(log))])
    index_l, entry_l, summary_l, turns_l = _site(live)
    _, entry_f, summary_f, turns_f = _site(fresh)
    assert summary_l == summary_f  # incremental == one-shot
    assert turns_l == turns_f and len(turns_l) == 5
    assert [s["key"] for s in entry_l["shards"]] == ["1", "2"] and not (live / "runs/A/step_live.json.gz").exists()
    assert entry_l["latest_step"] == 2 and "T" not in index_l["generated_iso"][:4]
    # nothing new: nothing parsed, no shard rewritten; a new request in step 2 rewrites only that shard
    again = explorer_serve.update_site(str(live), [("A", str(log))])["runs"][0]["update"]
    assert (again["parsed_bytes"], again["shards_written"]) == (0, 0)
    with open(log, "ab") as f:
        f.write((_req(R1, 215.0, 3.0, out=33) + "\n").encode())
    upd = explorer_serve.update_site(str(live), [("A", str(log))])["runs"][0]
    assert upd["update"]["new_requests"] == 1 and upd["update"]["shards_written"] == 1
    # a rewritten log (not an extension of the parsed bytes) is re-parsed from the start
    log.write_bytes(text[: len(text) // 2])
    explorer_serve._STATES.clear()  # also works from the persisted state of a new process
    upd = explorer_serve.update_site(str(live), [("A", str(log))])["runs"][0]
    assert upd["update"]["reset"] and upd["log_bytes"] <= len(text) // 2


def test_served_mode_cli_and_shard_keys(tmp_path):
    from verl_hardware_plugin.accelerators.tpu.profilers import explorer_serve

    windows = {1: [0.0, 10.0, 12.0], 2: [12.0, 20.0, 21.0]}
    assert explorer_serve.shard_keys(windows, [-5.0, 3.0, 12.0, 20.5, 21.0]) == ["1", "1", "2", "2", "live"]
    assert explorer_serve.shard_keys({}, [1.0]) == ["live"]
    log = tmp_path / "a.log"
    log.write_text("\n".join(LOG) + "\n")
    out = tmp_path / "site"
    state = tmp_path / "st"
    argv = ["--serve-dir", str(out), "--state-dir", str(state), "--run", f"TP2={log}", "--run", f"TP1={log}"]
    assert explorer.main(argv) == 0
    assert (state / "TP1/state.pkl").exists() and not list(out.rglob("*.pkl"))
    index = json.loads((out / "index.json").read_text())
    assert [e["label"] for e in index["runs"]] == ["TP2", "TP1"]
    assert (out / "compare.html").exists() and '"view": "compare"' in (out / "compare.html").read_text()
    assert explorer_serve.parse_run_specs(["x/job.log"]) == [("job", "x/job.log")]


def test_batches_are_the_first_turn_weight_version():
    def req(sid, ts, dur, wv, stop="stop", out=11, first=0.5, cached=None):
        e = {
            "group": "rollout_replica_0",
            "ts": ts,
            "dur": dur,
            "args": {"sid": sid, "wv": wv, "stop": stop, "out": out},
        }
        e["args"].update({"first": first, "admit": 0.0, "in": 100, "cached": cached})
        return explorer.compact_request(e)

    reqs = [
        req("session-sample-0-rollout-0-a", 10.0, 2.0, 3, cached=50),
        req("session-sample-0-rollout-0-a", 15.0, 1.0, 4, stop="abort"),  # a later turn under newer weights
        req("session-sample-0-rollout-1-b", 11.0, 4.0, 3),
        req("session-sample-1-rollout-0-c", 20.0, 3.0, 4),
        req(None, 1.0, 1.0, 3),
    ]
    batch_of, meta = explorer.infer_batches(reqs)
    assert batch_of == {
        "session-sample-0-rollout-0-a": 3,
        "session-sample-0-rollout-1-b": 3,
        "session-sample-1-rollout-0-c": 4,
    }
    assert meta == [{"batch": 3}, {"batch": 4}]
    stats, cols = explorer.batch_stats(reqs, batch_of, 0.0)
    b3 = stats[0]
    assert (b3["batch"], b3["n_traj"], b3["n_turns"], b3["aborted_turns"]) == (3, 2, 3, 1)
    assert b3["span_max"] == 6.0 and b3["t_first"] == 10.0 and b3["t_last"] == 16.0
    assert b3["cache_hit_pct"] == pytest.approx(100 * 50 / 300, abs=0.01)
    assert sorted(cols["span"]) == [3.0, 4.0, 6.0] and sorted(cols["b"]) == [3, 3, 4]
    t = explorer.request_table(reqs, 0.0, with_sid=True, with_rid=False, with_cached=True, batch_of=batch_of)
    assert t["bt"] == [3, 3, 3, 4, None]


def _agent(name, ts, dur, sid="session-sample-0-rollout-0-a", **args):
    e = {"name": name, "group": "agent", "lane": sid, "ts": ts, "dur": dur}
    if args:
        e["args"] = args
    return _line("AgentFrameworkWorker", **e)


AGENT_LOG = [
    _agent("trajectory", 100.0, 30.0, status="ok", reward=1.0),
    _agent("sandbox", 100.0, 4.0, image="x"),
    _agent("setup", 104.0, 1.0),
    _agent("agent", 105.0, 23.0, steps=2),
    _agent("model", 105.0, 5.0, turn=1),
    _agent("tool", 110.5, 2.0, turn=1, idx=0, tool="shell", status="ok"),
    _agent("model", 113.0, 6.0, turn=2),
    _agent("tool", 119.0, 8.0, turn=2, idx=0, tool="str_replace_editor", status="format_error"),
    _agent("reward", 128.0, 1.5, resolved=True),
    _agent("tool", 131.0, 1.0, sid="session-sample-1-rollout-0-b", turn=1, tool="shell", status="ok"),  # still running
    _req(R0, 105.5, 4.0, sid="session-sample-0-rollout-0-a"),
    _req(R0, 113.5, 5.0, sid="session-sample-0-rollout-0-a"),
]


def test_agent_spans_breakdown_and_table():
    events, metrics, bad = make_report.parse_log_lines(LOG + AGENT_LOG)
    assert bad == 0
    run = explorer.build_run(events, metrics, "A", "x")
    ag = run["agent"]
    assert ag["in_progress"] == 2 and ag["cols"]["sid"] == ["session-sample-0-rollout-0-a"]
    c = {k: v[0] for k, v in ag["cols"].items()}
    assert (c["total"], c["sandbox"], c["setup"], c["model"], c["tool"], c["reward"]) == (
        30.0,
        4.0,
        1.0,
        11.0,
        10.0,
        1.5,
    )
    assert c["overhead"] == 2.0  # agent loop 23 - model 11 - tool 10
    assert c["other"] == 0.5  # 30 - 4 - 1 - 23 - 1.5
    assert c["server"] == 9.0 and c["n_tool"] == 2 and c["n_tool_err"] == 1 and c["resolved"] is True
    assert c["step"] == 1  # the trajectory ends at 130, inside step 1's window [101, 201.5)
    assert ag["steps"][0]["step"] == 1 and ag["steps"][0]["tool_sum"] == 10.0
    t = run["agent_spans"]  # drawn spans only: tool / sandbox / setup / reward
    assert t["n"] == 6 and set(t["name_names"]) == {"sandbox", "setup", "tool", "reward"}
    assert {"ok", "format_error", "resolved"} <= set(t["status_names"])
    # logs without agent spans keep working
    events, metrics, _ = make_report.parse_log_lines([x for x in LOG if '"group":"agent"' not in x])
    plain = explorer.build_run(events, metrics, "A", "x")
    assert plain["agent"] is None and "agent_spans" not in plain


def test_served_shards_carry_agent_spans(tmp_path, monkeypatch):
    from verl_hardware_plugin.accelerators.tpu.profilers import explorer_serve

    monkeypatch.setenv("VERL_EXPLORER_STATE_DIR", str(tmp_path / "state"))
    log = tmp_path / "a.log"
    log.write_text("\n".join(LOG + AGENT_LOG) + "\n")
    explorer_serve.update_site(str(tmp_path / "site"), [("A", str(log))])
    index, entry, summary, _ = _site(tmp_path / "site")
    assert summary["agent"]["cols"]["total"] == [30.0] and "_agent_spans" not in summary
    shards = [_read_gz_json(tmp_path / "site" / s["file"]) for s in entry["shards"]]
    assert sum(s.get("agent", {}).get("n", 0) for s in shards) == 6


def test_aborted_turns_survive_into_shards_and_are_drawn_in_batch_mode(tmp_path, monkeypatch):
    """Regression: aborted turns (stop=abort) must reach the served shards and stay visible when colouring by batch."""
    from verl_hardware_plugin.accelerators.tpu.profilers import explorer_serve

    monkeypatch.setenv("VERL_EXPLORER_STATE_DIR", str(tmp_path / "state"))
    log = tmp_path / "a.log"
    extra = [
        _req(R0, 120.0, 2.0, stop="abort", wv=0, sid="session-sample-0-rollout-0-a"),
        _req(R0, 123.0, 2.0, stop="stop", wv=0, sid="session-sample-0-rollout-0-a"),
    ]
    log.write_text("\n".join(LOG + extra) + "\n")
    explorer_serve.update_site(str(tmp_path / "site"), [("A", str(log))])
    _, entry, summary, _ = _site(tmp_path / "site")
    aborted = 0
    for s in entry["shards"]:
        t = _read_gz_json(tmp_path / "site" / s["file"])
        if "abort" in t["stop_names"]:
            aborted += t["stop"].count(t["stop_names"].index("abort"))
    assert aborted == summary["info"]["n_aborted"] == 2  # one in LOG, one added here
    page = (tmp_path / "site" / "index.html").read_text()
    lane = page[page.index("function drawTurnLane(") :]
    lane = lane[: lane.index("\n}\n")]
    # aborted turns are drawn as their own block before (and regardless of) the batch / phase colouring
    assert lane.index("if (aborted) {") < lane.index("} else if (byBatch) {") and "drawAbortBlock(" in lane


def test_page_groups_trajectory_rows_by_batch():
    """Trajectory rows (Trajectories tab, expanded replicas) are grouped by batch by default, with a toggle."""
    with open(explorer.TEMPLATE) as f:
        page = f.read()
    assert "groupBatch: true" in page and page.count('class="grp-batch"') == 2  # default on; toggle in both views
    lanes = page[page.index("function trajLanes(") :]
    lanes = lanes[: lanes.index("\n}\n")]
    assert "if (TL.groupBatch && R.bt" in lanes and "groupByBatch(R, ts)" in lanes and "sepLane(" in lanes
    rows = page[page.index("function tlBuildTrajRows(") :]
    rows = rows[: rows.index("\n}\n")]
    assert "groupByBatch(R, ts)" in rows and "sepRow: true" in rows
