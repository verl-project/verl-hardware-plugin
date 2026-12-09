# Copyright (c) 2026 Google LLC. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Served (live) mode of the RL perf explorer: a page plus per-step data shards, rebuilt incrementally.

The single-file page (``explorer.py -o page.html``) embeds every request; for long runs (100 steps x 7.7k turns) it
gets too big, and rebuilding it from the whole log every few minutes while the run progresses is wasteful. This
mode writes a directory served over HTTP (e.g. the :8794 static server)::

    <serve-dir>/index.html                   all runs (Runs / Timeline / Trajectories / Samplers / Compare / What-if)
    <serve-dir>/compare.html                 the same page opening on Compare (A = first run, B = second)
    <serve-dir>/run_<label>.html             one run
    <serve-dir>/index.json                   last update, runs, latest step, shard list
    <serve-dir>/runs/<label>/summary.json.gz everything but the per-request table
    <serve-dir>/runs/<label>/step_<N>.json.gz the requests (turns) that end in step N's window ("live" step = the
                                             step in progress after the last finished one)

The parser state (byte offset of each log, events, metrics, requests) is kept outside the served directory, in
``--state-dir`` (default: ``$VERL_EXPLORER_STATE_DIR/<serve-dir name>``, else
``~/.cache/verl_explorer_state/<serve-dir name>``), so the static server never exposes it.

The page reads the summary from ``summary.json.gz`` and fetches turn shards lazily for the visible time window
(Timeline with expanded replicas, Trajectories view). Each update re-parses only the bytes appended to every log
since the last update (a partial last line is left for the next update), rebuilds the summaries from the cached
events, and rewrites only the shards whose requests changed. If a log shrinks or its already-parsed bytes change
(e.g. a re-fetched log that is not an extension of the old one), that run is re-parsed from the start.

Examples::

    # one incremental update (e.g. from cron every 3-5 min)
    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.explorer \\
        --serve-dir ~/scratch/q397doc/www/run1209 --run TP2=tp2/job.log --run TP1=tp1/job.log
    # keep updating every 180 s
    python3 -m verl_hardware_plugin.accelerators.tpu.profilers.explorer \\
        --serve-dir ~/scratch/q397doc/www/run1209 --run TP2=tp2/job.log --run TP1=tp1/job.log --watch --interval 180
"""

import contextlib
import fcntl
import gzip
import hashlib
import json
import os
import pickle
import re
import sys
import time
from bisect import bisect_right
from collections import defaultdict
from typing import Any, Optional

from verl_hardware_plugin.accelerators.tpu.profilers import explorer as ex
from verl_hardware_plugin.accelerators.tpu.profilers import make_report as mr

STATE_VERSION = 1
SHARD_VERSION = 3  # 2: per-turn batch ("bt"); 3: agent-side spans ("agent"); older shards are rewritten
PROBE = 4096  # bytes hashed at the start of the log and right before the parse offset, to detect rewrites
SAFE_LABEL = re.compile(r"[^A-Za-z0-9_.=-]+")
_STATES: dict[tuple[str, str], "RunState"] = {}  # kept across updates of a --watch process


def safe_label(label: str) -> str:
    return SAFE_LABEL.sub("_", label) or "run"


def _write_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False, default=str).encode()


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=5, mtime=0)


def _probe_hash(f, start: int, end: int) -> str:
    f.seek(start)
    return hashlib.sha1(f.read(max(0, end - start))).hexdigest()


class RunState:
    """Parser state of one log, persisted under ``runs/<label>/state``.

    ``state.pkl`` holds the byte offset, the probe hashes, the non-request events and the step metrics (small);
    ``requests.pkl`` is an append-only stream of pickled lists of compact request tuples (one list per update), so
    an update writes only the new requests.
    """

    def __init__(self, state_dir: str, log_path: str):
        self.dir, self.log = state_dir, os.path.abspath(log_path)
        self.offset, self.head, self.probe = 0, "", ""
        self.events: list[dict] = []
        self.metrics: dict[int, dict[str, float]] = {}
        self.requests: list[tuple] = []
        self.epoch: Optional[float] = None
        self.shards: dict[str, list] = {}  # shard key -> [signature, n, t_min, t_max]
        self.bad = 0

    @property
    def _meta_path(self) -> str:
        return os.path.join(self.dir, "state.pkl")

    @property
    def _req_path(self) -> str:
        return os.path.join(self.dir, "requests.pkl")

    def load(self) -> bool:
        try:
            with open(self._meta_path, "rb") as f:
                meta = pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            return False
        if meta.get("version") != STATE_VERSION or meta.get("log") != self.log:
            return False
        reqs: list[tuple] = []
        try:
            with open(self._req_path, "rb") as f:
                while True:
                    try:
                        reqs.extend(pickle.load(f))
                    except EOFError:
                        break
        except OSError:
            return False
        if len(reqs) != meta["n_requests"]:  # a crash between the two writes: start over
            return False
        self.offset, self.head, self.probe = meta["offset"], meta["head"], meta["probe"]
        self.events, self.metrics, self.epoch = meta["events"], meta["metrics"], meta["epoch"]
        self.shards, self.bad, self.requests = meta.get("shards", {}), meta.get("bad", 0), reqs
        if meta.get("shard_version", 1) != SHARD_VERSION:
            self.shards = {}  # rewrite every shard in the current format
        return True

    def reset(self) -> None:
        RunState.__init__(self, self.dir, self.log)
        with contextlib.suppress(OSError):
            os.remove(self._req_path)

    def save(self, new_requests: list[tuple]) -> None:
        os.makedirs(self.dir, exist_ok=True)
        if new_requests:
            with open(self._req_path, "ab") as f:
                pickle.dump(new_requests, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif not os.path.exists(self._req_path):
            open(self._req_path, "wb").close()
        meta = {
            "version": STATE_VERSION,
            "log": self.log,
            "offset": self.offset,
            "head": self.head,
            "probe": self.probe,
            "events": self.events,
            "metrics": self.metrics,
            "epoch": self.epoch,
            "shards": self.shards,
            "shard_version": SHARD_VERSION,
            "bad": self.bad,
            "n_requests": len(self.requests),
        }
        _write_atomic(self._meta_path, pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL))

    def still_valid(self, f, size: int) -> bool:
        """Whether the bytes parsed so far are unchanged (the log only grew)."""
        if self.offset == 0:
            return True
        if size < self.offset:
            return False
        head_end = min(PROBE, self.offset)
        return _probe_hash(f, 0, head_end) == self.head and (
            _probe_hash(f, max(0, self.offset - PROBE), self.offset) == self.probe
        )

    def update(self) -> tuple[int, list[tuple], bool]:
        """Parse the bytes appended since the last update; returns (bytes parsed, new requests, was reset)."""
        reset = False
        with open(self.log, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if not self.still_valid(f, size):
                self.reset()
                reset = True
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
            cut = chunk.rfind(b"\n")
            if cut < 0:  # no complete line yet
                return 0, [], reset
            chunk = chunk[: cut + 1]
            events, metrics, bad = mr.parse_log_lines(chunk.decode("utf-8", "replace").splitlines())
            self.offset += len(chunk)
            self.head = _probe_hash(f, 0, min(PROBE, self.offset))
            self.probe = _probe_hash(f, max(0, self.offset - PROBE), self.offset)
        others, new_reqs = ex.split_requests(events)
        self.events.extend(others)
        self.requests.extend(new_reqs)
        for k, rec in metrics.items():
            self.metrics.setdefault(k, {}).update(rec)
        self.bad += bad
        if self.epoch is None:
            ts = [e["ts"] for e in others if isinstance(e.get("ts"), int | float) and e.get("ph") != "M"]
            ts += [r[ex.R_TS] for r in new_reqs]
            if ts:
                self.epoch = float(min(ts))
        return len(chunk), new_reqs, reset


def shard_keys(windows: dict, ends: list[float]) -> list[str]:
    """Shard key of each request end time: the step whose window holds it, or ``live`` after the last window.

    ``windows`` maps step -> [t0, t1, t_next] (relative times, as in the summary). Requests ending before the first
    window go to the first step.
    """
    steps = sorted(windows, key=int)
    if not steps:
        return ["live"] * len(ends)
    starts = [windows[s][0] for s in steps]
    last_end = windows[steps[-1]][2]
    out = []
    for t in ends:
        if t >= last_end:
            out.append("live")
        else:
            out.append(str(steps[max(0, bisect_right(starts, t) - 1)]))
    return out


def _signature(reqs: list[tuple]) -> str:
    """Cheap change detector of a shard's requests (count, sum and last of the end times, last request)."""
    last = hashlib.sha1(repr(reqs[-1]).encode()).hexdigest()[:16]  # not hash(): randomized per process
    return f"{len(reqs)}:{sum(r[ex.R_END] for r in reqs):.6f}:{reqs[-1][ex.R_END]:.6f}:{last}"


def default_state_dir(serve_dir: str) -> str:
    root = os.environ.get("VERL_EXPLORER_STATE_DIR") or os.path.join("~", ".cache", "verl_explorer_state")
    name = os.path.basename(os.path.normpath(os.path.abspath(serve_dir))) or "site"
    return os.path.join(os.path.expanduser(root), name)


def update_run(
    serve_dir: str,
    label: str,
    log_path: str,
    step_range: Optional[tuple[int, int]] = None,
    state_dir: Optional[str] = None,
) -> dict:
    """Incrementally update one run's summary and shards; returns its index entry (with update statistics)."""
    t_start = time.time()
    run_dir = os.path.join(serve_dir, "runs", safe_label(label))
    state_root = state_dir or default_state_dir(serve_dir)
    key = (os.path.abspath(run_dir), os.path.abspath(log_path))
    state = _STATES.get(key)
    if state is None:  # first update in this process: load the persisted state (if any)
        state = RunState(os.path.join(state_root, safe_label(label)), log_path)
        state.load()
        _STATES[key] = state
    n_bytes, new_reqs, reset = state.update()
    summary = ex.build_run(
        state.events,
        state.metrics,
        label,
        state.log,
        step_range,
        requests=state.requests,
        origin=state.epoch if state.epoch is not None else 0.0,
        with_requests=False,
    )
    origin = summary["origin"]
    batch_of = summary.pop("_batch_of", {})
    aspans = [a for a in summary.pop("_agent_spans", []) if a[ex.A_NAME] in ex.AGENT_DRAWN]
    # shards: requests grouped by the step window they end in
    rel_ends = [r[ex.R_END] - origin for r in state.requests]
    keys = shard_keys(summary["windows"], rel_ends)
    groups: dict[str, list[tuple]] = defaultdict(list)
    for r, k in zip(state.requests, keys, strict=True):
        groups[k].append(r)
    agent_groups: dict[str, list[tuple]] = defaultdict(list)  # agent spans by the step window they end in
    for a, k in zip(aspans, shard_keys(summary["windows"], [a[ex.A_END] - origin for a in aspans]), strict=True):
        agent_groups[k].append(a)
    for k in agent_groups:
        groups.setdefault(k, [])
    info = summary["info"]
    written = 0
    shards_meta: dict[str, list] = {}
    for k, reqs in groups.items():
        reqs.sort(key=lambda r: r[ex.R_END])
        ags = agent_groups.get(k, [])
        sig = (_signature(reqs) if reqs else "0") + f":{sum(batch_of.get(r[ex.R_SID], 0) or 0 for r in reqs)}"
        sig += f":{len(ags)}:{sum(a[ex.A_END] for a in ags):.3f}"
        t_min = min([r[ex.R_TS] for r in reqs] + [a[ex.A_TS] for a in ags]) - origin
        t_max = max([r[ex.R_END] for r in reqs] + [a[ex.A_END] for a in ags]) - origin
        shards_meta[k] = [sig, len(reqs) + len(ags), round(t_min, 3), round(t_max, 3)]
        path = os.path.join(run_dir, f"step_{k}.json.gz")
        if state.shards.get(k, [None])[0] == sig and os.path.exists(path):
            continue
        table = ex.request_table(
            reqs,
            origin,
            with_sid=info["has_sid"],
            with_rid=info["has_rid"] and not info["has_sid"],
            with_cached=info["has_cached"],
            batch_of=batch_of,
        )
        if ags:
            table["agent"] = ex.agent_table(ags, origin)
        _write_atomic(path, _gz(_json_bytes(table)))
        written += 1
    stale = set(state.shards) - set(shards_meta)  # e.g. the old "live" shard after its step finished
    if reset:  # the state was dropped: remove every shard file this update did not write
        stale |= {f[5:-8] for f in os.listdir(run_dir) if f.startswith("step_") and f.endswith(".json.gz")} - set(
            shards_meta
        )
    for k in stale:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(run_dir, f"step_{k}.json.gz"))
    state.shards = shards_meta
    summary_bytes = _gz(_json_bytes(summary))
    _write_atomic(os.path.join(run_dir, "summary.json.gz"), summary_bytes)
    state.save(new_reqs if not reset else state.requests)
    finished = [w for w in summary["windows"]]
    latest = max((int(s) for s in finished), default=None)
    return {
        "label": label,
        "dir": f"runs/{safe_label(label)}",
        "source": state.log,
        "summary": f"runs/{safe_label(label)}/summary.json.gz",
        "shards": [
            {"key": k, "file": f"runs/{safe_label(label)}/step_{k}.json.gz", "n": m[1], "a": m[2], "b": m[3]}
            for k, m in sorted(
                shards_meta.items(), key=lambda kv: (kv[0] == "live", int(kv[0]) if kv[0] != "live" else 0)
            )
        ],
        "latest_step": latest,
        "n_requests": len(state.requests),
        "log_bytes": state.offset,
        "update": {
            "parsed_bytes": n_bytes,
            "new_requests": len(new_reqs),
            "shards_written": written,
            "reset": reset,
            "seconds": round(time.time() - t_start, 2),
            "summary_bytes": len(summary_bytes),
        },
    }


def _page(template: str, config: dict) -> str:
    html = ex.build_page([], template)  # the columns spec, no runs: they are fetched
    tag = '<script id="rx-config" type="application/json"></script>'
    return html.replace(tag, f'<script id="rx-config" type="application/json">{json.dumps(config)}</script>', 1)


def update_site(
    serve_dir: str,
    runs: list[tuple[str, str]],
    step_range: Optional[tuple[int, int]] = None,
    template: Optional[str] = None,
    state_dir: Optional[str] = None,
) -> dict:
    """One incremental update of every run, then ``index.json`` and the pages. Returns the index."""
    state_dir = state_dir or default_state_dir(serve_dir)
    os.makedirs(serve_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(state_dir, ".explorer.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one updater at a time (cron + --watch)
        entries = [update_run(serve_dir, label, path, step_range, state_dir) for label, path in runs]
        now = time.time()
        index = {
            "generated": now,
            "generated_iso": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(now)),
            "runs": entries,
        }
        _write_atomic(os.path.join(serve_dir, "index.json"), _json_bytes(index))
        if template is None:
            with open(ex.TEMPLATE) as f:
                template = f.read()
        labels = [e["label"] for e in entries]
        pages: dict[str, dict[str, Any]] = {"index.html": {"runs": None, "view": "runs"}}
        if len(entries) > 1:
            pages["compare.html"] = {"runs": None, "view": "compare"}
        for lab in labels:
            pages[f"run_{safe_label(lab)}.html"] = {"runs": [lab], "view": "runs"}
        for name, cfg in pages.items():
            page = _page(template, {"mode": "served", "index": "index.json", **cfg})
            _write_atomic(os.path.join(serve_dir, name), page.encode())
    return index


def parse_run_specs(specs: list[str]) -> list[tuple[str, str]]:
    out = []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = os.path.splitext(os.path.basename(spec))[0], spec
        out.append((label, path))
    return out


def serve_main(args) -> int:
    runs = parse_run_specs(args.run)
    if not runs:
        raise SystemExit("--serve-dir needs at least one --run LABEL=LOG")
    step_range = mr.parse_step_range(args.steps) if args.steps else None
    template = None
    if args.template:
        with open(args.template) as f:
            template = f.read()
    while True:
        index = update_site(args.serve_dir, runs, step_range, template, getattr(args, "state_dir", None))
        for e in index["runs"]:
            u = e["update"]
            print(
                f"[{index['generated_iso']}] {e['label']}: latest step {e['latest_step']}, {e['n_requests']} turns; "
                f"+{u['parsed_bytes']} B, +{u['new_requests']} turns, {u['shards_written']} shard(s) written"
                + (" (log changed: re-parsed from the start)" if u["reset"] else "")
                + f", {u['seconds']} s",
                file=sys.stderr,
                flush=True,
            )
        if not args.watch:
            return 0
        time.sleep(args.interval)
