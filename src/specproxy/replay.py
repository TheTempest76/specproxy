"""Offline replay: score a predictor on recorded ledgers (leave-one-session-out).

Follows the recorded clock the way the live proxy does: a prediction sees only results that had already
come back, takes the time it really takes, and its early calls wait in a single-use cache with a TTL."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable, Iterable

from rich.console import Console
from rich.table import Table

from .config import SpeculationConfig
from .eligibility import check_early_args
from .ledger import read_ledger
from .predictor import Call, NGramPredictor, Predictor, ResultAwarePredictor
from .sie_client import SIEClient


@dataclass
class RecordedCall:
    """A call as it happened: what, how long the agent thought first, how long the tool took."""
    tool: str
    args: dict
    gap: float | None
    duration: float | None
    eligible: bool
    result: str | None = None   # present when the ledger was recorded with record_results
    start: float | None = None  # ledger clock when the agent asked; None: assume one call after another
    tools: dict[str, bool] = field(default_factory=dict)  # the session's eligibility map
    opening: float = 0.0        # first call only: from the proxy being ready to the agent's first call

    @property
    def call(self) -> Call:
        return Call(self.tool, self.args, self.result)


@dataclass
class ReplayResult:
    calls: int = 0          # calls that had a previous call (so a prediction could exist)
    eligible_calls: int = 0  # of those, the ones allowed to be speculated at all
    hits: int = 0
    launched: int = 0        # eligible predictions that would have been run early
    saved: float = 0.0       # waiting hidden: over hits, min(duration, how long ago the early call started)
    oracle: float = 0.0      # the same if every eligible call had started once the first result was back
    tool_time: float = 0.0   # time those calls took, each counted separately
    waiting: float = 0.0     # time the agent really stood still over whole sessions: overlapping calls once
    waiting_with: float = 0.0  # the same with the early calls

    @property
    def hit_rate(self) -> float | None:
        return self.hits / self.calls if self.calls else None

    @property
    def wasted(self) -> int:
        return self.launched - self.hits

    @property
    def oracle_captured(self) -> float | None:
        return self.saved / self.oracle if self.oracle else None


def sessions_from_events(events: list[dict]) -> list[list[RecordedCall]]:
    """Group ledger events into per-session ordered call lists. Uses the ``eligible`` map from
    session_start when present; ledgers without it are treated as all-eligible."""
    elig: dict[str, dict] = {}
    began: dict[str, float | None] = {}
    raw: dict[str, dict[int, dict]] = {}
    for e in events:
        sid = e.get("session") or "?"
        if e["event"] == "session_start":
            elig[sid] = e.get("eligible") or {}
            began[sid] = e.get("t")
        elif e["event"] == "request_received":
            raw.setdefault(sid, {})[e["call_id"]] = {"tool": e["tool"], "args": e.get("args") or {},
                                                      "gap": e.get("think_gap"), "duration": None, "start": e.get("t"),
                                                      "result": None}
        elif e["event"] in ("upstream_end", "spec_hit") and e.get("call_id") in raw.get(sid, {}):
            c = raw[sid][e["call_id"]]
            if c["duration"] is None:
                c["duration"] = e.get("duration")
                c["result"] = e.get("result")
    out = []
    for sid, calls in raw.items():
        emap = elig.get(sid, {})
        out.append([RecordedCall(c["tool"], c["args"], c["gap"], c["duration"], emap.get(c["tool"], True),
                                 c["result"], c["start"], emap)
                    for _, c in sorted(calls.items())])
        first = out[-1][0]
        if began.get(sid) is not None and first.start is not None:
            first.opening = max(0.0, first.start - began[sid])
    return out


def replay(sessions: list[list[RecordedCall]], make_predictor: Callable[[], Predictor],
           train: Callable[[Predictor, list[list[Call]]], None], k: int = 2,
           spec: SpeculationConfig | None = None, online: bool = False, past_only: bool = False,
           train_only: list[list[RecordedCall]] | None = None, use_others: bool | None = None) -> ReplayResult:
    """Play each session through the cache with a predictor trained on the others.
    A hit = an *eligible* early call equal (tool + exact args) to a later real call.

    Default is leave-one-session-out. ``past_only``: train only on the sessions before it (sessions in the
    order given), as if the proxy were used from nothing. ``online``: also retrain on the session's own calls
    so far after every result, the way the live proxy learns while in use. ``train_only``: sessions that are
    learnt from but never scored (a held-out test: train on these, score ``sessions``, never the reverse);
    ``use_others`` (default: only without ``train_only``) also learns from the other scored sessions."""
    spec = spec or SpeculationConfig()
    res = ReplayResult()
    extra = [[c.call for c in s] for s in train_only or []]
    typical = _typical_durations(sessions + (train_only or []))
    for i, held in enumerate(sessions):
        others = [] if not (use_others if use_others is not None else not train_only) else [[c.call for c in s] for j, s in enumerate(sessions)
                                        if j != i and (not past_only or j < i)]
        base = extra + others
        fixed = make_predictor()
        train(fixed, base)
        if not online:
            _play(held, lambda done: fixed, k, spec, typical, res)
            continue

        def learnt(done: list[Call], base=base) -> Predictor:
            pred = make_predictor()
            if isinstance(pred, ResultAwarePredictor):
                pred.train(base, live=list(done))
            else:
                train(pred, base + [list(done)])
            return pred
        _play(held, learnt, k, spec, typical, res)
    return res


def _play(held: list[RecordedCall], pred_for: Callable[[list[Call]], Predictor], k: int,
          spec: SpeculationConfig, typical: dict[str, float], res: ReplayResult) -> None:
    starts = _start_times(held)
    ends = [t + (c.duration or 0.0) for t, c in zip(starts, held)]
    # (time, kind, index): at equal times a request (0) comes before a response (1), so ties never help us.
    timeline = sorted([(t, 0, n) for n, t in enumerate(starts)] + [(t, 1, n) for n, t in enumerate(ends)])
    done: list[Call] = []
    cache: dict[tuple[str, str], tuple[float, float]] = {}  # call key -> (started, finished)
    came_back = list(ends)
    for now, kind, n in timeline:
        call = held[n]
        if kind == 0:
            if n > 0:
                res.calls += 1
            if not call.eligible:
                cache.clear()
                continue
            entry = cache.pop(call.call.key, None)
            took = call.duration or 0.0
            if n > 0:
                res.eligible_calls += 1
                res.tool_time += took
                # The agent often asks for several things in one turn, with no gap between them. All of them
                # could have started once the first result was back, so the window is measured from there.
                res.oracle += min(took, max(0.0, now - ends[0]), spec.ttl_seconds + took)
            if entry and now - entry[1] <= spec.ttl_seconds:
                res.hits += 1
                res.saved += min(took, now - entry[0])
                came_back[n] = now + max(0.0, entry[1] - now)
            continue
        done.append(call.call)
        pred = pred_for(done)  # learning happens off the clock: the live proxy retrains in the background
        t0 = time.monotonic()
        cands = pred.predict(list(done), k)
        ready = now + time.monotonic() - t0
        if any(now < t <= ready for t in starts):
            continue  # the agent had already moved on: the live proxy drops this prediction
        in_flight = {held[m].call.key for m in range(len(held)) if starts[m] <= ready < ends[m]}
        if any(not held[m].eligible and starts[m] <= ready < ends[m] for m in range(len(held))):
            continue  # nothing is launched while a write is running
        for c in cands:
            running = sum(s <= ready < e for s, e in cache.values())
            fresh = c.call.key in cache and ready - cache[c.call.key][1] <= spec.ttl_seconds
            if (c.score < spec.min_score or running >= spec.max_parallel or fresh or c.call.key in in_flight
                    or not _is_eligible(held, c.call.tool) or not check_early_args(c.call.args).ok):
                continue
            # An early call takes as long as the real one did, or the tool's usual time for a wrong guess.
            took = next((h.duration for h in held if h.call.key == c.call.key and h.duration is not None),
                        typical.get(c.call.tool, 1.0))
            cache[c.call.key] = (ready, ready + took)
            res.launched += 1
    res.waiting += time_covered(zip(starts, ends))
    res.waiting_with += time_covered(zip(starts, came_back))


def time_covered(spans: Iterable[tuple[float, float]]) -> float:
    """Length of time with at least one span open. Three calls made at once only cost the slowest one."""
    total, until = 0.0, float("-inf")
    for start, end in sorted(spans):
        total += max(0.0, end - max(start, until))
        until = max(until, end)
    return total


def _start_times(held: list[RecordedCall]) -> list[float]:
    if all(c.start is not None for c in held):
        return [c.start for c in held]
    out, now = [], 0.0
    for c in held:
        now += c.gap or 0.0
        out.append(now)
        now += c.duration or 0.0
    return out


def _typical_durations(sessions: list[list[RecordedCall]]) -> dict[str, float]:
    by_tool: dict[str, list[float]] = {}
    for c in (c for s in sessions for c in s if c.duration is not None):
        by_tool.setdefault(c.tool, []).append(c.duration)
    return {t: median(d) for t, d in by_tool.items()}


def _is_eligible(session: list[RecordedCall], tool: str) -> bool:
    """Eligibility of a *predicted* tool: the session's recorded map, else how it recorded that tool."""
    for c in session:
        if c.tools:
            return c.tools.get(tool, False)
        if c.tool == tool:
            return c.eligible
    return False  # unknown tool: deny by default


def ngram_replay(sessions, order: int = 2, k: int = 2, spec: SpeculationConfig | None = None,
                 train_only: list[list[RecordedCall]] | None = None) -> ReplayResult:
    """Replay the n-gram baseline."""
    return replay(sessions, lambda: NGramPredictor(order), lambda p, s: p.train(s), k, spec,
                  train_only=train_only)


def result_replay(sessions, order: int = 2, k: int = 2, sie: SIEClient | None = None,
                  entities: SIEClient | None = None, spec: SpeculationConfig | None = None,
                  online: bool = False, past_only: bool = False,
                  train_only: list[list[RecordedCall]] | None = None, transfer=None) -> ReplayResult:
    """Replay the result-aware predictor (optionally SIE-reranked, with GLiNER entities, with tool transfer)."""
    return replay(sessions, lambda: ResultAwarePredictor(order, sie, entities=entities, transfer=transfer),
                  lambda p, s: p.train(s), k, spec, online, past_only, train_only)


def print_replay(paths: list[str | Path], order: int = 2, k: int = 2, kind: str = "ngram",
                 sie: SIEClient | None = None, console: Console | None = None,
                 entities: SIEClient | None = None, spec: SpeculationConfig | None = None,
                 train_paths: list[str | Path] | None = None, transfer=None) -> None:
    """Print replay metrics for one predictor over one or more ledgers (held out from ``train_paths`` if given,
    else leave-one-session-out)."""
    console = console or Console(width=100)
    sessions = [s for p in paths for s in sessions_from_events(read_ledger(p))]
    train = [s for p in train_paths or [] for s in sessions_from_events(read_ledger(p))] or None
    r = (result_replay(sessions, order, k, sie, entities, spec, train_only=train, transfer=transfer) if kind == "result"
         else ngram_replay(sessions, order, k, spec, train_only=train))
    label = kind + ("+rerank" if sie else "") + ("+gliner" if entities else "") + ("+transfer" if transfer else "")
    how = f"trained on {len(train)} other sessions" if train else "leave-one-session-out"
    t = Table(title=f"Replay: {label}(order={order}, k={k}) over {len(sessions)} sessions, {how}")
    t.add_column("metric")
    t.add_column("value", justify="right")
    pct = lambda v: "-" if v is None else f"{v:.0%}"
    for name, val in [("calls scored", r.calls), ("eligible calls", r.eligible_calls),
                      ("hits (incl. args)", r.hits), ("hit rate", pct(r.hit_rate)),
                      ("early calls launched", r.launched), ("wasted calls", r.wasted),
                      ("tool time (s)", f"{r.tool_time:.2f}"), ("tool time hidden (s)", f"{r.saved:.2f}"),
                      ("ceiling (s)", f"{r.oracle:.2f}"),
                      ("% of ceiling captured", pct(r.oracle_captured)),
                      ("agent waited (s)", f"{r.waiting:.2f}"), ("  with SpecProxy (s)", f"{r.waiting_with:.2f}"),
                      ("% less waiting", pct(1 - r.waiting_with / r.waiting if r.waiting else None))]:
        t.add_row(name, str(val))
    console.print(t)
