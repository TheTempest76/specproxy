"""Offline replay: score a predictor on recorded ledgers (leave-one-session-out)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.table import Table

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

    @property
    def call(self) -> Call:
        return Call(self.tool, self.args, self.result)


@dataclass
class ReplayResult:
    calls: int = 0          # calls that had a previous call (so a prediction could exist)
    eligible_calls: int = 0  # of those, the ones allowed to be speculated at all
    hits: int = 0
    launched: int = 0        # eligible predictions that would have been run early
    saved: float = 0.0       # sum over hits of min(gap, duration)
    oracle: float = 0.0      # sum over eligible calls of min(gap, duration): the ceiling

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
    raw: dict[str, dict[int, dict]] = {}
    for e in events:
        sid = e.get("session") or "?"
        if e["event"] == "session_start":
            elig[sid] = e.get("eligible") or {}
        elif e["event"] == "request_received":
            raw.setdefault(sid, {})[e["call_id"]] = {"tool": e["tool"], "args": e.get("args") or {},
                                                      "gap": e.get("think_gap"), "duration": None,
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
                                 c["result"])
                    for _, c in sorted(calls.items())])
    return out


def replay(sessions: list[list[RecordedCall]], make_predictor: Callable[[], Predictor],
           train: Callable[[Predictor, list[list[Call]]], None], k: int = 2) -> ReplayResult:
    """Leave-one-session-out: train on the others, predict each step of the held-out session.
    A hit = an *eligible* prediction equal (tool + exact args) to the next real call."""
    res = ReplayResult()
    for i, held in enumerate(sessions):
        pred = make_predictor()
        train(pred, [[c.call for c in s] for j, s in enumerate(sessions) if j != i])
        for step in range(1, len(held)):
            nxt = held[step]
            res.calls += 1
            saving = min(nxt.gap, nxt.duration) if nxt.gap is not None and nxt.duration is not None else 0.0
            if nxt.eligible:
                res.eligible_calls += 1
                res.oracle += saving
            cands = [c for c in pred.predict([c.call for c in held[:step]], k)
                     if _is_eligible(held, c.call.tool)]
            res.launched += len(cands)
            if nxt.eligible and any(c.call.key == nxt.call.key for c in cands):
                res.hits += 1
                res.saved += saving
    return res


def _is_eligible(session: list[RecordedCall], tool: str) -> bool:
    """Eligibility of a *predicted* tool, taken from how the session recorded that tool."""
    for c in session:
        if c.tool == tool:
            return c.eligible
    return False  # never seen in this session: unknown tool is not eligible (deny by default)


def ngram_replay(sessions, order: int = 2, k: int = 2) -> ReplayResult:
    """Replay the n-gram baseline."""
    return replay(sessions, lambda: NGramPredictor(order), lambda p, s: p.train(s), k)


def result_replay(sessions, order: int = 2, k: int = 2, sie: SIEClient | None = None,
                  entities: SIEClient | None = None) -> ReplayResult:
    """Replay the result-aware predictor (optionally SIE-reranked, optionally with GLiNER entities)."""
    return replay(sessions, lambda: ResultAwarePredictor(order, sie, entities=entities),
                  lambda p, s: p.train(s), k)


def print_replay(paths: list[str | Path], order: int = 2, k: int = 2, kind: str = "ngram",
                 sie: SIEClient | None = None, console: Console | None = None,
                 entities: SIEClient | None = None) -> None:
    """Print replay metrics for one predictor over one or more ledgers."""
    console = console or Console(width=100)
    sessions = [s for p in paths for s in sessions_from_events(read_ledger(p))]
    r = (result_replay(sessions, order, k, sie, entities) if kind == "result"
         else ngram_replay(sessions, order, k))
    label = kind + ("+rerank" if sie else "") + ("+gliner" if entities else "")
    t = Table(title=f"Replay: {label}(order={order}, k={k}) over {len(sessions)} sessions")
    t.add_column("metric")
    t.add_column("value", justify="right")
    pct = lambda v: "-" if v is None else f"{v:.0%}"
    for name, val in [("calls scored", r.calls), ("eligible calls", r.eligible_calls),
                      ("hits (incl. args)", r.hits), ("hit rate", pct(r.hit_rate)),
                      ("early calls launched", r.launched), ("wasted calls", r.wasted),
                      ("seconds saved", f"{r.saved:.2f}"), ("oracle ceiling (eligible)", f"{r.oracle:.2f}"),
                      ("% of oracle captured", pct(r.oracle_captured))]:
        t.add_row(name, str(val))
    console.print(t)
