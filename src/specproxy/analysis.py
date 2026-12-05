"""Ledger analysis: session stats and the oracle ceiling."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .ledger import read_ledger


@dataclass
class SessionStats:
    session: str
    calls: int = 0
    tool_time: float = 0.0       # seconds of real tool execution the agent waited on
    think_time: float = 0.0      # sum of think gaps
    oracle: float = 0.0          # sum over calls of min(think_gap, tool_duration)
    hits: int = 0
    misses: int = 0
    blocked: int = 0
    saved: float = 0.0           # seconds actually saved by hits
    wasted_calls: int = 0        # speculative calls that were never used
    wasted_time: float = 0.0
    lossless_checks: int = 0
    lossless_pass: int = 0
    durations: list[float] = field(default_factory=list)

    @property
    def hit_rate(self) -> float | None:
        n = self.hits + self.misses
        return self.hits / n if n else None

    @property
    def lossless_rate(self) -> float | None:
        return self.lossless_pass / self.lossless_checks if self.lossless_checks else None

    def add(self, o: SessionStats) -> None:
        for f in ("calls", "tool_time", "think_time", "oracle", "hits", "misses", "blocked", "saved",
                  "wasted_calls", "wasted_time", "lossless_checks", "lossless_pass"):
            setattr(self, f, getattr(self, f) + getattr(o, f))


def analyze_events(events: list[dict]) -> dict[str, SessionStats]:
    """Compute per-session stats. A call's duration comes from ``upstream_end``, or from
    ``spec_hit`` when it was served from the speculative cache (its original tool time)."""
    sessions: dict[str, SessionStats] = {}
    calls: dict[tuple, dict] = {}  # (session, call_id) -> {gap, duration}

    def st(e) -> SessionStats:
        sid = e.get("session") or "?"
        return sessions.setdefault(sid, SessionStats(sid))

    for e in events:
        ev, s = e["event"], st(e)
        key = (e.get("session"), e.get("call_id"))
        if ev == "request_received":
            calls[key] = {"gap": e.get("think_gap"), "duration": None}
        elif ev == "upstream_end":
            if key in calls:
                calls[key]["duration"] = e.get("duration")
        elif ev == "spec_hit":
            s.hits += 1
            s.saved += e.get("saved", 0.0) or 0.0
            if key in calls and calls[key]["duration"] is None:
                calls[key]["duration"] = e.get("duration")
        elif ev == "spec_miss":
            s.misses += 1
        elif ev == "spec_blocked":
            s.blocked += 1
        elif ev == "spec_discard":
            s.wasted_calls += 1
            s.wasted_time += e.get("duration", 0.0) or 0.0
        elif ev == "lossless_check":
            s.lossless_checks += 1
            s.lossless_pass += bool(e.get("match"))

    for (sid, _), c in calls.items():
        s = sessions.setdefault(sid or "?", SessionStats(sid or "?"))
        dur, gap = c["duration"], c["gap"]
        s.calls += 1
        if dur is not None:
            s.tool_time += dur
            s.durations.append(dur)
        if gap is not None:
            s.think_time += gap
            if dur is not None:
                s.oracle += min(gap, dur)
    return sessions


def _fmt(v, kind="s"):
    if v is None:
        return "-"
    return f"{v:.0%}" if kind == "%" else f"{v:.2f}s" if kind == "s" else str(v)


def print_report(path: str | Path, console: Console | None = None) -> None:
    """Print the per-session and overall table for a ledger file."""
    console = console or Console(width=max(100, Console().width))
    sessions = analyze_events(read_ledger(path))
    total = SessionStats("TOTAL")
    for s in sessions.values():
        total.add(s)
    t = Table(title=f"SpecProxy analysis: {path}")
    for col in ("session", "calls", "tool", "think", "oracle", "hit%", "saved", "waste#", "waste", "block", "lossless"):
        t.add_column(col, justify="right" if col != "session" else "left", no_wrap=True)
    for s in [*sessions.values(), total]:
        t.add_row(s.session, str(s.calls), _fmt(s.tool_time), _fmt(s.think_time), _fmt(s.oracle),
                  _fmt(s.hit_rate, "%"), _fmt(s.saved), str(s.wasted_calls), _fmt(s.wasted_time),
                  str(s.blocked), _fmt(s.lossless_rate, "%"))
    console.print(t)
    if total.tool_time:
        console.print(f"Oracle ceiling = sum of min(think_gap, tool_duration): "
                      f"{total.oracle:.2f}s of {total.tool_time:.2f}s tool time "
                      f"({total.oracle / total.tool_time:.0%}) could be hidden by perfect speculation.")
