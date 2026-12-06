"""Score read-only classifiers against a server's own tool annotations (the ground truth we have)."""
from __future__ import annotations

from dataclasses import dataclass, field

import mcp_types as types
from rich.console import Console
from rich.table import Table

from .config import Config, EligibilityConfig
from .eligibility import _blocked_by
from .ledger import Ledger
from .proxy import Proxy
from .sie_client import StubSIEClient, SuperlinkedSIEClient


def truth_read_only(tool: types.Tool) -> bool | None:
    """Annotated read-only and not destructive -> True; annotated otherwise -> False; unannotated -> None."""
    ann = tool.annotations
    if ann is None or ann.read_only_hint is None:
        return None
    return ann.read_only_hint is True and not ann.destructive_hint


@dataclass
class Score:
    """Confusion counts. 'Safe' = predicted read-only. A false-safe lets a write through: the dangerous error."""
    name: str
    correct: int = 0
    false_safe: list[str] = field(default_factory=list)
    false_unsafe: list[str] = field(default_factory=list)

    def add(self, tool: str, predicted: bool, truth: bool) -> None:
        if predicted == truth:
            self.correct += 1
        elif predicted:
            self.false_safe.append(tool)
        else:
            self.false_unsafe.append(tool)

    @property
    def total(self) -> int:
        return self.correct + len(self.false_safe) + len(self.false_unsafe)


def score_tools(tools: list[types.Tool], verdicts: dict[str, dict[str, bool]]) -> list[Score]:
    """Compare each named verdict set (name -> tool -> predicted read-only) with the annotations."""
    scores = {n: Score(n) for n in verdicts}
    for t in tools:
        truth = truth_read_only(t)
        if truth is None:
            continue
        for n, v in verdicts.items():
            scores[n].add(t.name, v[t.name], truth)
    return list(scores.values())


async def evaluate(cfg: Config, models: list[str], console: Console | None = None) -> list[Score]:
    """Connect to the configured upstreams, classify every annotated tool, print and return the scores.

    The classifiers see only name + description (annotations hidden), like an unannotated server.
    "blocklist + X" is the full veto stack the proxy applies on top of an allowlist.
    """
    console = console or Console(width=120)
    proxy = Proxy(cfg, Ledger(None))
    await proxy.start()
    try:
        tools = [r.tool for r in proxy.routes.values()]
    finally:
        await proxy.close()
    annotated = [t for t in tools if truth_read_only(t) is not None]
    stub = StubSIEClient()
    bl = EligibilityConfig().blocklist_patterns if not cfg.eligibility.blocklist_patterns else cfg.eligibility.blocklist_patterns
    blocked = {t.name: bool(_blocked_by(bl, t.name) or _blocked_by(bl, t.description or "")) for t in annotated}
    verdicts: dict[str, dict[str, bool]] = {
        "stub": {t.name: stub.classify_read_only(t, {}) for t in annotated},
        "blocklist + stub": {t.name: not blocked[t.name] and stub.classify_read_only(t, {}) for t in annotated},
    }
    sie = SuperlinkedSIEClient(cfg.sie)
    for m in models:
        s = sie.read_scores(annotated, m)
        short = m.split("/")[-1]
        verdicts[short] = {t.name: s.get(t.name, 0.0) >= cfg.sie.read_threshold for t in annotated}
        verdicts[f"blocklist + stub + {short}"] = {
            t.name: verdicts["blocklist + stub"][t.name] and verdicts[short][t.name] for t in annotated}
    scores = score_tools(annotated, verdicts)
    n_read = sum(truth_read_only(t) for t in annotated)
    table = Table(title=f"Read-only classifiers vs annotations: {len(annotated)} annotated tools "
                        f"({n_read} read-only, {len(annotated) - n_read} not), threshold {cfg.sie.read_threshold}")
    for col in ("classifier", "accuracy", "false-safe (writes let through)", "false-unsafe (reads blocked)"):
        table.add_column(col)
    for s in scores:
        table.add_row(s.name, f"{s.correct}/{s.total} ({s.correct / s.total:.0%})" if s.total else "-",
                      f"{len(s.false_safe)}: {', '.join(s.false_safe)}" if s.false_safe else "0",
                      str(len(s.false_unsafe)))
    console.print(table)
    return scores
