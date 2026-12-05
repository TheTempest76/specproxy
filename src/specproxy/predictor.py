"""Next-call prediction: the Predictor interface and the n-gram baseline."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

from .ledger import canonical_json


@dataclass(frozen=True)
class Call:
    """One observed tool call (public tool name + arguments)."""
    tool: str
    args: dict

    @property
    def key(self) -> tuple[str, str]:
        return (self.tool, canonical_json(self.args))


@dataclass(frozen=True)
class Candidate:
    """A predicted next call with a confidence score in [0, 1]."""
    call: Call
    score: float


class Predictor(Protocol):
    def predict(self, history: list[Call], k: int) -> list[Candidate]:
        """Up to ``k`` most likely next calls given the session so far."""


class NGramPredictor:
    """Baseline: next call = what most often followed the same previous tool(s) in training data.

    Context is the last ``order-1`` tool *names*; the prediction is a whole (tool, args) pair, so a hit
    needs the arguments to match exactly. Backs off to shorter contexts when the long one is unseen.
    """

    def __init__(self, order: int = 2) -> None:
        self.order = max(2, order)
        self._counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        self._calls: dict[tuple[str, str], Call] = {}

    def train(self, sessions: list[list[Call]]) -> None:
        """Count, for every context length, which call followed it."""
        for calls in sessions:
            for i, nxt in enumerate(calls):
                self._calls[nxt.key] = nxt
                for n in range(0, self.order):  # context of n previous tools (n=0: global frequency)
                    if i - n < 0:
                        break
                    ctx = tuple(c.tool for c in calls[i - n:i])
                    self._counts[ctx][nxt.key] += 1

    def predict(self, history: list[Call], k: int) -> list[Candidate]:
        for n in range(min(self.order - 1, len(history)), -1, -1):
            ctx = tuple(c.tool for c in history[len(history) - n:])
            counts = self._counts.get(ctx)
            if counts:
                total = sum(counts.values())
                return [Candidate(self._calls[key], c / total) for key, c in counts.most_common(k)]
        return []
