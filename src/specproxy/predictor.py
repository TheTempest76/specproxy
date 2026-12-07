"""Next-call prediction: the Predictor interface and the n-gram baseline."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Protocol

from .ledger import canonical_json
from .sie_client import SIEClient


@dataclass(frozen=True)
class Call:
    """One observed tool call (public tool name + arguments, plus its result text when known)."""
    tool: str
    args: dict
    result: str | None = field(default=None, compare=False, repr=False)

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


_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")


def _json_token(value) -> str | None:
    """How a scalar argument value would appear in JSON text, or None if it isn't a usable scalar."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or value == "":
        return None
    return json.dumps(value)


def find_sources(result: str, value) -> set[str]:
    """Where in ``result`` an argument value came from: ``json:<key>`` for a JSON field holding it,
    ``url`` for a URL found in plain text. Regex-based, so it also works on truncated JSON."""
    out: set[str] = set()
    tokens = {t for t in (_json_token(value), _json_token(str(value)) if isinstance(value, int) else None,
                          _json_token(int(value)) if isinstance(value, str) and value.isdigit() else None) if t}
    for tok in tokens:
        for m in re.finditer(r'"([^"\\]{1,64})"\s*:\s*' + re.escape(tok) + r"(?=\s*[,}\]])", result):
            out.add("json:" + m.group(1))
    if isinstance(value, str) and value.startswith(("http://", "https://")) and value in result:
        out.add("url")
    return out


# What GLiNER should look for, by argument name. Zero-shot: any plain phrase works as a label.
_ENTITY_LABELS = {"path": "file path", "file_path": "file path", "filename": "file name",
                  "repo": "repository name", "repository": "repository name",
                  "owner": "GitHub user or organization", "package": "package name",
                  "package_name": "package name", "query": "search query", "q": "search query"}


def entity_label(arg: str) -> str:
    """The GLiNER label for an argument: a known phrase, else the argument name in words."""
    return _ENTITY_LABELS.get(arg.lower(), arg.replace("_", " ").strip())


def prose_source(result: str, arg: str, value, seen: set[str]) -> str | None:
    """``entity:<label>`` if ``value`` is new to the session and appears as a word in ``result``.

    Only values the session hasn't used before count: ``repo=uv`` turns up in nearly every result, but it
    came from the earlier calls, not from this text.
    """
    if not isinstance(value, str) or len(value) < 2 or value in seen or value.startswith(("http://", "https://")):
        return None
    if re.search(r"(?<![\w/.-])" + re.escape(value) + r"(?![\w/-])", result):
        return "entity:" + entity_label(arg)
    return None


def extract_values(result: str, source: str) -> list:
    """All values for ``source`` in ``result``, in document order, deduplicated."""
    if source == "url":
        found = _URL_RE.findall(result)
    else:
        key = re.escape(source[len("json:"):])
        found = []
        for m in re.finditer(r'"' + key + r'"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?)', result):
            try:
                found.append(json.loads(m.group(1)))
            except ValueError:
                continue
    seen, out = set(), []
    for v in found:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


class ResultAwarePredictor:
    """Fills the next call's arguments from the last result.

    Training learns, for each (previous tool -> next tool, argument), which field of the previous
    result the argument value came from (e.g. ``list_issues`` result ``"number"`` -> ``get_issue.issue_number``).
    Prediction extracts those fields from the live result, in order, and builds calls from them.
    Other arguments are copied from earlier calls in the session (owner/repo) or the most common value.
    Arguments that came from prose (a file path in a README, a package name on a web page) are learnt as
    ``entity:<label>`` sources and, given ``entities``, extracted live with GLiNER on SIE.
    Falls back to the n-gram baseline when it has nothing to say. SIE, if given, reorders the candidates.
    """

    def __init__(self, order: int = 2, sie: SIEClient | None = None, per_tool: int = 5,
                 entities: SIEClient | None = None) -> None:
        self.ngram = NGramPredictor(order)
        self.sie = sie
        self.entities = entities
        self.per_tool = per_tool
        self._next_tool: dict[str, Counter] = defaultdict(Counter)
        self._sources: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
        self._templates: dict[str, Counter] = defaultdict(Counter)
        self._template_args: dict[tuple[str, str], dict] = {}

    def train(self, sessions: list[list[Call]]) -> None:
        """Learn tool transitions, argument templates and argument sources."""
        self.ngram.train(sessions)
        for calls in sessions:
            seen: set[str] = set()  # string argument values the session has used so far
            for i, nxt in enumerate(calls):
                tkey = canonical_json(nxt.args)
                self._templates[nxt.tool][tkey] += 1
                self._template_args[(nxt.tool, tkey)] = nxt.args
                if i > 0:
                    prev = calls[i - 1]
                    self._next_tool[prev.tool][nxt.tool] += 1
                    if prev.result:
                        for arg, val in nxt.args.items():
                            srcs = find_sources(prev.result, val)
                            if not srcs and (src := prose_source(prev.result, arg, val, seen)):
                                srcs = {src}
                            for src in srcs:
                                self._sources[(prev.tool, nxt.tool, arg)][src] += 1
                seen.update(v for v in nxt.args.values() if isinstance(v, str))

    def predict(self, history: list[Call], k: int) -> list[Candidate]:
        if not history:
            return []
        last = history[-1]
        cands: dict[tuple[str, str], Candidate] = {}
        nexts = self._next_tool.get(last.tool)
        if last.result and nexts:
            total = sum(nexts.values())
            for tool, n in nexts.most_common():
                for j, args in enumerate(self._fill(tool, last, history)):
                    c = Candidate(Call(tool, args), (n / total) * (0.8 ** j))
                    if c.call.key not in cands or cands[c.call.key].score < c.score:
                        cands[c.call.key] = c
        for c in self.ngram.predict(history, k):  # baseline as a weaker fallback
            cands.setdefault(c.call.key, Candidate(c.call, c.score * 0.5))
        ranked = sorted(cands.values(), key=lambda c: -c.score)
        return self._rerank(last, ranked, k)

    def _fill(self, tool: str, last: Call, history: list[Call]) -> list[dict]:
        """Candidate argument dicts for ``tool``, the result-fed argument varying, best first."""
        sourced = {}
        for (p, t, arg), srcs in self._sources.items():
            if p != last.tool or t != tool:
                continue
            usable = [(s, n) for s, n in srcs.most_common() if self.entities or not s.startswith("entity:")]
            if usable:  # without GLiNER, a prose source can't be read: fall back to the next-best source
                sourced[arg] = usable[0][0]
        templates = self._templates.get(tool)
        if not sourced or not templates:
            return []
        template = self._template_args[(tool, templates.most_common(1)[0][0])]
        arg, src = max(sourced.items(), key=lambda kv: self._sources[(last.tool, tool, kv[0])][kv[1]])
        base = {}
        for name, default in template.items():
            if name == arg:
                continue
            recent = next((c.args[name] for c in reversed(history) if name in c.args), None)
            base[name] = recent if recent is not None else default
        out = []
        for v in self._values(last.result or "", src)[:self.per_tool]:
            if isinstance(template.get(arg), str) and not isinstance(v, str):
                v = str(v)
            elif isinstance(template.get(arg), int) and isinstance(v, str) and v.isdigit():
                v = int(v)
            out.append({**base, arg: v})
        return out

    def _values(self, result: str, src: str) -> list:
        """Values for a learnt source: regex for JSON fields and URLs, GLiNER for prose entities."""
        if not src.startswith("entity:"):
            return extract_values(result, src)
        label = src[len("entity:"):]
        found = self.entities.extract_entities(result, [label]) if self.entities else None
        return (found or {}).get(label, [])

    def _rerank(self, last: Call, ranked: list[Candidate], k: int) -> list[Candidate]:
        """Let SIE reorder the top few candidates; keep the heuristic order on no opinion."""
        if self.sie is None or len(ranked) < 2:
            return ranked[:k]
        pool = ranked[:max(2 * k, 4)]
        query = f"after {last.tool}({canonical_json(last.args)}) the result was: {(last.result or '')[:1500]}"
        scores = self.sie.rerank(query, [f"{c.call.tool} {canonical_json(c.call.args)}" for c in pool])
        if scores is None:
            return ranked[:k]
        order = sorted(range(len(pool)), key=lambda i: -scores[i])
        return [pool[i] for i in order][:k]
