"""Guessing calls on tools never seen in training, by analogy between tool embeddings (SIE).

Learnt from recorded sessions:  list_issues -> issue_read(issue_number = the "number" field of the list)
A tool it has never seen:       list_pull_requests -> ?
1. Analog: the learnt tool nearest to list_pull_requests -> list_issues.
2. Counterpart: the tool nearest to  issue_read - list_issues + list_pull_requests  -> pull_request_read
   (the word2vec trick: king - man + woman ~ queen).
3. Arguments: each learnt argument maps to the counterpart's argument of the same name, else the nearest one by
   name and description in its input schema -> issue_number becomes pullNumber. If one learnt argument is left
   over and one required argument is still empty, they are paired (issue_number -> sha for get_commit). Learnt
   arguments with no counterpart are dropped (issue_read's method means nothing to get_commit).
Every step needs a minimum similarity, an enum must allow the value, and required arguments must be filled.
The guess then goes through the same eligibility gate as any other: deny by default.
"""
from __future__ import annotations

from typing import Callable, Iterable

import mcp_types as types

Embed = Callable[[list[str]], "list[list[float]] | None"]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _unit(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else v


def _schema(tool: types.Tool | dict) -> tuple[str, str, dict]:
    """(name, description, input schema) of a Tool or of its JSON dump."""
    if isinstance(tool, dict):
        return tool["name"], tool.get("description") or "", tool.get("inputSchema") or {}
    return tool.name, tool.description or "", tool.input_schema or {}


class ToolTransfer:
    """Maps learnt tools and arguments onto unseen ones. ``prepare`` embeds everything once (one SIE call,
    off the request path); until it has, or if SIE has no opinion, every lookup returns None."""

    def __init__(self, tools: Iterable[types.Tool | dict], embed: Embed, min_tool: float = 0.5,
                 min_arg: float = 0.8) -> None:
        self.embed, self.min_tool, self.min_arg = embed, min_tool, min_arg
        self.props: dict[str, dict] = {}
        self.required: dict[str, set[str]] = {}
        self.text: dict[str, str] = {}
        for t in tools:
            name, desc, schema = _schema(t)
            self.text[name] = f"{name}: {desc}".strip()
            self.props[name] = schema.get("properties") or {}
            self.required[name] = set(schema.get("required") or [])
        self.vec: dict[str, list[float]] = {}
        self.arg_vec: dict[tuple[str, str], list[float]] = {}

    def prepare(self) -> bool:
        """Embed every tool and every argument. True if it worked."""
        tools = list(self.text)
        args = [(t, a) for t in tools for a in self.props[t]]
        texts = [self.text[t] for t in tools] + [f"{a}: {(self.props[t][a] or {}).get('description', '')}"
                                                 for t, a in args]
        vecs = self.embed(texts)
        if not vecs or len(vecs) != len(texts):
            return False
        self.vec = {t: _unit(v) for t, v in zip(tools, vecs)}
        self.arg_vec = {ta: _unit(v) for ta, v in zip(args, vecs[len(tools):])}
        return True

    def analog(self, tool: str, known: Iterable[str]) -> tuple[str, float] | None:
        """The learnt tool most like ``tool`` (not itself), with its similarity, if similar enough."""
        if tool not in self.vec:
            return None
        best = max(((k, _dot(self.vec[tool], self.vec[k])) for k in known if k != tool and k in self.vec),
                   key=lambda x: x[1], default=None)
        return best if best and best[1] >= self.min_tool else None

    def counterpart(self, learnt_prev: str, learnt: str, prev: str) -> tuple[str, float] | None:
        """What ``learnt`` is to ``learnt_prev``, for ``prev``: the tool nearest learnt - learnt_prev + prev."""
        if learnt_prev == prev:
            return (learnt, 1.0) if learnt in self.vec else None
        if learnt == learnt_prev:  # the analog itself: its counterpart is the tool we started from
            return (prev, 1.0)
        if not all(t in self.vec for t in (learnt_prev, learnt, prev)):
            return None
        target = _unit([n - p + q for n, p, q in zip(self.vec[learnt], self.vec[learnt_prev], self.vec[prev])])
        best = max(((t, _dot(target, v)) for t, v in self.vec.items()), key=lambda x: x[1])
        return best if best[1] >= self.min_tool else None

    def arg_map(self, learnt: str, tool: str, args: Iterable[str], sourced: Iterable[str] = ()) -> dict[str, str]:
        """Learnt argument name -> ``tool``'s argument, for those that have one. Never two onto one.

        1. Same name (owner, repo). 2. If exactly one required argument is still empty, a leftover fills it
        (issue_number -> sha): one whose value comes from a result (``sourced``) if any, the most similar first. 3. Any other leftover only if very similar (issue_number ->
        pullNumber); else it is dropped. Loose matches are worse than none: they make guesses that never hit."""
        props = self.props.get(tool, {})
        out = {a: a for a in args if a in props}
        left = [a for a in args if a not in out]
        sim = lambda a, b: (_dot(self.arg_vec[(learnt, a)], self.arg_vec[(tool, b)])
                            if (learnt, a) in self.arg_vec and (tool, b) in self.arg_vec else -1.0)
        empty = sorted(self.required.get(tool, set()) - set(out.values()))
        if left and len(empty) == 1:
            pool = [a for a in left if a in set(sourced)] or left
            a = max(pool, key=lambda a: sim(a, empty[0]))
            out[a] = empty[0]
            left.remove(a)
        for a in left:
            free = [b for b in props if b not in out.values() and b not in args]
            best = max(((b, sim(a, b)) for b in free), key=lambda x: x[1], default=None)
            if best and best[1] >= self.min_arg:
                out[a] = best[0]
        return out

    def fits(self, tool: str, args: dict) -> bool:
        """Every required argument is there, every argument exists, and enums allow the values."""
        props = self.props.get(tool, {})
        if not self.required.get(tool, set()) <= args.keys() or not set(args) <= set(props):
            return False
        return all("enum" not in (props[a] or {}) or v in props[a]["enum"] for a, v in args.items())
