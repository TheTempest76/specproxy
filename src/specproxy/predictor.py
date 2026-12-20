"""Next-call prediction: the Predictor interface and the n-gram baseline."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .ledger import canonical_json
from .links import LinkRanker, page_links
from .sie_client import SIEClient
from .transfer import ToolTransfer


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
    """A predicted next call with a confidence score in [0, 1].

    ``kind`` says what sort of guess it is, e.g. ``(after, tool, position)``: calibration learns per kind how
    often such guesses were really used."""
    call: Call
    score: float
    kind: tuple = field(default=(), compare=False)


def _recent(calls: list[Call], arg: str):
    """The last value the session used for an argument of this name, or None."""
    return next((c.args[arg] for c in reversed(calls) if arg in c.args), None)


def _like(value, example):
    """``value`` as the type the tool was seen to take (``"12"`` <-> ``12``)."""
    if isinstance(example, str) and not isinstance(value, str):
        return str(value)
    if isinstance(example, int) and isinstance(value, str) and value.isdigit():
        return int(value)
    return value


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


_JSON_KEY = re.compile(r'"([^"\\]{1,64})"\s*:\s*$')
_JSON_END = re.compile(r"\s*[,}\]]")


_REF = re.compile(r"(?:(?<![\w&/])#|/pull/|/issues/)(\d+)\b")  # "#123" or a link to it, in release notes and the like
_ENTRY = re.compile(r"^\[(FILE|DIR)\] (.+?)\r?$", re.M)      # one line of a filesystem server's folder listing


def _split_path(path: str) -> tuple[str, str, str]:
    """(folder, separator, name) of a path with either kind of slash."""
    m = re.match(r"(.*)([\\/])([^\\/]+)$", path)
    return (m[1], m[2], m[3]) if m else ("", "", path)


def find_sources(result: str, value, page_url: str = "") -> set[str]:
    """Cached ``_find_sources``: calibration asks the same question in every fold."""
    try:
        return set(_cached_sources(result, value, page_url))
    except TypeError:  # an unhashable value (a list argument)
        return _find_sources(result, value, page_url)


@lru_cache(maxsize=8192, typed=True)  # typed: True, 1 and 1.0 are different arguments
def _cached_sources(result: str, value, page_url: str) -> frozenset[str]:
    return frozenset(_find_sources(result, value, page_url))


def _find_sources(result: str, value, page_url: str = "") -> set[str]:
    """Where in ``result`` an argument value came from: ``json:<key>`` for a JSON field holding it,
    ``link`` for a link on the page (relative ones resolved against ``page_url``), ``url`` for a URL found in
    plain text, ``near:<two words>`` for a number the text spells out ("a start_index of 15000"), ``ref`` for an
    issue or pull request number in prose ("#123"), ``child:FILE`` / ``child:DIR`` for a path that is an entry of
    the folder listed (``page_url`` is then that folder).
    Regex-based, so it also works on truncated JSON."""
    out: set[str] = set()
    tokens = {t for t in (_json_token(value), _json_token(str(value)) if isinstance(value, int) else None,
                          _json_token(int(value)) if isinstance(value, str) and value.isdigit() else None) if t}
    for tok in tokens:
        if tok not in result:  # a plain substring check first: most values aren't in most results
            continue
        i = result.find(tok)
        while i != -1:  # each occurrence: a JSON value if a "key": comes just before it and , } or ] after
            if _JSON_END.match(result, i + len(tok)) and (m := _JSON_KEY.search(result[max(0, i - 80):i])):
                out.add("json:" + m.group(1))
            i = result.find(tok, i + 1)
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        if _url_tail(value) in result and value in {u for _, u in page_links(page_url, result)}:
            out.add("link")
        elif value in result:
            out.add("url")
    if isinstance(value, str) and page_url and not out:
        folder, sep, name = _split_path(value)
        if sep and folder == page_url.rstrip("\\/"):
            out |= {"child:" + kind for kind, entry in _ENTRY.findall(result) if entry == name}
    if not out and isinstance(value, int) and not isinstance(value, bool) and str(value) in _REF.findall(result):
        out.add("ref")
    if not out and isinstance(value, int) and not isinstance(value, bool) and value >= 10:
        for n in re.finditer(r"(?<![\w.])" + str(value) + r"\b", result):  # find the number, then look back
            m = re.search(r"([A-Za-z_]+ [A-Za-z_]+) $", result[max(0, n.start() - 60):n.start()])
            if m:
                out.add("near:" + m.group(1))
                break
    return out


def _url_tail(url: str) -> str:
    """The last path segment of a URL: present in the page text whether the link was relative or absolute."""
    tail = url.rstrip("/").rsplit("/", 1)[-1]
    return tail or url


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
        found = [u.rstrip(".,:;!") for u in _URL_RE.findall(result)]  # "Contents of https://x.org/:"
    elif source == "ref":
        found = [int(n) for n in _REF.findall(result)]
    elif source.startswith("near:"):
        found = [int(n) for n in re.findall(re.escape(source[len("near:"):]) + r"\s+(\d+)\b", result)]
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


LOOKBACK = 6  # how many calls back an argument may have come from
CARRY = 0.9  # an argument is carried over (owner, repo) only if it nearly always repeats its last value
PRIOR = 2.0  # calibration: how many observed guesses the raw score is worth
FOLDS = 4    # calibration is out-of-sample: each fold is guessed by a predictor trained on the others


class ResultAwarePredictor:
    """Fills the next call's arguments from recent results.

    Training learns, for each (previous tool -> next tool):
    - which argument came out of which earlier result, e.g. ``issue_read.issue_number`` from the ``"number"``
      field of the last ``list_issues``, even when other calls happened in between (open the next item);
    - which arguments are carried over from the previous calls (owner, repo);
    - the remaining arguments as whole patterns (``method=get_comments, perPage=50``), most common first.
    Arguments that came from prose (a file path in a README, a package name on a web page) are learnt as
    ``entity:<label>`` sources and, given ``entities``, extracted live with GLiNER on SIE.
    Falls back to the n-gram baseline when it has nothing to say. SIE, if given, reorders the candidates.

    Scores are calibrated: after learning, the predictor plays the training sessions and counts, per kind of
    guess (previous tool, next tool, position in the list), how often such a guess was really asked for later.
    A score is then close to a hit probability, so ``min_score`` decides how much waste is acceptable.
    """

    def __init__(self, order: int = 2, sie: SIEClient | None = None, per_tool: int = 5,
                 entities: SIEClient | None = None, transfer: ToolTransfer | None = None,
                 links: LinkRanker | None = None) -> None:
        self.ngram = NGramPredictor(order)
        self.transfer = transfer  # tools never seen in training: guess by analogy (transfer.py)
        self.links = links  # next web page: links ranked like the ones agents followed (links.py)
        self.sie = sie
        self.entities = entities
        self.per_tool = per_tool
        self._next_tool: dict[str, Counter] = defaultdict(Counter)
        # (previous tool, next tool, argument) -> Counter of (tool whose result held it, source)
        self._sources: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
        # (previous tool, next tool, argument) -> [times equal to its last value, times it had one]
        self._carried: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
        self._args_seen: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self._names: Counter = Counter()  # (tool, file or folder name) -> times opened from a listing
        self._used: dict[tuple, list[int]] = {}  # kind of guess -> [later asked for, made]

    def train(self, sessions: list[list[Call]], calibrate: bool = True, live: list[Call] | None = None) -> None:
        """Learn tool transitions, argument sources, carried arguments and argument patterns, then calibrate.

        ``live`` is the session in progress: its structure is learnt (a transition seen once can be guessed the
        second time), but it is left out of calibration, since its later calls haven't happened yet."""
        everything = sessions + ([live] if live else [])
        self.ngram.train(everything)
        for calls in everything:
            seen: set[str] = set()  # string argument values the session has used so far
            for i, nxt in enumerate(calls):
                if i > 0:
                    prev = calls[i - 1].tool
                    self._next_tool[prev][nxt.tool] += 1
                    self._args_seen[(prev, nxt.tool)].append(nxt.args)
                    for arg, val in nxt.args.items():
                        where = (prev, nxt.tool, arg)
                        for src in self._find(calls[max(0, i - LOOKBACK):i], arg, val, seen):
                            self._sources[where][src] += 1
                            if src[1].startswith("child:"):
                                self._names[(nxt.tool, _split_path(val)[2])] += 1
                        last = _recent(calls[:i], arg)
                        if last is not None:
                            self._carried[where][0] += last == val
                            self._carried[where][1] += 1
                seen.update(v for v in nxt.args.values() if isinstance(v, str))
        if self.links and calibrate:
            self.links.train([(page_links(a.args.get("url", ""), a.result or ""), b.args["url"])
                              for calls in everything for a, b in zip(calls, calls[1:])
                              if a.result and isinstance(b.args.get("url"), str)])
        if calibrate:
            self._calibrate(sessions)

    def _calibrate(self, sessions: list[list[Call]], k: int = 8) -> None:
        """Was each kind of guess asked for later in the session? Counted out-of-sample: each fold of the
        training sessions is guessed by a predictor trained on the other folds, so a call isn't "predicted"
        just because it was memorised. Without GLiNER (no SIE calls while training)."""
        used: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
        folds = min(FOLDS, len(sessions))
        for f in range(folds if folds >= 2 else 0):
            sub = ResultAwarePredictor(self.ngram.order, per_tool=self.per_tool, links=self.links)
            sub.train([s for i, s in enumerate(sessions) if i % folds != f], calibrate=False)
            for calls in (s for i, s in enumerate(sessions) if i % folds == f):
                for i in range(len(calls) - 1):
                    later = {c.key for c in calls[i + 1:]}
                    for c in sub._ranked(calls[:i + 1])[:k]:
                        used[c.kind][0] += c.call.key in later
                        used[c.kind][1] += 1
        self._used = dict(used)

    def calibrated(self, c: Candidate) -> float:
        """Raw score pulled towards how often this kind of guess was used in training. A kind never seen in
        calibration keeps its raw score: shrinking those towards the average cost half the hits in replay."""
        hit, made = self._used.get(c.kind, (0, 0))
        return (hit + PRIOR * c.score) / (made + PRIOR)

    @staticmethod
    def _find(earlier: list[Call], arg: str, val, seen: set[str]) -> set[tuple[str, str]]:
        """Where ``val`` came from: the nearest earlier result holding it."""
        for c in reversed(earlier):
            if not c.result:
                continue
            base = c.args.get("url") or c.args.get("path")
            srcs = find_sources(c.result, val, base if isinstance(base, str) else "")
            if not srcs and (prose := prose_source(c.result, arg, val, seen)):
                srcs = {prose}
            if srcs:
                return {(c.tool, s) for s in srcs}
        return set()

    def predict(self, history: list[Call], k: int) -> list[Candidate]:
        if not history:
            return []
        ranked = [Candidate(c.call, self.calibrated(c), c.kind) for c in self._ranked(history)]
        ranked.sort(key=lambda c: -c.score)
        return self._rerank(history[-1], ranked, k)

    def _ranked(self, history: list[Call]) -> list[Candidate]:
        """All candidates with raw scores, best first."""
        last = history[-1]
        done = {c.key for c in history}
        cands: dict[tuple[str, str], Candidate] = {}
        nexts = self._next_tool.get(last.tool)
        found = self._transferred(history) if not nexts and self.transfer else []
        if nexts:
            total = sum(nexts.values())
            for tool, n in nexts.most_common():
                for args, share, pos in self._fill(tool, history):
                    found.append(Candidate(Call(tool, args), n / total * share, (last.tool, tool, pos)))
        for c in found:
            if c.call.key in done:
                continue
            if c.call.key not in cands or cands[c.call.key].score < c.score:
                cands[c.call.key] = c
        for c in self.ngram.predict(history, 4):  # baseline as a weaker fallback
            cands.setdefault(c.call.key, Candidate(c.call, c.score * 0.5, ("ngram", last.tool, c.call.tool)))
        return sorted(cands.values(), key=lambda c: -c.score)

    def _transferred(self, history: list[Call]) -> list[Candidate]:
        """The last tool was never seen in training: take the rules of the most similar learnt tool and map
        them, tool and argument names, onto this server's tools (``ToolTransfer``)."""
        last, tr = history[-1].tool, self.transfer
        analog = tr.analog(last, self._next_tool)
        if analog is None:
            return []
        prev = analog[0]
        live = lambda t: (tr.counterpart(prev, t, last) or (t, 0.0))[0]  # learnt tool -> this server's
        nexts = self._next_tool[prev]
        total, out = sum(nexts.values()), []
        for learnt, n in nexts.most_common(3):
            tool = live(learnt)
            field = self._arg_map(prev, learnt, tool)  # list_commits has no "number": look in "sha"
            for args, share, pos in self._fill(learnt, history, prev=prev, live=live, field=field.get):
                mapped = {field[a]: v for a, v in args.items() if a in field}
                if tr.fits(tool, mapped):
                    out.append(Candidate(Call(tool, mapped), n / total * share, ("transfer", last, tool, pos)))
        return out

    def _arg_map(self, prev: str, learnt: str, tool: str) -> dict[str, str]:
        """Arguments of ``learnt``, as seen after ``prev``, -> arguments of the unseen ``tool``."""
        every = {a for seen in self._args_seen[(prev, learnt)] for a in seen}
        sourced = {a for (p, t, a) in self._sources if (p, t) == (prev, learnt)}
        return self.transfer.arg_map(learnt, tool, every, sourced)

    def explain_transfer(self, last: str, tool: str) -> dict | None:
        """Why ``tool`` was guessed after the unseen ``last``: the embedding lookups behind it, for people to
        read. None if the guess did not come from an analogy."""
        tr = self.transfer
        analog = tr.analog(last, self._next_tool) if tr and not self._next_tool.get(last) else None
        if analog is None:
            return None
        prev, similarity = analog
        for learnt, _ in self._next_tool[prev].most_common(3):
            match = tr.counterpart(prev, learnt, last)
            if match and match[0] == tool:
                renamed = {a: b for a, b in self._arg_map(prev, learnt, tool).items() if a != b}
                return {"last": last, "analog": prev, "analog_similarity": round(similarity, 2), "learnt": learnt,
                        "tool": tool, "tool_similarity": round(match[1], 2), "renamed": renamed}
        return None

    def _fill(self, tool: str, history: list[Call], prev: str | None = None,
              live: Callable[[str], str] | None = None,
              field: Callable[[str], str | None] | None = None) -> list[tuple[dict, float, int]]:
        """Candidate arguments for ``tool``: every likely pattern x the next few values, each with a weight and
        its position in the result's list (the first issue in a list is opened more often than the fifth)."""
        prev = prev or history[-1].tool
        live = live or (lambda t: t)  # learnt tool name -> the name it has in this session
        seen_args = self._args_seen[(prev, tool)]
        sourced = {}
        for name in {n for a in seen_args for n in a}:
            carried, had = self._carried.get((prev, tool, name), (0, 0))
            if had and carried / had >= CARRY:
                continue  # owner/repo: the session's own last value, not something to look up
            usable = [(src, n) for src, n in self._sources.get((prev, tool, name), Counter()).most_common()
                      if self.entities or not src[1].startswith("entity:")]
            if usable:  # without GLiNER, a prose source can't be read: fall back to the next-best source
                # A second source only if nearly as common: a page's links vs the page's own address (its next
                # chunk) for fetch; GitHub's arguments have one clear source, and a second one only adds waste.
                sourced[name] = [u for u in usable[:2] if u[1] * 2 >= usable[0][1]]
        if not sourced:
            return []
        arg, sources = max(sourced.items(), key=lambda kv: kv[1][0][1])
        out = []
        for (src_tool, src), n_src in sources:
            share = n_src / sum(n for _, n in sources)
            out += [(a, w * share, (rank, src, pos))
                    for a, w, (rank, pos) in self._fill_from(tool, history, prev, live, field, arg, src_tool, src)]
        return out

    def _fill_from(self, tool, history, prev, live, field, arg, src_tool, src) -> list[tuple[dict, float, tuple]]:
        """``_fill`` for one source of the looked-up argument."""
        seen_args = self._args_seen[(prev, tool)]
        origin = next((c for c in reversed(history) if c.tool == live(src_tool) and c.result), None)
        if origin is None:
            return []
        # Patterns: the other arguments, with carried ones replaced by this session's value.
        patterns: Counter = Counter()
        examples: dict[str, dict] = {}
        for a in seen_args:
            if arg not in a:
                continue
            base = {}
            for name, val in a.items():
                carried, had = self._carried.get((prev, tool, name), (0, 0))
                recent = _recent(history, name)
                if name != arg:
                    base[name] = recent if recent is not None and had and carried / had >= CARRY else val
            key = canonical_json(base)
            patterns[key] += 1
            examples[key] = base
        example = next(a[arg] for a in seen_args if arg in a)
        used = {canonical_json(c.args) for c in history if c.tool == tool}
        out = []
        values = self._values(origin.result or "", src, origin, tool)
        if not values and field and field(arg):  # transferred: the new result names the value after the argument
            values = extract_values(origin.result or "", "json:" + field(arg))
        values = [_like(v, example) for v in values]
        ranked = [(rank, examples[key], n / len(seen_args)) for rank, (key, n) in enumerate(patterns.most_common(2))]
        if field is None:  # this session's own habit comes first: "get, then 50 comments" for every issue
            habits = self._habits(history, tool, arg)
            mine = [canonical_json(h) for h, _ in habits]
            ranked = [(f"habit{i}", h, w) for i, (h, w) in enumerate(habits)] + [
                x for x in ranked if canonical_json(x[1]) not in mine]
        for rank, pattern, weight in ranked:
            fresh = [(pos, a) for pos, v in enumerate(values)
                     if canonical_json(a := {**pattern, arg: v}) not in used]
            out += [(a, weight * 0.8 ** j, (rank, min(pos, 9))) for j, (pos, a) in enumerate(fresh[:self.per_tool])]
        return out

    @staticmethod
    def _habits(history: list[Call], tool: str, arg: str) -> list[tuple[dict, float]]:
        """The other arguments this session has already used with ``tool``, most used first, each with the share
        of the items it was used on. An agent that read one issue's comments usually reads the next one's too."""
        items: dict[str, set[str]] = defaultdict(set)
        for c in history:
            if c.tool == tool and arg in c.args:
                items[canonical_json({k: v for k, v in c.args.items() if k != arg})].add(canonical_json(c.args[arg]))
        every = set().union(*items.values()) if items else set()
        best = sorted(items.items(), key=lambda kv: -len(kv[1]))[:3]
        return [(json.loads(key), len(seen) / len(every)) for key, seen in best]

    def _values(self, result: str, src: str, origin: Call | None = None, tool: str = "") -> list:
        """Values for a learnt source: regex for JSON fields and URLs, ranked links, entries of a listed folder
        (names often opened first, so README before .gitignore), GLiNER for prose entities."""
        if src.startswith("child:"):
            folder = origin.args.get("path") if origin else None
            if not isinstance(folder, str):
                return []
            names = [n for kind, n in _ENTRY.findall(result) if kind == src[len("child:"):]]
            sep = "\\" if "\\" in folder else "/"
            names.sort(key=lambda n: -self._names[(tool, n)])  # stable: otherwise in listed order
            return [folder.rstrip("\\/") + sep + n for n in names]
        if src == "link":
            url = origin.args.get("url") if origin else ""
            links = page_links(url if isinstance(url, str) else "", result)
            return [u for _, u in (self.links.rank(links) if self.links else links)]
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
