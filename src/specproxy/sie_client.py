"""The SIE (Superlinked Inference Engine) seam: abstract client, local stub, and the real client.

SIE is an inference server (embed / rerank / extract). SpecProxy uses it to rerank predicted calls, to pull
arguments out of prose results (GLiNER), as a veto-only read-only classifier, and for embeddings of tools and
links (guessing calls on tools never seen in training, and the next web page).
Every method fails open: an error or timeout returns "no opinion" and never raises into the proxy.
"""
from __future__ import annotations

import re
import threading
import time
from abc import ABC, abstractmethod
from collections import Counter

import mcp_types as types

from .config import SIEConfig


class SIEClient(ABC):
    """What SpecProxy needs from SIE."""

    name: str = "abstract"

    @abstractmethod
    def classify_read_only(self, tool: types.Tool, args: dict) -> bool:
        """True if the call looks read-only. Used only as a veto in eligibility: it can never grant."""

    def rerank(self, query: str, docs: list[str]) -> list[float] | None:
        """Relevance of each doc to ``query`` (same order as ``docs``), or None for "no opinion"."""
        return None

    def extract_entities(self, text: str, labels: list[str]) -> dict[str, list[str]] | None:
        """Spans of ``text`` for each label, in document order, or None for "no opinion"."""
        return None

    def embed(self, texts: list[str], model: str | None = None, background: bool = True) -> list[list[float]] | None:
        """Unit-length dense vectors for ``texts`` (same order), or None for "no opinion". ``background``: may
        wait for capacity (tool lists, training); else a request-path call with the short timeout."""
        return None

    def prime(self, tools: list[types.Tool]) -> None:
        """Prepare per-tool verdicts ahead of time (eligibility runs on the request path)."""


def text_windows(text: str, size: int = 1200, limit: int = 8) -> list[str]:
    """Split ``text`` into at most ``limit`` windows of about ``size`` chars, cutting at whitespace.

    GLiNER reads a few hundred tokens at a time; a long page in one piece loses spans past that point.
    """
    out, i = [], 0
    while i < len(text) and len(out) < limit:
        end = min(len(text), i + size)
        if end < len(text):
            cut = text.rfind(" ", i + size // 2, end)
            end = cut if cut > i else end
        out.append(text[i:end])
        i = end
    return out


# Zero-shot labels: the first means "only reads". Phrased as plain behaviour, which these models handle best.
READ_LABELS = ("only reads or retrieves information", "creates, modifies or deletes something")


def tool_text(tool: types.Tool) -> str:
    """What the classifier sees: name and description (what the server claims the tool does)."""
    return f"{tool.name}: {tool.description or ''}".strip()


# Mutating verbs the default blocklist does not cover. Matched against name tokens only, not the
# description, to keep false positives (blocked harmless reads) down.
_MUTATING_TOKENS = {"set", "post", "put", "patch", "upload", "insert", "edit", "rename", "move", "fork",
                    "star", "unstar", "approve", "assign", "label", "publish", "submit", "trigger",
                    "dispatch", "execute", "exec", "run", "kill", "cancel", "archive", "lock", "unlock",
                    "transfer", "invite", "upsert", "replace", "reset", "revert", "restore", "upgrade"}


def _name_tokens(name: str) -> list[str]:
    """``createPullRequest`` / ``create_pull_request`` -> ['create', 'pull', 'request']."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if t]


class StubSIEClient(SIEClient):
    """Local heuristics, no network. Agrees by default; vetoes tool names with a mutating verb."""

    name = "stub"

    def classify_read_only(self, tool: types.Tool, args: dict) -> bool:
        return not any(t in _MUTATING_TOKENS for t in _name_tokens(tool.name))


class SuperlinkedSIEClient(SIEClient):
    """SIE over the ``sie-sdk`` client (SIE Serverless, or a self-hosted ``endpoint``).

    Reranking uses ``client.score`` with a hard time budget. Read-only classification uses a zero-shot
    model via ``client.extract``, run once per tool list in the background (``prime``) and cached by tool
    name; until a tool has a score, the local heuristics answer. Both layers can only veto.
    """

    name = "superlinked"

    def __init__(self, cfg: SIEConfig) -> None:
        from sie_sdk import SIEClient as _SDKClient
        self.cfg = cfg
        self._stub = StubSIEClient()
        self._sdk = _SDKClient(cfg.endpoint or None, api_key=cfg.api_key or None, timeout_s=cfg.timeout_s)
        # Background work (warm-up, classifying a whole tool list) is off the request path: generous timeout.
        self._sdk_bg = _SDKClient(cfg.endpoint or None, api_key=cfg.api_key or None, timeout_s=120)
        self._warm = False            # reranker loaded
        self._entities_warm = False   # GLiNER loaded
        self._read_scores: dict[str, float] = {}
        self._vectors: dict[tuple[str, str], list[float]] = {}  # (model, text) -> unit vector
        self.usage: Counter = Counter()  # "<method> calls|items|seconds" -> totals, to see what SIE costs

    def classify_read_only(self, tool: types.Tool, args: dict) -> bool:
        if not self._stub.classify_read_only(tool, args):
            return False
        score = self._read_scores.get(tool.name)
        return True if score is None else score >= self.cfg.read_threshold

    def read_scores(self, tools: list[types.Tool], model: str | None = None) -> dict[str, float]:
        """Zero-shot probability that each tool only reads, by tool name. One batched call. Raises on error."""
        results = []
        for i in range(0, len(tools), 32):
            chunk = tools[i:i + 32]
            res = self._sdk_bg.extract(model or self.cfg.classifier_model,
                                       [{"id": str(j), "text": tool_text(t)} for j, t in enumerate(chunk)],
                                       labels=list(READ_LABELS), provision_timeout_s=600)
            results += res if isinstance(res, list) else [res]
        out = {}
        for t, r in zip(tools, results):
            scores = {c["label"]: float(c["score"]) for c in r.get("classifications") or []}
            if READ_LABELS[0] in scores:
                out[t.name] = scores[READ_LABELS[0]]
        return out

    def prime(self, tools: list[types.Tool]) -> None:
        def run() -> None:
            try:
                self._read_scores.update(self.read_scores(tools))
            except Exception:  # noqa: BLE001 - stays on the heuristics
                pass
        threading.Thread(target=run, name="sie-classify", daemon=True).start()

    def rerank(self, query: str, docs: list[str]) -> list[float] | None:
        if not docs or not self._warm:
            return None  # a cold model takes minutes; until warm-up succeeds, no opinion
        try:
            t0 = time.monotonic()
            res = self._sdk.score(self.cfg.rerank_model, {"text": query},
                                  [{"id": str(i), "text": d} for i, d in enumerate(docs)],
                                  wait_for_capacity=False, provision_timeout_s=self.cfg.timeout_s)
            self._count("score", len(docs), time.monotonic() - t0)
            by_id = {e["item_id"]: float(e["score"]) for e in res.get("scores", [])}
            return [by_id[str(i)] for i in range(len(docs))] if len(by_id) == len(docs) else None
        except Exception:  # noqa: BLE001 - fail open
            return None

    def extract_entities(self, text: str, labels: list[str]) -> dict[str, list[str]] | None:
        if not text or not labels or not self._entities_warm:
            return None  # cold: no opinion rather than a multi-minute wait
        try:
            windows = text_windows(text)
            t0 = time.monotonic()
            res = self._sdk.extract(self.cfg.entity_model, [{"id": str(i), "text": w} for i, w in enumerate(windows)],
                                    labels=labels, wait_for_capacity=False, provision_timeout_s=self.cfg.timeout_s)
            self._count("extract", len(windows), time.monotonic() - t0)
            return entities_by_label(res if isinstance(res, list) else [res], labels, self.cfg.entity_threshold)
        except Exception:  # noqa: BLE001 - fail open
            return None

    def embed(self, texts: list[str], model: str | None = None, background: bool = True) -> list[list[float]] | None:
        """Dense embeddings, cached per text. Tool and link texts repeat, so most calls cost nothing.
        ``background``: the generous-timeout client (tool lists); else the request-path one. Fails open."""
        model = model or self.cfg.embed_model
        todo = list(dict.fromkeys(t for t in texts if (model, t) not in self._vectors))
        try:
            sdk = self._sdk_bg if background else self._sdk
            for i in range(0, len(todo), 64):
                chunk = todo[i:i + 64]
                t0 = time.monotonic()
                res = sdk.encode(model, [{"id": str(j), "text": t or "-"} for j, t in enumerate(chunk)],  # "" fails it all
                                 wait_for_capacity=background, provision_timeout_s=600 if background else self.cfg.timeout_s)
                self._count("encode", len(chunk), time.monotonic() - t0)
                for t, r in zip(chunk, res if isinstance(res, list) else [res]):
                    self._vectors[(model, t)] = unit([float(x) for x in r["dense"]])
            return [self._vectors[(model, t)] for t in texts]
        except Exception:  # noqa: BLE001 - fail open
            return None

    def _count(self, method: str, items: int, seconds: float) -> None:
        self.usage[f"{method} calls"] += 1
        self.usage[f"{method} items"] += items
        self.usage[f"{method} seconds"] += seconds

    def warm_up(self, rerank: bool = True, entities: bool = False) -> None:
        """Load the models in the background (a cold start can take minutes)."""
        def run() -> None:
            if rerank:
                try:
                    self._sdk_bg.score(self.cfg.rerank_model, {"text": "warm up"},
                                       [{"id": "0", "text": "warm up"}], provision_timeout_s=600)
                    self._warm = True
                except Exception:  # noqa: BLE001 - stays cold: rerank keeps returning None
                    pass
            if entities:
                try:
                    self._sdk_bg.extract(self.cfg.entity_model, [{"id": "0", "text": "warm up"}],
                                         labels=["file path"], provision_timeout_s=600)
                    self._entities_warm = True
                except Exception:  # noqa: BLE001 - stays cold: extract_entities keeps returning None
                    pass
        threading.Thread(target=run, name="sie-warmup", daemon=True).start()


def unit(v: list[float]) -> list[float]:
    """``v`` scaled to length 1 (a zero vector stays zero)."""
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else v


def entities_by_label(results: list[dict], labels: list[str], threshold: float) -> dict[str, list[str]]:
    """GLiNER results (one per window, in order) -> label -> unique span texts in document order."""
    out: dict[str, list[str]] = {lb: [] for lb in labels}
    for r in results:
        for e in sorted(r.get("entities") or [], key=lambda e: e.get("start", 0)):
            label, span = e.get("label"), (e.get("text") or "").strip()
            if label in out and span and float(e.get("score", 0)) >= threshold and span not in out[label]:
                out[label].append(span)
    return out


def make_sie_client(cfg: SIEConfig) -> SIEClient:
    """The real client when a key or endpoint is configured, else (or on any setup error) the stub."""
    if cfg.api_key or cfg.endpoint:
        try:
            return SuperlinkedSIEClient(cfg)
        except Exception:  # noqa: BLE001 - fail open to local heuristics
            pass
    return StubSIEClient()
