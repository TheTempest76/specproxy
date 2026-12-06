"""The SIE (Superlinked Inference Engine) seam: abstract client, local stub, and the real client.

SIE is an inference server (embed / rerank / extract). SpecProxy uses it for reranking predicted calls.
Every method fails open: an error or timeout returns "no opinion" and never raises into the proxy.
"""
from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod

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

    Reranking uses ``client.score`` with a hard time budget. Read-only classification stays on the
    local heuristics: the SIE docs do not document a classifier we could rely on.
    """

    name = "superlinked"

    def __init__(self, cfg: SIEConfig) -> None:
        from sie_sdk import SIEClient as _SDKClient
        self.cfg = cfg
        self._stub = StubSIEClient()
        self._sdk = _SDKClient(cfg.endpoint or None, api_key=cfg.api_key or None, timeout_s=cfg.timeout_s)
        self._warm = False

    def classify_read_only(self, tool: types.Tool, args: dict) -> bool:
        return self._stub.classify_read_only(tool, args)

    def rerank(self, query: str, docs: list[str]) -> list[float] | None:
        if not docs or not self._warm:
            return None  # a cold model takes minutes; until warm-up succeeds, no opinion
        try:
            res = self._sdk.score(self.cfg.rerank_model, {"text": query},
                                  [{"id": str(i), "text": d} for i, d in enumerate(docs)],
                                  wait_for_capacity=False, provision_timeout_s=self.cfg.timeout_s)
            by_id = {e["item_id"]: float(e["score"]) for e in res.get("scores", [])}
            return [by_id[str(i)] for i in range(len(docs))] if len(by_id) == len(docs) else None
        except Exception:  # noqa: BLE001 - fail open
            return None

    def warm_up(self) -> None:
        """Load the rerank model in the background (cold start can take minutes)."""
        def run() -> None:
            try:
                self._sdk.score(self.cfg.rerank_model, {"text": "warm up"}, [{"id": "0", "text": "warm up"}],
                                provision_timeout_s=600)
                self._warm = True
            except Exception:  # noqa: BLE001 - stays cold: rerank keeps returning None
                pass
        threading.Thread(target=run, name="sie-warmup", daemon=True).start()


def make_sie_client(cfg: SIEConfig) -> SIEClient:
    """The real client when a key or endpoint is configured, else (or on any setup error) the stub."""
    if cfg.api_key or cfg.endpoint:
        try:
            return SuperlinkedSIEClient(cfg)
        except Exception:  # noqa: BLE001 - fail open to local heuristics
            pass
    return StubSIEClient()
