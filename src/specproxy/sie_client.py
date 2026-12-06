"""The SIE (Superlinked) seam: an abstract client plus a local-heuristic stub.

SIE is NOT wired. The real client goes where marked below once the SIE docs and an API key are
provided. Do not guess its API. Until then ``make_sie_client`` always returns ``StubSIEClient``.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod

import mcp_types as types

from .config import SIEConfig


class SIEClient(ABC):
    """What SpecProxy needs from SIE. Grows (result extraction, rerank) with the predictor milestone."""

    name: str = "abstract"

    @abstractmethod
    def classify_read_only(self, tool: types.Tool, args: dict) -> bool:
        """True if the call looks read-only. Used only as a veto in eligibility: it can never grant."""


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


def make_sie_client(cfg: SIEConfig) -> SIEClient:
    """Build the SIE client for this config. Always the stub until the real client exists."""
    # >>> REAL SIE CLIENT GOES HERE <<<
    # When the Superlinked SIE docs are available: implement `SuperlinkedSIEClient(SIEClient)` using
    # `cfg.api_key` / `cfg.endpoint`, and return it when `cfg.api_key` is set. It must fail open:
    # on any error/timeout, classify_read_only should return False (deny) and never raise into the proxy.
    return StubSIEClient()
