"""Decide whether a tool call may be run speculatively (hard rule 1: deny by default)."""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit

import mcp_types as types

from .config import EligibilityConfig, UpstreamConfig

# Optional classifier hook (the SIE seam): (tool, args) -> True if it agrees the call is read-only.
Classifier = Callable[[types.Tool, dict], bool]


@dataclass(frozen=True)
class Verdict:
    """Outcome of an eligibility check; ``reason`` is what the dashboard/ledger shows."""
    ok: bool
    reason: str


def _blocked_by(patterns: list[str], text: str) -> str | None:
    """First blocklist pattern found in ``text`` (case-insensitive, at a word start)."""
    for p in patterns:
        if re.search(r"(?<![a-z0-9])" + re.escape(p.lower()), text.lower()):
            return p
    return None


def check_eligible(tool: types.Tool, original_name: str, upstream: UpstreamConfig,
                   cfg: EligibilityConfig, args: dict | None = None,
                   classifier: Classifier | None = None) -> Verdict:
    """Return whether ``tool`` may run speculatively. Any doubt -> not eligible."""
    # 1. Hard blocklist on name AND description: nothing overrides it, not even the allowlist.
    for label, text in (("name", original_name), ("description", tool.description or "")):
        hit = _blocked_by(cfg.blocklist_patterns, text)
        if hit:
            return Verdict(False, f"blocklist: {label} matches '{hit}'")
    # 2. Needs a positive reason: explicit allowlist, or a trusted upstream's read-only annotation.
    ann = tool.annotations
    if original_name in cfg.allowlist_tools or tool.name in cfg.allowlist_tools:
        pass
    elif not upstream.trusted:
        return Verdict(False, "upstream not trusted and tool not allowlisted")
    elif ann is None or ann.read_only_hint is not True:
        return Verdict(False, "no readOnlyHint: true")
    elif ann.destructive_hint:
        return Verdict(False, "destructiveHint set")
    # 3. Classifier may only veto, never grant.
    if classifier is not None:
        try:
            if not classifier(tool, args or {}):
                return Verdict(False, "classifier disagrees")
        except Exception:  # noqa: BLE001 - fail closed for eligibility
            return Verdict(False, "classifier error")
    return Verdict(True, "eligible")


# A GET can still act: one-click unsubscribe, logout and confirm links do.
_ACTING_URL = re.compile(r"(?i)unsubscribe|log-?out|sign-?out|confirm|verify|activate|delete|remove|cancel|approve")


def check_early_args(args: dict) -> Verdict:
    """Extra gate for launching a *guessed* call: the agent hasn't vouched for these arguments.

    URLs can come from untrusted page text, so only plain public https pages are fetched early: no query
    string, no credentials, no private or local host, no path that looks like an action.
    """
    for value in args.values():
        if not isinstance(value, str) or not re.match(r"(?i)\s*[a-z][a-z0-9+.-]*://", value):
            continue
        try:
            url = urlsplit(value.strip())
            host = (url.hostname or "").rstrip(".").lower()
            port = url.port
        except ValueError:
            return Verdict(False, "url: malformed")
        if url.scheme.lower() != "https" or url.username or url.password or port not in (None, 443):
            return Verdict(False, "url: not plain https")
        try:
            ipaddress.ip_address(host)
            return Verdict(False, "url: raw IP address")
        except ValueError:
            pass
        if "." not in host or host.rsplit(".", 1)[-1] in {"local", "localhost", "internal", "lan", "home"} \
                or host.rsplit(".", 1)[-1].isdigit():
            return Verdict(False, "url: not a public host")
        if url.query:
            return Verdict(False, "url: has a query string")
        if _ACTING_URL.search(url.path):
            return Verdict(False, "url: looks like an action")
    return Verdict(True, "eligible")
