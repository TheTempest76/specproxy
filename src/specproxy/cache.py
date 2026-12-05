"""Speculative result cache: exact-match keys, TTL, in-flight dedupe, per-upstream invalidation."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import mcp_types as types

from .ledger import canonical_json


def make_key(upstream: str, tool: str, args: dict | None) -> tuple[str, str, str]:
    """Exact-match key: canonicalised args (sorted keys, normalised JSON). No fuzzy matching."""
    return (upstream, tool, canonical_json(args or {}))


@dataclass
class Entry:
    """One speculative call: a future that resolves to the upstream result (or an exception)."""
    key: tuple[str, str, str]
    future: asyncio.Future
    started: float = field(default_factory=time.monotonic)
    done_at: float | None = None


class SpecCache:
    """Holds in-flight and finished speculative calls."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self.ttl = ttl_seconds
        self._entries: dict[tuple[str, str, str], Entry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def begin(self, key) -> Entry | None:
        """Register a new in-flight call; None if one already exists (no duplicate launches)."""
        self._expire()
        if key in self._entries:
            return None
        entry = Entry(key, asyncio.get_running_loop().create_future())
        self._entries[key] = entry
        return entry

    def finish(self, entry: Entry, result: types.CallToolResult | None, error: BaseException | None = None) -> None:
        """Resolve an entry. An entry invalidated while in flight is already unregistered, so no one can
        find it and its late result is simply dropped."""
        entry.done_at = time.monotonic()
        if entry.future.done():
            return
        if error is not None:
            entry.future.set_exception(error)
            entry.future.exception()  # mark retrieved; waiters still see it
        else:
            entry.future.set_result(result)

    def get(self, key) -> Entry | None:
        """Live (in-flight or fresh) entry for ``key``, else None."""
        self._expire()
        return self._entries.get(key)

    def pop(self, key) -> None:
        """Remove an entry (e.g. after it errored or has been served)."""
        self._entries.pop(key, None)

    def invalidate_upstream(self, upstream: str) -> int:
        """Drop everything for one upstream; returns how many entries were dropped."""
        keys = [k for k in self._entries if k[0] == upstream]
        for k in keys:
            self._entries.pop(k)
        return len(keys)

    def _expire(self) -> None:
        now = time.monotonic()
        for k in [k for k, e in self._entries.items() if e.done_at is not None and now - e.done_at > self.ttl]:
            self._entries.pop(k)
