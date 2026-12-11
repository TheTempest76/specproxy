"""Speculative result cache: exact-match keys, TTL, in-flight dedupe, per-upstream invalidation."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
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

    def __init__(self, ttl_seconds: float = 30.0, on_discard: Callable[[Entry, str], None] | None = None) -> None:
        self.ttl = ttl_seconds
        self._on_discard = on_discard  # told about every entry dropped unused, and why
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
        """Remove an entry because it was served."""
        self._entries.pop(key, None)

    def discard(self, entry: Entry, reason: str) -> None:
        """Drop an entry unused. Does nothing if it is no longer registered."""
        if self._entries.get(entry.key) is entry:
            del self._entries[entry.key]
            if self._on_discard:
                self._on_discard(entry, reason)

    def clear(self, reason: str) -> None:
        """Drop everything unused."""
        for e in list(self._entries.values()):
            self.discard(e, reason)

    def invalidate_upstream(self, upstream: str) -> int:
        """Drop everything for one upstream; returns how many entries were dropped."""
        dropped = [e for k, e in self._entries.items() if k[0] == upstream]
        for e in dropped:
            self.discard(e, "invalidated")
        return len(dropped)

    def _expire(self) -> None:
        now = time.monotonic()
        for e in [e for e in self._entries.values() if e.done_at is not None and now - e.done_at > self.ttl]:
            self.discard(e, "expired")
