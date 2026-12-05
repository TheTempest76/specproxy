"""Append-only JSONL event ledger with secret redaction."""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

_SENSITIVE_KEY = re.compile(r"token|secret|password|passwd|authorization|api[_-]?key|apikey|credential|cookie", re.I)
_SENSITIVE_VALUE = [
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
]
REDACTED = "[REDACTED]"


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def args_hash(args: Any) -> str:
    """Short stable hash of canonicalised arguments."""
    return hashlib.sha256(canonical_json(args or {}).encode()).hexdigest()[:16]


class Redactor:
    """Scrubs secrets from arbitrary JSON-like data."""

    def __init__(self, secrets: list[str] | None = None) -> None:
        self._secrets = sorted({s for s in (secrets or []) if len(s) >= 4}, key=len, reverse=True)

    def text(self, s: str) -> str:
        for sec in self._secrets:
            s = s.replace(sec, REDACTED)
        for pat in _SENSITIVE_VALUE:
            s = pat.sub(REDACTED, s)
        return s

    def __call__(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {k: (REDACTED if isinstance(k, str) and _SENSITIVE_KEY.search(k) else self(v))
                    for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self(v) for v in obj]
        return obj


class Ledger:
    """Writes one JSON object per line; every event has monotonic + wall timestamps."""

    def __init__(self, path: str | Path | None, secrets: list[str] | None = None) -> None:
        self.path = Path(path) if path else None
        self.redact = Redactor(secrets)
        self._fh = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", encoding="utf-8")

    def log(self, event: str, session: str | None = None, **fields: Any) -> None:
        """Record an event. Never raises: logging must not break the proxy."""
        try:
            rec = {"event": event, "t": time.monotonic(), "wall": time.time(), "session": session,
                   **self.redact(fields)}
            if self._fh:
                self._fh.write(json.dumps(rec, default=str) + "\n")
                self._fh.flush()
        except Exception:  # noqa: BLE001 - fail open
            pass

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def read_ledger(path: str | Path) -> list[dict]:
    """Load all events from a JSONL ledger."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
