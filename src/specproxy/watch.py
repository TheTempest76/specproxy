"""Live view of what the proxy is doing: follows the newest ledger and prints guesses, hits and blocks.

Run it in a second terminal next to an agent that uses SpecProxy. It only reads the ledger, which is already
redacted, so it never touches the proxy itself.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from rich.console import Console


def _short(args: dict | None, width: int = 70) -> str:
    """Arguments on one line, cut to fit; owner and repo first, so the part that changes stays visible."""
    args = args or {}
    where = f"{args['owner']}/{args['repo']} " if "owner" in args and "repo" in args else ""
    rest = ", ".join(f"{k}={v}" for k, v in args.items() if not (where and k in ("owner", "repo")))
    s = where + rest
    return s if len(s) <= width else s[: width - 1] + "…"


class Watcher:
    """Turns ledger events into lines, and keeps a running total of time saved."""

    def __init__(self, console: Console) -> None:
        self.out = console
        self.saved = 0.0
        self.hits = self.calls = 0

    def show(self, ev: dict) -> None:
        """Print one ledger event, if it is one a person watching cares about."""
        e, o = ev.get("event"), self.out
        if e == "session_start":
            o.rule(f"[bold]new session[/]  mode={ev.get('mode')}  sie={ev.get('sie')}")
        elif e == "upstream_failed":
            o.print(f"[red]! upstream {ev.get('upstream')} did not start ({ev.get('error')})[/]")
        elif e == "request_received":
            self.calls += 1
            gap = ev.get("think_gap")
            thought = f"  [dim](model thought {gap:.1f}s)[/]" if gap is not None else ""
            o.print(f"\n[bold cyan]→ agent calls[/] [bold]{ev.get('tool')}[/]  {_short(ev.get('args'))}{thought}")
        elif e == "cache_invalidate":
            o.print(f"  [magenta]write → cleared {ev.get('dropped', 0)} early result(s) for {ev.get('upstream')}[/]")
        elif e == "spec_hit":
            self.hits += 1
            self.saved += ev.get("saved") or 0.0
            o.print(f"  [bold green]✓ HIT[/] answered from the early run: tool took {ev.get('duration', 0):.2f}s, "
                    f"agent waited ~0 → [green]saved {ev.get('saved', 0):.2f}s[/]   "
                    f"[dim](total saved {self.saved:.1f}s, {self.hits}/{self.calls} calls)[/]")
        elif e == "spec_miss":
            o.print("  [yellow]miss[/]: not guessed, forwarded normally")
        elif e == "upstream_end":
            o.print(f"  [dim]upstream answered in {ev.get('duration', 0):.2f}s[/]")
        elif e == "spec_launch":
            o.print(f"  [bold blue]⚡ running early[/] {ev.get('tool')} {_short(ev.get('args'), 60)}")
        elif e == "spec_done":
            o.print(f"  [dim]  early {ev.get('tool')} ready in {ev.get('duration', 0):.2f}s[/]")
        elif e == "spec_blocked":
            o.print(f"  [red]⛔ blocked[/] {ev.get('tool')}: {ev.get('reason')}")
        elif e == "spec_discard":
            o.print(f"  [dim]✗ wasted guess {ev.get('tool')} ({ev.get('reason')})[/]")
        elif e == "lossless_check":
            ok = ev.get("match")
            o.print(f"  {'[green]' if ok else '[bold red]'}lossless re-check of {ev.get('tool')}: "
                    f"{'identical' if ok else 'DIFFERENT'}[/]")


def _newest(folder: Path) -> Path | None:
    files = sorted(folder.glob("ledger-*.jsonl"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def watch(ledger_dir: str | Path, file: str | Path | None = None) -> None:
    """Follow a ledger (default: the newest one in ledger_dir, switching when a newer one appears)."""
    if hasattr(sys.stdout, "reconfigure"):  # Windows code pages can't print the arrows and ticks
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    console, folder = Console(highlight=False), Path(ledger_dir)
    w = Watcher(console)
    current = Path(file) if file else _newest(folder)
    console.print(f"[dim]watching {folder if not file else file}; start a Claude Code session to see calls. "
                  f"Ctrl+C to stop.[/]")
    fh, buf = None, ""
    try:
        while True:
            if not file:
                latest = _newest(folder)
                if latest and latest != current:
                    current = latest
                    if fh:
                        fh.close()
                    fh, buf = None, ""
            if fh is None and current and current.exists():
                fh = open(current, encoding="utf-8")
            if fh:
                buf += fh.read()
                *lines, buf = buf.split("\n")
                for line in lines:
                    if line.strip():
                        try:
                            w.show(json.loads(line))
                        except (ValueError, TypeError, KeyError):
                            pass
            time.sleep(0.2)
    except KeyboardInterrupt:
        console.print(f"\n[bold]{w.hits} hits out of {w.calls} calls, {w.saved:.1f}s of waiting saved[/]")
    finally:
        if fh:
            fh.close()
