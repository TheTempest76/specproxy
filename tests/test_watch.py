"""The live view: ledger events become lines, and the totals add up."""
from rich.console import Console

from specproxy.watch import Watcher, _short


def _watcher() -> tuple[Watcher, Console]:
    console = Console(record=True, width=200, color_system=None)
    return Watcher(console), console


def test_watch_prints_calls_hits_and_blocks():
    w, console = _watcher()
    for ev in [
        {"event": "session_start", "mode": "on", "sie": "stub"},
        {"event": "request_received", "tool": "list_issues", "args": {"owner": "a", "repo": "b"}, "think_gap": None},
        {"event": "spec_launch", "tool": "issue_read", "args": {"owner": "a", "repo": "b", "issue_number": 7}},
        {"event": "request_received", "tool": "issue_read", "args": {"owner": "a", "repo": "b", "issue_number": 7},
         "think_gap": 1.5},
        {"event": "spec_hit", "duration": 1.2, "saved": 1.2},
        {"event": "spec_blocked", "tool": "create_issue", "reason": "blocklist"},
        {"event": "lossless_check", "tool": "issue_read", "match": True},
        {"event": "something_unknown"},
    ]:
        w.show(ev)
    text = console.export_text()
    assert "agent calls list_issues" in text and "a/b" in text
    assert "model thought 1.5s" in text
    assert "HIT" in text and "saved 1.20s" in text
    assert "blocked create_issue: blocklist" in text
    assert "identical" in text
    assert (w.calls, w.hits, round(w.saved, 2)) == (2, 1, 1.2)


def test_short_keeps_owner_repo_first_and_cuts():
    assert _short({"repo": "r", "issue_number": 3, "owner": "o"}) == "o/r issue_number=3"
    assert len(_short({"q": "x" * 200}, width=40)) == 40
