from __future__ import annotations

import pytest

from specproxy.analysis import analyze_events, print_report

from conftest import running_proxy


def ev(event, call_id=None, **kw):
    return {"event": event, "session": "s1", "call_id": call_id, **kw}


def test_oracle_ceiling_is_sum_of_min():
    events = [
        ev("request_received", 1, think_gap=None), ev("upstream_end", 1, duration=0.5),
        ev("request_received", 2, think_gap=2.0), ev("upstream_end", 2, duration=0.5),   # min=0.5
        ev("request_received", 3, think_gap=0.2), ev("upstream_end", 3, duration=0.8),   # min=0.2
        ev("request_received", 4, think_gap=1.0), ev("spec_hit", 4, duration=0.6, saved=0.6),  # min=0.6
    ]
    s = analyze_events(events)["s1"]
    assert s.calls == 4
    assert s.tool_time == pytest.approx(0.5 + 0.5 + 0.8 + 0.6)
    assert s.think_time == pytest.approx(3.2)
    assert s.oracle == pytest.approx(0.5 + 0.2 + 0.6)
    assert s.hits == 1 and s.saved == pytest.approx(0.6)


def test_waste_blocked_lossless():
    s = analyze_events([ev("spec_discard", duration=0.5), ev("spec_blocked"),
                        ev("lossless_check", match=True), ev("lossless_check", match=False),
                        ev("spec_miss")])["s1"]
    assert (s.wasted_calls, s.wasted_time, s.blocked, s.lossless_rate, s.hit_rate) == (1, 0.5, 1, 0.5, 0.0)


async def test_analyze_real_ledger(tmp_path, capsys):
    async with running_proxy(tmp_path) as (client, _, ledger):
        await client.call_tool("search", {"q": "a"})
        await client.call_tool("search", {"q": "b"})
    s = list(analyze_events(__import__("specproxy.ledger", fromlist=["x"]).read_ledger(ledger)).values())[0]
    assert s.calls == 2 and s.tool_time >= 1.5 and s.oracle >= 0
    print_report(ledger)
    assert "Oracle ceiling" in capsys.readouterr().out
