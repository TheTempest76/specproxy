"""Live speculation in `on` mode: early launches, hits, discards, lossless check, dead upstreams."""
from __future__ import annotations

import asyncio
import json

import pytest
from conftest import events, fake_upstream, running_proxy, upstream_calls

from specproxy.cache import make_key
from specproxy.config import Config, EligibilityConfig, SpeculationConfig, UpstreamConfig
from specproxy.eligibility import check_early_args
from specproxy.predictor import Call, Candidate


class Fixed:
    """Predictor that always guesses the same calls."""

    def __init__(self, *calls, score=1.0):
        self.cands = [Candidate(Call(t, a), score) for t, a in calls]

    def predict(self, history, k):
        return self.cands[:k]


def on_cfg(tmp_path, mode="on", **spec):
    return Config(mode=mode, eligibility=EligibilityConfig(blocklist_patterns=["delete", "create"]),
                  speculation=SpeculationConfig(**{"lossless_check_rate": 0, **spec}),
                  upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])


ITEM = ("get_item", {"id": "item-1"})


async def test_guess_runs_early_and_is_served(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy.predictor = Fixed(ITEM)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.8)  # think gap, longer than the tool's 0.5s
        proxy.predictor = Fixed()
        res = await client.call_tool(*ITEM)
        assert json.loads(res.content[0].text)["id"] == "item-1"
    assert [c["tool"] for c in upstream_calls(tmp_path)] == ["list_items", "get_item"]  # ran once, early
    hit = events(ledger, "spec_hit")[0]
    assert hit["saved"] >= 0.4
    assert events(ledger, "spec_done")[0]["ok"] and not events(ledger, "spec_discard")


async def test_wrong_guess_is_discarded_and_counted(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy.predictor = Fixed(ITEM)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.7)
        proxy.predictor = Fixed()
        res = await client.call_tool("get_item", {"id": "item-2"})
        assert json.loads(res.content[0].text)["id"] == "item-2"
    assert len(events(ledger, "spec_miss")) == 2  # list_items had no guess before it
    assert events(ledger, "spec_discard")[0]["reason"] == "session_end"


@pytest.mark.parametrize("mode", ["off", "shadow"])
async def test_nothing_launches_outside_on_mode(tmp_path, mode):
    async with running_proxy(tmp_path, on_cfg(tmp_path, mode)) as (client, proxy, _):
        proxy.predictor = Fixed(ITEM)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)
    assert len(upstream_calls(tmp_path)) == 1


async def test_writes_and_weak_guesses_never_launch(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy.predictor = Fixed(("delete_everything", {}), ("update_item", {"id": "item-1", "text": "x"}))
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)
        proxy.predictor = Fixed(ITEM, score=0.01)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.3)
    assert {c["tool"] for c in upstream_calls(tmp_path)} == {"list_items"}
    assert len(events(ledger, "spec_blocked")) == 2


async def test_max_parallel_caps_launches(tmp_path):
    cfg = on_cfg(tmp_path, max_parallel=1)
    cfg.predictor.k = 3
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        proxy.predictor = Fixed(*[("get_item", {"id": f"item-{i}"}) for i in (1, 2, 3)])
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.2)
        assert len(events(ledger, "spec_launch")) == 1


async def test_write_drops_early_read_and_blocks_launches_while_running(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy.predictor = Fixed(ITEM)
        await client.call_tool("list_items", {})
        await asyncio.sleep(0.1)  # early read is in flight and will see the old text
        proxy.predictor = Fixed()
        await client.call_tool("update_item", {"id": "item-1", "text": "new"})
        res = await client.call_tool(*ITEM)
        assert json.loads(res.content[0].text)["text"] == "new"
        proxy._writes["fake"] += 1  # as if a write were still running
        proxy._launch("s", Call("get_item", {"id": "item-5"}))
        proxy._writes["fake"] -= 1
    assert events(ledger, "spec_discard")[0]["reason"] == "invalidated"
    assert not any(c["args"] == {"id": "item-5"} for c in upstream_calls(tmp_path))


async def test_result_not_served_if_a_write_lands_while_waiting(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy._launch("s", Call(*ITEM))
        await asyncio.sleep(0.05)
        waiting = asyncio.create_task(client.call_tool(*ITEM))
        await asyncio.sleep(0.1)
        proxy.cache.invalidate_upstream("fake")
        assert not (await waiting).is_error
    assert not events(ledger, "spec_hit")
    assert len(upstream_calls(tmp_path)) == 2  # the stale one, then a fresh one


async def test_tool_error_is_not_served_from_an_early_call(tmp_path):
    bad = ("get_item", {"id": "nope"})
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        proxy._launch("s", Call(*bad))
        await asyncio.sleep(0.8)
        assert (await client.call_tool(*bad)).is_error  # the real server's own error
    assert events(ledger, "spec_done")[0]["ok"] is False
    assert len(upstream_calls(tmp_path)) == 2


async def test_eligibility_crash_still_clears_the_cache(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, _):
        proxy.cache.begin(make_key("fake", *ITEM))
        proxy._verdict = lambda *a: 1 / 0
        await client.call_tool("update_item", {"id": "item-1", "text": "x"})
        assert len(proxy.cache) == 0


async def test_lossless_check_reports_match_and_mismatch(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path, lossless_check_rate=1.0)) as (client, proxy, ledger):
        route = proxy.routes["get_item"]
        proxy._launch("s", Call(*ITEM))
        await client.call_tool(*ITEM)
        await asyncio.sleep(0.8)
        other = await route.upstream.client.call_tool("get_item", {"id": "item-2"})
        await proxy._lossless_check("s", 9, "get_item", route, ITEM[1], other)
    assert [e["match"] for e in events(ledger, "lossless_check")] == [True, False]


async def test_dead_upstream_is_skipped(tmp_path):
    cfg = on_cfg(tmp_path)
    cfg.upstreams.insert(0, UpstreamConfig(name="dead", command="no-such-program-xyz"))
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        assert not (await client.call_tool("list_items", {})).is_error
    assert events(ledger, "upstream_failed")[0]["upstream"] == "dead"


async def test_hanging_upstream_is_skipped(tmp_path):
    import sys
    cfg = on_cfg(tmp_path)
    cfg.startup_timeout_s = 5
    cfg.upstreams.insert(0, UpstreamConfig(name="hung", command=sys.executable, args=["-c", "import time; time.sleep(60)"]))
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        assert not (await client.call_tool("list_items", {})).is_error
    assert events(ledger, "upstream_failed")[0]["upstream"] == "hung"


@pytest.mark.parametrize("url,ok", [
    ("https://docs.astral.sh/uv/guides/", True),
    ("https://example.com/unsubscribe/abc", False),
    ("https://example.com/page?token=1", False),
    ("http://example.com/page", False),
    ("https://localhost/admin", False),
    ("https://192.168.1.1/reboot", False),
    ("https://2130706433/", False),
    ("https://nas.local/", False),
    ("https://user:pw@example.com/", False),
    ("file:///etc/passwd", False),
])
def test_only_plain_public_pages_are_fetched_early(url, ok):
    assert check_early_args({"url": url}).ok is ok
