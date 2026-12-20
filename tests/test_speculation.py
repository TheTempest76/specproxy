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


def test_list_shaped_structured_content_reaches_older_clients():
    import mcp_types as types
    from specproxy.proxy import result_for
    text = [types.TextContent(type="text", text="[1]")]
    both = types.CallToolResult(content=text, structured_content=[1])
    assert result_for(both, "2026-07-28") is both
    old = result_for(both, "2025-11-25")
    assert old.structured_content is None and old.content == text
    only_data = result_for(types.CallToolResult(content=[], structured_content=[1]), "2025-11-25")
    assert only_data.content[0].text == "[1]"      # nothing is lost
    obj = types.CallToolResult(content=text, structured_content={"a": 1})
    assert result_for(obj, "2025-11-25") is obj


def test_predictor_opens_the_next_item_from_an_earlier_list():
    from specproxy.predictor import ResultAwarePredictor

    def session(repo, *nums):
        listing = json.dumps([{"number": n} for n in nums])
        return [Call("list_issues", {"repo": repo, "perPage": 5}, listing)] + [
            Call("issue_read", {"repo": repo, "issue_number": n, "perPage": 50}, "body") for n in nums]
    p = ResultAwarePredictor()
    p.train([session("a", 1, 2, 3), session("b", 4, 5, 6)])
    live = session("c", 7, 8, 9)
    assert p.predict(live[:1], 3)[0].call.args == {"repo": "c", "issue_number": 7, "perPage": 50}
    after_first = [c.call.args["issue_number"] for c in p.predict(live[:2], 2)]
    assert after_first == [8, 9]                   # 7 is done; the list is two calls back


def test_demo_schedule_keeps_the_recorded_rhythm():
    from specproxy.demo import schedule
    from specproxy.replay import RecordedCall
    rec = lambda start, dur: RecordedCall("t", {}, None, dur, True, start=start)
    # list; then two overlapping reads that both followed the list; then one after the second read
    plan = schedule([rec(0, 1), rec(3, 1), rec(3.5, 2), rec(6, 1)])
    assert plan == [(None, 0.0), (0, 2.0), (0, 2.5), (2, 0.5)]


def test_the_opening_think_is_read_from_the_recording_and_played_before_the_first_call():
    from specproxy.demo import schedule
    from specproxy.replay import sessions_from_events
    ask = lambda i, t: {"event": "request_received", "session": "s", "call_id": i, "t": t, "tool": "t", "args": {}}
    end = lambda i, t: {"event": "upstream_end", "session": "s", "call_id": i, "t": t, "duration": 1.0}
    events = [{"event": "session_start", "session": "s", "t": 10.0}, ask(1, 12.5), ask(2, 13.0), end(1, 13.5),
              end(2, 14.0), ask(3, 16.0), end(3, 17.0)]
    [session] = sessions_from_events(events)
    assert schedule(session) == [(None, 2.5), (None, 3.0), (1, 2.0)]  # two opening calls, then one that followed
    [without] = sessions_from_events(events[1:])  # a ledger with no session_start
    assert schedule(without)[0] == (None, 0.0)


async def test_demo_runs_both_lanes_and_never_replays_a_write(tmp_path):
    from specproxy.demo import Demo
    from specproxy.replay import RecordedCall
    cfg = on_cfg(tmp_path)
    cfg.predictor.kind = "result"
    rec = lambda start, tool, result, **a: RecordedCall(tool, a, None, 0.5, True, result, start)
    s = lambda first: [rec(0, "list_items", json.dumps([{"id": first}])), rec(1.5, "get_item", "{}", id=first)]
    write = [rec(0, "list_items", "[]"), rec(1, "delete_everything", "ok")]
    demo = Demo(cfg, {"a": s("item-1"), "b": s("item-1"), "bad": write}, tmp_path / "out")
    async with demo.connected():
        assert [x["id"] for x in demo.info()["sessions"]] == ["a", "b"]
        with pytest.raises(ValueError):
            await demo.run("bad")
        await demo.run("a")
        end = demo.run_events[-1]
        assert (end["kind"], end["same"], end["compared"]) == ("run_end", 2, 2)
        compared = [e for e in demo.run_events if e["kind"] == "compared"]
        assert [(c["tool"], c["same"]) for c in compared] == [("list_items", True), ("get_item", True)]
        assert compared[0]["off"] == compared[0]["on"] != ""
        blocked = await demo.guess_write()
    assert "error" in blocked  # the fake server has none of GitHub's write tools
    assert not any(c["tool"] == "delete_everything" for c in upstream_calls(tmp_path))


async def test_demo_with_hidden_tools_guesses_from_embeddings_next_to_a_plain_lane(tmp_path, monkeypatch):
    """Items are hidden from training; learnt from "search -> search" only. The right lane is
    given the analogy machinery; the left one stays a plain pass-through."""
    from specproxy import demo as demo_mod
    from specproxy.replay import RecordedCall
    monkeypatch.setattr(demo_mod, "FAMILIES", {"item": {"list_items", "get_item"}})
    cfg = on_cfg(tmp_path)
    cfg.predictor.kind = "result"
    rec = lambda start, tool, result, **a: RecordedCall(tool, a, None, 0.5, True, result, start)
    items = lambda: [rec(0, "list_items", '["item-1"]'), rec(1.2, "get_item", "{}", id="item-1")]
    searches = [rec(0, "search", "[]", q="a"), rec(1, "search", "[]", q="b")]
    demo = demo_mod.Demo(cfg, {"a": items(), "b": items(), "c": searches}, tmp_path / "out")
    async with demo.connected():
        off, on = demo.proxies["off"], demo.proxies["on"]
        await demo.run("a", unseen=True)  # the stub SIE has no embeddings: say so instead of faking it
        assert demo.run_events[-1]["kind"] == "run_error" and "no embeddings" in demo.run_events[-1]["error"]
        assert off.cfg.mode == "off"
        on.sie.embed = lambda texts, model=None, background=True: [[float(len(t)), 1.0] for t in texts]
        await demo.run("a", unseen=True)
        start, end = demo.run_events[0], demo.run_events[-1]
        assert (start["hidden"], start["trained_on"], start["embedding"]["tools"]) == ("item", 1, 5)
        assert (end["kind"], end["same"]) == ("run_end", 2)
        assert on.predictor.transfer is not None and off.predictor.transfer is None
        assert off.cfg.mode == "off" and demo.saved_path.exists()
        assert not any(e["kind"] == "spec_launch" and e["lane"] == "off" for e in demo.run_events)
        with pytest.raises(ValueError):
            await demo.run("c", unseen=True)


async def test_demo_replays_a_marked_read_the_word_blocklist_trips_on_but_never_a_write(tmp_path):
    from specproxy.demo import Demo
    cfg = on_cfg(tmp_path)
    cfg.eligibility.blocklist_patterns += ["search", "update"]
    async with Demo(cfg, {}, tmp_path / "out").connected() as demo:
        assert not demo.proxies["on"]._verdict("search", {}).ok and demo._reads("search", {"q": "x"})
        assert not demo._reads("delete_everything", {}) and not demo._reads("update_item", {}) and not demo._reads("nope", {})


def test_demo_sessions_from_several_folders_keep_apart(tmp_path, monkeypatch):
    from specproxy import demo as demo_mod
    monkeypatch.setattr(demo_mod, "load_sessions", lambda folder: {"session-00": [folder.name]})
    assert demo_mod.load_folders(["x/sessions", "x/files"]) == {"session-00": ["sessions"], "files/session-00": ["files"]}
