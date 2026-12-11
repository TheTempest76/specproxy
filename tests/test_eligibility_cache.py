from __future__ import annotations

import asyncio
import json

import mcp_types as types

from specproxy.cache import SpecCache, make_key
from specproxy.config import Config, EligibilityConfig, SpeculationConfig, UpstreamConfig
from specproxy.eligibility import check_eligible

from conftest import events, fake_upstream, running_proxy, upstream_calls

ELIG = EligibilityConfig(blocklist_patterns=["create", "delete", "update"])


def tool(name, desc="", read_only=None, destructive=None):
    ann = None if read_only is None and destructive is None else types.ToolAnnotations(
        read_only_hint=read_only, destructive_hint=destructive)
    return types.Tool(name=name, description=desc, input_schema={"type": "object"}, annotations=ann)


def up(trusted):
    return UpstreamConfig(name="u", command="x", trusted=trusted)


def verdict(t, trusted=True, cfg=ELIG, classifier=None):
    return check_eligible(t, t.name, up(trusted), cfg, {}, classifier)


# -- eligibility (rule 1) ----------------------------------------------------
def test_trusted_readonly_is_eligible():
    assert verdict(tool("get_item", "Get one", read_only=True)).ok


def test_untrusted_upstream_denied_even_if_annotated():
    assert not verdict(tool("get_item", read_only=True), trusted=False).ok


def test_missing_annotation_denied():
    assert not verdict(tool("get_item")).ok


def test_destructive_hint_denied():
    assert not verdict(tool("get_item", read_only=True, destructive=True)).ok


def test_blocklist_beats_annotation_and_allowlist():
    t = tool("create_issue", read_only=True)
    cfg = EligibilityConfig(blocklist_patterns=["create"], allowlist_tools=["create_issue"])
    assert not verdict(t, cfg=cfg).ok


def test_blocklist_checks_description():
    assert not verdict(tool("do_thing", "Deletes the record", read_only=True)).ok


def test_allowlist_grants_on_untrusted_upstream():
    cfg = EligibilityConfig(blocklist_patterns=[], allowlist_tools=["get_item"])
    assert verdict(tool("get_item"), trusted=False, cfg=cfg).ok


def test_classifier_can_veto_but_not_grant():
    ro = tool("get_item", read_only=True)
    assert not verdict(ro, classifier=lambda t, a: False).ok
    assert not verdict(tool("get_item"), classifier=lambda t, a: True).ok  # no annotation: still denied


def test_classifier_error_fails_closed():
    def boom(t, a):
        raise RuntimeError
    assert not verdict(tool("get_item", read_only=True), classifier=boom).ok


# -- cache (rule 3, 4) --------------------------------------------------------
def test_key_canonicalises_args():
    assert make_key("u", "t", {"b": 1, "a": 2}) == make_key("u", "t", {"a": 2, "b": 1})
    assert make_key("u", "t", {"a": 1}) != make_key("u", "t", {"a": "1"})  # no fuzzy matching


async def test_begin_dedupes_and_invalidate_is_per_upstream():
    c = SpecCache()
    k1, k2 = make_key("a", "t", {}), make_key("b", "t", {})
    assert c.begin(k1) is not None and c.begin(k1) is None
    c.begin(k2)
    assert c.invalidate_upstream("a") == 1
    assert c.get(k1) is None and c.get(k2) is not None


async def test_ttl_expires_finished_entries():
    c = SpecCache(ttl_seconds=0.05)
    k = make_key("a", "t", {})
    e = c.begin(k)
    c.finish(e, types.CallToolResult(content=[]))
    assert c.get(k) is not None
    await asyncio.sleep(0.1)
    assert c.get(k) is None


# -- proxy integration (rules 2, 4, 5) ----------------------------------------
def on_cfg(tmp_path, mode="on"):
    # The fake get_item description mentions "update counter", which the default blocklist would
    # (correctly, conservatively) reject. Hit tests use a blocklist without that word.
    # lossless_check_rate=0: these tests count upstream calls exactly.
    return Config(mode=mode, eligibility=EligibilityConfig(blocklist_patterns=["delete", "create"]),
                  speculation=SpeculationConfig(lossless_check_rate=0),
                  upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])


async def _speculate(proxy, tool_name, args):
    """Stand-in for the future speculator: run the upstream call and park it in the cache."""
    route = proxy.routes[tool_name]
    entry = proxy.cache.begin(make_key(route.upstream.cfg.name, tool_name, args))
    res = await route.upstream.client.call_tool(tool_name, args)
    proxy.cache.finish(entry, res)


async def test_write_call_invalidates_cache_before_forwarding(tmp_path):
    cfg = Config(mode="on", upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        await _speculate(proxy, "get_item", {"id": "item-1"})
        assert len(proxy.cache) == 1
        await client.call_tool("update_item", {"id": "item-1", "text": "new"})
        assert len(proxy.cache) == 0
        res = await client.call_tool("get_item", {"id": "item-1"})
        assert json.loads(res.content[0].text)["version"] == 1  # fresh, never the stale cached read
    assert events(ledger, "cache_invalidate")[0]["dropped"] == 1


async def test_hit_served_without_second_upstream_call(tmp_path):
    cfg = on_cfg(tmp_path)
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        await _speculate(proxy, "get_item", {"id": "item-2"})
        res = await client.call_tool("get_item", {"id": "item-2"})
        assert json.loads(res.content[0].text)["id"] == "item-2"
    assert len(upstream_calls(tmp_path)) == 1
    assert len(events(ledger, "spec_hit")) == 1


async def test_hit_is_single_use_and_logs_tool_time(tmp_path):
    async with running_proxy(tmp_path, on_cfg(tmp_path)) as (client, proxy, ledger):
        await _speculate(proxy, "get_item", {"id": "item-2"})
        await client.call_tool("get_item", {"id": "item-2"})
        await client.call_tool("get_item", {"id": "item-2"})  # repeat must go upstream
    assert len(upstream_calls(tmp_path)) == 2
    hit = events(ledger, "spec_hit")[0]
    assert hit["duration"] >= 0.4  # the original tool time (fake sleeps 0.5s), what analyze needs
    assert 0 <= hit["saved"] <= hit["duration"]


async def test_real_call_awaits_inflight_spec(tmp_path):
    cfg = on_cfg(tmp_path)
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        task = asyncio.create_task(_speculate(proxy, "get_item", {"id": "item-3"}))
        await asyncio.sleep(0.1)  # spec is now in flight (upstream takes 0.5s)
        await client.call_tool("get_item", {"id": "item-3"})
        await task
    assert len(upstream_calls(tmp_path)) == 1  # no duplicate


async def test_errored_spec_falls_back_to_forwarding(tmp_path):
    cfg = on_cfg(tmp_path)
    async with running_proxy(tmp_path, cfg) as (client, proxy, _):
        e = proxy.cache.begin(make_key("fake", "get_item", {"id": "item-1"}))
        proxy.cache.finish(e, None, RuntimeError("boom"))
        res = await client.call_tool("get_item", {"id": "item-1"})
        assert not res.is_error
    assert len(upstream_calls(tmp_path)) == 1


async def test_cache_never_served_outside_on_mode(tmp_path):
    cfg = on_cfg(tmp_path, "shadow")  # same eligible config as the hit tests, only the mode differs
    async with running_proxy(tmp_path, cfg) as (client, proxy, ledger):
        await _speculate(proxy, "get_item", {"id": "item-1"})
        await client.call_tool("get_item", {"id": "item-1"})
    assert len(upstream_calls(tmp_path)) == 2
    assert not events(ledger, "spec_hit")


# -- SIE seam ------------------------------------------------------------------
def test_stub_sie_vetoes_mutating_names_only():
    from specproxy.config import SIEConfig
    from specproxy.sie_client import StubSIEClient, make_sie_client
    sie = StubSIEClient()
    assert sie.classify_read_only(tool("get_issue"), {})
    assert sie.classify_read_only(tool("search_code", "Run a search"), {})   # description not scanned
    assert not sie.classify_read_only(tool("set_labels"), {})
    assert not sie.classify_read_only(tool("triggerWorkflow"), {})            # camelCase split
    # wired as an eligibility veto: trusted + readOnly is still denied when the stub objects
    assert not verdict(tool("set_labels", read_only=True), cfg=EligibilityConfig(blocklist_patterns=[]),
                       classifier=sie.classify_read_only).ok
    assert make_sie_client(SIEConfig()).name == "stub"                  # no key, no endpoint -> local stub
    real = make_sie_client(SIEConfig(api_key="k"))
    assert real.name == "superlinked"
    assert real.rerank("q", ["a", "b"]) is None  # not warmed up -> no opinion, no network call


def test_sie_key_is_redacted():
    from specproxy.config import SIEConfig
    assert "sk-secret-123" in Config(sie=SIEConfig(api_key="sk-secret-123")).secret_values()


# -- SIE classifier ------------------------------------------------------------------
def test_superlinked_classifier_uses_cached_scores_and_threshold():
    from specproxy.config import SIEConfig
    from specproxy.sie_client import SuperlinkedSIEClient
    sie = SuperlinkedSIEClient(SIEConfig(api_key="k", read_threshold=0.8))
    sie._read_scores = {"get_issue": 0.99, "mark_all_read": 0.6}
    assert sie.classify_read_only(tool("get_issue"), {})
    assert not sie.classify_read_only(tool("mark_all_read"), {})       # unsure -> veto
    assert sie.classify_read_only(tool("unscored_tool"), {})           # not scored yet -> heuristics decide
    sie._read_scores["set_labels"] = 0.99
    assert not sie.classify_read_only(tool("set_labels"), {})          # heuristic veto still wins


def test_classifier_eval_counts_false_safe_as_writes_let_through():
    from specproxy.classifier_eval import score_tools, truth_read_only
    tools = [tool("get_a", read_only=True), tool("write_b", read_only=False, destructive=True), tool("plain")]
    assert truth_read_only(tools[2]) is None  # unannotated: no ground truth, skipped
    [s] = score_tools(tools, {"x": {"get_a": True, "write_b": True, "plain": True}})
    assert (s.total, s.correct, s.false_safe, s.false_unsafe) == (2, 1, ["write_b"], [])


def test_client_safe_drops_only_non_object_output_schema():
    """GitHub's server sends output schemas typed ["object", "null"]; the SDK's server side rejects them."""
    import mcp_types as types
    from specproxy.proxy import client_safe
    bad = types.Tool.model_construct(name="get_me", description="d", input_schema={"type": "object"},
                                     output_schema={"type": ["object", "null"]})
    fixed = client_safe(bad)
    assert fixed.output_schema is None and fixed.name == "get_me" and fixed.input_schema == {"type": "object"}
    good = types.Tool(name="t", input_schema={"type": "object"}, output_schema={"type": "object"})
    assert client_safe(good) is good
