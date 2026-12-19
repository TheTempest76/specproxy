from __future__ import annotations

import json

from specproxy.config import Config
from specproxy.ledger import Redactor
from specproxy.proxy import build_routes

from conftest import events, fake_upstream, running_proxy, upstream_calls


async def test_passthrough_call(tmp_path):
    async with running_proxy(tmp_path) as (client, proxy, ledger):
        res = await client.call_tool("list_items", {})
        assert json.loads(res.content[0].text) == [f"item-{i}" for i in range(1, 6)]
        res = await client.call_tool("get_item", {"id": "item-2"})
        assert json.loads(res.content[0].text)["version"] == 0
    names = [e["event"] for e in events(ledger)]
    assert names.count("request_received") == 2
    assert names.count("response_sent") == 2
    assert upstream_calls(tmp_path)[0]["tool"] == "list_items"


async def test_tool_error_passes_through(tmp_path):
    async with running_proxy(tmp_path) as (client, _, ledger):
        res = await client.call_tool("get_item", {"id": "nope"})
        assert res.is_error
    assert events(ledger, "upstream_end")[0]["ok"] is False


async def test_tool_list_preserves_annotations(tmp_path):
    async with running_proxy(tmp_path) as (client, _, _):
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == {"list_items", "get_item", "search", "update_item", "delete_everything"}
    assert tools["get_item"].annotations.read_only_hint is True
    assert tools["update_item"].annotations.destructive_hint is True
    assert "id" in tools["get_item"].input_schema["properties"]
    assert tools["get_item"].description == "Get one item, including its update counter."


async def test_collision_prefixes_and_routes(tmp_path):
    cfg = Config(upstreams=[fake_upstream("a"), fake_upstream("b")])
    async with running_proxy(tmp_path, cfg) as (client, _, _):
        names = {t.name for t in (await client.list_tools()).tools}
        assert "a__get_item" in names and "b__get_item" in names and "get_item" not in names
        res = await client.call_tool("b__get_item", {"id": "item-1"})
        assert not res.is_error


def test_build_routes_keeps_unique_names():
    from mcp_types import Tool
    t = lambda n: Tool(name=n, input_schema={"type": "object"})
    r = build_routes({"x": [t("one"), t("dup")], "y": [t("dup")]})
    assert set(r) == {"one", "x__dup", "y__dup"}
    assert r["y__dup"][1] == "dup"  # original name preserved for routing


async def test_think_gap_logged(tmp_path):
    async with running_proxy(tmp_path) as (client, _, ledger):
        await client.call_tool("search", {"q": "a"})
        await client.call_tool("search", {"q": "b"})
    reqs = events(ledger, "request_received")
    assert reqs[0]["think_gap"] is None and reqs[1]["think_gap"] >= 0


async def test_secrets_redacted_in_ledger(tmp_path):
    secret = "supersecretvalue123"
    cfg = Config(upstreams=[fake_upstream(env={"MY_TOKEN": secret})])
    async with running_proxy(tmp_path, cfg) as (client, _, ledger):
        await client.call_tool("search", {"q": f"find {secret}", "api_key": "abc",
                                          "note": "Bearer abcdefghijklmnop"})
    raw = ledger.read_text()
    assert secret not in raw and "abcdefghijklmnop" not in raw
    assert '"api_key": "[REDACTED]"' in raw


def test_redactor_patterns():
    r = Redactor(["hunter2hunter2"])
    out = r({"Authorization": "x", "n": "ghp_" + "a" * 30, "m": "pw hunter2hunter2"})
    assert out["Authorization"] == "[REDACTED]" and "ghp_" not in out["n"] and "hunter2" not in out["m"]


def test_yaml_unquoted_off_on(tmp_path):
    from specproxy.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("mode: off\nupstreams: []\n")
    assert load_config(p).mode == "off"
    p.write_text("mode: on\n")
    assert load_config(p).mode == "on"


def test_result_text_reads_embedded_text_resources():
    """GitHub's get_file_contents returns the file as an embedded resource: the predictor needs its text."""
    import mcp_types as types
    from specproxy.proxy import result_text
    res = types.CallToolResult(content=[
        types.TextContent(type="text", text="successfully downloaded text file"),
        types.EmbeddedResource(type="resource", resource=types.TextResourceContents(
            uri="repo://pallets/flask/README.md", text="See CONTRIBUTING.md to get started.")),
    ])
    assert "CONTRIBUTING.md" in result_text(res)
