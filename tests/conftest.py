from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from mcp import Client

from specproxy.config import Config, UpstreamConfig
from specproxy.ledger import Ledger, read_ledger
from specproxy.proxy import Proxy

FAKE = str(Path(__file__).parent / "fake_server.py")


def fake_upstream(name="fake", env=None, trusted=True) -> UpstreamConfig:
    return UpstreamConfig(name=name, command=sys.executable, args=[FAKE], env=env or {}, trusted=trusted)


@asynccontextmanager
async def running_proxy(tmp_path, cfg: Config | None = None, secrets=None):
    """Yield (client, proxy, ledger_path): a client connected in-process to a live proxy."""
    cfg = cfg or Config(upstreams=[fake_upstream(env={"FAKE_CALL_LOG": str(tmp_path / "calls.jsonl")})])
    if cfg.ledger_dir == "data":  # never learn from (or write to) the repo's own ledgers in a test
        cfg.ledger_dir = str(tmp_path / "own")
    path = tmp_path / "ledger.jsonl"
    proxy = Proxy(cfg, Ledger(path, secrets or cfg.secret_values()))
    await proxy.start()
    try:
        async with Client(proxy.build_server(), mode="legacy") as client:
            yield client, proxy, path
    finally:
        await proxy.close()


def events(path, name=None):
    ev = read_ledger(path)
    return [e for e in ev if name is None or e["event"] == name]


def upstream_calls(tmp_path) -> list[dict]:
    import json
    p = tmp_path / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def proxy_ctx(tmp_path):
    return lambda cfg=None, secrets=None: running_proxy(tmp_path, cfg, secrets)
