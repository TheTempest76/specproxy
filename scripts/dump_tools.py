"""Save the aggregated tool list (names, descriptions, input schemas, annotations) of the configured upstreams.

    uv run python scripts/dump_tools.py -c specproxy.yaml --out data/tools.json

Offline replay needs it to map a tool it has never seen to one it has (`--tools` on replay).
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from specproxy.config import load_config
from specproxy.ledger import Ledger
from specproxy.proxy import Proxy


async def dump(config: str, out: Path) -> None:
    cfg = load_config(config)
    cfg.mode = "off"
    proxy = Proxy(cfg, Ledger(None))
    await proxy.start()
    try:
        tools = [r.tool.model_dump(mode="json", by_alias=True, exclude_none=True) for r in proxy.routes.values()]
    finally:
        await proxy.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tools, indent=1), encoding="utf-8")
    print(f"{len(tools)} tools -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-c", "--config", default="specproxy.yaml")
    p.add_argument("--out", type=Path, default=Path("data/tools.json"))
    a = p.parse_args()
    asyncio.run(dump(a.config, a.out))
