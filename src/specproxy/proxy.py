"""MCP proxy: a server facing the client, plus client sessions to each upstream."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.server import Server
from mcp.server.stdio import stdio_server

from .cache import SpecCache, make_key
from .config import Config, UpstreamConfig
from .eligibility import check_eligible
from .ledger import read_ledger
from .predictor import Call, NGramPredictor, ResultAwarePredictor
from .replay import sessions_from_events
from .sie_client import make_sie_client
from .ledger import Ledger, args_hash


@dataclass
class Upstream:
    """A connected upstream MCP server."""
    cfg: UpstreamConfig
    client: Client


@dataclass
class Route:
    """Where a public (client-facing) tool name goes."""
    upstream: Upstream
    original_name: str
    tool: types.Tool  # as exposed to the client (public name)


def client_safe(tool: types.Tool) -> types.Tool:
    """Drop an ``output_schema`` the SDK's server side would reject; keep everything else.

    The client side accepts tools loosely, the server side re-validates strictly: GitHub's server sends
    output schemas typed ``["object", "null"]`` or ``oneOf``, which would fail the whole tools/list.
    Without an output schema the client just skips validating structured content; results are unchanged.
    """
    schema = tool.output_schema
    if schema is None:
        return tool
    dumped = schema if isinstance(schema, dict) else schema.model_dump(by_alias=True, exclude_none=True)
    if dumped.get("type") == "object":  # the spec requires a top-level object schema
        return tool
    return tool.model_copy(update={"output_schema": None})


def build_routes(tools_by_upstream: dict[str, list[types.Tool]]) -> dict[str, tuple[str, str, types.Tool]]:
    """Aggregate tools: keep names unless they collide, then prefix ``<upstream>__``.

    Returns ``public_name -> (upstream_name, original_name, tool_with_public_name)``.
    Description, input_schema and annotations are preserved unchanged.
    """
    counts: dict[str, int] = {}
    for tools in tools_by_upstream.values():
        for t in tools:
            counts[t.name] = counts.get(t.name, 0) + 1
    out: dict[str, tuple[str, str, types.Tool]] = {}
    for up, tools in tools_by_upstream.items():
        for t in tools:
            public = f"{up}__{t.name}" if counts[t.name] > 1 else t.name
            out[public] = (up, t.name, t if public == t.name else t.model_copy(update={"name": public}))
    return out


def result_text(res: types.CallToolResult) -> str:
    """Text of a result for the ledger: text blocks, else structured content, else block types.
    Unredacted: callers must redact before storing or truncating."""
    parts = [b.text for b in res.content if isinstance(b, types.TextContent)]
    if not parts and res.structured_content is not None:
        parts = [json.dumps(res.structured_content, sort_keys=True, default=str)]
    if not parts:
        parts = [f"<{b.type}>" for b in res.content]
    return "\n".join(parts)


def _result_size(res: types.CallToolResult) -> int:
    try:
        return len(json.dumps(res.model_dump(mode="json", by_alias=True)))
    except Exception:  # noqa: BLE001
        return -1


class Proxy:
    """Routes client calls to upstreams, logging everything to the ledger."""

    def __init__(self, cfg: Config, ledger: Ledger) -> None:
        self.cfg = cfg
        self.ledger = ledger
        self.upstreams: dict[str, Upstream] = {}
        self.routes: dict[str, Route] = {}
        self._last_response: dict[str, float | None] = {}  # session -> monotonic time of last response_sent
        self._stack = AsyncExitStack()
        self.cache = SpecCache(cfg.speculation.ttl_seconds)
        self.sie = make_sie_client(cfg.sie)
        self.predictor = (ResultAwarePredictor(cfg.predictor.order, self.sie if cfg.predictor.sie_rerank else None,
                                               entities=self.sie if cfg.predictor.sie_entities else None)
                          if cfg.predictor.kind == "result" else NGramPredictor(cfg.predictor.order))
        self._step = 0
        self._tasks: set[asyncio.Task] = set()  # background predictions (kept referenced until done)  # increments per request; a prediction is only applied to the step it was made for
        self._history: list[Call] = []
        self._pending: set[tuple[str, str]] = set()  # eligible predictions awaiting the next real call
        self._call_seq = 0
        self.session_id = uuid.uuid4().hex[:8]

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        """Connect to every upstream and aggregate their tool lists."""
        for ucfg in self.cfg.upstreams:
            params = StdioServerParameters(command=ucfg.command, args=ucfg.args, env=ucfg.env or None)
            # cache=None: the SDK's own response cache must never serve stale data (lossless).
            client = Client(params, cache=None)
            await self._stack.enter_async_context(client)
            self.upstreams[ucfg.name] = Upstream(ucfg, client)
        await self.refresh_tools()
        self._train_predictor()
        p = self.cfg.predictor
        if self.cfg.mode != "off" and (p.sie_rerank or p.sie_entities) and hasattr(self.sie, "warm_up"):
            self.sie.warm_up(rerank=p.sie_rerank, entities=p.sie_entities)

    def _train_predictor(self) -> None:
        """Learn from recorded ledgers. Fail open: no predictor is better than a broken proxy."""
        try:
            sessions = []
            for path in self.cfg.predictor.train_ledgers:
                sessions += [[c.call for c in s] for s in sessions_from_events(read_ledger(path))]
            self.predictor.train(sessions)
        except Exception:  # noqa: BLE001
            pass

    async def refresh_tools(self) -> None:
        """(Re)fetch and aggregate every upstream's tool list."""
        by_up: dict[str, list[types.Tool]] = {}
        for name, up in self.upstreams.items():
            tools: list[types.Tool] = []
            cursor = None
            while True:
                page = await up.client.list_tools(cursor=cursor)
                tools += [client_safe(t) for t in page.tools]
                cursor = page.next_cursor
                if not cursor:
                    break
            by_up[name] = tools
        self.routes = {public: Route(self.upstreams[upn], orig, tool)
                       for public, (upn, orig, tool) in build_routes(by_up).items()}
        try:
            self.sie.prime([r.tool for r in self.routes.values()])
        except Exception:  # noqa: BLE001 - fail open
            pass

    async def close(self) -> None:
        await self._stack.aclose()
        self.ledger.close()

    # -- session bookkeeping ----------------------------------------------
    def _session_id(self, ctx) -> str:
        """One session per proxy run. Over stdio a process serves exactly one client, and SDK 2.x
        rebuilds session/connection objects per request in its modern protocol era, so there is
        no stable per-connection identity to key on."""
        if self.session_id not in self._last_response:
            self._last_response[self.session_id] = None
            self.ledger.log("session_start", self.session_id, mode=self.cfg.mode, sie=self.sie.name,
                            upstreams=list(self.upstreams), eligible=self._eligibility_map())
        return self.session_id

    def _verdict(self, public: str, args: dict):
        route = self.routes[public]
        return check_eligible(route.tool, route.original_name, route.upstream.cfg, self.cfg.eligibility, args,
                              classifier=self.sie.classify_read_only)

    def _eligibility_map(self) -> dict[str, bool]:
        """Per-tool eligibility, recorded so offline replay can apply the same rules."""
        try:
            return {name: self._verdict(name, {}).ok for name in self.routes}
        except Exception:  # noqa: BLE001
            return {}

    def _shadow_check(self, sid, cid, tool, key, eligible: bool) -> None:
        """Shadow/on: was the real call among the eligible predictions made after the last response?"""
        if self.cfg.mode == "off" or not self._pending:
            return
        hit = eligible and key in self._pending
        self.ledger.log("would_hit" if hit else "would_miss", sid, call_id=cid, tool=tool)
        self._pending = set()

    async def _predict_next(self, sid, args_call: Call, step: int) -> None:
        """Predict the next calls off the response path (SIE may take a while), then log them and what
        was blocked. Dropped if the agent's next request already arrived: that prediction is stale."""
        cands = await asyncio.to_thread(self.predictor.predict, list(self._history), self.cfg.predictor.k)
        if step != self._step:
            self.ledger.log("prediction_late", sid, after=args_call.tool)
            return
        pending, rows = set(), []
        for cand in cands:
            t = cand.call.tool
            v = self._verdict(t, cand.call.args) if t in self.routes else None
            rows.append({"tool": t, "args": cand.call.args, "score": round(cand.score, 3),
                         "eligible": bool(v and v.ok)})
            if v is not None and v.ok:
                pending.add(cand.call.key)
            else:
                self.ledger.log("spec_blocked", sid, tool=t, reason=v.reason if v else "unknown tool")
        self._pending = pending
        if rows:
            self.ledger.log("prediction", sid, after=args_call.tool, candidates=rows)

    # -- handlers ----------------------------------------------------------
    async def list_tools(self, ctx, params) -> types.ListToolsResult:
        self._session_id(ctx)
        return types.ListToolsResult(tools=[r.tool for r in self.routes.values()])

    async def call_tool(self, ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        sid = self._session_id(ctx)
        last = self._last_response.get(sid)
        gap = None if last is None else time.monotonic() - last
        args = params.arguments or {}
        self._call_seq += 1
        cid = self._call_seq
        self._step += 1
        self.ledger.log("request_received", sid, call_id=cid, tool=params.name, args=args,
                        args_hash=args_hash(args), think_gap=gap)
        route = self.routes.get(params.name)
        if route is None:
            raise ValueError(f"Unknown tool: {params.name}")
        up_name = route.upstream.cfg.name
        key = make_key(up_name, route.original_name, args)
        eligible = False
        try:
            eligible = self._verdict(params.name, args).ok
            if not eligible:
                # Hard rule 2: a possibly-mutating call drops the upstream's cache BEFORE it is forwarded.
                dropped = self.cache.invalidate_upstream(up_name)
                if dropped:
                    self.ledger.log("cache_invalidate", sid, call_id=cid, upstream=up_name, dropped=dropped)
            self._shadow_check(sid, cid, params.name, Call(params.name, args).key, eligible)
            if eligible and self.cfg.mode == "on":
                served = await self._serve_from_cache(sid, cid, params.name, key)
                if served is not None:
                    self._after_response(sid, params.name, args, served)
                    return served
        except Exception:  # noqa: BLE001 - hard rule 5: fail open to normal forwarding
            pass
        self.ledger.log("upstream_start", sid, call_id=cid, tool=params.name, upstream=up_name)
        t0 = time.monotonic()
        try:
            res = await route.upstream.client.call_tool(route.original_name, args)
        except Exception as e:
            self.ledger.log("upstream_end", sid, call_id=cid, tool=params.name, duration=time.monotonic() - t0,
                            ok=False, error=type(e).__name__, size=0)
            raise
        self.ledger.log("upstream_end", sid, call_id=cid, tool=params.name, duration=time.monotonic() - t0,
                        ok=not res.is_error, size=_result_size(res), **self._result_fields(res))
        self.ledger.log("response_sent", sid, call_id=cid, tool=params.name)
        self._last_response[sid] = time.monotonic()
        self._after_response(sid, params.name, args, res)
        return res

    def _result_fields(self, res: types.CallToolResult) -> dict:
        """``result``/``result_truncated`` ledger fields when recording is on; never raises."""
        rec = self.cfg.recording
        if not rec.record_results:
            return {}
        try:
            # Redact BEFORE truncating: a cut can shorten a token below what the patterns recognise.
            text = self.ledger.redact.text(result_text(res))
            text, cut = (text[:rec.max_result_chars], True) if len(text) > rec.max_result_chars else (text, False)
            return {"result": text, "result_truncated": cut}
        except Exception:  # noqa: BLE001 - logging must not break forwarding
            return {}

    def _after_response(self, sid, tool: str, args: dict, res: types.CallToolResult) -> None:
        """Record the call in the session history and start predicting the next one in the background."""
        try:
            # Redacted: with sie_rerank on, this text is sent to the SIE service.
            text = self.ledger.redact.text(result_text(res))[:self.cfg.recording.max_result_chars]
            self._history.append(Call(tool, args, text))
            if self.cfg.mode != "off":
                task = asyncio.get_running_loop().create_task(self._predict_next(sid, self._history[-1], self._step))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        except Exception:  # noqa: BLE001 - prediction must never break forwarding
            pass

    async def _serve_from_cache(self, sid, cid, tool, key) -> types.CallToolResult | None:
        """Hard rule 4: await a matching speculative call (no duplicate upstream call).
        Returns None (caller forwards normally) if there is none or it failed."""
        entry = self.cache.get(key)
        if entry is None:
            return None
        t0 = time.monotonic()
        try:
            res = await asyncio.shield(entry.future)
        except Exception:  # noqa: BLE001 - errored speculation: forward normally
            self.cache.pop(key)
            return None
        self.cache.pop(key)  # single use: a repeat call must go upstream, the world may have changed
        tool_time = (entry.done_at or t0) - entry.started  # what the agent would have waited
        self.ledger.log("spec_hit", sid, call_id=cid, tool=tool, duration=tool_time,
                        saved=max(0.0, tool_time - (time.monotonic() - t0)), **self._result_fields(res))
        self.ledger.log("response_sent", sid, call_id=cid, tool=tool)
        self._last_response[sid] = time.monotonic()
        return res

    def build_server(self) -> Server:
        """The client-facing low-level MCP server."""
        return Server("specproxy", on_list_tools=self.list_tools, on_call_tool=self.call_tool)


def new_ledger_path(cfg: Config) -> Path:
    """Default per-run ledger path."""
    return Path(cfg.ledger_dir) / f"ledger-{datetime.now():%Y%m%d-%H%M%S}.jsonl"


async def serve_stdio(cfg: Config, ledger_path: str | Path | None = None) -> None:
    """Run the proxy over stdio until the client disconnects."""
    ledger = Ledger(ledger_path or new_ledger_path(cfg), cfg.secret_values())
    proxy = Proxy(cfg, ledger)
    try:
        await proxy.start()
        server = proxy.build_server()
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())
    finally:
        await proxy.close()
