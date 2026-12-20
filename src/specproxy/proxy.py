"""MCP proxy: a server facing the client, plus client sessions to each upstream."""
from __future__ import annotations

import asyncio
import json
import random
import sys
import time
import uuid
from collections import Counter
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from .cache import Entry, SpecCache, make_key
from .config import Config, UpstreamConfig
from .eligibility import check_early_args, check_eligible
from .ledger import Ledger, args_hash, canonical_json, read_ledger
from .predictor import Call, NGramPredictor, ResultAwarePredictor
from .replay import sessions_from_events
from .sie_client import make_sie_client
from .links import LinkRanker
from .transfer import ToolTransfer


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


def result_for(res: types.CallToolResult, protocol_version: str) -> types.CallToolResult:
    """Make a result deliverable to this client. Protocol versions before 2026-07-28 only allow an *object* as
    structured content; GitHub's server also sends lists, which the SDK would turn into an error. Servers
    repeat structured content as text, so the field is dropped; if there is no text, it becomes the text."""
    data = res.structured_content
    if data is None or isinstance(data, dict) or protocol_version in MODERN_PROTOCOL_VERSIONS:
        return res
    content = res.content or [types.TextContent(type="text", text=json.dumps(data, ensure_ascii=False))]
    return res.model_copy(update={"structured_content": None, "content": content})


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
    """Text of a result for the ledger: text blocks and embedded text resources (GitHub's file contents),
    else structured content, else block types. Unredacted: callers must redact before storing or truncating."""
    parts = [b.text if isinstance(b, types.TextContent) else b.resource.text for b in res.content
             if isinstance(b, types.TextContent)
             or (isinstance(b, types.EmbeddedResource) and isinstance(b.resource, types.TextResourceContents))]
    if not parts and res.structured_content is not None:
        parts = [json.dumps(res.structured_content, sort_keys=True, default=str)]
    if not parts:
        parts = [f"<{b.type}>" for b in res.content]
    return "\n".join(parts)


def _comparable(res: types.CallToolResult) -> str:
    """What the agent sees of a result, for the lossless check (protocol metadata left out)."""
    return canonical_json([[b.model_dump(mode="json", by_alias=True, exclude={"meta"}) for b in res.content],
                           res.structured_content, bool(res.is_error)])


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
        self.cache = SpecCache(cfg.speculation.ttl_seconds, self._log_discard)
        self._spec_running = 0                  # speculative calls in flight
        self._writes: Counter[str] = Counter()  # upstream -> non-eligible calls in flight
        self._write_seq: Counter[str] = Counter()  # upstream -> non-eligible calls seen so far
        self._real_inflight: Counter[tuple] = Counter()  # forwarded calls in flight, by cache key
        self.sie = make_sie_client(cfg.sie)
        self._transfer: ToolTransfer | None = None  # set once the tool list is embedded (sie_transfer)
        self.transfer_info: dict | None = None  # what that took: tools, texts, model, seconds
        self.predictor = self._new_predictor()
        self._training: list[list[Call]] = []  # what the predictor was trained on, for retraining
        self._generation = 0  # bumped on reset_session: a retrain started before it must not swap in
        self._step = 0  # increments per request; a prediction is only applied to the step it was made for
        self._tasks: set[asyncio.Task] = set()  # background work (kept referenced until done)
        self._history: list[Call] = []
        self._pending: set[tuple[str, str]] = set()  # eligible predictions awaiting the next real call
        self._call_seq = 0
        self.session_id = uuid.uuid4().hex[:8]

    def _new_predictor(self, background: bool = False) -> NGramPredictor | ResultAwarePredictor:
        """``background``: may take its time to train (ranked links embed every training link once)."""
        p = self.cfg.predictor
        if p.kind == "ngram":
            return NGramPredictor(p.order)
        links = None
        if background and p.sie_links:
            m = self.cfg.sie.link_model
            links = LinkRanker(lambda t: self.sie.embed(t, m, background=False),
                               train_embed=lambda t: self.sie.embed(t, m))
        return ResultAwarePredictor(p.order, self.sie if p.sie_rerank else None,
                                    entities=self.sie if p.sie_entities else None, transfer=self._transfer,
                                    links=links)

    async def reset_session(self, training: list[list[Call]]) -> None:
        """Start over as if a new agent had connected, with a predictor trained on ``training``. Keeps the
        upstream connections, so the demo can run again at once."""
        await self._stop_tasks()
        self.cache.clear("session_end")
        self._history, self._pending, self._last_response = [], set(), {}
        self._step += 1
        self._generation += 1
        self.session_id = uuid.uuid4().hex[:8]
        self.predictor = self._new_predictor()
        self.predictor.train(training)
        self._training = training

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        """Connect to every upstream and aggregate their tool lists. An upstream that won't start is
        skipped; only having none at all is an error."""
        for ucfg in self.cfg.upstreams:
            params = StdioServerParameters(command=ucfg.command, args=ucfg.args, env=ucfg.env or None)
            try:
                # asyncio.timeout, not anyio's: the client keeps its own cancel scope open after we leave.
                async with asyncio.timeout(self.cfg.startup_timeout_s):
                    # cache=None: the SDK's own response cache must never serve stale data (lossless).
                    client = await self._stack.enter_async_context(Client(params, cache=None))
            except Exception as e:  # noqa: BLE001
                self._upstream_failed(ucfg.name, e)
                continue
            self.upstreams[ucfg.name] = Upstream(ucfg, client)
        if self.cfg.upstreams and not self.upstreams:
            raise RuntimeError("no upstream MCP server could be started")
        await self.refresh_tools()
        if self.cfg.mode != "off":  # off never predicts: nothing to learn
            self._train_predictor()
            if self.cfg.predictor.learn_from_use or self.cfg.predictor.sie_links:
                self._spawn(self._learn_from_use())
        p = self.cfg.predictor
        if self.cfg.mode != "off" and (p.sie_rerank or p.sie_entities) and hasattr(self.sie, "warm_up"):
            self.sie.warm_up(rerank=p.sie_rerank, entities=p.sie_entities)

    def _upstream_failed(self, name: str, error: BaseException) -> None:
        self.ledger.log("upstream_failed", self.session_id, upstream=name, error=type(error).__name__)
        print(f"specproxy: skipping upstream '{name}' ({type(error).__name__}); is it installed and running?",
              file=sys.stderr)  # stdout is the MCP channel

    def _train_predictor(self) -> None:
        """Learn from train_ledgers before serving, so the first guess is ready (about 0.3 s for 60 sessions).
        In the background it competed with the first call for the interpreter and missed the first guess.
        Fail open: no predictor is better than a broken proxy."""
        try:
            self.predictor, self._training = self._trained_predictor()
        except Exception:  # noqa: BLE001
            pass

    def _trained_predictor(self):
        """A new predictor trained on train_ledgers, and the sessions it learnt from."""
        sessions = []
        for pattern in self.cfg.predictor.train_ledgers:
            p = Path(pattern)
            paths = sorted(p.parent.glob(p.name)) if any(ch in p.name for ch in "*?[") else [p]
            for path in paths:
                sessions += [[c.call for c in s] for s in sessions_from_events(read_ledger(path))]
        pred = self._new_predictor()
        pred.train(sessions)
        return pred, sessions

    def _own_sessions(self) -> list[list[Call]]:
        """This proxy's own past sessions: the newest ledgers in ledger_dir with results recorded, not counting
        the one being written now or any already in train_ledgers."""
        p = self.cfg.predictor
        listed = set()
        for pattern in p.train_ledgers:
            q = Path(pattern)
            listed |= {x.resolve() for x in (q.parent.glob(q.name) if any(ch in q.name for ch in "*?[") else [q])}
        current = self.ledger.path.resolve() if self.ledger.path else None
        paths = sorted(Path(self.cfg.ledger_dir).glob("ledger-*.jsonl"), key=lambda x: x.stat().st_mtime)
        out = []
        for path in paths[-p.max_own_ledgers:]:
            if path.resolve() in listed or path.resolve() == current:
                continue
            for s in sessions_from_events(read_ledger(path)):
                if len(s) >= 2 and any(c.result for c in s):
                    out.append([c.call for c in s])
        return out

    async def _learn_from_use(self) -> None:
        """Retrain in the background on train_ledgers plus past use (and, with sie_links, with ranked links),
        then swap the predictor in. Fail open."""
        gen = self._generation
        try:
            own = await asyncio.to_thread(self._own_sessions) if self.cfg.predictor.learn_from_use else []
            if not own and not self.cfg.predictor.sie_links:
                return
            training = self._training + own
            pred = self._new_predictor(background=True)
            await asyncio.to_thread(pred.train, training)
            if gen == self._generation:
                self.predictor, self._training = pred, training
                self.ledger.log("predictor_trained", self.session_id, sessions=len(training), own=len(own))
        except Exception:  # noqa: BLE001
            pass

    async def _learn_live(self, history: list[Call]) -> None:
        """learn_live: retrain on the training sessions plus the session so far (structure only). Fail open."""
        gen = self._generation
        try:
            pred = self._new_predictor(background=True)
            if isinstance(pred, ResultAwarePredictor):
                await asyncio.to_thread(pred.train, self._training, True, history)
            else:
                await asyncio.to_thread(pred.train, self._training + [history])
            if gen == self._generation:
                self.predictor = pred
        except Exception:  # noqa: BLE001
            pass

    async def refresh_tools(self) -> None:
        """(Re)fetch and aggregate every upstream's tool list."""
        by_up: dict[str, list[types.Tool]] = {}
        for name, up in self.upstreams.items():
            tools: list[types.Tool] = []
            cursor = None
            try:
                while True:
                    page = await up.client.list_tools(cursor=cursor)
                    tools += [client_safe(t) for t in page.tools]
                    cursor = page.next_cursor
                    if not cursor:
                        break
            except Exception as e:  # noqa: BLE001
                self._upstream_failed(name, e)
                continue
            by_up[name] = tools
        self.routes = {public: Route(self.upstreams[upn], orig, tool)
                       for public, (upn, orig, tool) in build_routes(by_up).items()}
        try:
            self.sie.prime([r.tool for r in self.routes.values()])
        except Exception:  # noqa: BLE001 - fail open
            pass
        if self.cfg.predictor.sie_transfer and self.cfg.mode != "off":
            self._spawn(self._prepare_transfer([r.tool for r in self.routes.values()]))

    async def _prepare_transfer(self, tools: list[types.Tool]) -> None:
        """Embed the tool list once, in the background, then let the predictor use it. Fail open."""
        try:
            t0 = time.monotonic()
            tr = ToolTransfer(tools, self.sie.embed)
            if await asyncio.to_thread(tr.prepare):
                self._transfer = tr
                if isinstance(self.predictor, ResultAwarePredictor):
                    self.predictor.transfer = tr
                self.transfer_info = {"tools": len(tools), "texts": len(tr.vec) + len(tr.arg_vec),
                                      "model": self.cfg.sie.embed_model, "seconds": round(time.monotonic() - t0, 2)}
                self.ledger.log("transfer_ready", self.session_id, **self.transfer_info)
        except Exception:  # noqa: BLE001
            pass

    async def close(self) -> None:
        await self._stop_tasks()
        self.cache.clear("session_end")
        usage = getattr(self.sie, "usage", None)
        if usage:
            self.ledger.log("sie_usage", self.session_id, **{k.replace(" ", "_"): round(v, 3) for k, v in usage.items()})
        await self._stack.aclose()
        self.ledger.close()

    async def _stop_tasks(self) -> None:
        tasks = list(self._tasks)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _spawn(self, coro) -> None:
        """Run background work, keeping a reference until it finishes."""
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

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
        pending, rows, launch = set(), [], []
        for cand in cands:
            t = cand.call.tool
            v = self._verdict(t, cand.call.args) if t in self.routes else None
            if v is not None and v.ok:
                v = check_early_args(cand.call.args)
            rows.append({"tool": t, "args": cand.call.args, "score": round(cand.score, 3),
                         "eligible": bool(v and v.ok)})
            if v is not None and v.ok:
                pending.add(cand.call.key)
                if cand.score >= self.cfg.speculation.min_score:
                    launch.append(cand)
            else:
                self.ledger.log("spec_blocked", sid, tool=t, reason=v.reason if v else "unknown tool")
        self._pending = pending
        if rows:
            self.ledger.log("prediction", sid, after=args_call.tool, candidates=rows)
        if self.cfg.mode == "on":
            for cand in launch:
                self._launch(sid, cand.call)
        analogies = dict.fromkeys(c.call.tool for c in launch if c.kind[:1] == ("transfer",))
        for tool in analogies:  # after launching: explaining must not delay the early calls
            why = await asyncio.to_thread(self.predictor.explain_transfer, args_call.tool, tool)
            if why:
                self.ledger.log("sie_analogy", sid, **why)

    # -- speculation -------------------------------------------------------
    def _launch(self, sid, call: Call) -> None:
        """Start an eligible guess early, unless it would be unsafe or redundant right now."""
        route = self.routes[call.tool]
        up = route.upstream.cfg.name
        key = make_key(up, route.original_name, call.args)
        if self._writes[up] or self._real_inflight[key] or self._spec_running >= self.cfg.speculation.max_parallel:
            return  # a write is in flight (reads may go stale), or already running, or at the limit
        entry = self.cache.begin(key)
        if entry is None:
            return
        self._spec_running += 1
        self.ledger.log("spec_launch", sid, tool=call.tool, args=call.args, args_hash=args_hash(call.args))
        self._spawn(self._run_spec(sid, route, call, entry))

    async def _run_spec(self, sid, route: Route, call: Call, entry: Entry) -> None:
        """Run one early call and park its result. A failure is dropped: the real call is forwarded."""
        try:
            res = await route.upstream.client.call_tool(route.original_name, call.args)
            if res.is_error:
                raise RuntimeError("tool returned an error")
            self.cache.finish(entry, res)
        except Exception as e:  # noqa: BLE001
            self.cache.finish(entry, None, e)
            self.cache.discard(entry, "error")
        finally:
            self._spec_running -= 1
        self.ledger.log("spec_done", sid, tool=call.tool, args_hash=args_hash(call.args),
                        ok=entry.future.exception() is None, duration=entry.done_at - entry.started)

    def _log_discard(self, entry: Entry, reason: str) -> None:
        self.ledger.log("spec_discard", self.session_id, upstream=entry.key[0], tool=entry.key[1], reason=reason,
                        duration=(entry.done_at or time.monotonic()) - entry.started)

    async def _lossless_check(self, sid, cid, tool: str, route: Route, args: dict, served) -> None:
        """Re-run a served hit and compare. Skipped if a write happened meanwhile: a difference would
        then be the write's doing. A mismatch can also mean someone else changed the data."""
        up = route.upstream.cfg.name
        seq = self._write_seq[up]
        try:
            fresh = await route.upstream.client.call_tool(route.original_name, args)
            if fresh.is_error or self._write_seq[up] != seq:
                return
            self.ledger.log("lossless_check", sid, call_id=cid, tool=tool,
                            match=_comparable(fresh) == _comparable(served))
        except Exception:  # noqa: BLE001 - a failed check says nothing either way
            pass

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
        try:
            eligible = self._verdict(params.name, args).ok
        except Exception:  # noqa: BLE001 - unsure: treat it as a write
            eligible = False
        if not eligible:
            # Hard rule 2: a possibly-mutating call drops the upstream's cache BEFORE it is forwarded.
            self._write_seq[up_name] += 1
            dropped = self.cache.invalidate_upstream(up_name)
            if dropped:
                self.ledger.log("cache_invalidate", sid, call_id=cid, upstream=up_name, dropped=dropped)
        try:
            self._shadow_check(sid, cid, params.name, Call(params.name, args).key, eligible)
            if eligible and self.cfg.mode == "on":
                served = await self._serve_from_cache(sid, cid, params.name, key)
                if served is not None:
                    self._after_response(sid, params.name, args, served)
                    if random.random() < self.cfg.speculation.lossless_check_rate:
                        self._spawn(self._lossless_check(sid, cid, params.name, route, args, served))
                    return served
                self.ledger.log("spec_miss", sid, call_id=cid, tool=params.name)
        except Exception:  # noqa: BLE001 - hard rule 5: fail open to normal forwarding
            pass
        self.ledger.log("upstream_start", sid, call_id=cid, tool=params.name, upstream=up_name)
        t0 = time.monotonic()
        running, slot = (self._real_inflight, key) if eligible else (self._writes, up_name)
        running[slot] += 1
        try:
            res = await route.upstream.client.call_tool(route.original_name, args)
        except Exception as e:
            self.ledger.log("upstream_end", sid, call_id=cid, tool=params.name, duration=time.monotonic() - t0,
                            ok=False, error=type(e).__name__, size=0)
            raise
        finally:
            running[slot] -= 1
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
                self._spawn(self._predict_next(sid, self._history[-1], self._step))
                if self.cfg.predictor.learn_live and len(self._history) >= 2:
                    self._spawn(self._learn_live(list(self._history)))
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
            self.cache.discard(entry, "error")
            return None
        if self.cache.get(key) is not entry:
            return None  # a write cleared it while we waited, or a twin call already used it
        self.cache.pop(key)  # single use: a repeat call must go upstream, the world may have changed
        tool_time = (entry.done_at or t0) - entry.started  # what the agent would have waited
        self.ledger.log("spec_hit", sid, call_id=cid, tool=tool, duration=tool_time,
                        saved=max(0.0, tool_time - (time.monotonic() - t0)), **self._result_fields(res))
        self.ledger.log("response_sent", sid, call_id=cid, tool=tool)
        self._last_response[sid] = time.monotonic()
        return res

    def build_server(self) -> Server:
        """The client-facing low-level MCP server."""
        async def call(ctx, params):
            return result_for(await self.call_tool(ctx, params), ctx.protocol_version)
        return Server("specproxy", on_list_tools=self.list_tools, on_call_tool=call)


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
