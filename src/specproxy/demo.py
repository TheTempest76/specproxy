"""Live demo: one recorded agent session, replayed call by call against the real tool servers, twice at once.

The left lane goes through a plain pass-through proxy, the right one through SpecProxy in `on` mode. Both make
the same calls with the agent's own recorded think gaps, so the only difference is speculation. The predictor is
trained on every recorded session *except* the one being shown. Results of both lanes are compared at the end.

A run can also hide the session's tool family (say, issues) from training, as if those tools were new. History then
has nothing to say about them, and the right lane's guesses come from SIE embeddings.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route as WebRoute

from .config import Config
from .eligibility import check_eligible
from .ledger import Ledger, read_ledger
from .predictor import Call, Candidate
from .proxy import Proxy, _comparable
from .replay import RecordedCall, sessions_from_events

PAGE = Path(__file__).with_name("demo.html")
# Ledger events the page shows; everything else stays in the ledger file.
SHOWN = {"prediction", "spec_launch", "spec_done", "spec_hit", "spec_miss", "spec_discard", "spec_blocked",
         "sie_analogy"}
WRITE_GUESSES = ("issue_write", "create_issue", "merge_pull_request", "delete_file", "add_issue_comment")

# Tool families a run can hide from training: label -> its tools.
FAMILIES = {"issue": {"list_issues", "issue_read", "search_issues"},
            "commit": {"list_commits", "get_commit"},
            "pull request": {"list_pull_requests", "pull_request_read", "search_pull_requests"}}
PREVIEW = 700  # characters of each result the page shows side by side
EMBED_WAIT_S = 60  # how long a run with hidden tools waits for SIE, if the tool list isn't embedded yet


class TapLedger(Ledger):
    """A ledger that also hands each (redacted) event to a callback."""

    def __init__(self, path, secrets, tap) -> None:
        super().__init__(path, secrets)
        self._tap = tap

    def log(self, event, session=None, **fields) -> None:
        super().log(event, session, **fields)
        if event in SHOWN:
            self._tap(event, self.redact({k: v for k, v in fields.items() if k != "result"}))


def load_sessions(folder: Path) -> dict[str, list[RecordedCall]]:
    """Recorded sessions by file name, in order."""
    out = {}
    for path in sorted(folder.glob("*.jsonl")):
        for session in sessions_from_events(read_ledger(path)):
            if len(session) > 1:
                out[path.stem] = session
    return out


def load_folders(folders: list[str | Path]) -> dict[str, list[RecordedCall]]:
    """Sessions of several folders. The first folder keeps its plain names, the others get ``<folder>/<name>``."""
    out: dict[str, list[RecordedCall]] = {}
    for i, folder in enumerate(Path(f) for f in folders):
        out |= {(f"{folder.name}/{name}" if i else name): s for name, s in load_sessions(folder).items()}
    return out


def _project(session: list[RecordedCall]) -> str:
    """The folder a local-files session is about: the first one it read inside of."""
    for c in session:
        path = str(c.args.get("path") or "")
        inside = re.search(r"samples[\\/]([^\\/]+)", path)
        if inside or (path and not re.match(r"[A-Za-z]:|[\\/.]", path)):
            return inside[1] if inside else re.split(r"[\\/]", path)[0]
    return ""


def title(session: list[RecordedCall]) -> str:
    """Short label for the picker: what the session is about, and its size."""
    first = session[0]
    what = {"list_issues": "Triage issues in", "list_pull_requests": "Review pull requests in",
            "list_commits": "Explain recent commits in", "get_latest_release": "Explain the latest release of",
            "search_issues": "Search issues in", "get_file_contents": "Read files in",
            "fetch": "Read", "list_directory": "Look through local files in", "search_files": "Find local files in",
            "list_allowed_directories": "Look through local files", "directory_tree": "Look through local files in",
            "resolve-library-id": "Look up the docs of"}.get(first.tool, first.tool)
    where = f"{first.args.get('owner', '')}/{first.args['repo']}" if first.args.get("repo") else (
        first.args.get("url") or first.args.get("libraryName") or _project(session))
    return f"{what} {where} ({len(session)} calls)"


def _text(result) -> str:
    """The text of a tool result, as the model reads it."""
    return "\n".join(b.text for b in result.content if getattr(b, "text", None))


def family(session: list[RecordedCall]) -> str | None:
    """The tool family a session starts with, if it's one a run can hide."""
    return next((f for f, tools in FAMILIES.items() if session[0].tool in tools), None)


def schedule(session: list[RecordedCall]) -> list[tuple[int | None, float]]:
    """For each call: which earlier response it followed, and how long after it the agent asked.
    Calls that followed none also wait out the agent's opening think, before its first call."""
    starts = [c.start or 0.0 for c in session]
    ends = [s + (c.duration or 0.0) for s, c in zip(starts, session)]
    out: list[tuple[int | None, float]] = []
    for n, start in enumerate(starts):
        before = [m for m in range(n) if ends[m] <= start]
        after = max(before, key=lambda m: ends[m]) if before else None
        out.append((after, start - ends[after] if after is not None else start - starts[0] + session[0].opening))
    return out


class Demo:
    """Two live proxies and the state of the current run."""

    def __init__(self, cfg: Config, sessions: dict[str, list[RecordedCall]], out_dir: Path) -> None:
        self.cfg, self.sessions, self.out_dir = cfg, sessions, out_dir
        self.proxies: dict[str, Proxy] = {}
        self.clients: dict[str, Client] = {}
        self.listeners: set[asyncio.Queue] = set()
        self.run_events: list[dict] = []
        self.t0 = 0.0
        self.running = False

    def emit(self, kind: str, **data) -> None:
        ev = {"kind": kind, "t": round(time.monotonic() - self.t0, 3) if self.running else 0.0, **data}
        if self.running:
            self.run_events.append(ev)
        for q in self.listeners:
            q.put_nowait(ev)

    @asynccontextmanager
    async def connected(self):
        """Start both proxies (one set of tool servers each, so the lanes can't help each other)."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        async with _closing() as stack:
            for lane, mode in (("off", "off"), ("on", "on")):
                cfg = self.cfg.model_copy(deep=True)
                cfg.mode = mode
                cfg.speculation.lossless_check_rate = 0  # the lanes are compared call by call instead
                cfg.predictor.train_ledgers = []
                cfg.predictor.learn_from_use = False  # past demo runs hold the very session being played
                cfg.predictor.learn_live = False
                if lane == "off":
                    cfg.predictor.sie_transfer = False
                ledger = TapLedger(self.out_dir / f"{stamp}-{lane}.jsonl", cfg.secret_values(),
                                   lambda e, f, lane=lane: self.emit(e, lane=lane, **f))
                proxy = Proxy(cfg, ledger)
                stack.append(proxy.close)
                await proxy.start()
                client = Client(proxy.build_server(), mode="legacy")
                await client.__aenter__()
                stack.append(lambda c=client: c.__aexit__(None, None, None))
                self.proxies[lane], self.clients[lane] = proxy, client
            yield self

    def info(self) -> dict:
        """What the page needs before a run."""
        on = self.proxies["on"]
        tools = []
        for name in sorted(on.routes):
            v = on._verdict(name, {})
            tools.append({"name": name, "ok": v.ok, "reason": v.reason})
        usable = {sid: s for sid, s in self.sessions.items() if self._replayable(s)}
        return {"sessions": [{"id": sid, "title": title(s), "server": on.routes[s[0].tool].upstream.cfg.name}
                             for sid, s in usable.items()], "tools": tools,
                "upstreams": list(on.upstreams),
                "unseen": [{"id": sid, "title": title(s), "family": f} for sid, s in usable.items()
                           if (f := family(s))] if on.cfg.predictor.sie_transfer else [],
                "saved_run": self.saved_path.exists()}

    @property
    def saved_path(self) -> Path:
        """Where the last run is kept, to show again if the network misbehaves."""
        return self.out_dir / "last-run.json"

    def _replayable(self, session: list[RecordedCall]) -> bool:
        """Only sessions made purely of read-only calls: the demo must not write."""
        return all(self._reads(c.tool, c.args) for c in session)

    def _reads(self, tool: str, args: dict) -> bool:
        """May the demo replay this call? Yes if it may run early. Also if only the word blocklist objects (Context7's
        query-docs says "whenever you write code") while a trusted server marks it read-only and the classifier
        agrees: replaying forwards a call a real agent made. It still never runs early."""
        on = self.proxies["on"]
        if tool not in on.routes:
            return False
        route = on.routes[tool]
        no_words = on.cfg.eligibility.model_copy(update={"blocklist_patterns": [], "allowlist_tools": []})
        return on._verdict(tool, args).ok or check_eligible(route.tool, route.original_name, route.upstream.cfg, no_words,
                                                            args, classifier=on.sie.classify_read_only).ok

    async def run(self, sid: str, unseen: bool = False) -> None:
        """Replay one session through both lanes at the same time. ``unseen``: with its tool family hidden from
        training, so that SpecProxy has only the SIE embeddings to guess from."""
        session = self.sessions[sid]
        if not self._replayable(session):
            raise ValueError("session contains calls that may write")
        hidden = family(session) if unseen else None
        if unseen and hidden is None:
            raise ValueError("session doesn't start with a tool family that can be hidden")
        off, on = self.proxies["off"], self.proxies["on"]
        self.run_events, self.t0, self.running = [], time.monotonic(), True
        try:
            training = [[c.call for c in s] for k, s in self.sessions.items()
                        if k != sid and not (hidden and any(c.tool in FAMILIES[hidden] for c in s))]
            if unseen:
                await self._embedded(on)
            await on.reset_session(training)
            await off.reset_session([])
            self.run_events, self.t0 = [], time.monotonic()
            self.emit("run_start", title=title(session), trained_on=len(training), hidden=hidden,
                      embedding=on.transfer_info if unseen else None)
            off_res, on_res = await asyncio.gather(self._lane("off", session), self._lane("on", session))
            same = []
            for call, a, b in zip(session, off_res, on_res):
                if a.is_error and b.is_error:
                    continue  # refused on both sides (GitHub's rate limit): no result to compare
                same.append(_comparable(a) == _comparable(b))
                self.emit("compared", tool=call.tool, args=call.args, same=same[-1], size=len(_text(b)),
                          off=on.ledger.redact(_text(a)[:PREVIEW]), on=on.ledger.redact(_text(b)[:PREVIEW]))
            self.emit("run_end", same=sum(same), compared=len(same))
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.saved_path.write_text(json.dumps(self.run_events), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self.emit("run_error", error=f"{type(e).__name__}: {str(e)[:200]}")
        finally:
            self.running = False

    @staticmethod
    async def _embedded(proxy: Proxy) -> None:
        """Make sure SIE has embedded the tool list (normally done at start, unless it was slow or cut short)."""
        if proxy._transfer is None:
            async with asyncio.timeout(EMBED_WAIT_S):
                await proxy._prepare_transfer([r.tool for r in proxy.routes.values()])
        if proxy._transfer is None:
            raise RuntimeError("SIE returned no embeddings; check SIE_API_KEY and the connection")

    async def _lane(self, lane: str, session: list[RecordedCall]) -> list:
        finished = [asyncio.Event() for _ in session]
        plan, client = schedule(session), self.clients[lane]

        async def one(n: int, call: RecordedCall):
            after, delay = plan[n]
            if after is not None:
                await finished[after].wait()
            await asyncio.sleep(delay)
            self.emit("call_start", lane=lane, n=n, tool=call.tool, args=call.args)
            t = time.monotonic()
            res = await client.call_tool(call.tool, call.args)
            self.emit("call_end", lane=lane, n=n, waited=round(time.monotonic() - t, 3), ok=not res.is_error)
            finished[n].set()
            return res

        results = await asyncio.gather(*(one(n, c) for n, c in enumerate(session)))
        self.emit("lane_end", lane=lane)
        return results

    async def guess_write(self) -> dict:
        """Make the predictor guess a write, and let the real gate deal with it."""
        on = self.proxies["on"]
        tool = next((t for t in WRITE_GUESSES if t in on.routes), None)
        if tool is None:
            return {"error": "the connected servers expose no write tool"}
        before = len(on.cache)
        real, on.predictor = on.predictor, _Always(Call(tool, {"owner": "demo", "repo": "demo", "title": "demo"}))
        try:
            await on._predict_next(on.session_id, Call("demo", {}), on._step)
        finally:
            on.predictor = real
        return {"tool": tool, "reason": on._verdict(tool, {}).reason, "launched": len(on.cache) - before}


class _Always:
    def __init__(self, call: Call) -> None:
        self.call = call

    def predict(self, history, k):
        return [Candidate(self.call, 1.0)]


@asynccontextmanager
async def _closing():
    stack: list = []
    try:
        yield stack
    finally:
        for close in reversed(stack):
            await close()


def build_app(demo: Demo) -> Starlette:
    """The demo page and its small API."""

    @asynccontextmanager
    async def lifespan(app):
        async with demo.connected():
            print("demo ready", flush=True)
            yield

    async def page(_: Request):
        return FileResponse(PAGE, headers={"Cache-Control": "no-store"})

    async def info(_: Request):
        return JSONResponse(demo.info())

    async def start(request: Request):
        sid = request.query_params.get("session", "")
        if demo.running:
            return JSONResponse({"error": "a run is already in progress"}, 409)
        if sid not in demo.sessions or not demo._replayable(demo.sessions[sid]):
            return JSONResponse({"error": "unknown session"}, 404)
        unseen = request.query_params.get("unseen") == "1"
        if unseen and family(demo.sessions[sid]) is None:
            return JSONResponse({"error": "this session has no tool family to hide"}, 404)
        app.state.task = asyncio.create_task(demo.run(sid, unseen))
        return JSONResponse({"ok": True})

    async def guess_write(_: Request):
        if demo.running:
            return JSONResponse({"error": "wait for the run to finish"}, 409)
        return JSONResponse(await demo.guess_write())

    async def saved(_: Request):
        return FileResponse(demo.saved_path) if demo.saved_path.exists() else JSONResponse([], 404)

    async def stream(request: Request):
        q: asyncio.Queue = asyncio.Queue()
        demo.listeners.add(q)

        async def events():
            try:
                yield ": connected\n\n"
                while True:
                    try:
                        yield f"data: {json.dumps(await asyncio.wait_for(q.get(), 10))}\n\n"
                    except TimeoutError:
                        yield ": still here\n\n"
            finally:
                demo.listeners.discard(q)

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})

    app = Starlette(lifespan=lifespan, routes=[
        WebRoute("/", page), WebRoute("/api/info", info), WebRoute("/api/events", stream),
        WebRoute("/api/run", start, methods=["POST"]), WebRoute("/api/saved", saved),
        WebRoute("/api/guess-write", guess_write, methods=["POST"])])
    return app


def serve_demo(cfg: Config, session_dirs: list[str], port: int = 8765) -> None:
    """Run the demo page on localhost until interrupted."""
    import uvicorn
    sessions = load_folders(session_dirs)
    if len(sessions) < 2:
        raise SystemExit(f"need at least 2 recorded sessions in {', '.join(session_dirs)}; run scripts/record_sessions.py")
    print(f"starting tool servers, then open http://127.0.0.1:{port}", flush=True)
    uvicorn.run(build_app(Demo(cfg, sessions, Path(cfg.ledger_dir) / "demo")), host="127.0.0.1", port=port,
                log_level="warning")
