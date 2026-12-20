"""Two live agents racing: the same task, given at the same moment to two real headless Claude Code runs, one
whose tools go through SpecProxy `off`, one through SpecProxy `on`.

Each Claude starts its own proxy (as an MCP server over stdio), so the lanes share nothing but the task. The
demo page follows both ledgers as they are written and shows the same lanes as the replay. Unlike the replay,
the two agents think for different lengths of time and may make different calls: the fair comparison is the
time spent waiting on tools, not the total.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import yaml

# Read-only tools the racing (and recording) agents may use. GitHub's server also runs with GITHUB_READ_ONLY.
READ_TOOLS = ["list_issues", "issue_read", "search_issues", "list_pull_requests", "pull_request_read",
              "search_pull_requests", "get_file_contents", "search_code", "list_commits", "get_commit",
              "list_releases", "get_latest_release", "get_release_by_tag", "list_tags", "fetch"]

TASKS = {
    "triage": "Triage the open issues in pallets/werkzeug: list the 5 most recent open issues, then open the three "
              "newest one by one and summarise each in one line.",
    "prs": "List the 5 most recent open pull requests in pallets/jinja, then open the newest two one by one and "
           "explain in two sentences what each changes.",
    "commits": "Look at the last 5 commits on encode/uvicorn, then open the three most recent one by one and explain "
               "each in one sentence.",
    "web": "Fetch https://www.python-httpx.org/ and then open the page its QuickStart link points to. Use only a link "
           "found on that page. Summarise both pages in two sentences each.",
}
# Page events taken from the `on` lane's ledger as they are, apart from the result text.
SPEC_EVENTS = {"spec_launch", "spec_done", "spec_hit", "spec_miss", "spec_discard", "spec_blocked"}


def lane_config(raw_config: Path, mode: str, train: list[str], out: Path) -> None:
    """The user's config with ``${VAR}`` placeholders intact (no secret is written out), set for one lane."""
    cfg = yaml.safe_load(raw_config.read_text(encoding="utf-8"))
    cfg["mode"] = mode
    cfg.setdefault("predictor", {}).update(train_ledgers=train if mode == "on" else [], learn_from_use=False,
                                           learn_live=False)
    cfg.setdefault("recording", {})["record_results"] = True
    gh = next((u for u in cfg.get("upstreams", []) if u.get("name") == "github"), None)
    if gh and "GITHUB_READ_ONLY=1" not in gh.get("args", []):
        gh["args"][-1:-1] = ["-e", "GITHUB_READ_ONLY=1"]  # before the image name
    out.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def claude_command(mcp_json: Path, model: str = "sonnet") -> list[str]:
    """Headless Claude Code whose only tools are the read tools of one SpecProxy."""
    return ["claude", "-p", "--model", model, "--strict-mcp-config", "--mcp-config", str(mcp_json),
            "--setting-sources", "project", "--permission-mode", "default", "--tools", "",
            "--allowedTools", ",".join(f"mcp__specproxy__{n}" for n in READ_TOOLS),
            "--output-format", "json", "--no-session-persistence"]


def mcp_config(root: Path, cfg: Path, ledger: Path, out: Path) -> None:
    out.write_text(json.dumps({"mcpServers": {"specproxy": {"command": "uv", "args": [
        "--directory", str(root), "run", "specproxy", "serve", "-c", str(cfg), "--ledger", str(ledger)]}}}),
        encoding="utf-8")


class Race:
    """Runs one race and turns both ledgers into page events through ``emit(kind, t=..., **fields)``."""

    def __init__(self, raw_config: Path, train: list[str], out_dir: Path, emit: Callable[..., None],
                 root: Path | None = None) -> None:
        self.raw_config, self.train, self.out_dir, self.emit = raw_config, train, out_dir, emit
        self.root = root or Path(__file__).resolve().parents[2]

    async def run(self, task: str, timeout: float = 300) -> dict:
        """Start both agents at once, follow them until both have answered, return a summary."""
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:  # empty folder: no project instructions reach the agents
            procs, ledgers = {}, {}
            for lane in ("off", "on"):
                cfg, mcp = Path(tmp) / f"{lane}.yaml", Path(tmp) / f"{lane}-mcp.json"
                ledgers[lane] = self.out_dir / f"race-{stamp}-{lane}.jsonl"
                lane_config(self.raw_config, lane, self.train, cfg)
                mcp_config(self.root, cfg, ledgers[lane], mcp)
            t0 = time.time()
            for lane in ("off", "on"):
                procs[lane] = subprocess.Popen(
                    claude_command(Path(tmp) / f"{lane}-mcp.json"), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, text=True, encoding="utf-8", cwd=tmp,
                    env={**os.environ, "MCP_TIMEOUT": "60000"})
            self.emit("run_start", t=0.0, title="Race: " + task, trained_on=0, race=True)
            answers = await asyncio.gather(*(self._lane(lane, procs[lane], ledgers[lane], t0, timeout, task)
                                             for lane in ("off", "on")))
        summary = {lane: a for lane, a in zip(("off", "on"), answers)}
        self.emit("run_end", t=time.time() - t0, race=True, **summary)
        return summary

    async def _lane(self, lane: str, proc: subprocess.Popen, ledger: Path, t0: float, timeout: float,
                    task: str) -> dict:
        """Follow one lane's ledger while its agent runs; then its answer."""
        stdout = asyncio.create_task(asyncio.to_thread(proc.communicate, task, timeout))
        pos, buf, started, hits = 0, "", {}, 0
        while True:
            done = stdout.done()
            if ledger.exists():
                with open(ledger, encoding="utf-8") as fh:
                    fh.seek(pos)
                    buf += fh.read()
                    pos = fh.tell()
                *lines, buf = buf.split("\n")
                for line in lines:
                    try:
                        hits += self._show(lane, json.loads(line), t0, started)
                    except (ValueError, KeyError, TypeError):
                        continue
            if done:
                break
            await asyncio.sleep(0.1)
        try:
            out, _ = stdout.result()
            info = json.loads(out)
            answer, ok = str(info.get("result", ""))[:600], not info.get("is_error")
        except Exception as e:  # noqa: BLE001 - a failed agent ends its lane, the other keeps going
            proc.kill()
            answer, ok = f"the agent failed ({type(e).__name__})", False
        self.emit("lane_end", t=time.time() - t0, lane=lane, answer=answer, ok=ok)
        return {"calls": len(started), "hits": hits, "ok": ok}

    def _show(self, lane: str, ev: dict, t0: float, started: dict) -> int:
        """One ledger event -> page events. Returns 1 for a hit."""
        e, t = ev.get("event"), ev["wall"] - t0
        if e == "request_received":
            started[ev["call_id"]] = t
            self.emit("call_start", t=t, lane=lane, n=ev["call_id"], tool=ev["tool"], args=ev.get("args") or {})
        elif e == "response_sent" and ev.get("call_id") in started:
            self.emit("call_end", t=t, lane=lane, n=ev["call_id"], waited=round(t - started[ev["call_id"]], 3), ok=True)
        elif lane == "on" and e in SPEC_EVENTS:
            self.emit(e, t=t, **{k: v for k, v in ev.items() if k not in ("event", "t", "wall", "session", "result")})
            return int(e == "spec_hit")
        return 0
