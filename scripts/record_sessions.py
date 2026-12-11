"""Record real agent sessions: headless Claude Code runs whose only tools go through SpecProxy.

    uv run python scripts/record_sessions.py --out data/sessions [--only N] [--model sonnet]

Read-only twice over: GitHub's server runs with GITHUB_READ_ONLY, and only the read tools below are allowed.
Each task writes one ledger, in `mode: off`, so tool times and think gaps are untouched by speculation.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ_TOOLS = ["list_issues", "issue_read", "search_issues", "list_pull_requests", "pull_request_read",
              "search_pull_requests", "get_file_contents", "search_code", "list_commits", "get_commit",
              "list_releases", "get_latest_release", "get_release_by_tag", "list_tags", "fetch"]

TRIAGE = ("List the open issues in {0}, most commented first (5 per page). Then open the three most "
          "discussed and summarise each in two sentences.")
TASKS = [TRIAGE.format(r) for r in (
    "pallets/flask", "psf/requests", "encode/httpx", "fastapi/typer", "pydantic/pydantic", "astral-sh/ruff",
    "pytest-dev/pytest", "pallets/click", "vitejs/vite", "astral-sh/uv")] + [
    "What changed in the latest release of astral-sh/ruff? Open one pull request it mentions and explain it.",
    "What changed in the latest release of pydantic/pydantic? Open one pull request it mentions and explain it.",
    "What changed in the latest release of encode/httpx? Open one pull request it mentions and explain it.",
    "List the 5 most recent open pull requests in pallets/flask and review what the newest two change.",
    "List the 5 most recent open pull requests in psf/requests and review what the newest two change.",
    "List the 5 most recent open pull requests in pytest-dev/pytest and review what the newest two change.",
    "Look at the last 5 commits on pallets/click and explain the two biggest changes.",
    "Look at the last 5 commits on encode/starlette and explain the two biggest changes.",
    "Read the README of astral-sh/uv, then open the docs page or file it points to for installation and summarise it.",
    "Read the README of pallets/flask, then open its contributing guide and tell me how to run the tests.",
    "Fetch https://docs.astral.sh/uv/ then open the page it links for getting started and summarise both.",
    "Fetch https://docs.pytest.org/en/stable/ then open its getting-started page and summarise both.",
    "Find open issues about memory leaks in fastapi/fastapi and read the two most relevant.",
    "Find open issues about Windows paths in astral-sh/ruff and read the two most relevant.",
]


def recording_config(path: Path) -> None:
    """The example config, recording only, with GitHub's server forced read-only."""
    import yaml
    cfg = yaml.safe_load((ROOT / "examples/specproxy.example.yaml").read_text(encoding="utf-8"))
    cfg["mode"] = "off"
    gh = next(u for u in cfg["upstreams"] if u["name"] == "github")
    gh["args"][-1:-1] = ["-e", "GITHUB_READ_ONLY=1"]
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "data/sessions")
    p.add_argument("--only", type=int, nargs="*", help="task numbers to run (default: all not yet recorded)")
    p.add_argument("--model", default="sonnet")
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # empty folder: no project instructions leak into the agent
        cfg = Path(tmp) / "proxy.yaml"
        recording_config(cfg)
        for i, task in enumerate(TASKS):
            ledger = out / f"session-{i:02d}.jsonl"
            if (a.only is not None and i not in a.only) or (a.only is None and ledger.exists()):
                continue
            part = ledger.with_suffix(".part")
            part.unlink(missing_ok=True)
            mcp = Path(tmp) / "mcp.json"
            mcp.write_text(json.dumps({"mcpServers": {"specproxy": {"command": "uv", "args": [
                "--directory", str(ROOT), "run", "specproxy", "serve", "-c", str(cfg), "--ledger", str(part)]}}}))
            t = time.time()
            try:
                r = subprocess.run(
                    ["claude", "-p", "--model", a.model, "--strict-mcp-config", "--mcp-config", str(mcp),
                     "--setting-sources", "project", "--permission-mode", "default", "--tools", "",
                     "--allowedTools", ",".join(f"mcp__specproxy__{n}" for n in READ_TOOLS),
                     "--output-format", "json", "--no-session-persistence"],
                    input=task, capture_output=True, text=True, encoding="utf-8", cwd=tmp, timeout=600,
                    env={**os.environ, "MCP_TIMEOUT": "60000"})
                info = json.loads(r.stdout)
                ok = not info.get("is_error")
            except (subprocess.TimeoutExpired, ValueError) as e:
                ok, info = False, {"result": f"{type(e).__name__}"}
            calls = sum('"event": "request_received"' in x for x in open(part, encoding="utf-8")) if part.exists() else 0
            ok = ok and calls > 1
            if ok:
                part.replace(ledger)
            print(f"{i:02d} {'ok  ' if ok else 'FAIL'} {calls:2d} calls {time.time() - t:5.0f}s  {task[:60]}"
                  + ("" if ok else f"\n   {str(info.get('result'))[:300]}"), flush=True)


if __name__ == "__main__":
    main()
