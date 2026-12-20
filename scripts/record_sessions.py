"""Record real agent sessions: headless Claude Code runs whose only tools go through SpecProxy.

    uv run python scripts/record_sessions.py [--set train|heldout|web|more|varied|files|docs] [--out DIR] [--only N] [--model sonnet]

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
# Read-only tools the recording agents may use.
READ_TOOLS = ["list_issues", "issue_read", "search_issues", "list_pull_requests", "pull_request_read",
              "search_pull_requests", "get_file_contents", "search_code", "list_commits", "get_commit",
              "list_releases", "get_latest_release", "get_release_by_tag", "list_tags", "fetch",
              "read_text_file", "read_multiple_files", "list_directory", "list_directory_with_sizes",
              "directory_tree", "search_files", "get_file_info", "list_allowed_directories",
              "resolve-library-id", "query-docs"]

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

# Held out: recorded after the predictor was built, never used to tune it. New repos, new wording, more web.
HELDOUT = [
    "Which open issues in psf/black have the most comments? Open each of the top three to read its discussion, then tell me what each is about.",
    "Show me the 5 newest open issues in tokio-rs/axum and read the two newest in full.",
    "In python-poetry/poetry, list 5 open issues sorted by comments, then open each of the top three to read it in full and give a short digest.",
    "Review the two newest open pull requests in aio-libs/aiohttp: list the open PRs first, then read each one.",
    "What are the newest open pull requests in expressjs/express? Pick the latest two, open each one to read its diff, and explain what they change.",
    "Summarise the five latest commits on sveltejs/svelte, opening the two that look largest.",
    "What has been committed to fastapi/sqlmodel recently? Check the last 5 commits and inspect two of them.",
    "Summarise the newest release of psf/black and open one pull request it references.",
    "Find the latest release of python-poetry/poetry, then read one pull request from its notes.",
    "Open the README of psf/black, follow it to the repository file about configuration, and summarise that file.",
    "Read the README of tokio-rs/axum, then open the examples or docs file it recommends first.",
    "Search aio-libs/aiohttp for open issues about websocket timeouts and read the two most relevant.",
    "Fetch https://docs.python.org/3/tutorial/ and then the page it links about classes; summarise both.",
    "Fetch https://fastapi.tiangolo.com/ and then open its tutorial's first-steps page; summarise both.",
    "Fetch https://docs.djangoproject.com/en/stable/ then follow its link to tutorial part 1 and summarise it.",
    "Fetch https://htmx.org/docs/ then open the page it links for examples and summarise both.",
    "Fetch https://pandas.pydata.org/docs/ then open its getting started page and summarise both.",
    "Fetch https://www.rust-lang.org/learn then open the book it recommends and summarise its introduction.",
]
# Web pages where the next page must come from a link on the first one: data for predicting the next page.
_LINKED = ("Fetch {0} and then open the page its {1} link points to. Use only a link found on that page, don't "
           "guess addresses. Summarise both pages in two sentences each.")
WEB = [_LINKED.format(u, what) for u, what in (
    ("https://requests.readthedocs.io/en/latest/", "Quickstart"),
    ("https://flask.palletsprojects.com/en/stable/", "tutorial"),
    ("https://docs.pydantic.dev/latest/", "'Why use Pydantic'"),
    ("https://docs.celeryq.dev/en/stable/", "Getting Started"),
    ("https://numpy.org/doc/stable/", "absolute beginners"),
    ("https://scikit-learn.org/stable/", "Getting Started"),
    ("https://docs.aiohttp.org/en/stable/", "client quickstart"),
    ("https://typer.tiangolo.com/", "tutorial"),
    ("https://click.palletsprojects.com/en/stable/", "quickstart"),
    ("https://www.attrs.org/en/stable/", "overview"),
    ("https://docs.docker.com/get-started/", "first guide"),
    ("https://kubernetes.io/docs/home/", "tutorials"),
    ("https://go.dev/doc/", "getting started tutorial"),
    ("https://nodejs.org/en/learn", "introduction"),
    ("https://docs.sqlalchemy.org/en/20/", "unified tutorial"),
    ("https://www.djangoproject.com/start/", "installation guide"),
)]
# More GitHub work, mostly of the kinds with few sessions so far: commits, pull requests, releases, issue search.
MORE = [
    *(f"Look at the last 5 commits on {r}, then open the three most recent one by one and explain each in a sentence."
      for r in ("pallets/werkzeug", "encode/uvicorn", "psf/requests", "python-attrs/attrs")),
    *(f"List the 5 most recent open pull requests in {r}, then open the newest three one by one and say what each "
      "changes." for r in ("pallets/jinja", "encode/httpx", "celery/celery", "scrapy/scrapy")),
    *(f"What changed in the latest release of {r}? Open two pull requests it mentions and explain them."
      for r in ("fastapi/fastapi", "scrapy/scrapy", "astral-sh/uv", "encode/starlette")),
    *(f"Search {r} for open issues about {what}, then open the top three results one by one and summarise each."
      for r, what in (("celery/celery", "redis"), ("scrapy/scrapy", "asyncio"), ("pallets/jinja", "async"))),
    *(f"List the 5 newest open issues in {r}, then open the three newest one by one and summarise each in one line."
      for r in ("celery/celery", "python-attrs/attrs", "marshmallow-code/marshmallow")),
]
# The same kinds of work asked the way different people would. MORE is all "one by one", which taught the predictor
# that nobody reads diffs or comments.
VARIED = [
    "Review the newest open pull request in django/django: what does its code change?",
    "I maintain pallets/quart. Which of the latest open pull requests look ready to merge? Check the code of two.",
    "Are the two most recent open pull requests in python-pillow/Pillow risky? Look at their diffs.",
    "Give me a code review of the two latest open pull requests in sphinx-doc/sphinx.",
    "Summarise the discussion on the most commented open issues in django-haystack/django-haystack (top two).",
    "What are people arguing about in the most commented open issues of python/mypy? Read the comments of the top two.",
    "Pick the two newest open bugs in matplotlib/matplotlib and tell me if anyone has replied.",
    "What's the community's view on the most discussed open issue in pypa/pip? Read the comments.",
    "Did anything risky land in pallets/jinja lately? Check the recent commits and the code of two.",
    "What has been going on in tornadoweb/tornado this month? Skim the recent commits and open the interesting ones.",
    "Explain the newest commit on encode/django-rest-framework, including its code changes.",
    "Write a short changelog from the last 5 commits on pypa/virtualenv; open any whose message is unclear.",
    "Is it safe to upgrade to the latest pytest-dev/pytest release? Check the pull requests that look breaking.",
    "What's the most important change in the latest release of python-pillow/Pillow? Look at the pull request behind it.",
]
# Local files: public repos copied into data/samples.
FILES = [t.format(r) for t in (
    "In the local folder {0}, list what is there, then read the README and the pyproject.toml and say what the project is.",
    "Find the Python files under {0}/src (or the package folder) by name, then read the two that look most central and "
    "explain them briefly.",
    "List the docs folder of the local project {0}, open the first three documents and summarise each in a sentence.",
) for r in ("click", "flask", "httpx", "requests")]
DOCS = [f"Using the documentation tools, find the {lib} docs and answer: {q}" for lib, q in (
    ("FastAPI", "how do I run background tasks, and how do I test them?"),
    ("Pydantic", "how do I write a field validator, and how do I make a model immutable?"),
    ("SQLAlchemy", "how do I define a relationship, and how do I load it eagerly?"),
    ("pytest", "how do I parametrize a fixture, and how do I capture logs?"),
    ("httpx", "how do I set timeouts, and how do I retry?"),
    ("Django", "how do I write a custom manager, and how do I add an index?"),
    ("Celery", "how do I retry a failed task, and how do I chain tasks?"),
    ("Next.js", "how does caching work in the app router?"),
    ("React", "when should I use useMemo?"),
    ("Redis", "how do streams differ from pub/sub?"))]
SETS = {"train": TASKS, "heldout": HELDOUT, "web": WEB, "more": MORE, "varied": VARIED, "files": FILES, "docs": DOCS}
SERVERS = {"files": ["files"], "docs": ["docs"]}  # upstreams a set needs; the others use GitHub and fetch


def recording_config(path: Path, servers: list[str]) -> None:
    """The four-server example config with only ``servers``, recording only, GitHub's server forced read-only."""
    import yaml
    cfg = yaml.safe_load((ROOT / "examples/specproxy.multi.yaml").read_text(encoding="utf-8"))
    cfg["mode"] = "off"
    cfg["upstreams"] = [u for u in cfg["upstreams"] if u["name"] in servers]
    for u in cfg["upstreams"]:
        if u["name"] == "github":
            u["args"][-1:-1] = ["-e", "GITHUB_READ_ONLY=1"]
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--set", choices=sorted(SETS), default="train", help="task list")
    p.add_argument("--out", type=Path, default=None, help="default: data/<set> (train: data/sessions)")
    p.add_argument("--only", type=int, nargs="*", help="task numbers to run (default: all not yet recorded)")
    p.add_argument("--model", default="sonnet")
    a = p.parse_args()
    out = (a.out or ROOT / "data" / ("sessions" if a.set == "train" else a.set)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # empty folder: no project instructions leak into the agent
        cfg = Path(tmp) / "proxy.yaml"
        recording_config(cfg, SERVERS.get(a.set, ["github", "fetch"]))
        for i, task in enumerate(SETS[a.set]):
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
