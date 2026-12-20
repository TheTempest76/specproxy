# SpecProxy

**Speculative execution for AI agents' tool calls.** An MCP proxy that sits between any MCP agent
(Claude Code, Cursor, Antigravity) and its tool servers. While the model is thinking, SpecProxy guesses
the agent's next read-only call and runs it early; if the guess is right, the result is already there.

It is **lossless**: the agent never sees a result it wouldn't have got by itself, and nothing that could
change anything ever runs early.

![Today the model and the tool take turns waiting. With SpecProxy the next call runs while the model thinks.](docs/images/timeline.svg)

## The problem

An agent alternates between two kinds of waiting. While the model thinks, the tools sit idle; while a tool
runs (a GitHub API call, a web fetch), the model sits idle. In one recorded call through the proxy,
`get_file_contents` on GitHub took **1.26 s** and the gap before it was **1.55 s**: the whole tool wait
could have been hidden inside the thinking.

This is branch prediction, the trick every CPU uses, applied to an agent's tool calls.

## How it works

![SpecProxy sits between the agent and its tool servers.](docs/images/architecture.svg)

To the agent, SpecProxy looks like one MCP server with every tool of the servers behind it, names,
descriptions and annotations unchanged. Every real call is forwarded as is. After each result goes back:

1. **Predict.** The predictor proposes the likely next calls. The result-aware predictor learns from recorded
   sessions which field of a result feeds the next call (`list_issues` returns `#4512`, next comes
   `get_issue 4512`). When the value sits in prose instead, like a file path in a README or a package name
   on a web page, **GLiNER** on SIE pulls it out of the text.
2. **Gate.** Each guess must pass the eligibility gate below.
3. **Run early and cache.** An eligible guess runs against the real server; its result waits in the cache.
4. **Hit or miss.** If the agent asks for exactly that call, same tool, same arguments, it gets the cached
   result at once. Otherwise the early result is thrown away unseen.

### One real run, step by step

Claude Code, asked to triage the open issues in `encode/starlette`, running through SpecProxy in `on` mode. The
times come from the ledger; 0.00 s is Claude's first call.

| Time | Claude | SpecProxy |
|---|---|---|
| 0.00 s | Calls `list_issues` | Nothing guessed yet: forwards it to GitHub, 0.80 s |
| 0.81 s | Reads the list, thinking | Takes the issue numbers from the list's `number` field and runs `issue_read` #3793, #3786, #3447 and #869 early. All four are back by 2.06 s |
| 2.34 s | Calls `issue_read` #3793 | Exact match: answered at once, 1.19 s saved |
| 2.88 s | Calls `issue_read` #3786 | Hit, 1.25 s saved |
| 3.31 s | Calls `issue_read` #3447 | Hit, 1.19 s saved |
| 4.11 s | Writing its summary | Asks GitHub for #3786 again and compares: identical (`lossless_check`) |

Time spent waiting for tools fell from about 4.4 s to 0.8 s. The guess for #869 was never asked for and was thrown
away unseen: one extra GitHub read. Claude's own thinking took the same time, and every answer it got was GitHub's
real answer for exactly the call it made.

The predictor never learnt issue numbers. From recorded sessions it learnt that after `list_issues` comes
`issue_read`, with `owner` and `repo` carried over and `issue_number` taken from the `number` field of the list
([`predictor.py`](src/specproxy/predictor.py), `ResultAwarePredictor`). That is why it works on a repo it has never
seen. Watch your own runs with `uv run specproxy watch`.

## Why it's safe

![The eligibility gate: a call runs early only if it passes every check.](docs/images/eligibility.svg)

| Rule | What it means |
|---|---|
| Deny by default | A call runs early only with a positive reason. Any doubt means it waits for the agent. |
| Hard blocklist | `create`, `update`, `delete`, `merge`, `push`, `comment`… in a tool's name or description: never speculated. |
| Hints aren't trust | `readOnlyHint` counts only from servers you've marked `trusted`, as the MCP spec advises. |
| Models can only veto | The SIE classifier can block a call, never approve one. A wrong model costs speed, not safety. |
| Writes clear the cache | Any call that isn't eligible empties that server's cache *before* it's forwarded. |
| Exact, single-use hits | Arguments are canonicalised and must match exactly; a hit is served once. |
| Fail open | Any error in prediction, cache or speculation falls back to a normal forwarded call. |
| Secrets stay out | Tokens and keys are redacted from the ledger before anything is written. |

One limit: an early result can be up to 30 seconds old when it is used (`ttl_seconds`). Writes through SpecProxy
clear the cache, but a change made by *someone else* in that window is not noticed. Lower the TTL to shrink it.

## Small models, only where rules fail

All models run on [Superlinked's inference engine (SIE)](https://superlinked.com/docs).

| Step | Tool | Status |
|---|---|---|
| Arguments from JSON results | Regex: exact, works on truncated JSON | Built |
| Order the candidate calls | `Qwen3-Reranker-0.6B`, 0.36 s warm | Built, measured, **off**: it lowered hits |
| Is this tool read-only? | `DeBERTa-v3-large` zero-shot, veto only | Built, measured, **on** |
| Arguments from prose pages | `gliner2-base` (GLiNER), 0.40 s warm | Built, opt-in: no extra hits on our sessions yet |
| Tools never seen in training | `Qwen3-Embedding-4B`, once per tool list | Built, measured, **on**: 0 → 37 hits on unseen tool families |
| Next web page: rank a page's links | `R3-embedding-0.6b`, 0.4-1 s per page | Built, measured, opt-in: followed link ranked 1st 58% vs 21%; 0 → 6 web hits at `min_score` 0.2 |

GLiNER runs only where the predictor learnt, from recorded sessions, that an argument came from prose. It
only learns from values that are new to the session, so `repo=uv` showing up on every page isn't mistaken for
an extracted value. JSON fields and URLs stay on regex, which is exact. Turn it on with
`predictor.sie_entities: true`; without SIE it simply has no opinion and the other sources carry on.

**Tools it has never seen.** Embeddings of tool names and descriptions do analogies, like *king − man + woman ≈
queen*: `issue_read − list_issues + list_pull_requests` lands on `pull_request_read`, and `issue_number` maps to
`pullNumber` through the input schema. So rules learnt on issues carry over to pull requests and commits without
a single recorded call of them. Holding out each tool family in turn: 0 hits without it, 37 with
`Qwen3-Embedding-4B`; bge-m3, arctic-embed-l and R3-0.6b got 0 to 6, because they pick the wrong analog
([notes/14](notes/14-tool-transfer-embeddings.md)). The guesses still pass the same gate.

The classifier runs once per tool list, in the background, so it never adds latency to a call. Scored on all
94 tools of GitHub's official MCP server, with GitHub's own annotations hidden:

![Rules alone let 3 writes through; with the DeBERTa classifier, none.](docs/images/classifier.svg)

Rules alone let 3 writes through, because their names sound harmless. The classifier closes exactly those
gaps. We chose DeBERTa over gliclass by measurement: gliclass was just as safe but blocked 36 harmless reads.
Reproduce with `uv run specproxy eval-classifier -c specproxy.yaml`.

## Status

| | |
|---|---|
| **Built and tested** | Pass-through proxy and redacted ledger · eligibility gate · speculative cache and invalidation · n-gram and result-aware predictors · shadow mode · **live speculation in `on` mode** · lossless re-run check · offline replay that follows the recorded clock · side-by-side live demo page · held-out test sessions · calibrated scores · learning from use · SIE reranker, GLiNER argument extraction and read-only classifier · 107 tests; the end-to-end ones run a small MCP server as a real subprocess |
| **Next** | Web pages the agent already knows the address of · more kinds of tasks and tool servers |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q                                   # ~2 min, spawns a small MCP server
cp examples/specproxy.example.yaml specproxy.yaml  # then edit the upstreams
```

Secrets go in environment variables, never in the config: the config refers to them as `${GITHUB_TOKEN}`
and `${SIE_API_KEY}`. Use a read-only GitHub token. Without `SIE_API_KEY`, local heuristics stand in for SIE.

### Connect an agent

SpecProxy speaks MCP over stdio.

**Claude Code:**
```sh
claude mcp add --scope user specproxy -- uv --directory /path/to/specproxy run specproxy serve -c /path/to/specproxy/specproxy.yaml
```
Tools appear as `mcp__specproxy__<tool>`. Remove the original servers from the agent so every call goes
through the proxy.

**Cursor, Antigravity, Claude Desktop** (generic `mcpServers` JSON; file location varies by client):
```json
{
  "mcpServers": {
    "specproxy": {
      "command": "uv",
      "args": ["--directory", "/path/to/specproxy", "run", "specproxy", "serve", "-c", "/path/to/specproxy/specproxy.yaml"]
    }
  }
}
```
On Windows use forward slashes (`D:/dev/specproxy`) or doubled backslashes in JSON.

### Watch it work

In a second terminal, `uv run specproxy watch` follows the newest ledger and prints every call, early run, hit,
block and wasted guess as it happens. For guesses in `on` mode, point the predictor at recorded sessions:
`predictor.train_ledgers: ["data/sessions/*.jsonl"]` (globs are allowed).

### Modes

| `mode:` | What happens |
|---|---|
| `off` | Pure pass-through. Records every call to the ledger: the dataset. |
| `shadow` | Also predicts and logs would-hit / would-miss. Never runs anything early. |
| `on` | Runs eligible guesses early and serves exact matches. Re-runs 20% of hits to check they are still identical (`lossless_check` in the ledger). |

## See it run

```sh
uv run specproxy demo        # then open http://127.0.0.1:8765
```

The page replays one recorded agent session, with the agent's real thinking pauses, through two live proxies at
the same time: one passing calls straight through, one running early calls. The tool calls are real, against the
real servers. The predictor has never seen the session it is playing. A button makes the predictor guess a write,
to show the gate refusing it.

The picker has two kinds of session. Under **Known tools**, SpecProxy learnt from other recordings that use the same
tools. Under **New tools, SIE guesses**, every recording that used the session's tool family (say, issues) is left out,
as if that server were new, and the guesses come from SIE embeddings; the page shows the tool comparisons behind them.
Measured separately, SpecProxy with and without embeddings over 15 such sessions: without them no early calls at all,
with them 18 of 44 were used and waiting fell from 31 s to 23 s. Seven of the 15 got no hit
([notes/17](notes/17-unseen-tools-demo.md)). Both lanes start with the agent's recorded opening think, and at the end
the page shows each tool result from both lanes side by side.

**More than GitHub:** `uv run specproxy demo -c examples/specproxy.multi.yaml` adds a local files server and a library
docs server, with recorded sessions for both. With 73 sessions and three new rules, 107 of 223 next GitHub calls are
guessed exactly (94 before), with 100 wasted early calls instead of 138. Local files are guessed sometimes but are
already instant; docs questions are reworded on every call and can't be guessed ([notes/18](notes/18-more-servers-more-sessions.md)).

## Results

24 sessions recorded from Claude Code doing read-only GitHub and web tasks (94 calls). Each is scored by a
predictor trained only on the other 23.

![Waiting by kind of task: triage, pull request review and commits fall by 39 to 58 percent; release notes do not change.](docs/images/results.svg)

| | |
|---|---|
| Next call guessed exactly, arguments included | **36 of 70** (an n-gram baseline: 0 of 70) |
| Time spent waiting, 20 GitHub sessions, live | **45 s → 30 s, a third less** (replay predicted the same) |
| Time spent waiting, all 24 sessions with the web ones, live | 85 s → 70 s, 18% less |
| Early calls that were never used | 77 of 113: about two wasted per hit |
| Hits that differed from calling the server directly, live | 0 of 37 |

Where it helps and where it doesn't: list-then-open work (issue triage, PR review, commits) gains the most, up to
75% on one session. Web pages and release notes gained nothing: the next address wasn't predictable from the
sessions we have. If an agent opens three items at once, one wrong guess still costs a full wait.

Read these as early numbers. The set is small, several tasks share a template, and the predictor was improved
after looking at these sessions. Early calls also count against a server's rate limit.

### On sessions it was never tuned on

So 18 more were recorded afterwards, on repos none of the 24 used (psf/black, tokio-rs/axum, python-poetry/poetry,
aio-libs/aiohttp, expressjs/express, sveltejs/svelte, fastapi/sqlmodel) and six new websites. The predictor
learns only from the first 24 and is scored only on these.

| Held out: 18 sessions, 52 calls | Before calibration | Now |
|---|---|---|
| Hits | 21 | 23 |
| Early calls / never used | 56 / 35 | 45 / 22 |
| Wasted per hit | 1.7 | **1.0** (0.8 after learning from the earlier held-out sessions) |
| Less waiting, 12 GitHub sessions | 29% | **31%** |
| Less waiting, 6 web sessions | 0% | 0% |

GitHub list-then-open work carries over to repos it has never seen. Web pages don't, and they are 69 of the 106
seconds of waiting.

**Fewer wasted calls.** A guess's score is now calibrated: after training, the predictor guesses its own training
sessions out of sample and records, per kind of guess (after `list_issues`, `issue_read` of the 4th item), how often
such a guess was really used. `speculation.min_score: 0.35` then means "launch only guesses used about a third of
the time or more". On the 24 sessions this cut wasted calls from 76 to 25 for the same time saved (15.5% vs 15.7%).

**Learning from use.** With `predictor.learn_from_use` (on by default) the proxy also learns, in the background,
from its own past ledgers in `ledger_dir`, so it gets better the more it is used without recording anything.

## Measuring it

Every proxy run writes a JSONL ledger to `ledger_dir`: each call's arguments, tool time and **think gap** (time
since the previous result went back). Turn on `recording.record_results` for the result-aware predictor;
results are redacted before they are stored.

```sh
uv run python scripts/record_sessions.py                    # record 24 read-only sessions with Claude Code
uv run python scripts/record_sessions.py --set heldout      # the 18 held-out ones, into data/heldout
uv run specproxy analyze data/*.jsonl                       # calls, think gaps, oracle ceiling
uv run specproxy replay  data/*.jsonl --predictor ngram     # baseline
uv run specproxy replay  data/*.jsonl --predictor result    # result-aware
uv run specproxy replay  data/heldout/*.jsonl --train data/sessions/*.jsonl --predictor result  # held-out test
uv run specproxy replay  data/*.jsonl --predictor result --min-score 0.25   # try another launch threshold
uv run specproxy replay  data/*.jsonl --predictor result --sie specproxy.yaml --use entities  # + GLiNER
uv run specproxy replay  data/*.jsonl --predictor result --sie specproxy.yaml --use both      # + GLiNER + reranker
```

Replay follows the recorded clock: a guess sees only results that had already come back, and takes the time it
really takes. It scores each session with a predictor trained only on the *other* sessions. Two kinds of number
come out. **Agent waited** is the one to quote: the time the agent stood still, counting calls made at once only
once. The **ceiling** is per call: no predictor can hide more than the call took, or more than the time since
the first result came back.

## Repository

```
src/specproxy/
  proxy.py           the MCP server facing the agent, and clients to each upstream
  eligibility.py     the gate: blocklist, trust + readOnlyHint, classifier veto
  cache.py           exact-match, single-use, TTL speculative cache
  predictor.py       n-gram and result-aware predictors
  sie_client.py      Superlinked SIE: reranker, zero-shot classifier, local stub
  replay.py          offline leave-one-session-out scoring on the recorded clock
  demo.py, demo.html live side-by-side demo page
  classifier_eval.py eval-classifier command
  ledger.py          redacted JSONL audit log
scripts/record_sessions.py  records the dataset with headless Claude Code
notes/               build log from the ground up, with analogies
```

The [notes](notes/README.md) explain every part from first principles, in the order it was built.
