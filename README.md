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

## Small models, only where rules fail

All models run on [Superlinked's inference engine (SIE)](https://superlinked.com/docs).

| Step | Tool | Status |
|---|---|---|
| Arguments from JSON results | Regex: exact, works on truncated JSON | Built |
| Order the candidate calls | `Qwen3-Reranker-0.6B`, 0.36 s warm | Built, measured live |
| Is this tool read-only? | `DeBERTa-v3-large` zero-shot, veto only | Built, measured |
| Arguments from prose pages | `gliner2-base` (GLiNER), 0.40 s warm | Built, measured live |

GLiNER runs only where the predictor learnt, from recorded sessions, that an argument came from prose. It
only learns from values that are new to the session, so `repo=uv` showing up on every page isn't mistaken for
an extracted value. JSON fields and URLs stay on regex, which is exact. Turn it on with
`predictor.sie_entities: true`; without SIE it simply has no opinion and the other sources carry on.

The classifier runs once per tool list, in the background, so it never adds latency to a call. Scored on all
94 tools of GitHub's official MCP server, with GitHub's own annotations hidden:

![Rules alone let 3 writes through; with the DeBERTa classifier, none.](docs/images/classifier.svg)

Rules alone let 3 writes through, because their names sound harmless. The classifier closes exactly those
gaps. We chose DeBERTa over gliclass by measurement: gliclass was just as safe but blocked 36 harmless reads.
Reproduce with `uv run specproxy eval-classifier -c specproxy.yaml`.

## Status

| | |
|---|---|
| **Built and tested** | Pass-through proxy and redacted ledger · eligibility gate · speculative cache and invalidation · n-gram and result-aware predictors · shadow mode · offline replay with the oracle ceiling · SIE reranker, GLiNER argument extraction and read-only classifier · 51 tests against real MCP server processes |
| **Not built yet** | Launching early calls in `on` mode (the cache already serves hits; nothing fills it yet) · lossless re-run check · live dashboard |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q                                   # ~1 min, spawns real MCP servers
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

### Modes

| `mode:` | What happens |
|---|---|
| `off` | Pure pass-through. Records every call to the ledger: the dataset. |
| `shadow` | Also predicts and logs would-hit / would-miss. Never runs anything early. |
| `on` | Serves cached hits. (Launching early calls is the next milestone.) |

## Measuring it

Every proxy run writes a JSONL ledger to `ledger_dir`: each call's arguments, tool time and **think gap** (time
since the previous result went back). Turn on `recording.record_results` for the result-aware predictor;
results are redacted before they are stored.

```sh
uv run specproxy analyze data/*.jsonl                       # calls, think gaps, oracle ceiling
uv run specproxy replay  data/*.jsonl --predictor ngram     # baseline
uv run specproxy replay  data/*.jsonl --predictor result    # result-aware
uv run specproxy replay  data/*.jsonl --predictor result --sie specproxy.yaml --use entities  # + GLiNER
uv run specproxy replay  data/*.jsonl --predictor result --sie specproxy.yaml --use both      # + GLiNER + reranker
```

The **oracle ceiling** is `Σ min(think gap, tool time)`: no predictor can hide more than the call took, or more
than the model spent thinking. Replay scores each session with a predictor trained only on the *other*
sessions, and reports the share of that ceiling captured. Calls that could never run early are excluded
from both sides, so the percentage isn't flattered.

## Repository

```
src/specproxy/
  proxy.py           the MCP server facing the agent, and clients to each upstream
  eligibility.py     the gate: blocklist, trust + readOnlyHint, classifier veto
  cache.py           exact-match, single-use, TTL speculative cache
  predictor.py       n-gram and result-aware predictors
  sie_client.py      Superlinked SIE: reranker, zero-shot classifier, local stub
  replay.py          offline leave-one-session-out scoring
  classifier_eval.py eval-classifier command
  ledger.py          redacted JSONL audit log
notes/               build log from the ground up, with analogies
```

The [notes](notes/README.md) explain every part from first principles, in the order it was built.
