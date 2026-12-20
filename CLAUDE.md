# SpecProxy

MCP proxy between an MCP client and upstream MCP servers. Forwards every call unchanged; during the
agent's "think gap" it predicts the next read-only calls, runs them early, caches results.
Hit -> instant result. Miss -> discarded. Core guarantee: **lossless** (agent never sees a result it
wouldn't have gotten itself; nothing with side effects runs speculatively).

## Stack / commands
Python 3.12 (sie-sdk needs it), uv. `uv run pytest -q` (tests spawn real stdio subprocesses; ~2 min). `uv run specproxy serve|analyze|replay|demo|eval-classifier`.
MCP SDK is **mcp 2.3.0** (not v1!): `from mcp import Client, StdioServerParameters`; `mcp_types` for models
(snake_case: `read_only_hint`, `input_schema`, `is_error`); low-level `mcp.server.Server(name, on_list_tools=, on_call_tool=)`
with handlers `(ctx, params)`; `mcp.server.mcpserver.MCPServer` for the fake server; `mcp.server.stdio.stdio_server`.
Upstream `Client(..., cache=None)` always: the SDK's own response cache would break losslessness.
ServerSession/connection objects are rebuilt per request in the SDK's modern era -> session id is per proxy run.
YAML 1.1 parses unquoted `off`/`on` as bools; config.py coerces.

`demo` replays a recorded session through two live proxies (off/on), page on :8765. One picker, always without vs with SpecProxy; sessions under "New tools" hide their tool family from training, so SIE embeddings make the guesses (`&unseen=1`). The opening think is played too (`RecordedCall.opening`). `examples/specproxy.multi.yaml` adds files + docs servers (needs repos in data/samples). `scripts/record_sessions.py` records data/sessions.
Clients on protocol < 2026-07-28 reject non-object `structured_content` -> `proxy.result_for` (GitHub sends lists).
Upstreams start one after another, `startup_timeout_s` each (Claude Code gives up at 30 s); a failed one is skipped.
When quoting replay, use "agent waited" (overlapping calls counted once), not per-call "tool time hidden".

## Hard rules
1. Deny by default. Speculatable only if: not blocklisted (tool name + description) AND (allowlisted OR
   upstream `trusted` with `readOnlyHint: true` and not `destructiveHint`) AND SIE classifier agrees (hook, default agree).
2. Any non-eligible call invalidates the whole cache for that upstream BEFORE being forwarded.
3. Cache hit requires exact match of canonicalised args (sorted keys, normalised JSON). No fuzzy matching.
4. Spec call in flight when real call arrives -> await it (no duplicate upstream call). If it errored, forward normally.
5. Fail open: any exception in prediction/cache/speculation falls back to normal forwarding.
6. Never log secrets (redact env values, tokens, Authorization-like strings). Ledger/data dirs are git-ignored.
7. Tool list aggregated across upstreams; original names unless collision, then `<upstream>__name`. Preserve description/inputSchema/annotations.

## Modes
`off` pass-through + logging (dataset recording) | `shadow` predict+log would-hit/miss, never execute/serve | `on` full.

## Ledger (JSONL, `t` monotonic + `wall`, `session`, `call_id`)
session_start, request_received(tool,args,args_hash,think_gap), upstream_start, upstream_end(duration,ok,size), response_sent,
prediction, spec_launch, spec_done, spec_hit(duration,saved), spec_miss, spec_discard(duration), spec_blocked(reason),
cache_invalidate, lossless_check(match). Oracle ceiling = sum over calls of min(think_gap, tool_duration).

## SIE
SIE = Superlinked Inference Engine (`sie-sdk`, key in env `SIE_API_KEY`). `sie_client.py`: abstract `SIEClient`, `StubSIEClient`
(local heuristics), `SuperlinkedSIEClient` (used when a key/endpoint is set). Uses `client.score` (rerank, 2s budget, `wait_for_capacity=False`) and
`client.extract` zero-shot (DeBERTa) for read-only classification and GLiNER (`gliner2-base-v1`) for arguments in prose results (opt-in `sie_entities`): primed in the background per tool list, veto-only. Everything fails open to "no opinion". Docs: https://superlinked.com/docs

## Style
Small typed modules, docstrings on public functions, no speculative abstractions, no unrequested features.
