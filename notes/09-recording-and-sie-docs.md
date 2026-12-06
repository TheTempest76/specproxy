# 09 - Recording real sessions, and what the SIE docs say

## record_results
**Analogy: the flight recorder now also keeps the cockpit audio, not just the instrument readings.**
With `recording.record_results: true`, every `upstream_end` / `spec_hit` line in the ledger carries the
result text (text blocks; else structured content; else just the block types like `<image>`).

Order matters: **redact first, then truncate.** A bug found by the tests: truncating first can cut a token
like `ghp_abc...` short enough that the redaction patterns no longer recognise it, leaking a partial secret.

Replay exposes it as `RecordedCall.result`, ready for the result-aware predictor.

## Recording setup
`specproxy.yaml` (git-ignored) runs the official GitHub MCP server (Docker) and `mcp-server-fetch` in `mode: off`.
Claude Code talks to SpecProxy; SpecProxy talks to them. Ledgers go to `D:/dev/specproxy/data/` (git-ignored).

## SIE, from the Superlinked docs (2026-12-06)
- **SIE = Superlinked Inference Engine**: an inference server (embed / rerank / extract), self-hosted or hosted as
  SIE Serverless (`https://api.superlinked.com`). It does **not** store vectors; we keep our own index.
- Python SDK `sie-sdk` (`from sie_sdk import SIEClient`), key from the `SIE_API_KEY` env var (matches our setup).
  **Requires Python 3.12+; this project is on 3.11.** Either bump Python or call the documented HTTP endpoints.
- Maps onto our three jobs:
  - **retrieve similar past moments** -> `client.encode(...)` embeddings + our own cosine search
  - **rerank candidates** -> `client.score(model, query, items)` (e.g. `BAAI/bge-reranker-v2-m3`)
  - **extract args from results** -> `client.extract(...)` (GLiNER NER). Regex is likely better for issue numbers/URLs.
  - **read-only classification** -> not clearly documented; needs a spike.
- **Latency matters for us:** cold models take a minute or more. A speculation window is only seconds, so SIE calls
  must be warmed up at proxy start and given a short timeout, falling back to the stub (fail open).
