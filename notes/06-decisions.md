# 06 - Decisions and open questions (running log)

| Date | Decision | Why |
|------|----------|-----|
| 2026-12-05 | Invalidate the whole upstream's cache on any non-eligible call | Can't know what a write touched; correctness over hit rate |
| 2026-12-05 | Classifier may only veto, never grant | A heuristic must not be able to unlock a write tool |
| 2026-12-05 | Cache entries are futures | Gives in-flight dedupe (rule 4) for free |
| 2026-12-05 | Keep description-scanning blocklist despite false positives | Spec'd in CLAUDE.md; failure direction is safe. Tune patterns in config instead |
| 2026-12-05 | No `sie_client.py` created yet | CLAUDE.md: don't invent the SIE API; the classifier hook is a plain callable |
| 2026-12-06 | Created `sie_client.py`: abstract `SIEClient` + `StubSIEClient`, wired as the eligibility veto | CLAUDE.md described it but it never existed; the stub needs no API knowledge |
| 2026-12-06 | Stub vetoes on tool-name tokens only, not descriptions | Avoid the description false positives found in note 03 |
| 2026-12-06 | SIE key via `SIE_API_KEY` env var, redacted from ledger | Same pattern as GITHUB_TOKEN; never in committed files |


## Live speculation and real numbers (2026-12-11)
- Details and results in [note 12](12-live-speculation-and-results.md).
- `min_score` 0.25, `max_parallel` 4, `k` 4. Guessing more (k=6) gained 1 hit on the same sessions: not worth tuning to.
- Horizon stays at one step; two or three lowered hits.
- SIE reranker and GLiNER are off by default: one hurt and one didn't help on real sessions. Classifier stays on.
- Quote "agent waited" (33% replay, 35% live on GitHub tasks), not per-call tool time hidden (55%).

## Open questions
- **Blocklist vs. real GitHub tool descriptions.** Likely to over-block reads (e.g. "...and comments").
  Check against the real server's tool list once connected; decide per-tool allowlisting vs pattern tuning.
  (Note: today the blocklist beats the allowlist, so an over-blocked read can only be fixed by editing patterns.)
- Which real MCP servers to record sessions against (GitHub, fetch, search)?
- Do we need a SIE key before the predictor milestone, or start with n-gram + heuristics?

## Review pass after M3 (bugs found and fixed)
- `spec_hit.duration` was the wait time; `analyze` needs the **tool time**. Now `duration` = tool time,
  `saved` = tool time - time actually waited. (Would have silently shrunk the oracle ceiling.)
- Cache hits were reusable until TTL. Now **single-use**: reuse could serve stale data (not lossless).
- The shadow-mode test passed vacuously (default blocklist already blocked the tool). It now shares the
  eligible config with the hit tests, so only `mode` differs.
- Known gap for the speculator milestone: a speculative read launched while a write is still in flight
  could return pre-write data. The speculator must not launch while a non-eligible call is in flight.

## SIE client (2026-12-06)
- Bumped Python 3.11 -> 3.12 for `sie-sdk` (user approved).
- SIE used only for reranking (`client.score`); classification stays heuristic (no documented classifier).
- `wait_for_capacity=False` + 2s budget + background warm-up: cold SIE models take minutes, windows are seconds.
- `sie_rerank` off by default: it sends redacted result text to Superlinked, and its value is unproven until replay says so.
- Args extracted with regex, not SIE's GLiNER extractor: issue numbers/URLs are structured; regex is exact and works on truncated JSON.
- Prediction runs in a background task; stale predictions are dropped (`prediction_late`), never applied to the wrong step.

## GLiNER for arguments in prose (2026-12-08)
- Regex still handles JSON fields and URLs (exact). GLiNER handles the rest: a value the next call used that
  appears word-for-word in the previous result's *text* is learnt as `entity:<label>`, label from the argument
  name (`path` -> "file path", `package` -> "package name"; zero-shot, so any phrase works).
- Only values new to the session count. Otherwise `repo=uv`, which is on every page, would look extracted.
  Analogy: when a student writes an answer, credit the textbook only if they hadn't already written it earlier.
- Model: `fastino/gliner2-base-v1`, chosen live over `urchade/gliner_multi-v2.1` (gliner2 found file paths and
  `owner/repo`; gliner_multi found only package names). 0.40 s warm through the client, 1.4 s first call.
- Known limit, seen live: with two file paths in one sentence, gliner2 returns only the first. Text is sent in
  ~1200-char windows (max 8) so long pages aren't cut off after the model's few hundred tokens.
- Same rules as rerank: warm-up in the background, no opinion while cold, fail open, opt-in
  (`predictor.sie_entities`) because it sends redacted result text to SIE.
- Replay can measure it alone: `--sie specproxy.yaml --use entities` (or `both`).

## README and diagrams (2026-12-07)
- README rewritten for people meeting the project for the first time: problem, how it works, safety, models,
  measured classifier results, honest status (`on` serves hits but nothing launches early calls yet), setup.
- Diagrams are hand-written SVGs in `docs/images/` (timeline, architecture, eligibility gate, classifier
  results) in the deck's palette, with system fonts, because GitHub renders README SVGs as images and can't
  load web fonts. Each sits on its own light background so it reads in GitHub's dark mode too.
- Classifier chart is two panels on the same scale, not one chart with two colours: "writes let through" and
  "reads blocked" are different kinds of mistake, so they shouldn't share bars. Analogy: two thermometers
  side by side, not one with two liquids.
- Example config updated to match reality (official GitHub server via Docker, `recording`, `predictor`, SIE).

## First live run against GitHub (2026-12-07)
- Bug found only by the real server: GitHub's tools declare output schemas typed `["object", "null"]` or `oneOf`.
  The SDK accepts them when we *receive* the list but rejects them when we *send* it on, so tools/list failed for
  the whole proxy. Fix: `client_safe` drops an output schema whose top level is not `type: "object"` (the spec's
  rule); name, description, input schema and annotations untouched. Analogy: a courier re-checks parcels at the
  outbound door with stricter rules than the inbound one; we remove the one bad label instead of refusing the parcel.
  Losslessness holds: results pass through unchanged; the client just skips validating structured output.
- Smoke test (shadow mode, scratch ledger): 47 tools listed, list_issues on astral-sh/uv returned 16 KB through the proxy.

## SIE classifier (2026-12-06)
- DeBERTa zero-shot (not gliclass) for read-only classification: measured 0 writes let through and 1 read blocked on
  94 GitHub tools; gliclass blocked 36 reads. Threshold 0.8.
- Classify once per tool list in the background, cache by name; request path never waits on SIE.
- Keep the rules even though the model alone is more accurate: free, instant, independent of SIE being up.
- Pitch deck drafted as a Slides artifact (https://claude.ai/artifact/DpKST8XPjGA4rCjn9FUbVt); replay numbers are placeholders.

## M4/M5
- Ledgers do not store result text; the n-gram baseline does not need it. Result-aware predictor will need an
  opt-in, redacted `record_results`. Decide this BEFORE recording real sessions, or they must be re-recorded.
- Replay excludes ineligible calls from both hits and the oracle ceiling, so the headline % is not flattered.
- Predictions for tools missing from the session are treated as ineligible in replay (deny by default).
