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

## M4/M5
- Ledgers do not store result text; the n-gram baseline does not need it. Result-aware predictor will need an
  opt-in, redacted `record_results`. Decide this BEFORE recording real sessions, or they must be re-recorded.
- Replay excludes ineligible calls from both hits and the oracle ceiling, so the headline % is not flattered.
- Predictions for tools missing from the session are treated as ineligible in replay (deny by default).
