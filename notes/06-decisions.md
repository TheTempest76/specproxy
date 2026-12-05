# 06 - Decisions and open questions (running log)

| Date | Decision | Why |
|------|----------|-----|
| 2026-12-05 | Invalidate the whole upstream's cache on any non-eligible call | Can't know what a write touched; correctness over hit rate |
| 2026-12-05 | Classifier may only veto, never grant | A heuristic must not be able to unlock a write tool |
| 2026-12-05 | Cache entries are futures | Gives in-flight dedupe (rule 4) for free |
| 2026-12-05 | Keep description-scanning blocklist despite false positives | Spec'd in CLAUDE.md; failure direction is safe. Tune patterns in config instead |
| 2026-12-05 | No `sie_client.py` created yet | CLAUDE.md: don't invent the SIE API; the classifier hook is a plain callable |

## Open questions
- **Blocklist vs. real GitHub tool descriptions.** Likely to over-block reads (e.g. "...and comments").
  Check against the real server's tool list once connected; decide per-tool allowlisting vs pattern tuning.
  (Note: today the blocklist beats the allowlist, so an over-blocked read can only be fixed by editing patterns.)
- Which real MCP servers to record sessions against (GitHub, fetch, search)?
- Do we need a SIE key before the predictor milestone, or start with n-gram + heuristics?
