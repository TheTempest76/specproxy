# SpecProxy notes

Running notes, written as the project is built, explained from the ground up with analogies.
Read in order. Each note says what was built, why, and what to watch out for.

| # | Note | Milestone |
|---|------|-----------|
| 01 | [The big picture](01-big-picture.md) | - |
| 02 | [Pass-through proxy and the ledger](02-passthrough-and-ledger.md) | M1, M2 (already built) |
| 03 | [Eligibility: who is allowed to run early?](03-eligibility.md) | M3 |
| 04 | [The cache: the pre-ordered food shelf](04-cache.md) | M3 |
| 05 | [Wiring it in, and the tests](05-wiring-and-tests.md) | M3 |
| 06 | [Decisions and open questions](06-decisions.md) | running log |
| 07 | [Predictor, shadow mode, replay](07-predictor-and-shadow.md) | M4, M5 |
| 08 | [The SIE seam (Superlinked)](08-sie-seam.md) | SIE stub |
| 09 | [Recording real sessions + SIE docs](09-recording-and-sie-docs.md) | record_results |
| 10 | [Result-aware predictor + real SIE client](10-result-predictor-and-real-sie.md) | SIE client |
| 11 | [Read-only classifier, scored vs GitHub](11-safety-classifier.md) | SIE classifier |
| 12 | [Running early for real, results, demo](12-live-speculation-and-results.md) | M6, demo |
| 13 | [A fair test, fewer wasted calls, learning from use](13-heldout-calibration-learning.md) | held-out, calibration |
| 14 | [Guessing on tools it has never seen](14-tool-transfer-embeddings.md) | SIE embeddings |
| 15 | [Two live agents racing (removed)](15-live-race.md) | demo |
| 16 | [The next web page: ranking links](16-next-web-page.md) | SIE embeddings |
| 17 | [The demo that shows SIE working](17-unseen-tools-demo.md) | demo, SIE embeddings |
| 18 | [More servers, more sessions](18-more-servers-more-sessions.md) | files + docs servers, predictor |
| 19 | [One demo instead of two](19-one-demo.md) | demo |

Done: everything in the original roadmap (eligibility, cache, shadow mode, replay, SIE, live speculation, lossless
check, recorded sessions, demo), then held-out sessions, calibrated scores and learning from use (13).
