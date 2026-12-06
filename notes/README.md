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

Roadmap: M3 eligibility+cache (done) -> M4 shadow mode (done) -> M5 n-gram baseline + replay (done) -> record_results + SIE client + result-aware predictor (done) -> record real sessions -> M6 live speculation
-> result-aware predictor -> M6 live speculation + lossless check -> dashboard -> demo numbers.
