# 17 - The demo that shows SIE working

*Since note 19 this is no longer a separate run with its own controls; the left lane is now plain pass-through.*

## Why
The embeddings of note 14 gave the best SIE result in the project, and the demo never used them: training covers
every tool the demo plays, and the analogy is only tried on tools with no learnt rules. The page didn't mention SIE at
all. The race (note 15) took the space and was noisy. So the race is gone and this is in its place.

Think of a new waiter. They have never served wine, but they know that after "show the food menu" comes "take the
food order". The wine list looks a lot like a menu, so after it they get ready to take a wine order. This demo takes
away the wine shifts on purpose and watches whether the waiter copes.

## What a run does
Second control group on the page, or `POST /api/run?session=<id>&unseen=1`.

1. Take a recorded session that starts with an issue, commit or pull request tool.
2. Leave **every** session that used any tool of that family out of training (not just this one). For issues that
   leaves 12 of 24.
3. Replay it in two lanes with the same calls and pauses. SpecProxy is `on` in both, trained on the same sessions.
   Left: no embeddings. Right: embeddings. GLiNER is off in both, so embeddings are the only difference.
4. Show why each guess was made. `ResultAwarePredictor.explain_transfer` repeats the lookups and the proxy logs them
   as a `sie_analogy` event (after launching, so it never delays an early call). The page draws the event:
   never seen `list_issues` -> most similar `list_pull_requests` 0.87 -> agents follow it with `pull_request_read`
   -> so here `issue_read` 0.95 -> argument `pullNumber` becomes `issue_number`.

The "off" proxy plays the left lane: it is switched to `on` for the run and always switched back. If SIE returns no
embeddings the run says so and stops. It does not quietly show two identical lanes.

## Measured live (20 Dec, one run each, real GitHub and SIE)
| Hidden | Sessions | Early calls used, without -> with SIE | Waiting |
|---|---|---|---|
| issues | 10 triage | 0 of 0 -> 14 of 23 | 21.2 -> 13.8 s |
| pull requests | 3 reviews | 0 of 0 -> 2 of 11 | 5.4 -> 5.2 s |
| commits | 2 | 0 of 0 -> 2 of 10 | 4.8 -> 4.3 s |
| **all** | 15 | **0 of 0 -> 18 of 44** | **31.4 -> 23.3 s (26% less)** |

Every result was identical in both lanes. The best ones (uv, click, vite, pytest) get 3 of 3. Seven of the 15
got no hit: in six the guessed items weren't the ones the agent opened (it picked others, or the list has changed
since the recording), and for ruff nothing was sure enough to run early.

## Watch out for
- The default, `astral-sh/uv`, is one of the best. The weak ones are in the same menu; say so if asked.
- The embedding happens once, at start (47 tools, 313 texts, about 5.6 s). During a run nothing is sent to SIE; the
  page says this. Pressing a run before it has finished is fine: the unseen run waits up to 60 s for it.
- Commits and pull requests lists move on, so those sessions hit less often as the recordings age.
- Each kind of run keeps its own "Show last run" (`last-run.json`, `last-unseen.json`).
- `READ_TOOLS` moved from `race.py` back into `scripts/record_sessions.py`.
