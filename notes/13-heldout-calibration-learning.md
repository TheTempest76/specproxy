# 13 - A fair test, fewer wasted calls, learning from use

Three things in one day, because each one measures the others: new sessions the predictor has never been tuned
on, scores that mean something so fewer guesses are wasted, and a proxy that keeps learning as it is used.

## 1. Held-out sessions: an exam the predictor hasn't seen
Every number so far came from the 24 sessions the predictor was *built* on. Fair inside one session (leave one
out), but I improved the predictor after looking at those same sessions. That's like a student writing the exam
questions they then sit.

So `scripts/record_sessions.py --set heldout` records 18 new tasks into `data/heldout/`: repos none of the 24
used (psf/black, tokio-rs/axum, python-poetry/poetry, aio-libs/aiohttp, expressjs/express, sveltejs/svelte,
fastapi/sqlmodel), new wording, and 6 web tasks on sites never fetched before. `specproxy replay
data/heldout/*.jsonl --train data/sessions/*.jsonl` learns only from the 24 and scores only the 18.

Three tasks first "failed": Claude answered from the issue list without opening anything (1 call). Their wording
now says "open each of the top three", and they were recorded again.

**What it showed** (18 sessions, 52 calls, predictor trained on the other 24):

| | Old predictor | Calibrated (`min_score` 0.35) |
|---|---|---|
| Hits | 21 | 23 |
| Early calls launched / wasted | 56 / 35 | 45 / 22 |
| Wasted per hit | 1.67 | 0.96 |
| Less waiting, all 18 | 9.9% | 10.6% |
| Less waiting, the 12 GitHub sessions | 28.6% | 30.8% |
| Less waiting, the 6 web sessions | 0% | 0% |

The honest headline: on GitHub list-then-open work it generalises to repos it has never seen (about 30% less
waiting). On the web it does nothing, and the web sessions are 69 of the 106 seconds of waiting. That is the gap
the embedding work (note 14) goes after.

## 2. Calibration: making "score 0.6" mean 60%
Before, a guess's score was a product of shares (how often this tool follows that one, times how often this
argument pattern, times 0.8 per step down the list). Good for *ordering* guesses, meaningless as a number:
`min_score: 0.25` was a dial with no units. The waste was two calls per hit.

**Analogy: a weather forecaster who checks their record.** If on the days they said "70% rain" it rained half the
time, their 70 should really be read as 50. Calibration is keeping that record.

How it works (`ResultAwarePredictor._calibrate`):
1. Every guess has a **kind**: `(previous tool, guessed tool, (pattern rank, position in the list))`. For example
   "after `list_issues`, `issue_read` of the 4th item, in the most common argument pattern".
2. After training, the training sessions are split into 4 folds. A small predictor trained on 3 folds guesses
   every step of the 4th, and for each kind we count: made, and asked for later in that session.
3. A live guess's score becomes `(used + 2 * raw) / (made + 2)`: its kind's record, with the raw score worth two
   observations so a kind seen once doesn't jump to 0 or 1.

Three things I got wrong first, each found by measuring:
- **Position among the items not yet opened** was the first kind. After opening issue #1, issue #4 becomes
  "position 2" and looks as good as #2 did. The absolute position in the list is what agents follow ("open the
  top three").
- **Two argument patterns per item**: `issue_read` was guessed both as `method=get` and `method=get_comments`,
  and one of the pair was nearly always wasted. The pattern's rank is now part of the kind.
- **Calibrating on the training sessions themselves** (in-sample): the n-gram fallback *remembers* their exact
  calls, so it looked perfect. On a new repo those guesses are never used (16 of 16 wasted). Out-of-sample folds
  fixed it: they now score low and are not launched.

Then `min_score` became a real dial (24 training sessions, leave-one-out):

| `min_score` | hits | launched | wasted | less waiting |
|---|---|---|---|---|
| 0.10 | 32 | 111 | 79 | 15.5% |
| 0.25 | 31 | 71 | 40 | 15.5% |
| **0.35 (new default)** | 31 | 56 | 25 | 15.5% |
| 0.50 | 25 | 50 | 25 | 10.5% |

Against the old predictor on the same sessions (36 hits, 112 launched, 76 wasted, 15.7%): five fewer hits, but
those five saved almost nothing (15.7% vs 15.5%), and two thirds of the waste is gone. `k` (4, 6 or 8 guesses
considered) made no difference: the threshold does the work.

Tried and dropped: scoring a kind never seen in calibration as "the average guess" instead of its raw score.
It cost half the hits: the rare kinds were carrying real hits.

## 3. Learning from use
`predictor.learn_from_use` (default on): at startup, in the background, the proxy also learns from its own past
ledgers in `ledger_dir` (the newest 200, with results recorded, not the one being written, not those already in
`train_ledgers`). When training is done the new predictor is swapped in and `predictor_trained` is logged. A user
who never recorded anything still gets guesses after a few sessions of normal use.

**Analogy: a barista who remembers regulars.** Day one they ask everything; by the second week they start your
usual when you walk in.

Measured (replay `past_only=True`: each session may only learn from those before it):
- 24 training sessions, from nothing: 21 hits with only earlier sessions vs 31 with all the others. More use, more
  hits, about +10 hits for +12 sessions on average.
- Held-out, trained on the 24 *plus* the earlier held-out sessions: same 23 hits, wasted 22 -> 19.

`predictor.learn_live` (default **off**): retrain on the session in progress after every result, structure only
(it is left out of calibration, because its later calls haven't happened yet). Replay says it doesn't pay on our
sessions: no extra hits, 14 more wasted calls. Every pattern that repeats inside a session was already in
training. It may pay in a very long Claude Code conversation that moves to a new kind of task, so it stays as an
option, measured, off.

Safety: the demo turns both off. Its earlier runs contain the very session it plays, and its claim is "the
predictor has never seen this session". A retrain started before a demo reset can't swap in afterwards (a
generation counter).

## Watch out for
- Calibration needs at least 2 training sessions; with fewer, scores stay raw.
- Tests now write ledgers into a temp folder: with `learn_from_use` on, a test would otherwise learn from the
  repo's real ledgers and stop being repeatable.
- Replay's in-session learning is "off the clock" (retraining takes time but isn't charged): in the proxy it
  runs in the background, and a guess made meanwhile uses the previous predictor.
