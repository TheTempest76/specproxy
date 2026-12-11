# 12 - Running early for real, measuring it, and the demo

Until now SpecProxy could guess, and could serve from the shelf, but nobody was cooking early. This note is the
day that changed, what we measured, and what surprised us.

## What happens in `on` mode
1. A result goes back to the agent.
2. In the background the predictor makes up to 4 guesses, each with a score.
3. A guess is launched only if the gate says yes, its score is at least `min_score` (0.25), fewer than
   `max_parallel` (4) early calls are running, and no write is in flight on that server.
4. The result waits in the cache for 30 s, for one use.

**Analogy: the kitchen starts four likely dishes while you read the menu.** The right one arrives at once. The
others go in the bin, and you never hear about them. That bin is the price: about two wasted calls per hit.

Details that matter for "lossless":
- **A write stops everything.** The cache is emptied before the write is forwarded, and no early read starts until
  it has finished. A read that overlaps a write could return either the old or the new state.
- **Lossless check.** 20% of hits are run again afterwards and compared (`lossless_check` in the ledger).
  Analogy: a shop secretly re-weighing every fifth bag to check its own scales.
- **Guessed web addresses are stricter than real ones.** Only plain public https pages, with no query string,
  password or IP address. The agent may open anything; *we* may not open a link just because a page contained it.

## A dead server no longer takes the proxy down
Docker was off one morning, so the GitHub server couldn't start, so SpecProxy didn't start either, and Claude Code
lost every tool. Now a server that isn't up within 10 s is skipped with a message. It is 10 and not 20 because
servers start one after another and Claude Code hangs up after 30 s in total.

## Recording 24 sessions
`scripts/record_sessions.py` runs Claude Code without a window on 24 read-only tasks (triage, PR review, commits,
release notes, docs pages). Read-only is enforced twice: GitHub's server runs in its read-only mode, and only
named read tools are allowed. This gave 94 calls with real results and real thinking pauses.

## The predictor, after seeing real data
- The value it needs is often not in the *last* result. The agent lists issues once, then opens #1, #2, #3. So it
  looks back over the last 6 results. Analogy: keep the shopping list in your hand, not just the last item.
- It skips calls already made, and carries over arguments that rarely change (`owner`, `repo`).
- **Tried and dropped:** guessing two or three steps ahead. Fewer hits (33 and 34 instead of 36).

## Two ways we nearly fooled ourselves
**1. A replay that cheated.** The first replay let a guess use results that hadn't come back yet, when the agent
made several calls at once. Replay now follows the recorded clock. Analogy: marking an exam where the student
could see the next page.

**2. Adding up overlapping waits.** Replay said 55% of tool time was hidden on GitHub tasks. The live demo felt like
less, and it was. The agent often opens three issues *at once*. If two are ready and one isn't, you still wait for
that one. **Analogy: three friends going to a restaurant together. Two arriving early doesn't seat you sooner.**
Replay now also measures "agent waited", counting overlapping calls once. That is the number to quote.

## Results (2026-12-11)
| 20 GitHub sessions | Without | With | |
|---|---|---|---|
| Waiting, replay | 51 s | 34 s | 33% less |
| Waiting, live through the demo | 45 s | 30 s | 35% less |

By kind of task, live: triage 39% less, PR review 58%, commits 49%, issue search 12%, release notes no change.
Four web sessions: no change. With those included, 85 s becomes 70 s (18% less).

- Exact guesses: **36 of 70**. The n-gram baseline got **0 of 70**: it can guess the tool, never the issue number.
- Live: 37 hits, all 37 identical to what the other lane got straight from GitHub.
- **SIE, honestly.** The read-only classifier earns its place (3 writes let through becomes 0, across 94 tools). The
  reranker made guesses *worse* (16 hits against 31 at the time), so it is off. GLiNER added nothing on these
  sessions: the arguments came from JSON and URLs, where a regex is exact.

What these numbers are not: a big study. 24 sessions, several sharing a template, and the predictor was improved
after looking at them.

## Older clients and list-shaped results
GitHub sometimes returns a *list* as structured content. Protocol versions before 2026-07-28 only allow an object
there, and the SDK turned the whole result into an error. `result_for` drops that field for older clients; the same
data is in the text. Analogy: an old form with no box for lists, so we write it in the remarks.

## The demo page
`uv run specproxy demo`, then http://127.0.0.1:8765. Two live proxies replay one recorded session at the same time
with the agent's real pauses, one passing straight through and one running early. The tool calls are real. What is
*replayed* is the agent's side: which calls it makes and how long it thinks. Say so when presenting.
Each lane has its own GitHub server, so neither can help the other.

GitHub allows 10 searches a minute. Replaying a search session several times in a row hits that limit on both
lanes. Triage sessions don't use search.
