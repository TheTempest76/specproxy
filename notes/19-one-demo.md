# 19 - One demo instead of two

## Why
The page had two groups of controls with almost the same buttons: "with and without SpecProxy" and "tools it has never
seen". Viewers had to learn what changed between them before they could watch anything. Now there is one picker, one
**Run live**, one **Show last run**, and the lanes always mean the same thing: left without SpecProxy, right with it.

Think of a shop with two tills that sell the same things. One till is easier to find.

## What changed
1. **One comparison.** The left lane is always the plain pass-through. The picker has "New tools, SIE guesses" sessions
   (their tool family is hidden from training) and "Known tools" sessions. The default is uv issue triage as new
   tools, because it shows both stories in one run: faster, and SIE is why. Bars SIE guessed start with "SIE:".
2. **The opening think.** Before its first call the agent thinks too. `replay.sessions_from_events` now keeps
   `opening` on the first call: first `request_received` minus `session_start` (1.4 to 3.3 s in our recordings). Both
   lanes wait it out, drawn in a lighter blue. Nothing can run early there: there is no result to guess from yet.
3. **What Claude reads.** At the end each tool result is shown from both lanes, with "identical" or "different".
4. **Layout.** A time axis under each lane, think times on the bars, a "65% less" headline, and the SIE panel next to the
   activity feed and the safety gate.

5. **Presentation picks first.** `FIRST` in demo.html lists the sessions shown at the top of each kind; the rest keep their
   order.

## Why not show Claude's answers?
The demo replays a recorded agent's calls. Claude does not run in either lane, so there is no answer per lane to
compare, and the recordings didn't keep the final text. Even two real runs would word their answers differently. What
can be shown is that the *input* to the model is the same, and that is the guarantee SpecProxy makes.

## Watch out
- "elapsed" now includes the opening think, so it is about 2.4 s longer than in older notes. Waiting time is unchanged.
- The opening runs from "proxy ready" to the first call, so it can include a little client start-up.
- The "without embeddings: no early calls" comparison is no longer on the page. It was measured over 15 sessions with the
  old page (note 17); the numbers stay in the README and the deck.
- `data/demo/last-unseen.json` is no longer read; `last-run.json` is the one fallback.

## Checked
uv triage, live on 20 Dec: as new tools, waiting 2.7 -> 0.9 s with 3 of 4 early calls used; as known tools 2.6 -> 0.9 s with
3 of 3. All 4 results identical both times. 107 tests pass.

## The deck
Updated to match: a new slide on guessing for unseen tools, SIE as guard *and* guesser, what each model is doing today, the
66-session before/after numbers, four tool servers, and a new status list.
