# 15 - Two live agents racing

> **Removed later the same day (20 Dec).** Two live agents think for different lengths of time, and that difference
> was bigger than the 1-2 s SpecProxy saves, so the picture could point either way. It also showed nothing of SIE.
> [Note 17](17-unseen-tools-demo.md) is what replaced it. Kept here for the lessons, above all the slow-start bug.

## Why
The replay demo is the fair comparison: one recorded session, the agent's own pauses, the same calls through
both lanes. But it is a replay, and the first question is always "does it work with a real agent?". The race
answers that on screen: two real Claude Code agents, same task, same moment.

## How it works
`race.py`, started from the demo page ("Race two live agents"), or `POST /api/race?task=<id>`.

1. Two lane configs are written to a temp folder from the config file *as written*, so `${GITHUB_TOKEN}` and
   `${SIE_API_KEY}` stay placeholders and no secret touches the disk. The `off` lane is a pass-through; the `on`
   lane learns from `data/sessions`, `data/heldout` and `data/web` (`--race-train` on `specproxy demo`).
   Both force GitHub's server read-only (`GITHUB_READ_ONLY=1`), and `learn_from_use` is off, so a race never
   learns from the race before it.
2. Two headless `claude -p` processes start together, each with its own SpecProxy as its only MCP server and only
   the read tools allowed (the same `READ_TOOLS` list the recorder uses), in an empty folder.
3. The demo server follows both ledgers as they are written and turns them into the same page events the replay
   uses (`call_start`, `call_end`, `spec_launch`, `spec_hit`...), timed by each event's wall clock. So the
   lanes, the dashed "running early" boxes and the feed all work unchanged.
4. When an agent answers, its lane ends and the first lines of its answer appear under it. The result strip shows
   waiting on tools, time from first tool call to answer, early calls used, and calls each agent made.

**Analogy: two cooks, same recipe, one with a kitchen porter** who lays out the next ingredients while the cook is
still reading the recipe. The cooks don't read at the same speed, so judge the porter by how long each cook
stood waiting for ingredients, not by who finished first.

## Measured, first two races (20 Dec)
| Task | Calls (off / on) | Early calls used | Tool waits, on lane |
|---|---|---|---|
| Triage pallets/werkzeug: list, open three | 4 / 4 | 3 of 3 | the three `issue_read`: 0.00 s each, vs about 0.9 s off |
| Review two PRs in pallets/jinja | 3 / 3 | 2 of 4 | |

The striped bar before the first call is Claude Code starting and launching its proxy and GitHub's Docker
server: about 15 s on this machine, the same for both lanes, and not counted in the comparison.

## Watch out for
- It is live: both agents can choose different calls, and Claude's thinking time varies more than the tools
  save. Say so on stage, and point at the waiting numbers. The replay above it is the controlled experiment.
- Each race costs two Claude Code runs (about 30 s each) and GitHub reads with your token.
- "Show last run" replays the most recent run, race or replay: the fallback if the network misbehaves.

## The race that made SpecProxy look slower (20 Dec, fixed)
The first races on the page showed the SpecProxy agent finishing *later*. The ledgers said why: its proxy opened
1.8 s after the other one, because it trained its predictor (58 sessions, with calibration: 1.6 s) before it
could answer Claude. Every tool wait was shorter, but the whole lane started late.

First fix tried: train in the background and serve at once. Worse: training competed with the first call for the
Python interpreter, GitHub's first answer took 3.4 s instead of 1 s, and the guesses after the list were lost
(the predictor wasn't ready yet). **Analogy:** a waiter who takes your order while still reading the menu
himself: neither job goes well.

Real fix: make training fast and keep it before serving. Most of the time went to regexes scanning 20,000-char
results for values that weren't there, once per calibration fold. Now: a plain substring check first, each JSON
key found by looking back from the value instead of scanning every key, and results cached. 5.3 s -> 0.3-0.7 s
under the same load, replay numbers unchanged. The page also times each race lane from its agent's first tool
call, so starting Claude and its servers isn't counted.

After the fix: triage 2.4 s -> 1.0 s of waiting (3 of 3 early calls used), PRs 2.6 s -> 1.2 s (2 of 4), and the
SpecProxy agent's last tool result came 1.0-1.3 s earlier in absolute terms despite starting 0.2 s later.
