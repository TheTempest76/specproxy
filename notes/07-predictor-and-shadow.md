# 07 - Predictor, shadow mode, and replay (M4, M5)

## The predictor: a habit-tracker (`predictor.py`)
**Analogy: a regular's usual order.** The waiter has seen that after the starter, you've ordered "steak,
medium" 8 times out of 10. So next time, they guess "steak, medium". No understanding of food, just counting.

`NGramPredictor` counts "after tool X, which exact call came next" across recorded sessions. An **n-gram**
is just "the last n things". Order 2 = look at the previous tool only. If the context was never seen it
**backs off** to a shorter one (down to "what's most common overall").

It predicts a whole call, *tool and arguments*. That's the honest part: a hit needs the arguments to
match **exactly**. Habit-counting will usually get the tool right and the args wrong (`get_issue #4512`
vs `#4511`). That gap is precisely what a result-aware predictor will beat.
**This is the baseline we have to beat in the results table.**

`Predictor` is a tiny interface (`predict(history, k)`), so the SIE-based predictor later plugs in the
same hole.

## Shadow mode: a dress rehearsal
**Analogy: the waiter writes down guesses on a notepad but doesn't tell the kitchen.** After every
response the proxy predicts, checks each guess against eligibility, and logs:
- `prediction` - the candidates, scores, and whether each is eligible
- `spec_blocked` - a candidate that was *denied* and why (this is the demo's "NOT SPECULATED" moment)
- `would_hit` / `would_miss` - when the next real call arrives: was it one of the eligible guesses?
Nothing is run early and nothing is served. Safe to run on real work while we measure.

Also: `session_start` now records an **eligibility map** (tool -> allowed?) so offline replay can apply the
exact same rules the live proxy used without needing the servers.

## Replay: re-watching the game tape (`replay.py`)
We can't re-run the agent (it takes a different path each time), but we *can* replay the recorded call
sequences and ask "what would the predictor have guessed at each step?"

**Leave-one-session-out:** to score session 3, train only on sessions 1,2,4,5... Otherwise the predictor
has memorised the answer (*studying with the exam paper*). 

Metrics:
- **hit rate**: eligible prediction == next real call, tool + args exactly
- **seconds saved**: for each hit, `min(think_gap, tool_duration)` (can't hide more than either)
- **oracle ceiling**: the same sum over *all eligible* calls (perfect predictor)
- **% of oracle captured** = saved / ceiling
- **wasted calls**: early calls launched that weren't used (cost side of the trade)
Ineligible calls (writes) are **excluded from both** the numerator and the ceiling: we are not allowed to
speed them up, so counting them would flatter the numbers.

`uv run specproxy replay ledger1.jsonl ledger2.jsonl --order 2 -k 2`

## Config
```yaml
predictor:
  kind: ngram
  order: 2
  k: 2                       # candidates per step
  train_ledgers: [data/ledger-....jsonl]
```

## Known limitation
Ledgers store tool, args, timings, but **not result text**. Fine for the n-gram baseline. The result-aware
predictor (pull issue numbers out of a `list_issues` result) needs results, so a future opt-in
`record_results` option is required (with redaction), plus re-recording sessions. Plan for it when recording
the real sessions, otherwise that data would have to be collected twice.
