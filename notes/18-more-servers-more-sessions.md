# 18 - More servers, more sessions, and what they taught

## Two new kinds of server
`examples/specproxy.multi.yaml` has four: GitHub, web pages, **local files** (the official filesystem server, only
allowed to see `data/samples`) and **library docs** (Context7). 67 tools, about 7 s to start.

    uv run specproxy demo -c examples/specproxy.multi.yaml

I measured both before recording anything. What they are good for is not the same:

| | Call time | Can the next call be guessed? | Worth it for |
|---|---|---|---|
| GitHub | 0.4-0.9 s | yes, items come from the list | speed |
| Local files | 0.01-0.3 s | sometimes: 8 of 44 | proof it isn't GitHub-only; the gate (8 more writing tools) |
| Docs | 0.7-1.8 s | **no: 0 of 9** | an honest limit |

- **Files** are already instant, so a hit saves nothing you can see.
- **Docs** are slow enough, but the agent rewords its question on every call, and a hit needs exactly the same
  arguments. Like pre-cooking an order the guest describes differently each time. Matching "about the same question"
  would break the lossless promise, so it stays at zero.
- Context7's `query-docs` is also blocked from running early: its description says "whenever you *write* code", and the
  word blocklist stops at "write". A false alarm, but a safe one. The demo may still *replay* such a call, when a
  trusted server marks it read-only and the classifier agrees (`Demo._reads`).

**The classifier on servers it was never tuned on:** every reading tool scored 0.83 or more, every writing tool 0.59
or less (the limit is 0.8). 20 of 20 right.

## 49 more sessions
`scripts/record_sessions.py --set more|varied|files|docs`: 18 + 14 GitHub, 12 files, 5 docs. 73 in the demo now, 24
before. (Docs stopped at 5: the pattern was clear.)

## What changed in the predictor
1. **Numbers in prose** (`ref`): release notes name pull requests as "#16974", not in a JSON field. Release sessions had
   never had a single hit; now 6 of 14 and 29% less waiting (6 sessions).
2. **Files in a listing** (`child:`): folder + name, names often opened first (README before .gitignore).
3. **Habits**: if the agent read issue 1 and then its 50 comments, guess the same pair for issue 2, even if training
   never saw it. A waiter notices that this table orders water with every dish.

## The surprise: more data made it worse at first
Adding the first 18 sessions cut held-out hits from 24 to 15. The cause was my own wording: nearly all of them said
"open them one by one", so the agent never read a diff, and the predictor learnt that nobody does. The 14 `varied`
tasks, asked in different ways, were recorded to balance that. They helped only a little.

66 GitHub sessions, each scored by a predictor that never saw it, `min_score` 0.35:

| | Hits (of 223) | Wasted | Wasted per hit | Less waiting |
|---|---|---|---|---|
| Before: old rules, 24 sessions | 94 | 138 | 1.5 | 21.9% |
| New rules, 24 sessions | 116 | 157 | 1.4 | 25.9% |
| **New rules, all sessions** | **107** | **100** | **0.9** | **24.3%** |

So the **rules** bought the hits and the **data** cut the waste. At an equal number of hits (122), all sessions waste
168 where the 24 waste 208. I ship with all of them. Recording more of the same now gives little.

Be careful with the held-out set: I looked at it while writing these rules, so it is no longer a clean exam. The
14 `varied` sessions were recorded after the rules were written: 15 -> 17 hits of 50, a smaller gain. On the held-out 12
alone, all sessions give fewer hits than the 24 (19 against 26), with about half the waste.

## Speed
A guess takes 0.6 ms (median; 4 ms at worst). Training on 73 sessions takes 0.4 s at startup.

## Embeddings
All 67 tools and their arguments are embedded at start: 371 texts, 6.5 s. The analogies of note 14 hold with the
longer list: 35 hits with one tool family hidden (the same as with 47 tools). That is all the embedding there is to do
here; more of it would cost credits and change nothing.

## Watch out for
- A docs session can show "2 of 3 results identical" although nothing ran early: Context7 answers the same question
  differently from call to call. Don't use one in front of people.
- `data/samples` must hold the repos (`git clone --depth 1`): click, flask, httpx, requests.
- Both npx servers are pinned to a version. The filesystem server asks for Node 24 and warns on 22; it works.
