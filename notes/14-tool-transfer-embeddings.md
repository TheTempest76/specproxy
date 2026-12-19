# 14 - Guessing on tools it has never seen: analogies between tool embeddings

## The problem
Everything the predictor knows comes from recorded sessions: "after `list_issues` comes `issue_read`, with the
issue number from the list's `number` field". Give it a tool family it has never seen (pull requests, commits, a
different server) and it has nothing to say. Every new server would need its own recorded sessions first.

## The idea: king - man + woman = queen
Word embeddings famously do arithmetic: the vector for *king*, minus *man*, plus *woman*, lands near *queen*.
Tools have names and descriptions, so they can be embedded too (SIE `encode`, `Qwen/Qwen3-Embedding-4B`). Then:

1. **Analog.** The agent calls `list_pull_requests`, which has no learnt rules. The nearest tool that *has* rules:
   `list_issues` (similarity 0.86).
2. **Counterpart.** After `list_issues` comes `issue_read`. What is to `list_pull_requests` what `issue_read` is
   to `list_issues`? The tool nearest `issue_read - list_issues + list_pull_requests`: `pull_request_read` (0.94).
3. **Arguments.** `owner`, `repo`, `method` keep their names. `issue_number` has no namesake; the nearest
   argument of `pull_request_read` by name and description is `pullNumber`.
4. **Values.** Same rule as before: the number comes from the `number` field of the list the agent just got.

For commits it needs two more rules, both structural rather than learnt:
- `get_commit` takes `sha`, and the commit list has no `number` field. If the learnt field isn't in the new
  result, look for a field named like the target argument (`sha`).
- `issue_number` isn't similar enough to `sha` to map by meaning. But `get_commit` has exactly one required
  argument left empty, so the one learnt argument whose value comes from a result fills it. Learnt arguments with
  no counterpart (`method`) are dropped.

**Analogy: a new phone.** You've never used this model, but you've used phones: the thing that looks like a
camera icon probably opens the camera. You map the new layout onto the one you know.

Code: `transfer.py` (`ToolTransfer`), used by `ResultAwarePredictor._transferred` only when the last tool has
no learnt rules. Safety doesn't change: every guess still passes the same eligibility gate (deny by default),
enum values and required arguments are checked against the tool's schema, and with no embeddings (stub SIE, SIE
down) there are simply no transferred guesses.

## Measured: leave one family out
Sessions are grouped by tool family. For each family, train on every session that never touches it (24 + 18
sessions in all) and score the sessions that do. Without transfer the predictor has never seen these tools, so
it guesses nothing.

| Family held out | No transfer | Qwen3-Embedding-4B | bge-m3 | arctic-embed-l-v2 | R3-embedding-0.6b |
|---|---|---|---|---|---|
| Issues (60 calls) | 0 | **24** | 0 | 0 | 0 |
| Pull requests (24) | 0 | **6** | 6 | 0 | 0 |
| Commits (18) | 0 | **7** | 0 | 0 | 6 |
| Releases (8) | 0 | 0 | 0 | 0 | 0 |
| **Hits / wasted** | 0 / 5 | **37 / 39** | 6 / 27 | 0 / 5 | 6 / 11 |

Waiting on those families falls by 16-30% with the 4B model, on tools it never saw a single call of.

**Why only the large model works:** the smaller ones pick the wrong analog. arctic-embed and R3 think
`list_pull_requests` is most like `list_commits`, not `list_issues`, and bge-m3 is less sure of everything
(0.70 vs 0.86). Analogy arithmetic needs an embedding space where "the read tool of a family" is a consistent
direction, and only the 4B model has one here. This is the kind of comparison SIE makes cheap: four models, same
call, 836 texts embedded, about 16 seconds of SIE time in total.

Releases stay at 0: the release-notes sessions go `get_latest_release` -> `pull_request_read` with the PR number
inside prose, which no analogy fixes.

On the normal held-out test (note 13) transfer changes nothing (23 hits, 22 wasted either way): it only steps
in when the last tool has no rules of its own, so it costs nothing where the predictor already knows.

## In the proxy
`predictor.sie_transfer: true` (default). After the tool list is fetched, the proxy embeds every tool and every
argument once, in the background (`transfer_ready` in the ledger, about 5 s for GitHub's 47 tools). Until then,
and if it fails, there is no transfer. On close the proxy logs `sie_usage`: SIE calls, items and seconds per
method, so the cost is visible.

Replay: `uv run python scripts/dump_tools.py` saves the tool list to `data/tools.json`, then
`specproxy replay ... --sie specproxy.yaml --use none --tools data/tools.json`.

## Watch out for
- Thresholds: tools need similarity >= 0.5, arguments >= 0.8 to map by meaning. A loose argument threshold was
  worse than none: it mapped `issue_number` to `page` and `owner` to `sort`, and made guesses that never hit.
- The analogy of a tool with itself: the counterpart of the analog (`list_issues`) is the tool we started from
  (`list_commits`). Getting this wrong meant the shas were looked for in a result that didn't exist.
- Transferred guesses have no calibration record (kind `("transfer", ...)`), so they keep their raw score.
