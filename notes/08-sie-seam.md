# 08 - The SIE seam (Superlinked)

## What SIE is for, in this project
SIE (Superlinked) is the "smart" part of the plan. Three jobs, eventually:
1. **Classify**: "does this tool call look read-only?" (a second opinion on eligibility)
2. **Extract**: pull likely next arguments out of the last result (issue numbers, URLs)
3. **Retrieve + rerank**: find similar moments in past sessions and order candidate next calls

## What exists now (`sie_client.py`)
**Analogy: a wall socket installed before the appliance arrives.** The wiring, the shape of the plug and
the place on the wall are all fixed. Right now a cheap plug-in lamp (the stub) is in it. When the real
appliance (Superlinked) arrives, it goes into the same socket and nothing else in the house changes.

- `SIEClient`: the abstract interface. Today it has one method, `classify_read_only(tool, args)`. Extraction and
  reranking get added when the result-aware predictor is built (they need recorded results first).
- `StubSIEClient`: local heuristics, no network. It **agrees by default** and vetoes tool *names* containing a
  mutating verb the blocklist misses (`set_`, `post`, `trigger`, `approve`, `label`, `run`...). It splits
  camelCase, so `triggerWorkflow` is caught. It does not scan descriptions, to avoid the over-blocking seen in note 03.
- `make_sie_client(cfg)`: **update (note 10): returns the real `SuperlinkedSIEClient` when a key or endpoint is set**, else the stub. Originally it always returned the stub. A marked `>>> REAL SIE CLIENT GOES HERE <<<`
  comment is the one place the real client plugs in.

## How it's wired
The proxy passes `sie.classify_read_only` into `check_eligible` as the classifier. From note 03: **it can only
veto, never grant**, and an exception counts as "no". So even a buggy or wrong SIE can make SpecProxy
*slower*, never *unsafe*. *A second doorman can turn people away, but can't let in someone the first refused.*

`session_start` records `sie: "stub"` (or the real client's name later), so every ledger says which brain made
its decisions.

## The API key
- Put it in the **`SIE_API_KEY` environment variable**. The config references it as `"${SIE_API_KEY}"`, which
  is interpolated at load time (same mechanism as `GITHUB_TOKEN`).
- It is added to the ledger's redaction list, so it can never be written to a log.
- Never paste the key into `specproxy.yaml` or any committed file. `specproxy.yaml` and `.env` are git-ignored anyway.

Why we don't call Superlinked yet: CLAUDE.md says don't invent the SIE API. Guessing endpoints/payloads would
produce code that looks done but silently fails. We wait for the docs.
