# 10 - The result-aware predictor and the real SIE client

## Python 3.12
The Superlinked SDK (`sie-sdk`, 0.11.6) needs Python 3.12+, so the project moved from 3.11 to 3.12. All tests
passed unchanged after the bump.

## The result-aware predictor (`ResultAwarePredictor` in `predictor.py`)
**Analogy: a waiter who reads the menu you were just handed.** The n-gram waiter only knows your habits
("after starters you usually order a main"). This one *looks at what's in front of you*: you were just shown
issues #4512, #4511, #4510, so you'll probably open #4512 next.

How it learns (from recorded sessions, needs `record_results`):
1. For each pair *previous call -> next call*, take each argument value of the next call (e.g. `issue_number: 4512`).
2. Search the previous result for it. If it appears as a JSON field (`"number": 4512`), remember the **source**:
   `list_issues -> get_issue.issue_number comes from "number"`. URLs in plain text are a second source kind.
3. Count which source wins for each (prev tool, next tool, argument).

How it predicts:
- After `list_issues` returns, pull every `"number"` out of the live result, **in order**, and build
  `get_issue(issue_number=...)` for each. The first one listed scores highest (agents usually go top-down).
- Other arguments (`owner`, `repo`) are copied from earlier calls in the session, else the most common value.
- No source learned? Fall back to the n-gram baseline (at half weight).

It uses **regex, not a JSON parser**, because recorded results are capped at 20,000 chars and so often cut
mid-JSON. Regex still finds `"number": 4512` in a truncated blob.

Why this matters: the n-gram baseline can only ever repeat argument values it has seen before. Issue numbers
are new every time, so it scores **0 hits** on triage. In a synthetic replay test the result-aware predictor
hits every time. *That gap is the headline of the results table.*

## The real SIE client (`SuperlinkedSIEClient` in `sie_client.py`)
SIE (Superlinked Inference Engine) is an inference server. We use **one** capability: `client.score`, a
**reranker** that scores how relevant each text is to a query.

**Analogy: the waiter has 5 guesses written down; a sommelier (SIE) re-orders them by how well each fits what
you've just been served.** The sommelier can change the *order*, never add a guess or approve a write.

- **Query:** "after list_issues({...}) the result was: <first 1500 chars>". **Docs:** each candidate call as text.
- **Only reorders the top few** candidates. If it returns nothing, the heuristic order stands.
- **Time budget:** `timeout_s` (default 2s). `wait_for_capacity=False` is passed, because the SDK's default can
  block for up to 15 minutes while a cold model loads. A speculation window is seconds.
- **Warm-up:** at proxy start a background thread loads the model (cold start can take minutes). Until it succeeds,
  `rerank` returns "no opinion" instantly.
- **Classification stays local** (the stub's heuristics): the docs don't document a classifier we can rely on.
- **Privacy:** reranking sends (redacted) result text to Superlinked's servers. That's why `predictor.sie_rerank`
  is **off by default**, and why the text is passed through the ledger's redactor first.

Is reranking actually useful? Unknown. A reranker is trained for "is this document relevant to this question",
which isn't quite "is this the next tool call". **Measure, don't assume**:
```
uv run specproxy replay data/*.jsonl --predictor ngram
uv run specproxy replay data/*.jsonl --predictor result
uv run specproxy replay data/*.jsonl --predictor result --sie specproxy.yaml
```
Keep SIE in the live config only if the third line beats the second.

## Prediction moved off the response path
Before: the proxy predicted *before* handing the result back, which is fine for counting but not for a network
call to SIE. Now prediction runs in a background task while the agent thinks.
**Analogy: the waiter serves your plate first, then writes down guesses on the way back to the kitchen.**
If the agent's next request arrives before the guess is ready, the guess is thrown away (`prediction_late`
in the ledger), never applied to the wrong step.

## Live check against SIE Serverless (2026-12-06)
- The key works. `BAAI/bge-reranker-v2-m3` (from the docs example) is **not** offered on Serverless; `list_models()`
  shows 55 models. Default switched to **`Qwen/Qwen3-Reranker-0.6B`**.
- Latency: **0.83s first call, ~0.36s warm.** That fits inside a typical think gap (seconds), and the 2s budget.
- Sanity test: query "after list_issues the result was [#4512, #4511...]", candidates `create_issue`, `get_issue #4512`,
  `fetch`. Scores: get_issue **0.999**, create_issue 0.041, fetch 0.0. Right order, wide margin.

Other catalogue models that fit the plan (for the "right model per step" story):
| Job | Model |
|---|---|
| zero-shot "is this tool read-only?" | `knowledgator/gliclass-instruct-large-v1.0`, `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` |
| extract args from prose (web pages) | `fastino/gliner2-base-v1`, `urchade/gliner_multi-v2.1` (GLiNER) |
| scrub PII before anything leaves | `superlinked/pii-redact` |
| similar past moments | `Qwen/Qwen3-Embedding-4B`, `BAAI/bge-m3` |
