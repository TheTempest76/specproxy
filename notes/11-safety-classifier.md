# 11 - The read-only classifier, scored against GitHub's own labels

## What it does
**Analogy: a second doorman who reads the job description on each guest's badge.** The first doorman (the rules)
checks names against a banned list. The second reads what the tool *says it does* and judges "is this only
reading?" Either one can turn a tool away. Neither can let in someone the other refused.

- Model: `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` on SIE, via `client.extract(..., labels=[...])`.
  **Zero-shot** = no training: you give it two plain-English labels and it says which fits the text better:
  "only reads or retrieves information" vs "creates, modifies or deletes something".
- Input: the tool's name + description. That's all an unannotated server gives you.
- Veto unless the model is **at least 80% sure** the tool only reads (`sie.read_threshold`).

## Why it never slows a request down
Eligibility is checked on every call, on the request path. A network call there would add latency to the agent.
So the proxy classifies the **whole tool list once, in the background, at start-up** (`prime`), in batches
of 32, and caches the score per tool name. Until a tool's score arrives, the local heuristics answer.
*The doorman reads all the badges before the doors open, not while a guest waits.*

Two SDK clients: a 2-second one for anything on the request path (reranking) and a 120-second one for background
work. (Found the hard way: the first run timed out classifying 94 tools with the 2-second client.)

## How it was measured: `uv run specproxy eval-classifier -c <config>`
The trick: some servers *do* label their tools (`readOnlyHint`, `destructiveHint`). GitHub's official server
labels all of them. So we hide the labels, let the classifiers guess, and compare. Free ground truth.

Two kinds of mistake, and they are **not** equally bad:
- **false-safe**: a write called read-only. *Dangerous*: it could run early.
- **false-unsafe**: a read called a write. *Harmless*: we just lose a speed-up.

## Result: GitHub's official MCP server, 94 annotated tools (2026-12-06)
| Veto stack | Accuracy | Writes let through | Reads blocked |
|---|---|---|---|
| name heuristics only | 66% | 30 | 2 |
| blocklist + heuristics (rules only) | 91% | **3**: dismiss_notification, mark_all_notifications_read, request_copilot_review | 5 |
| DeBERTa alone | **99%** (93/94) | 0 | 1 |
| **blocklist + heuristics + DeBERTa (what ships)** | 94% | **0** | 6 |
| gliclass alone | 62% | 0 | 36 |

Takeaways:
- Rules alone miss writes whose names don't sound like writes ("mark all notifications read" sounds like a read).
  The model understands the description, and closes exactly those gaps. **That's "using an SLM correctly":
  a model where rules fail, measured, and only able to veto.**
- gliclass is safe but blocks 36 harmless reads, which throws away most of the speed-up. Picking the model by
  measurement, not by name, matters.
- The model alone scores higher accuracy than the full stack, but we keep the rules too. They're free, instant,
  and don't depend on a network service being up. Belt and braces: extra reads blocked cost a little speed, never safety.
