# 01 - The big picture

## The problem: dead time
An AI agent works in a loop: **think -> call a tool -> wait -> think -> call a tool -> wait...**
While the tool runs, the model is idle. While the model thinks, the tool is idle. Neither overlaps.

**Analogy: a restaurant with one waiter and a slow kitchen.** You finish your starter, *then* decide on
the main, *then* the waiter walks to the kitchen, *then* you wait 15 minutes. If the waiter had guessed
"they'll want the steak" while you were still reading the menu, the steak could already be cooking.

## The idea: speculative execution
Your CPU does this constantly (branch prediction). SpecProxy does it for tool calls:
while the model is thinking about its next move, we **guess** the next tool call and **run it early**.
- Guess right (a **hit**): the answer is already there. Instant.
- Guess wrong (a **miss**): throw the result away. Cost: a wasted call. The agent never knows.

## Where it sits
```
Agent (Claude Code etc.)  <-- MCP -->  SpecProxy  <-- MCP -->  real servers (GitHub, fetch, search)
```
**Analogy: a maître d' standing between diners and the kitchen.** Diners think they talk to the kitchen.
Everything is passed along unchanged, but the maître d' watches the pattern and pre-orders.
The agent needs only a one-line config change; it can't tell the proxy is there.

## The one rule that matters: lossless
The agent must **never see a result it wouldn't have gotten on its own**, and **nothing with side
effects may ever run early**.

**Analogy: pre-ordering food is fine; pre-ordering a *wedding* is not.** Reading things (look up an
issue) is like pre-cooking a steak: if unwanted, bin it. Writing things (create an issue, delete a
file, send a message) cannot be un-done. So the proxy is **deny by default**: a call runs early only
if it proves it is a harmless read.

## Why a proxy and not a plugin
It works with *any* MCP agent (Claude Code, Cursor, Antigravity...). Limit: it only sees MCP tools, not
the agent's built-ins (Read, Grep, Bash). Those are fast anyway; the slow ones (GitHub, web) are MCP.

## What the proxy can see
Not the prompt or reasoning; only the **sequence of calls and results**. That is enough: a `list_issues`
result contains issue numbers, so `get_issue` on them is the likely next step. Like a waiter who can't
read your mind but sees you've just been handed the dessert menu.
