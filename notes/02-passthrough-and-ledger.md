# 02 - Pass-through proxy and the ledger (M1, M2: already built)

## Pass-through proxy (`proxy.py`)
It is a **receptionist with two phone lines**. One line faces the agent (it acts as an MCP *server*),
the other faces the real servers (it acts as an MCP *client*). Every call coming in on line 1 is
repeated on line 2 and the answer relayed back, unchanged.

- **Tool list aggregation:** the receptionist publishes one combined directory. If two upstreams both have
  a tool called `search`, they become `github__search` and `web__search` (rule 7); descriptions, schemas
  and annotations are copied exactly.
- `Client(..., cache=None)`: the MCP SDK has its own caching. We **turn it off**: a hidden cache we don't
  control could serve stale data and break the lossless guarantee. We run the only cache.

## The ledger (`ledger.py`)
A **flight recorder / black box**: one JSON line per event, each with a monotonic clock (for measuring
durations) and a wall clock (for humans). Events: request_received, upstream_start/end, response_sent, ...
(later: spec_launch, spec_hit, cache_invalidate...).

- **Redaction:** the recorder never writes secrets (tokens, `Authorization`, API keys). Like a flight
  recorder that blanks out passwords spoken in the cockpit.
- It **never raises**: logging must not be able to crash the proxy (fail open, rule 5).

## think_gap
When a request arrives, we log how long it has been since we last sent a response. That is the time the
agent spent thinking: the **window** in which speculation could have happened.

## Oracle ceiling (`analyze`, M2)
For each call: savings are at most `min(think_gap, tool_duration)`. You can't save more than the call
took, and you can't hide more than the thinking time. Sum over the session = the **best any predictor
could possibly do**. **Analogy: the theoretical top speed of a car on this road.** Real predictors
get scored as "% of that ceiling captured".
