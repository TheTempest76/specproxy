# 05 - Wiring it in, and the tests

## Order of operations inside `call_tool`
```
request arrives
  -> log it
  -> eligibility check on THIS (real) call
       not eligible -> invalidate that upstream's cache (log cache_invalidate) -> forward
       eligible & mode == on -> look on the shelf
              hit (or in flight) -> await it, log spec_hit, respond   <- never touches upstream
              nothing / errored  -> forward normally
  -> everything wrapped so any exception => forward normally  (rule 5, fail open)
```
**Analogy: before taking the order the waiter checks "is this a request that changes things?" If yes,
clear the heat lamp first. If it's a plain read, check the heat lamp.**

Invalidation happens in *every* mode (cheap, harmless); serving from the cache happens only in `on`.
`off` and `shadow` can never serve a cached result, tested explicitly.

## Nothing fills the cache yet
The thing that *launches* speculative calls (the speculator) arrives with the predictor in later
milestones. In tests, a tiny stand-in (`_speculate`) plays that role so the cache and proxy logic are
verified **before** any prediction logic exists. *Test the plumbing with water before connecting the gas.*

## Tests (`tests/test_eligibility_cache.py`, 18 new; the proxy ones spawn a real stdio subprocess)
- trusted + readOnly passes; untrusted, unannotated, destructive all rejected
- blocklist beats annotation *and* allowlist; scans descriptions
- classifier can veto, can't grant, error = no
- key canonicalisation; exact (no fuzzy) match; dedupe; per-upstream invalidation; TTL
- **write invalidates BEFORE forwarding**: speculated read -> `update_item` -> next read returns the
  *new* version (1), not the stale cached one (0)
- hit makes exactly 1 upstream call total; a hit is **single-use** (a repeat call goes upstream); in-flight spec is awaited, not duplicated;
  errored spec falls back; shadow mode never serves
