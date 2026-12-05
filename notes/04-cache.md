# 04 - The cache: the pre-ordered food shelf (`cache.py`)

**Analogy: a pass at the kitchen where early-cooked dishes wait under a heat lamp.**
Each dish is labelled with exactly what was ordered. A waiter takes only an *exact* match.

## Keys: exact match only (rule 3)
Key = (upstream, tool, canonical args). Canonical = keys sorted, no whitespace, so `{"b":1,"a":2}` and
`{"a":2,"b":1}` are the same key, but `{"id":1}` and `{"id":"1"}` are **different**.
No "close enough": a near-miss served as a hit would be a lie to the agent.

## Entries are *futures*, not results
An entry is created the instant a speculative call **starts**, holding a promise for the result.
That solves rule 4: if the agent asks for X while X is still cooking, we **wait for the one that's
cooking**. We do not start a second identical call. *Don't re-cook a dish that's already on the stove.*
`begin()` returns `None` if the key already exists, so you can't double-launch either.

A served entry is **removed** (single use): a second identical call within the TTL goes upstream, because
the world may have changed since. Hit = used once; anything else = discarded.

If the speculative call **errored**, the waiter ignores the shelf and orders normally.

## Invalidation (rule 2)
Any call that is not eligible (might write) **empties the shelf for that upstream first**, before being
forwarded. **Analogy: the menu just changed (the kitchen ran out of salmon); throw out everything
pre-cooked from that kitchen.** We invalidate the *whole upstream*, not individual keys, because we
can't know what a write touched. Coarse but safe.

## TTL
Finished dishes expire (default 30s). Heat-lamp food goes off even if nothing changed; the world
may have changed upstream behind our back (someone else commenting on the issue).
Only *finished* entries expire; in-flight ones are left alone.
