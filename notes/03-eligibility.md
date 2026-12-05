# 03 - Eligibility: who is allowed to run early? (`eligibility.py`)

**Analogy: a nightclub door.** The default answer is "no". You get in only with a valid reason, and a
banned list overrides even a valid ticket.

## The checks, in order (any "no" ends it)
1. **Blocklist (name AND description).** Words like create, update, delete, merge, push, send, comment,
   close. Overrides everything, even the allowlist. *The banned-person list beats the VIP pass.*
2. **A positive reason.** Either:
   - the tool is on the **allowlist** (you personally vouched for it), or
   - its upstream is marked **`trusted`** *and* the tool says `readOnlyHint: true` and is not `destructiveHint`.
   An untrusted server saying "I'm read-only" counts for nothing: **annotations are hints, and the MCP
   spec says not to trust them from servers you haven't vetted.** *A stranger saying "I'm on the list" is not on the list.*
3. **Classifier veto (the SIE seam).** An optional function that can say "actually no" but can **never
   upgrade** a "no" into a "yes". It fails closed: if it crashes, answer is no. SIE isn't wired yet; the hook is
   just a function slot.

Returns a `Verdict(ok, reason)`; the `reason` string is what the dashboard shows as
"NOT SPECULATED: ..." in the demo.

## Gotcha found while testing
The blocklist also scans **descriptions**. A harmless `get_item` whose description says "including its
update counter" got blocked by the word "update". This is the safe direction to be wrong in (we lose a
little speedup, never safety), but it means the default blocklist is blunt. Mitigations when it bites:
trim the pattern list in config. Do **not** weaken the rule in code. (See 06-decisions.)

Matching is case-insensitive and anchored at the *start of a word*, so `add_` matches `add_labels` but
`pad_x` isn't hit by `add`.
