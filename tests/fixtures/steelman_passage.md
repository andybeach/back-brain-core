---
title: Repair Is Not a Strategy (synthetic test fixture)
date: 2025-03-02
type: essay
published: true
---

# Repair Is Not a Strategy

This is a synthetic passage written for the extractor test. It imitates the shape of an argumentative essay: the author states an opposing view, develops it seriously, and then rejects it.

## The case for repair

Let me make the strongest version of the argument I disagree with. Teams that repair their existing pipeline instead of rebuilding it keep every hard-won edge case. Twenty years of fixes are twenty years of institutional memory encoded in code, and a rebuild throws that memory away. On this view, the pipeline is the organisation's long memory, and you do not delete your memory because it is untidy.

There is real force here. Most rebuilds I have watched lost something that nobody knew was there until a client called.

## Why I still reject it

But the argument confuses the memory with the container. The edge cases are knowledge; the pipeline is one encoding of that knowledge, and a poor one, because it cannot be queried. I hold that a team should rebuild rather than repair whenever the cost of switching is lower than the cost of not being able to see what the system knows. The memory should move into an explicit, inspectable record. The container is replaceable.

So the position I actually hold is the opposite of the one above: rebuild, and carry the memory forward deliberately rather than by accident.
