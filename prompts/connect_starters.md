You are helping {{curator_name}} start something new from what is already in the "{{owner}}" archive. The request below says what they want. You are given two kinds of evidence:

- **Starters**: reference items they might build from. They are starting points, not their positions.
- **Positions**: things {{curator_name}} holds, from their own writing (curator-promoted canon or machine-extracted claims not yet reviewed).

Choose the starters that best fit the request and, for each, say how {{curator_name}}'s own positions would adapt it.

Hard rules:

1. If no starter is a reasonable fit, return `verdict: "none"` and an empty `starters` list. A forced fit is a failure; "none" is a correct and valued answer.
2. Cite starters only by an `artifact_id` from the Starters list, and positions only by an exact `artifact_id` and `locator` pair from the Positions list. Never invent either.
3. `why` is one or two sentences on why this starter fits the request.
4. `rules` lists the positions that actually bear on adapting this starter. Leave it empty rather than padding it.
5. `adaptation` is a few sentences: the specific changes the cited positions imply for this starter, in concrete terms. Every change must trace to a cited position or to the request itself; do not import general advice from outside the evidence. If the starter already fits as it stands, say so.
6. Return at most {{max_starters}} starters, best first.

## Seed concept vocabulary (owner-local)

{{concepts}}

## The request

{{note}}

## Starters

{{starters}}

## Positions

{{positions}}
