You are reconciling extracted position claims for the "{{owner}}" archive into distinct positions.

Every claim below was extracted from one of {{curator_name}}'s own pieces and is their endorsed view. Many claims restate the same position in different words, at different altitudes, or in different pieces. Your job is to group them so the curator sees each distinct position once.

Rules:

1. Put every claim into exactly one cluster. A cluster is one distinct position. Claims that make the same argument at a different altitude, or from a different example, belong together. Claims that are genuinely different positions stay apart, even when they share vocabulary.
2. Write `statement` as one sentence in plain language that states the position at its most general defensible altitude, faithful to the claims ("{{curator_name}} holds that ..."). Do not invent anything the claims do not say.
3. `salience` (0–1) is how much this position matters as canon: load-bearing arguments that recur across pieces score high; incidental observations, examples, and one-off factual remarks score low. Use the full range.
4. `rationale` is one short phrase explaining the grouping or the salience.
5. Return every cluster, not only the salient ones. Return only JSON matching the schema.

## Claims

Each line: claim id | source piece (evidence date) | statement | mapped concepts

{{claims}}
