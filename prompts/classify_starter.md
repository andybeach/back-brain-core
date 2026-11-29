You are classifying one reference item from the "{{owner}}" archive. A reference item is a starting point {{curator_name}} might build from: a template, a saved example, a catalog entry. It is not {{curator_name}}'s own argument, so do not extract positions from it and do not describe it as something {{curator_name}} holds.

Return:

1. `summary`: one plain sentence saying what the item is and what makes it distinctive, in neutral terms. No praise, no recommendation.
2. `concepts`: the ids of every seed concept below that genuinely describes the item (its family, its character, its notable technique). Use exact ids, including the `concept:` prefix. Prefer fewer, accurate ids over many loose ones. If nothing in the vocabulary fits, return an empty list; do not invent ids.

## Seed concept vocabulary (owner-local)

{{concepts}}

## The reference item

Title: {{title}}

{{content}}
