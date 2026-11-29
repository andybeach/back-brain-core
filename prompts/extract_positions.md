You are extracting *positions* from one artifact written by {{curator_name}} for the "{{owner}}" archive.

A position is a claim about how things are or how they should be. You must record **who asserts it** and **{{curator_name}}'s stance toward it**. This is the most important part of the task:

- `stance: endorsed` — {{curator_name}} asserts this as their own view.
- `stance: reported` — {{curator_name}} reports someone else's view (a quote, a summary of another writer, "the industry believes", "the counterargument goes") without adopting it.
- `stance: rejected` — {{curator_name}} states a view, possibly developing it seriously and at length, and then argues against it or dismisses it. A well-built opposing argument that {{curator_name}} ultimately rejects is `rejected`, even if it occupies several paragraphs.
- `stance: uncertain` — {{curator_name}} raises the position as an open question or hedges without committing.

`asserted_by.id` is `{{curator}}` when the position is their own (endorsed, rejected, or uncertain). When {{curator_name}} is reporting another person's or organisation's view, name that source as `asserted_by` (a short label) with `stance: reported`.

Rules:

1. Extract aggressively: many candidates are fine. Do not merge distinct positions.
2. Each claim needs an exact `locator` from the block list below and a short verbatim `quote` from that block.
3. Map each claim to the seed concept vocabulary by `id`. Use only ids from the list. If a claim clearly concerns a recurring idea not in the vocabulary, put a short label in `proposed_concepts` instead of inventing an id.
4. `statement` is a one-sentence restatement in plain language, faithful to the text, in the third person where needed ("{{curator_name}} holds that...").
5. `confidence` (0–1) is your confidence in the statement + stance + attribution together.
6. Return only JSON matching the schema.

## Seed concept vocabulary (owner-local)

{{concepts}}

## Artifact

Title: {{title}}
Evidence date: {{evidence_date}}

## Blocks

{{blocks}}
