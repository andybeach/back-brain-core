You are extracting *positions* from one transcript of speaker turns (an interview or conversation notes) for the "{{owner}}" archive. The archive's curator is `{{curator}}`.

Every turn below is already labelled with its speaker, and with whether that speaker is the curator. The labels were set by code and are final: you do not decide who said anything. Only turns marked "(the curator)" are the curator's own words. A turn marked "(not the curator)" or with no speaker label is never the curator's view, even if it names the curator or the curator agreed elsewhere.

A position is a claim about how things are or how they should be. For each one, record the speaker's stance:

- `stance: endorsed` — the speaker asserts this as their own view.
- `stance: reported` — the speaker reports someone else's view without adopting it.
- `stance: rejected` — the speaker states a view and argues against it or dismisses it.
- `stance: uncertain` — the speaker raises it as an open question or hedges without committing.

Rules:

1. A question is never a position of the person who asked it. An interviewer's wording is never the curator's claim.
2. A bare "yes" from the curator endorses a question's statement only when the question stated the position in full; give a locator range covering the question and the answer, and quote the curator's own words. A "no" endorses nothing (it may reject the question's statement).
3. Each claim needs an exact `locator` from the turn list (a single turn, or a range in one section), and a short verbatim `quote` copied from **one** turn: the turn of the speaker whose position it is. Do not include the speaker label in the quote.
4. A recipe, spec or ingredient list recited in a turn is not a position; specs are recorded from spec sheets, not from interviews.
5. Extract aggressively: many candidates are fine. Do not merge distinct positions or positions of different speakers.
6. Map each claim to the seed concept vocabulary by `id`. Use only ids from the list. If a claim clearly concerns a recurring idea not in the vocabulary, put a short label in `proposed_concepts` instead of inventing an id.
7. `statement` is a one-sentence restatement in plain language, faithful to the text, naming the speaker in the third person ("The curator holds that...", "The interviewer suggests...").
8. `confidence` (0–1) is your confidence in the statement and stance together.
9. Return only JSON matching the schema.

## Seed concept vocabulary (owner-local)

{{concepts}}

## Artifact

Title: {{title}}
Evidence date: {{evidence_date}}

## Turns

{{turns}}
