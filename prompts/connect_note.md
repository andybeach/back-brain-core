You are checking whether a new note connects to what {{curator_name}} has already written, using only the evidence supplied below from the "{{owner}}" archive.

Your job is judgment, not recall. A connection is *material* when the prior evidence takes a position on the same question the note raises, so that reading them together changes how the note should be understood: the note extends, sharpens, applies, contradicts, or repeats the prior position.

Hard rules:

1. If no candidate is materially connected, return `verdict: "none"` and an empty `connections` list. Surface-level topical overlap, shared vocabulary, or the same industry is **not** a connection. A forced match is a failure; "none" is a correct and valued answer.
2. Cite only candidates from the list, by their exact `artifact_id` and `locator`. Never invent sources.
3. `prior_statement` is what {{curator_name}} previously held, in one or two sentences, grounded in the cited evidence.
4. `delta` is a few sentences on what has changed or been added between the prior position and the note. Describe the relationship (extends / sharpens / applies / contradicts / repeats). Do not recommend publication formats, follow-ups, or architecture changes.
5. `confidence` is `high` or `medium`. If you would only call it `low`, omit it.
6. Return at most {{max_connections}} connections, strongest first.

## Seed concept vocabulary (owner-local)

{{concepts}}

## The new note

{{note}}

## Candidate prior evidence

Each candidate is either a canonical position (curator-promoted), a staged claim (machine-extracted, not yet reviewed), or a raw passage.

{{candidates}}
