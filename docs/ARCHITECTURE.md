# Architecture

One page on how Back Brain is put together. For what to challenge and where to start reading, see the [reviewer's guide](../REVIEW.md).

## The flow

```mermaid
flowchart TD
    S["Source writing<br/>Markdown with front matter"] -->|brain ingest| A["Artifacts<br/>immutable, hashed, with section and paragraph locators"]
    A -->|"brain extract (model call)"| C["Staged claims<br/>who asserted it, with what stance"]
    C -->|eligibility and reconciliation| Q["Nomination queue<br/>capped, one entry per distinct position"]
    Q -->|curator promotes, rejects or defers| K["Canon<br/>approved positions and decided relations"]
    K -->|"brain connect (lexical filter, then model judgment)"| R["Answer with source and evidence"]
    A -. evidence for .-> K
    A -. evidence for .-> R

    subgraph owner["One owner's private repository"]
        A
        C
        Q
        K
    end
```

Every step that reads or writes owner content calls `authorize()` first. Every step that changes state appends to `events/events.jsonl`.

## The pieces

| Piece | Where | What it is |
|---|---|---|
| Artifact | `artifacts/` | A source document, stored once and never edited. Carries a content hash, sensitivity and whether it may be published. |
| Claim | `staging/claims.jsonl` | A position the model extracted, with the passage it came from, who asserted it and their stance. Machine output, not yet trusted. |
| Nomination | `nominations/nominations.md` | A claim, or a cluster of matching claims, put in front of the curator. |
| Canon position | `canon/positions.jsonl` | A position the curator approved. Status is active, superseded or withdrawn. |
| Relation | `canon/relations.jsonl` | The curator's ruling on two positions: supersede, tension, duplicate or independent. |
| Event | `events/events.jsonl` | Append-only log of every ingest, extraction and decision. |
| Index | `index/` | Projections built from the above. Never authoritative, always rebuildable. |

Two dates are kept apart on every canon position. `valid_from` is when the evidence says the author held the view. `promoted_at` is when it was approved into the archive.

## Trust boundaries

**Between owners.** Each owner's canon is a separate repository. `authorize()` denies any request where the resource's owner and the session's owner differ, or where either is unresolved. A concept with the same name in two canons is two separate records.

**Between the model and the canon.** The model can extract and nominate. It cannot promote. Its output lands in staging and stays there until a person acts.

**Between the curator and everyone else.** Only the canon's own curator may promote, or one named admin acting on their behalf, with that recorded on the position.

**Between the archive and the public.** A public reader gets an artifact only when it is marked public and approved for publication.

## Access model

Four roles and five actions, all evaluated in `src/backbrain/auth.py`:

| Role | retrieve | extract | nominate | promote | publish |
|---|---|---|---|---|---|
| curator | yes | yes | yes | yes | yes |
| delegate | yes | no | yes | no | no |
| agent | yes | yes | yes | no | no |
| public | public, approved material only | no | no | no | no |

Anything not explicitly allowed is denied, including unknown roles, unknown actions and any error during evaluation.

## What is outside this repository

- **Owner repositories.** All content.
- **A review surface.** The core reads and writes the queue as files. A web desk for deciding nominations is a separate application that exchanges JSON with it through `export-queue` and `apply-decisions`.
- **A server for agents.** Sign-in, per-canon access keys and the protocol endpoint an AI assistant connects to. This exists in a private application today and is not yet extracted.
- **Terms and payment.** Not built.

## Model use

All calls go through the `LLM` interface in `src/backbrain/llm.py`. Prompts are templates in `prompts/`, filled in per canon, and each extraction records the hash of the prompt that produced it. Tests replace the model with a fake, so the suite runs offline.
