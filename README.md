# back-brain-core

Core code for the Back Brain: a canon-managed personal archive with IP walls as a first-class property. This repository holds **schemas, the policy evaluator, prompt templates, the CLI, and tests**. It never holds owner-derived content: no concept names learned from content, no people, no claims, no embeddings. Each owner (a publication, a business, a client) has its own separate repository that this code operates on.

Reviewing this project? Start with the [reviewer's guide](REVIEW.md) and the one-page [architecture](docs/ARCHITECTURE.md).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # six policy specs + pipeline tests, no network
```

Model calls use the Anthropic SDK. Credentials come from `BRAIN_API_KEY` if set, otherwise the SDK's usual sources (`ANTHROPIC_API_KEY`, or an `ant auth login` profile). Use `BRAIN_API_KEY` in Claude Code cloud environments, which reserve `ANTHROPIC_API_KEY` and strip it from sessions. Optional: `BRAIN_MODEL` (default `claude-opus-5`), `BRAIN_EFFORT` (default `high`), `BRAIN_FALLBACKS=0` to disable server-side refusal fallbacks, `BRAIN_QUEUE_MAX` (default `30`) to bound the nomination queue, `BRAIN_PATTERN_MIN` (default `3`) for the fewest accepted specs that may support a house pattern.

## An owner repository

Create a directory (make it its own private git repo) with one file:

```json
// brain.json
{"owner": "engines-of-change"}
```

Optional keys:

```json
{
  "owner": "example-venue",
  "profile": "beverage",
  "curator": {"id": "bar-lead", "name": "Sam Rivera", "aliases": ["the bar lead", "bar lead"]},
  "default_sensitivity": "internal"
}
```

- `curator`: the partition's one curator. Only claims asserted by this id (or one of its aliases, which the extractor maps to the id) and endorsed are nominated; `--actor` defaults to it; only it may decide a house pattern. Without the key the curator is `andy`, exactly as before.
- `curator.name`: how prompts and output name the curator ("Sam Rivera holds that..."). Display only: `asserted_by` and authorization use the id. Without it the id is made readable (`bar-lead` reads as "Bar Lead", `andy` as "Andy").
- `curator.person`: the curator's own `person` entity, for display and exports only. Set it with `brain bind-curator --person <ent_id>`, or, since extraction rarely proposes the curator, `brain bind-curator --create "Full Name" [--alias "Short" ...]`, which writes the record (internal, not publishable) or accepts the matching pending proposal, and binds it. `--clear` removes it.
- `admin`: `{"id": "andy"}`, one person who may also promote on the curator's behalf (2026-11-25 amendment). Each such canon position keeps `promoted_by` and adds `promoted_as: "admin"` and `on_behalf_of`. Without the key, only the curator promotes.
- `default_sensitivity`: for artifacts whose front matter names none. Without it, venue types (`menu`, `spec-sheet`, `inventory`, `interview`) default to `internal` and everything else to `public`.

Then seed the vocabulary by hand in `concepts/concepts.jsonl`, one concept per line:

```json
{"id": "concept:example-term", "owner": "engines-of-change", "label": "Example term", "aliases": ["alias"], "description": "one line", "created_by": "curator"}
```

A partition whose profile carries `seed_concepts` and that has no `concepts/concepts.jsonl` yet starts with them on the first `brain extract` (the `beverage` profile has ten generic ones: balance, dilution, sweetener, citrus, ice, glassware, garnish, substitution, service, no and low alcohol). From then on they are yours: add or retire any by editing the file; they are never seeded again.

Layout after the commands run:

```
source/                      your Markdown inputs (front matter: title, date, type, published, batch)
artifacts/<id>.json|.md      immutable evidence with §¶ locators and content hash
staging/claims.jsonl         machine-extracted positions with asserted_by + stance
staging/concepts-proposed.jsonl
staging/starters.jsonl       classifications of starters (type: starter), never mined for positions
staging/entities-proposed.jsonl  entity and edge proposals from starters (needs a profile)
staging/entity-decisions.jsonl   curator decisions, written by a review surface outside core
staging/patterns-proposed.jsonl  house patterns inferred from accepted specs, with their decisions (a "no" stays here)
concepts/concepts.jsonl      curator-seeded vocabulary (extractor may only map or propose)
nominations/nominations.md   the queue you edit
nominations/conflicts.md     canon audit: proposed relations between canon positions, for you to decide
nominations/patterns.md      house patterns asked as questions (venue partitions)
staging/conflicts-queue.jsonl  model labels for canon pairs, including those waiting behind the cap
nominations/resolutions.jsonl  every promote/reject, including rejected wording
entities/entities.jsonl      approved entities; merged ones keep their id and point at the survivor
entities/edges.jsonl         approved typed relations between entities
entities/resolutions.jsonl   the outcome of every applied or refused entity decision
canon/positions.jsonl        promoted positions: valid_from (evidence) ≠ promoted_at (archive); status active | superseded | withdrawn; basis inferred for a confirmed pattern
canon/relations.jsonl        decided pairs: supersede | tension (with your qualifier) | duplicate | independent
events/events.jsonl          append-only log
index/                       rebuildable projections, never authoritative
```

## The commands

Run from inside the owner repository, or pass `--repo <dir>`.

```bash
brain ingest source/ --published        # Markdown → artifacts; exact duplicates rejected
brain extract                           # artifacts → staged claims → nominations.md (NOM-001, NOM-002, ...)
$EDITOR nominations/nominations.md      # tick [x] promote | reject | defer per nomination
brain commit-nominations                # decisions (nominations, conflicts, patterns, entities) → canon, resolutions, events
brain connect notes/2026-09-18-idea.md  # prior positions with source + delta, or "No material prior connection found."
brain connect --starters request.md     # starters to build from + your positions that apply, or "No suitable starting point found."
```

The curate desk adds three more, for deciding on the web instead of in `nominations.md` (see below):

```bash
brain export-queue                      # nominations.md → nominations/queue.json (no model call)
brain recommend                         # one suggested action per pending nomination → nominations/recommendations.json
brain apply-decisions --file d.json     # web decisions → canon, resolutions, events; `--file -` reads stdin
```

A source file with `type: starter` in its front matter is reference material, such as a template, a saved example or a catalog entry. It is not your argument. `brain extract` classifies it against the seed concepts instead of extracting positions from it, and only `connect --starters` returns it. See the 2026-10-03 amendment in the build brief.

### Entities (phase 1)

Name a profile in `brain.json` to turn on the entity layer: `{"owner": "...", "profile": "beverage"}`. A partition may name several, composed into one: `"profile": ["beverage", "people"]`. The `people` profile adds `person`, `organization` and `member_of` (with `role`, `valid_from`, `valid_to`), proposed once from each of the owner's own essays, notes and transcripts. A person record holds names and memberships only and is never public by default (2026-10-10 amendment). Profiles live in `profiles/` here and declare which kinds and relations exist; phase 1 activates `ingredient`, `product` and `producer`, and `is_a`, `instance_of` and `made_by`.

- `brain extract` reads each starter once for the things it names and writes proposals to `staging/entities-proposed.jsonl`, deduplicated by normalized alias. Likely duplicates and new names for an approved entity are flagged `review: individual`. Proposals are never claims and never concepts.
- A review surface outside core writes the curator's decisions to `staging/entity-decisions.jsonl`, one JSON object per line (`schemas/entity-decision.schema.json`):

  ```json
  {"id": "dec_0001", "decision": "accept", "targets": ["prop_…", "prop_…"], "curator": "andy", "decided_at": "2026-10-04T12:00:00+00:00"}
  {"id": "dec_0002", "decision": "merge", "target": "prop_…", "into": "ent_…", "curator": "andy", "decided_at": "2026-10-04T12:01:00+00:00"}
  {"id": "dec_0003", "decision": "edit", "target": "prop_…", "changes": {"label": "…", "aliases": [{"text": "…", "lang": "es"}]}, "curator": "andy", "decided_at": "2026-10-04T12:02:00+00:00"}
  ```

  Several targets make a batch; a flagged proposal is refused in a batch and needs its own decision.
- A source file may name an import batch in its front matter (`batch: some-import`, lowercase letters, digits and hyphens). The artifact keeps it, and `entities/queue.json` lists `batches` on every proposal whose evidence comes from such a file, so a review surface can accept or reject one import with one decision. Flagged proposals still need their own.
- `brain commit-nominations` applies decisions to `entities/` and records events. Nothing reaches the approved files without a decision. A merge sets `status: merged` and `merged_into`, so old ids keep resolving. `external_ids` stays empty.

### Venue partitions (venue canon, step one)

A venue's canon lives in its menu, its spec sheets and its bar lead's head, not in essays. Four more source types are ingested from Markdown (converting a photo, PDF or spreadsheet into that Markdown happens outside core). Set `type:` in the front matter:

| Type | Locators |
|---|---|
| `menu` | one section per menu section (`##` heading); one block per drink (a list item with its continuation lines, or a paragraph) |
| `spec-sheet` | one section per drink (heading = the drink); every non-blank line is a block (each ingredient, the method, the glass) |
| `inventory` | one block per line (one bottle per line) |
| `interview` | one section per question id; one block per turn, a turn starting at `Speaker:` or `**Speaker:**` |

`menu`, `spec-sheet` and `inventory` are never mined for positions. An `interview` is, under speaker attribution (below). With `"profile": "beverage"`:

- `brain extract` reads each `spec-sheet` once and proposes a `drink` and a `spec` per section, `has_spec` between them, `uses` with `{amount, unit}` to each ingredient or product, `uses_technique` and `served_in`, every one with its artifact and line as evidence. Amounts are read from the line itself where they parse. A `menu` proposes drinks (and `riff_of` where it says so); a drink no spec covers carries a `no_spec` flag. All of it lands in `staging/entities-proposed.jsonl` and is reviewed by batch through `staging/entity-decisions.jsonl`, like any entity. An edge `edit` may correct `attrs` (for `uses`, only `amount` and `unit`). Starters still propose only ingredients, products and producers. `inventory` is ingested and otherwise left alone in step one, and an interview never proposes drinks or specs.
- Once at least `BRAIN_PATTERN_MIN` specs are accepted, `brain extract` makes one model call over them (again only when the accepted set changes) and proposes **house patterns** to `nominations/patterns.md`:

  ```
  ## PATTERN-001
  Looks like: Every shaken drink is double strained.
  Supported by: Example Sour, Example Collins, Example Daisy (+1)
  Exceptions: Example Flip
  Since: 2026-07-15 (earliest supporting spec)
  Disposition:
  [ ] yes, that's a house rule
  [ ] yes, with a condition — Qualifier: ____
  [ ] no, that's a coincidence
  [ ] defer
  Canonical wording:
  Valid from:
  Notes:
  ```

  Patterns never enter `nominations.md` and nothing reaches canon until you decide. `brain commit-nominations` applies the box: `yes` writes a canon position with `basis: inferred`, the supporting specs as evidence, the exceptions kept beside it and the decision id; `yes, with a condition` also keeps your qualifier; `no` is recorded so it is never proposed again; `defer` keeps the question open. `valid_from` is the date of the earliest supporting spec unless you fill in `Valid from:`; `promoted_at` is when you decided. Only the partition's curator may decide (checked by `authorize()` as `promote`). Starters are never evidence for a pattern.

Each nomination block follows the build brief: `Candidate`, `Evidence` (one line per source, near-duplicate claims are reconciled into one nomination), `Related concepts`, three disposition boxes (six when there is a `Conflict check:`), `Canonical wording` (your wording, used verbatim), `Valid from` (overrides the evidence date), `Notes`.

`--role agent|delegate|curator` changes the principal; every command routes through the single `authorize()` in `src/backbrain/auth.py`. Agents and delegates cannot promote even by editing the file.

### Interviews and speaker attribution

An `interview`, or any prose source whose front matter says `speaker_attribution: required`, is read as "Name: words" turns (one block per turn, so every claim's locator points at a turn). Optional `speakers: Interviewer, Some Name` limits which labels start a turn; any other block is unlabeled. Code, not the model, decides who said each turn:

- A turn is the curator's only when its label equals `brain.json` `curator.id` or one of `curator.aliases`, ignoring case and spacing. Add the name the transcript uses to `curator.aliases`; a label that does not match is never the curator.
- The model is shown each turn tagged "(the curator)" or "(not the curator)" and proposes statements, stances, locators and quotes only. Each claim's `asserted_by` is then set from the turn its quote is in (recorded as `evidence.speaker`). Another speaker's claim keeps that speaker's label and is `reported` (or `uncertain`), so it never enters the nomination queue; an unlabeled block gives `unknown`; a claim whose quote cannot be placed in one speaker's turn is dropped with a warning.
- A source marked `required` with no recognizable turns is not sent to the model and stages no claims.

These claims carry `extractor.version` `extract-turns/0.1.0`. Interviews never propose drinks or specs. The rule is the 2026-10-21 amendment.

### Canon conflicts

When `brain extract` renders a nomination it compares it with the five nearest active canon positions. If the model proposes a relation, the block gets a `Conflict check:` line and three extra boxes: `promote, superseding canon_…`, `promote, in tension with canon_… — Qualifier: ____` (the qualifier is required and kept verbatim), and `add as evidence to canon_…`. Plain `promote` is unchanged. A supersede must run forward in time by `valid_from`; `commit-nominations` refuses one that would let an older position replace a newer one.

`brain connect` and `--starters` offer only active canon. When the strongest evidence belongs to a superseded position, `connect` adds `<curator name> later revised this: …` with the position that replaced it; a position in tension is shown with its pair and qualifier.

### Curate desk

Every time `nominations.md` is written (`extract`, `commit-nominations`), `nominations/queue.json` is written beside it with the same pending nominations: candidate, claim ids, the evidence-date `valid_from` a plain promote would use, concepts, evidence with the verbatim excerpt each claim rests on, any proposed canon conflict and the actions allowed. `brain export-queue` rewrites it from current state without a model call.

A web page outside core shows the queue and stores the curator's decisions; an hourly workflow in the owner repository pulls them and runs `brain apply-decisions --file <payload>`. The payload is `{"schema": 1, "canon": "...", "generated_at": "...", "decisions": [...]}`, each decision naming `decision_id`, `nomination`, `action` (`promote`, `promote-supersede`, `promote-tension`, `add-evidence`, `reject`, `defer`), `target` (the queue's conflict canon id, for the three conflict actions), `qualifier` (required for a tension), `wording`, `valid_from`, `notes`, `decided_by` and `decided_at`. For each decision:

- a nomination no longer pending is logged `stale`;
- an action the queue does not allow, a wrong target, a missing qualifier or a bad date is logged `refused`, as is any decision whose `decided_by` is not the partition's curator (checked by `authorize()` as `promote`);
- the rest are applied by `commit-nominations`' own code, as if the box had been ticked, so its evidence and `valid_from` rules hold; a refusal there is logged `refused` with its reason.

Each one becomes a line in `nominations/applied-decisions.jsonl`; a `decision_id` already there is skipped, so re-running a payload is harmless. If a payload has several decisions for one nomination, the latest `decided_at` wins. Boxes ticked by hand in `nominations.md` are left for `commit-nominations`. The command prints one summary line and exits 0 unless the payload or an entry was malformed (2 for an unreadable payload, 1 for a bad entry); refusals are not errors. A bad entry that has a `decision_id` is also logged `refused`, so it fails one run, not every run after it. `queue.json` is only rewritten when the pending nominations change, so an idle run leaves nothing to commit. `nominations.md` and `queue.json` are regenerated afterwards.

The payload may also carry `amendments`: the curator's own recipe edits, pre-approved (2026-10-15 amendment). Each names the drink (`key`, `name`, `origin`, `ref`), the whole `spec` to hold now, `edited_by` and `edited_at`. One whose `edited_by` is the partition's curator (through `authorize()`) and whose drink's record is still here is appended to `canon/recipe-edits.jsonl` with `valid_from` the edit's date and `promoted_at` now; the latest row per drink is its current spec, and artifacts are never rewritten. Drinks the app keeps itself (`extra`, `file`, `saved`) are refused, a record no longer here is stale, and each is logged in `applied-decisions.jsonl` with `subject: recipe_edit`.

`brain recommend` (needs `BRAIN_API_KEY`) makes one model call per batch of pending nominations and writes `nominations/recommendations.json`: an action, optional wording or qualifier, and a one-sentence reason per nomination. Suggestions that name a nomination outside the batch or an action the queue does not allow are dropped. It decides nothing.

### Running the canon audit

Canon promoted before conflict checking existed was never compared with itself. To audit it:

1. `brain --repo <owner-repo> extract --audit-canon` pairs active canon positions that share a concept or overlap lexically, asks the model to label them in batches, and writes `nominations/conflicts.md`: duplicates first, then supersedes, then tensions, each by confidence, at most `BRAIN_QUEUE_MAX` blocks. It never changes canon. It exits non-zero if a model call failed; those pairs are retried next run.
2. Review `nominations/conflicts.md`. Tick one box per block: supersede (newer replaces older), supersede reversed (older stands), tension (write the `Qualifier:`), duplicate (the newer's evidence merges into the older, which keeps its wording; the newer is withdrawn), not a conflict (never proposed again), or defer.
3. `brain --repo <owner-repo> commit-nominations` applies decided blocks, records them in `canon/relations.jsonl` and `events/events.jsonl`, and removes them from the file. Deferred and undecided blocks stay.
4. Repeat from step 1 until the audit reports `0 conflicts to review`. Reruns do not relabel pairs or duplicate open blocks; they top the file back up from the queue.

Only a curator can decide; agents and delegates are refused by `authorize()`.

## Phase-one evaluation

Four genuine recent notes plus one on a topic the corpus never covers. Pass only if at least three of the four produce connections you judge useful **and** the fifth returns no material connection. If it fails, stop and diagnose before adding any other source or owner.

To exercise the extractor against the real model on the steelman fixture: `BRAIN_LIVE_TESTS=1 .venv/bin/pytest tests/test_position_attribution.py`.

## License

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). The license covers this repository's code, schemas, prompt templates and documentation. It does not cover any owner's archive: those live in separate repositories under their owners' own terms.
