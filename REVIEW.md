# Reviewer's guide

This page is for someone reviewing Back Brain with about an hour to spend. It says what the project is, what I want challenged, the decisions I made and what each one cost, what is missing, and which files to open first.

## What this is

Back Brain reads a person's own writing and proposes the positions they hold. Nothing becomes part of their canon until they approve it, with the source passage attached. Agents then answer only from that approved canon and cite it.

This repository is the core engine: schemas, the access policy, prompt templates, a command-line tool and tests. It holds no one's content. Each owner's canon lives in a separate private repository that this code operates on.

## Where it stands

- In use since September 2026 behind two products: Ask Engines of Change, which answers publicly from my published essays, and SipStir, where bartenders each curate a separate canon.
- Fewer than 100 users.
- Built by one person, working with AI coding agents under a test and review process. 289 automated tests pass offline on Python 3.11 and 3.12.

## What I want challenged

1. **Is the split between evidence and canon the right core, or is it ceremony?** Everything else rests on it. If a simpler design gets the same guarantee, I want to hear it.
2. **Where does one repository of plain files per owner break?** I chose it for the wall between owners and for auditability. The largest canon so far has about 470 source documents, 5,300 extracted claims and under 600 approved positions, so it is untested beyond that.
3. **What should be built first on top of this?** The parts that serve agents, set terms and take payment are not in this repository. Given the core, tell me which one you would build next and what you would not build at all.

## Five decisions and what each cost

**1. Evidence and canon are separate, and only a person promotes.**
Sources become immutable artifacts. A model extracts claims into a staging area. A claim reaches canon only when the curator approves it.
Cost: the curator is the bottleneck. The queue is capped at 30 and a `recommend` step suggests an action per item, but review time is the limit on growth.

**2. Every access check goes through one function.**
`authorize()` in `src/backbrain/auth.py` denies by default, and six written cases in `tests/test_authorize.py` are the specification.
Cost: the model is coarse. There are four roles and five actions, with no per-item permissions.

**3. One private repository per owner, in plain files.**
Records are JSON lines, the event log is append-only, and anything under `index/` can be rebuilt. An owner can read, move or delete their canon with ordinary tools.
Cost: no concurrent writers, no query engine, and a ceiling on size that I have not measured.

**4. Only the curator's own endorsed claims can be nominated.**
The extractor records who asserted each claim and with what stance. A passage where the author describes someone else's view never becomes the author's position.
Cost: this depends on the model getting attribution right. A wrong attribution is caught only at human review.

**5. The core never holds owner content.**
Prompts, schemas and code are public. Concepts, people, claims and excerpts stay in the owner's repository. Test fixtures are synthetic.
Cost: there is no rich demo canon in this repository, so the quickest way to see it work is the public Ask page.

## Known gaps

- **No server here.** The part that lets an AI assistant sign in and query a canon runs inside a private application. Extracting a generic version into the open is the next piece of work.
- **No terms or payment layer.** A creator cannot yet set conditions or a price for agent access.
- **One model vendor.** Calls go through a narrow `LLM` interface in `src/backbrain/llm.py`, but only an Anthropic implementation exists.
- **Retrieval is plain.** `connect` uses a lexical pre-filter and one model judgment over the shortlist. There are no embeddings.
- **Recent prompt changes are untested against a live model.** The templates now name each canon's own curator. The offline tests pass, and extraction quality on the new wording has not been measured.
- **Single-owner leftovers.** The fallback curator id is `andy` when a canon names none, and the README refers to dated amendments from a design record that is not in this repository.
- **No independent security review.**

## Read in this order

About 30 minutes:

1. `src/backbrain/auth.py` and `tests/test_authorize.py`. The whole access model, 145 lines plus its specification.
2. `schemas/claim.schema.json` and `schemas/canon.schema.json`. What the model may propose, and what a person has approved.
3. `prompts/extract_positions.md`. How authorship and stance are asked for.
4. `src/backbrain/nominations.py`. Eligibility, the review queue and promotion.
5. `src/backbrain/connect.py`. How canon is retrieved and how a revised position is shown.

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) has the data flow and trust boundaries on one page.

## Run it

About 10 minutes, with no network and no API key:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q

mkdir -p /tmp/demo-canon/source && cd /tmp/demo-canon
echo '{"owner": "demo-author", "curator": {"id": "author", "name": "Demo Author"}}' > brain.json
cat > source/2026-01-10-example.md <<'EOF'
---
title: Why the approval step matters
date: 2026-01-10
type: essay
published: true
---

A model can read everything I have written. That does not make it my voice.

I hold that an answer given in my name should come only from positions I have approved.
EOF
brain --repo . ingest source/ --published
```

That creates the immutable artifact and the first event. The next step, `brain extract`, calls a model and needs `BRAIN_API_KEY` or `ANTHROPIC_API_KEY`. After it, `nominations/nominations.md` holds the queue a curator would review.

To see the whole loop without setting anything up, try the public Ask page at https://www.andybea.ch/workshop/ask.
