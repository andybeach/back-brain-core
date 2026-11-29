# back-brain-core

Core code for the Back Brain archive. Read `README.md` before changing behaviour.

## Hard rule
This repository never holds owner-derived content: no concept names learned from content, no people, no claims, no embeddings, no excerpts from any owner's material. Test fixtures must be synthetic. Owner data lives in separate per-owner repositories.

## Commands
- Tests: `pytest -q` (offline; `BRAIN_LIVE_TESTS=1` adds two real model calls: extract and recommend)
- Lint: `ruff check . && ruff format --check .` (run `ruff format .` to fix)
- CLI: `brain --repo <owner-repo> ingest|extract|commit-nominations|connect [--starters]|export-queue|apply-decisions --file <path|->|recommend|bind-curator --person <ent_id>|--create "Full Name" [--alias "Short" ...]|--clear`

## Conventions
- All authorization goes through `authorize()` in `src/backbrain/auth.py`. Never add checks elsewhere.
- The six policy specs in `tests/test_authorize.py` are the specification; change them only as a deliberate, reviewed policy change.
- `valid_from` is the evidence date; `promoted_at` is the archive event. Never conflate.
- Only `asserted_by.id ==` the partition's curator (`brain.json` `curator.id`; `andy` when none) `AND stance == "endorsed"` may enter the nomination queue. Inferred house patterns are a separate path (`nominations/patterns.md`) decided only by that curator.
- `type: starter` artifacts are classified, never mined for positions (`src/backbrain/starters.py`).
