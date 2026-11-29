"""``brain extract``: stage position claims from artifacts.

For every artifact not yet processed by the current extractor version, ask the
model for candidate positions with attribution and stance, validate locators
against the artifact's real blocks, keep concept ids inside the seed
vocabulary, route unknown concepts to ``concepts-proposed.jsonl``, and append
claims to ``staging/claims.jsonl``. Starters (``type: starter``) are never mined
for positions; they are classified against the vocabulary instead and recorded
in ``staging/starters.jsonl``. When the owner repository names a profile, each
starter is also read once for the things it names (``entities.py``), which are
deduplicated into ``staging/entities-proposed.jsonl`` for the curator. Venue
records (``menu``, ``spec-sheet``, ``inventory``) are never mined for positions
either: menus and spec sheets propose drinks and specs into the same file
(``specs.py``), and once enough specs are accepted one model call proposes house
patterns (``patterns.py``). Interviews, and prose marked ``speaker_attribution:
required``, are mined turn by turn, and code, not the model, sets who asserted
each claim from the turn it comes from (``turns.py``, 2026-10-21 amendment).
When the profile includes ``people``, each of the owner's own artifacts is read once more for the people and
organizations it names (``people.py``), into the same proposals file, and the
claims staged from it are linked to the ones they are about (``about``). A
failed call is recorded and skipped rather than aborting the run. Finally
reconcile and regenerate the nomination queue, checking each queued nomination
against the nearest active canon (``conflicts.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import (
    CLASSIFIER_VERSION,
    ENTITY_PROPOSER_VERSION,
    EXTRACTOR_VERSION,
    PEOPLE_PROPOSER_VERSION,
    SPEC_PROPOSER_VERSION,
    TURN_EXTRACTOR_VERSION,
)
from .auth import Context, Principal, Resource, authorize
from .blocks import Block, artifact_blocks, find_block, format_blocks, normalize_locator, requires_speaker_attribution
from .entities import ProposalBook, propose_from_starter
from .ids import concept_id, new_id, now_iso
from .llm import LLM, LLMError
from .nominations import write_nominations
from .people import OPEN_CLAIM_STATUSES, is_people_source, propose_people
from .profiles import Profile, load_profiles
from .prompts import format_concepts, prompt_hash, render
from .specs import flag_drinks_without_spec, is_spec_source, propose_from_venue
from .starters import classify_starter
from .store import (
    DEFAULT_CURATOR,
    DEFAULT_CURATOR_ALIASES,
    OwnerRepo,
    append_jsonl,
    is_starter,
    is_venue_record,
    read_jsonl,
    write_jsonl,
)
from .turns import CURATOR, attribute_claims, format_turns, parse_turns

SYSTEM = "You extract attributed positions from documents and return only JSON that matches the provided schema."

STANCES = {"endorsed", "reported", "rejected", "uncertain"}

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "statement",
                    "asserted_by",
                    "stance",
                    "locator",
                    "quote",
                    "concepts",
                    "proposed_concepts",
                    "confidence",
                ],
                "properties": {
                    "statement": {"type": "string"},
                    "asserted_by": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "type"],
                        "properties": {
                            "id": {"type": "string"},
                            "type": {"enum": ["person", "organization", "source", "unknown"]},
                        },
                    },
                    "stance": {"enum": ["endorsed", "reported", "rejected", "uncertain"]},
                    "locator": {"type": "string"},
                    "quote": {"type": "string"},
                    "concepts": {"type": "array", "items": {"type": "string"}},
                    "proposed_concepts": {"type": "array", "items": {"type": "string"}},
                    "confidence": {"type": "number"},
                },
            },
        }
    },
}

# Speaker-attributed artifacts: the same claim shape without ``asserted_by``, which code sets from the turn.
TURN_EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    k for k in EXTRACTION_SCHEMA["properties"]["claims"]["items"]["required"] if k != "asserted_by"
                ],
                "properties": {
                    k: v
                    for k, v in EXTRACTION_SCHEMA["properties"]["claims"]["items"]["properties"].items()
                    if k != "asserted_by"
                },
            },
        }
    },
}


@dataclass
class ExtractResult:
    processed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    classified: list[str] = field(default_factory=list)
    entity_sources: list[str] = field(default_factory=list)
    venue_sources: list[str] = field(default_factory=list)  # menus and spec sheets read for drinks and specs
    people_sources: list[str] = field(default_factory=list)  # owner artifacts read for people and organizations
    about_links: int = 0  # claim -> entity links written by the people reading this run
    entity_proposals: int = 0  # new proposals this run, entities and edges
    entities_flagged: int = 0
    claims_added: int = 0
    proposed_added: int = 0
    nominations: int = 0
    concepts_seeded: int = 0
    patterns_proposed: int = 0
    warnings: list[str] = field(default_factory=list)


def _normalize_asserter(
    asserted_by: dict[str, Any], curator: str = DEFAULT_CURATOR, aliases: tuple[str, ...] = DEFAULT_CURATOR_ALIASES
) -> dict[str, str]:
    """The partition's curator under any of their names becomes ``curator``; anyone else keeps their label."""
    ident = str(asserted_by.get("id", "")).strip()
    if ident.lower() in {curator.lower(), *(a.lower() for a in aliases)}:
        return {"id": curator, "type": "person"}
    return {"id": ident or "unknown", "type": asserted_by.get("type") or "unknown"}


def _repair_locator(blocks: list[Block], locator: str, quote: str) -> str | None:
    if find_block(blocks, locator) is not None:
        return normalize_locator(locator)
    needle = " ".join(quote.split())[:80].lower()
    if len(needle) < 20:
        return None
    for b in blocks:
        if needle in " ".join(b.text.split()).lower():
            return b.locator
    return None


def validate_claims(
    raw: dict[str, Any],
    *,
    blocks: list[Block],
    artifact: dict[str, Any],
    owner: str,
    known_concepts: set[str],
    model_name: str,
    warnings: list[str],
    curator: str = DEFAULT_CURATOR,
    curator_aliases: tuple[str, ...] = DEFAULT_CURATOR_ALIASES,
    extractor_version: str = EXTRACTOR_VERSION,
    prompt_name: str = "extract_positions",
) -> tuple[list[dict[str, Any]], list[str]]:
    claims: list[dict[str, Any]] = []
    proposed: list[str] = []
    for item in raw.get("claims", []):
        statement = str(item.get("statement", "")).strip()
        stance = str(item.get("stance", "")).strip().lower()
        if not statement or stance not in STANCES:
            warnings.append(f"{artifact['id']}: dropped malformed claim {statement[:60]!r}")
            continue
        locator = _repair_locator(blocks, str(item.get("locator", "")), str(item.get("quote", "")))
        if locator is None:
            warnings.append(f"{artifact['id']}: dropped claim with unresolvable locator {item.get('locator')!r}")
            continue
        concepts = []
        mine: list[str] = []  # this claim's own proposals; the run-level list is only for the proposals file
        for cid in item.get("concepts") or []:
            if cid in known_concepts:
                concepts.append(cid)
            else:
                mine.append(str(cid).removeprefix("concept:").replace("-", " ").strip())
        for label in item.get("proposed_concepts") or []:
            if str(label).strip():
                mine.append(str(label).strip())
        proposed.extend(mine)
        confidence = float(item.get("confidence", 0))
        claims.append(
            {
                "id": new_id("claim"),
                "owner": owner,
                "type": "position",
                "statement": statement,
                "asserted_by": _normalize_asserter(item.get("asserted_by") or {}, curator, curator_aliases),
                "stance": stance,
                "evidence": {
                    "artifact_id": artifact["id"],
                    "locator": locator,
                    "quote": str(item.get("quote", "")).strip(),
                },
                "concepts": sorted(set(concepts)),
                "proposed_concepts": sorted({p for p in mine if p}),
                "confidence": max(0.0, min(1.0, confidence)),
                "extractor": {
                    "version": extractor_version,
                    "prompt_hash": prompt_hash(prompt_name),
                    "model": model_name,
                },
                "status": "staged",
                "extracted_at": now_iso(),
            }
        )
    return claims, proposed


def seed_profile_concepts(repo: OwnerRepo, profile: Profile, actor: str) -> int:
    """A new partition (no ``concepts.jsonl`` yet) starts with its profile's generic seed vocabulary (VC-10).

    The concepts are curator-approved from then on: the curator may add or retire
    any, and they are never re-seeded once the file exists.
    """
    if repo.concepts_path.exists() or not profile.seed_concepts:
        return 0
    rows = [
        {
            "id": concept_id(seed["label"]),
            "owner": repo.owner,
            "label": seed["label"],
            "aliases": list(seed["aliases"]),
            "description": seed["description"],
            "created_by": "curator",
        }
        for seed in profile.seed_concepts
    ]
    write_jsonl(repo.concepts_path, rows)
    repo.record_event("seed", actor, profile=profile.id, concepts=[r["id"] for r in rows])
    return len(rows)


def extract_all(
    repo: OwnerRepo, llm: LLM, *, principal: Principal, artifact_ids: list[str] | None = None, force: bool = False
) -> ExtractResult:
    result = ExtractResult()
    repo.ensure_layout()
    profile = load_profiles(repo.profile) if repo.profile else None
    if profile is not None:
        result.concepts_seeded = seed_profile_concepts(repo, profile, principal.id)
    concepts = repo.concepts()
    known = {c["id"] for c in concepts}
    concept_text = format_concepts(concepts)
    already = {(c["evidence"]["artifact_id"], c["extractor"]["version"]) for c in repo.claims()}
    # Interviews used to be left alone; their turn extraction is recorded by event, as it may stage no claims.
    already |= {
        (e.get("artifact_id"), e.get("extractor"))
        for e in read_jsonl(repo.events_path)
        if e.get("event_type") == "extract" and e.get("extractor") == TURN_EXTRACTOR_VERSION
    }
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    already_classified = {(s["artifact_id"], s["classifier"]["version"]) for s in repo.starters()}
    proposed_existing = {p["label"].lower(): p for p in repo.proposed_concepts()}
    # Entity proposals need a profile; a repository without one has no entity layer.
    book = ProposalBook(repo, profile, principal) if profile is not None else None
    propose_events = [e for e in read_jsonl(repo.events_path) if e.get("event_type") == "propose"]
    already_proposed = {e.get("artifact_id") for e in propose_events if e.get("proposer") == ENTITY_PROPOSER_VERSION}
    already_specced = {e.get("artifact_id") for e in propose_events if e.get("proposer") == SPEC_PROPOSER_VERSION}
    already_peopled = {e.get("artifact_id") for e in propose_events if e.get("proposer") == PEOPLE_PROPOSER_VERSION}

    extract_failed: set[str] = set()  # their people reading waits, so their claims can be linked

    def note_proposals(labels: list[str], artifact_id: str) -> None:
        for label in labels:
            key = label.lower()
            if key in proposed_existing:
                proposed_existing[key]["count"] += 1
            else:
                proposed_existing[key] = {
                    "label": label,
                    "owner": repo.owner,
                    "first_seen_artifact": artifact_id,
                    "count": 1,
                    "proposed_at": now_iso(),
                }
                result.proposed_added += 1
        write_jsonl(repo.proposed_concepts_path, sorted(proposed_existing.values(), key=lambda p: -p["count"]))

    for artifact in repo.iter_artifacts():
        if artifact_ids and artifact["id"] not in artifact_ids:
            continue
        starter = is_starter(artifact)
        classify_due = force or (artifact["id"], CLASSIFIER_VERSION) not in already_classified
        propose_due = book is not None and (force or artifact["id"] not in already_proposed)
        # Venue records are never mined for positions; only menus and spec sheets are read, for drinks and specs.
        # Interviews (and prose marked speaker_attribution: required) are mined turn by turn instead.
        turns_due = requires_speaker_attribution(artifact) and not starter
        venue = is_venue_record(artifact) and not turns_due
        version = TURN_EXTRACTOR_VERSION if turns_due else EXTRACTOR_VERSION
        spec_due = venue and book is not None and is_spec_source(artifact)
        spec_due = spec_due and (force or artifact["id"] not in already_specced)
        if venue and is_spec_source(artifact) and book is None:
            result.warnings.append(f"{artifact['id']}: a {artifact['type']} needs a profile in brain.json; not read")
        done = not (classify_due or propose_due) if starter else ((artifact["id"], version) in already)
        if (not force and done and not venue) or (venue and not spec_due):
            result.skipped.append(artifact["id"])
            continue
        resource = Resource(
            owner=artifact["owner"],
            sensitivity=artifact["sensitivity"],
            policies=tuple(artifact.get("policies") or []),
            publication_permission=artifact.get("publication_permission", False),
        )
        auth = authorize(principal, "extract", resource, context)
        if not auth.allowed:
            result.denied.append(f"{artifact['id']}: {auth.reason}")
            continue

        if venue:
            assert book is not None
            before = (book.added, book.flagged)
            try:
                n_entities, n_edges = propose_from_venue(book, llm, artifact, warnings=result.warnings)
            except LLMError as exc:
                result.failed.append(f"{artifact['id']}: spec proposal: {exc}")
            else:
                book.save()
                repo.record_event(
                    "propose",
                    principal.id,
                    artifact_id=artifact["id"],
                    entities=n_entities,
                    edges=n_edges,
                    proposer=SPEC_PROPOSER_VERSION,
                    model=llm.model_name,
                )
                result.venue_sources.append(artifact["id"])
                result.entity_proposals += book.added - before[0]
                result.entities_flagged += book.flagged - before[1]
            continue

        if starter:
            # A starter is reference material, not the owner's argument: classify it, never mine it.
            if classify_due:
                try:
                    record = classify_starter(repo, llm, artifact, concepts=concepts)
                except LLMError as exc:
                    result.failed.append(f"{artifact['id']}: {exc}")
                else:
                    repo.record_event(
                        "classify",
                        principal.id,
                        artifact_id=artifact["id"],
                        concepts=record["concepts"],
                        classifier=CLASSIFIER_VERSION,
                        model=llm.model_name,
                    )
                    result.classified.append(artifact["id"])
            if propose_due:
                # The things a catalog entry names are proposals for the curator, never claims.
                assert book is not None
                before = (book.added, book.flagged)
                try:
                    n_entities, n_edges = propose_from_starter(book, llm, artifact, warnings=result.warnings)
                except LLMError as exc:
                    result.failed.append(f"{artifact['id']}: entity proposal: {exc}")
                else:
                    book.save()
                    repo.record_event(
                        "propose",
                        principal.id,
                        artifact_id=artifact["id"],
                        entities=n_entities,
                        edges=n_edges,
                        proposer=ENTITY_PROPOSER_VERSION,
                        model=llm.model_name,
                    )
                    result.entity_sources.append(artifact["id"])
                    result.entity_proposals += book.added - before[0]
                    result.entities_flagged += book.flagged - before[1]
            continue

        content = repo.read_artifact_content(artifact["id"])
        blocks = artifact_blocks(content, artifact)
        if turns_due:
            proposed = _extract_turns(
                repo, llm, artifact, blocks, principal=principal, result=result, known=known, concepts=concept_text
            )
            if proposed is None:
                extract_failed.add(artifact["id"])
            else:
                note_proposals(proposed, artifact["id"])
            continue
        prompt = render(
            "extract_positions",
            owner=repo.owner,
            curator=repo.curator,
            curator_name=repo.curator_name,
            concepts=concept_text,
            title=artifact["title"],
            evidence_date=artifact["evidence_date"],
            blocks=format_blocks(blocks),
        )
        try:
            raw = llm.complete_json(system=SYSTEM, user=prompt, schema=EXTRACTION_SCHEMA)
        except LLMError as exc:
            # One bad call must not lose the run: record it and move on. The artifact
            # has no claims, so the next ``brain extract`` retries it automatically.
            result.failed.append(f"{artifact['id']}: {exc}")
            extract_failed.add(artifact["id"])
            continue
        claims, proposed = validate_claims(
            raw,
            blocks=blocks,
            artifact=artifact,
            owner=repo.owner,
            known_concepts=known,
            model_name=llm.model_name,
            warnings=result.warnings,
            curator=repo.curator,
            curator_aliases=repo.curator_aliases,
        )
        append_jsonl(repo.claims_path, claims)
        note_proposals(proposed, artifact["id"])
        repo.record_event(
            "extract",
            principal.id,
            artifact_id=artifact["id"],
            claims=len(claims),
            extractor=EXTRACTOR_VERSION,
            model=llm.model_name,
        )
        result.processed.append(artifact["id"])
        result.claims_added += len(claims)

    if book is not None and profile is not None and profile.allows_kind("person"):
        _propose_people_pass(
            repo,
            llm,
            book,
            principal,
            context,
            result,
            artifact_ids=artifact_ids,
            force=force,
            done=already_peopled | extract_failed,
        )

    if book is not None and result.venue_sources:
        flag_drinks_without_spec(book)
        book.save()
    if profile is not None and profile.allows_kind("spec"):
        from .patterns import propose_patterns

        result.patterns_proposed = propose_patterns(
            repo, llm, principal=principal, force=force, warnings=result.warnings, failed=result.failed
        )

    # The nomination-time canon conflict check runs here too; a failed batch is retried next run.
    result.nominations = write_nominations(
        repo, llm, warnings=result.warnings, failed=result.failed, principal=principal
    )
    return result


def _extract_turns(
    repo: OwnerRepo,
    llm: LLM,
    artifact: dict[str, Any],
    blocks: list[Block],
    *,
    principal: Principal,
    result: ExtractResult,
    known: set[str],
    concepts: str,
) -> list[str] | None:
    """Mine a speaker-attributed artifact (2026-10-21 amendment); None when the model call failed.

    Code reads each turn's speaker and matches it to the curator; the model only
    proposes statements, stances and locators, and every claim's ``asserted_by`` is
    set afterwards from the turn its quote is in. With no labeled turn there is no
    call and no claim.
    """
    turns = parse_turns(
        blocks, curator=repo.curator, aliases=repo.curator_aliases, speakers=artifact.get("speakers") or None
    )
    labeled = [t for t in turns if t.speaker]
    claims: list[dict[str, Any]] = []
    proposed: list[str] = []
    if not labeled:
        result.warnings.append(
            f"{artifact['id']}: needs speaker attribution but has no 'Name:' turns; no claims staged"
        )
    else:
        if not any(t.role == CURATOR for t in labeled):
            result.warnings.append(
                f"{artifact['id']}: no speaker matches the curator {repo.curator!r} or its aliases; "
                "no claim can be the curator's"
            )
        prompt = render(
            "extract_turns",
            owner=repo.owner,
            curator=repo.curator,
            concepts=concepts,
            title=artifact["title"],
            evidence_date=artifact["evidence_date"],
            turns=format_turns(turns),
        )
        try:
            raw = llm.complete_json(system=SYSTEM, user=prompt, schema=TURN_EXTRACTION_SCHEMA)
        except LLMError as exc:
            result.failed.append(f"{artifact['id']}: {exc}")
            return None
        for item in raw.get("claims", []):
            item["asserted_by"] = {"id": "unknown", "type": "unknown"}  # never the model's; set from the turn
        validated, _ = validate_claims(
            raw,
            blocks=blocks,
            artifact=artifact,
            owner=repo.owner,
            known_concepts=known,
            model_name=llm.model_name,
            warnings=result.warnings,
            curator=repo.curator,
            curator_aliases=(),
            extractor_version=TURN_EXTRACTOR_VERSION,
            prompt_name="extract_turns",
        )
        claims = attribute_claims(
            validated, turns, curator=repo.curator, warnings=result.warnings, artifact_id=artifact["id"]
        )
        for c in claims:
            proposed.extend(c["proposed_concepts"])
    append_jsonl(repo.claims_path, claims)
    repo.record_event(
        "extract",
        principal.id,
        artifact_id=artifact["id"],
        claims=len(claims),
        speaker_turns=len(labeled),
        curator_turns=sum(t.role == CURATOR for t in labeled),
        extractor=TURN_EXTRACTOR_VERSION,
        model=llm.model_name,
    )
    result.processed.append(artifact["id"])
    result.claims_added += len(claims)
    return proposed


def _propose_people_pass(
    repo: OwnerRepo,
    llm: LLM,
    book: ProposalBook,
    principal: Principal,
    context: Context,
    result: ExtractResult,
    *,
    artifact_ids: list[str] | None,
    force: bool,
    done: set[Any],
) -> None:
    """Read each of the owner's own artifacts once for the people and organizations it names (``people.py``).

    The same reading links the artifact's open claims to the people and organizations they are about.
    """
    claims = repo.claims()
    for artifact in repo.iter_artifacts():
        if artifact_ids and artifact["id"] not in artifact_ids:
            continue
        if not is_people_source(artifact, book.profile) or (not force and artifact["id"] in done):
            continue
        resource = Resource(
            owner=artifact["owner"],
            sensitivity=artifact["sensitivity"],
            policies=tuple(artifact.get("policies") or []),
            publication_permission=artifact.get("publication_permission", False),
        )
        auth = authorize(principal, "extract", resource, context)
        if not auth.allowed:
            result.denied.append(f"{artifact['id']}: people: {auth.reason}")
            continue
        before = (book.added, book.flagged)
        mine = [
            c
            for c in claims
            if c["evidence"]["artifact_id"] == artifact["id"] and c.get("status") in OPEN_CLAIM_STATUSES
        ]
        try:
            n_entities, n_edges, n_links = propose_people(book, llm, artifact, warnings=result.warnings, claims=mine)
        except LLMError as exc:
            result.failed.append(f"{artifact['id']}: people proposal: {exc}")
            continue
        book.save()
        repo.record_event(
            "propose",
            principal.id,
            artifact_id=artifact["id"],
            entities=n_entities,
            edges=n_edges,
            about_links=n_links,
            proposer=PEOPLE_PROPOSER_VERSION,
            model=llm.model_name,
        )
        if n_links:
            write_jsonl(repo.claims_path, claims)  # per artifact, so a later failure loses nothing
        result.about_links += n_links
        result.people_sources.append(artifact["id"])
        result.entity_proposals += book.added - before[0]
        result.entities_flagged += book.flagged - before[1]
