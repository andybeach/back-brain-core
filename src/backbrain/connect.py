"""``brain connect <note.md>``: surface material prior connections for a new note.

Phase-one retrieval is deliberately plain: a lexical pre-filter over canon
positions, staged claims, and raw artifact blocks (seed-concept aliases count
as strong terms; starters are excluded because they are not the owner's
positions, see ``starters.py``), then a single model judgment over the shortlist. Every
candidate artifact passes ``authorize`` for ``retrieve`` before it is shown to
the model. The output is Markdown in the build-brief shape, or the literal
sentence ``No material prior connection found.``

Only ``active`` canon is offered as a prior position (2026-10-07 amendment).
When the evidence behind a connection belongs to a superseded or withdrawn
canon record, the active position that replaced it is shown ("<curator> later
revised this: …"); when it belongs to one side of a tension, the other side is
shown with the curator's qualifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .auth import Context, Principal, Resource, authorize
from .blocks import artifact_blocks
from .ids import content_hash
from .llm import LLM
from .prompts import format_concepts, render
from .store import DEFAULT_CURATOR_NAME, OwnerRepo, is_starter, is_venue_record

NO_CONNECTION = "No material prior connection found."
SYSTEM = "You judge whether new writing materially connects to prior positions, citing only supplied evidence, and return only JSON matching the schema."

CONNECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "connections"],
    "properties": {
        "verdict": {"enum": ["connected", "none"]},
        "connections": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["prior_statement", "artifact_id", "locator", "delta", "confidence"],
                "properties": {
                    "prior_statement": {"type": "string"},
                    "artifact_id": {"type": "string"},
                    "locator": {"type": "string"},
                    "delta": {"type": "string"},
                    "confidence": {"enum": ["high", "medium"]},
                },
            },
        },
    },
}

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    he her his how i if in into is it its just like may me might more most much my
    no not of on one only or other our out over own said same she should so some such than
    that the their them then there these they this those through to too under up us very was we were
    what when where which while who why will with would you your also about after again against all am any
    because before being below between both each few further here once ours ourselves off until why yours yourself""".split()
)


@dataclass
class Candidate:
    kind: str  # canon | claim | passage
    artifact_id: str
    locator: str
    text: str
    title: str
    evidence_date: str
    score: float = 0.0
    revised: str = ""  # the active position that replaced this evidence's canon record, if any
    tensions: list[str] = field(default_factory=list)  # "<statement> (canon_…) — Qualifier: <q>"


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9'-]+", text.lower())
    return {w.strip("'-") for w in words if w not in STOPWORDS and len(w) > 2}


def _score(note_terms: set[str], strong_terms: set[str], text: str) -> float:
    cand = tokens(text)
    if not cand:
        return 0.0
    overlap = note_terms & cand
    strong = strong_terms & cand
    return len(overlap) / (len(cand) ** 0.5) + 2.0 * len(strong)


def _strong_terms(note: str, concepts: list[dict[str, Any]]) -> set[str]:
    low = note.lower()
    terms: set[str] = set()
    for c in concepts:
        for phrase in [c["label"], *c.get("aliases", [])]:
            if phrase.lower() in low:
                terms |= tokens(phrase)
    return terms


def _replacement(rec: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Follow supersede and withdraw links from ``rec`` to the active record that now stands for it."""
    seen: set[str] = set()
    while rec is not None and rec.get("status") != "active" and rec["id"] not in seen:
        seen.add(rec["id"])
        if rec.get("status") == "withdrawn":
            rec = by_id.get(rec.get("withdrawn_into") or "")
        else:
            rec = next((r for r in by_id.values() if r.get("supersedes") == rec["id"]), None)
    return rec if rec is not None and rec.get("status") == "active" else None


def inactive_evidence(canon: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Evidence refs held only by superseded or withdrawn canon: positions the curator no longer holds as stated."""
    active = {(e["artifact_id"], e["locator"]) for c in canon if c.get("status") == "active" for e in c["evidence"]}
    return {
        (e["artifact_id"], e["locator"])
        for c in canon
        if c.get("status") != "active"
        for e in c["evidence"]
        if (e["artifact_id"], e["locator"]) not in active
    }


def annotate_lineage(repo: OwnerRepo, cands: list[Candidate], visible_artifacts: set[str]) -> None:
    """Attach revisions and tensions to candidates whose evidence belongs to canon.

    A canon record is only quoted when every one of its evidence artifacts was
    already authorized for retrieval (``visible_artifacts``).
    """
    canon = repo.canon_positions()
    by_id = {c["id"]: c for c in canon}
    holders: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in canon:
        for ev in c["evidence"]:
            holders.setdefault((ev["artifact_id"], ev["locator"]), []).append(c)
    tensions: dict[str, list[tuple[str, str]]] = {}
    for r in repo.relations():
        if r.get("kind") == "tension":
            tensions.setdefault(r["a"], []).append((r["b"], r.get("qualifier") or ""))
            tensions.setdefault(r["b"], []).append((r["a"], r.get("qualifier") or ""))

    def visible(rec: dict[str, Any]) -> bool:
        return all(ev["artifact_id"] in visible_artifacts for ev in rec["evidence"])

    for cand in cands:
        recs = holders.get((cand.artifact_id, cand.locator), [])
        active = [r for r in recs if r.get("status") == "active"]
        if active:
            for other_id, qualifier in tensions.get(active[0]["id"], []):
                other = by_id.get(other_id)
                if other and other.get("status") == "active" and visible(other):
                    cand.tensions.append(f"{other['statement']} ({other['id']}) — Qualifier: {qualifier}")
        elif recs:
            repl = _replacement(recs[0], by_id)
            if repl is not None and visible(repl):
                cand.revised = f"{repl['statement']} ({repl['id']}, valid_from {repl['valid_from']})"


def gather_candidates(
    repo: OwnerRepo, note: str, *, principal: Principal, max_claims: int = 30, max_passages: int = 12
) -> tuple[list[Candidate], list[str]]:
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    denied: list[str] = []
    artifacts: dict[str, dict[str, Any]] = {}
    for a in repo.iter_artifacts():
        resource = Resource(
            owner=a["owner"],
            sensitivity=a["sensitivity"],
            policies=tuple(a.get("policies") or []),
            publication_permission=a.get("publication_permission", False),
        )
        auth = authorize(principal, "retrieve", resource, context)
        if auth.allowed:
            # Starters and venue records (menus, specs) are never a prior position.
            if not is_starter(a) and not is_venue_record(a):
                artifacts[a["id"]] = a
        else:
            denied.append(f"{a['id']}: {auth.reason}")

    concepts = repo.concepts()
    note_terms = tokens(note)
    strong = _strong_terms(note, concepts)

    statements: list[Candidate] = []
    for canon in repo.canon_positions():
        if canon.get("status") != "active":
            continue
        ev = canon["evidence"][0]
        a = artifacts.get(ev["artifact_id"])
        if a is None:
            continue
        statements.append(
            Candidate("canon", a["id"], ev["locator"], canon["statement"], a["title"], canon["valid_from"])
        )
    for claim in repo.claims():
        if (
            claim.get("status") == "rejected"
            or claim.get("stance") != "endorsed"
            or claim["asserted_by"].get("id") != repo.curator
        ):
            continue
        a = artifacts.get(claim["evidence"]["artifact_id"])
        if a is None:
            continue
        text = claim["statement"] + " " + (claim["evidence"].get("quote") or "")
        statements.append(
            Candidate(
                "claim", a["id"], claim["evidence"]["locator"], claim["statement"], a["title"], a["evidence_date"]
            )
        )
        statements[-1].score = _score(note_terms, strong, text)
    for c in statements:
        if c.kind == "canon":
            c.score = _score(note_terms, strong, c.text) + 0.5
    statements = [c for c in statements if c.score > 0]
    statements.sort(key=lambda c: -c.score)

    passages: list[Candidate] = []
    for a in artifacts.values():
        for b in artifact_blocks(repo.read_artifact_content(a["id"]), a):
            s = _score(note_terms, strong, b.text)
            if s > 0:
                passages.append(Candidate("passage", a["id"], b.locator, b.text, a["title"], a["evidence_date"], s))
    passages.sort(key=lambda c: -c.score)
    cands = statements[:max_claims] + passages[:max_passages]
    annotate_lineage(repo, cands, set(artifacts))
    return cands, denied


def format_candidates(cands: list[Candidate], curator_name: str = DEFAULT_CURATOR_NAME) -> str:
    out = []
    for i, c in enumerate(cands, 1):
        lineage = ""
        if c.revised:
            lineage += f"later_revision: {curator_name} later revised this: {c.revised}\n"
        for t in c.tensions:
            lineage += f"in_tension_with: {t}\n"
        out.append(
            f"### Candidate {i} ({c.kind})\nartifact_id: {c.artifact_id}\nlocator: {c.locator}\ntitle: {c.title}\n"
            f"evidence_date: {c.evidence_date}\n{lineage}\n{c.text}\n"
        )
    return "\n".join(out)


def render_output(judgment: dict[str, Any], cands: list[Candidate], curator_name: str = DEFAULT_CURATOR_NAME) -> str:
    by_key = {(c.artifact_id, c.locator): c for c in cands}
    parts = []
    for conn in judgment.get("connections", []):
        c = by_key.get((conn.get("artifact_id"), conn.get("locator")))
        if c is None:  # model cited something it was not shown: drop it
            continue
        if conn.get("confidence") not in {"high", "medium"}:
            continue
        section, _, paragraph = c.locator.partition("¶")
        parts.append(
            "## Connection\n\n"
            f"Prior position:\n{conn['prior_statement'].strip()}\n\n"
            f"Source:\n{c.title}, {section}, ¶{paragraph} ({c.artifact_id} {c.locator}, {c.evidence_date})\n\n"
            f"Delta:\n{conn['delta'].strip()}\n\n"
            + (f"{curator_name} later revised this: {c.revised}\n\n" if c.revised else "")
            + "".join(f"In tension with: {t}\n\n" for t in c.tensions)
            + f"Confidence:\n{conn['confidence']}\n"
        )
    if judgment.get("verdict") != "connected" or not parts:
        return NO_CONNECTION + "\n"
    return "\n".join(parts)


def connect_note(repo: OwnerRepo, note_path: Path, llm: LLM, *, principal: Principal, max_connections: int = 3) -> str:
    note = note_path.read_text(encoding="utf-8")
    cands, denied = gather_candidates(repo, note, principal=principal)
    if not cands:
        output = NO_CONNECTION + "\n"
    else:
        prompt = render(
            "connect_note",
            owner=repo.owner,
            curator_name=repo.curator_name,
            concepts=format_concepts(repo.concepts()),
            note=note.strip(),
            candidates=format_candidates(cands, repo.curator_name),
            max_connections=str(max_connections),
        )
        judgment = llm.complete_json(system=SYSTEM, user=prompt, schema=CONNECT_SCHEMA)
        output = render_output(judgment, cands, repo.curator_name)
    # The event records that a query happened, never the note text or the result.
    repo.record_event(
        "connect",
        principal.id,
        note_hash=content_hash(note),
        candidates=len(cands),
        denied=len(denied),
        found=output.strip() != NO_CONNECTION,
    )
    return output
