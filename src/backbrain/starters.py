"""Starters: reference material an owner builds from, not evidence of what they hold.

An artifact whose front matter says ``type: starter`` is a starting point (a
template, a saved example, a catalog entry) rather than the owner's own
argument. ``brain extract`` never mines it for positions, because whatever it
asserts was not asserted by the owner. Instead it is classified once against
the seed concept vocabulary and recorded in ``staging/starters.jsonl``. It
never proposes new concepts.

``brain connect --starters`` uses those records: it shortlists starters
lexically and by shared concepts, shortlists the owner's own positions (canon
and endorsed claims) as the rules to apply, and asks the model to pick the
best starting points and say how the owner's positions would adapt each one.
Every starter and every rule passes ``authorize`` for ``retrieve`` first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import CLASSIFIER_VERSION
from .auth import Context, Principal, Resource, authorize
from .connect import Candidate, _score, _strong_terms, inactive_evidence, tokens
from .ids import content_hash, now_iso
from .llm import LLM
from .prompts import format_concepts, prompt_hash, render
from .store import OwnerRepo, append_jsonl, is_starter

NO_STARTER = "No suitable starting point found."
STARTER_CHARS = 2000  # starters are short; cap what one shows the model

CLASSIFY_SYSTEM = (
    "You classify a reference item against a fixed concept vocabulary and return only JSON matching the schema."
)
SELECT_SYSTEM = "You choose starting points from supplied reference items and apply the owner's supplied positions to them, citing only supplied evidence, and return only JSON matching the schema."

CLASSIFY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "concepts"],
    "properties": {
        "summary": {"type": "string"},
        "concepts": {"type": "array", "items": {"type": "string"}},
    },
}

STARTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "starters"],
    "properties": {
        "verdict": {"enum": ["found", "none"]},
        "starters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["artifact_id", "why", "rules", "adaptation"],
                "properties": {
                    "artifact_id": {"type": "string"},
                    "why": {"type": "string"},
                    "rules": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["artifact_id", "locator"],
                            "properties": {
                                "artifact_id": {"type": "string"},
                                "locator": {"type": "string"},
                            },
                        },
                    },
                    "adaptation": {"type": "string"},
                },
            },
        },
    },
}


def _resource(artifact: dict[str, Any]) -> Resource:
    return Resource(
        owner=artifact["owner"],
        sensitivity=artifact["sensitivity"],
        policies=tuple(artifact.get("policies") or []),
        publication_permission=artifact.get("publication_permission", False),
    )


# --- classification (run by ``brain extract``) -------------------------------


def classify_starter(
    repo: OwnerRepo,
    llm: LLM,
    artifact: dict[str, Any],
    *,
    concepts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify one starter and append the record.

    A starter maps only onto the existing vocabulary. It never proposes new
    concepts: reference material that does not fit the owner's vocabulary is
    expected, not a gap in it, and proposals from hundreds of catalog entries
    would drown the ones that come from the owner's own writing.
    """
    known = {c["id"] for c in concepts}
    prompt = render(
        "classify_starter",
        owner=repo.owner,
        curator_name=repo.curator_name,
        concepts=format_concepts(concepts),
        title=artifact["title"],
        content=repo.read_artifact_content(artifact["id"]),
    )
    raw = llm.complete_json(system=CLASSIFY_SYSTEM, user=prompt, schema=CLASSIFY_SCHEMA)
    record = {
        "artifact_id": artifact["id"],
        "owner": repo.owner,
        "summary": str(raw.get("summary", "")).strip(),
        "concepts": sorted({cid for cid in raw.get("concepts") or [] if cid in known}),
        "classifier": {
            "version": CLASSIFIER_VERSION,
            "prompt_hash": prompt_hash("classify_starter"),
            "model": llm.model_name,
        },
        "classified_at": now_iso(),
    }
    append_jsonl(repo.starters_path, [record])
    return record


# --- starter mode for ``brain connect`` ---------------------------------------


@dataclass
class StarterCandidate:
    artifact: dict[str, Any]
    content: str
    summary: str
    concepts: list[str]
    score: float = 0.0


@dataclass
class StarterShortlist:
    starters: list[StarterCandidate] = field(default_factory=list)
    rules: list[Candidate] = field(default_factory=list)
    denied: list[str] = field(default_factory=list)


def _note_concepts(note: str, concepts: list[dict[str, Any]]) -> set[str]:
    low = note.lower()
    return {c["id"] for c in concepts if any(p.lower() in low for p in [c["label"], *c.get("aliases", [])])}


def gather_starters(
    repo: OwnerRepo, note: str, *, principal: Principal, max_starters: int = 12, max_rules: int = 20
) -> StarterShortlist:
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    out = StarterShortlist()
    allowed: dict[str, dict[str, Any]] = {}
    for a in repo.iter_artifacts():
        auth = authorize(principal, "retrieve", _resource(a), context)
        if auth.allowed:
            allowed[a["id"]] = a
        else:
            out.denied.append(f"{a['id']}: {auth.reason}")

    concepts = repo.concepts()
    note_terms = tokens(note)
    strong = _strong_terms(note, concepts)
    wanted = _note_concepts(note, concepts)

    # Latest classification per artifact wins.
    classified = {r["artifact_id"]: r for r in repo.starters()}
    for a in allowed.values():
        if not is_starter(a):
            continue
        rec = classified.get(a["id"], {})
        content = repo.read_artifact_content(a["id"])
        cand = StarterCandidate(a, content, rec.get("summary", ""), list(rec.get("concepts", [])))
        text = " ".join([a["title"], cand.summary, content])
        cand.score = _score(note_terms, strong, text) + 2.0 * len(wanted & set(cand.concepts))
        if cand.score > 0:
            out.starters.append(cand)
    out.starters.sort(key=lambda c: -c.score)
    out.starters = out.starters[:max_starters]

    rules: list[Candidate] = []
    for canon in repo.canon_positions():
        if canon.get("status") != "active":
            continue
        ev = canon["evidence"][0]
        a = allowed.get(ev["artifact_id"])
        if a is None:
            continue
        c = Candidate("canon", a["id"], ev["locator"], canon["statement"], a["title"], canon["valid_from"])
        c.score = _score(note_terms, strong, c.text) + 2.0 * len(wanted & set(canon.get("concepts", []))) + 0.5
        rules.append(c)
    # Only active canon is a rule to apply: evidence whose canon was superseded or withdrawn is left out.
    revised = inactive_evidence(repo.canon_positions())
    for claim in repo.claims():
        if (claim["evidence"]["artifact_id"], claim["evidence"]["locator"]) in revised:
            continue
        if (
            claim.get("status") == "rejected"
            or claim.get("stance") != "endorsed"
            or claim["asserted_by"].get("id") != repo.curator
        ):
            continue
        a = allowed.get(claim["evidence"]["artifact_id"])
        if a is None or is_starter(a):
            continue
        c = Candidate(
            "claim", a["id"], claim["evidence"]["locator"], claim["statement"], a["title"], a["evidence_date"]
        )
        c.score = _score(note_terms, strong, claim["statement"]) + 2.0 * len(wanted & set(claim.get("concepts", [])))
        rules.append(c)
    rules = [r for r in rules if r.score > 0]
    rules.sort(key=lambda r: -r.score)
    out.rules = rules[:max_rules]
    return out


def format_shortlist(short: StarterShortlist) -> tuple[str, str]:
    starters = []
    for i, s in enumerate(short.starters, 1):
        a = s.artifact
        concepts = ", ".join(s.concepts) or "(unclassified)"
        starters.append(
            f"### Starter {i}\nartifact_id: {a['id']}\ntitle: {a['title']}\nconcepts: {concepts}\n"
            f"summary: {s.summary or '(none)'}\n\n{s.content[:STARTER_CHARS].strip()}\n"
        )
    rules = []
    for i, r in enumerate(short.rules, 1):
        rules.append(
            f"### Position {i} ({r.kind})\nartifact_id: {r.artifact_id}\nlocator: {r.locator}\ntitle: {r.title}\n"
            f"evidence_date: {r.evidence_date}\n\n{r.text}\n"
        )
    return "\n".join(starters), "\n".join(rules)


def render_starters(judgment: dict[str, Any], short: StarterShortlist) -> str:
    starters = {s.artifact["id"]: s.artifact for s in short.starters}
    rules = {(r.artifact_id, r.locator): r for r in short.rules}
    parts = []
    for pick in judgment.get("starters", []):
        a = starters.get(pick.get("artifact_id"))
        if a is None:  # model chose something it was not shown: drop it
            continue
        cited = []
        for ref in pick.get("rules") or []:
            r = rules.get((ref.get("artifact_id"), ref.get("locator")))
            if r is not None and r not in cited:
                cited.append(r)
        lines = [
            "## Starter\n",
            f"Starting point:\n{a['title']} ({a['id']}, {a['evidence_date']})\n",
            f"Why it fits:\n{str(pick.get('why', '')).strip()}\n",
        ]
        if cited:
            lines.append(
                "Positions that apply:\n"
                + "\n".join(f"- {r.text} ({r.title}, {r.locator}, {r.evidence_date})" for r in cited)
                + "\n"
            )
        lines.append(f"Adaptation:\n{str(pick.get('adaptation', '')).strip()}\n")
        parts.append("\n".join(lines))
    if judgment.get("verdict") != "found" or not parts:
        return NO_STARTER + "\n"
    return "\n".join(parts)


def suggest_starters(repo: OwnerRepo, note: str, llm: LLM, *, principal: Principal, max_starters: int = 3) -> str:
    short = gather_starters(repo, note, principal=principal)
    if not short.starters:
        output = NO_STARTER + "\n"
    else:
        starters_text, rules_text = format_shortlist(short)
        prompt = render(
            "connect_starters",
            owner=repo.owner,
            curator_name=repo.curator_name,
            concepts=format_concepts(repo.concepts()),
            note=note.strip(),
            starters=starters_text,
            positions=rules_text or "(no matching positions)",
            max_starters=str(max_starters),
        )
        judgment = llm.complete_json(system=SELECT_SYSTEM, user=prompt, schema=STARTER_SCHEMA)
        output = render_starters(judgment, short)
    # As with ``connect``: record that a query happened, never the request text or the result.
    repo.record_event(
        "connect",
        principal.id,
        mode="starters",
        note_hash=content_hash(note),
        candidates=len(short.starters),
        denied=len(short.denied),
        found=output.strip() != NO_STARTER,
    )
    return output
