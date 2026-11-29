"""People and organizations as entities (2026-10-10 amendment).

When the owner repository names the ``people`` profile, ``brain extract`` reads
each of the owner's own artifacts once more for the people and organizations it
names, and for who belongs to which (``member_of``). Proposals go through the
same ``ProposalBook`` as starters and specs, so review is by batch, likely
duplicates are pulled out for an individual decision, and nothing reaches
``entities/`` without a recorded curator decision.

What a person record may hold is fixed by construction: a label, aliases, and
``member_of`` edges with ``role``, ``valid_from`` and ``valid_to``. There is no
free-text field, so nothing else about a person (health, family, private
circumstances) has anywhere to go; it stays in the source. A role longer than a
job title is dropped, and dates must be ISO (``YYYY``, ``YYYY-MM`` or
``YYYY-MM-DD``).

People proposals are never public: each is at least ``internal`` and carries
``publication_permission: false``, whatever the source artifact says. The
curator may change that on an edit. Starters and venue records that are lists
(``menu``, ``spec-sheet``, ``inventory``) are never read for people; the profile
says which artifact types may propose a person.

A person proposal is a record, never a claim: no ``asserted_by``, no stance, no
concepts, and it never enters the nomination queue.

The same reading links claims to the people and organizations they are about
(2026-10-10 people phase 2, ``about.py``). It is shown the open claims staged
from the artifact and lists, per name, the ids of the claims about it. Code
links a claim only to the record the proposal book returned for that name (an
accepted entity or a proposal from this artifact); a claim id it was not shown
is dropped with a warning. The model never writes an entity id.
"""

from __future__ import annotations

import re
from typing import Any

from . import PEOPLE_PROPOSER_VERSION
from .blocks import Block, artifact_blocks, find_block, format_blocks, normalize_locator
from .entities import DEFAULT_SENSITIVITY, ProposalBook, _aliases, stricter
from .llm import LLM, LLMTruncated
from .prompts import prompt_hash, render
from .store import is_starter

PEOPLE_KINDS = ("person", "organization")
# A long artifact (a months-long chat export) is read in sections of about this many characters of
# blocks, one model call each, so the list of names fits one response. Names seen in several
# sections become one proposal, as the same name twice in one response does.
PEOPLE_CHUNK_CHARS = 30_000
# What one reading may write, thinking included. The answer grows with how many names a section holds,
# not with its length, so a short but name-dense section (a list of tools and vendors) can need far more
# than the 16k default. The ceiling is not a cost: only tokens actually generated are billed.
PEOPLE_MAX_TOKENS = 64_000
# A transcript's speaker label, such as "Dana Ortiz (Example Works)", is not part of the name.
SPEAKER_SUFFIX_RE = re.compile(r"\s*\([^()]*\)\s*$")
MAX_ROLE = 60
DATE_RE = re.compile(r"^\d{4}(-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?)?$")

PEOPLE_SYSTEM = (
    "You list the people and organizations a document names and who belongs to which, using only the supplied "
    "kinds and relations, and return only JSON matching the schema."
)

_ALIASES = {
    "type": "array",
    "items": {
        "type": "object",
        "additionalProperties": False,
        "required": ["text", "lang"],
        "properties": {"text": {"type": "string"}, "lang": {"type": "string"}},
    },
}
_NAMED = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "aliases", "locator", "claims"],
    "properties": {
        "label": {"type": "string"},
        "aliases": _ALIASES,
        "locator": {"type": "string"},
        "claims": {"type": "array", "items": {"type": "string"}},
    },
}
PEOPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["people", "organizations", "memberships"],
    "properties": {
        "people": {"type": "array", "items": _NAMED},
        "organizations": {"type": "array", "items": _NAMED},
        "memberships": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["person", "organization", "role", "valid_from", "valid_to", "locator"],
                "properties": {
                    "person": {"type": "string"},
                    "organization": {"type": "string"},
                    "role": {"type": "string"},
                    "valid_from": {"type": "string"},
                    "valid_to": {"type": "string"},
                    "locator": {"type": "string"},
                },
            },
        },
    },
}


def clean_name(text: Any) -> str:
    """A name as written, without a trailing speaker label in parentheses."""
    name = " ".join(str(text or "").split())
    stripped = SPEAKER_SUFFIX_RE.sub("", name)
    return stripped or name


def _clean_aliases(raw: Any) -> list[dict[str, str]]:
    out = []
    for alias in _aliases(raw):
        text = clean_name(alias["text"])
        if text:
            out.append({**alias, "text": text})
    return out


def is_people_source(artifact: dict[str, Any], profile: Any) -> bool:
    """An owner's own artifact of a type the profile lets propose a person."""
    return not is_starter(artifact) and profile.allows_kind("person", str(artifact.get("type")))


def membership_attrs(role: Any, valid_from: Any, valid_to: Any) -> tuple[dict[str, str], list[str]]:
    """The ``member_of`` attributes that survive, and what was dropped and why."""
    attrs: dict[str, str] = {}
    dropped: list[str] = []
    role = " ".join(str(role or "").split())
    if role and len(role) <= MAX_ROLE:
        attrs["role"] = role
    elif role:
        dropped.append(f"role longer than {MAX_ROLE} characters")
    for key, value in (("valid_from", valid_from), ("valid_to", valid_to)):
        value = str(value or "").strip()
        if value and DATE_RE.match(value):
            attrs[key] = value
        elif value:
            dropped.append(f"{key} {value!r} is not an ISO date")
    return attrs, dropped


OPEN_CLAIM_STATUSES = ("staged", "nominated")


def format_claims(claims: list[dict[str, Any]]) -> str:
    if not claims:
        return "(no claims are staged from this artifact)"
    return "\n".join(f"- `{c['id']}` [{c['evidence']['locator']}] {' '.join(c['statement'].split())}" for c in claims)


def link_claim(claim: dict[str, Any], ref: str, proposer: dict[str, str]) -> bool:
    """Add ``ref`` to the claim's ``about``. True when it was not there yet."""
    about = list(claim.get("about") or [])
    if ref in about:
        return False
    claim["about"] = [*about, ref]
    claim["about_proposer"] = proposer
    return True


def propose_people(
    book: ProposalBook,
    llm: LLM,
    artifact: dict[str, Any],
    *,
    warnings: list[str],
    claims: list[dict[str, Any]] | None = None,
) -> tuple[int, int, int]:
    """Propose the people and organizations one artifact names, ``member_of`` between them, and claim links.

    ``claims`` are the open claims staged from this artifact; links are written
    onto them in place. Returns (entities, edges, links) seen. Every proposal
    needs a locator that resolves to a block of the artifact; anything else is
    dropped with a warning.
    """
    repo, profile = book.repo, book.profile
    atype = str(artifact.get("type"))
    content = repo.read_artifact_content(artifact["id"])
    blocks = artifact_blocks(content, artifact)
    shown = {c["id"]: c for c in claims or []}
    proposer = {
        "version": PEOPLE_PROPOSER_VERSION,
        "prompt_hash": prompt_hash("propose_people"),
        "model": llm.model_name,
    }

    def source(locator: str) -> dict[str, Any]:
        # A person is never public by default, whatever the artifact allows.
        return {
            "ref": {"artifact_id": artifact["id"], "locator": locator},
            "sensitivity": stricter(artifact.get("sensitivity", DEFAULT_SENSITIVITY), DEFAULT_SENSITIVITY),
            "published": False,
        }

    def resolved(locator: Any, what: str) -> str | None:
        loc = str(locator or "")
        if find_block(blocks, loc) is None:
            warnings.append(f"{artifact['id']}: dropped {what}: locator {loc!r} does not resolve")
            return None
        return normalize_locator(loc)

    n_entities = n_edges = n_links = 0
    refs: dict[tuple[str, str], str] = {}

    def _take(raw: dict[str, Any]) -> tuple[int, int, int]:
        n_entities = n_edges = n_links = 0
        for kind, key in (("person", "people"), ("organization", "organizations")):
            if not profile.allows_kind(kind, atype):
                continue
            for item in raw.get(key) or []:
                label = (
                    clean_name(item.get("label")) if kind == "person" else " ".join(str(item.get("label", "")).split())
                )
                if not label:
                    continue
                loc = resolved(item.get("locator"), f"{kind} {label!r}")
                if loc is None:
                    continue
                aliases = _clean_aliases(item.get("aliases")) if kind == "person" else _aliases(item.get("aliases"))
                ref = book.add_entity(kind, label, aliases, source(loc), proposer)
                if ref is None:
                    continue
                n_entities += 1
                refs[(kind, label.casefold())] = ref
                for cid in item.get("claims") or []:
                    claim = shown.get(str(cid))
                    if claim is None:
                        warnings.append(f"{artifact['id']}: dropped about link {label!r} -> {cid!r}: not a claim shown")
                    elif link_claim(claim, ref, proposer):
                        n_links += 1

        for item in raw.get("memberships") or []:
            person = clean_name(item.get("person"))
            org = " ".join(str(item.get("organization", "")).split())
            src, dst = refs.get(("person", person.casefold())), refs.get(("organization", org.casefold()))
            if src is None or dst is None:
                warnings.append(f"{artifact['id']}: dropped member_of {person!r} -> {org!r}: not both listed")
                continue
            if not profile.allows_edge("member_of", "person", "organization", atype):
                continue
            loc = resolved(item.get("locator"), f"member_of {person!r} -> {org!r}")
            if loc is None:
                continue
            attrs, dropped = membership_attrs(item.get("role"), item.get("valid_from"), item.get("valid_to"))
            for reason in dropped:
                warnings.append(f"{artifact['id']}: member_of {person!r} -> {org!r}: dropped {reason}")
            if book.add_edge(src, "member_of", dst, source(loc), proposer, attrs) is not None:
                n_edges += 1
        return n_entities, n_edges, n_links

    def read(section: list[Block], title: str) -> tuple[int, int, int]:
        mine = [c for c in claims or [] if find_block(section, str(c["evidence"]["locator"])) is not None]
        prompt = render(
            "propose_people",
            owner=repo.owner,
            curator_name=repo.curator_name,
            artifact_type=atype,
            profile=profile.describe(atype),
            title=title,
            content=format_blocks(section),
            claims=format_claims(mine),
        )
        try:
            raw = llm.complete_json(
                system=PEOPLE_SYSTEM, user=prompt, schema=PEOPLE_SCHEMA, max_tokens=PEOPLE_MAX_TOKENS
            )
        except LLMTruncated:
            # Too many names for one answer: read each half on its own. A single block cannot be cut,
            # so its truncation fails the artifact as before.
            if len(section) < 2:
                raise
            mid = len(section) // 2
            first, second = read(section[:mid], f"{title}, first half"), read(section[mid:], f"{title}, second half")
            return first[0] + second[0], first[1] + second[1], first[2] + second[2]
        return _take(raw)

    sections = people_sections(blocks)
    for i, section in enumerate(sections, 1):
        title = artifact["title"] if len(sections) == 1 else f"{artifact['title']} (part {i} of {len(sections)})"
        e, d, k = read(section, title)
        n_entities, n_edges, n_links = n_entities + e, n_edges + d, n_links + k
    return n_entities, n_edges, n_links


def people_sections(blocks: list[Block], limit: int | None = None) -> list[list[Block]]:
    """The artifact's blocks in order, cut into sections of about ``limit`` (default PEOPLE_CHUNK_CHARS)
    characters. A block is never split."""
    limit = limit or PEOPLE_CHUNK_CHARS
    out: list[list[Block]] = [[]]
    size = 0
    for b in blocks:
        n = len(b.text) + len(b.heading) + 16
        if out[-1] and size + n > limit:
            out.append([])
            size = 0
        out[-1].append(b)
        size += n
    return out
