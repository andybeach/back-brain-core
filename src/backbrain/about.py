"""Claims about entities, and the curator's own person record (2026-10-10 people phase 2).

A claim may carry ``about``: the ids of the entity records (``ent_…``) or entity
proposals (``prop_…``) it is about. The people reading (``people.py``) writes
them; the model never writes an id, so a link names either an accepted entity
of this partition or a proposal from the claim's own artifact. A link is
reviewed with its claim: it is shown on the nomination, the curator may narrow
it when deciding, and a promotion carries the narrowed list to the canon
record's ``about``.

A link never makes anything more public. ``AboutResolver`` resolves each id to
the record it names now (a pending proposal, or the active entity after
acceptance and merges) and passes ``authorize()`` for ``retrieve`` on a resource
whose sensitivity is the stricter of the record's and every evidence artifact's
of the claims carrying the link, and whose ``publication_permission`` holds only
when all of theirs do. A link that fails is left out.

``brain.json`` ``curator.person`` binds the partition's curator id to their own
``person`` entity (``bind_curator``, the ``brain bind-curator`` command). It is
for display and exports only: ``asserted_by`` stays the principal id and
``authorize()`` never reads the person record.

Extraction rarely proposes the curator (notes seldom name their author in
full), so ``declare_curator_person`` (``brain bind-curator --create``) lets the
curator write their own record (2026-10-10, "the curator's own record"): the
curator running it is the recorded decision. A matching pending proposal is
accepted through the entity desk's own path instead; an accepted match is
refused in favour of ``--person``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .auth import Context, Principal, Resource, authorize
from .entities import (
    DEFAULT_SENSITIVITY,
    alias_key,
    load_entities,
    merge_aliases,
    names_of,
    record_resource,
    resolve,
    stricter,
    with_label,
)
from .ids import new_id, now_iso
from .profiles import ProfileError, load_profiles
from .store import CONFIG_FILE, OwnerRepo, append_jsonl, read_json, read_jsonl, write_json

ABOUT_ID_RE = re.compile(r"\b((?:ent|prop)_[0-9a-f]{12})\b")
_UNKNOWN_ARTIFACT = {"sensitivity": "unknown", "publication_permission": False}  # fails authorize: no artifact, no link


class AboutResolver:
    """Resolves ``about`` ids for one audience (default: the partition's curator). Built once per export or commit."""

    def __init__(self, repo: OwnerRepo, audience: Principal | None = None):
        self.repo = repo
        self.audience = audience or Principal(id=repo.curator, role="curator")
        self.context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
        self.entities = load_entities(repo, self.audience)
        self.proposals = {p["id"]: p for p in read_jsonl(repo.proposed_entities_path)}
        self._artifacts: dict[str, dict[str, Any]] = {}

    def record(self, ref: str) -> tuple[dict[str, Any], str] | None:
        """(record, ``accepted`` | ``proposed``) that ``ref`` names now, or None (rejected, unknown or unreadable)."""
        proposal = self.proposals.get(ref)
        if proposal is not None:
            if proposal.get("type") != "entity":
                return None
            if proposal.get("status") == "pending":
                return proposal, "proposed"
            ref = proposal.get("resolved_to") or ""
        entity = resolve(self.entities, ref)
        return (entity, "accepted") if entity is not None else None

    def current_id(self, ref: str) -> str:
        """The id ``ref`` names now (a proposal accepted since becomes its entity), or ``ref`` when unresolvable."""
        hit = self.record(ref)
        return hit[0]["id"] if hit is not None else ref

    def artifact(self, artifact_id: str) -> dict[str, Any]:
        if artifact_id not in self._artifacts:
            self._artifacts[artifact_id] = self.repo.get_artifact(artifact_id) or _UNKNOWN_ARTIFACT
        return self._artifacts[artifact_id]

    def entry(self, record: dict[str, Any], status: str, artifacts: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
        """The exported link, or None when the audience may not see it at the combined sensitivity."""
        sensitivity = str(record.get("sensitivity", DEFAULT_SENSITIVITY))
        published = bool(record.get("publication_permission", False))
        for artifact in artifacts:
            sensitivity = stricter(sensitivity, str(artifact.get("sensitivity", DEFAULT_SENSITIVITY)))
            published = published and bool(artifact.get("publication_permission", False))
        resource = Resource(
            owner=record.get("owner"),
            sensitivity=sensitivity,
            policies=tuple(record.get("policies") or []),
            publication_permission=published,
        )
        if not authorize(self.audience, "retrieve", resource, self.context).allowed:
            return None
        return {
            "id": record["id"],
            "kind": record.get("kind"),
            "label": record.get("label"),
            "status": status,
            "sensitivity": sensitivity,
            "publication_permission": published,
        }

    def for_claims(self, claims: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Every link on ``claims`` the audience may see, one per record, sorted by kind and label."""
        found: dict[str, tuple[dict[str, Any], str, list[dict[str, Any]]]] = {}
        for claim in claims:
            artifact = self.artifact(str((claim.get("evidence") or {}).get("artifact_id", "")))
            for ref in claim.get("about") or []:
                hit = self.record(str(ref))
                if hit is None:
                    continue
                record, status = hit
                found.setdefault(record["id"], (record, status, []))[2].append(artifact)
        entries = [self.entry(record, status, artifacts) for record, status, artifacts in found.values()]
        return sorted((e for e in entries if e), key=lambda e: (str(e["kind"]), str(e["label"]), e["id"]))


def about_lines(entries: list[dict[str, Any]]) -> list[str]:
    """``About:`` lines for a nomination block. The curator narrows the list by deleting lines."""
    if not entries:
        return []
    out = ["About:"]
    for e in entries:
        pending = ", pending" if e["status"] == "proposed" else ""
        out.append(f"- {e['label']} ({e['kind']}{pending}) {e['id']}")
    return out


def named_ids(text: str) -> list[str]:
    """The entity and proposal ids written in an ``About:`` field, in order, without repeats."""
    return list(dict.fromkeys(ABOUT_ID_RE.findall(text or "")))


# --- the curator's own person record ---------------------------------------------------------


class BindError(ValueError):
    """``brain bind-curator`` refused; nothing was written."""


def curator_person(repo: OwnerRepo, audience: Principal | None = None) -> dict[str, Any] | None:
    """The bound person record as exported, or None when unbound, unresolvable, not a person or not readable."""
    if not repo.curator_person:
        return None
    audience = audience or Principal(id=repo.curator, role="curator")
    entity = resolve(load_entities(repo, audience), repo.curator_person)
    if entity is None or entity.get("kind") != "person":
        return None
    return {
        "id": entity["id"],
        "label": entity.get("label"),
        "sensitivity": entity.get("sensitivity", DEFAULT_SENSITIVITY),
        "publication_permission": bool(entity.get("publication_permission", False)),
    }


def bind_curator(repo: OwnerRepo, person_id: str | None, *, principal: Principal) -> str | None:
    """Bind (or with None, clear) the curator's person record in ``brain.json``. Returns the id written.

    The entity must be an accepted, active ``person`` of this partition, and the
    principal must be the partition's curator, authorized as ``promote`` on it.
    Raises ``BindError`` otherwise.
    """
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    target: str | None = None
    if person_id is not None:
        rows = {e["id"]: e for e in read_jsonl(repo.entities_path)}
        if person_id not in rows:
            hint = " (a proposal: accept it on the entity desk first)" if person_id.startswith("prop_") else ""
            raise BindError(f"{person_id} is not an accepted entity of {repo.owner}{hint}")
        entity = resolve(rows, person_id)
        if entity is None:
            raise BindError(f"{person_id} does not resolve to an active entity")
        if entity.get("kind") != "person":
            raise BindError(f"{entity['id']} is a {entity.get('kind')}, not a person")
        auth = authorize(principal, "promote", record_resource(entity), context)
        if not auth.allowed:
            raise BindError(f"binding denied, {auth.reason}")
        target = entity["id"]
    else:
        # Clearing is the curator's call too; there is no record to evaluate, so the partition itself is the resource.
        auth = authorize(principal, "promote", Resource(owner=repo.owner, sensitivity="internal"), context)
        if not auth.allowed:
            raise BindError(f"binding denied, {auth.reason}")
    config_path = repo.root / CONFIG_FILE
    config = read_json(config_path)
    curator = dict(config.get("curator") or {"id": repo.curator, "aliases": list(repo.curator_aliases)})
    previous = curator.get("person")
    if target is None:
        curator.pop("person", None)
    else:
        curator["person"] = target
    config["curator"] = curator
    write_json(config_path, config)
    repo.record_event("bind-curator", principal.id, curator=repo.curator, person=target, previous=previous)
    return target


def declare_curator_person(
    repo: OwnerRepo, label: str, aliases: Iterable[str] = (), *, principal: Principal
) -> tuple[str, str | None]:
    """Write the curator's own accepted ``person`` record. Returns (entity id, proposal id it came from or None).

    The principal must be the partition's curator, authorized as ``promote`` on
    the record about to be written. An active person already carrying one of
    the names is refused (bind it with ``--person``); exactly one pending person
    proposal carrying one is accepted through ``commit_entity_decisions``
    instead of creating a second record. Does not bind; ``bind_curator`` does.
    Raises ``BindError`` when refused; a refusal before the decision writes nothing, and a desk refusal of the
    proposal is logged in ``entities/resolutions.jsonl`` like any other.
    """
    label = " ".join(str(label).split())
    if not label:
        raise BindError("--create needs the curator's full name")
    extra = [{"text": t, "lang": "und"} for t in (" ".join(str(a).split()) for a in aliases) if t]
    names = with_label(label, extra)
    keys = {alias_key(n["text"]) for n in names}
    if not repo.profile:
        raise BindError('brain.json names no profile; add "people" to it first')
    try:
        profile = load_profiles(repo.profile)
    except ProfileError as exc:
        raise BindError(str(exc)) from exc
    if not profile.allows_kind("person"):
        raise BindError(f'profile {profile.id} has no active person kind; add "people" to brain.json profile')

    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    sensitivity = stricter("internal", repo.default_sensitivity or "internal")  # never public by default
    resource = Resource(owner=repo.owner, sensitivity=sensitivity, publication_permission=False)
    auth = authorize(principal, "promote", resource, context)
    if not auth.allowed:
        raise BindError(f"creating denied, {auth.reason}")

    def same(record: dict[str, Any]) -> bool:
        return record.get("kind") == "person" and bool(keys & {alias_key(n) for n in names_of(record)})

    for row in read_jsonl(repo.entities_path):
        if row.get("status") == "active" and same(row):
            raise BindError(
                f"{row['id']} ({row.get('label')}) is already an accepted person with that name; "
                f"bind it with --person {row['id']}"
            )
    matches = [
        p
        for p in read_jsonl(repo.proposed_entities_path)
        if p.get("type") == "entity" and p.get("status") == "pending" and same(p)
    ]
    if len(matches) > 1:
        ids = ", ".join(p["id"] for p in matches)
        raise BindError(f"several pending person proposals match ({ids}); merge them on the entity desk first")

    stamp = now_iso()
    did = new_id("decision")
    if matches:
        return _accept_proposal(repo, matches[0], label, names, did, stamp, principal, context), matches[0]["id"]

    entity = {
        "id": new_id("entity"),
        "owner": repo.owner,
        "profile": profile.profile_of(kind="person"),
        "kind": "person",
        "label": label,
        "aliases": names,
        "external_ids": {},
        "status": "active",
        "merged_into": None,
        "created_by": "curator",  # declared by the curator; no source artifact, no proposal
        "sensitivity": sensitivity,
        "publication_permission": False,
        "sources": [],
        "decision_id": did,
        "decided_by": principal.id,
        "created_at": stamp,
    }
    append_jsonl(repo.entities_path, [entity])
    append_jsonl(
        repo.entity_resolutions_path,
        [
            {
                "decision_id": did,
                "target": entity["id"],
                "decision": "declare",
                "outcome": "applied",
                "curator": principal.id,
                "decided_at": stamp,
                "applied_by": principal.id,
                "applied_at": stamp,
                "entity_id": entity["id"],
            }
        ],
    )
    repo.record_event(
        "declare", principal.id, decision_id=did, applied_by=principal.id, subject="entity", entity_id=entity["id"]
    )
    return entity["id"], None


def _accept_proposal(
    repo: OwnerRepo,
    proposal: dict[str, Any],
    label: str,
    names: list[dict[str, str]],
    did: str,
    stamp: str,
    principal: Principal,
    context: Context,
) -> str:
    """Accept (or edit, when the curator adds names) the matching proposal through the entity desk's path."""
    from .entity_decisions import commit_entity_decisions

    auth = authorize(principal, "promote", record_resource(proposal), context)
    if not auth.allowed:
        raise BindError(f"accepting {proposal['id']} denied, {auth.reason}")
    known = {alias_key(n) for n in names_of(proposal)}
    decision: dict[str, Any] = {
        "id": did,
        "decision": "accept",
        "target": proposal["id"],
        "curator": principal.id,
        "decided_at": stamp,
        "note": "brain bind-curator --create",
    }
    if label != proposal.get("label") or any(alias_key(n["text"]) not in known for n in names):
        own = [{"text": str(proposal.get("label") or label), "lang": "und"}]
        aliases = merge_aliases(merge_aliases(list(proposal.get("aliases") or []), own), names)
        decision.update(decision="edit", changes={"label": label, "aliases": aliases})
    append_jsonl(repo.entity_decisions_path, [decision])
    result = commit_entity_decisions(repo, principal=principal, actor=principal.id, only={did})
    row = next(
        (r for r in read_jsonl(repo.entity_resolutions_path) if r.get("decision_id") == did),
        None,
    )
    if row is None or row.get("outcome") != "applied" or not row.get("entity_id"):
        why = (row or {}).get("reason") or "; ".join(result.errors) or "not applied"
        raise BindError(f"accepting {proposal['id']} failed: {why}")
    return str(row["entity_id"])


__all__ = [
    "ABOUT_ID_RE",
    "AboutResolver",
    "BindError",
    "about_lines",
    "bind_curator",
    "curator_person",
    "declare_curator_person",
    "named_ids",
]
