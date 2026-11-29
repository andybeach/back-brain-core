"""The entity queue: pending entity and edge proposals for a review surface outside core.

``entities/queue.json`` is to entity proposals what ``nominations/queue.json``
is to nominations (2026-10-10 amendment, curate desk for entities). It lists
every pending proposal in ``staging/entities-proposed.jsonl`` with what the
curator needs to decide it: names, the evidence (artifact, title, date,
locator and a short excerpt of the block), the batch-or-individual review
flag, likely duplicates and merge candidates with their labels, and the
allowed actions. It is written by ``brain export-queue``, ``brain extract``,
``brain commit-nominations`` and ``brain apply-decisions``, and only when
something other than ``generated_at`` changed.

Decisions come back through ``brain apply-decisions`` with
``"subject": "entity"`` (``curate.apply_decisions``), are written to
``staging/entity-decisions.jsonl`` and applied by
``entity_decisions.commit_entity_decisions`` like any other entity decision.

A proposal whose evidence comes from artifacts ingested with a ``batch`` (front
matter, 2026-10-12 amendment) lists those batch names as ``batches``, so a review
surface can offer one accept or reject for everything one import proposed. The
batch rules are unchanged: a batch decision takes only proposals marked
``review: batch``; flagged ones are still decided on their own.

Every proposal passes ``authorize`` for ``retrieve`` as the partition's curator
before it is listed. When ``brain.json`` binds the curator to their own person
record, the queue carries it as ``curator_person`` (``curator`` stays the id).
"""

from __future__ import annotations

import json
from typing import Any

from .about import curator_person
from .auth import Context, Principal, authorize
from .blocks import artifact_blocks, find_block
from .entities import record_resource
from .ids import now_iso
from .store import OwnerRepo, read_jsonl, write_json

ENTITY_QUEUE_SCHEMA = 1
EXCERPT_CHARS = 280
ENTITY_ACTIONS = ("accept", "reject", "edit", "merge")
EDGE_ACTIONS = ("accept", "reject", "edit")


def _excerpt(repo: OwnerRepo, cache: dict[str, Any], artifact_id: str, locator: str | None) -> str:
    if not locator:
        return ""
    if artifact_id not in cache:
        artifact = repo.get_artifact(artifact_id)
        cache[artifact_id] = (
            artifact_blocks(repo.read_artifact_content(artifact_id), artifact) if artifact is not None else []
        )
    block = find_block(cache[artifact_id], locator)
    if block is None:
        return ""
    text = " ".join(block.text.split())
    return text if len(text) <= EXCERPT_CHARS else text[: EXCERPT_CHARS - 1].rstrip() + "…"


def build_entity_queue(repo: OwnerRepo) -> dict[str, Any]:
    """Pending entity and edge proposals the partition's curator may see, ready for review."""
    principal = Principal(id=repo.curator, role="curator")
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    proposals = list(read_jsonl(repo.proposed_entities_path))
    by_id = {p["id"]: p for p in proposals}
    approved = {e["id"]: e for e in read_jsonl(repo.entities_path)}
    blocks: dict[str, Any] = {}

    def label_of(ref: str) -> str:
        record = by_id.get(ref) or approved.get(ref) or {}
        return str(record.get("label") or ref)

    def endpoint(ref: str) -> dict[str, str]:
        record = by_id.get(ref) or approved.get(ref) or {}
        if record.get("resolved_to"):
            ref = record["resolved_to"]
            record = approved.get(ref) or record
        return {"id": ref, "label": str(record.get("label") or ref), "kind": str(record.get("kind") or "")}

    entries: list[dict[str, Any]] = []
    for p in proposals:
        if p.get("status") != "pending":
            continue
        if not authorize(principal, "retrieve", record_resource(p), context).allowed:
            continue
        sources = []
        batches: set[str] = set()
        for src in p.get("sources") or []:
            aid = str(src.get("artifact_id", ""))
            artifact = repo.get_artifact(aid) or {}
            if artifact.get("batch"):
                batches.add(str(artifact["batch"]))
            sources.append(
                {
                    "artifact_id": aid,
                    "title": artifact.get("title") or aid,
                    "date": str(artifact.get("evidence_date") or ""),
                    "locator": src.get("locator"),
                    "excerpt": _excerpt(repo, blocks, aid, src.get("locator")),
                }
            )
        entry: dict[str, Any] = {
            "id": p["id"],
            "type": p["type"],
            "profile": p.get("profile"),
            "review": p.get("review", "batch"),
            "flags": [
                {"reason": f.get("reason"), "with": f.get("with"), "with_label": label_of(str(f.get("with") or ""))}
                for f in p.get("flags") or []
            ],
            "sources": sources,
            "count": p.get("count", len(sources)),
            "sensitivity": p.get("sensitivity", "internal"),
        }
        if batches:
            entry["batches"] = sorted(batches)
        if p["type"] == "entity":
            entry.update(
                kind=p["kind"],
                label=p["label"],
                aliases=[
                    a.get("text") for a in p.get("aliases") or [] if a.get("text") and a.get("text") != p["label"]
                ],
                allowed=list(ENTITY_ACTIONS),
            )
        else:
            entry.update(
                rel=p["rel"],
                **{"from": endpoint(p["from"]), "to": endpoint(p["to"])},
                attrs=dict(p.get("attrs") or {}),
                allowed=list(EDGE_ACTIONS),
            )
        entries.append(entry)
    entries.sort(key=lambda e: (e["type"] != "entity", e.get("kind") or e.get("rel") or "", e.get("label") or ""))
    queue: dict[str, Any] = {
        "schema": ENTITY_QUEUE_SCHEMA,
        "owner": repo.owner,
        "curator": repo.curator,
        "generated_at": now_iso(),
        "proposals": entries,
    }
    person = curator_person(repo)
    if person is not None:
        queue["curator_person"] = person
    return queue


def write_entity_queue(repo: OwnerRepo) -> dict[str, Any] | None:
    """Write ``entities/queue.json`` for a partition with a profile, unless only ``generated_at`` would change."""
    if not repo.profile:
        return None
    queue = build_entity_queue(repo)
    path = repo.entity_queue_path
    if path.exists():
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = None
        if isinstance(current, dict) and {**current, "generated_at": None} == {**queue, "generated_at": None}:
            return current
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, queue)
    return queue
