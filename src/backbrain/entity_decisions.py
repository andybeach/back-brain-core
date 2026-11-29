"""Apply the curator's entity decisions: run by ``brain commit-nominations``.

Review happens outside this repository (a dashboard, or a chat the curator
confirms). Whatever the surface, it writes one JSON line per decision to
``staging/entity-decisions.jsonl`` in the owner repository
(``schemas/entity-decision.schema.json``):

    {"id": "dec_...", "decision": "accept" | "reject" | "edit" | "merge",
     "targets": ["prop_..."] | "target": "prop_..." | "ent_...",
     "into": "ent_..." | "prop_...",          # merge only
     "changes": {"label", "aliases", "kind"}, # edit only (edges: "rel", "from", "to", "attrs")
     "curator": "andy", "decided_at": "2026-10-04T12:00:00+00:00", "note": "..."}

Nothing reaches ``entities/entities.jsonl`` or ``entities/edges.jsonl``
without one of these lines, and every approved record carries the id of the
decision that made it. Each (decision, target) pair is applied once and its
outcome (applied or refused, with the reason) is kept in
``entities/resolutions.jsonl``. Two outcomes are not recorded and are retried
on the next run: a target the principal may not ``promote`` (fix the role,
run again) and an edge whose endpoint proposal is still pending.

Batch review: a decision with several targets (or ``"batch": true``) is a
batch. A proposal flagged for individual review (likely duplicate, merge
candidate) is refused in a batch and must be decided on its own.

Merges never break references. Merging entity A into B sets A's ``status`` to
``merged`` and ``merged_into`` to B and copies A's names onto B; A keeps its
id, and edges that name A are left as written and resolve through the chain.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .auth import Context, Principal, authorize
from .entities import (
    alias_key,
    load_edges,
    load_entities,
    merge_aliases,
    names_of,
    record_resource,
    resolve,
    stricter,
    with_label,
)
from .ids import content_hash, new_id, now_iso
from .profiles import ProfileError, load_profiles
from .store import OwnerRepo, append_jsonl, read_jsonl, write_jsonl

DECISIONS = frozenset({"accept", "reject", "edit", "merge"})
ENTITY_CHANGES = frozenset({"label", "aliases", "kind"})
EDGE_CHANGES = frozenset({"rel", "from", "to", "attrs"})


@dataclass
class EntityCommitResult:
    applied: list[str] = field(default_factory=list)
    refused: list[str] = field(default_factory=list)
    waiting: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class Refuse(Exception):
    """This target cannot be applied; record why."""


class Wait(Exception):
    """Not yet applicable (an endpoint is still pending); retry on a later run."""


class Denied(Exception):
    """``authorize`` refused; not recorded, so a run with the right principal can apply it."""


def decision_id(decision: dict[str, Any]) -> str:
    if isinstance(decision.get("id"), str) and decision["id"].strip():
        return decision["id"].strip()
    # A surface that writes no id still gets a stable key, so the line is applied once.
    canonical = {k: decision[k] for k in sorted(decision)}
    return "dec:" + content_hash(repr(canonical)).removeprefix("sha256:")[:16]


def _targets(decision: dict[str, Any]) -> list[str]:
    if isinstance(decision.get("targets"), list):
        return [t for t in decision["targets"] if isinstance(t, str) and t]
    target = decision.get("target")
    return [target] if isinstance(target, str) and target else []


def _malformed(decision: dict[str, Any], targets: list[str]) -> str | None:
    kind = decision.get("decision")
    if kind not in DECISIONS:
        return f"unknown decision {kind!r}"
    if not isinstance(decision.get("curator"), str) or not decision["curator"].strip():
        return "decision records no curator"
    stamp = decision.get("decided_at")
    try:
        parsed = datetime.fromisoformat(str(stamp))
    except ValueError:
        return f"decided_at {stamp!r} is not an ISO timestamp"
    if parsed.tzinfo is None:
        return f"decided_at {stamp!r} has no timezone"
    if not targets:
        return "decision names no target"
    if kind in {"edit", "merge"} and (len(targets) != 1 or decision.get("batch")):
        return f"{kind} takes exactly one target and cannot be batched"
    if kind == "merge" and not isinstance(decision.get("into"), str):
        return "merge names no 'into'"
    if kind == "edit" and not isinstance(decision.get("changes"), dict):
        return "edit carries no 'changes'"
    return None


class _Applier:
    def __init__(self, repo: OwnerRepo, principal: Principal, actor: str):
        self.repo, self.principal, self.actor = repo, principal, actor
        self.profile = load_profiles(repo.profile or "")
        self.context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
        self.proposals = list(read_jsonl(repo.proposed_entities_path))
        self.by_pid = {p["id"]: p for p in self.proposals}
        # Reads pass ``authorize``; rows the principal may not retrieve are carried through untouched.
        self.entity_rows = list(read_jsonl(repo.entities_path))
        self.entities = load_entities(repo, principal)
        self.edge_rows = list(read_jsonl(repo.edges_path))
        self.edges = load_edges(repo, principal)
        self.hidden = {r["id"] for r in self.entity_rows + self.edge_rows} - set(self.entities) - set(self.edges)
        self.new_entities: list[dict[str, Any]] = []
        self.new_edges: list[dict[str, Any]] = []
        self.dirty = False  # proposals changed
        self.entities_dirty = False  # an approved entity changed in place
        self.events: list[tuple[str, str, dict[str, Any]]] = []  # written after the files, so a crash writes nothing

    # --- helpers --------------------------------------------------------------
    def promote(self, record: dict[str, Any]) -> None:
        auth = authorize(self.principal, "promote", record_resource(record), self.context)
        if not auth.allowed:
            raise Denied(f"{record['id']}: {auth.reason}")

    def proposal(self, pid: str, kind: str) -> dict[str, Any]:
        p = self.by_pid.get(pid)
        if p is None:
            raise Refuse(f"no proposal {pid}")
        if p["type"] != kind:
            raise Refuse(f"{pid} is an {p['type']} proposal")
        return p

    def entity(self, eid: str) -> dict[str, Any]:
        if eid in self.hidden:
            raise Denied(f"{eid}: not retrievable by {self.principal.id}")
        term = resolve(self.entities, eid)
        if term is None:
            raise Refuse(f"no active entity {eid}")
        return term

    def endpoint(self, ref: str) -> dict[str, Any]:
        """The active entity an entity id or entity-proposal id now names."""
        if ref in self.by_pid:
            p = self.proposal(ref, "entity")
            if p["status"] == "pending":
                raise Wait(f"endpoint {ref} is still pending")
            if not p.get("resolved_to"):
                raise Refuse(f"endpoint {ref} was {p['status']}")
            ref = p["resolved_to"]
        return self.entity(ref)

    def collisions(self, kind: str, aliases: list[dict[str, str]], exclude: str | None = None) -> list[str]:
        keys = {alias_key(a["text"]) for a in aliases}
        hits = []
        for e in self.entities.values():
            if e["status"] == "active" and e["kind"] == kind and e["id"] != exclude:
                if keys & {alias_key(n) for n in names_of(e)}:
                    hits.append(e["id"])
        return hits

    def settle(self, p: dict[str, Any], status: str, did: str, resolved_to: str | None = None) -> None:
        p.update(status=status, decision_id=did, resolved_to=resolved_to)
        self.dirty = True

    def event(self, event_type: str, d: dict[str, Any], did: str, **payload: Any) -> None:
        self.events.append((event_type, d["curator"], {"decision_id": did, "applied_by": self.actor, **payload}))

    # --- entity decisions ---------------------------------------------------------
    def apply_entity(self, d: dict[str, Any], did: str, target: str, batch: bool) -> dict[str, Any]:
        kind = d["decision"]
        if target in self.by_pid:
            p = self.proposal(target, "entity")
            if kind == "merge":
                into = self.endpoint(d["into"])
                self.promote(p)
                self.promote(into)
                if p["status"] != "pending":
                    raise Refuse(f"{target} is already {p['status']}")
                if into["kind"] != p["kind"]:
                    raise Refuse(f"cannot merge a {p['kind']} into a {into['kind']}")
                self._absorb(into, p)
                self.settle(p, "merged", did, into["id"])
                self.event("merge", d, did, subject="entity", proposal_id=target, entity_id=into["id"])
                return {"entity_id": into["id"]}
            self.promote(p)
            if p["status"] != "pending":
                raise Refuse(f"{target} is already {p['status']}")
            if batch and p.get("review") == "individual":
                flags = ", ".join(f"{f['reason']} {f['with']}" for f in p.get("flags") or [])
                raise Refuse(f"{target} is flagged for individual review ({flags}); decide it on its own")
            if kind == "reject":
                self.settle(p, "rejected", did)
                self.event("reject", d, did, subject="entity", proposal_id=target)
                return {}
            changes = (d.get("changes") or {}) if kind == "edit" else {}
            entity = self._create(p, changes, did, d, batch)
            self.settle(p, "accepted", did, entity["id"])
            self.event(kind, d, did, subject="entity", proposal_id=target, entity_id=entity["id"])
            return {"entity_id": entity["id"]}

        # An approved entity: it can be edited or merged, never rejected or re-accepted.
        if kind in {"accept", "reject"}:
            raise Refuse(f"{kind} applies to proposals; {target} is approved (edit or merge it)")
        if target in self.hidden:
            raise Denied(f"{target}: not retrievable by {self.principal.id}")
        record = self.entities.get(target)
        if record is None or record["status"] != "active":
            raise Refuse(f"no active entity {target}")
        self.promote(record)
        if kind == "merge":
            into = self.endpoint(d["into"])
            self.promote(into)
            if into["id"] == record["id"]:
                raise Refuse(f"{target} already resolves to {d['into']}")
            if into["kind"] != record["kind"]:
                raise Refuse(f"cannot merge a {record['kind']} into a {into['kind']}")
            self._absorb(into, record)
            record.update(status="merged", merged_into=into["id"], updated_at=now_iso(), decision_id=did)
            self.entities_dirty = True
            self.event("merge", d, did, subject="entity", entity_id=target, merged_into=into["id"])
            return {"entity_id": into["id"]}
        changes = d["changes"]
        self._check_changes(changes, ENTITY_CHANGES - {"kind"})
        aliases = self._aliases(changes, record)
        label = str(changes.get("label") or record["label"]).strip()
        clash = self.collisions(record["kind"], [{"text": label}, *aliases], exclude=record["id"])
        if clash:
            raise Refuse(f"names collide with {', '.join(clash)}; merge instead")
        record.update(label=label, aliases=with_label(label, aliases), updated_at=now_iso(), decision_id=did)
        self.entities_dirty = True
        self.event("edit", d, did, subject="entity", entity_id=target)
        return {"entity_id": target}

    def _check_changes(self, changes: dict[str, Any], allowed: frozenset[str]) -> None:
        if "external_ids" in changes:
            raise Refuse("external_ids stays empty in phase 1")
        extra = set(changes) - allowed
        if extra:
            raise Refuse(f"cannot change {', '.join(sorted(extra))}")

    def _aliases(self, changes: dict[str, Any], base: dict[str, Any]) -> list[dict[str, str]]:
        if "aliases" not in changes:
            return list(base.get("aliases") or [])
        if not isinstance(changes["aliases"], list):
            raise Refuse("aliases must be a list")
        out = []
        for a in changes["aliases"]:
            a = {"text": a, "lang": "und"} if isinstance(a, str) else a
            if not isinstance(a, dict):
                raise Refuse(f"alias {a!r} is neither text nor {{text, lang}}")
            text = " ".join(str(a.get("text", "")).split())
            if text:
                out.append({"text": text, "lang": str(a.get("lang") or "und")})
        return out

    def _create(
        self, p: dict[str, Any], changes: dict[str, Any], did: str, d: dict[str, Any], batch: bool
    ) -> dict[str, Any]:
        self._check_changes(changes, ENTITY_CHANGES)
        kind = str(changes.get("kind") or p["kind"])
        if not self.profile.allows_kind(kind):
            raise Refuse(f"kind {kind!r} is not active in profile {self.profile.id}")
        # An edit cannot turn a proposal into a kind its sources may not propose (a starter never seeds a drink).
        types = self._source_types(p)
        if types and not any(self.profile.allows_kind(kind, t) for t in types):
            raise Refuse(f"kind {kind!r} is not active in profile {self.profile.id} for {', '.join(sorted(types))}")
        label = " ".join(str(changes.get("label") or p["label"]).split())
        if not label:
            raise Refuse("an entity needs a label")
        aliases = with_label(label, self._aliases(changes, p))
        clash = self.collisions(kind, aliases)
        if clash and batch:
            raise Refuse(f"names now collide with {', '.join(clash)}; decide it on its own")
        entity = {
            "id": new_id("entity"),
            "owner": self.repo.owner,
            "profile": self.profile.profile_of(kind=kind),
            "kind": kind,
            "label": label,
            "aliases": aliases,
            "external_ids": {},
            "status": "active",
            "merged_into": None,
            "created_by": "nomination",
            "sensitivity": p.get("sensitivity", "internal"),
            "publication_permission": bool(p.get("publication_permission", False)),
            "sources": list(p.get("sources") or []),
            "proposal_id": p["id"],
            "decision_id": did,
            "decided_by": d["curator"],
            "created_at": now_iso(),
        }
        self.entities[entity["id"]] = entity
        self.new_entities.append(entity)
        return entity

    def _source_types(self, p: dict[str, Any]) -> set[str]:
        types = set()
        for src in p.get("sources") or []:
            artifact = self.repo.get_artifact(str(src.get("artifact_id", "")))
            if artifact is not None:
                types.add(str(artifact.get("type", "")))
        return types

    def _absorb(self, into: dict[str, Any], other: dict[str, Any]) -> None:
        into["aliases"] = merge_aliases(into.get("aliases") or [], other.get("aliases") or [])
        into["sensitivity"] = stricter(into.get("sensitivity", "internal"), other.get("sensitivity", "internal"))
        into["publication_permission"] = bool(into.get("publication_permission")) and bool(
            other.get("publication_permission")
        )
        for s in other.get("sources") or []:
            if s not in into.setdefault("sources", []):
                into["sources"].append(s)
        into["updated_at"] = now_iso()
        self.entities_dirty = True

    # --- edge decisions ---------------------------------------------------------
    def apply_edge(self, d: dict[str, Any], did: str, target: str, batch: bool) -> dict[str, Any]:
        kind = d["decision"]
        if target not in self.by_pid:
            raise Refuse(f"{target}: approved edges cannot be changed in phase 1")
        p = self.proposal(target, "edge")
        self.promote(p)
        if kind == "merge":
            raise Refuse("edges are not merged; reject the duplicate")
        if p["status"] != "pending":
            raise Refuse(f"{target} is already {p['status']}")
        if batch and p.get("review") == "individual":
            raise Refuse(f"{target} is flagged for individual review; decide it on its own")
        if kind == "reject":
            self.settle(p, "rejected", did)
            self.event("reject", d, did, subject="edge", proposal_id=target)
            return {}
        changes = (d.get("changes") or {}) if kind == "edit" else {}
        self._check_changes(changes, EDGE_CHANGES)
        rel = str(changes.get("rel") or p["rel"])
        src = self.endpoint(str(changes.get("from") or p["from"]))
        dst = self.endpoint(str(changes.get("to") or p["to"]))
        if src["id"] == dst["id"]:
            raise Refuse("an edge cannot join an entity to itself")
        if not self.profile.allows_edge(rel, src["kind"], dst["kind"]):
            raise Refuse(f"{src['kind']} -{rel}-> {dst['kind']} is not active in profile {self.profile.id}")
        attrs = changes.get("attrs", p.get("attrs") or {})
        allowed_attrs = set(self.profile.relations[rel].attrs)
        if not isinstance(attrs, dict) or set(attrs) - allowed_attrs:
            raise Refuse(f"{rel} carries only {', '.join(sorted(allowed_attrs)) or 'no attributes'}")
        self.promote(src)
        self.promote(dst)
        for e in self.edges.values():
            same = resolve(self.entities, e["from"]), e["rel"], resolve(self.entities, e["to"])
            if same[0] is src and same[1] == rel and same[2] is dst:
                self.settle(p, "accepted", did, e["id"])
                self.event(kind, d, did, subject="edge", proposal_id=target, edge_id=e["id"], existing=True)
                return {"edge_id": e["id"]}
        sources = list(p.get("sources") or [])
        evidence = next((s for s in sources if s.get("locator")), None)
        edge = {
            "id": new_id("edge"),
            "owner": self.repo.owner,
            "profile": self.profile.profile_of(rel=rel),
            "from": src["id"],
            "rel": rel,
            "to": dst["id"],
            "attrs": dict(attrs),
            "evidence": evidence,
            "sensitivity": stricter(p.get("sensitivity", "internal"), stricter(src["sensitivity"], dst["sensitivity"])),
            "publication_permission": bool(p.get("publication_permission", False)),
            "sources": sources,
            "proposal_id": p["id"],
            "decision_id": did,
            "decided_by": d["curator"],
            "created_at": now_iso(),
        }
        self.edges[edge["id"]] = edge
        self.new_edges.append(edge)
        self.settle(p, "accepted", did, edge["id"])
        self.event(kind, d, did, subject="edge", proposal_id=target, edge_id=edge["id"])
        return {"edge_id": edge["id"]}

    def is_edge_target(self, target: str) -> bool:
        p = self.by_pid.get(target)
        return (p is not None and p["type"] == "edge") or target.startswith("edge_")

    def save(self) -> None:
        if self.new_entities or self.entities_dirty:
            rows = [self.entities.get(r["id"], r) for r in self.entity_rows] + self.new_entities
            write_jsonl(self.repo.entities_path, rows)
        if self.new_edges:
            append_jsonl(self.repo.edges_path, self.new_edges)
        if self.dirty:
            write_jsonl(self.repo.proposed_entities_path, self.proposals)


def commit_entity_decisions(
    repo: OwnerRepo, *, principal: Principal, actor: str | None = None, only: Collection[str] | None = None
) -> EntityCommitResult:
    """Apply every not-yet-applied decision in ``staging/entity-decisions.jsonl`` (or only those whose id is in
    ``only``; ``brain bind-curator --create`` applies just its own)."""
    actor = actor or principal.id
    result = EntityCommitResult()
    decisions = list(read_jsonl(repo.entity_decisions_path))
    if any(not isinstance(d, dict) for d in decisions):
        result.errors.append(f"{repo.entity_decisions_path.name}: every line must be a JSON object")
        decisions = [d for d in decisions if isinstance(d, dict)]
    if not decisions:
        return result
    if not repo.profile:
        result.errors.append("entity decisions exist but brain.json names no profile")
        return result
    try:
        applier = _Applier(repo, principal, actor)
    except ProfileError as exc:
        result.errors.append(str(exc))
        return result
    done = {(r["decision_id"], r["target"]) for r in read_jsonl(repo.entity_resolutions_path)}
    rows: list[dict[str, Any]] = []

    def record(d: dict[str, Any], did: str, target: str, outcome: str, **extra: Any) -> None:
        rows.append(
            {
                "decision_id": did,
                "target": target,
                "decision": d.get("decision"),
                "outcome": outcome,
                "curator": d.get("curator"),
                "decided_at": d.get("decided_at"),
                "applied_by": actor,
                "applied_at": now_iso(),
                **extra,
            }
        )
        done.add((did, target))

    def run_pass(edge_pass: bool) -> tuple[int, list[str]]:
        applied, waiting = 0, []
        for d in decisions:
            did = decision_id(d)
            if only is not None and did not in only:
                continue
            targets = _targets(d)
            problem = _malformed(d, targets)
            if problem:
                if (did, "*") not in done:
                    record(d, did, "*", "refused", reason=problem)
                    result.refused.append(f"{did}: {problem}")
                continue
            batch = len(targets) > 1 or bool(d.get("batch"))
            for target in targets:
                if (did, target) in done or applier.is_edge_target(target) != edge_pass:
                    continue
                apply = applier.apply_edge if edge_pass else applier.apply_entity
                try:
                    out = apply(d, did, target, batch)
                except Wait as why:
                    waiting.append(f"{did} {target}: {why}")
                except Denied as why:
                    result.errors.append(f"{did} {target}: denied, {why}")
                    done.add((did, target))  # reported once per run; not recorded, so retried next run
                except Refuse as why:
                    record(d, did, target, "refused", reason=str(why))
                    result.refused.append(f"{did} {target}: {why}")
                else:
                    record(d, did, target, "applied", **out)
                    applied += 1
                    result.applied.append(f"{d['decision']} {target}" + "".join(f" -> {v}" for v in out.values()))
        return applied, waiting

    # Entities first (repeating while a merge waits on an accept later in the file), then edges,
    # so an edge accepted alongside its endpoints applies in the same run.
    while True:
        applied, waiting = run_pass(False)
        if not applied or not waiting:
            break
    _, edge_waiting = run_pass(True)
    result.waiting.extend(waiting + edge_waiting)

    applier.save()
    if rows:
        append_jsonl(repo.entity_resolutions_path, rows)
    for event_type, curator, payload in applier.events:
        repo.record_event(event_type, curator, **payload)
    return result
