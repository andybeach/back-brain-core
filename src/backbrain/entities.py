"""Entities and edges: owner-scoped records for specific things and the typed relations between them.

An entity names *which thing* (an ingredient category, a bottled product, its
producer); a concept says what a claim is *about*. The two stay separate.
Kinds and relations come from the owner repository's profile
(``profiles.py``); nothing here may invent either.

Three files in the owner repository:

    staging/entities-proposed.jsonl   proposals written by ``brain extract``
    entities/entities.jsonl           approved entities (``entity.schema.json``)
    entities/edges.jsonl              approved edges (``edge.schema.json``)

``brain extract`` writes only the first. The approved files are written only by
``entity_decisions.commit_entity_decisions``, which applies the curator's
recorded decisions.

Every read of an approved entity or edge goes through ``authorize`` for
``retrieve`` (``load_entities``, ``load_edges``, ``resolve_entity``). A merged
entity keeps its id: it carries ``status: merged`` and ``merged_into``, and
``resolve`` follows that chain, so references written before the merge keep
resolving.

Phase 1 seeds ``ingredient``, ``product`` and ``producer`` from starters only.
Starter-derived proposals are catalog facts, never claims: they carry no
``asserted_by``, no stance and no concepts. Drinks and specs are proposed from
the owner's own spec sheets and menus (``specs.py``, 2026-10-08 amendment), and
are records in the same way.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from . import ENTITY_PROPOSER_VERSION
from .auth import Context, Principal, Resource, authorize
from .blocks import artifact_blocks, find_block, format_blocks, normalize_locator
from .ids import new_id, now_iso
from .llm import LLM
from .profiles import Profile
from .prompts import prompt_hash, render
from .store import OwnerRepo, read_jsonl, write_jsonl

SENSITIVITY_ORDER = ("public", "internal", "confidential", "privileged")
DEFAULT_SENSITIVITY = "internal"  # an entity that names no sensitivity is not public
SIMILARITY = 0.9

PROPOSE_SYSTEM = (
    "You list the specific things a reference item names, using only the supplied kinds and relations, "
    "and return only JSON matching the schema."
)

PROPOSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["entities", "relations"],
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["kind", "label", "aliases", "locator"],
                "properties": {
                    "kind": {"type": "string"},
                    "label": {"type": "string"},
                    "aliases": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["text", "lang"],
                            "properties": {"text": {"type": "string"}, "lang": {"type": "string"}},
                        },
                    },
                    "locator": {"type": "string"},
                },
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["from_label", "from_kind", "rel", "to_label", "to_kind", "locator"],
                "properties": {
                    "from_label": {"type": "string"},
                    "from_kind": {"type": "string"},
                    "rel": {"type": "string"},
                    "to_label": {"type": "string"},
                    "to_kind": {"type": "string"},
                    "locator": {"type": "string"},
                },
            },
        },
    },
}


# --- normalization --------------------------------------------------------------


def alias_key(text: str) -> str:
    """Normalized form used for deduplication: accents, case, punctuation and a leading article removed."""
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).casefold()
    t = t.replace("&", " and ")
    t = re.sub(r"[\W_]+", " ", t)
    t = " ".join(t.split())
    return re.sub(r"^(the|a|an) ", "", t)


def _loose_key(key: str) -> str:
    return " ".join(sorted(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in key.split()))


def similar(a: str, b: str) -> bool:
    """Likely the same name written differently. Exact key matches are handled before this."""
    if not a or not b or a == b:
        return False
    if _loose_key(a) == _loose_key(b):
        return True
    m = SequenceMatcher(None, a, b)
    return m.real_quick_ratio() >= SIMILARITY and m.quick_ratio() >= SIMILARITY and m.ratio() >= SIMILARITY


def names_of(record: dict[str, Any]) -> list[str]:
    """Label plus every alias text, in order, without repeats."""
    out: list[str] = []
    for text in [record.get("label", ""), *[a.get("text", "") for a in record.get("aliases") or []]]:
        if text and text not in out:
            out.append(text)
    return out


def merge_aliases(existing: list[dict[str, str]], extra: list[dict[str, str]]) -> list[dict[str, str]]:
    seen = {alias_key(a["text"]) for a in existing}
    out = list(existing)
    for a in extra:
        k = alias_key(a["text"])
        if k and k not in seen:
            seen.add(k)
            out.append(a)
    return out


def with_label(label: str, aliases: list[dict[str, str]]) -> list[dict[str, str]]:
    """Aliases that include the label, which is itself a name. Keeps the label's language when an alias gives it."""
    if any(alias_key(a["text"]) == alias_key(label) for a in aliases):
        return merge_aliases([], aliases)
    return merge_aliases([{"text": label, "lang": "und"}], aliases)


def stricter(a: str, b: str) -> str:
    rank = {s: i for i, s in enumerate(SENSITIVITY_ORDER)}
    return max(a, b, key=lambda s: rank.get(s, len(SENSITIVITY_ORDER)))


# --- authorized reads ---------------------------------------------------------------


def record_resource(record: dict[str, Any]) -> Resource:
    """The ``authorize`` resource for an entity, edge or proposal record."""
    return Resource(
        owner=record.get("owner"),
        sensitivity=record.get("sensitivity", DEFAULT_SENSITIVITY),
        policies=tuple(record.get("policies") or []),
        publication_permission=bool(record.get("publication_permission", False)),
    )


def _authorized(
    repo: OwnerRepo, rows: list[dict[str, Any]], principal: Principal, action: str, denied: list[str] | None
) -> dict[str, dict[str, Any]]:
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        auth = authorize(principal, action, record_resource(row), context)
        if auth.allowed:
            out[row["id"]] = row
        elif denied is not None:
            denied.append(f"{row.get('id')}: {auth.reason}")
    return out


def load_entities(
    repo: OwnerRepo, principal: Principal, *, denied: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Every approved entity (active and merged) the principal may retrieve, by id."""
    return _authorized(repo, list(read_jsonl(repo.entities_path)), principal, "retrieve", denied)


def load_edges(repo: OwnerRepo, principal: Principal, *, denied: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Every approved edge the principal may retrieve, by id."""
    return _authorized(repo, list(read_jsonl(repo.edges_path)), principal, "retrieve", denied)


def resolve(entities: dict[str, dict[str, Any]], entity_id: str | None) -> dict[str, Any] | None:
    """Follow ``merged_into`` to the active entity an id now names. ``None`` if unknown or unreadable."""
    seen: set[str] = set()
    current = entities.get(entity_id or "")
    while current is not None and current.get("status") == "merged":
        if current["id"] in seen:
            return None  # a cycle is corrupt data; resolve to nothing rather than loop
        seen.add(current["id"])
        current = entities.get(current.get("merged_into") or "")
    return current if current is not None and current.get("status") == "active" else None


def resolve_entity(repo: OwnerRepo, principal: Principal, entity_id: str) -> dict[str, Any] | None:
    """The active entity an id names, after merges. Each hop must pass ``authorize``."""
    return resolve(load_entities(repo, principal), entity_id)


# --- proposals ----------------------------------------------------------------------


@dataclass
class ProposalBook:
    """The proposals file plus indexes for deduplication. Loaded once per ``brain extract`` run."""

    repo: OwnerRepo
    profile: Profile
    principal: Principal
    proposals: list[dict[str, Any]] = field(default_factory=list)
    added: int = 0
    known: int = 0
    flagged: int = 0

    def __post_init__(self) -> None:
        self.proposals = list(read_jsonl(self.repo.proposed_entities_path))
        self.by_id = {p["id"]: p for p in self.proposals}
        self.entities = load_entities(self.repo, self.principal)
        self.entity_keys: dict[tuple[str, str], str] = {}
        for e in self.entities.values():
            term = resolve(self.entities, e["id"])
            if term is not None:
                for name in names_of(e):
                    self.entity_keys.setdefault((term["kind"], alias_key(name)), term["id"])
        self.prop_keys: dict[tuple[str, str], str] = {}
        self.edge_keys: dict[tuple[str, str, str], str] = {}
        for p in self.proposals:
            if p["type"] == "entity":
                for name in names_of(p):
                    self.prop_keys.setdefault((p["kind"], alias_key(name)), p["id"])
        for p in self.proposals:
            if p["type"] == "edge":
                self.edge_keys.setdefault((self._canon(p["from"]), p["rel"], self._canon(p["to"])), p["id"])
        for e in load_edges(self.repo, self.principal).values():
            self.edge_keys.setdefault((self._canon(e["from"]), e["rel"], self._canon(e["to"])), e["id"])

    # endpoints are approved entity ids where one exists, else proposal ids
    def _canon(self, ref: str) -> str:
        p = self.by_id.get(ref)
        if p is not None and p.get("resolved_to"):
            ref = p["resolved_to"]
        term = resolve(self.entities, ref)
        return term["id"] if term is not None else ref

    def kind_of(self, ref: str) -> str | None:
        if ref in self.by_id:
            return self.by_id[ref].get("kind")
        term = resolve(self.entities, ref)
        return term["kind"] if term is not None else None

    def _flag(self, proposal: dict[str, Any], reason: str, other: str) -> None:
        flag = {"reason": reason, "with": other}
        if flag not in proposal["flags"]:
            if proposal["review"] != "individual":
                self.flagged += 1
            proposal["flags"].append(flag)
            proposal["review"] = "individual"

    def _absorb(self, proposal: dict[str, Any], aliases: list[dict[str, str]], source: dict[str, Any]) -> None:
        if proposal["type"] == "entity":  # an edge has no names
            proposal["aliases"] = merge_aliases(proposal["aliases"], aliases)
        if source["ref"] not in proposal["sources"]:
            proposal["sources"].append(source["ref"])
            proposal["count"] += 1
        proposal["sensitivity"] = stricter(proposal["sensitivity"], source["sensitivity"])
        proposal["publication_permission"] = proposal["publication_permission"] and source["published"]
        if proposal["type"] == "entity":
            for a in proposal["aliases"]:
                self.prop_keys.setdefault((proposal["kind"], alias_key(a["text"])), proposal["id"])

    def _new(self, record: dict[str, Any], source: dict[str, Any], proposer: dict[str, str]) -> dict[str, Any]:
        proposal = {
            "id": new_id("proposal"),
            "owner": self.repo.owner,
            "profile": self.profile.profile_of(kind=record["kind"])
            if record["type"] == "entity"
            else self.profile.profile_of(rel=record["rel"]),
            **record,
            "sources": [source["ref"]],
            "count": 1,
            "sensitivity": source["sensitivity"],
            "publication_permission": source["published"],
            "review": "batch",
            "flags": [],
            "status": "pending",
            "resolved_to": None,
            "decision_id": None,
            "proposer": proposer,
            "proposed_at": now_iso(),
        }
        self.proposals.append(proposal)
        self.by_id[proposal["id"]] = proposal
        self.added += 1
        return proposal

    def add_entity(
        self, kind: str, label: str, aliases: list[dict[str, str]], source: dict[str, Any], proposer: dict[str, str]
    ) -> str | None:
        """Record one named thing. Returns the endpoint id edges should use (an entity or proposal id)."""
        aliases = with_label(label, aliases)
        keys = [k for k in (alias_key(a["text"]) for a in aliases) if k]
        if not keys:
            return None
        ent_hits = sorted({self.entity_keys[(kind, k)] for k in keys if (kind, k) in self.entity_keys})
        prop_hits = list(dict.fromkeys(self.prop_keys[(kind, k)] for k in keys if (kind, k) in self.prop_keys))

        if ent_hits:
            known = {alias_key(n) for eid in ent_hits for n in names_of(self.entities[eid])}
            fresh = [a for a in aliases if alias_key(a["text"]) not in known]
            if not fresh and len(ent_hits) == 1:
                self.known += 1
                return ent_hits[0]
            # New names for a known thing, or names spanning several known things: a merge for the curator.
            open_hits = [pid for pid in prop_hits if self.by_id[pid]["status"] == "pending"]
            if open_hits:
                proposal = self.by_id[open_hits[0]]
                self._absorb(proposal, aliases, source)
            else:
                proposal = self._new(
                    {"type": "entity", "kind": kind, "label": label, "aliases": aliases}, source, proposer
                )
                self._absorb(proposal, [], source)
            if proposal["status"] == "pending":
                for eid in ent_hits:
                    self._flag(proposal, "merge_candidate", eid)
            return ent_hits[0]

        if prop_hits:
            proposal = self.by_id[prop_hits[0]]
            self._absorb(proposal, aliases, source)
            for other in prop_hits[1:]:  # these names join two proposals: likely the same thing
                for a, b in ((proposal, self.by_id[other]), (self.by_id[other], proposal)):
                    if a["status"] == "pending":
                        self._flag(a, "likely_duplicate", b["id"])
            return proposal.get("resolved_to") or proposal["id"]

        proposal = self._new({"type": "entity", "kind": kind, "label": label, "aliases": aliases}, source, proposer)
        self._absorb(proposal, [], source)
        for (k_kind, k), eid in list(self.entity_keys.items()):
            if k_kind == kind and any(similar(k, mine) for mine in keys):
                self._flag(proposal, "likely_duplicate", eid)
        for (k_kind, k), pid in list(self.prop_keys.items()):
            other = self.by_id[pid]
            if pid != proposal["id"] and k_kind == kind and any(similar(k, mine) for mine in keys):
                self._flag(proposal, "likely_duplicate", pid)
                if other["status"] == "pending":
                    self._flag(other, "likely_duplicate", proposal["id"])
        return proposal["id"]

    def add_edge(
        self,
        src: str,
        rel: str,
        dst: str,
        source: dict[str, Any],
        proposer: dict[str, str],
        attrs: dict[str, Any] | None = None,
    ) -> str | None:
        key = (self._canon(src), rel, self._canon(dst))
        if key[0] == key[2]:
            return None
        existing = self.edge_keys.get(key)
        if existing is not None and existing in self.by_id:
            self._absorb(self.by_id[existing], [], source)
            return existing
        if existing is not None:  # already approved
            self.known += 1
            return existing
        record = {"type": "edge", "from": src, "rel": rel, "to": dst, "attrs": dict(attrs or {})}
        proposal = self._new(record, source, proposer)
        self.edge_keys[key] = proposal["id"]
        return proposal["id"]

    def save(self) -> None:
        write_jsonl(self.repo.proposed_entities_path, self.proposals)


def _aliases(raw: Any) -> list[dict[str, str]]:
    out = []
    for a in raw or []:
        text = " ".join(str((a or {}).get("text", "")).split())
        lang = str((a or {}).get("lang", "")).strip().lower() or "und"
        if text:
            out.append({"text": text, "lang": lang})
    return out


def propose_from_starter(
    book: ProposalBook, llm: LLM, artifact: dict[str, Any], *, warnings: list[str]
) -> tuple[int, int]:
    """Ask the model which things a starter names and record them as proposals. Returns (entities, edges) seen.

    Only kinds and relations the profile declares active survive. Relations must
    join two entities named in the same response.
    """
    repo, profile = book.repo, book.profile
    content = repo.read_artifact_content(artifact["id"])
    blocks = artifact_blocks(content, artifact)
    prompt = render(
        "propose_entities",
        owner=repo.owner,
        curator_name=repo.curator_name,
        profile=profile.describe("starter"),
        title=artifact["title"],
        content=format_blocks(blocks),
    )
    raw = llm.complete_json(system=PROPOSE_SYSTEM, user=prompt, schema=PROPOSE_SCHEMA)
    proposer = {
        "version": ENTITY_PROPOSER_VERSION,
        "prompt_hash": prompt_hash("propose_entities"),
        "model": llm.model_name,
    }

    def source(locator: Any) -> dict[str, Any]:
        loc = str(locator or "")
        ref = {"artifact_id": artifact["id"], "locator": normalize_locator(loc) if find_block(blocks, loc) else None}
        return {
            "ref": ref,
            "sensitivity": artifact.get("sensitivity", DEFAULT_SENSITIVITY),
            "published": bool(artifact.get("publication_permission", False)),
        }

    local: dict[tuple[str, str], str] = {}
    n_entities = n_edges = 0
    for item in raw.get("entities") or []:
        kind = str(item.get("kind", "")).strip().lower()
        label = " ".join(str(item.get("label", "")).split())
        if not profile.allows_kind(kind, "starter"):
            warnings.append(f"{artifact['id']}: dropped entity of inactive kind {kind!r} for starters")
            continue
        if not label:
            continue
        aliases = _aliases(item.get("aliases"))
        ref = book.add_entity(kind, label, aliases, source(item.get("locator")), proposer)
        if ref is None:
            continue
        n_entities += 1
        for name in [label, *[a["text"] for a in aliases]]:
            local.setdefault((kind, alias_key(name)), ref)
    for item in raw.get("relations") or []:
        rel = str(item.get("rel", "")).strip().lower()
        fk, tk = str(item.get("from_kind", "")).strip().lower(), str(item.get("to_kind", "")).strip().lower()
        if not profile.allows_edge(rel, fk, tk, "starter"):
            warnings.append(
                f"{artifact['id']}: dropped relation {fk}-{rel}->{tk} not active in profile {profile.id} for starters"
            )
            continue
        src = local.get((fk, alias_key(item.get("from_label", ""))))
        dst = local.get((tk, alias_key(item.get("to_label", ""))))
        if src is None or dst is None or book.kind_of(src) != fk or book.kind_of(dst) != tk:
            warnings.append(f"{artifact['id']}: dropped relation {rel} with an endpoint not named in the item")
            continue
        if book.add_edge(src, rel, dst, source(item.get("locator")), proposer) is not None:
            n_edges += 1
    return n_entities, n_edges
