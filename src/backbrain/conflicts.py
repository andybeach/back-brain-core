"""Canon conflicts (2026-10-07 amendment): relations between canon positions.

Any two canon positions are in one of four states: ``supersede`` (the curator
changed their mind; direction by ``valid_from``), ``tension`` (both hold, with the
curator's qualifier), ``duplicate`` (the same position promoted twice) or
``independent`` (the default; written only when the curator rules a proposed
pair out). The tool proposes; only a curator disposition changes canon, and
that is ``promote`` under ``authorize()``.

This module holds the pieces shared by the nomination-time check and the
one-time audit:

- ``candidate_pairs`` / ``nearest_canon``: pure lexical shortlisting (shared
  concepts, or Jaccard at the reconcile threshold) over active canon only.
- ``label_pairs``: one model call per batch (``prompts/canon_conflicts.md``),
  dropping any label that cites a pair it was not shown.
- ``run_canon_audit``: ``brain extract --audit-canon``, which writes
  ``nominations/conflicts.md`` and never edits canon.
- ``apply_conflict_decisions``: the curator's decisions on that file, applied
  by ``brain commit-nominations``.

Audit block format (from the amendment):

    ## CONFLICT-007
    Proposed: supersede | tension | duplicate
    Older: canon_… (valid_from 2025-03-02) "<statement>"
    Newer: canon_… (valid_from 2026-08-14) "<statement>"
    Why: <one sentence>
    Disposition:
    [ ] supersede (newer replaces older)
    [ ] supersede, reversed (older stands)
    [ ] tension — Qualifier: ____
    [ ] duplicate (merge evidence into older)
    [ ] not a conflict
    [ ] defer
    Notes:
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .auth import AuthorizationResult, Context, Principal, Resource, authorize
from .ids import new_id, now_iso
from .llm import LLM, LLMError
from .nominations import MERGE_THRESHOLD, _jaccard, _salience, _terms, queue_max
from .prompts import render
from .store import DEFAULT_CURATOR_NAME, OwnerRepo, is_starter, read_jsonl, write_jsonl

RELATION_KINDS = ("supersede", "tension", "duplicate", "independent")
# Display order in conflicts.md: duplicates first, then supersedes, then tensions.
PROPOSED_ORDER = {"duplicate": 0, "supersede": 1, "tension": 2}
NEAREST = 5  # active canon positions compared with each nomination
BATCH_SIZE = 20  # pairs per model call

SYSTEM = (
    "You label pairs of an author's positions as supersede, tension, duplicate or independent, citing only the "
    "pairs supplied, and return only JSON that matches the provided schema."
)
CONFLICTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["labels"],
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["a", "b", "relation", "reason", "confidence"],
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "string"},
                    "relation": {"enum": list(RELATION_KINDS)},
                    "reason": {"type": "string"},
                    # No numeric bounds (structured outputs rejects them); ``_salience`` clamps.
                    "confidence": {"type": "number"},
                },
            },
        }
    },
}

HEADER = """# Canon conflicts — {owner}

Pairs of active canon positions that may be related, proposed by `brain extract --audit-canon`.
Nothing changes canon until you decide. For each block tick exactly one box. A tension needs
your `Qualifier:` on its line, kept verbatim. Then run `brain commit-nominations`. Decided
blocks leave this file; deferred ones stay.

"""

BLOCK_RE = re.compile(r"^## (CONFLICT-\d{3,})\s*$", re.MULTILINE)
CHECKBOX_RE = re.compile(r"^\[([ xX*])\]\s*(.*?)\s*$")
CANON_ID = r"canon_[0-9a-f]{12}"
PAIR_LINE_RE = re.compile(rf"^({CANON_ID})\b")
QUALIFIER_RE = re.compile(r"Qualifier:\s*(.*)$")


def pair_key(a: str, b: str) -> frozenset[str]:
    return frozenset((a, b))


def order_pair(x: dict[str, Any], y: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """(older, newer) by ``valid_from``, the evidence date. Never by ``promoted_at``."""
    return (x, y) if (str(x["valid_from"]), x["id"]) <= (str(y["valid_from"]), y["id"]) else (y, x)


def qualifier_text(raw: str) -> str:
    """The curator's qualifier with the ``____`` placeholder removed; their words are otherwise untouched."""
    return raw.strip().strip("_").strip()


# --- shortlisting (pure) ------------------------------------------------------


def _similarity(x_statement: str, x_concepts: set[str], y_statement: str, y_concepts: set[str]) -> tuple[int, float]:
    return len(x_concepts & y_concepts), _jaccard(_terms(x_statement), _terms(y_statement))


def _is_candidate(shared: int, jaccard: float) -> bool:
    return shared > 0 or jaccard >= MERGE_THRESHOLD


def candidate_pairs(
    canon: list[dict[str, Any]], decided: set[frozenset[str]] | None = None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Every pair of active canon positions that shares a concept or overlaps lexically.

    Pairs are (older, newer) by ``valid_from``. A record is never paired with
    itself, and a pair already decided in ``relations.jsonl`` (in either order)
    is skipped.
    """
    decided = decided or set()
    active = sorted((c for c in canon if c.get("status") == "active"), key=lambda c: c["id"])
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i, x in enumerate(active):
        for y in active[i + 1 :]:
            if x["id"] == y["id"] or pair_key(x["id"], y["id"]) in decided:
                continue
            if _is_candidate(
                *_similarity(x["statement"], set(x.get("concepts") or []), y["statement"], set(y.get("concepts") or []))
            ):
                out.append(order_pair(x, y))
    return out


def nearest_canon(
    statement: str, concepts: set[str] | list[str], canon: list[dict[str, Any]], *, limit: int = NEAREST
) -> list[dict[str, Any]]:
    """The ``limit`` active canon positions nearest a nomination: shared concepts first, then overlap."""
    concepts = set(concepts)
    scored = []
    for c in canon:
        if c.get("status") != "active":
            continue
        shared, jac = _similarity(statement, concepts, c["statement"], set(c.get("concepts") or []))
        if _is_candidate(shared, jac):
            scored.append((-shared, -jac, c["id"], c))
    scored.sort(key=lambda t: t[:3])
    return [t[3] for t in scored[:limit]]


def decided_pairs(relations: list[dict[str, Any]]) -> set[frozenset[str]]:
    return {pair_key(r["a"], r["b"]) for r in relations}


# --- access -------------------------------------------------------------------


def canon_access(repo: OwnerRepo, principal: Principal, action: str, canon: dict[str, Any]) -> AuthorizationResult:
    """``authorize`` a canon record through each evidence artifact; the first deny wins.

    A canon record carries no sensitivity of its own: it is as restricted as its
    evidence. A missing artifact is passed through as an unresolvable resource,
    which ``authorize`` denies.
    """
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    result = authorize(principal, action, Resource(owner=None, sensitivity="unknown"), context)
    for ev in canon.get("evidence") or []:
        artifact = repo.get_artifact(ev.get("artifact_id", ""))
        resource = (
            Resource(
                owner=artifact["owner"],
                sensitivity=artifact["sensitivity"],
                policies=tuple(artifact.get("policies") or []),
                publication_permission=artifact.get("publication_permission", False),
            )
            if artifact
            else Resource(owner=None, sensitivity="unknown")
        )
        result = authorize(principal, action, resource, context)
        if not result.allowed:
            return result
    return result


def _from_starter(repo: OwnerRepo, canon: dict[str, Any]) -> bool:
    for ev in canon.get("evidence") or []:
        artifact = repo.get_artifact(ev.get("artifact_id", ""))
        if artifact and is_starter(artifact):
            return True
    return False


def visible_canon(repo: OwnerRepo, principal: Principal) -> tuple[list[dict[str, Any]], list[str]]:
    """Active canon the principal may retrieve. Starters never enter canon and are never audited."""
    out: list[dict[str, Any]] = []
    denied: list[str] = []
    for c in repo.canon_positions():
        if c.get("status") != "active" or _from_starter(repo, c):
            continue
        auth = canon_access(repo, principal, "retrieve", c)
        if auth.allowed:
            out.append(c)
        else:
            denied.append(f"{c['id']}: {auth.reason}")
    return out, denied


# --- labelling ----------------------------------------------------------------


@dataclass(frozen=True)
class Statement:
    """One side of a pair as shown to the model: a canon id or a nomination id."""

    id: str
    statement: str
    valid_from: str


def format_pairs(pairs: list[tuple[Statement, Statement]]) -> str:
    out = []
    for i, (a, b) in enumerate(pairs, 1):
        out.append(
            f"### Pair {i}\n"
            f"a: {a.id} (valid_from {a.valid_from})\n{a.statement}\n\n"
            f"b: {b.id} (valid_from {b.valid_from})\n{b.statement}\n"
        )
    return "\n".join(out)


def label_pairs(
    llm: LLM,
    owner: str,
    pairs: list[tuple[Statement, Statement]],
    *,
    failed: list[str],
    batch_size: int = BATCH_SIZE,
    curator_name: str = DEFAULT_CURATOR_NAME,
) -> tuple[dict[frozenset[str], dict[str, Any]], set[frozenset[str]]]:
    """Label ``pairs`` with one model call per batch.

    Returns (labels by pair key, keys of pairs whose batch failed). A label
    naming a pair that was not in its batch is dropped. A failed call is
    recorded in ``failed`` and its pairs are left unlabelled, so the next run
    retries them; the caller exits non-zero.
    """
    labels: dict[frozenset[str], dict[str, Any]] = {}
    unlabelled: set[frozenset[str]] = set()
    batches = [pairs[i : i + batch_size] for i in range(0, len(pairs), batch_size)]
    for n, batch in enumerate(batches, 1):
        shown = {pair_key(a.id, b.id) for a, b in batch}
        prompt = render("canon_conflicts", owner=owner, curator_name=curator_name, pairs=format_pairs(batch))
        try:
            raw = llm.complete_json(system=SYSTEM, user=prompt, schema=CONFLICTS_SCHEMA)
        except LLMError as exc:
            failed.append(f"canon conflicts batch {n}/{len(batches)}: {exc}")
            unlabelled |= shown
            continue
        for item in raw.get("labels") or []:
            key = pair_key(str(item.get("a", "")), str(item.get("b", "")))
            relation = item.get("relation")
            if key not in shown or key in labels or relation not in RELATION_KINDS:
                continue  # cites something it was not shown, repeats itself, or is malformed
            labels[key] = {
                "relation": relation,
                "reason": " ".join(str(item.get("reason") or "").split()),
                "confidence": round(_salience(item.get("confidence")), 3),
            }
    return labels, unlabelled


# --- relations and canon changes ------------------------------------------------


def make_relation(
    repo: OwnerRepo,
    kind: str,
    x: dict[str, Any],
    y: dict[str, Any],
    *,
    actor: str,
    source: str,
    reference: str,
    qualifier: str | None = None,
    reversed_: bool = False,
    note: str = "",
) -> dict[str, Any]:
    older, newer = order_pair(x, y)
    rel: dict[str, Any] = {
        "id": new_id("relation"),
        "owner": repo.owner,
        "kind": kind,
        "a": older["id"],
        "b": newer["id"],
        "qualifier": qualifier if kind == "tension" else None,
        "decided_by": actor,
        "decided_at": now_iso(),
        "source": source,
        "reference": reference,
    }
    if kind == "supersede":
        rel["reversed"] = reversed_
    if note:
        rel["note"] = note
    return rel


def supersede(replacement: dict[str, Any], replaced: dict[str, Any]) -> str | None:
    """``replacement`` supersedes ``replaced``. Returns an error instead of overwriting a prior ``supersedes``."""
    if replacement.get("supersedes"):
        return f"{replacement['id']} already supersedes {replacement['supersedes']}"
    replacement["supersedes"] = replaced["id"]
    replaced["status"] = "superseded"
    return None


def merge_evidence(into: dict[str, Any], evidence: list[dict[str, Any]]) -> int:
    """Append evidence refs to ``into`` that it does not already hold. The statement is never touched."""
    held = {(e["artifact_id"], e["locator"]) for e in into["evidence"]}
    added = 0
    for ev in evidence:
        if (ev["artifact_id"], ev["locator"]) not in held:
            into["evidence"].append(dict(ev))
            held.add((ev["artifact_id"], ev["locator"]))
            added += 1
    return added


def active_target(canon_by_id: dict[str, dict[str, Any]], cid: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not cid:
        return None, "no canon id named"
    rec = canon_by_id.get(cid)
    if rec is None:
        return None, f"{cid} does not exist"
    if rec.get("status") != "active":
        return None, f"{cid} is {rec.get('status')}, not active"
    return rec, None


# --- conflicts.md -----------------------------------------------------------------


@dataclass
class ConflictBlock:
    conflict_id: str
    older: str | None = None
    newer: str | None = None
    proposed: str = ""
    checked: list[str] = field(default_factory=list)
    qualifier: str = ""
    notes: str = ""
    raw: str = ""

    @property
    def key(self) -> frozenset[str] | None:
        return pair_key(self.older, self.newer) if self.older and self.newer else None

    @property
    def disposition(self) -> str | None:
        """supersede | supersede-reversed | tension | duplicate | independent | defer | None. Raises if several."""
        if not self.checked:
            return None
        if len(set(self.checked)) > 1:
            raise ValueError(f"{self.conflict_id}: more than one disposition ticked ({', '.join(self.checked)})")
        return self.checked[0]


def _conflict_box(label: str) -> str | None:
    low = label.lower()
    if low.startswith("supersede, reversed"):
        return "supersede-reversed"
    if low.startswith("supersede"):
        return "supersede"
    if low.startswith("tension"):
        return "tension"
    if low.startswith("duplicate"):
        return "duplicate"
    if low.startswith("not a conflict"):
        return "independent"
    if low == "defer":
        return "defer"
    return None


def parse_conflicts(text: str) -> list[ConflictBlock]:
    blocks: list[ConflictBlock] = []
    matches = list(BLOCK_RE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = ConflictBlock(conflict_id=m.group(1), raw=text[m.start() : end].rstrip() + "\n")
        in_notes = False
        for line in text[m.end() : end].splitlines():
            stripped = line.strip()
            cb = CHECKBOX_RE.match(stripped)
            if cb:
                kind = _conflict_box(cb.group(2))
                if kind == "tension":
                    q = QUALIFIER_RE.search(cb.group(2))
                    block.qualifier = qualifier_text(q.group(1)) if q else ""
                if kind and cb.group(1) != " ":
                    block.checked.append(kind)
                in_notes = False
                continue
            label, _, value = stripped.partition(":")
            label = label.lower()
            if label == "proposed":
                block.proposed = value.strip()
            elif label in {"older", "newer"}:
                pm = PAIR_LINE_RE.match(value.strip())
                setattr(block, label, pm.group(1) if pm else None)
            elif label == "notes":
                block.notes, in_notes = value.strip(), True
            elif in_notes and stripped and not stripped.startswith("#"):
                block.notes = (block.notes + "\n" + line.rstrip()).strip()
        blocks.append(block)
    return blocks


def _quote(text: str) -> str:
    return '"' + " ".join(text.split()) + '"'


def render_conflict_block(conflict_id: str, row: dict[str, Any], older: dict[str, Any], newer: dict[str, Any]) -> str:
    lines = [
        f"## {conflict_id}",
        f"Proposed: {row['relation']}",
        f"Older: {older['id']} (valid_from {older['valid_from']}) {_quote(older['statement'])}",
        f"Newer: {newer['id']} (valid_from {newer['valid_from']}) {_quote(newer['statement'])}",
        f"Why: {row.get('reason') or '(no reason given)'}",
        "Disposition:",
        "[ ] supersede (newer replaces older)",
        "[ ] supersede, reversed (older stands)",
        "[ ] tension — Qualifier: ____",
        "[ ] duplicate (merge evidence into older)",
        "[ ] not a conflict",
        "[ ] defer",
        "Notes:",
        "",
    ]
    return "\n".join(lines)


def _conflict_number(cid: str | None) -> int:
    return int(cid.split("-", 1)[1]) if cid and cid.startswith("CONFLICT-") else 0


def _rank(row: dict[str, Any]) -> tuple[int, float, str, str]:
    return (PROPOSED_ORDER.get(row["relation"], 9), -float(row.get("confidence", 0)), row["a"], row["b"])


def _write_conflicts(repo: OwnerRepo, raws: list[str]) -> None:
    repo.conflicts_path.parent.mkdir(parents=True, exist_ok=True)
    repo.conflicts_path.write_text(HEADER.format(owner=repo.owner) + "".join(r + "\n" for r in raws), encoding="utf-8")


# --- the audit ----------------------------------------------------------------------


@dataclass
class AuditResult:
    candidates: int = 0  # undecided candidate pairs over active canon
    labelled: int = 0  # pairs labelled by the model this run
    shown: int = 0  # blocks in conflicts.md after this run
    queued: int = 0  # proposed pairs waiting behind the cap
    denied: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def run_canon_audit(repo: OwnerRepo, llm: LLM, *, principal: Principal, limit: int | None = None) -> AuditResult:
    """``brain extract --audit-canon``: propose relations between active canon pairs.

    Labels persist in ``staging/conflicts-queue.jsonl`` so a pair is asked about
    once, proposals behind the ``BRAIN_QUEUE_MAX`` cap carry over to the next
    run, and a rerun neither relabels nor duplicates open blocks. Only reads
    canon; it never changes a canon record.
    """
    limit = queue_max() if limit is None else limit
    result = AuditResult()
    visible, result.denied = visible_canon(repo, principal)
    by_id = {c["id"]: c for c in visible}
    relations = repo.relations()
    pairs = {pair_key(o["id"], n["id"]): (o, n) for o, n in candidate_pairs(visible, decided_pairs(relations))}
    result.candidates = len(pairs)

    # Labels for pairs that are no longer candidates (decided, or no longer both active) are dropped.
    queue = [r for r in read_jsonl(repo.conflict_queue_path) if pair_key(r["a"], r["b"]) in pairs]
    known = {pair_key(r["a"], r["b"]) for r in queue}
    todo = [(o, n) for key, (o, n) in pairs.items() if key not in known]
    if todo:
        statements = [
            (Statement(o["id"], o["statement"], o["valid_from"]), Statement(n["id"], n["statement"], n["valid_from"]))
            for o, n in todo
        ]
        labels, _ = label_pairs(llm, repo.owner, statements, failed=result.failed, curator_name=repo.curator_name)
        for o, n in todo:
            label = labels.get(pair_key(o["id"], n["id"]))
            if label is None:
                continue  # its batch failed: retried next run
            queue.append({"a": o["id"], "b": n["id"], **label, "labelled_at": now_iso(), "conflict_id": None})
            result.labelled += 1

    rows = {pair_key(r["a"], r["b"]): r for r in queue}
    existing: list[ConflictBlock] = []
    if repo.conflicts_path.exists():
        existing = parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8"))
    # Open blocks stay verbatim (the curator may be part-way through one) while their pair is still live.
    open_blocks = {b.key: b for b in existing if b.key in pairs}
    highest = max(
        [_conflict_number(r.get("conflict_id")) for r in queue]
        + [_conflict_number(b.conflict_id) for b in existing]
        + [_conflict_number(r.get("reference")) for r in relations],
        default=0,
    )
    waiting = sorted((r for k, r in rows.items() if r["relation"] != "independent" and k not in open_blocks), key=_rank)
    room = max(0, limit - len(open_blocks)) if limit >= 0 else len(waiting)
    shown: list[tuple[tuple[int, float, str, str], str]] = []
    for key, block in open_blocks.items():
        row = rows.get(key) or {"relation": block.proposed, "confidence": 0, "a": block.older, "b": block.newer}
        shown.append((_rank(row), block.raw))
    for row in waiting[:room]:
        if not row.get("conflict_id"):
            highest += 1
            row["conflict_id"] = f"CONFLICT-{highest:03d}"
        shown.append((_rank(row), render_conflict_block(row["conflict_id"], row, by_id[row["a"]], by_id[row["b"]])))
    shown.sort(key=lambda t: t[0])
    result.shown = len(shown)
    result.queued = len(waiting) - min(room, len(waiting))

    write_jsonl(repo.conflict_queue_path, sorted(queue, key=lambda r: (r["a"], r["b"])))
    _write_conflicts(repo, [raw for _, raw in shown])
    repo.record_event(
        "audit",
        principal.id,
        candidates=result.candidates,
        labelled=result.labelled,
        shown=result.shown,
        queued=result.queued,
        denied=len(result.denied),
        failed=len(result.failed),
    )
    return result


# --- applying audit decisions -------------------------------------------------------


@dataclass
class ConflictOutcome:
    applied: list[str] = field(default_factory=list)  # "CONFLICT-007 supersede canon_… -> canon_…"
    deferred: list[str] = field(default_factory=list)
    relations: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def apply_conflict_decisions(
    repo: OwnerRepo, canon: list[dict[str, Any]], *, principal: Principal, actor: str
) -> ConflictOutcome:
    """Apply decided blocks in ``conflicts.md`` to ``canon`` (mutated in place; the caller writes it).

    Decided blocks are removed from the file; undecided, deferred and refused
    blocks stay verbatim. Every change needs ``promote`` on both records.
    """
    out = ConflictOutcome()
    if not repo.conflicts_path.exists():
        return out
    by_id = {c["id"]: c for c in canon}
    keep: list[str] = []
    decided_keys: set[frozenset[str]] = set()

    for block in parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8")):
        try:
            disposition = block.disposition
        except ValueError as exc:
            out.errors.append(str(exc))
            keep.append(block.raw)
            continue
        if disposition is None:
            keep.append(block.raw)
            continue
        if disposition == "defer":
            repo.record_event("defer", actor, conflict_id=block.conflict_id, canon_ids=[block.older, block.newer])
            out.deferred.append(block.conflict_id)
            keep.append(block.raw)
            continue

        error = None
        x, err_x = active_target(by_id, block.older)
        y, err_y = active_target(by_id, block.newer)
        if x is None or y is None:
            error = err_x or err_y
        else:
            for rec in (x, y):
                auth = canon_access(repo, principal, "promote", rec)
                if not auth.allowed:
                    error = f"denied, {auth.reason}"
                    break
        if error is None and disposition == "tension" and not block.qualifier:
            error = "a tension needs a Qualifier"
        if error is not None or x is None or y is None:
            out.errors.append(f"{block.conflict_id}: {error}")
            keep.append(block.raw)
            continue

        older, newer = order_pair(x, y)
        kind = "supersede" if disposition == "supersede-reversed" else disposition
        if disposition == "supersede":
            error = supersede(newer, older)
            event = ("supersede", {"superseded": older["id"], "by": newer["id"]})
        elif disposition == "supersede-reversed":
            error = supersede(older, newer)
            event = ("supersede", {"superseded": newer["id"], "by": older["id"], "reversed": True})
        elif disposition == "duplicate":
            added = merge_evidence(older, newer["evidence"])
            newer["status"], newer["withdrawn_into"] = "withdrawn", older["id"]
            event = ("merge-evidence", {"into": older["id"], "withdrawn": newer["id"], "evidence_added": added})
        elif disposition == "tension":
            event = ("tension", {"canon_ids": [older["id"], newer["id"]], "qualifier": block.qualifier})
        else:
            event = ("independent", {"canon_ids": [older["id"], newer["id"]]})
        if error:
            out.errors.append(f"{block.conflict_id}: {error}")
            keep.append(block.raw)
            continue

        rel = make_relation(
            repo,
            kind,
            older,
            newer,
            actor=actor,
            source="audit",
            reference=block.conflict_id,
            qualifier=block.qualifier or None,
            reversed_=disposition == "supersede-reversed",
            note=block.notes,
        )
        out.relations.append(rel)
        decided_keys.add(pair_key(older["id"], newer["id"]))
        repo.record_event(
            event[0], actor, conflict_id=block.conflict_id, relation_id=rel["id"], source="audit", **event[1]
        )
        out.applied.append(f"{block.conflict_id} {disposition} {older['id']} / {newer['id']}")

    if out.applied:
        _write_conflicts(repo, keep)
        queue = [r for r in read_jsonl(repo.conflict_queue_path) if pair_key(r["a"], r["b"]) not in decided_keys]
        write_jsonl(repo.conflict_queue_path, queue)
    return out
