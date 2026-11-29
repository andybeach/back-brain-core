"""The curate desk: canon decisions made on the web instead of in ``nominations.md``.

Back Brain writes ``nominations/queue.json`` whenever ``nominations.md`` is
regenerated (``nominations.build_queue``). The curator decides on the web; an
hourly job in the owner repository pulls the decisions and runs
``brain apply-decisions``, which:

- validates each decision against the current queue (stale when the nomination
  is no longer pending, refused when the action, target or qualifier does not
  fit it),
- authorizes the deciding principal (``decided_by``, role curator) as the
  partition's curator through ``authorize()``,
- applies the rest with ``commit_nominations`` as if the matching box had been
  ticked, so the promotion path is the one the CLI uses, and
- appends one line per decision to ``nominations/applied-decisions.jsonl``.
  A ``decision_id`` already in that log is skipped, so re-running is harmless.

Entity decisions travel the same way (2026-10-10 amendment). A decision with
``"subject": "entity"`` names a pending proposal from ``entities/queue.json``
(``target``, or ``targets`` for a batch of accepts or rejects), an ``action``
(``accept``, ``reject``, ``edit`` or ``merge``), and ``changes`` or ``into``
where the action needs them. The deciding principal must be the partition's
curator, through ``authorize()``. Valid ones are written to
``staging/entity-decisions.jsonl`` and applied by ``commit_entity_decisions``,
exactly as a decision written there by hand; each is logged in
``applied-decisions.jsonl`` with ``subject: entity``.

The payload may also carry ``amendments`` (2026-10-15 amendment): the curator's own recipe
edits, pre-approved, applied by ``recipe_edits.apply_recipe_edits`` and logged here with
``subject: recipe_edit``. See that module.

A promote decision may carry ``about`` (people phase 2): the ids, from the
queue entry's ``about``, of the links to keep on the canon record. It can only
narrow the list; an id the entry does not list is refused. Without it every link
is kept.

``brain recommend`` asks the model for one suggested action per pending
nomination and writes ``nominations/recommendations.json``. It never decides.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from .auth import Context, Principal, Resource, authorize
from .entities import record_resource
from .entity_queue import write_entity_queue
from .ids import now_iso
from .llm import LLM, LLMError
from .nominations import (
    CONFLICT_ACTIONS,
    DATE_RE,
    NominationBlock,
    build_queue,
    commit_nominations,
    parse_nominations,
    write_queue,
)
from .prompts import render
from .recipe_edits import apply_recipe_edits
from .store import OwnerRepo, append_jsonl, read_jsonl, write_json

PAYLOAD_SCHEMA_VERSION = 1
ACTIONS = ("promote", "promote-supersede", "promote-tension", "add-evidence", "reject", "defer")
PROMOTING = ("promote", "promote-supersede", "promote-tension")  # the actions that write a canon record


class DecisionPayloadError(ValueError):
    """The decision payload as a whole is unusable; nothing was applied."""


@dataclass
class ApplyResult:
    applied: list[dict[str, Any]] = field(default_factory=list)  # log rows, outcome applied
    refused: list[dict[str, Any]] = field(default_factory=list)
    stale: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # decision ids already in the log
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"{len(self.applied)} applied, {len(self.refused)} refused, {len(self.stale)} stale, "
            f"{len(self.skipped)} already applied, {len(self.errors)} errors"
        )


def parse_payload(text: str) -> list[dict[str, Any]]:
    """The ``decisions`` list of a decision payload. Raises ``DecisionPayloadError``."""
    return parse_full_payload(text)[0]


def parse_full_payload(text: str) -> tuple[list[dict[str, Any]], list[Any]]:
    """The ``decisions`` and ``amendments`` lists of a decision payload (no ``amendments``: empty).
    Raises ``DecisionPayloadError``."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DecisionPayloadError(f"not JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DecisionPayloadError("payload must be a JSON object")
    if payload.get("schema") != PAYLOAD_SCHEMA_VERSION:
        raise DecisionPayloadError(f"unsupported schema {payload.get('schema')!r}; expected {PAYLOAD_SCHEMA_VERSION}")
    decisions = payload.get("decisions")
    if not isinstance(decisions, list):
        raise DecisionPayloadError("payload.decisions must be a list")
    amendments = payload.get("amendments")
    if amendments is None:
        amendments = []
    elif not isinstance(amendments, list):
        raise DecisionPayloadError("payload.amendments must be a list")
    return decisions, amendments


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _check(decision: dict[str, Any], entry: dict[str, Any]) -> str | None:
    """Why ``decision`` does not fit its queue ``entry``, or None when it does."""
    action = decision.get("action")
    if action not in entry["allowed"]:
        return f"action {action!r} is not allowed for {entry['id']} (allowed: {', '.join(entry['allowed'])})"
    if action in CONFLICT_ACTIONS:
        target = decision.get("target")
        if not target:
            return f"{action} needs a target"
        if target != entry["conflict"]["canon_id"]:
            return f"target {target} is not the canon record this nomination conflicts with ({entry['conflict']['canon_id']})"
    elif decision.get("target"):
        return f"{action} takes no target"
    if action == "promote-tension" and not _text(decision.get("qualifier")):
        return "promote-tension needs a qualifier"
    valid_from = decision.get("valid_from")
    if valid_from and not (isinstance(valid_from, str) and DATE_RE.match(valid_from)):
        return f"valid_from {valid_from!r} is not YYYY-MM-DD"
    about = decision.get("about")
    if about is not None:
        if action not in PROMOTING:
            return f"{action} takes no about"
        if not isinstance(about, list) or not all(isinstance(i, str) for i in about):
            return "about must be a list of ids"
        listed = {a["id"] for a in entry.get("about") or []}
        unknown = [i for i in about if i not in listed]
        if unknown:
            return f"about names {', '.join(unknown)}, which {entry['id']} is not linked to"
    return None


def _decided_at(value: Any) -> datetime | None:
    """``decided_at`` as an aware datetime (naive values are taken as UTC), or None when unparseable."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _curator_check(
    repo: OwnerRepo, principal: Principal, claim_ids: list[str], by_id: dict[str, dict[str, Any]]
) -> str | None:
    """Deciding a nomination is the partition curator's call: ``authorize`` ``promote`` on every evidence artifact."""
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    for cid in claim_ids:
        artifact = repo.get_artifact(by_id[cid]["evidence"]["artifact_id"]) if cid in by_id else None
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
        auth = authorize(principal, "promote", resource, context)
        if not auth.allowed:
            return f"decision denied, {auth.reason}"
    return None


def _block_for(block: NominationBlock, decision: dict[str, Any]) -> NominationBlock:
    """``block`` as if the curator had ticked ``decision`` in ``nominations.md``."""
    fields = dict(block.fields)
    fields["canonical wording"] = _text(decision.get("wording"))
    fields["valid from"] = _text(decision.get("valid_from"))
    fields["notes"] = _text(decision.get("notes"))
    if isinstance(decision.get("about"), list):
        fields["about"] = ", ".join(decision["about"])  # narrows the links, as deleting About: lines would
    return replace(block, fields=fields, checked=[decision["action"]], qualifier=_text(decision.get("qualifier")))


def _row(decision: dict[str, Any], outcome: str, detail: str) -> dict[str, Any]:
    return {
        "decision_id": decision.get("decision_id"),
        "nomination": decision.get("nomination"),
        "action": decision.get("action"),
        "outcome": outcome,
        "detail": detail,
        "applied_at": now_iso(),
    }


def apply_decisions(
    repo: OwnerRepo, decisions: list[dict[str, Any]], amendments: list[Any] | None = None
) -> ApplyResult:
    """Apply web decisions to the queue, and the curator's recipe edits. See the module docstring."""
    result = ApplyResult()
    logged = {r.get("decision_id") for r in read_jsonl(repo.applied_decisions_path)}
    already = {a.get("amendment_id") for a in amendments or [] if isinstance(a, dict)} & logged
    result.skipped.extend(sorted(i for i in already if isinstance(i, str)))
    recipe_rows, recipe_errors = apply_recipe_edits(repo, list(amendments or []), logged)
    result.errors.extend(recipe_errors)
    entity_decisions = [d for d in decisions if isinstance(d, dict) and d.get("subject") == "entity"]
    decisions = [d for d in decisions if not (isinstance(d, dict) and d.get("subject") == "entity")]
    entity_rows = _apply_entity_decisions(repo, entity_decisions, logged, result)
    rows: list[dict[str, Any]] = [*recipe_rows, *entity_rows]

    # Malformed entries are errors; the rest are grouped by nomination and the latest decided_at wins.
    latest: dict[str, dict[str, Any]] = {}
    for i, d in enumerate(decisions):
        if not isinstance(d, dict) or not isinstance(d.get("decision_id"), str) or not d["decision_id"]:
            result.errors.append(f"decision {i + 1}: missing decision_id")
            continue
        if d["decision_id"] in logged:
            result.skipped.append(d["decision_id"])
            continue
        logged.add(d["decision_id"])  # a repeated id in one payload is processed once
        problems = [k for k in ("nomination", "decided_by") if not isinstance(d.get(k), str) or not d[k].strip()]
        if d.get("action") not in ACTIONS:
            problems.append("action")
        if _decided_at(d.get("decided_at")) is None:
            problems.append("decided_at")
        if problems:
            # Logged, so a broken entry fails one run instead of every run after it.
            detail = f"malformed decision: missing or invalid {', '.join(problems)}"
            rows.append(_row(d, "refused", detail))
            result.errors.append(f"{d['decision_id']}: {detail}")
            continue
        current = latest.get(d["nomination"])
        if current is None or _decided_at(d["decided_at"]) >= _decided_at(current["decided_at"]):
            if current is not None:
                rows.append(_row(current, "refused", f"superseded by later decision {d['decision_id']}"))
            latest[d["nomination"]] = d
        else:
            rows.append(_row(d, "refused", f"superseded by later decision {current['decision_id']}"))

    queue = {n["id"]: n for n in build_queue(repo)["nominations"]}
    claims_by_id = {c["id"]: c for c in repo.claims()}
    file_blocks = (
        {b.nom_id: b for b in parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))}
        if repo.nominations_path.exists()
        else {}
    )

    # Validate each decision, then apply the valid ones in groups by deciding principal.
    by_actor: dict[str, list[tuple[dict[str, Any], NominationBlock]]] = {}
    for nom_id, d in latest.items():
        entry = queue.get(nom_id)
        if entry is None or nom_id not in file_blocks:
            rows.append(_row(d, "stale", f"{nom_id} is no longer pending"))
            continue
        problem = _check(d, entry) or _curator_check(
            repo, Principal(id=d["decided_by"], role="curator"), entry["claim_ids"], claims_by_id
        )
        if problem:
            rows.append(_row(d, "refused", problem))
            continue
        by_actor.setdefault(d["decided_by"], []).append((d, _block_for(file_blocks[nom_id], d)))

    for actor, items in by_actor.items():
        commit = commit_nominations(
            repo, principal=Principal(id=actor, role="curator"), actor=actor, blocks=[b for _, b in items]
        )
        promoted = {c["nomination_id"]: c for c in commit.promoted}
        merged = {line.split(" -> ")[0]: line.split(" -> ")[1] for line in commit.merged}
        for d, block in items:
            nom_id = block.nom_id
            errors = [e[len(nom_id) + 2 :] for e in commit.errors if e.startswith(f"{nom_id}: ")]
            if errors:
                rows.append(_row(d, "refused", "; ".join(errors)))
            elif nom_id in promoted:
                detail = f"promoted {promoted[nom_id]['id']}"
                if d["action"] == "promote-supersede":
                    detail += f", superseding {d['target']}"
                elif d["action"] == "promote-tension":
                    detail += f", in tension with {d['target']}"
                rows.append(_row(d, "applied", detail))
            elif nom_id in merged:
                rows.append(_row(d, "applied", f"evidence added to {merged[nom_id]}"))
            elif nom_id in commit.rejected:
                rows.append(_row(d, "applied", "rejected"))
            elif nom_id in commit.deferred:
                rows.append(_row(d, "applied", "deferred"))
            else:  # commit_nominations neither applied nor refused it; never expected
                rows.append(_row(d, "refused", "not applied"))

    if rows:
        append_jsonl(repo.applied_decisions_path, rows)
    for r in rows:
        {"applied": result.applied, "refused": result.refused, "stale": result.stale}[r["outcome"]].append(r)
    if not by_actor and repo.nominations_path.exists():
        write_queue(repo)  # nothing reached commit_nominations, which regenerates both files
    write_entity_queue(repo)
    return result


# --- entity decisions --------------------------------------------------------------------

ENTITY_ACTIONS_WEB = ("accept", "reject", "edit", "merge")


def _entity_row(decision: dict[str, Any], outcome: str, detail: str) -> dict[str, Any]:
    targets = decision.get("targets") if isinstance(decision.get("targets"), list) else [decision.get("target")]
    return {
        "decision_id": decision.get("decision_id"),
        "subject": "entity",
        "nomination": None,
        "targets": [t for t in targets if isinstance(t, str)],
        "action": decision.get("action"),
        "outcome": outcome,
        "detail": detail,
        "applied_at": now_iso(),
    }


def _apply_entity_decisions(
    repo: OwnerRepo, decisions: list[dict[str, Any]], logged: set[Any], result: ApplyResult
) -> list[dict[str, Any]]:
    """Validate web entity decisions, write them to ``staging/entity-decisions.jsonl`` and apply them."""
    from .entity_decisions import commit_entity_decisions
    from .entity_queue import build_entity_queue

    rows: list[dict[str, Any]] = []
    if not repo.profile:
        if decisions:
            result.errors.append("entity decisions arrived but brain.json names no profile")
        return rows
    pending = {e["id"]: e for e in build_entity_queue(repo)["proposals"]}
    proposals = {p["id"]: p for p in read_jsonl(repo.proposed_entities_path)}
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    accepted: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for i, d in enumerate(decisions):
        did = d.get("decision_id")
        if not isinstance(did, str) or not did:
            result.errors.append(f"entity decision {i + 1}: missing decision_id")
            continue
        if did in logged:
            result.skipped.append(did)
            continue
        logged.add(did)
        targets = d.get("targets") if isinstance(d.get("targets"), list) else [d.get("target")]
        targets = [t for t in targets if isinstance(t, str) and t]
        action = d.get("action")
        problems = [k for k in ("decided_by",) if not isinstance(d.get(k), str) or not d[k].strip()]
        if action not in ENTITY_ACTIONS_WEB:
            problems.append("action")
        if _decided_at(d.get("decided_at")) is None:
            problems.append("decided_at")
        if not targets:
            problems.append("target")
        if problems:
            detail = f"malformed decision: missing or invalid {', '.join(problems)}"
            rows.append(_entity_row(d, "refused", detail))
            result.errors.append(f"{did}: {detail}")
            continue
        gone = [t for t in targets if t not in pending]
        if gone:
            rows.append(_entity_row(d, "stale", f"no longer pending: {', '.join(gone)}"))
            continue
        bad = [t for t in targets if action not in pending[t]["allowed"]]
        if bad:
            rows.append(_entity_row(d, "refused", f"{action} is not allowed for {', '.join(bad)}"))
            continue
        principal = Principal(id=d["decided_by"].strip(), role="curator")
        denied = next(
            (
                auth.reason
                for t in targets
                if not (auth := authorize(principal, "promote", record_resource(proposals.get(t, {})), context)).allowed
            ),
            None,
        )
        if denied:
            rows.append(_entity_row(d, "refused", f"decision denied, {denied}"))
            continue
        line: dict[str, Any] = {
            "id": did,
            "decision": action,
            "curator": principal.id,
            "decided_at": d["decided_at"],
            **({"targets": targets} if len(targets) > 1 else {"target": targets[0]}),
        }
        if action == "edit":
            line["changes"] = d.get("changes") if isinstance(d.get("changes"), dict) else {}
        if action == "merge":
            line["into"] = d.get("into")
        if isinstance(d.get("note"), str) and d["note"].strip():
            line["note"] = d["note"].strip()
        accepted.append((d, line))

    if accepted:
        append_jsonl(repo.entity_decisions_path, [line for _, line in accepted])
    # Always run: decisions waiting on an endpoint from an earlier run are retried here.
    commit = commit_entity_decisions(repo, principal=Principal(id=repo.curator, role="curator"))
    resolutions: dict[str, list[dict[str, Any]]] = {}
    for r in read_jsonl(repo.entity_resolutions_path):
        resolutions.setdefault(str(r.get("decision_id")), []).append(r)
    waiting = " ".join(commit.waiting)
    for d, line in accepted:
        done = resolutions.get(line["id"], [])
        refused = [f"{r.get('target')}: {r.get('reason')}" for r in done if r.get("outcome") == "refused"]
        applied = [r for r in done if r.get("outcome") == "applied"]
        if refused:
            rows.append(_entity_row(d, "refused", "; ".join(refused)))
        elif line["id"] in waiting:
            rows.append(_entity_row(d, "applied", "recorded; waits for an endpoint to be accepted"))
        elif applied:
            rows.append(_entity_row(d, "applied", f"{line['decision']} {len(applied)} proposal(s)"))
        else:
            rows.append(_entity_row(d, "refused", "; ".join(commit.errors) or "not applied"))
    return rows


# --- recommendations ------------------------------------------------------------------

RECOMMEND_BATCH_SIZE = 15  # nominations per model call
RECOMMEND_SYSTEM = (
    "You advise a curator on pending canon nominations and return only JSON that matches the provided schema. "
    "You recommend; the curator decides."
)
_NULLABLE_TEXT = {"anyOf": [{"type": "string"}, {"type": "null"}]}
RECOMMEND_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["recommendations"],
    "properties": {
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["nomination", "action", "target", "qualifier", "wording", "reason"],
                "properties": {
                    "nomination": {"type": "string"},
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "target": _NULLABLE_TEXT,
                    "qualifier": _NULLABLE_TEXT,
                    "wording": _NULLABLE_TEXT,
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


def format_nominations(entries: list[dict[str, Any]]) -> str:
    out = []
    for n in entries:
        lines = [
            f"### {n['id']}",
            f"Candidate: {n['candidate']}",
            f"Evidence date: {n['valid_from'] or 'unknown'}",
            f"Concepts: {', '.join(n['concepts']) or 'none'}",
            "Evidence:",
        ]
        for ev in n["evidence"]:
            quote = " ".join(ev["quote"].split()) or "(no excerpt)"
            lines.append(f'- {ev["title"]} ({ev["date"]}) {ev["locator"]}: "{quote}"')
        if n["conflict"]:
            c = n["conflict"]
            lines.append(
                f'Possible {c["relation"]} with {c["canon_id"]} ("{" ".join(c["canon_statement"].split())}"): {c["reason"]}'
            )
        lines.append(f"Allowed actions: {', '.join(n['allowed'])}")
        out.append("\n".join(lines) + "\n")
    return "\n".join(out)


def _recommendation(item: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any] | None:
    """A model recommendation checked against its queue entry; None when it does not fit."""
    action = item.get("action")
    if action not in entry["allowed"]:
        return None
    target = entry["conflict"]["canon_id"] if action in CONFLICT_ACTIONS else None
    qualifier = (_text(item.get("qualifier")) or None) if action == "promote-tension" else None
    wording = (
        (_text(item.get("wording")) or None) if action in {"promote", "promote-supersede", "promote-tension"} else None
    )
    return {
        "action": action,
        "target": target,
        "qualifier": qualifier,
        "wording": wording,
        "reason": " ".join(str(item.get("reason") or "").split()),
    }


def recommend(
    repo: OwnerRepo, llm: LLM, *, failed: list[str], batch_size: int = RECOMMEND_BATCH_SIZE
) -> dict[str, Any]:
    """One model call per batch of pending nominations; writes and returns ``recommendations.json``.

    A recommendation for a nomination not in its batch, or with an action the
    queue does not allow, is dropped. A failed batch is recorded in ``failed``
    and its nominations get no recommendation.
    """
    entries = build_queue(repo)["nominations"]
    recommendations: dict[str, dict[str, Any]] = {}
    batches = [entries[i : i + batch_size] for i in range(0, len(entries), batch_size)]
    for n, batch in enumerate(batches, 1):
        shown = {e["id"]: e for e in batch}
        prompt = render(
            "recommend_nominations", owner=repo.owner, curator=repo.curator, nominations=format_nominations(batch)
        )
        try:
            raw = llm.complete_json(system=RECOMMEND_SYSTEM, user=prompt, schema=RECOMMEND_SCHEMA)
        except LLMError as exc:
            failed.append(f"recommendations batch {n}/{len(batches)}: {exc}")
            continue
        for item in raw.get("recommendations") or []:
            nom_id = item.get("nomination")
            if nom_id not in shown or nom_id in recommendations:
                continue
            rec = _recommendation(item, shown[nom_id])
            if rec is not None:
                recommendations[nom_id] = rec
    out = {"schema": PAYLOAD_SCHEMA_VERSION, "generated_at": now_iso(), "recommendations": recommendations}
    write_json(repo.recommendations_path, out)
    return out


__all__ = ["ApplyResult", "DecisionPayloadError", "apply_decisions", "parse_payload", "recommend"]
