"""Patterns inferred from a venue's own accepted specs (2026-10-08 amendment, VC-5).

A second path to canon, separate from nominations. Only a claim the curator
asserted and endorsed can be nominated; a regularity across twenty specs is
neither. So it is asked as a question instead:

- ``brain extract`` makes one model call over the partition's accepted specs
  (``prompts/propose_patterns.md``) whenever that set has changed. A pattern is
  kept only when at least ``BRAIN_PATTERN_MIN`` specs (default 3) support it.
  It lists its supporting specs and, separately, every exception. Patterns go
  to ``staging/patterns-proposed.jsonl`` and ``nominations/patterns.md``, never
  to ``nominations.md``. Nothing reaches canon here.
- ``brain commit-nominations`` applies the curator's dispositions:

    ## PATTERN-004
    Looks like: <statement>
    Supported by: <drink>, <drink>, <drink> (+4)
    Exceptions: <drink> | none
    Since: <date> (earliest supporting spec)
    Disposition:
    [ ] yes, that's a house rule
    [ ] yes, with a condition — Qualifier: ____
    [ ] no, that's a coincidence
    [ ] defer
    Canonical wording:
    Valid from:
    Notes:

  "Yes" writes a canon position with ``basis: inferred``, the supporting specs
  as evidence, the exceptions kept beside them, and the decision id. "Yes, with
  a condition" does the same and keeps the qualifier. "No" is recorded on the
  pattern, so the same pattern is never proposed again. An exception never
  blocks confirmation.

Dates: ``valid_from`` is the evidence date of the earliest supporting spec's
artifact, because the house was already doing it then; the curator may
override it with ``Valid from:``. ``promoted_at`` is the decision time. The two
are never conflated.

Only the partition's curator may decide: every decision passes ``authorize()``
for ``promote`` on each evidence artifact, with the partition's curator in the
context. Starters are never evidence: a spec sourced from anything but the
owner's own spec sheets is not shown to the model and cannot be cited.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from . import PATTERN_PROPOSER_VERSION
from .auth import Context, Principal, Resource, authorize
from .blocks import artifact_blocks, find_block
from .entities import alias_key, load_edges, load_entities, resolve, similar
from .ids import new_id, now_iso
from .llm import LLM, LLMError
from .nominations import CHECKBOX_RE, DATE_RE, queue_max
from .prompts import prompt_hash, render
from .specs import is_spec_source
from .store import OwnerRepo, append_jsonl, read_jsonl, write_jsonl

DEFAULT_PATTERN_MIN = 3
SHOWN_SUPPORT = 3  # supporting drinks named in a block before "(+n)"

PATTERN_SYSTEM = (
    "You notice regularities across a venue's accepted house specs that look like house rules, citing only the "
    "spec ids supplied, and return only JSON matching the schema."
)
PATTERNS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["patterns"],
    "properties": {
        "patterns": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["statement", "supporting", "exceptions", "reason"],
                "properties": {
                    "statement": {"type": "string"},
                    "supporting": {"type": "array", "items": {"type": "string"}},
                    "exceptions": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}

BLOCK_RE = re.compile(r"^## (PATTERN-\d{3,})\s*$", re.MULTILINE)
QUALIFIER_RE = re.compile(r"Qualifier:\s*(.*)$")
FIELDS = ("canonical wording", "valid from", "notes")

HEADER = """# House patterns — {owner}

Regularities noticed across your accepted specs. Each is a question: is this a house rule?
Tick exactly one box. `yes` makes it a canon position (inferred from the specs listed);
`yes, with a condition` does the same and keeps your `Qualifier:`; `no` means it is never
asked again; `defer` keeps it here. Exceptions are kept with the position and never block
it. `Canonical wording:` replaces the statement verbatim. `Valid from:` (YYYY-MM-DD)
overrides the date of the earliest supporting spec. Then run `brain commit-nominations`.

"""


def pattern_min() -> int:
    raw = os.environ.get("BRAIN_PATTERN_MIN", "")
    return int(raw) if raw.strip().isdigit() and int(raw) > 0 else DEFAULT_PATTERN_MIN


# --- the specs a pattern may cite --------------------------------------------------


@dataclass
class SpecView:
    id: str
    drink: str
    date: str
    evidence: list[dict[str, str]]
    uses: list[str] = field(default_factory=list)
    techniques: list[str] = field(default_factory=list)
    glassware: list[str] = field(default_factory=list)

    def line(self) -> str:
        return " | ".join(
            [
                self.id,
                self.drink,
                self.date,
                "; ".join(self.uses) or "-",
                ", ".join(self.techniques) or "-",
                ", ".join(self.glassware) or "-",
            ]
        )


def _artifact_resource(artifact: dict[str, Any] | None) -> Resource:
    if artifact is None:
        return Resource(owner=None, sensitivity="unknown")  # authorize denies an unresolvable resource
    return Resource(
        owner=artifact["owner"],
        sensitivity=artifact["sensitivity"],
        policies=tuple(artifact.get("policies") or []),
        publication_permission=artifact.get("publication_permission", False),
    )


def _amount(attrs: dict[str, Any]) -> str:
    amount = attrs.get("amount")
    if amount is None:
        return ""
    text = f"{amount:g}" if isinstance(amount, float) else str(amount)
    return f"{text} {attrs.get('unit') or ''}".strip() + " "


def accepted_specs(repo: OwnerRepo, principal: Principal) -> list[SpecView]:
    """Active spec entities from the owner's own spec sheets that the principal may retrieve, with their edges."""
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    entities = load_entities(repo, principal)
    views: dict[str, SpecView] = {}
    for e in entities.values():
        if e.get("status") != "active" or e.get("kind") != "spec":
            continue
        evidence, dates, ok = [], [], bool(e.get("sources"))
        for src in e.get("sources") or []:
            artifact = repo.get_artifact(str(src.get("artifact_id", "")))
            # Starters (and anything that is not the owner's own spec sheet) are never evidence for a pattern.
            if artifact is None or not is_spec_source(artifact) or artifact.get("type") != "spec-sheet":
                ok = False
                break
            if not authorize(principal, "retrieve", _artifact_resource(artifact), context).allowed:
                ok = False
                break
            if src.get("locator"):
                evidence.append({"artifact_id": artifact["id"], "locator": src["locator"], "spec_id": e["id"]})
                dates.append(artifact["evidence_date"])
        if ok and evidence:
            views[e["id"]] = SpecView(e["id"], e["label"], min(dates), evidence)
    for edge in load_edges(repo, principal).values():
        src, dst = resolve(entities, edge.get("from")), resolve(entities, edge.get("to"))
        if src is None or dst is None:
            continue
        rel = edge.get("rel")
        if rel == "has_spec" and dst["id"] in views:
            views[dst["id"]].drink = src["label"]
        elif src["id"] in views and rel == "uses":
            views[src["id"]].uses.append(_amount(edge.get("attrs") or {}) + dst["label"])
        elif src["id"] in views and rel == "uses_technique":
            views[src["id"]].techniques.append(dst["label"])
        elif src["id"] in views and rel == "served_in":
            views[src["id"]].glassware.append(dst["label"])
    return sorted(views.values(), key=lambda v: (v.date, v.drink, v.id))


# --- proposing ---------------------------------------------------------------------------


def _next_number(records: list[dict[str, Any]]) -> int:
    return 1 + max((int(r["pattern_id"].split("-", 1)[1]) for r in records if r.get("pattern_id")), default=0)


def _last_run(repo: OwnerRepo) -> list[str] | None:
    runs = [e for e in read_jsonl(repo.events_path) if e.get("event_type") == "pattern-propose"]
    return runs[-1].get("specs") if runs else None


def propose_patterns(
    repo: OwnerRepo,
    llm: LLM,
    *,
    principal: Principal,
    force: bool = False,
    warnings: list[str] | None = None,
    failed: list[str] | None = None,
) -> int:
    """One model call over the accepted specs, when they changed since the last call. Returns new patterns."""
    warnings = warnings if warnings is not None else []
    minimum = pattern_min()
    specs = accepted_specs(repo, principal)
    fingerprint = sorted(s.id for s in specs)
    if len(specs) < minimum or (not force and _last_run(repo) == fingerprint):
        return 0
    records = list(read_jsonl(repo.patterns_proposed_path))
    known = [f"- {r['statement']}" for r in records]
    prompt = render(
        "propose_patterns",
        owner=repo.owner,
        pattern_min=str(minimum),
        known="\n".join(known) or "(none)",
        specs="\n".join(f"- {s.line()}" for s in specs),
    )
    try:
        raw = llm.complete_json(system=PATTERN_SYSTEM, user=prompt, schema=PATTERNS_SCHEMA)
    except LLMError as exc:
        if failed is not None:
            failed.append(f"patterns: {exc}")  # not recorded, so the next run asks again
        return 0

    shown = {s.id: s for s in specs}
    keys = [alias_key(r["statement"]) for r in records]
    proposer = {
        "version": PATTERN_PROPOSER_VERSION,
        "prompt_hash": prompt_hash("propose_patterns"),
        "model": llm.model_name,
    }
    number = _next_number(records)
    new: list[dict[str, Any]] = []
    for item in raw.get("patterns") or []:
        statement = " ".join(str(item.get("statement", "")).split())
        supporting = list(dict.fromkeys(i for i in item.get("supporting") or [] if i in shown))
        exceptions = list(dict.fromkeys(i for i in item.get("exceptions") or [] if i in shown and i not in supporting))
        if not statement:
            continue
        if len(supporting) < minimum:
            warnings.append(f"pattern {statement[:60]!r}: {len(supporting)} supporting specs, fewer than {minimum}")
            continue
        key = alias_key(statement)
        if any(key == k or similar(key, k) for k in keys):
            continue  # already pending, confirmed, or answered "no": never proposed again
        keys.append(key)
        new.append(
            {
                "id": new_id("pattern"),
                "pattern_id": f"PATTERN-{number:03d}",
                "owner": repo.owner,
                "basis": "inferred",
                "statement": statement,
                "reason": " ".join(str(item.get("reason", "")).split()),
                "supporting": supporting,
                "exceptions": exceptions,
                "supporting_labels": [shown[i].drink for i in supporting],
                "exception_labels": [shown[i].drink for i in exceptions],
                "evidence": [ev for i in supporting for ev in shown[i].evidence],
                "exception_evidence": [ev for i in exceptions for ev in shown[i].evidence],
                "earliest": min(shown[i].date for i in supporting),
                "status": "pending",
                "decision": None,
                "canon_id": None,
                "proposer": proposer,
                "proposed_at": now_iso(),
            }
        )
        number += 1
    if new:
        append_jsonl(repo.patterns_proposed_path, new)
    repo.record_event(
        "pattern-propose",
        principal.id,
        specs=fingerprint,
        proposed=[r["pattern_id"] for r in new],
        model=llm.model_name,
    )
    write_patterns(repo)
    return len(new)


# --- the file ---------------------------------------------------------------------------


def _names(labels: list[str]) -> str:
    shown = ", ".join(labels[:SHOWN_SUPPORT])
    return shown + (f" (+{len(labels) - SHOWN_SUPPORT})" if len(labels) > SHOWN_SUPPORT else "")


def render_pattern_block(record: dict[str, Any]) -> str:
    lines = [
        f"## {record['pattern_id']}",
        f"Looks like: {record['statement']}",
        f"Supported by: {_names(record['supporting_labels'])}",
        f"Exceptions: {', '.join(record['exception_labels']) or 'none'}",
        f"Since: {record['earliest']} (earliest supporting spec)",
        "Disposition:",
        "[ ] yes, that's a house rule",
        "[ ] yes, with a condition — Qualifier: ____",
        "[ ] no, that's a coincidence",
        "[ ] defer",
        "Canonical wording:",
        "Valid from:",
        "Notes:",
        "",
    ]
    return "\n".join(lines)


@dataclass
class PatternBlock:
    pattern_id: str
    checked: list[str] = field(default_factory=list)
    qualifier: str = ""
    fields: dict[str, str] = field(default_factory=dict)
    raw: str = ""

    @property
    def disposition(self) -> str | None:
        """yes | condition | no | defer | None. Raises ValueError if several boxes are ticked."""
        if not self.checked:
            return None
        if len(set(self.checked)) > 1:
            raise ValueError(f"{self.pattern_id}: more than one disposition ticked ({', '.join(self.checked)})")
        return self.checked[0]


def _box(label: str) -> str | None:
    low = label.lower()
    if low.startswith("yes, with a condition"):
        return "condition"
    if low.startswith("yes"):
        return "yes"
    if low.startswith("no"):
        return "no"
    if low == "defer":
        return "defer"
    return None


def parse_patterns(text: str) -> list[PatternBlock]:
    from .conflicts import qualifier_text

    blocks: list[PatternBlock] = []
    matches = list(BLOCK_RE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        block = PatternBlock(pattern_id=m.group(1), raw=text[m.start() : end].rstrip() + "\n")
        current: str | None = None
        for line in text[m.end() : end].splitlines():
            stripped = line.strip()
            cb = CHECKBOX_RE.match(stripped)
            if cb:
                kind = _box(cb.group(2))
                if kind == "condition":
                    q = QUALIFIER_RE.search(cb.group(2))
                    block.qualifier = qualifier_text(q.group(1)) if q else ""
                if kind and cb.group(1) != " ":
                    block.checked.append(kind)
                current = None
                continue
            label, sep, value = stripped.partition(":")
            if sep and label.lower() in FIELDS:
                current = label.lower()
                block.fields[current] = value.strip()
            elif sep and label and not line.startswith((" ", "\t")):
                current = None
            elif current and stripped and not stripped.startswith("#"):
                block.fields[current] = (block.fields[current] + "\n" + line.rstrip()).strip()
        blocks.append(block)
    return blocks


def write_patterns(repo: OwnerRepo, keep: dict[str, str] | None = None) -> None:
    """Rewrite ``patterns.md``: pending patterns only, at most ``BRAIN_QUEUE_MAX``, open blocks kept verbatim."""
    if keep is None:
        keep = {}
        if repo.patterns_path.exists():
            keep = {b.pattern_id: b.raw for b in parse_patterns(repo.patterns_path.read_text(encoding="utf-8"))}
    pending = [r for r in read_jsonl(repo.patterns_proposed_path) if r.get("status") == "pending"]
    limit = queue_max()
    shown = [r for r in pending if r["pattern_id"] in keep]
    shown += [r for r in pending if r["pattern_id"] not in keep][: max(0, limit - len(shown))]
    shown.sort(key=lambda r: r["pattern_id"])
    if not shown and not repo.patterns_path.exists():
        return
    parts = [HEADER.format(owner=repo.owner)]
    parts += [(keep.get(r["pattern_id"]) or render_pattern_block(r)).rstrip("\n") + "\n\n" for r in shown]
    repo.patterns_path.parent.mkdir(parents=True, exist_ok=True)
    repo.patterns_path.write_text("".join(parts), encoding="utf-8")


# --- commit -----------------------------------------------------------------------------


@dataclass
class PatternCommitResult:
    confirmed: list[dict[str, Any]] = field(default_factory=list)  # canon rows written
    rejected: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _evidence_problem(repo: OwnerRepo, refs: list[dict[str, Any]]) -> str | None:
    for ev in refs:
        artifact = repo.get_artifact(str(ev.get("artifact_id", "")))
        if artifact is None:
            return f"evidence artifact {ev.get('artifact_id')} not found"
        if not is_spec_source(artifact) or artifact.get("type") != "spec-sheet":
            return f"{artifact['id']} is a {artifact.get('type')}, not the owner's own spec sheet"
        if find_block(artifact_blocks(repo.read_artifact_content(artifact["id"]), artifact), ev["locator"]) is None:
            return f"locator {ev['locator']} not found in {artifact['id']}"
    return None


def commit_patterns(repo: OwnerRepo, *, principal: Principal, actor: str | None = None) -> PatternCommitResult:
    """Apply the curator's dispositions in ``nominations/patterns.md``."""
    actor = actor or principal.id
    result = PatternCommitResult()
    if not repo.patterns_path.exists():
        return result
    records = list(read_jsonl(repo.patterns_proposed_path))
    by_pid = {r["pattern_id"]: r for r in records}
    # Only the partition's curator may decide a pattern: ``promote``, with the curator named in the context.
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    blocks = parse_patterns(repo.patterns_path.read_text(encoding="utf-8"))
    keep: dict[str, str] = {}
    canon_rows: list[dict[str, Any]] = []
    events: list[tuple[str, dict[str, Any]]] = []
    changed = False

    for block in blocks:
        keep[block.pattern_id] = block.raw
        try:
            disposition = block.disposition
        except ValueError as exc:
            result.errors.append(str(exc))
            continue
        if disposition is None:
            continue
        record = by_pid.get(block.pattern_id)
        if record is None:
            result.errors.append(f"{block.pattern_id}: no such pattern in {repo.patterns_proposed_path.name}")
            continue
        if record.get("status") != "pending":
            result.errors.append(f"{block.pattern_id}: already {record.get('status')}")
            keep.pop(block.pattern_id)
            continue
        refs = list(record.get("evidence") or [])
        denied = None
        for ref in refs:
            auth = authorize(principal, "promote", _artifact_resource(repo.get_artifact(ref["artifact_id"])), context)
            if not auth.allowed:
                denied = auth.reason
                break
        if denied or not refs:
            result.errors.append(f"{block.pattern_id}: decision denied, {denied or 'no evidence'}")
            continue
        notes = block.fields.get("notes", "").strip()
        decision = {
            "id": new_id("decision"),
            "disposition": disposition,
            "curator": principal.id,
            "decided_at": now_iso(),
            "applied_by": actor,
            "note": notes,
        }

        if disposition == "defer":
            keep[block.pattern_id] = render_pattern_block(record)  # back to an open question
            events.append(("pattern-defer", {"pattern_id": block.pattern_id, "decision_id": decision["id"]}))
            result.deferred.append(block.pattern_id)
            continue

        if disposition == "no":
            record.update(status="rejected", decision=decision)
            changed = True
            keep.pop(block.pattern_id)
            events.append(("pattern-reject", {"pattern_id": block.pattern_id, "decision_id": decision["id"]}))
            result.rejected.append(block.pattern_id)
            continue

        if disposition == "condition" and not block.qualifier:
            result.errors.append(f"{block.pattern_id}: a condition needs a Qualifier on that box")
            continue
        problem = _evidence_problem(repo, refs + list(record.get("exception_evidence") or []))
        if problem:
            result.errors.append(f"{block.pattern_id}: unsupported confirmation, {problem}")
            continue
        override = block.fields.get("valid from", "").strip()
        if override and not DATE_RE.match(override):
            result.errors.append(f"{block.pattern_id}: Valid from {override!r} is not YYYY-MM-DD")
            continue
        dates = [a["evidence_date"] for ref in refs if (a := repo.get_artifact(ref["artifact_id"]))]
        wording = block.fields.get("canonical wording", "").strip()
        row: dict[str, Any] = {
            "id": new_id("canon"),
            "owner": repo.owner,
            "type": "position",
            "basis": "inferred",
            "statement": wording or record["statement"],
            "evidence": [dict(ref) for ref in refs],
            "exceptions": [dict(ev) for ev in record.get("exception_evidence") or []],
            "concepts": [],
            # The earliest supporting spec: the house was already doing it then. Never the decision date.
            "valid_from": override or min(dates),
            "valid_from_source": "curator" if override else "evidence",
            "promoted_at": decision["decided_at"],
            "promoted_by": actor,
            "supersedes": None,
            "withdrawn_into": None,
            "status": "active",
            "pattern_id": block.pattern_id,
            "decision_id": decision["id"],
        }
        if disposition == "condition":
            row["qualifier"] = block.qualifier
        if notes:
            row["note"] = notes
        if actor != repo.curator:  # an admin decided on the curator's behalf (2026-11-25 amendment)
            row["promoted_as"] = "admin"
            row["on_behalf_of"] = repo.curator
        canon_rows.append(row)
        record.update(status="confirmed", decision=decision, canon_id=row["id"])
        changed = True
        keep.pop(block.pattern_id)
        events.append(
            (
                "pattern-confirm",
                {
                    "pattern_id": block.pattern_id,
                    "decision_id": decision["id"],
                    "canon_id": row["id"],
                    "valid_from": row["valid_from"],
                    "qualifier": row.get("qualifier"),
                },
            )
        )
        result.confirmed.append(row)

    if canon_rows:
        append_jsonl(repo.canon_positions_path, canon_rows)
    if changed:
        write_jsonl(repo.patterns_proposed_path, records)
    write_patterns(repo, keep)
    for event_type, payload in events:
        repo.record_event(event_type, actor, **payload)
    return result
