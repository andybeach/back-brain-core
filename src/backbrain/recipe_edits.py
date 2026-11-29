"""The curator's recipe edits (2026-10-15 amendment): pre-approved spec corrections.

The curator fixes a drink's recipe in a consuming app (SipStir's "Edit" on a drink card). The app
never writes here: each edited drink goes out as one amendment in the ``amendments`` list of the
decision payload ``brain apply-decisions`` reads, beside ``decisions`` and never inside it::

    {"amendment_id": "...", "type": "recipe_edit", "action": "amend" | "revert", "pre_approved": true,
     "drink": {"key": "...", "name": "...", "origin": "codee", "ref": {...}},
     "spec": {"ingredients": ["..."], "method": "...", "glass": "...", "garnish": "...", "notes": "..."},
     "original": {...}, "edited_by": "andy", "edited_by_name": "Andy", "edited_at": "<ISO>"}

``spec`` is the whole spec to hold from now on (``revert``: every edit was undone and ``spec`` is
the original again), so applying one twice or out of order is harmless.

Each amendment is:

- skipped when its ``amendment_id`` is already in ``nominations/applied-decisions.jsonl``;
- refused when malformed, when the drink's origin is one this archive does not keep (``extra``,
  ``file``, ``saved``: those specs live in the app), or when ``authorize()`` denies ``promote`` to
  ``edited_by`` as curator on the record the spec lives in;
- stale when that record is no longer here (a merged-away or rejected spec, a removed artifact);
- otherwise applied: one row appended to ``canon/recipe-edits.jsonl`` holding the spec, the record
  it amends (``target``), ``valid_from`` (the edit's date: the evidence) and ``promoted_at`` (now:
  the archive event), and a ``recipe-edit`` event.

Where a drink's spec lives, by ``drink.origin``:

    codee    the accepted ``spec`` entity ``ref.spec_id`` (merges followed)
    library  the starter artifact ``ref.starter_id``
    house    the ``spec-sheet`` artifact whose source id is ``house_drinks:<ref.house_id>``
    essay    the artifact whose source locator is ``ref.url`` (or titled ``ref.essay``)

Artifacts are never rewritten: they stay the evidence of what the source said. The current spec of
a drink is its latest row in ``canon/recipe-edits.jsonl`` (``current_recipe_specs``). Every row is
logged in ``applied-decisions.jsonl`` with ``subject: recipe_edit``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from .auth import Context, Principal, authorize
from .entities import DEFAULT_SENSITIVITY, record_resource
from .ids import new_id, now_iso
from .store import OwnerRepo, append_jsonl, read_jsonl

ACTIONS = ("amend", "revert")
SPEC_FIELDS = ("method", "glass", "garnish", "notes")
APP_ORIGINS = ("extra", "file", "saved")  # kept in the consuming app, not in an archive


def _row(a: dict[str, Any], outcome: str, detail: str) -> dict[str, Any]:
    drink = a.get("drink") if isinstance(a.get("drink"), dict) else {}
    return {
        "decision_id": a.get("amendment_id"),
        "subject": "recipe_edit",
        "nomination": None,
        "drink": drink.get("key"),
        "action": a.get("action"),
        "outcome": outcome,
        "detail": detail,
        "applied_at": now_iso(),
    }


def _edited_at(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _spec_problem(spec: Any, name: str) -> str | None:
    if not isinstance(spec, dict):
        return f"{name} must be an object"
    lines = spec.get("ingredients")
    if not isinstance(lines, list) or not lines or not all(isinstance(x, str) and x.strip() for x in lines):
        return f"{name}.ingredients must be a non-empty list of lines"
    bad = [k for k in SPEC_FIELDS if not isinstance(spec.get(k, ""), str)]
    return f"{name}.{bad[0]} must be text" if bad else None


def _malformed(a: dict[str, Any]) -> str | None:
    """Why ``a`` is not a usable amendment, or None."""
    problems = []
    if a.get("type") != "recipe_edit":
        problems.append("type")
    if a.get("action") not in ACTIONS:
        problems.append("action")
    if a.get("pre_approved") is not True:
        problems.append("pre_approved")
    drink = a.get("drink")
    if (
        not isinstance(drink, dict)
        or not isinstance(drink.get("key"), str)
        or not drink["key"]
        or not isinstance(drink.get("origin"), str)
        or not isinstance(drink.get("ref", {}), dict)
    ):
        problems.append("drink")
    if not isinstance(a.get("edited_by"), str) or not a["edited_by"].strip():
        problems.append("edited_by")
    if _edited_at(a.get("edited_at")) is None:
        problems.append("edited_at")
    if problems:
        return f"malformed amendment: missing or invalid {', '.join(problems)}"
    return _spec_problem(a.get("spec"), "spec") or (
        _spec_problem(a["original"], "original") if a.get("original") is not None else None
    )


class _Finder:
    """Finds the record a drink's spec lives in, by origin."""

    def __init__(self, repo: OwnerRepo):
        self.repo = repo
        self._entities: dict[str, dict[str, Any]] | None = None
        self._artifacts: list[dict[str, Any]] | None = None

    def entity(self, eid: str, kind: str) -> dict[str, Any] | None:
        if self._entities is None:
            self._entities = {e["id"]: e for e in read_jsonl(self.repo.entities_path)}
        e, hops = self._entities.get(eid), 0
        while e and e.get("merged_into") and hops < 20:
            e, hops = self._entities.get(e["merged_into"]), hops + 1
        if not e or (e.get("status") or "active") != "active" or e.get("kind") != kind:
            return None
        return e

    def artifacts(self) -> list[dict[str, Any]]:
        if self._artifacts is None:
            self._artifacts = list(self.repo.iter_artifacts())
        return self._artifacts

    def find(self, origin: str, ref: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """(target kind, record) for the drink, or None when this archive no longer holds it."""
        if origin == "codee":
            spec = self.entity(str(ref.get("spec_id") or ""), "spec")
            return ("entity", spec) if spec else None
        if origin == "library":
            art = self.repo.get_artifact(str(ref.get("starter_id") or ""))
            return ("artifact", art) if art and art.get("type") == "starter" else None
        if origin == "house":
            native = f"house_drinks:{ref.get('house_id')}"
            hit = next(
                (
                    a
                    for a in self.artifacts()
                    if a.get("type") == "spec-sheet" and (a.get("source") or {}).get("native_id") == native
                ),
                None,
            )
            return ("artifact", hit) if hit else None
        if origin == "essay":
            url, title = ref.get("url"), ref.get("essay")
            hit = next((a for a in self.artifacts() if url and (a.get("source") or {}).get("locator") == url), None)
            hit = hit or next((a for a in self.artifacts() if title and a.get("title") == title), None)
            return ("artifact", hit) if hit else None
        return None


def apply_recipe_edits(
    repo: OwnerRepo, amendments: list[Any], logged: set[Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Apply ``amendments`` in order. Returns the log rows and the errors (malformed entries); an entry
    with no id is an error only, since there is nothing to log it under. ``logged`` gains each id seen."""
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    records: list[dict[str, Any]] = []
    finder = _Finder(repo)
    context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
    for i, a in enumerate(amendments):
        if not isinstance(a, dict) or not isinstance(a.get("amendment_id"), str) or not a["amendment_id"]:
            errors.append(f"amendment {i + 1}: missing amendment_id")
            continue
        aid = a["amendment_id"]
        if aid in logged:
            continue
        logged.add(aid)
        problem = _malformed(a)
        if problem:
            rows.append(_row(a, "refused", problem))  # logged, so it fails one run, not every run after
            errors.append(f"{aid}: {problem}")
            continue
        origin, ref = a["drink"]["origin"], a["drink"].get("ref") or {}
        if origin in APP_ORIGINS:
            rows.append(_row(a, "refused", f"a {origin} drink's spec is kept in the app, not in this archive"))
            continue
        found = finder.find(origin, ref)
        if found is None:
            rows.append(_row(a, "stale", f"the {origin} record for {a['drink']['key']} is no longer in this archive"))
            continue
        kind, record = found
        auth = authorize(Principal(id=a["edited_by"], role="curator"), "promote", record_resource(record), context)
        if not auth.allowed:
            rows.append(_row(a, "refused", f"amendment denied, {auth.reason}"))
            continue
        edited_at = _edited_at(a["edited_at"])
        assert edited_at is not None  # checked by _malformed
        record_id = new_id("recipe_edit")
        records.append(
            {
                "id": record_id,
                "owner": repo.owner,
                "amendment_id": aid,
                "action": a["action"],
                "drink": {k: a["drink"][k] for k in ("key", "name", "origin", "ref") if k in a["drink"]},
                "target": {"kind": kind, "id": record["id"]},
                "spec": a["spec"],
                "original": a.get("original"),
                "asserted_by": a["edited_by"],
                "edited_by_name": a.get("edited_by_name") or "",
                "valid_from": edited_at.date().isoformat(),
                "promoted_at": now_iso(),
                "sensitivity": record.get("sensitivity", DEFAULT_SENSITIVITY),
            }
        )
        repo.record_event(
            "recipe-edit",
            a["edited_by"],
            amendment_id=aid,
            recipe_edit_id=record_id,
            drink=a["drink"]["key"],
            target=record["id"],
            action=a["action"],
        )
        verb = "reverted" if a["action"] == "revert" else "amended"
        rows.append(_row(a, "applied", f"{verb} {a['drink'].get('name') or a['drink']['key']} ({record['id']})"))
    if records:
        append_jsonl(repo.recipe_edits_path, records)
    return rows, errors


def current_recipe_specs(repo: OwnerRepo) -> dict[str, dict[str, Any]]:
    """The latest recipe-edit row per drink key: the spec the curator holds now."""
    out: dict[str, dict[str, Any]] = {}
    for r in read_jsonl(repo.recipe_edits_path):
        out[r["drink"]["key"]] = r
    return out
