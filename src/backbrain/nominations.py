"""The nomination queue: ``nominations/nominations.md`` and ``brain commit-nominations``.

Eligibility is strict: a claim enters the queue only when ``asserted_by.id`` is the
partition's curator (``brain.json`` ``curator.id``; ``andy`` when it names none)
and ``stance == "endorsed"`` and no final resolution exists for it. Claims are
reconciled into clusters (one per distinct position) and only the most salient
clusters are queued; see the reconciliation section below. The
curator ticks one disposition box per nomination (promote / reject / defer), may
supply canonical wording, and may override ``Valid from``. The parser reads only
those fields. Rejections are recorded in ``resolutions.jsonl`` with their wording.

Block format (from the build brief):

    ## NOM-018
    Type: position
    Claim: claim_..., claim_...
    Candidate: <statement>
    Evidence:
    - <title> §<section> ¶<range>
    Related concepts:
    - <concept>
    Disposition:
    [ ] promote
    [ ] reject
    [ ] defer
    Canonical wording:
    Valid from:
    Notes:

Canon conflicts (2026-10-07 amendment): when a nomination is rendered it is
compared with the nearest active canon (``conflicts.py``). If the model proposes
a relation, the block gains a ``Conflict check:`` line before ``Disposition:``
and three more boxes naming that canon record:

    [ ] promote, superseding canon_…
    [ ] promote, in tension with canon_… — Qualifier: ____
    [ ] add as evidence to canon_…

``commit_nominations`` applies them, and also applies the curator's decisions
in ``nominations/conflicts.md`` (the canon audit).

Curate desk: every time ``nominations.md`` is written, ``nominations/queue.json``
is written beside it with the same pending nominations in machine-readable form
(see ``build_queue``). Decisions made on the web come back through
``curate.apply_decisions``, which applies them with ``commit_nominations``.

People phase 2 (2026-10-10): a block whose claims are linked to people or
organizations (``about.py``) lists them under ``About:``, one line each, after
``Related concepts:``. The curator may delete lines when ticking a box to drop a
link; a promotion carries the remaining links to the canon record's ``about``.
An id the claims are not linked to is refused. Without an ``About:`` field every
link the promoting principal may retrieve is carried.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from .about import AboutResolver, about_lines, curator_person, named_ids
from .auth import Context, Principal, Resource, Unauthorized, authorize
from .blocks import artifact_blocks, find_block, parse_locator
from .ids import new_id, now_iso
from .llm import LLM, LLMError
from .prompts import render
from .store import DEFAULT_CURATOR, OwnerRepo, append_jsonl, write_json, write_jsonl

FINAL_DECISIONS = {"promote", "reject", "merge-evidence"}
BLOCK_RE = re.compile(r"^## (NOM-\d{3,})\s*$", re.MULTILINE)
CHECKBOX_RE = re.compile(r"^\[([ xX*])\]\s*(.*?)\s*$")
_CANON = r"(canon_[0-9a-f]{12})"
# Disposition boxes, most specific first: (kind, pattern). Groups are the canon id and, for tension, the qualifier.
BOXES = (
    ("promote-supersede", re.compile(rf"^promote,\s*superseding\s+{_CANON}\b")),
    ("promote-tension", re.compile(rf"^promote,\s*in tension with\s+{_CANON}\b(?:.*?Qualifier:\s*(.*))?$")),
    ("add-evidence", re.compile(rf"^add as evidence to\s+{_CANON}\b")),
    ("promote", re.compile(r"^promote$")),
    ("reject", re.compile(r"^reject$")),
    ("defer", re.compile(r"^defer$")),
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FIELDS = (
    "type",
    "claim",
    "candidate",
    "evidence",
    "related concepts",
    "about",
    "conflict check",
    "disposition",
    "canonical wording",
    "valid from",
    "notes",
)
MERGE_THRESHOLD = 0.5

HEADER = """# Nominations — {owner}

Machine-nominated positions awaiting your decision. For each nomination tick exactly one
disposition box. `Canonical wording:` replaces the candidate statement verbatim if you fill
it in. `Valid from:` (YYYY-MM-DD) overrides the evidence date. A `Conflict check:` line means an
existing canon position may be related: you can promote superseding it, promote in tension
with it (fill in the `Qualifier:`), or add this evidence to it. Then run
`brain commit-nominations`. Rejections are kept in `resolutions.jsonl` as evidence. `About:`
lists who a nomination is about; delete a line when you tick a box to leave that link out of canon.

"""

_STOP = frozenset(
    "a an and the of to in on for with by as is are be that this it its or at from into than then".split()
)


def is_eligible(claim: dict[str, Any], curator: str = DEFAULT_CURATOR) -> bool:
    """Asserted by this partition's curator, and endorsed."""
    return (
        claim.get("type") == "position"
        and claim.get("status") in {"staged", "nominated"}
        and (claim.get("asserted_by") or {}).get("id") == curator
        and claim.get("stance") == "endorsed"
    )


def final_resolutions(repo: OwnerRepo) -> dict[str, dict[str, Any]]:
    return {r["claim_id"]: r for r in repo.resolutions() if r.get("decision") in FINAL_DECISIONS}


# --- reconciliation -----------------------------------------------------------
#
# Extraction is deliberately aggressive (v0.3 §11), so the queue must be
# conservative. Eligible claims are grouped into *clusters*, one per distinct
# position, persisted in ``staging/clusters.jsonl`` so regeneration is
# deterministic. A model does the grouping when one is available (one call over
# all not-yet-clustered claims); the lexical grouper is the offline fallback.
# Only the ``BRAIN_QUEUE_MAX`` most salient clusters (default 30) are rendered
# into ``nominations.md``; everything else stays staged and is never lost.

DEFAULT_QUEUE_MAX = 30
# Reconciliation answers for the whole corpus in one call: every eligible claim id
# it groups is echoed back, so the response scales with the claim count, not with
# the queue size. The 16k default truncates well before that (829 claims needed
# more), and truncation costs the whole call. The ceiling is not a cost - only
# tokens actually generated are billed - so it is set near the model's maximum.
RECONCILE_MAX_TOKENS = 96000
RECONCILE_SYSTEM = (
    "You reconcile extracted position claims into distinct positions and return only JSON "
    "that matches the provided schema."
)
RECONCILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["clusters"],
    "properties": {
        "clusters": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["statement", "claim_ids", "salience", "rationale"],
                "properties": {
                    "statement": {"type": "string"},
                    "claim_ids": {"type": "array", "items": {"type": "string"}},
                    # Structured outputs reject numeric bounds (minimum/maximum); the
                    # prompt asks for [0, 1] and ``_salience`` clamps whatever comes back.
                    "salience": {"type": "number"},
                    "rationale": {"type": "string"},
                },
            },
        }
    },
}


def queue_max() -> int:
    raw = os.environ.get("BRAIN_QUEUE_MAX", "")
    return int(raw) if raw.strip().isdigit() else DEFAULT_QUEUE_MAX


def _terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9'-]+", text.lower()) if w not in _STOP and len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def reconcile(claims: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Greedily group near-duplicate statements. The highest-confidence claim leads each group."""
    ordered = sorted(claims, key=lambda c: (-float(c.get("confidence", 0)), c["id"]))
    groups: list[tuple[set[str], list[dict[str, Any]]]] = []
    for claim in ordered:
        terms = _terms(claim["statement"])
        for lead_terms, members in groups:
            if _jaccard(lead_terms, terms) >= MERGE_THRESHOLD:
                members.append(claim)
                break
        else:
            groups.append((terms, [claim]))
    return [members for _, members in groups]


DEFAULT_SALIENCE = 0.5


def _salience(value: Any) -> float:
    """Coerce a model-supplied salience to a float in [0, 1].

    Non-numeric values (missing, ``None``, strings, booleans) fall back to
    ``DEFAULT_SALIENCE`` and out-of-range numbers are clamped, so nothing the
    model returns can outrank a real score.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_SALIENCE
    if value != value:  # NaN
        return DEFAULT_SALIENCE
    return max(0.0, min(1.0, float(value)))


def _cluster(
    members: list[dict[str, Any]], *, statement: str, salience: float, method: str, rationale: str = ""
) -> dict[str, Any]:
    return {
        "id": new_id("cluster"),
        "owner": members[0].get("owner"),
        "statement": statement,
        "claim_ids": [m["id"] for m in members],
        "salience": round(max(0.0, min(1.0, float(salience))), 3),
        "method": method,
        "rationale": rationale,
        "reconciled_at": now_iso(),
        "nomination_id": None,
    }


def lexical_clusters(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        _cluster(
            members,
            statement=members[0]["statement"],
            salience=max(float(m.get("confidence", 0)) for m in members),
            method="lexical",
        )
        for members in reconcile(claims)
    ]


def reconcile_with_model(llm: LLM, claims: list[dict[str, Any]], repo: OwnerRepo) -> list[dict[str, Any]]:
    """One model call groups ``claims`` into distinct positions with a salience score each.

    Claims the model leaves out become low-salience singletons so nothing is dropped.
    """
    titles: dict[str, tuple[str, str]] = {}
    lines = []
    for c in claims:
        aid = c["evidence"]["artifact_id"]
        if aid not in titles:
            a = repo.get_artifact(aid)
            titles[aid] = (a["title"], a["evidence_date"]) if a else (aid, "unknown date")
        title, date = titles[aid]
        concepts = ", ".join(c.get("concepts") or []) or "none"
        lines.append(f"- {c['id']} | {title} ({date}) | {c['statement']} | {concepts}")
    prompt = render("reconcile_positions", owner=repo.owner, curator_name=repo.curator_name, claims="\n".join(lines))
    raw = llm.complete_json(
        system=RECONCILE_SYSTEM, user=prompt, schema=RECONCILE_SCHEMA, max_tokens=RECONCILE_MAX_TOKENS
    )

    by_id = {c["id"]: c for c in claims}
    seen: set[str] = set()
    clusters: list[dict[str, Any]] = []
    for item in raw.get("clusters") or []:
        ids = [i for i in (item.get("claim_ids") or []) if i in by_id and i not in seen]
        if not ids:
            continue
        seen.update(ids)
        members = [by_id[i] for i in ids]
        statement = str(item.get("statement") or "").strip() or members[0]["statement"]
        clusters.append(
            _cluster(
                members,
                statement=statement,
                salience=_salience(item.get("salience")),
                method="model",
                rationale=str(item.get("rationale") or ""),
            )
        )
    for c in claims:
        if c["id"] not in seen:
            clusters.append(
                _cluster(
                    [c],
                    statement=c["statement"],
                    # Below anything the model scored, so an omission never outranks a judgment.
                    salience=min(0.25, float(c.get("confidence", 0)) * 0.5),
                    method="model-unassigned",
                )
            )
    return clusters


# --- rendering ------------------------------------------------------------------


def _next_nom_counter(claims: list[dict[str, Any]]) -> int:
    highest = 0
    for c in claims:
        nid = c.get("nomination_id")
        if nid and nid.startswith("NOM-"):
            highest = max(highest, int(nid[4:]))
    return highest + 1


def _display_locator(locator: str) -> str:
    """``§3¶1-2`` as ``§3 ¶1-2``; anything unparseable is returned as it is."""
    parsed = parse_locator(locator)
    if not parsed:
        return locator
    section, start, end = parsed
    rng = f"{start}" if start == end else f"{start}-{end}"
    return f"§{section} ¶{rng}"


def _evidence_line(repo: OwnerRepo, claim: dict[str, Any]) -> str:
    ev = claim["evidence"]
    artifact = repo.get_artifact(ev["artifact_id"])
    title = artifact["title"] if artifact else ev["artifact_id"]
    return f"- {title} {_display_locator(ev['locator'])} ({ev['artifact_id']})"


_PREPOSITION = {"supersede": "of", "duplicate": "of", "tension": "with"}


def render_block(
    repo: OwnerRepo,
    nom_id: str,
    members: list[dict[str, Any]],
    statement: str | None = None,
    conflict: dict[str, Any] | None = None,
    about: list[dict[str, Any]] | None = None,
) -> str:
    """One nomination block. ``conflict`` is a proposed relation with an active canon record
    (``{"relation", "canon_id", "statement", "reason"}``); without one the block is unchanged."""
    lead = members[0]
    concepts = sorted({c for m in members for c in (m.get("concepts") or [])})
    lines = [
        f"## {nom_id}",
        "Type: position",
        f"Claim: {', '.join(m['id'] for m in members)}",
        f"Candidate: {statement or lead['statement']}",
        "Evidence:",
        *[_evidence_line(repo, m) for m in members],
        "Related concepts:",
        *([f"- {c}" for c in concepts] or ["- (none mapped)"]),
        *about_lines(about or []),
    ]
    boxes = ["[ ] promote"]
    if conflict:
        cid, rel = conflict["canon_id"], conflict["relation"]
        quoted = " ".join(str(conflict["statement"]).split())
        lines.append(
            f'Conflict check: possible {rel} {_PREPOSITION.get(rel, "of")} {cid} ("{quoted}") — {conflict["reason"]}'
        )
        boxes += [
            f"[ ] promote, superseding {cid}",
            f"[ ] promote, in tension with {cid} — Qualifier: ____",
            f"[ ] add as evidence to {cid}",
        ]
    lines += [
        "Disposition:",
        *boxes,
        "[ ] reject",
        "[ ] defer",
        "Canonical wording:",
        "Valid from:",
        "Notes:",
        "",
    ]
    return "\n".join(lines) + "\n"


def _untouched(block: NominationBlock) -> bool:
    """True when the curator has not ticked or written anything in ``block`` yet."""
    return (
        not block.checked
        and not block.qualifier
        and not any(block.fields.get(k, "").strip() for k in ("canonical wording", "valid from", "notes"))
    )


def _check_conflicts(
    repo: OwnerRepo,
    llm: LLM | None,
    work: list[tuple[dict[str, Any], str, list[dict[str, Any]]]],
    *,
    principal: Principal | None,
    failed: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """Compare each queued nomination with its nearest active canon; return proposals by nomination id.

    The result of a check is persisted on its cluster (``conflict_check``) with
    the canon ids it was compared against, and reused until that shortlist
    changes. Without a model, stale checks are kept as they are and retried on
    the next run that has one. A failed batch leaves its clusters unchecked.
    """
    from .conflicts import Statement, label_pairs, nearest_canon, visible_canon

    if principal is None:
        return {}
    canon, _ = visible_canon(repo, principal)
    by_id = {c["id"]: c for c in canon}
    todo: list[tuple[dict[str, Any], str, list[dict[str, Any]], Statement]] = []
    for cl, nom_id, members in work:
        concepts = {c for m in members for c in (m.get("concepts") or [])}
        statement = cl.get("statement") or members[0]["statement"]
        near = nearest_canon(statement, concepts, canon)
        against = sorted(c["id"] for c in near)
        check = cl.get("conflict_check")
        if check is not None and check.get("against") == against:
            continue
        if not near:
            cl["conflict_check"] = {"against": [], "proposal": None}
        elif llm is not None:
            dates = [a["evidence_date"] for m in members if (a := repo.get_artifact(m["evidence"]["artifact_id"]))]
            todo.append((cl, nom_id, near, Statement(nom_id, statement, min(dates) if dates else "unknown")))
    if todo and llm is not None:
        pairs = [
            (Statement(c["id"], c["statement"], c["valid_from"]), nomination)
            for _, _, near, nomination in todo
            for c in near
        ]
        labels, unlabelled = label_pairs(
            llm,
            repo.owner,
            pairs,
            failed=failed if failed is not None else [],
            curator_name=repo.curator_name,
        )
        for cl, nom_id, near, _ in todo:
            keys = [frozenset((c["id"], nom_id)) for c in near]
            if any(k in unlabelled for k in keys):
                continue  # retried next run
            proposals = [
                {"canon_id": c["id"], **labels[k]}
                for c, k in zip(near, keys, strict=True)
                if k in labels and labels[k]["relation"] != "independent"
            ]
            proposals.sort(key=lambda p: (-p["confidence"], p["canon_id"]))
            cl["conflict_check"] = {
                "against": sorted(c["id"] for c in near),
                "proposal": proposals[0] if proposals else None,
                "checked_at": now_iso(),
            }

    out: dict[str, dict[str, Any]] = {}
    for cl, nom_id, _ in work:
        proposal = (cl.get("conflict_check") or {}).get("proposal")
        if proposal and proposal["canon_id"] in by_id:
            out[nom_id] = {**proposal, "statement": by_id[proposal["canon_id"]]["statement"]}
    return out


def write_nominations(
    repo: OwnerRepo,
    llm: LLM | None = None,
    *,
    limit: int | None = None,
    warnings: list[str] | None = None,
    failed: list[str] | None = None,
    principal: Principal | None = None,
) -> int:
    """Regenerate the queue from persisted clusters, reconciling any new claims first.

    With ``llm`` the model groups every claim not yet in a model cluster (replacing
    lexical fallback clusters); without it the lexical grouper handles new claims.
    The ``limit`` most salient clusters are rendered, each checked against the
    nearest active canon the ``principal`` may retrieve (see ``_check_conflicts``;
    failed model calls are appended to ``failed``). Blocks the curator has already
    touched are kept verbatim when their claim set is unchanged. ``nomination_id``
    is persisted on claims so numbering is stable across runs.
    """
    limit = queue_max() if limit is None else limit
    resolved = final_resolutions(repo)
    claims = repo.claims()
    existing: dict[str, NominationBlock] = {}
    if repo.nominations_path.exists():
        existing = {b.nom_id: b for b in parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))}
    eligible = {c["id"]: c for c in claims if c["id"] not in resolved and is_eligible(c, repo.curator)}

    live: list[dict[str, Any]] = []
    for cl in repo.clusters():
        cl["claim_ids"] = [i for i in cl["claim_ids"] if i in eligible]
        if cl["claim_ids"] and (llm is None or str(cl.get("method", "")).startswith("model")):
            live.append(cl)
    covered = {i for cl in live for i in cl["claim_ids"]}
    uncovered = [c for i, c in eligible.items() if i not in covered]
    if uncovered:
        if llm is not None:
            try:
                live.extend(reconcile_with_model(llm, uncovered, repo))
            except LLMError as exc:
                if warnings is not None:
                    warnings.append(
                        f"model reconciliation unavailable ({exc}); grouped {len(uncovered)} claims lexically"
                    )
                live.extend(lexical_clusters(uncovered))
        else:
            live.extend(lexical_clusters(uncovered))

    ranked = sorted(live, key=lambda cl: (-float(cl.get("salience", 0)), cl["id"]))
    selected = ranked[:limit] if limit >= 0 else ranked
    counter = _next_nom_counter(claims)
    changed = False
    selected_ids: set[str] = set()
    work: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []
    for cl in selected:
        members = [eligible[i] for i in cl["claim_ids"]]
        known = sorted({m["nomination_id"] for m in members if m.get("nomination_id")})
        nom_id = known[0] if known else f"NOM-{counter:03d}"
        if not known:
            counter += 1
        cl["nomination_id"] = nom_id
        for m in members:
            if m.get("nomination_id") != nom_id or m.get("status") != "nominated":
                m["nomination_id"], m["status"] = nom_id, "nominated"
                changed = True
        selected_ids.update(cl["claim_ids"])
        work.append((cl, nom_id, members))

    conflicts = _check_conflicts(repo, llm, work, principal=principal, failed=failed)
    about = AboutResolver(repo)  # the file is the curator's; links are shown as the curator may see them
    parts = [HEADER.format(owner=repo.owner)]
    for cl, nom_id, members in work:
        fresh = render_block(
            repo,
            nom_id,
            members,
            statement=cl.get("statement"),
            conflict=conflicts.get(nom_id),
            about=about.for_claims(members),
        )
        block = existing.get(nom_id)
        # Without a principal there is no conflict check to refresh, so existing blocks stay as they are.
        same = block is not None and set(block.claim_ids) == set(cl["claim_ids"])
        if block is not None and same and (principal is None or not _untouched(block)):
            parts.append(block.raw + "\n")
        else:
            parts.append(fresh)
    for cl in ranked:
        if cl["nomination_id"] and cl not in selected:
            cl["nomination_id"] = None
    for cid, c in eligible.items():
        if cid not in selected_ids and c.get("status") == "nominated":
            c["status"] = "staged"
            changed = True
    if changed:
        write_jsonl(repo.claims_path, claims)
    write_jsonl(repo.clusters_path, ranked)
    text = "".join(parts)
    repo.nominations_path.parent.mkdir(parents=True, exist_ok=True)
    repo.nominations_path.write_text(text, encoding="utf-8")
    write_queue(repo)
    from .entity_queue import write_entity_queue  # the entity proposals' queue travels with it

    write_entity_queue(repo)
    return len(BLOCK_RE.findall(text))


# --- parsing --------------------------------------------------------------------


@dataclass
class NominationBlock:
    nom_id: str
    fields: dict[str, str] = field(default_factory=dict)
    checked: list[str] = field(default_factory=list)
    raw: str = ""
    targets: dict[str, str] = field(default_factory=dict)  # box kind -> canon id named on that box
    qualifier: str = ""  # text after "Qualifier:" on the tension box, placeholder removed

    @property
    def target(self) -> str | None:
        """The canon id named on the ticked box, if it names one."""
        kind = self.disposition
        return self.targets.get(kind) if kind else None

    @property
    def claim_ids(self) -> list[str]:
        return [c.strip() for c in self.fields.get("claim", "").split(",") if c.strip()]

    @property
    def disposition(self) -> str | None:
        """'promote' | 'promote-supersede' | 'promote-tension' | 'add-evidence' | 'reject' | 'defer' | None.

        None means pending. Raises ValueError if several boxes are ticked."""
        if not self.checked:
            return None
        if len(set(self.checked)) > 1:
            raise ValueError(f"{self.nom_id}: more than one disposition ticked ({', '.join(self.checked)})")
        return self.checked[0]


def _box(label: str) -> tuple[str, str | None, str] | None:
    """(kind, canon id, qualifier) for a disposition box label, or None if it is not one."""
    from .conflicts import qualifier_text

    for kind, pattern in BOXES:
        m = pattern.match(label)
        if m:
            groups = m.groups()
            target = groups[0] if groups else None
            qualifier = qualifier_text(groups[1] or "") if len(groups) > 1 else ""
            return kind, target, qualifier
    return None


def parse_nominations(text: str) -> list[NominationBlock]:
    blocks: list[NominationBlock] = []
    matches = list(BLOCK_RE.finditer(text))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end]
        block = NominationBlock(nom_id=m.group(1), raw=text[m.start() : end].rstrip() + "\n")
        current: str | None = None
        for line in body.splitlines():
            cb = CHECKBOX_RE.match(line.strip())
            box = _box(cb.group(2)) if cb else None
            if cb and box:
                kind, target, qualifier = box
                if target:
                    block.targets[kind] = target
                if kind == "promote-tension":
                    block.qualifier = qualifier
                if cb.group(1) != " ":
                    block.checked.append(kind)
                continue
            label = line.split(":", 1)[0].strip().lower() if ":" in line else None
            if label in FIELDS and not line.startswith(("-", " ")):
                current = label
                block.fields[current] = line.split(":", 1)[1].strip()
                continue
            if current and line.strip() and not line.startswith("#"):
                block.fields[current] = (block.fields[current] + "\n" + line.rstrip()).strip()
        blocks.append(block)
    return blocks


# --- queue.json (curate desk) -------------------------------------------------------

QUEUE_SCHEMA_VERSION = 1
BASE_ACTIONS = ("promote", "reject", "defer")
CONFLICT_ACTIONS = ("promote-supersede", "promote-tension", "add-evidence")
CONFLICT_RE = re.compile(
    rf'^possible\s+(supersede|tension|duplicate)\s+(?:of|with)\s+{_CANON}\s+\("(.*)"\)\s+—\s+(.*)$', re.DOTALL
)


def _source_label(artifact: dict[str, Any]) -> str:
    """The source's URL when it has one, else the source system name."""
    source = artifact.get("source") or {}
    locator = str(source.get("locator") or "")
    return locator if locator.startswith(("http://", "https://")) else str(source.get("system") or "")


def _queue_conflict(block: NominationBlock, canon_by_id: dict[str, Any]) -> dict[str, Any] | None:
    """The conflict the block's boxes name, read from its ``Conflict check:`` line."""
    targets = {block.targets.get(k) for k in CONFLICT_ACTIONS} - {None}
    if len(targets) != 1:
        return None
    canon_id = targets.pop()
    line = block.fields.get("conflict check", "")
    m = CONFLICT_RE.match(line)
    relation, quoted, reason = (m.group(1), m.group(3), m.group(4).strip()) if m else ("tension", "", line)
    record = canon_by_id.get(canon_id)
    return {
        "relation": relation,
        "canon_id": canon_id,
        "canon_statement": record["statement"] if record else quoted,
        "reason": " ".join(reason.split()),
    }


def build_queue(repo: OwnerRepo) -> dict[str, Any]:
    """The pending nominations in ``nominations.md`` as the curate desk's ``queue.json``.

    Read from the file itself, so the queue lists exactly the blocks a commit
    would see. A block is left out if any of its claims is missing, already
    resolved, or not eligible (asserted by the curator and endorsed).
    ``valid_from`` is the evidence date a plain promote would use; a ``Valid
    from:`` typed into the file is not reflected, because web decisions carry
    their own.
    """
    queue: dict[str, Any] = {
        "schema": QUEUE_SCHEMA_VERSION,
        "generated_at": now_iso(),
        "owner": repo.owner,
        "nominations": [],
    }
    person = curator_person(repo)
    if person is not None:
        queue["curator_person"] = person
    if not repo.nominations_path.exists():
        return queue
    about = AboutResolver(repo)
    by_id = {c["id"]: c for c in repo.claims()}
    resolved = final_resolutions(repo)
    canon_by_id = {c["id"]: c for c in repo.canon_positions()}
    for block in parse_nominations(repo.nominations_path.read_text(encoding="utf-8")):
        members = [by_id.get(cid) for cid in block.claim_ids]
        if not members or any(m is None or m["id"] in resolved or not is_eligible(m, repo.curator) for m in members):
            continue
        evidence: list[dict[str, Any]] = []
        dates: list[str] = []
        for m in members:
            ev = m["evidence"]
            artifact = repo.get_artifact(ev["artifact_id"]) or {}
            date = str(artifact.get("evidence_date") or "")
            if date:
                dates.append(date)
            evidence.append(
                {
                    "artifact_id": ev["artifact_id"],
                    "title": artifact.get("title") or ev["artifact_id"],
                    "source": _source_label(artifact),
                    "date": date[:7],
                    "locator": _display_locator(ev["locator"]),
                    "quote": ev.get("quote") or "",
                }
            )
        conflict = _queue_conflict(block, canon_by_id)
        entry = {"about": links} if (links := about.for_claims(members)) else {}
        queue["nominations"].append(
            {
                **entry,
                "id": block.nom_id,
                "type": block.fields.get("type") or "position",
                "candidate": block.fields.get("candidate") or members[0]["statement"],
                "claim_ids": [m["id"] for m in members],
                "valid_from": min(dates) if dates else None,
                "concepts": sorted({c for m in members for c in (m.get("concepts") or [])}),
                "evidence": evidence,
                "conflict": conflict,
                "allowed": list(BASE_ACTIONS) + (list(CONFLICT_ACTIONS) if conflict else []),
            }
        )
    return queue


def write_queue(repo: OwnerRepo) -> dict[str, Any]:
    """Write ``queue.json``, unless only ``generated_at`` would change (so an idle hourly run commits nothing)."""
    queue = build_queue(repo)
    if repo.queue_path.exists():
        try:
            current = json.loads(repo.queue_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current = None
        if isinstance(current, dict) and {**current, "generated_at": None} == {**queue, "generated_at": None}:
            return current
    write_json(repo.queue_path, queue)
    return queue


# --- commit -----------------------------------------------------------------------


@dataclass
class CommitResult:
    promoted: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    merged: list[str] = field(default_factory=list)  # "NOM-… -> canon_…": evidence added to existing canon
    relations: list[dict[str, Any]] = field(default_factory=list)
    conflicts_applied: list[str] = field(default_factory=list)
    conflicts_deferred: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _validate_evidence(repo: OwnerRepo, claim: dict[str, Any]) -> str | None:
    ev = claim["evidence"]
    artifact = repo.get_artifact(ev["artifact_id"])
    if artifact is None:
        return f"evidence artifact {ev['artifact_id']} not found"
    blocks = artifact_blocks(repo.read_artifact_content(artifact["id"]), artifact)
    if find_block(blocks, ev["locator"]) is None:
        return f"locator {ev['locator']} not found in {artifact['id']}"
    return None


def commit_nominations(
    repo: OwnerRepo,
    *,
    principal: Principal,
    actor: str | None = None,
    blocks: list[NominationBlock] | None = None,
) -> CommitResult:
    """Apply ticked nomination blocks, then the canon audit, then regenerate the queue.

    ``blocks`` replaces the blocks read from ``nominations.md`` (the curate desk
    builds them from web decisions); the canon audit in ``conflicts.md`` is then
    left alone, since those decisions were not part of the request.
    """
    from .conflicts import active_target, apply_conflict_decisions, canon_access, make_relation, merge_evidence

    actor = actor or principal.id
    from_file = blocks is None
    result = CommitResult()
    canon = repo.canon_positions()
    canon_by_id = {c["id"]: c for c in canon}
    canon_changed = False
    if repo.nominations_path.exists():
        claims = repo.claims()
        by_id = {c["id"]: c for c in claims}
        resolved = final_resolutions(repo)
        context = Context(owner_scope=repo.owner, curator=repo.curator, admin=repo.admin)
        resolutions: list[dict[str, Any]] = []
        canon_rows: list[dict[str, Any]] = []

        if from_file:
            blocks = parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))
        for block in blocks or []:
            try:
                disposition = block.disposition
            except ValueError as exc:
                result.errors.append(str(exc))
                continue
            if disposition is None:
                continue
            members = [by_id.get(cid) for cid in block.claim_ids]
            if not members or any(m is None for m in members):
                result.errors.append(f"{block.nom_id}: references a claim that does not exist")
                continue
            members = [m for m in members if m is not None]
            if any(m["id"] in resolved for m in members):
                result.errors.append(f"{block.nom_id}: already resolved")
                continue
            wording = block.fields.get("canonical wording", "").strip()
            statement = wording or block.fields.get("candidate", "").strip() or members[0]["statement"]
            notes = block.fields.get("notes", "").strip()

            if disposition == "defer":
                repo.record_event(
                    "defer", actor, nomination_id=block.nom_id, claim_ids=[m["id"] for m in members], note=notes
                )
                result.deferred.append(block.nom_id)
                continue

            if disposition == "reject":
                for m in members:
                    resolutions.append(
                        {
                            "claim_id": m["id"],
                            "nomination_id": block.nom_id,
                            "decision": "reject",
                            "statement": statement,
                            "note": notes,
                            "resolved_by": actor,
                            "resolved_at": now_iso(),
                        }
                    )
                    m["status"] = "rejected"
                repo.record_event("reject", actor, nomination_id=block.nom_id, claim_ids=[m["id"] for m in members])
                result.rejected.append(block.nom_id)
                continue

            # Every other box promotes: each evidence reference must resolve, and the principal
            # must be allowed to promote each artifact.
            problems = [p for p in (_validate_evidence(repo, m) for m in members) if p]
            if problems:
                result.errors.append(f"{block.nom_id}: unsupported promotion, {'; '.join(problems)}")
                continue
            evidence: list[dict[str, str]] = []
            evidence_dates: list[str] = []
            denied = None
            for m in members:
                artifact = repo.get_artifact(m["evidence"]["artifact_id"])
                assert artifact is not None
                resource = Resource(
                    owner=artifact["owner"],
                    sensitivity=artifact["sensitivity"],
                    policies=tuple(artifact.get("policies") or []),
                    publication_permission=artifact.get("publication_permission", False),
                )
                auth = authorize(principal, "promote", resource, context)
                if not auth.allowed:
                    denied = auth.reason
                    break
                ref = {"artifact_id": artifact["id"], "locator": m["evidence"]["locator"], "claim_id": m["id"]}
                if not any(e["artifact_id"] == ref["artifact_id"] and e["locator"] == ref["locator"] for e in evidence):
                    evidence.append(ref)
                evidence_dates.append(artifact["evidence_date"])
            if denied:
                result.errors.append(f"{block.nom_id}: promotion denied, {denied}")
                continue
            override = block.fields.get("valid from", "").strip()
            if override and not DATE_RE.match(override):
                result.errors.append(f"{block.nom_id}: Valid from {override!r} is not YYYY-MM-DD")
                continue
            valid_from = override or min(evidence_dates)

            # Links to people and organizations go to canon with the promotion; the curator may only narrow them.
            links: list[str] = []
            if disposition != "add-evidence":
                resolver = AboutResolver(repo, principal)
                linked = [e["id"] for e in resolver.for_claims(members)]
                links = linked
                if "about" in block.fields:
                    # Ids written while a proposal was pending name its entity once it is accepted.
                    named = list(dict.fromkeys(resolver.current_id(i) for i in named_ids(block.fields["about"])))
                    unknown = [i for i in named if i not in linked]
                    if unknown:
                        result.errors.append(
                            f"{block.nom_id}: About names {', '.join(unknown)}, which these claims are not linked to"
                        )
                        continue
                    links = [i for i in linked if i in named]

            # The three conflict boxes name an existing canon record, which must be active and promotable.
            target = None
            if disposition in {"promote-supersede", "promote-tension", "add-evidence"}:
                target, problem = active_target(canon_by_id, block.target)
                if target is not None:
                    auth = canon_access(repo, principal, "promote", target)
                    if not auth.allowed:
                        target, problem = None, f"promotion denied, {auth.reason}"
                if target is None:
                    result.errors.append(f"{block.nom_id}: {problem}")
                    continue
            if disposition == "promote-supersede" and target is not None and str(target["valid_from"]) > valid_from:
                result.errors.append(
                    f"{block.nom_id}: cannot supersede {target['id']}: it is newer (valid_from {target['valid_from']}) "
                    f"than this nomination (valid_from {valid_from}). Direction comes from valid_from: tick plain "
                    f"promote and record the relation in the canon audit, or correct Valid from"
                )
                continue
            if disposition == "promote-tension" and not block.qualifier:
                result.errors.append(f"{block.nom_id}: a tension needs a Qualifier on the tension box")
                continue

            if disposition == "add-evidence":
                assert target is not None
                if wording:
                    result.errors.append(
                        f"{block.nom_id}: Canonical wording given, but adding evidence keeps {target['id']}'s "
                        f"statement unchanged; clear the wording or promote instead"
                    )
                    continue
                added = merge_evidence(target, evidence)
                canon_changed = True
                for m in members:
                    resolutions.append(
                        {
                            "claim_id": m["id"],
                            "nomination_id": block.nom_id,
                            "decision": "merge-evidence",
                            "canon_id": target["id"],
                            "statement": target["statement"],
                            "note": notes,
                            "resolved_by": actor,
                            "resolved_at": now_iso(),
                        }
                    )
                    m["status"] = "promoted"
                repo.record_event(
                    "merge-evidence",
                    actor,
                    nomination_id=block.nom_id,
                    into=target["id"],
                    claim_ids=[m["id"] for m in members],
                    evidence_added=added,
                    source="nomination",
                )
                result.merged.append(f"{block.nom_id} -> {target['id']}")
                continue

            row = {
                "id": new_id("canon"),
                "owner": repo.owner,
                "type": "position",
                "statement": statement,
                "evidence": evidence,
                "concepts": sorted({c for m in members for c in (m.get("concepts") or [])}),
                "valid_from": valid_from,
                "valid_from_source": "curator" if override else "evidence",
                "promoted_at": now_iso(),
                "promoted_by": actor,
                "supersedes": None,
                "withdrawn_into": None,
                "status": "active",
                "nomination_id": block.nom_id,
            }
            if notes:
                row["note"] = notes
            if links:
                row["about"] = links
            if actor != repo.curator:  # an admin decided on the curator's behalf (2026-11-25 amendment)
                row["promoted_as"] = "admin"
                row["on_behalf_of"] = repo.curator
            canon_rows.append(row)
            canon_by_id[row["id"]] = row
            for m in members:
                resolutions.append(
                    {
                        "claim_id": m["id"],
                        "nomination_id": block.nom_id,
                        "decision": "promote",
                        "canon_id": row["id"],
                        "statement": statement,
                        "note": notes,
                        "resolved_by": actor,
                        "resolved_at": now_iso(),
                    }
                )
                m["status"] = "promoted"
            repo.record_event(
                "promote",
                actor,
                nomination_id=block.nom_id,
                canon_id=row["id"],
                claim_ids=[m["id"] for m in members],
                valid_from=row["valid_from"],
                **({"about": links} if links else {}),
            )
            result.promoted.append(row)

            if target is not None:
                kind = "supersede" if disposition == "promote-supersede" else "tension"
                if kind == "supersede":
                    row["supersedes"] = target["id"]
                    target["status"] = "superseded"
                    canon_changed = True
                rel = make_relation(
                    repo,
                    kind,
                    target,
                    row,
                    actor=actor,
                    source="nomination",
                    reference=block.nom_id,
                    qualifier=block.qualifier or None,
                )
                result.relations.append(rel)
                detail = (
                    {"superseded": target["id"], "by": row["id"]}
                    if kind == "supersede"
                    else {"canon_ids": [rel["a"], rel["b"]], "qualifier": block.qualifier}
                )
                repo.record_event(
                    kind, actor, nomination_id=block.nom_id, relation_id=rel["id"], source="nomination", **detail
                )

        canon.extend(canon_rows)
        canon_changed = canon_changed or bool(canon_rows)
        if resolutions:
            append_jsonl(repo.resolutions_path, resolutions)
        if canon_rows or resolutions:
            write_jsonl(repo.claims_path, claims)

    # Decisions from the canon audit, applied to the same in-memory canon.
    if from_file:
        audit = apply_conflict_decisions(repo, canon, principal=principal, actor=actor)
        result.relations.extend(audit.relations)
        result.conflicts_applied = audit.applied
        result.conflicts_deferred = audit.deferred
        result.errors.extend(audit.errors)
        canon_changed = canon_changed or bool(audit.applied)

    if canon_changed:
        write_jsonl(repo.canon_positions_path, canon)
    if result.relations:
        append_jsonl(repo.relations_path, result.relations)
    if repo.nominations_path.exists():
        write_nominations(repo, principal=principal)
    return result


__all__ = [
    "Unauthorized",
    "build_queue",
    "commit_nominations",
    "is_eligible",
    "lexical_clusters",
    "parse_nominations",
    "reconcile",
    "reconcile_with_model",
    "write_nominations",
    "write_queue",
]
