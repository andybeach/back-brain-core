"""Canon conflicts (2026-10-07 amendment). Every canon record here is synthetic."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from backbrain.auth import Principal
from backbrain.conflicts import (
    Statement,
    apply_conflict_decisions,
    candidate_pairs,
    label_pairs,
    nearest_canon,
    parse_conflicts,
    run_canon_audit,
)
from backbrain.connect import connect_note, gather_candidates
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from backbrain.nominations import commit_nominations, parse_nominations, write_nominations
from backbrain.store import read_jsonl, write_jsonl
from tests.test_position_attribution import FAKE_EXTRACTION

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")
DELEGATE = Principal(id="helper", role="delegate")

REBUILD = "concept:rebuild-over-repair"
SWITCH = "concept:switching-costs"


def _canon(n: int, statement: str, valid_from: str, concepts=(), *, aid: str, locator: str = "§1¶1", **extra):
    rec = {
        "id": f"canon_{n:012x}",
        "owner": "test-owner",
        "type": "position",
        "statement": statement,
        "evidence": [{"artifact_id": aid, "locator": locator}],
        "concepts": list(concepts),
        "valid_from": valid_from,
        "valid_from_source": "evidence",
        "promoted_at": "2026-09-01T00:00:00+00:00",
        "promoted_by": "andy",
        "supersedes": None,
        "status": "active",
    }
    rec.update(extra)
    return rec


def _artifact_id(repo, steelman_source) -> str:
    ingest_directory(repo, steelman_source)
    return next(repo.iter_artifacts())["id"]


def _labels(*rows):
    return {
        "labels": [{"a": a, "b": b, "relation": r, "reason": f"{r} reason", "confidence": c} for a, b, r, c in rows]
    }


def _events(repo, kind):
    return [e for e in read_jsonl(repo.events_path) if e["event_type"] == kind]


# --- shortlisting ------------------------------------------------------------------


def test_candidate_pairs_shares_concepts_or_overlaps_and_respects_status_and_decisions():
    old = _canon(1, "Stir spirit-forward drinks.", "2025-01-01", [REBUILD], aid="art_x")
    new = _canon(2, "Shake everything, always.", "2026-01-01", [REBUILD], aid="art_x")
    lexical_a = _canon(3, "Dilution matters more than temperature in stirred drinks.", "2025-06-01", aid="art_x")
    lexical_b = _canon(4, "Dilution matters more than temperature in stirred drinks today.", "2024-06-01", aid="art_x")
    unrelated = _canon(5, "Glassware should be chilled.", "2025-02-01", [SWITCH], aid="art_x")
    gone = _canon(6, "Shake everything.", "2023-01-01", [REBUILD], aid="art_x", status="superseded")

    pairs = candidate_pairs([new, old, lexical_a, lexical_b, unrelated, gone])
    ids = {(o["id"], n["id"]) for o, n in pairs}
    # Older first by valid_from, regardless of input order or id.
    assert ids == {(old["id"], new["id"]), (lexical_b["id"], lexical_a["id"])}

    # A record is never paired with itself, even when it appears twice.
    assert candidate_pairs([old, dict(old)]) == []
    # Decided pairs are skipped in either order.
    decided = {frozenset((new["id"], old["id"]))}
    assert {(o["id"], n["id"]) for o, n in candidate_pairs([old, new, lexical_a, lexical_b], decided)} == {
        (lexical_b["id"], lexical_a["id"])
    }


def test_nearest_canon_keeps_five_active_positions_ranked_by_shared_concepts():
    records = [_canon(i, f"Position number {i}.", "2025-01-01", [REBUILD], aid="art_x") for i in range(1, 8)]
    records.append(_canon(20, "Position with both.", "2025-01-01", [REBUILD, SWITCH], aid="art_x"))
    records.append(_canon(21, "Inactive one.", "2025-01-01", [REBUILD, SWITCH], aid="art_x", status="withdrawn"))
    near = nearest_canon("A new nomination.", {REBUILD, SWITCH}, records)
    assert len(near) == 5
    assert near[0]["id"] == "canon_000000000014"
    assert all(c["status"] == "active" for c in near)
    assert nearest_canon("Nothing in common at all.", set(), records) == []


# --- labeller ------------------------------------------------------------------------


def test_labeller_drops_unshown_citations_and_records_failures():
    a, b, c = (Statement(f"canon_00000000000{i}", f"statement {i}", "2025-01-0" + str(i)) for i in (1, 2, 3))
    llm = FakeLLM(
        [
            _labels(
                (a.id, b.id, "supersede", 0.8),
                (a.id, "canon_999999999999", "duplicate", 0.9),  # not shown: dropped
                (a.id, c.id, "tension", 0.9),  # shown, but in another batch: dropped
                (b.id, a.id, "duplicate", 0.1),  # repeats a pair already labelled: dropped
            )
        ]
    )
    failed: list[str] = []
    labels, unlabelled = label_pairs(llm, "test-owner", [(a, b), (a, c)], failed=failed, batch_size=1)
    assert labels == {
        frozenset((a.id, b.id)): {"relation": "supersede", "reason": "supersede reason", "confidence": 0.8}
    }
    # The second batch had no response: its failure is recorded and its pair left for the next run.
    assert len(llm.calls) == 2 and len(failed) == 1 and "batch 2/2" in failed[0]
    assert unlabelled == {frozenset((a.id, c.id))}
    assert "statement 1" in llm.calls[0]["user"] and "statement 3" not in llm.calls[0]["user"]


# --- nomination-time check ---------------------------------------------------------------


def _extract_with_canon(repo, steelman_source, canon, labels=None):
    aid = _artifact_id(repo, steelman_source)
    records = [r(aid) if callable(r) else r for r in canon]
    write_jsonl(repo.canon_positions_path, records)
    responses = [FAKE_EXTRACTION, {"clusters": []}]
    if labels is not None:
        responses.append(labels(records) if callable(labels) else labels)
    result = extract_all(repo, FakeLLM(responses), principal=AGENT)
    return aid, records, result


def _older(aid):
    return _canon(1, "Repair the pipeline; never rebuild.", "2024-01-01", [REBUILD], aid=aid, locator="§2¶1")


def _newer(aid):
    return _canon(2, "Rebuilding is always too risky.", "2026-01-01", [REBUILD], aid=aid, locator="§2¶2")


def _label_nom(relation, confidence=0.8, target=1):
    return lambda records: _labels((f"canon_{target:012x}", "NOM-001", relation, confidence))


def test_nomination_block_gains_conflict_check_and_boxes(repo, steelman_source):
    _, records, result = _extract_with_canon(repo, steelman_source, [_older], _label_nom("supersede"))
    assert not result.failed
    text = repo.nominations_path.read_text(encoding="utf-8")
    cid = records[0]["id"]
    assert (
        f'Conflict check: possible supersede of {cid} ("Repair the pipeline; never rebuild.") — supersede reason\n'
        f"Disposition:\n[ ] promote\n[ ] promote, superseding {cid}\n"
        f"[ ] promote, in tension with {cid} — Qualifier: ____\n[ ] add as evidence to {cid}\n[ ] reject\n[ ] defer\n"
    ) in text
    block = parse_nominations(text)[0]
    assert block.disposition is None and block.targets["promote-supersede"] == cid
    assert block.fields["related concepts"].startswith("- concept:")  # the check line is its own field
    # The check persists: regenerating without a model renders the same file.
    write_nominations(repo, principal=CURATOR)
    assert repo.nominations_path.read_text(encoding="utf-8") == text


def test_no_proposed_relation_shows_nothing(repo, steelman_source):
    _extract_with_canon(repo, steelman_source, [_older], _label_nom("independent"))
    text = repo.nominations_path.read_text(encoding="utf-8")
    assert "\nConflict check:" not in text and "[ ] promote\n[ ] reject\n[ ] defer" in text


def test_failed_check_is_recorded_and_retried(repo, steelman_source):
    _, records, result = _extract_with_canon(repo, steelman_source, [_older])  # no labelling response queued
    assert any("canon conflicts" in f for f in result.failed)
    assert "\nConflict check:" not in repo.nominations_path.read_text(encoding="utf-8")
    again = extract_all(repo, FakeLLM([_labels((records[0]["id"], "NOM-001", "tension", 0.7))]), principal=AGENT)
    assert not again.failed
    assert "Conflict check: possible tension with" in repo.nominations_path.read_text(encoding="utf-8")


def test_parser_reads_new_boxes_and_qualifier():
    text = (
        "## NOM-004\nType: position\nClaim: claim_000000000001\nCandidate: x\n"
        'Conflict check: possible tension with canon_00000000000a ("y") — z\n'
        "Disposition:\n[ ] promote\n[ ] promote, superseding canon_00000000000a\n"
        "[x] promote, in tension with canon_00000000000a — Qualifier: in stirred drinks\n"
        "[ ] add as evidence to canon_00000000000a\n[ ] reject\n[ ] defer\nCanonical wording:\nValid from:\nNotes:\n"
    )
    block = parse_nominations(text)[0]
    assert block.disposition == "promote-tension"
    assert block.target == "canon_00000000000a"
    assert block.qualifier == "in stirred drinks"
    assert block.fields["conflict check"].startswith("possible tension")


# --- commit paths -------------------------------------------------------------------------


def _tick(repo, box: str, **fields: str) -> None:
    text = repo.nominations_path.read_text(encoding="utf-8")
    assert f"[ ] {box}" in text, box
    text = text.replace(f"[ ] {box}", f"[x] {box}", 1)
    for label, value in fields.items():
        text = re.sub(rf"^{label}:.*$", f"{label}: {value}", text, count=1, flags=re.MULTILINE)
    repo.nominations_path.write_text(text, encoding="utf-8")


def test_promote_superseding(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("supersede"))
    old_id = records[0]["id"]
    _tick(repo, f"promote, superseding {old_id}")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors, result.errors
    canon = {c["id"]: c for c in repo.canon_positions()}
    new = result.promoted[0]
    assert canon[new["id"]]["supersedes"] == old_id and canon[new["id"]]["status"] == "active"
    assert canon[old_id]["status"] == "superseded" and canon[old_id]["statement"] == records[0]["statement"]
    rel = repo.relations()[0]
    assert (rel["kind"], rel["a"], rel["b"], rel["source"]) == ("supersede", old_id, new["id"], "nomination")
    assert _events(repo, "supersede")[0]["superseded"] == old_id


def test_promote_superseding_a_newer_position_is_refused(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_newer], _label_nom("supersede", target=2))
    _tick(repo, f"promote, superseding {records[0]['id']}")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.promoted and "is newer (valid_from 2026-01-01)" in result.errors[0]
    assert repo.canon_positions() == records and not repo.relations()
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))[0].disposition == "promote-supersede"


def test_promote_in_tension_needs_a_qualifier(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("tension"))
    cid = records[0]["id"]
    _tick(repo, f"promote, in tension with {cid}")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.promoted and "needs a Qualifier" in result.errors[0]

    text = repo.nominations_path.read_text(encoding="utf-8")
    text = text.replace("— Qualifier: ____", "— Qualifier: only when the code is unreadable")
    repo.nominations_path.write_text(text, encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors, result.errors
    assert {c["status"] for c in repo.canon_positions()} == {"active"}
    rel = repo.relations()[0]
    # The nomination's evidence (2025-03-02) is newer than the canon record (2024-01-01).
    assert (rel["kind"], rel["a"], rel["b"]) == ("tension", cid, result.promoted[0]["id"])
    assert rel["qualifier"] == "only when the code is unreadable"
    assert _events(repo, "tension")


def test_add_as_evidence(repo, steelman_source):
    aid, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("duplicate"))
    cid = records[0]["id"]
    _tick(repo, f"add as evidence to {cid}")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors and not result.promoted and result.merged == [f"NOM-001 -> {cid}"]
    canon = repo.canon_positions()
    assert len(canon) == 1 and canon[0]["statement"] == records[0]["statement"]
    assert [(e["artifact_id"], e["locator"]) for e in canon[0]["evidence"]] == [(aid, "§2¶1"), (aid, "§3¶1")]
    assert repo.resolutions()[0]["decision"] == "merge-evidence"
    assert _events(repo, "merge-evidence")[0]["into"] == cid
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("state", ["missing", "superseded"])
def test_conflict_box_target_must_exist_and_be_active(repo, steelman_source, state):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("supersede"))
    cid = records[0]["id"]
    if state == "missing":
        write_jsonl(repo.canon_positions_path, [])
    else:
        write_jsonl(repo.canon_positions_path, [{**records[0], "status": "superseded"}])
    _tick(repo, f"promote, superseding {cid}")
    result = commit_nominations(repo, principal=CURATOR)
    expected = "does not exist" if state == "missing" else "is superseded, not active"
    assert not result.promoted and expected in result.errors[0]


def test_agent_cannot_apply_conflict_boxes(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("supersede"))
    _tick(repo, f"promote, superseding {records[0]['id']}")
    result = commit_nominations(repo, principal=AGENT)
    assert not result.promoted and "denied" in result.errors[0]
    assert repo.canon_positions() == records


# --- the audit ------------------------------------------------------------------------------


def _audit_canon(aid):
    return [
        _canon(1, "Stir spirit-forward drinks.", "2025-01-01", [REBUILD], aid=aid, locator="§1¶1"),
        _canon(2, "Shake spirit-forward drinks.", "2026-01-01", [REBUILD], aid=aid, locator="§2¶1"),
        _canon(3, "Stirring is right for spirit-forward drinks.", "2025-06-01", [REBUILD], aid=aid, locator="§2¶2"),
        _canon(4, "Chill the glass first.", "2024-01-01", [SWITCH], aid=aid, locator="§3¶1"),
        _canon(5, "Chilled glassware matters.", "2026-02-01", [SWITCH], aid=aid, locator="§3¶2"),
    ]


def _audit_labels(n):
    c = [f"canon_{i:012x}" for i in range(n + 1)]
    return _labels(
        (c[1], c[2], "supersede", 0.9),
        (c[1], c[3], "duplicate", 0.6),
        (c[3], c[2], "tension", 0.95),
        (c[4], c[5], "independent", 0.8),
    )


def _setup_audit(repo, steelman_source):
    aid = _artifact_id(repo, steelman_source)
    write_jsonl(repo.canon_positions_path, _audit_canon(aid))
    return aid


def test_audit_writes_ordered_blocks_and_never_edits_canon(repo, steelman_source):
    _setup_audit(repo, steelman_source)
    before = repo.canon_positions_path.read_bytes()
    llm = FakeLLM([_audit_labels(5)])
    result = run_canon_audit(repo, llm, principal=AGENT)
    assert not result.failed and len(llm.calls) == 1
    assert (result.candidates, result.labelled, result.shown, result.queued) == (4, 4, 3, 0)
    text = repo.conflicts_path.read_text(encoding="utf-8")
    blocks = parse_conflicts(text)
    # Duplicates, then supersedes, then tensions; independent pairs are not shown.
    assert [b.proposed for b in blocks] == ["duplicate", "supersede", "tension"]
    first = blocks[0]
    assert (first.older, first.newer) == ("canon_000000000001", "canon_000000000003")
    assert 'Older: canon_000000000001 (valid_from 2025-01-01) "Stir spirit-forward drinks."' in text
    assert "Why: duplicate reason" in text
    assert "[ ] tension — Qualifier: ____\n[ ] duplicate (merge evidence into older)\n[ ] not a conflict\n" in text
    assert repo.canon_positions_path.read_bytes() == before
    event = _events(repo, "audit")[0]
    assert event["shown"] == 3 and "Stir" not in json.dumps(event)


def test_audit_cap_queue_continuation_and_idempotent_rerun(repo, steelman_source):
    _setup_audit(repo, steelman_source)
    result = run_canon_audit(repo, FakeLLM([_audit_labels(5)]), principal=CURATOR, limit=1)
    assert (result.shown, result.queued) == (1, 2)
    text = repo.conflicts_path.read_text(encoding="utf-8")
    assert [b.proposed for b in parse_conflicts(text)] == ["duplicate"]

    # A rerun asks the model nothing and duplicates nothing.
    idle = FakeLLM([])
    again = run_canon_audit(repo, idle, principal=CURATOR, limit=1)
    assert not idle.calls and not again.failed and again.labelled == 0
    assert repo.conflicts_path.read_text(encoding="utf-8") == text

    # Deciding the open block lets the next run continue the queue, still without a model call.
    repo.conflicts_path.write_text(text.replace("[ ] defer", "[x] defer"), encoding="utf-8")
    assert commit_nominations(repo, principal=CURATOR).conflicts_deferred == ["CONFLICT-001"]
    deferred = repo.conflicts_path.read_text(encoding="utf-8")
    run_canon_audit(repo, idle, principal=CURATOR, limit=2)
    blocks = parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8"))
    assert [(b.conflict_id, b.proposed) for b in blocks] == [
        ("CONFLICT-001", "duplicate"),
        ("CONFLICT-002", "supersede"),
    ]
    assert blocks[0].raw in deferred  # the open block stays verbatim
    assert not idle.calls


def test_audit_failure_is_recorded_and_retried(repo, steelman_source):
    _setup_audit(repo, steelman_source)
    failed = run_canon_audit(repo, FakeLLM([]), principal=CURATOR)
    assert failed.failed and failed.shown == 0
    retried = run_canon_audit(repo, FakeLLM([_audit_labels(5)]), principal=CURATOR)
    assert not retried.failed and retried.labelled == 4 and retried.shown == 3


def test_audit_skips_starters_and_decided_pairs(repo, steelman_source):
    aid = _setup_audit(repo, steelman_source)
    write_jsonl(
        repo.relations_path,
        [
            {
                "id": "rel_000000000001",
                "owner": "test-owner",
                "kind": "independent",
                "a": "canon_000000000001",
                "b": "canon_000000000002",
                "qualifier": None,
                "decided_by": "andy",
                "decided_at": "2026-10-01T00:00:00+00:00",
                "source": "audit",
            }
        ],
    )
    manifest = repo.get_artifact(aid)
    assert manifest is not None
    starter_id = "art_00000000beef"
    repo.write_artifact({**manifest, "id": starter_id, "type": "starter"}, repo.read_artifact_content(aid))
    canon = repo.canon_positions() + [
        _canon(9, "Stir spirit-forward drinks, always.", "2026-03-01", [REBUILD], aid=starter_id)
    ]
    write_jsonl(repo.canon_positions_path, canon)
    llm = FakeLLM([{"labels": []}])
    result = run_canon_audit(repo, llm, principal=CURATOR)
    assert result.candidates == 3  # 1-3, 2-3, 4-5: the decided pair and the starter-backed record are out
    assert "canon_000000000009" not in llm.calls[0]["user"]


# --- applying audit decisions -------------------------------------------------------------------


def _decide(repo, conflict_id: str, box: str, qualifier: str = "") -> None:
    text = repo.conflicts_path.read_text(encoding="utf-8")
    head, _, rest = text.partition(f"## {conflict_id}\n")
    block, nxt, tail = rest.partition("\n## ")
    block = block.replace(f"[ ] {box}", f"[x] {box}", 1)
    if qualifier:
        block = block.replace("Qualifier: ____", f"Qualifier: {qualifier}")
    repo.conflicts_path.write_text(head + f"## {conflict_id}\n" + block + nxt + tail, encoding="utf-8")


def _pair_audit(repo, steelman_source, relation="supersede"):
    """Two active canon records, one proposed block, CONFLICT-001."""
    aid = _artifact_id(repo, steelman_source)
    write_jsonl(repo.canon_positions_path, _audit_canon(aid)[:2])
    run_canon_audit(
        repo, FakeLLM([_labels(("canon_000000000001", "canon_000000000002", relation, 0.9))]), principal=CURATOR
    )
    return aid


def _canon_by_id(repo):
    return {c["id"]: c for c in repo.canon_positions()}


OLD, NEW = "canon_000000000001", "canon_000000000002"


def test_apply_supersede(repo, steelman_source):
    _pair_audit(repo, steelman_source)
    _decide(repo, "CONFLICT-001", "supersede (newer replaces older)")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors and result.conflicts_applied
    canon = _canon_by_id(repo)
    assert canon[NEW]["supersedes"] == OLD and canon[OLD]["status"] == "superseded"
    rel = repo.relations()[0]
    assert (rel["kind"], rel["a"], rel["b"], rel["reversed"], rel["source"]) == ("supersede", OLD, NEW, False, "audit")
    assert parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8")) == []
    assert _events(repo, "supersede")[0]["conflict_id"] == "CONFLICT-001"


def test_apply_supersede_reversed(repo, steelman_source):
    _pair_audit(repo, steelman_source)
    _decide(repo, "CONFLICT-001", "supersede, reversed (older stands)")
    assert not commit_nominations(repo, principal=CURATOR).errors
    canon = _canon_by_id(repo)
    assert canon[OLD]["status"] == "active" and canon[OLD]["supersedes"] == NEW
    assert canon[NEW]["status"] == "superseded"
    rel = repo.relations()[0]
    assert (rel["kind"], rel["a"], rel["b"], rel["reversed"]) == ("supersede", OLD, NEW, True)


def test_apply_tension_requires_qualifier(repo, steelman_source):
    _pair_audit(repo, steelman_source, "tension")
    _decide(repo, "CONFLICT-001", "tension")
    result = commit_nominations(repo, principal=CURATOR)
    assert "needs a Qualifier" in result.errors[0] and not repo.relations()
    assert len(parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8"))) == 1

    text = repo.conflicts_path.read_text(encoding="utf-8").replace("Qualifier: ____", "Qualifier: for live sport")
    repo.conflicts_path.write_text(text, encoding="utf-8")
    assert not commit_nominations(repo, principal=CURATOR).errors
    assert {c["status"] for c in repo.canon_positions()} == {"active"}
    assert repo.relations()[0]["qualifier"] == "for live sport"


def test_apply_duplicate(repo, steelman_source):
    aid = _pair_audit(repo, steelman_source, "duplicate")
    _decide(repo, "CONFLICT-001", "duplicate (merge evidence into older)")
    assert not commit_nominations(repo, principal=CURATOR).errors
    canon = _canon_by_id(repo)
    assert [e["locator"] for e in canon[OLD]["evidence"]] == ["§1¶1", "§2¶1"]
    assert canon[OLD]["statement"] == "Stir spirit-forward drinks."
    assert canon[NEW]["status"] == "withdrawn" and canon[NEW]["withdrawn_into"] == OLD
    assert repo.relations()[0]["kind"] == "duplicate"
    assert _events(repo, "merge-evidence")[0]["withdrawn"] == NEW
    assert aid


def test_apply_not_a_conflict_is_never_proposed_again(repo, steelman_source):
    _pair_audit(repo, steelman_source)
    _decide(repo, "CONFLICT-001", "not a conflict")
    assert not commit_nominations(repo, principal=CURATOR).errors
    assert repo.relations()[0]["kind"] == "independent"
    assert {c["status"] for c in repo.canon_positions()} == {"active"}
    idle = FakeLLM([])
    result = run_canon_audit(repo, idle, principal=CURATOR)
    assert result.candidates == 0 and not idle.calls


def test_apply_defer_keeps_block(repo, steelman_source):
    _pair_audit(repo, steelman_source)
    _decide(repo, "CONFLICT-001", "defer")
    result = commit_nominations(repo, principal=CURATOR)
    assert result.conflicts_deferred == ["CONFLICT-001"] and not repo.relations()
    assert [b.conflict_id for b in parse_conflicts(repo.conflicts_path.read_text(encoding="utf-8"))] == ["CONFLICT-001"]


@pytest.mark.parametrize("principal", [AGENT, DELEGATE])
def test_agents_and_delegates_cannot_apply_audit_decisions(repo, steelman_source, principal):
    _pair_audit(repo, steelman_source)
    before = repo.canon_positions_path.read_bytes()
    _decide(repo, "CONFLICT-001", "supersede (newer replaces older)")
    out = apply_conflict_decisions(repo, repo.canon_positions(), principal=principal, actor=principal.id)
    assert not out.applied and "denied" in out.errors[0]
    assert commit_nominations(repo, principal=principal).errors
    assert repo.canon_positions_path.read_bytes() == before and not repo.relations()


# --- consumers --------------------------------------------------------------------------------------


def _connect_setup(repo, steelman_source, tmp_path: Path, relation: dict):
    """The extracted endorsed claim sits at §3¶1; canon_1 holds that evidence."""
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    aid = next(repo.iter_artifacts())["id"]
    held = _canon(
        1, "Rebuild when switching is cheaper than blindness.", "2025-03-02", [REBUILD], aid=aid, locator="§3¶1"
    )
    other = _canon(2, "Repair when the code is the only record.", "2026-05-01", [REBUILD], aid=aid, locator="§2¶1")
    if relation["kind"] == "supersede":
        held["status"], other["supersedes"] = "superseded", held["id"]
    write_jsonl(repo.canon_positions_path, [held, other])
    write_jsonl(
        repo.relations_path,
        [
            {
                "id": "rel_000000000001",
                "owner": "test-owner",
                "a": held["id"],
                "b": other["id"],
                "qualifier": None,
                **relation,
            }
        ],
    )
    note = tmp_path / "note.md"
    note.write_text("When should a team rebuild rather than repair? Switching costs decide it.\n", encoding="utf-8")
    return held, other, note


def _judge(cand):
    return {
        "verdict": "connected",
        "connections": [
            {
                "prior_statement": "Rebuild when switching is cheaper.",
                "artifact_id": cand.artifact_id,
                "locator": cand.locator,
                "delta": "The note restates it.",
                "confidence": "high",
            }
        ],
    }


def test_connect_offers_only_active_canon_and_shows_revision(repo, steelman_source, tmp_path):
    held, other, note = _connect_setup(repo, steelman_source, tmp_path, {"kind": "supersede"})
    cands, _ = gather_candidates(repo, note.read_text(), principal=CURATOR)
    canon_texts = [c.text for c in cands if c.kind == "canon"]
    assert held["statement"] not in canon_texts and other["statement"] in canon_texts
    claim = next(c for c in cands if c.kind == "claim" and c.locator == "§3¶1")
    assert claim.revised.startswith(other["statement"])

    llm = FakeLLM([_judge(claim)])
    out = connect_note(repo, note, llm, principal=CURATOR)
    assert out.startswith("## Connection")
    assert f"Andy later revised this: {other['statement']} ({other['id']}, valid_from 2026-05-01)" in out
    assert "later_revision: Andy later revised this" in llm.calls[0]["user"]


def test_connect_shows_tension_with_qualifier(repo, steelman_source, tmp_path):
    held, other, note = _connect_setup(
        repo, steelman_source, tmp_path, {"kind": "tension", "qualifier": "only for systems nobody can read"}
    )
    cands, _ = gather_candidates(repo, note.read_text(), principal=CURATOR)
    claim = next(c for c in cands if c.kind == "claim" and c.locator == "§3¶1")
    out = connect_note(repo, note, FakeLLM([_judge(claim)]), principal=CURATOR)
    assert f"In tension with: {other['statement']} ({other['id']}) — Qualifier: only for systems nobody can read" in out
    assert "Andy later revised this" not in out


def test_starters_rules_skip_revised_positions(repo, steelman_source, tmp_path):
    from backbrain.starters import gather_starters

    held, other, note = _connect_setup(repo, steelman_source, tmp_path, {"kind": "supersede"})
    short = gather_starters(repo, note.read_text(), principal=CURATOR)
    assert all(r.locator != "§3¶1" for r in short.rules)
    assert all(r.text != held["statement"] for r in short.rules)


def test_relation_schema_and_canon_withdrawn_into():
    root = Path(__file__).resolve().parents[1] / "schemas"
    rel = json.loads((root / "relation.schema.json").read_text(encoding="utf-8"))
    assert rel["properties"]["kind"]["enum"] == ["supersede", "tension", "duplicate", "independent"]
    assert rel["properties"]["source"]["enum"] == ["nomination", "audit"]
    canon = json.loads((root / "canon.schema.json").read_text(encoding="utf-8"))
    assert canon["properties"]["withdrawn_into"]["type"] == ["string", "null"]
    events = json.loads((root / "event.schema.json").read_text(encoding="utf-8"))
    assert {"supersede", "tension", "merge-evidence", "audit"} <= set(events["properties"]["event_type"]["enum"])
