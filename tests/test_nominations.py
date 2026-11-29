from __future__ import annotations

import inspect
import re
from pathlib import Path

from backbrain.auth import Principal
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from backbrain.nominations import (
    RECONCILE_MAX_TOKENS,
    commit_nominations,
    parse_nominations,
    reconcile,
    write_nominations,
)
from backbrain.store import read_jsonl, write_jsonl
from tests.test_position_attribution import FAKE_EXTRACTION

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")


def _prepare(repo, steelman_source) -> str:
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    return repo.nominations_path.read_text(encoding="utf-8")


def _tick(text: str, nom_id: str, disposition: str, **fields: str) -> str:
    """Tick one disposition box and fill fields inside a single NOM block, as a curator would."""
    head, _, rest = text.partition(f"## {nom_id}\n")
    block, nxt, tail = rest.partition("\n## ")
    block = block.replace(f"[ ] {disposition}", f"[x] {disposition}", 1)
    for key, value in fields.items():
        label = key.replace("_", " ").title().replace("Wording", "wording").replace("From", "from")
        block = re.sub(rf"^{re.escape(label)}:.*$", f"{label}: {value}", block, count=1, flags=re.MULTILINE)
    return head + f"## {nom_id}\n" + block + nxt + tail


def test_queue_uses_brief_format(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    blocks = parse_nominations(text)
    assert [b.nom_id for b in blocks] == ["NOM-001"]
    b = blocks[0]
    assert b.fields["type"] == "position"
    assert b.fields["candidate"].startswith("A team should rebuild rather than repair")
    assert "Repair Is Not a Strategy" in b.fields["evidence"] and "§3 ¶1" in b.fields["evidence"]
    assert "concept:switching-costs" in b.fields["related concepts"]
    assert b.disposition is None
    assert "[ ] promote\n[ ] reject\n[ ] defer" in text
    # The claim now carries its nomination id and status.
    nominated = [c for c in repo.claims() if c.get("nomination_id") == "NOM-001"]
    assert len(nominated) == 1 and nominated[0]["status"] == "nominated"


def test_numbering_is_stable_across_regeneration(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    write_nominations(repo)
    write_nominations(repo)
    assert repo.nominations_path.read_text(encoding="utf-8") == text


def test_reconcile_merges_near_duplicates_and_keeps_distinct():
    a = {
        "id": "claim_000000000001",
        "statement": "Rebuild rather than repair when switching costs are lower than the cost of blindness.",
        "confidence": 0.9,
    }
    b = {
        "id": "claim_000000000002",
        "statement": "Rebuild rather than repair whenever switching costs are lower than the cost of blindness.",
        "confidence": 0.8,
    }
    c = {
        "id": "claim_000000000003",
        "statement": "Institutional memory should live in an inspectable record, not in code.",
        "confidence": 0.7,
    }
    groups = reconcile([c, b, a])
    assert [[m["id"] for m in g] for g in groups] == [[a["id"], b["id"]], [c["id"]]]


def test_promote_uses_evidence_date_not_today(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "promote"), encoding="utf-8")

    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors and len(result.promoted) == 1
    canon = repo.canon_positions()[0]
    assert canon["valid_from"] == "2025-03-02"
    assert canon["valid_from_source"] == "evidence"
    assert canon["promoted_at"] > "2026"
    assert canon["promoted_by"] == "andy"
    assert canon["nomination_id"] == "NOM-001"
    assert canon["evidence"][0]["locator"] == "§3¶1"
    assert {c["status"] for c in repo.claims() if c.get("nomination_id") == "NOM-001"} == {"promoted"}
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8")) == []
    assert repo.resolutions()[0]["decision"] == "promote"
    assert any(e["event_type"] == "promote" for e in read_jsonl(repo.events_path))


def test_curator_canonical_wording_and_valid_from(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    edited = _tick(
        text,
        "NOM-001",
        "promote",
        valid_from="2024-06-01",
        canonical_wording="Rebuild; carry memory forward deliberately.",
    )
    repo.nominations_path.write_text(edited, encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.errors, result.errors
    canon = repo.canon_positions()[0]
    assert canon["valid_from"] == "2024-06-01" and canon["valid_from_source"] == "curator"
    assert canon["statement"] == "Rebuild; carry memory forward deliberately."


def test_reject_is_retained_as_evidence(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "reject", notes="too broad"), encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert result.rejected == ["NOM-001"] and not repo.canon_positions()
    res = repo.resolutions()[0]
    assert res["decision"] == "reject" and res["note"] == "too broad" and res["statement"]
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8")) == []
    assert commit_nominations(repo, principal=CURATOR).rejected == []


def test_defer_keeps_nomination_in_queue(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "defer"), encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert result.deferred == ["NOM-001"]
    assert [b.nom_id for b in parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))] == ["NOM-001"]


def test_two_boxes_ticked_is_an_error(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    text = _tick(_tick(text, "NOM-001", "promote"), "NOM-001", "reject")
    repo.nominations_path.write_text(text, encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.promoted and "more than one disposition" in result.errors[0]


def test_agent_cannot_promote_through_the_file(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "promote"), encoding="utf-8")
    result = commit_nominations(repo, principal=AGENT)
    assert not result.promoted and result.errors and "denied" in result.errors[0]
    assert not repo.canon_positions()


def test_unsupported_promotion_rejected(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    claims = repo.claims()
    for c in claims:
        if c.get("nomination_id") == "NOM-001":
            c["evidence"]["locator"] = "§42¶1"
    write_jsonl(repo.claims_path, claims)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "promote"), encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    assert not result.promoted and "unsupported promotion" in result.errors[0]


# --- reconciliation into a bounded queue -----------------------------------------

FAKE_RECONCILE = {
    "clusters": [
        {
            "statement": "Andy holds that rebuilding beats repairing once switching costs fall below the cost of blindness.",
            "claim_ids": ["claim_000000000001", "claim_000000000002"],
            "salience": 0.9,
            "rationale": "same position at two altitudes",
        },
        {
            "statement": "Andy holds that institutional memory belongs in an inspectable record.",
            "claim_ids": ["claim_000000000003"],
            "salience": 0.4,
            "rationale": "secondary point",
        },
    ]
}


def _claim(cid: str, statement: str, artifact_id: str, confidence: float) -> dict:
    return {
        "id": cid,
        "owner": "test-owner",
        "type": "position",
        "status": "staged",
        "statement": statement,
        "asserted_by": {"id": "andy", "type": "person"},
        "stance": "endorsed",
        "evidence": {"artifact_id": artifact_id, "locator": "§3¶1", "quote": ""},
        "concepts": [],
        "proposed_concepts": [],
        "confidence": confidence,
        "extractor": {"version": "extract-positions/0.1.0", "prompt_hash": "sha256:" + "0" * 64, "model": "fake"},
        "extracted_at": "2026-01-01T00:00:00+00:00",
        "nomination_id": None,
    }


def test_model_reconciliation_clusters_and_caps_the_queue(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    aid = next(repo.iter_artifacts())["id"]
    write_jsonl(
        repo.claims_path,
        [
            _claim("claim_000000000001", "Rebuild rather than repair when switching costs are lower.", aid, 0.9),
            _claim("claim_000000000002", "Once switching is cheaper than blindness, rebuild.", aid, 0.8),
            _claim("claim_000000000003", "Institutional memory should live in an inspectable record.", aid, 0.7),
            _claim("claim_000000000004", "The vendor's demo ran on a Tuesday.", aid, 0.95),
        ],
    )
    assert write_nominations(repo, FakeLLM([FAKE_RECONCILE]), limit=2) == 2
    text = repo.nominations_path.read_text(encoding="utf-8")
    blocks = parse_nominations(text)
    assert [b.nom_id for b in blocks] == ["NOM-001", "NOM-002"]
    assert blocks[0].claim_ids == ["claim_000000000001", "claim_000000000002"]
    assert blocks[0].fields["candidate"].startswith("Andy holds that rebuilding beats repairing")
    assert blocks[1].claim_ids == ["claim_000000000003"]
    statuses = {c["id"]: c["status"] for c in repo.claims()}
    assert statuses["claim_000000000001"] == "nominated" and statuses["claim_000000000004"] == "staged"
    clusters = repo.clusters()
    assert len(clusters) == 3 and {c["method"] for c in clusters} == {"model", "model-unassigned"}
    # Regeneration without a model reuses the persisted clusters and is byte-identical.
    assert write_nominations(repo, limit=2) == 2
    assert repo.nominations_path.read_text(encoding="utf-8") == text


def test_extract_continues_after_one_model_failure(repo, steelman_source):
    fixture = Path(__file__).parent / "fixtures" / "steelman_passage.md"
    second = steelman_source / "2025-03-09-steelman-second.md"
    second.write_text(
        fixture.read_text(encoding="utf-8") + "\n\nOne more sentence so the hash differs.\n", encoding="utf-8"
    )
    ingest_directory(repo, steelman_source)
    result = extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    assert len(result.processed) == 1 and len(result.failed) == 1 and result.claims_added == 3
    # The failed artifact has no claims, so the next run retries it without --force.
    again = extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    assert len(again.processed) == 1 and not again.failed and len(again.skipped) == 1


def test_reconciliation_requests_more_than_the_default_output_budget(repo, steelman_source):
    """The reconcile response echoes every claim id it groups, so it scales with the
    corpus, not with the queue. At the 16k default the real 829-claim run was truncated
    and the whole call was lost to the lexical fallback."""
    ingest_directory(repo, steelman_source)
    aid = next(repo.iter_artifacts())["id"]
    write_jsonl(
        repo.claims_path,
        [_claim("claim_000000000001", "Rebuild rather than repair when switching costs are lower.", aid, 0.9)],
    )
    llm = FakeLLM([{"clusters": []}])
    write_nominations(repo, llm, limit=2)
    default = inspect.signature(FakeLLM.complete_json).parameters["max_tokens"].default
    assert llm.calls[0]["max_tokens"] == RECONCILE_MAX_TOKENS > default
