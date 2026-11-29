"""The curate desk (2026-10-08 amendment): queue.json, apply-decisions, recommend. Every fixture is synthetic."""

from __future__ import annotations

import io
import json
import os

import pytest

from backbrain.auth import Principal
from backbrain.cli import main
from backbrain.curate import RECOMMEND_SCHEMA, apply_decisions, parse_payload, recommend
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from backbrain.nominations import build_queue, commit_nominations, parse_nominations
from backbrain.store import read_json, read_jsonl
from tests.test_conflicts import _extract_with_canon, _label_nom, _older
from tests.test_position_attribution import FAKE_EXTRACTION

AGENT = Principal(id="extractor", role="agent")
CURATOR = Principal(id="andy", role="curator")


def _prepare(repo, steelman_source) -> None:
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)


def _decision(n: int = 1, action: str = "promote", nomination: str = "NOM-001", **extra) -> dict:
    d = {
        "decision_id": f"dec_{n:06d}",
        "nomination": nomination,
        "action": action,
        "target": None,
        "qualifier": None,
        "wording": None,
        "valid_from": None,
        "notes": None,
        "decided_by": "andy",
        "decided_at": f"2026-10-08T10:00:{n:02d}+00:00",
    }
    d.update(extra)
    return d


def _payload(*decisions) -> str:
    return json.dumps({"schema": 1, "canon": "eoc", "generated_at": "2026-10-08T10:00:00Z", "decisions": decisions})


def _log(repo) -> list[dict]:
    return list(read_jsonl(repo.applied_decisions_path))


def _queue_ids(repo) -> list[str]:
    return [n["id"] for n in read_json(repo.queue_path)["nominations"]]


# --- queue.json -----------------------------------------------------------------------


def test_extract_writes_queue_json_beside_nominations(repo, steelman_source):
    _prepare(repo, steelman_source)
    queue = read_json(repo.queue_path)
    assert queue["schema"] == 1 and queue["owner"] == "test-owner" and queue["generated_at"]
    [nom] = queue["nominations"]
    block = parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))[0]
    assert nom["id"] == block.nom_id == "NOM-001"
    assert nom["type"] == "position"
    assert nom["candidate"] == block.fields["candidate"]
    assert nom["claim_ids"] == block.claim_ids
    # The evidence date commit-nominations would use, not today.
    assert nom["valid_from"] == "2025-03-02"
    assert nom["concepts"] == ["concept:rebuild-over-repair", "concept:switching-costs"]
    [ev] = nom["evidence"]
    assert ev["title"] == "Repair Is Not a Strategy (synthetic test fixture)"
    assert ev["date"] == "2025-03" and ev["locator"] == "§3 ¶1" and ev["source"] == "file"
    assert ev["quote"] == FAKE_EXTRACTION["claims"][1]["quote"]
    assert nom["conflict"] is None
    assert nom["allowed"] == ["promote", "reject", "defer"]


def test_queue_lists_only_eligible_curator_claims(repo, steelman_source):
    _prepare(repo, steelman_source)
    statements = {n["candidate"] for n in build_queue(repo)["nominations"]}
    # The rejected steelman and the uncertain aside never reach the queue.
    assert all("rebuild rather than repair" in s for s in statements)


def test_queue_carries_the_conflict_and_its_actions(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("supersede"))
    [nom] = read_json(repo.queue_path)["nominations"]
    assert nom["conflict"] == {
        "relation": "supersede",
        "canon_id": records[0]["id"],
        "canon_statement": "Repair the pipeline; never rebuild.",
        "reason": "supersede reason",
    }
    assert nom["allowed"] == ["promote", "reject", "defer", "promote-supersede", "promote-tension", "add-evidence"]


def test_export_queue_rewrites_without_a_model(repo, steelman_source):
    _prepare(repo, steelman_source)
    repo.queue_path.unlink()
    assert main(["--repo", str(repo.root), "export-queue"]) == 0
    assert _queue_ids(repo) == ["NOM-001"]


def test_export_queue_with_no_nominations_file_is_empty(repo, capsys):
    assert main(["--repo", str(repo.root), "export-queue"]) == 0
    assert read_json(repo.queue_path)["nominations"] == []
    assert "0 pending nominations" in capsys.readouterr().out


def test_commit_nominations_regenerates_queue_json(repo, steelman_source):
    _prepare(repo, steelman_source)
    text = repo.nominations_path.read_text(encoding="utf-8").replace("[ ] reject", "[x] reject", 1)
    repo.nominations_path.write_text(text, encoding="utf-8")
    commit_nominations(repo, principal=CURATOR)
    assert _queue_ids(repo) == []


# --- apply-decisions ---------------------------------------------------------------------


def test_apply_promote_writes_canon_logs_and_regenerates(repo, steelman_source):
    _prepare(repo, steelman_source)
    result = apply_decisions(repo, parse_payload(_payload(_decision())))
    assert not result.errors and len(result.applied) == 1
    [canon] = repo.canon_positions()
    assert canon["valid_from"] == "2025-03-02" and canon["valid_from_source"] == "evidence"
    assert canon["promoted_at"] > "2026" and canon["promoted_by"] == "andy"
    assert canon["nomination_id"] == "NOM-001"
    [row] = _log(repo)
    assert row["decision_id"] == "dec_000001" and row["outcome"] == "applied"
    assert row["detail"] == f"promoted {canon['id']}" and row["applied_at"]
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8")) == []
    assert _queue_ids(repo) == []


def test_apply_is_idempotent(repo, steelman_source):
    _prepare(repo, steelman_source)
    payload = parse_payload(_payload(_decision()))
    apply_decisions(repo, payload)
    again = apply_decisions(repo, payload)
    assert again.skipped == ["dec_000001"] and not again.applied and not again.stale
    assert len(repo.canon_positions()) == 1 and len(_log(repo)) == 1


def test_apply_wording_valid_from_and_notes(repo, steelman_source):
    _prepare(repo, steelman_source)
    d = _decision(wording="Rebuild; carry memory forward deliberately.", valid_from="2024-06-01", notes="checked")
    assert apply_decisions(repo, [d]).applied
    [canon] = repo.canon_positions()
    assert canon["statement"] == "Rebuild; carry memory forward deliberately."
    assert canon["valid_from"] == "2024-06-01" and canon["valid_from_source"] == "curator"
    assert canon["note"] == "checked"


def test_apply_reject_and_defer(repo, steelman_source):
    _prepare(repo, steelman_source)
    result = apply_decisions(repo, [_decision(action="defer", notes="later")])
    assert result.applied[0]["detail"] == "deferred"
    assert _queue_ids(repo) == ["NOM-001"]  # still pending, and still undecided in nominations.md
    assert parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))[0].disposition is None
    assert any(e["event_type"] == "defer" and e["note"] == "later" for e in read_jsonl(repo.events_path))

    result = apply_decisions(repo, [_decision(2, action="reject")])
    assert result.applied[0]["detail"] == "rejected"
    assert repo.resolutions()[0]["decision"] == "reject"
    assert _queue_ids(repo) == []


def test_stale_when_nomination_is_no_longer_pending(repo, steelman_source):
    _prepare(repo, steelman_source)
    apply_decisions(repo, [_decision()])
    result = apply_decisions(repo, [_decision(2, action="reject"), _decision(3, nomination="NOM-999")])
    assert [r["outcome"] for r in result.stale] == ["stale", "stale"]
    assert result.stale[0]["detail"] == "NOM-001 is no longer pending"
    assert not repo.resolutions()[1:]  # only the promote


@pytest.mark.parametrize(
    "decision, reason",
    [
        (_decision(action="promote-supersede", target="canon_000000000001"), "not allowed for NOM-001"),
        (_decision(action="promote", target="canon_000000000001"), "promote takes no target"),
        (_decision(valid_from="March 2025"), "is not YYYY-MM-DD"),
        (_decision(decided_by="mallory"), "only the partition's curator may promote"),
    ],
)
def test_refused_decisions_change_nothing(repo, steelman_source, decision, reason):
    _prepare(repo, steelman_source)
    before = repo.nominations_path.read_text(encoding="utf-8")
    result = apply_decisions(repo, [decision])
    assert not result.errors and not result.applied
    [row] = result.refused
    assert reason in row["detail"], row["detail"]
    assert repo.canon_positions() == [] and repo.resolutions() == []
    assert repo.nominations_path.read_text(encoding="utf-8") == before
    assert _log(repo) == [row]


def test_conflict_actions_check_target_and_qualifier(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("tension"))
    cid = records[0]["id"]
    result = apply_decisions(
        repo,
        [
            _decision(1, action="promote-tension", target="canon_00000000beef", qualifier="in stirred drinks"),
        ],
    )
    assert "is not the canon record this nomination conflicts with" in result.refused[0]["detail"]
    result = apply_decisions(repo, [_decision(2, action="promote-tension", target=cid)])
    assert result.refused[0]["detail"] == "promote-tension needs a qualifier"

    result = apply_decisions(repo, [_decision(3, action="promote-tension", target=cid, qualifier="in stirred drinks")])
    assert result.applied[0]["detail"].endswith(f"in tension with {cid}")
    [rel] = repo.relations()
    assert rel["kind"] == "tension" and rel["qualifier"] == "in stirred drinks" and rel["decided_by"] == "andy"


def test_add_evidence_and_commit_refusals_are_logged(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("duplicate"))
    cid = records[0]["id"]
    # commit_nominations refuses wording on add-evidence; that reason reaches the log.
    result = apply_decisions(repo, [_decision(1, action="add-evidence", target=cid, wording="new words")])
    assert "Canonical wording given" in result.refused[0]["detail"]
    result = apply_decisions(repo, [_decision(2, action="add-evidence", target=cid)])
    assert result.applied[0]["detail"] == f"evidence added to {cid}"
    canon = {c["id"]: c for c in repo.canon_positions()}
    assert len(canon[cid]["evidence"]) == 2 and canon[cid]["statement"] == records[0]["statement"]


def test_latest_decision_per_nomination_wins(repo, steelman_source):
    _prepare(repo, steelman_source)
    later = _decision(2, action="reject", decided_at="2026-10-08T11:00:00+00:00")
    earlier = _decision(1, action="promote", decided_at="2026-10-08T09:00:00+00:00")
    result = apply_decisions(repo, [later, earlier])
    assert [r["decision_id"] for r in result.applied] == ["dec_000002"]
    assert result.refused[0]["decision_id"] == "dec_000001"
    assert "superseded by later decision dec_000002" in result.refused[0]["detail"]
    assert repo.canon_positions() == [] and repo.resolutions()[0]["decision"] == "reject"
    # Both are logged, so neither is reconsidered next run.
    assert {r["decision_id"] for r in _log(repo)} == {"dec_000001", "dec_000002"}


def test_hand_ticked_boxes_are_left_for_commit_nominations(repo, steelman_source):
    _prepare(repo, steelman_source)
    text = repo.nominations_path.read_text(encoding="utf-8").replace("[ ] reject", "[x] reject", 1)
    repo.nominations_path.write_text(text, encoding="utf-8")
    result = apply_decisions(repo, [_decision(action="defer")])
    assert result.applied[0]["detail"] == "deferred"
    assert repo.resolutions() == []  # the hand tick was not applied
    assert "[x] reject" in repo.nominations_path.read_text(encoding="utf-8")


def test_malformed_entries_are_errors_once(repo, steelman_source):
    _prepare(repo, steelman_source)
    payload = [{"nomination": "NOM-001"}, _decision(action="publish"), _decision(2, decided_at="yesterday")]
    result = apply_decisions(repo, payload)
    assert len(result.errors) == 3
    # Entries with an id are logged as refused, so the next hourly run does not fail on them again.
    assert [(r["decision_id"], r["outcome"]) for r in _log(repo)] == [
        ("dec_000001", "refused"),
        ("dec_000002", "refused"),
    ]
    assert "decided_at" in _log(repo)[1]["detail"]
    again = apply_decisions(repo, payload[1:])
    assert not again.errors and again.skipped == ["dec_000001", "dec_000002"]
    assert repo.canon_positions() == []


def test_latest_wins_across_timestamp_formats(repo, steelman_source):
    _prepare(repo, steelman_source)
    later = _decision(1, action="reject", decided_at="2026-10-08T12:00:00Z")
    earlier = _decision(2, action="promote", decided_at="2026-10-08T13:00:00+02:00")  # 11:00 UTC
    result = apply_decisions(repo, [later, earlier])
    assert [r["decision_id"] for r in result.applied] == ["dec_000001"]


def test_idle_run_leaves_queue_json_untouched(repo, steelman_source):
    _prepare(repo, steelman_source)
    before = repo.queue_path.read_text(encoding="utf-8")
    apply_decisions(repo, [])
    main(["--repo", str(repo.root), "export-queue"])
    commit_nominations(repo, principal=CURATOR)
    assert repo.queue_path.read_text(encoding="utf-8") == before


def test_cli_apply_decisions_from_stdin(repo, steelman_source, monkeypatch, capsys):
    _prepare(repo, steelman_source)
    payload = _payload(_decision(), _decision(2, nomination="NOM-404"))
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert main(["--repo", str(repo.root), "apply-decisions", "--file", "-"]) == 0
    assert capsys.readouterr().out.strip() == "1 applied, 0 refused, 1 stale, 0 already applied, 0 errors"


def test_cli_apply_decisions_exit_codes(repo, steelman_source, tmp_path, capsys):
    _prepare(repo, steelman_source)
    path = tmp_path / "decisions.json"
    path.write_text(_payload(_decision(decided_by="mallory")), encoding="utf-8")
    assert main(["--repo", str(repo.root), "apply-decisions", "--file", str(path)]) == 0  # refusal is not an error
    assert "refused dec_000001" in capsys.readouterr().err
    path.write_text(json.dumps({"schema": 2, "decisions": []}), encoding="utf-8")
    assert main(["--repo", str(repo.root), "apply-decisions", "--file", str(path)]) == 2
    path.write_text(_payload({"decision_id": "dec_x"}), encoding="utf-8")
    assert main(["--repo", str(repo.root), "apply-decisions", "--file", str(path)]) == 1


# --- recommend ---------------------------------------------------------------------------


def test_recommend_writes_checked_recommendations(repo, steelman_source):
    _, records, _ = _extract_with_canon(repo, steelman_source, [_older], _label_nom("tension"))
    llm = FakeLLM(
        [
            {
                "recommendations": [
                    {
                        "nomination": "NOM-001",
                        "action": "promote-tension",
                        "target": "canon_999999999999",  # replaced by the queue's own conflict id
                        "qualifier": "when the record cannot be queried",
                        "wording": None,
                        "reason": "Both hold.",
                    },
                    {
                        "nomination": "NOM-777",  # not shown: dropped
                        "action": "promote",
                        "target": None,
                        "qualifier": None,
                        "wording": None,
                        "reason": "x",
                    },
                ]
            }
        ]
    )
    failed: list[str] = []
    out = recommend(repo, llm, failed=failed)
    assert not failed
    assert out == read_json(repo.recommendations_path)
    assert out["schema"] == 1 and out["generated_at"]
    assert out["recommendations"] == {
        "NOM-001": {
            "action": "promote-tension",
            "target": records[0]["id"],
            "qualifier": "when the record cannot be queried",
            "wording": None,
            "reason": "Both hold.",
        }
    }
    [call] = llm.calls
    assert call["schema"] is RECOMMEND_SCHEMA
    assert FAKE_EXTRACTION["claims"][1]["quote"] in call["user"]  # the model sees the excerpt
    assert "Allowed actions: promote, reject, defer, promote-supersede" in call["user"]


def test_recommend_drops_disallowed_actions_and_records_failures(repo, steelman_source):
    _prepare(repo, steelman_source)
    bad = {
        "recommendations": [
            {
                "nomination": "NOM-001",
                "action": "add-evidence",  # no conflict, so not allowed
                "target": None,
                "qualifier": None,
                "wording": None,
                "reason": "x",
            }
        ]
    }
    failed: list[str] = []
    assert recommend(repo, FakeLLM([bad]), failed=failed)["recommendations"] == {}
    assert recommend(repo, FakeLLM([]), failed=failed)["recommendations"] == {}
    assert failed and "recommendations batch 1/1" in failed[0]


def test_recommend_never_decides(repo, steelman_source):
    _prepare(repo, steelman_source)
    rec = {"nomination": "NOM-001", "action": "promote", "target": None, "qualifier": None}
    recommend(repo, FakeLLM([{"recommendations": [{**rec, "wording": None, "reason": "ok"}]}]), failed=[])
    assert repo.canon_positions() == [] and repo.resolutions() == []
    assert _queue_ids(repo) == ["NOM-001"]


@pytest.mark.skipif(
    os.environ.get("BRAIN_LIVE_TESTS") != "1", reason="set BRAIN_LIVE_TESTS=1 to run against the real model"
)
def test_live_recommend(repo, steelman_source):
    from backbrain.llm import AnthropicLLM

    _prepare(repo, steelman_source)
    failed: list[str] = []
    out = recommend(repo, AnthropicLLM(), failed=failed)
    assert not failed
    assert out["recommendations"]["NOM-001"]["action"] in {"promote", "reject", "defer"}
