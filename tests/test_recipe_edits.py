"""The curator's recipe edits arrive as pre-approved amendments (2026-10-15 amendment). Synthetic fixtures only."""

from __future__ import annotations

import io
import json

import pytest

from backbrain.cli import main
from backbrain.curate import DecisionPayloadError, apply_decisions, parse_full_payload
from backbrain.recipe_edits import current_recipe_specs
from backbrain.store import read_jsonl, write_jsonl

SPEC = {
    "ingredients": ["1 1/2 oz test rye", "3/4 oz test aperitivo", "3/4 oz test vermouth"],
    "method": "Stir with ice, strain.",
    "glass": "Coupe",
    "garnish": "Lemon twist",
    "notes": "",
}
ORIGINAL = {**SPEC, "ingredients": ["1 1/2 oz test bourbon", "3/4 oz test aperitivo", "3/4 oz test vermouth"]}


def _artifact(repo, aid: str, type_: str, title: str, source: dict, sensitivity: str = "internal") -> None:
    manifest = {
        "id": aid,
        "owner": repo.owner,
        "type": type_,
        "title": title,
        "sensitivity": sensitivity,
        "policies": [],
        "publication_permission": False,
        "source": source,
        "content_path": f"artifacts/{aid}.md",
    }
    repo.write_artifact(manifest, f"# {title}\n")


@pytest.fixture
def bar(repo):
    """A synthetic bar archive: a starter, a house sheet, an essay, and an accepted drink with a spec."""
    _artifact(repo, "art_00000000000a", "starter", "Test Starter", {"system": "library", "native_id": "s1"})
    _artifact(
        repo,
        "art_00000000000b",
        "spec-sheet",
        "Test House (house drink)",
        {"system": "sipstir", "native_id": "house_drinks:house_0000abcd"},
    )
    _artifact(
        repo,
        "art_00000000000c",
        "deep-cut",
        "A Test Essay",
        {"system": "substack", "locator": "https://example.test/p/a-test-essay"},
    )
    base = {"owner": repo.owner, "sensitivity": "internal", "publication_permission": False}
    write_jsonl(
        repo.entities_path,
        [
            {**base, "id": "ent_drink0000001", "kind": "drink", "label": "Test Drink"},
            {
                **base,
                "id": "ent_spec00000001",
                "kind": "spec",
                "label": "Test Drink spec",
                "merged_into": "ent_spec00000002",
            },
            {**base, "id": "ent_spec00000002", "kind": "spec", "label": "Test Drink spec"},
            {**base, "id": "ent_spec00000003", "kind": "spec", "label": "Gone spec", "status": "rejected"},
        ],
    )
    return repo


def _amendment(n: int = 1, origin: str = "library", ref: dict | None = None, **extra) -> dict:
    a = {
        "amendment_id": f"edit_{n:012d}",
        "type": "recipe_edit",
        "action": "amend",
        "pre_approved": True,
        "drink": {
            "key": f"key_{n}",
            "name": "Test Drink",
            "origin": origin,
            "ref": ref if ref is not None else {"starter_id": "art_00000000000a"},
        },
        "spec": SPEC,
        "original": ORIGINAL,
        "edited_by": "andy",
        "edited_by_name": "Andy",
        "edited_at": f"2026-10-14T18:02:{n:02d}.000Z",
    }
    a.update(extra)
    return a


def _log(repo) -> list[dict]:
    return list(read_jsonl(repo.applied_decisions_path))


def _edits(repo) -> list[dict]:
    return list(read_jsonl(repo.recipe_edits_path))


def test_library_edit_is_written_with_evidence_date_and_archive_date(bar):
    result = apply_decisions(bar, [], [_amendment()])
    assert result.summary() == "1 applied, 0 refused, 0 stale, 0 already applied, 0 errors"
    [edit] = _edits(bar)
    assert edit["target"] == {"kind": "artifact", "id": "art_00000000000a"}
    assert edit["spec"] == SPEC and edit["original"] == ORIGINAL
    assert edit["asserted_by"] == "andy" and edit["amendment_id"] == "edit_000000000001"
    assert edit["valid_from"] == "2026-10-14"  # the edit's date is the evidence date
    assert edit["promoted_at"] >= "2026-10-15"  # the archive event is now, never conflated with it
    assert edit["id"].startswith("redit_")
    [row] = _log(bar)
    assert (row["subject"], row["outcome"], row["decision_id"]) == ("recipe_edit", "applied", "edit_000000000001")
    events = [e for e in read_jsonl(bar.events_path) if e["event_type"] == "recipe-edit"]
    assert [e["target"] for e in events] == ["art_00000000000a"]
    # The source artifact is never rewritten.
    assert bar.read_artifact_content("art_00000000000a") == "# Test Starter\n"


def test_applying_again_is_skipped(bar):
    apply_decisions(bar, [], [_amendment()])
    again = apply_decisions(bar, [], [_amendment()])
    assert again.skipped == ["edit_000000000001"] and not again.applied
    assert len(_edits(bar)) == 1 and len(_log(bar)) == 1


@pytest.mark.parametrize(
    ("origin", "ref", "target"),
    [
        (
            "codee",
            {"entity_id": "ent_drink0000001", "spec_id": "ent_spec00000001"},
            "ent_spec00000002",
        ),  # merge followed
        ("house", {"house_id": "house_0000abcd"}, "art_00000000000b"),
        ("essay", {"url": "https://example.test/p/a-test-essay", "essay": "A Test Essay"}, "art_00000000000c"),
        ("essay", {"essay": "A Test Essay"}, "art_00000000000c"),  # by title when there is no url
    ],
)
def test_each_origin_finds_the_record_its_spec_lives_in(bar, origin, ref, target):
    result = apply_decisions(bar, [], [_amendment(origin=origin, ref=ref)])
    assert len(result.applied) == 1, result.refused + result.stale
    assert _edits(bar)[0]["target"]["id"] == target


@pytest.mark.parametrize(
    ("origin", "ref"),
    [
        ("codee", {"spec_id": "ent_spec00000003"}),  # rejected
        ("codee", {"spec_id": "ent_drink0000001"}),  # not a spec
        ("library", {"starter_id": "art_00000000000b"}),  # not a starter
        ("library", {"starter_id": "art_0000000000ff"}),
        ("house", {"house_id": "house_ffffffff"}),
        ("essay", {"url": "https://example.test/p/other"}),
    ],
)
def test_a_record_no_longer_here_is_stale(bar, origin, ref):
    result = apply_decisions(bar, [], [_amendment(origin=origin, ref=ref)])
    assert len(result.stale) == 1 and not _edits(bar)


@pytest.mark.parametrize("origin", ["extra", "file", "saved"])
def test_app_kept_drinks_are_refused(bar, origin):
    result = apply_decisions(bar, [], [_amendment(origin=origin, ref={})])
    assert "kept in the app" in result.refused[0]["detail"] and not _edits(bar)
    assert not result.errors


def test_only_the_partitions_curator_may_amend(bar):
    result = apply_decisions(bar, [], [_amendment(edited_by="mallory")])
    assert "only the partition's curator may promote" in result.refused[0]["detail"]
    assert not _edits(bar) and not result.errors


@pytest.mark.parametrize(
    "change",
    [
        {"type": "note"},
        {"action": "delete"},
        {"pre_approved": False},
        {"edited_at": "yesterday"},
        {"spec": {**SPEC, "ingredients": []}},
        {"spec": {**SPEC, "glass": 3}},
        {"drink": {"name": "No key", "origin": "library", "ref": {}}},
    ],
)
def test_malformed_amendments_are_errors_logged_once(bar, change):
    result = apply_decisions(bar, [], [_amendment(**change)])
    assert result.errors and result.refused and not _edits(bar)
    assert apply_decisions(bar, [], [_amendment(**change)]).skipped == ["edit_000000000001"]


def test_an_amendment_without_an_id_is_an_error_and_not_logged(bar):
    result = apply_decisions(bar, [], [{"type": "recipe_edit"}, "nonsense"])
    assert len(result.errors) == 2 and not _log(bar)


def test_latest_row_per_drink_is_the_current_spec_and_revert_restores_the_original(bar):
    apply_decisions(bar, [], [_amendment(1)])
    apply_decisions(bar, [], [_amendment(2, drink={**_amendment(1)["drink"]}, action="revert", spec=ORIGINAL)])
    current = current_recipe_specs(bar)
    assert list(current) == ["key_1"]
    assert current["key_1"]["action"] == "revert" and current["key_1"]["spec"] == ORIGINAL


def test_amendments_ride_beside_decisions_in_the_payload():
    payload = {"schema": 1, "canon": "bar", "decisions": [], "amendments": [_amendment()]}
    assert parse_full_payload(json.dumps(payload))[1][0]["amendment_id"] == "edit_000000000001"
    assert parse_full_payload(json.dumps({**payload, "amendments": None}))  # absent or null: none
    with pytest.raises(DecisionPayloadError):
        parse_full_payload(json.dumps({**payload, "amendments": {"a": 1}}))


def test_cli_applies_amendments_from_stdin(bar, monkeypatch, capsys):
    payload = {"schema": 1, "canon": "bar", "decisions": [], "amendments": [_amendment()]}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(["--repo", str(bar.root), "apply-decisions", "--file", "-"]) == 0
    assert capsys.readouterr().out.strip() == "1 applied, 0 refused, 0 stale, 0 already applied, 0 errors"
    assert len(_edits(bar)) == 1
