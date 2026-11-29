"""Interviews and speaker attribution (2026-10-21 amendment).

In an artifact that needs speaker attribution (``type: interview``, or front matter
``speaker_attribution: required``), code reads each turn's speaker and sets every
claim's ``asserted_by`` from it; the model never decides who said something. Every
speaker, venue and drink here is invented.
"""

from __future__ import annotations

import copy
from typing import Any

from backbrain.auth import Principal
from backbrain.blocks import artifact_blocks, requires_speaker_attribution
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from backbrain.nominations import is_eligible, parse_nominations
from backbrain.store import OwnerRepo, init_repo, read_jsonl
from backbrain.turns import CURATOR, SPEAKER, UNLABELED, parse_turns
from tests.conftest import FIXTURES

CURATOR_ID = "bar-lead"
AGENT = Principal(id="extractor", role="agent")

NOTES = """---
title: Conversation with the bar lead (synthetic test fixture)
date: 2026-10-01
type: note
speaker_attribution: required
speakers: Interviewer, Jordan Example
---

## Q1

Interviewer: Every shaken drink here is double strained, right?

Jordan Example: Yes, always, since we opened.

## Q2

Interviewer: Batched citrus is fine if it is used within a day.

  JORDAN   example: No. We juice to order.

Note: the flip is the exception to the strain rule.
"""


def item(statement: str, loc: str, quote: str, stance: str = "endorsed", **extra: Any) -> dict[str, Any]:
    return {
        "statement": statement,
        "stance": stance,
        "locator": loc,
        "quote": quote,
        "concepts": [],
        "proposed_concepts": [],
        "confidence": 0.9,
        **extra,
    }


READING = {
    "claims": [
        # The curator's "yes" to a question stated in full; the locator covers both turns.
        item("The house double strains every shaken drink.", "§1¶1-2", "Yes, always, since we opened."),
        # The interviewer's wording, which the model wrongly hands to the curator: code overrides it.
        item(
            "Batched citrus is fine within a day.",
            "§2¶1",
            "Batched citrus is fine if it is used within a day.",
            asserted_by={"id": CURATOR_ID, "type": "person"},
        ),
        # The curator under an alias written in another case and spacing.
        item("Citrus is juiced to order.", "§2¶2", "We juice to order."),
        # A block whose label is not a declared speaker.
        item("The flip is the exception to the strain rule.", "§2¶3", "the flip is the exception to the strain rule"),
        # A range over two speakers whose quote is in neither turn: no single speaker, dropped.
        item("Citrus is never batched.", "§2¶1-2", "citrus is never batched"),
    ]
}


def venue_repo(tmp_path, aliases=("Jordan Example",)) -> OwnerRepo:
    return init_repo(tmp_path / "venue", "example-venue", curator={"id": CURATOR_ID, "aliases": list(aliases)})


def add(repo: OwnerRepo, name: str, text: str) -> dict[str, Any]:
    (repo.source_dir / name).write_text(text, encoding="utf-8")
    created = ingest_directory(repo, repo.source_dir).created
    assert len(created) == 1
    return created[0]


def run(repo: OwnerRepo, reading: dict[str, Any] | None = None):
    llm = FakeLLM([copy.deepcopy(reading)] if reading is not None else [])
    return extract_all(repo, llm, principal=AGENT), llm


def by_statement(repo: OwnerRepo) -> dict[str, dict[str, Any]]:
    return {c["statement"]: c for c in repo.claims()}


def queued_claim_ids(repo: OwnerRepo) -> set[str]:
    if not repo.nominations_path.exists():
        return set()
    return {i for b in parse_nominations(repo.nominations_path.read_text(encoding="utf-8")) for i in b.claim_ids}


def test_ingest_keeps_the_marker_and_splits_turns(tmp_path):
    repo = venue_repo(tmp_path)
    art = add(repo, "notes.md", NOTES)
    assert art["speaker_attribution"] == "required" and art["speakers"] == ["Interviewer", "Jordan Example"]
    assert requires_speaker_attribution(art)
    blocks = artifact_blocks(repo.read_artifact_content(art["id"]), art)
    assert [b.locator for b in blocks] == ["§1¶1", "§1¶2", "§2¶1", "§2¶2", "§2¶3"]
    assert [entry["locator"] for entry in art["locators"]] == [b.locator for b in blocks]
    turns = parse_turns(blocks, curator=CURATOR_ID, aliases=("Jordan Example",), speakers=art["speakers"])
    roles = [(t.role, t.speaker) for t in turns]
    assert roles == [
        (SPEAKER, "Interviewer"),
        (CURATOR, "Jordan Example"),
        (SPEAKER, "Interviewer"),
        (CURATOR, "JORDAN example"),
        (UNLABELED, None),
    ]


def test_curator_turns_nominate_and_other_speakers_never_do(tmp_path):
    repo = venue_repo(tmp_path)
    add(repo, "notes.md", NOTES)
    result, llm = run(repo, READING)
    claims = by_statement(repo)

    strain = claims["The house double strains every shaken drink."]
    assert strain["asserted_by"] == {"id": CURATOR_ID, "type": "person"} and strain["stance"] == "endorsed"
    assert strain["evidence"]["locator"] == "§1¶1-2" and strain["evidence"]["speaker"] == "Jordan Example"
    assert strain["extractor"]["version"] == "extract-turns/0.1.0"

    asked = claims["Batched citrus is fine within a day."]
    assert asked["asserted_by"] == {"id": "Interviewer", "type": "person"} and asked["stance"] == "reported"
    assert asked["evidence"]["locator"] == "§2¶1"

    to_order = claims["Citrus is juiced to order."]
    assert to_order["asserted_by"]["id"] == CURATOR_ID and to_order["evidence"]["speaker"] == "JORDAN example"

    note = claims["The flip is the exception to the strain rule."]
    assert note["asserted_by"] == {"id": "unknown", "type": "unknown"} and note["stance"] == "reported"

    assert "Citrus is never batched." not in claims
    assert any("not in one speaker's turn" in w for w in result.warnings)

    eligible = {c["id"] for c in repo.claims() if is_eligible(c, CURATOR_ID)}
    assert eligible == {strain["id"], to_order["id"]}
    assert queued_claim_ids(repo) == eligible

    # The model saw the code's speaker labels and was never asked who asserted anything.
    prompt, schema = llm.calls[0]["user"], llm.calls[0]["schema"]
    assert "[§1¶2] [Q1] speaker: Jordan Example (the curator)" in prompt
    assert "[§1¶1] [Q1] speaker: Interviewer (not the curator)" in prompt
    assert "[§2¶3] [Q2] no speaker label (not the curator)" in prompt
    assert "asserted_by" not in schema["properties"]["claims"]["items"]["properties"]


def test_unmatched_speaker_is_never_the_curator(tmp_path):
    repo = venue_repo(tmp_path, aliases=("Someone Else",))  # Jordan Example is not a name of this curator
    add(repo, "notes.md", NOTES)
    result, _ = run(repo, READING)
    claims = repo.claims()
    assert claims and all(c["asserted_by"]["id"] != CURATOR_ID for c in claims)
    assert {c["stance"] for c in claims} == {"reported"}
    assert queued_claim_ids(repo) == set()
    assert any("no speaker matches the curator" in w for w in result.warnings)


def test_required_without_turns_fails_closed(tmp_path):
    repo = venue_repo(tmp_path)
    add(
        repo,
        "notes.md",
        "---\ntitle: Unlabelled notes\ndate: 2026-10-02\nspeaker_attribution: required\n---\n\n"
        "We always double strain shaken drinks.\n\nCitrus is juiced to order.\n",
    )
    result, llm = run(repo, READING)
    assert llm.calls == []  # no turn, no model call
    assert repo.claims() == [] and queued_claim_ids(repo) == set()
    assert any("no 'Name:' turns" in w for w in result.warnings)
    again, llm = run(repo)  # recorded, so not retried every run
    assert llm.calls == [] and again.processed == [] and len(again.skipped) == 1


def test_undeclared_speakers_count_when_none_are_declared(tmp_path):
    repo = venue_repo(tmp_path)
    text = NOTES.replace("speakers: Interviewer, Jordan Example\n", "")
    add(repo, "notes.md", text)
    run(repo, READING)
    note = by_statement(repo)["The flip is the exception to the strain rule."]
    assert note["asserted_by"] == {"id": "Note", "type": "person"} and note["stance"] == "reported"


def test_curator_id_matches_case_and_whitespace_insensitively(tmp_path):
    repo = venue_repo(tmp_path, aliases=())
    add(
        repo,
        "talk.md",
        "---\ntitle: Talk\ndate: 2026-10-03\ntype: interview\n---\n\n## Q1\n\n"
        "Interviewer: Do you stir every spirit-forward drink?\n\n  BAR-LEAD : Yes, every one.\n",
    )
    reading = {"claims": [item("Every spirit-forward drink is stirred.", "§1¶1-2", "Yes, every one.")]}
    run(repo, reading)
    (only,) = repo.claims()
    assert only["asserted_by"]["id"] == CURATOR_ID and is_eligible(only, CURATOR_ID)


def test_a_bare_no_cannot_be_rescued_by_the_question(tmp_path):
    """The model may propose the question as the curator's; its quote is the interviewer's, so it is reported."""
    repo = venue_repo(tmp_path, aliases=("Bar lead",))
    add(repo, "interview.md", (FIXTURES / "venue_interview.md").read_text(encoding="utf-8"))
    reading = {
        "claims": [
            item("A stirred drink is sometimes shaken.", "§2¶1-2", "Do you ever shake a stirred drink?"),
            item("Every shaken drink is double strained.", "§1¶1-2", "Yes, always, since we opened."),
        ]
    }
    run(repo, reading)
    claims = by_statement(repo)
    assert claims["A stirred drink is sometimes shaken."]["asserted_by"]["id"] == "Interviewer"
    assert not is_eligible(claims["A stirred drink is sometimes shaken."], CURATOR_ID)
    assert is_eligible(claims["Every shaken drink is double strained."], CURATOR_ID)
    assert claims["Every shaken drink is double strained."]["evidence"]["speaker"] == "Bar lead"


def test_interview_is_mined_once(tmp_path):
    repo = venue_repo(tmp_path, aliases=("Bar lead",))
    add(repo, "interview.md", (FIXTURES / "venue_interview.md").read_text(encoding="utf-8"))
    run(repo, {"claims": []})
    events = [e for e in read_jsonl(repo.events_path) if e["event_type"] == "extract"]
    assert len(events) == 1 and events[0]["curator_turns"] == 2 and events[0]["speaker_turns"] == 4
    again, llm = run(repo)
    assert llm.calls == [] and len(again.skipped) == 1


def test_non_interview_prose_is_unchanged(tmp_path):
    """Prose without the marker is split and attributed exactly as before: the model's asserter, normalized."""
    repo = venue_repo(tmp_path, aliases=("the bar lead",))
    art = add(
        repo,
        "notes.md",
        "---\ntitle: Notes\ndate: 2026-10-04\n---\n\nInterviewer: a line.\nThe bar lead: another line.\n",
    )
    assert not requires_speaker_attribution(art) and art["locators"] == [
        {"locator": "§0¶1", "section": 0, "paragraph": 1, "heading": ""}
    ]
    reading = {
        "claims": [
            item(
                "A line.",
                "§0¶1",
                "another line",
                asserted_by={"id": "the bar lead", "type": "person"},
            )
        ]
    }
    _, llm = run(repo, reading)
    (only,) = repo.claims()
    assert only["asserted_by"]["id"] == CURATOR_ID and only["extractor"]["version"] == "extract-positions/0.1.0"
    assert "speaker" not in only["evidence"]
    assert "asserted_by" in llm.calls[0]["schema"]["properties"]["claims"]["items"]["properties"]


def test_speaker_label_may_start_with_an_accented_letter():
    from backbrain.blocks import SPEAKER_RE

    assert SPEAKER_RE.match("Ángel: I stir it.").group(1) == "Ángel"
    assert SPEAKER_RE.match("Émile Dubois: Never shaken.").group(1) == "Émile Dubois"
    assert SPEAKER_RE.match("Interviewer: Why?").group(1) == "Interviewer"
    assert SPEAKER_RE.match("1: not a speaker") is None
    assert SPEAKER_RE.match("_x: not a speaker") is None
