from __future__ import annotations

from backbrain.auth import Principal
from backbrain.connect import NO_CONNECTION, connect_note, gather_candidates
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from tests.test_position_attribution import FAKE_EXTRACTION

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")


def _prepare(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)


def test_candidates_exclude_rejected_stance_and_include_passages(repo, steelman_source):
    _prepare(repo, steelman_source)
    note = "Thinking again about switching costs: when should a team rebuild rather than repair its pipeline?"
    cands, denied = gather_candidates(repo, note, principal=CURATOR)
    assert not denied
    kinds = {c.kind for c in cands}
    assert kinds == {"claim", "passage"}
    claim_texts = [c.text for c in cands if c.kind == "claim"]
    assert all(
        "rather than rebuild" not in t for t in claim_texts
    )  # the rejected steelman is not evidence of Andy's view


def test_connect_renders_build_brief_shape(repo, steelman_source, tmp_path):
    _prepare(repo, steelman_source)
    note = tmp_path / "note.md"
    note.write_text(
        "When should a team rebuild rather than repair? I think switching costs decide it.\n", encoding="utf-8"
    )
    cands, _ = gather_candidates(repo, note.read_text(), principal=CURATOR)
    target = next(c for c in cands if c.kind == "claim")
    judgment = {
        "verdict": "connected",
        "connections": [
            {
                "prior_statement": "Rebuild when switching is cheaper than blindness.",
                "artifact_id": target.artifact_id,
                "locator": target.locator,
                "delta": "The note repeats the position without the visibility argument.",
                "confidence": "high",
            },
            {
                "prior_statement": "hallucinated",
                "artifact_id": "art_000000000000",
                "locator": "§1¶1",
                "delta": "x",
                "confidence": "high",
            },
        ],
    }
    out = connect_note(repo, note, FakeLLM([judgment]), principal=CURATOR)
    assert out.startswith("## Connection")
    assert "Prior position:\nRebuild when switching is cheaper than blindness." in out
    assert f"§3, ¶1 ({target.artifact_id} §3¶1, 2025-03-02)" in out
    assert "Confidence:\nhigh" in out
    assert "hallucinated" not in out  # uncited candidates are dropped


def test_negative_note_returns_no_connection(repo, steelman_source, tmp_path):
    _prepare(repo, steelman_source)
    note = tmp_path / "unrelated.md"
    note.write_text("Notes on sourdough hydration ratios and oven spring.\n", encoding="utf-8")
    llm = FakeLLM([{"verdict": "none", "connections": []}])
    out = connect_note(repo, note, llm, principal=CURATOR)
    assert out.strip() == NO_CONNECTION
    # A forced match from the model is still rejected when it says "none" or cites nothing we showed it.
    llm2 = FakeLLM([{"verdict": "connected", "connections": []}])
    assert connect_note(repo, note, llm2, principal=CURATOR).strip() == NO_CONNECTION


def test_connect_does_not_persist_note_or_result(repo, steelman_source, tmp_path):
    _prepare(repo, steelman_source)
    note = tmp_path / "note.md"
    note.write_text("A private thought about switching costs.\n", encoding="utf-8")
    connect_note(repo, note, FakeLLM([{"verdict": "none", "connections": []}]), principal=CURATOR)
    events = repo.events_path.read_text(encoding="utf-8")
    assert "private thought" not in events
    assert '"event_type": "connect"' in events
