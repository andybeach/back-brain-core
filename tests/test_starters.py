from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backbrain import CLASSIFIER_VERSION
from backbrain.auth import Principal
from backbrain.connect import gather_candidates
from backbrain.extract import SYSTEM as EXTRACT_SYSTEM
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import LLMError
from backbrain.starters import (
    CLASSIFY_SYSTEM,
    NO_STARTER,
    SELECT_SYSTEM,
    gather_starters,
    render_starters,
    suggest_starters,
)
from tests.conftest import FIXTURES
from tests.test_position_attribution import FAKE_EXTRACTION

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")

CLASSIFICATION = {
    "summary": "A template for migrating a pipeline one endpoint at a time behind a facade.",
    "concepts": ["concept:rebuild-over-repair", "concept:not-in-vocabulary"],
    "proposed_concepts": ["facade routing"],
}


@dataclass
class RoutingLLM:
    """Answers by system prompt, so artifact order does not matter. Unknown calls fail like a dead API."""

    by_system: dict[str, list[dict[str, Any]]]
    model_name: str = "fake"
    calls: list[str] = field(default_factory=list)

    def complete_json(self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000):
        self.calls.append(system)
        queue = self.by_system.get(system)
        if not queue:
            raise LLMError("no response queued for this call")
        return queue.pop(0)


def _sources(repo, published: bool = True) -> Path:
    src = repo.source_dir
    (src / "2025-03-02-steelman.md").write_text((FIXTURES / "steelman_passage.md").read_text(encoding="utf-8"))
    text = (FIXTURES / "starter_template.md").read_text(encoding="utf-8")
    if not published:
        text = text.replace("published: true", "published: false")
    (src / "2025-04-10-starter.md").write_text(text)
    return src


def _starter_id(repo) -> str:
    return next(a["id"] for a in repo.iter_artifacts() if a["type"] == "starter")


def _prepare(repo, published: bool = True) -> str:
    ingest_directory(repo, _sources(repo, published))
    llm = RoutingLLM({EXTRACT_SYSTEM: [FAKE_EXTRACTION], CLASSIFY_SYSTEM: [dict(CLASSIFICATION)]})
    extract_all(repo, llm, principal=AGENT)
    return _starter_id(repo)


def test_extract_classifies_starters_and_never_mines_them(repo):
    ingest_directory(repo, _sources(repo))
    llm = RoutingLLM({EXTRACT_SYSTEM: [FAKE_EXTRACTION], CLASSIFY_SYSTEM: [dict(CLASSIFICATION)]})
    result = extract_all(repo, llm, principal=AGENT)
    sid = _starter_id(repo)

    assert result.classified == [sid] and not result.failed
    assert llm.calls.count(CLASSIFY_SYSTEM) == 1 and llm.calls.count(EXTRACT_SYSTEM) == 1
    # The starter's own assertion ("repair-in-place is always safer") never becomes a claim.
    assert all(c["evidence"]["artifact_id"] != sid for c in repo.claims())

    [record] = repo.starters()
    assert record["artifact_id"] == sid and record["owner"] == "test-owner"
    assert record["concepts"] == ["concept:rebuild-over-repair"]  # unknown id dropped
    assert "proposed_concepts" not in record
    assert record["classifier"]["version"] == CLASSIFIER_VERSION
    # Starters never propose concepts; only the steelman's claims do.
    proposals = repo.proposed_concepts()
    assert all(p["first_seen_artifact"] != sid for p in proposals)
    labels = {p["label"].lower() for p in proposals}
    assert "facade routing" not in labels
    events = repo.events_path.read_text(encoding="utf-8")
    assert '"event_type": "classify"' in events

    # A second run classifies nothing new.
    again = extract_all(repo, RoutingLLM({}), principal=AGENT)
    assert again.classified == [] and sid in again.skipped and not again.failed


def test_failed_classification_is_recorded_and_retried(repo):
    ingest_directory(repo, _sources(repo))
    first = extract_all(repo, RoutingLLM({EXTRACT_SYSTEM: [FAKE_EXTRACTION]}), principal=AGENT)
    sid = _starter_id(repo)
    assert any(f.startswith(sid) for f in first.failed) and repo.starters() == []
    second = extract_all(repo, RoutingLLM({CLASSIFY_SYSTEM: [dict(CLASSIFICATION)]}), principal=AGENT)
    assert second.classified == [sid] and not second.failed


def test_connect_never_offers_a_starter_as_a_prior_position(repo):
    sid = _prepare(repo)
    note = "Should we rebuild rather than repair? Maybe route one endpoint at a time through a facade."
    cands, _ = gather_candidates(repo, note, principal=CURATOR)
    assert cands and all(c.artifact_id != sid for c in cands)


def test_starter_shortlist_pairs_starters_with_the_owners_positions(repo):
    sid = _prepare(repo)
    short = gather_starters(
        repo, "Need a way to rebuild rather than repair, one endpoint at a time.", principal=CURATOR
    )
    assert [s.artifact["id"] for s in short.starters] == [sid]
    assert short.rules and {r.kind for r in short.rules} == {"claim"}
    texts = [r.text for r in short.rules]
    assert all("rather than rebuild" not in t for t in texts)  # rejected steelman is not a rule to apply


def test_render_drops_uncited_starters_and_positions(repo):
    sid = _prepare(repo)
    short = gather_starters(repo, "rebuild rather than repair, one endpoint at a time", principal=CURATOR)
    rule = short.rules[0]
    judgment = {
        "verdict": "found",
        "starters": [
            {
                "artifact_id": sid,
                "why": "It migrates incrementally.",
                "rules": [
                    {"artifact_id": rule.artifact_id, "locator": rule.locator},
                    {"artifact_id": rule.artifact_id, "locator": "§99¶9"},
                ],
                "adaptation": "Retire the old path as soon as switching is cheaper than blindness.",
            },
            {"artifact_id": "art_000000000000", "why": "hallucinated", "rules": [], "adaptation": "x"},
        ],
    }
    out = render_starters(judgment, short)
    assert out.startswith("## Starter")
    assert f"Starting point:\nStrangler Migration Template (synthetic test fixture) ({sid}, 2025-04-10)" in out
    assert f"- {rule.text} ({rule.title}, {rule.locator}, {rule.evidence_date})" in out
    assert "§99¶9" not in out and "hallucinated" not in out
    assert render_starters({"verdict": "none", "starters": []}, short).strip() == NO_STARTER
    assert render_starters({"verdict": "found", "starters": []}, short).strip() == NO_STARTER


def test_suggest_starters_records_only_a_hash(repo):
    _prepare(repo)
    llm = RoutingLLM({SELECT_SYSTEM: [{"verdict": "none", "starters": []}]})
    out = suggest_starters(repo, "A private request to rebuild rather than repair.", llm, principal=CURATOR)
    assert out.strip() == NO_STARTER and llm.calls == [SELECT_SYSTEM]
    events = repo.events_path.read_text(encoding="utf-8")
    assert "private request" not in events and '"mode": "starters"' in events


def test_starters_pass_authorize_before_retrieval(repo):
    _prepare(repo, published=False)
    public = Principal(id="reader", role="public")
    short = gather_starters(repo, "rebuild rather than repair, one endpoint at a time", principal=public)
    assert short.starters == [] and short.denied
    llm = RoutingLLM({})
    assert suggest_starters(repo, "rebuild rather than repair", llm, principal=public).strip() == NO_STARTER
    assert llm.calls == []  # nothing denied is ever shown to the model
