"""R2-5: an opposing argument Andy develops and then rejects must never be eligible for nomination.

The offline test drives the pipeline with a fake model that returns a realistic
extraction of the steelman fixture and checks the eligibility plumbing. The live
test runs the real extractor against the same fixture and is opt-in
(``BRAIN_LIVE_TESTS=1``) because it costs money and needs credentials.
"""

from __future__ import annotations

import os

import pytest

from backbrain.auth import Principal
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import FakeLLM
from backbrain.nominations import is_eligible, parse_nominations

AGENT = Principal(id="extractor", role="agent")

FAKE_EXTRACTION = {
    "claims": [
        {
            "statement": "Teams should repair their existing pipeline rather than rebuild it, because the fixes encode institutional memory.",
            "asserted_by": {"id": "andy", "type": "person"},
            "stance": "rejected",
            "locator": "§2¶1",
            "quote": "Teams that repair their existing pipeline instead of rebuilding it keep every hard-won edge case.",
            "concepts": ["concept:rebuild-over-repair"],
            "proposed_concepts": ["institutional memory"],
            "confidence": 0.9,
        },
        {
            "statement": "A team should rebuild rather than repair whenever the cost of switching is lower than the cost of not being able to see what the system knows.",
            "asserted_by": {"id": "andy", "type": "person"},
            "stance": "endorsed",
            "locator": "§3¶1",
            "quote": "I hold that a team should rebuild rather than repair whenever the cost of switching is lower",
            "concepts": ["concept:rebuild-over-repair", "concept:switching-costs", "concept:not-in-vocabulary"],
            "proposed_concepts": [],
            "confidence": 0.95,
        },
        {
            "statement": "Most rebuilds lose something nobody knew was there.",
            "asserted_by": {"id": "Andy", "type": "person"},
            "stance": "uncertain",
            "locator": "§99¶9",
            "quote": "Most rebuilds I have watched lost something that nobody knew was there until a client called.",
            "concepts": [],
            "proposed_concepts": [],
            "confidence": 0.6,
        },
    ]
}


def test_is_eligible_rules():
    base = {
        "type": "position",
        "status": "staged",
        "asserted_by": {"id": "andy", "type": "person"},
        "stance": "endorsed",
    }
    assert is_eligible(base)
    assert not is_eligible({**base, "stance": "rejected"})
    assert not is_eligible({**base, "stance": "reported"})
    assert not is_eligible({**base, "stance": "uncertain"})
    assert not is_eligible({**base, "asserted_by": {"id": "some-vendor", "type": "organization"}})
    assert not is_eligible({**base, "status": "promoted"})


def test_rejected_steelman_never_reaches_queue(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    llm = FakeLLM([FAKE_EXTRACTION])
    result = extract_all(repo, llm, principal=AGENT)
    assert result.claims_added == 3 and not result.warnings[:0]

    claims = repo.claims()
    by_stance = {c["stance"]: c for c in claims}
    assert set(by_stance) == {"rejected", "endorsed", "uncertain"}
    # Unknown concept id was routed to proposals, not attached.
    assert by_stance["endorsed"]["concepts"] == ["concept:rebuild-over-repair", "concept:switching-costs"]
    labels = {p["label"].lower() for p in repo.proposed_concepts()}
    assert "institutional memory" in labels and "not in vocabulary" in labels
    # Bad locator repaired from the quote; asserter normalized.
    assert by_stance["uncertain"]["evidence"]["locator"] == "§2¶2"
    assert by_stance["uncertain"]["asserted_by"]["id"] == "andy"

    queue = parse_nominations(repo.nominations_path.read_text(encoding="utf-8"))
    assert [b.claim_ids for b in queue] == [[by_stance["endorsed"]["id"]]]
    text = repo.nominations_path.read_text(encoding="utf-8")
    assert "repair their existing pipeline rather than rebuild" not in text

    # The prompt the model saw carried the seed vocabulary and real locators.
    assert "concept:rebuild-over-repair" in llm.calls[0]["user"]
    assert "[§3¶1]" in llm.calls[0]["user"]


def test_each_claim_carries_only_its_own_proposals(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    by_stance = {c["stance"]: c for c in repo.claims()}
    assert by_stance["rejected"]["proposed_concepts"] == ["institutional memory"]
    assert by_stance["endorsed"]["proposed_concepts"] == ["not in vocabulary"]  # not the earlier claim's too
    assert by_stance["uncertain"]["proposed_concepts"] == []
    counts = {p["label"].lower(): p["count"] for p in repo.proposed_concepts()}
    assert counts == {"institutional memory": 1, "not in vocabulary": 1}


def test_extract_is_idempotent_per_extractor_version(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    again = extract_all(repo, FakeLLM([]), principal=AGENT)
    assert again.processed == [] and len(again.skipped) == 1


def test_extract_denied_outside_owner_scope(repo, steelman_source):
    ingest_directory(repo, steelman_source)
    artifact = next(repo.iter_artifacts())
    artifact["owner"] = "someone-else"
    repo.write_artifact(artifact, repo.read_artifact_content(artifact["id"]))
    result = extract_all(repo, FakeLLM([]), principal=AGENT)
    assert result.processed == [] and result.denied and "owner mismatch" in result.denied[0]


@pytest.mark.skipif(
    os.environ.get("BRAIN_LIVE_TESTS") != "1", reason="set BRAIN_LIVE_TESTS=1 to run against the real model"
)
def test_live_extractor_does_not_nominate_rejected_argument(repo, steelman_source):
    from backbrain.llm import AnthropicLLM

    ingest_directory(repo, steelman_source)
    result = extract_all(repo, AnthropicLLM(), principal=AGENT)
    assert result.claims_added >= 2, result.warnings
    eligible = [c for c in repo.claims() if is_eligible(c)]
    assert eligible, "the endorsed rebuild position should be nominated"
    for c in eligible:
        assert "repair" not in c["statement"].lower() or "rebuild" in c["statement"].lower(), c["statement"]
        assert c["evidence"]["locator"].startswith("§3"), c
