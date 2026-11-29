from __future__ import annotations

from backbrain.blocks import find_block, split_blocks
from backbrain.ingest import ingest_directory, parse_front_matter


def test_front_matter_and_locators(repo, steelman_source):
    result = ingest_directory(repo, steelman_source)
    assert len(result.created) == 1
    m = result.created[0]
    assert m["title"].startswith("Repair Is Not a Strategy")
    assert m["evidence_date"] == "2025-03-02"
    assert m["evidence_date_confidence"] == "stated"
    assert m["publication_permission"] is True
    assert m["owner"] == "test-owner"
    assert m["content_hash"].startswith("sha256:")
    blocks = split_blocks(repo.read_artifact_content(m["id"]))
    assert [loc["locator"] for loc in m["locators"]] == [b.locator for b in blocks]
    # Section 3 ("Why I still reject it") paragraph 1 holds the endorsed position.
    b = find_block(blocks, "§3¶1")
    assert b is not None and "rebuild rather than repair" in b.text


def test_duplicate_exact_version_rejected(repo, steelman_source):
    first = ingest_directory(repo, steelman_source)
    second = ingest_directory(repo, steelman_source)
    assert len(first.created) == 1
    assert second.created == []
    assert "duplicate" in second.skipped[0][1]
    assert len(list(repo.iter_artifacts())) == 1


def test_changed_source_becomes_new_version(repo, steelman_source):
    first = ingest_directory(repo, steelman_source)
    path = next(steelman_source.glob("*.md"))
    path.write_text(path.read_text(encoding="utf-8") + "\nA new closing paragraph.\n", encoding="utf-8")
    second = ingest_directory(repo, steelman_source)
    assert len(second.created) == 1
    assert second.created[0]["previous_version"] == first.created[0]["id"]


def test_date_inferred_from_filename_when_front_matter_missing(repo):
    (repo.source_dir / "2024-11-05-note.md").write_text("# A note\n\nBody text here.\n", encoding="utf-8")
    result = ingest_directory(repo, repo.source_dir)
    m = result.created[0]
    assert m["evidence_date"] == "2024-11-05"
    assert m["evidence_date_confidence"] == "inferred"
    assert m["publication_permission"] is False


def test_parse_front_matter_absent():
    meta, body = parse_front_matter("# Title\n\ntext")
    assert meta == {} and body.startswith("# Title")
