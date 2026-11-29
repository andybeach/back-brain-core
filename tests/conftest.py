from __future__ import annotations

from pathlib import Path

import pytest

from backbrain.store import OwnerRepo, init_repo, write_jsonl

FIXTURES = Path(__file__).parent / "fixtures"

SEED_CONCEPTS = [
    {
        "id": "concept:rebuild-over-repair",
        "owner": "test-owner",
        "label": "Rebuild over repair",
        "aliases": ["rebuild rather than repair"],
        "created_by": "curator",
    },
    {
        "id": "concept:switching-costs",
        "owner": "test-owner",
        "label": "Switching costs",
        "aliases": ["cost of switching"],
        "created_by": "curator",
    },
]


@pytest.fixture
def repo(tmp_path: Path) -> OwnerRepo:
    r = init_repo(tmp_path / "owner-repo", "test-owner")
    write_jsonl(r.concepts_path, SEED_CONCEPTS)
    return r


@pytest.fixture
def steelman_source(repo: OwnerRepo) -> Path:
    src = repo.source_dir
    (src / "2025-03-02-steelman.md").write_text(
        (FIXTURES / "steelman_passage.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return src
