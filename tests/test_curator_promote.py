"""Only the partition's curator may promote, on every promote path.

A principal with the curator role whose id is not brain.json's ``curator.id`` is
denied promotion by the nominations commit, the canon conflict audit and entity
decisions; the named curator still succeeds. Every name here is invented.
"""

from __future__ import annotations

import pytest

from backbrain.auth import Principal
from backbrain.conflicts import apply_conflict_decisions, canon_access
from backbrain.entity_decisions import commit_entity_decisions
from backbrain.nominations import commit_nominations
from backbrain.store import CONFIG_FILE, OwnerRepo, init_repo, open_repo, read_json, write_json, write_jsonl
from tests.conftest import SEED_CONCEPTS
from tests.test_conflicts import OLD, _decide, _pair_audit
from tests.test_entities import CATALOG, add_starter, decide, prop, run_extract
from tests.test_nominations import _prepare, _tick

NAMED = Principal(id="quinn", role="curator")  # the curator brain.json names
OTHER = Principal(id="andy", role="curator")  # curator role, but not this partition's curator


def _name_curator(repo: OwnerRepo, curator_id: str) -> OwnerRepo:
    config = read_json(repo.root / CONFIG_FILE)
    write_json(repo.root / CONFIG_FILE, {**config, "curator": {"id": curator_id}})
    reopened = open_repo(repo.root)
    assert reopened.curator == curator_id
    return reopened


def test_default_curator_is_unchanged(repo):
    assert repo.curator == "andy"


def test_nominations_commit_denies_another_curator(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    ticked = _tick(text, "NOM-001", "promote")
    repo = _name_curator(repo, NAMED.id)

    repo.nominations_path.write_text(ticked, encoding="utf-8")
    result = commit_nominations(repo, principal=OTHER)
    assert not result.promoted and "only the partition's curator may promote" in result.errors[0]
    assert repo.canon_positions() == []

    repo.nominations_path.write_text(ticked, encoding="utf-8")
    result = commit_nominations(repo, principal=NAMED)
    assert not result.errors, result.errors
    assert len(result.promoted) == 1 and repo.canon_positions()[0]["promoted_by"] == NAMED.id


def test_canon_conflict_path_denies_another_curator(repo, steelman_source):
    _pair_audit(repo, steelman_source)
    _decide(repo, "CONFLICT-001", "supersede (newer replaces older)")
    repo = _name_curator(repo, NAMED.id)
    before = repo.canon_positions_path.read_bytes()
    canon = {c["id"]: c for c in repo.canon_positions()}

    auth = canon_access(repo, OTHER, "promote", canon[OLD])
    assert not auth.allowed and auth.reason == "only the partition's curator may promote"
    assert canon_access(repo, NAMED, "promote", canon[OLD]).allowed

    out = apply_conflict_decisions(repo, repo.canon_positions(), principal=OTHER, actor=OTHER.id)
    assert not out.applied and "only the partition's curator may promote" in out.errors[0]
    assert repo.canon_positions_path.read_bytes() == before and not repo.relations()

    result = commit_nominations(repo, principal=NAMED)
    assert not result.errors, result.errors
    assert result.conflicts_applied and repo.relations()


@pytest.fixture
def bev(tmp_path) -> OwnerRepo:
    r = init_repo(tmp_path / "bev-repo", "test-owner", profile="beverage")
    write_jsonl(r.concepts_path, SEED_CONCEPTS)
    return r


def test_entity_decisions_deny_another_curator(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    decide(bev, "accept", prop(bev, "ingredient", "whiskey")["id"])
    bev = _name_curator(bev, NAMED.id)

    result = commit_entity_decisions(bev, principal=OTHER)
    assert result.applied == [] and "only the partition's curator may promote" in result.errors[0]
    assert not bev.entities_path.exists()

    result = commit_entity_decisions(bev, principal=NAMED)
    assert len(result.applied) == 1 and not result.errors


# 2026-11-25 amendment: brain.json ``admin`` may promote on the curator's behalf, labelled as such.


def _name_admin(repo: OwnerRepo, curator_id: str, admin_id: str) -> OwnerRepo:
    config = read_json(repo.root / CONFIG_FILE)
    write_json(repo.root / CONFIG_FILE, {**config, "curator": {"id": curator_id}, "admin": {"id": admin_id}})
    reopened = open_repo(repo.root)
    assert (reopened.curator, reopened.admin) == (curator_id, admin_id)
    return reopened


def test_admin_promotes_for_the_curator_and_is_labelled(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo = _name_admin(repo, NAMED.id, OTHER.id)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "promote"), encoding="utf-8")
    result = commit_nominations(repo, principal=OTHER)
    assert not result.errors, result.errors
    [row] = repo.canon_positions()
    assert row["promoted_by"] == OTHER.id
    assert row["promoted_as"] == "admin" and row["on_behalf_of"] == NAMED.id


def test_curator_promotion_carries_no_admin_label(repo, steelman_source):
    text = _prepare(repo, steelman_source)
    repo = _name_admin(repo, NAMED.id, OTHER.id)
    repo.nominations_path.write_text(_tick(text, "NOM-001", "promote"), encoding="utf-8")
    assert not commit_nominations(repo, principal=NAMED).errors
    [row] = repo.canon_positions()
    assert "promoted_as" not in row and "on_behalf_of" not in row


def test_admin_key_must_name_an_id(repo):
    from backbrain.store import OwnerRepoError

    config = read_json(repo.root / CONFIG_FILE)
    write_json(repo.root / CONFIG_FILE, {**config, "admin": "andy"})
    with pytest.raises(OwnerRepoError):
        open_repo(repo.root)
