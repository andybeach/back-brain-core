"""People and organizations as entities (2026-10-10 amendment).

Every person, organization and venue here is invented.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from backbrain.auth import Principal
from backbrain.entities import load_edges, load_entities
from backbrain.entity_decisions import commit_entity_decisions
from backbrain.extract import SYSTEM as EXTRACT_SYSTEM
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import LLMError
from backbrain.people import PEOPLE_SYSTEM, membership_attrs
from backbrain.profiles import ProfileError, compose, load_profiles, parse_profile
from backbrain.specs import SPEC_SYSTEM
from backbrain.store import OwnerRepo, append_jsonl, init_repo, open_repo, read_jsonl

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")
PUBLIC = Principal(id="anyone", role="public")
STAMP = "2026-10-10T12:00:00+00:00"
_ids = itertools.count(1)

ESSAY = """---
title: Notes from the Lantern Works offsite (synthetic test fixture)
date: 2026-09-14
type: essay
published: true
---

# Notes from the offsite

Priya Vantablack runs product at Lantern Works, where she has been since 2024. Everyone calls her Priya.

Tomas Ferrandiz, who advises Lantern Works, argued for the rebuild.

The Quillmark Guild sent an observer.
"""

ESSAY_READING = {
    "people": [
        {
            "label": "Priya Vantablack",
            "aliases": [{"text": "Priya", "lang": "en"}],
            "locator": "§1¶1",
        },
        {"label": "Tomas Ferrandiz", "aliases": [], "locator": "§1¶2"},
        {"label": "Nobody Anywhere", "aliases": [], "locator": "§9¶9"},  # does not resolve: dropped
    ],
    "organizations": [
        {"label": "Lantern Works", "aliases": [], "locator": "§1¶1"},
        {"label": "Quillmark Guild", "aliases": [], "locator": "§1¶3"},
    ],
    "memberships": [
        {
            "person": "Priya Vantablack",
            "organization": "Lantern Works",
            "role": "head of product",
            "valid_from": "2024",
            "valid_to": "",
            "locator": "§1¶1",
        },
        {
            "person": "Tomas Ferrandiz",
            "organization": "Lantern Works",
            # Not a role: a description of the person. Dropped, the membership is kept.
            "role": "a longtime friend who has been unwell and is going through a difficult divorce this year",
            "valid_from": "last spring",  # not an ISO date: dropped
            "valid_to": "",
            "locator": "§1¶2",
        },
        {  # an organization the reading did not list: dropped
            "person": "Tomas Ferrandiz",
            "organization": "Somewhere Else",
            "role": "",
            "valid_from": "",
            "valid_to": "",
            "locator": "§1¶2",
        },
    ],
}

MENU = """---
title: Autumn menu (synthetic test fixture)
date: 2026-09-01
type: menu
---

# Autumn

Lanternfish Sour, made by Priya Vantablack.
"""

STARTER = """---
title: Example catalog entry (synthetic test fixture)
date: 2026-01-01
type: starter
---

# Mossgate Collins

Created by Tomas Ferrandiz.
"""


@dataclass
class ScriptedLLM:
    by_system: dict[str, Callable[[str], dict[str, Any]]]
    model_name: str = "fake"
    calls: list[str] = field(default_factory=list)

    def complete_json(self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000):
        self.calls.append(system)
        respond = self.by_system.get(system)
        if respond is None:
            raise LLMError("no response scripted for this call")
        return json.loads(json.dumps(respond(user)))


def llm(people: Callable[[str], dict] = lambda _user: ESSAY_READING) -> ScriptedLLM:
    return ScriptedLLM(
        {
            EXTRACT_SYSTEM: lambda _user: {"claims": []},
            PEOPLE_SYSTEM: people,
            SPEC_SYSTEM: lambda _user: {"drinks": []},
        }
    )


@pytest.fixture
def archive(tmp_path: Path) -> OwnerRepo:
    return init_repo(tmp_path / "personal", "test-personal", profile=["beverage", "people"])


def add(repo: OwnerRepo, name: str, text: str) -> None:
    (repo.source_dir / name).write_text(text, encoding="utf-8")
    ingest_directory(repo, repo.source_dir)


def proposals(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.proposed_entities_path))


def by_label(repo: OwnerRepo) -> dict[str, dict[str, Any]]:
    return {p["label"]: p for p in proposals(repo) if p["type"] == "entity"}


def accept_all(repo: OwnerRepo) -> None:
    pending = [p for p in proposals(repo) if p["status"] == "pending"]
    rows = [{"id": f"dec_{next(_ids):04d}", "decision": "accept", "targets": [p["id"] for p in pending]}]
    append_jsonl(repo.entity_decisions_path, [{**r, "curator": "andy", "decided_at": STAMP} for r in rows])
    result = commit_entity_decisions(repo, principal=CURATOR)
    assert not result.refused and not result.waiting and not result.errors, result


# --- composing profiles ------------------------------------------------------------------------


def test_brain_json_may_name_several_profiles(archive):
    repo = open_repo(archive.root)
    assert repo.profile == ("beverage", "people")
    profile = load_profiles(repo.profile)
    assert profile.id == "beverage+people"
    assert {"person", "organization", "drink", "spec"} <= profile.active_kinds
    assert profile.profile_of(kind="person") == "people"
    assert profile.profile_of(kind="drink") == "beverage"
    assert profile.profile_of(rel="member_of") == "people"


def test_a_name_declared_by_two_profiles_is_refused():
    a = parse_profile({"id": "one", "kinds": {"person": {"active": True}}})
    b = parse_profile({"id": "two", "kinds": {"person": {"active": True}}})
    with pytest.raises(ProfileError, match="declared by both"):
        compose([a, b])
    with pytest.raises(ProfileError):
        load_profiles(["people", "people"])


def test_people_profile_is_generic_and_names_no_one():
    data = json.loads((Path(__file__).parents[1] / "profiles" / "people.json").read_text(encoding="utf-8"))
    assert set(data["kinds"]) == {"person", "organization"}
    assert set(data["relations"]) == {"member_of"}
    assert "seed_concepts" not in data
    for kind in data["kinds"].values():
        assert {"starter", "menu", "spec-sheet", "inventory"}.isdisjoint(kind["sources"])


# --- proposing ---------------------------------------------------------------------------------


def test_an_essay_proposes_its_people_organizations_and_memberships(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    result = extract_all(archive, llm(), principal=AGENT)
    assert not result.failed, result.failed
    assert len(result.people_sources) == 1

    rows = by_label(archive)
    assert set(rows) == {"Priya Vantablack", "Tomas Ferrandiz", "Lantern Works", "Quillmark Guild"}
    assert rows["Priya Vantablack"]["kind"] == "person"
    assert rows["Priya Vantablack"]["profile"] == "people"
    assert {a["text"] for a in rows["Priya Vantablack"]["aliases"]} == {"Priya Vantablack", "Priya"}
    assert rows["Lantern Works"]["kind"] == "organization"

    edges = [p for p in proposals(archive) if p["type"] == "edge"]
    assert len(edges) == 2
    attrs = {rows_label(archive, e["from"]): e["attrs"] for e in edges}
    assert attrs["Priya Vantablack"] == {"role": "head of product", "valid_from": "2024"}
    assert attrs["Tomas Ferrandiz"] == {}  # the description and the non-date were dropped
    warnings = "\n".join(result.warnings)
    assert "Nobody Anywhere" in warnings and "does not resolve" in warnings
    assert "role longer than" in warnings and "not an ISO date" in warnings
    assert "Somewhere Else" in warnings


def rows_label(repo: OwnerRepo, ref: str) -> str:
    return {p["id"]: p for p in proposals(repo)}[ref]["label"]


def test_a_person_from_a_published_essay_is_still_not_public(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    for p in proposals(archive):
        assert p["sensitivity"] == "internal"
        assert p["publication_permission"] is False
    accept_all(archive)
    assert load_entities(archive, PUBLIC) == {}
    assert load_edges(archive, PUBLIC) == {}
    assert len(load_entities(archive, CURATOR)) == 4


def test_starters_and_menus_are_never_read_for_people(archive):
    add(archive, "2026-01-01-starter.md", STARTER)
    add(archive, "2026-09-01-menu.md", MENU)
    scripted = llm()
    result = extract_all(archive, scripted, principal=AGENT)
    assert PEOPLE_SYSTEM not in scripted.calls
    assert result.people_sources == []


def test_each_artifact_is_read_for_people_once(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    again = llm()
    extract_all(archive, again, principal=AGENT)
    assert PEOPLE_SYSTEM not in again.calls
    forced = llm()
    extract_all(archive, forced, principal=AGENT, force=True)
    assert PEOPLE_SYSTEM in forced.calls
    # Reading again proposes nothing new: the same names land on the same proposals.
    assert len(by_label(archive)) == 4


def test_a_repository_without_the_people_profile_never_reads_for_people(tmp_path):
    repo = init_repo(tmp_path / "bar", "test-bar", profile="beverage")
    add(repo, "2026-09-14-offsite.md", ESSAY)
    scripted = llm()
    extract_all(repo, scripted, principal=AGENT)
    assert PEOPLE_SYSTEM not in scripted.calls


def test_a_failed_people_call_is_recorded_and_retried(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)

    def boom(_user: str) -> dict:
        raise LLMError("timeout")

    result = extract_all(archive, llm(boom), principal=AGENT)
    assert any("people proposal" in f for f in result.failed)
    retry = llm()
    extract_all(archive, retry, principal=AGENT)
    assert PEOPLE_SYSTEM in retry.calls


# --- deciding ----------------------------------------------------------------------------------


def test_accepted_people_and_memberships_are_records_of_the_people_profile(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    accept_all(archive)
    entities = {e["label"]: e for e in read_jsonl(archive.entities_path)}
    assert entities["Priya Vantablack"]["profile"] == "people"
    assert set(entities["Priya Vantablack"]) >= {"label", "aliases", "external_ids"}
    assert entities["Priya Vantablack"]["external_ids"] == {}
    edges = list(read_jsonl(archive.edges_path))
    assert {e["rel"] for e in edges} == {"member_of"}
    assert all(e["profile"] == "people" for e in edges)
    # Nothing about a person reaches canon or the nomination queue.
    assert not archive.canon_positions_path.exists() or list(read_jsonl(archive.canon_positions_path)) == []


def test_an_edit_may_not_add_anything_but_role_and_dates(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    people = [p["id"] for p in proposals(archive) if p["type"] == "entity"]
    edge = next(p for p in proposals(archive) if p["type"] == "edge")
    append_jsonl(
        archive.entity_decisions_path,
        [
            {"id": "dec_people", "decision": "accept", "targets": people, "curator": "andy", "decided_at": STAMP},
            {
                "id": "dec_notes",
                "decision": "edit",
                "target": edge["id"],
                "changes": {"attrs": {"role": "advisor", "notes": "anything personal"}},
                "curator": "andy",
                "decided_at": STAMP,
            },
        ],
    )
    result = commit_entity_decisions(archive, principal=CURATOR)
    assert any("member_of carries only role, valid_from, valid_to" in r for r in result.refused), result


@pytest.mark.parametrize(
    ("role", "start", "end", "expected"),
    [
        ("CEO", "2024-03", "2026-09-30", {"role": "CEO", "valid_from": "2024-03", "valid_to": "2026-09-30"}),
        ("", "", "", {}),
        ("advisor", "2024-13", "soon", {"role": "advisor"}),
    ],
)
def test_membership_attributes(role, start, end, expected):
    assert membership_attrs(role, start, end)[0] == expected


def test_speaker_labels_are_not_part_of_a_name(archive):
    reading = {
        "people": [
            {
                "label": "Priya Vantablack (Lantern Works)",
                "aliases": [
                    {"text": "Priya Vantablack (Lantern Works)", "lang": "und"},
                    {"text": "Priya", "lang": "en"},
                ],
                "locator": "§1¶1",
            }
        ],
        "organizations": [{"label": "Lantern Works", "aliases": [], "locator": "§1¶1"}],
        "memberships": [
            {
                "person": "Priya Vantablack (Lantern Works)",
                "organization": "Lantern Works",
                "role": "",
                "valid_from": "",
                "valid_to": "",
                "locator": "§1¶1",
            }
        ],
    }
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(lambda _user: reading), principal=AGENT)
    person = by_label(archive)["Priya Vantablack"]
    assert {a["text"] for a in person["aliases"]} == {"Priya Vantablack", "Priya"}
    assert len([p for p in proposals(archive) if p["type"] == "edge"]) == 1


# --- the curate desk for entities --------------------------------------------------------------


def web(decision_id: str, action: str, *, by: str = "andy", **fields: Any) -> dict[str, Any]:
    return {
        "decision_id": decision_id,
        "subject": "entity",
        "action": action,
        "decided_by": by,
        "decided_at": STAMP,
        **fields,
    }


def test_entity_queue_lists_pending_proposals_with_evidence(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    queue = json.loads(archive.entity_queue_path.read_text(encoding="utf-8"))
    assert queue["schema"] == 1 and queue["curator"] == "andy"
    entities = {e["label"]: e for e in queue["proposals"] if e["type"] == "entity"}
    assert set(entities) == {"Priya Vantablack", "Tomas Ferrandiz", "Lantern Works", "Quillmark Guild"}
    priya = entities["Priya Vantablack"]
    assert priya["kind"] == "person" and priya["aliases"] == ["Priya"]
    assert priya["allowed"] == ["accept", "reject", "edit", "merge"]
    source = priya["sources"][0]
    assert source["date"] == "2026-09-14" and source["locator"] == "§1¶1"
    assert source["excerpt"].startswith("Priya Vantablack runs product at Lantern Works")
    edges = [e for e in queue["proposals"] if e["type"] == "edge"]
    assert {(e["from"]["label"], e["to"]["label"]) for e in edges} == {
        ("Priya Vantablack", "Lantern Works"),
        ("Tomas Ferrandiz", "Lantern Works"),
    }
    assert all(e["allowed"] == ["accept", "reject", "edit"] for e in edges)


def test_web_decisions_accept_people_and_memberships(archive):
    from backbrain.curate import apply_decisions

    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    queue = json.loads(archive.entity_queue_path.read_text(encoding="utf-8"))["proposals"]
    people = [e["id"] for e in queue if e["type"] == "entity"]
    edges = [e["id"] for e in queue if e["type"] == "edge"]
    result = apply_decisions(
        archive,
        [
            web("w1", "accept", targets=people),
            web("w2", "accept", targets=edges),
        ],
    )
    assert [r["outcome"] for r in result.applied] == ["applied", "applied"], result
    assert len(list(read_jsonl(archive.entities_path))) == 4
    assert len(list(read_jsonl(archive.edges_path))) == 2
    log = [r for r in read_jsonl(archive.applied_decisions_path) if r.get("subject") == "entity"]
    assert {r["decision_id"] for r in log} == {"w1", "w2"}
    # The queue is empty now, and a replayed decision is skipped.
    assert json.loads(archive.entity_queue_path.read_text(encoding="utf-8"))["proposals"] == []
    again = apply_decisions(archive, [web("w1", "accept", targets=people)])
    assert again.skipped == ["w1"]


def test_web_entity_decisions_are_the_curators_and_fit_the_queue(archive):
    from backbrain.curate import apply_decisions

    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, llm(), principal=AGENT)
    queue = json.loads(archive.entity_queue_path.read_text(encoding="utf-8"))["proposals"]
    priya = next(e for e in queue if e.get("label") == "Priya Vantablack")
    edge = next(e for e in queue if e["type"] == "edge")
    result = apply_decisions(
        archive,
        [
            web("x1", "accept", by="someone-else", target=priya["id"]),
            web("x2", "merge", target=edge["id"], into=priya["id"]),
            web("x3", "accept", target="prop_gone"),
            web("x4", "edit", target=priya["id"], changes={"label": "Priya V. Vantablack"}),
        ],
    )
    outcomes = {r["decision_id"]: (r["outcome"], r["detail"]) for r in result.applied + result.refused + result.stale}
    assert outcomes["x1"][0] == "refused" and "denied" in outcomes["x1"][1]
    assert outcomes["x2"][0] == "refused" and "merge is not allowed" in outcomes["x2"][1]
    assert outcomes["x3"][0] == "stale"
    assert outcomes["x4"][0] == "applied"
    labels = {e["label"] for e in read_jsonl(archive.entities_path)}
    assert labels == {"Priya V. Vantablack"}


# --- long artifacts --------------------------------------------------------------------------


def test_a_long_artifact_is_read_in_sections_and_names_carry_across(archive, monkeypatch):
    import backbrain.people as people

    monkeypatch.setattr(people, "PEOPLE_CHUNK_CHARS", 120)
    seen: list[str] = []

    def reading(user: str) -> dict:
        seen.append(user)
        if "Priya" in user:
            return {
                "people": [{"label": "Priya Vantablack", "aliases": [], "locator": "§1¶1"}],
                "organizations": [{"label": "Lantern Works", "aliases": [], "locator": "§1¶1"}],
                "memberships": [],
            }
        # A later section names Lantern Works again and ties a new person to it.
        return {
            "people": [{"label": "Tomas Ferrandiz", "aliases": [], "locator": "§1¶2"}],
            "organizations": [{"label": "Lantern Works", "aliases": [], "locator": "§1¶2"}],
            "memberships": [
                {
                    "person": "Tomas Ferrandiz",
                    "organization": "Lantern Works",
                    "role": "adviser",
                    "valid_from": "",
                    "valid_to": "",
                    "locator": "§1¶2",
                }
            ],
        }

    add(archive, "2026-09-14-offsite.md", ESSAY)
    result = extract_all(archive, llm(reading), principal=AGENT)
    assert not result.failed, result.failed
    assert len(seen) >= 2, "read in more than one call"
    assert "(part 1 of" in seen[0]
    rows = by_label(archive)
    assert {"Priya Vantablack", "Tomas Ferrandiz", "Lantern Works"} <= set(rows)
    assert sum(p["type"] == "entity" and p["label"] == "Lantern Works" for p in proposals(archive)) == 1
    edges = [p for p in proposals(archive) if p["type"] == "edge"]
    assert [rows_label(archive, e["from"]) for e in edges] == ["Tomas Ferrandiz"]


def test_a_section_with_too_many_names_for_one_answer_is_read_again_in_halves(archive, monkeypatch):
    # A section can be short and still name more people and organizations than one response can list.
    # A truncated reading is read again as two halves; what each half names is kept.
    import backbrain.people as people
    from backbrain.llm import LLMTruncated

    seen: list[str] = []

    def reading(user: str) -> dict:
        seen.append(user)
        if "Priya" in user and "Tomas" in user:
            raise LLMTruncated("response truncated at max_tokens (64000)")
        if "Priya" in user:
            return {
                "people": [{"label": "Priya Vantablack", "aliases": [], "locator": "§1¶1"}],
                "organizations": [{"label": "Lantern Works", "aliases": [], "locator": "§1¶1"}],
                "memberships": [],
            }
        if "Tomas" in user:
            return {
                "people": [{"label": "Tomas Ferrandiz", "aliases": [], "locator": "§1¶2"}],
                "organizations": [],
                "memberships": [],
            }
        return {"people": [], "organizations": [], "memberships": []}

    scripted = llm(reading)
    add(archive, "2026-09-14-offsite.md", ESSAY)
    result = extract_all(archive, scripted, principal=AGENT)
    assert not result.failed, result.failed
    assert len(seen) >= 3, "the whole, then each half"
    assert "first half" in seen[1] and "second half" in seen[-1]
    assert {"Priya Vantablack", "Tomas Ferrandiz", "Lantern Works"} <= set(by_label(archive))
    assert people.PEOPLE_MAX_TOKENS > 16000


def test_a_single_block_that_still_truncates_fails_the_artifact(archive):
    from backbrain.llm import LLMTruncated

    def reading(_user: str) -> dict:
        raise LLMTruncated("response truncated at max_tokens (64000)")

    add(archive, "2026-09-14-offsite.md", ESSAY)
    result = extract_all(archive, llm(reading), principal=AGENT)
    assert any("people proposal" in f and "max_tokens" in f for f in result.failed)


def test_people_readings_ask_for_room_beyond_the_default(archive):
    import backbrain.people as people

    budgets: list[int] = []
    scripted = llm()
    original = scripted.complete_json

    def spy(*, system: str, user: str, schema: dict, max_tokens: int = 16000):
        if system == PEOPLE_SYSTEM:
            budgets.append(max_tokens)
        return original(system=system, user=user, schema=schema, max_tokens=max_tokens)

    scripted.complete_json = spy  # type: ignore[method-assign]
    add(archive, "2026-09-14-offsite.md", ESSAY)
    extract_all(archive, scripted, principal=AGENT)
    assert budgets and set(budgets) == {people.PEOPLE_MAX_TOKENS}


def test_sections_keep_blocks_whole_and_in_order():
    from backbrain.blocks import Block
    from backbrain.people import people_sections

    blocks = [Block(1, i, "", "x" * 50) for i in range(1, 7)]
    sections = people_sections(blocks, limit=150)
    assert [b for s in sections for b in s] == blocks
    assert all(s for s in sections) and len(sections) == 3
    assert people_sections([Block(1, 1, "", "y" * 500)], limit=100) == [[Block(1, 1, "", "y" * 500)]]
