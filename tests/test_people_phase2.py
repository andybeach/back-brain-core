"""People phase 2 (2026-10-10): claims about entities, and the curator's own person record.

Every person, organization and claim here is invented.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from backbrain import PEOPLE_PROPOSER_VERSION
from backbrain.about import AboutResolver, BindError, bind_curator, curator_person, declare_curator_person
from backbrain.auth import Principal
from backbrain.cli import main
from backbrain.curate import apply_decisions
from backbrain.extract import SYSTEM as EXTRACT_SYSTEM
from backbrain.extract import extract_all
from backbrain.llm import LLMError
from backbrain.nominations import build_queue, commit_nominations, is_eligible, parse_nominations
from backbrain.people import PEOPLE_SYSTEM
from backbrain.specs import SPEC_SYSTEM
from backbrain.store import (
    OwnerRepo,
    OwnerRepoError,
    init_repo,
    open_repo,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from tests.test_people import (
    AGENT,
    CURATOR,
    ESSAY,
    ESSAY_READING,
    PUBLIC,
    STAMP,
    ScriptedLLM,
    accept_all,
    add,
)

ROOT = Path(__file__).resolve().parents[1]
CLAIM_RE = re.compile(r"^- `(claim_[0-9a-f]{12})` \[[^\]]*\] (.*)$", re.MULTILINE)

ESSAY_CLAIMS = {
    "claims": [
        {
            "statement": "Andy holds that Lantern Works should rebuild its pipeline rather than repair it.",
            "asserted_by": {"id": "andy", "type": "person"},
            "stance": "endorsed",
            "locator": "§1¶2",
            "quote": "argued for the rebuild",
            "concepts": [],
            "proposed_concepts": [],
            "confidence": 0.9,
        },
        {
            "statement": "Andy holds that Priya Vantablack was right to slow the quarterly launch.",
            "asserted_by": {"id": "andy", "type": "person"},
            "stance": "endorsed",
            "locator": "§1¶1",
            "quote": "Priya Vantablack runs product at Lantern Works",
            "concepts": [],
            "proposed_concepts": [],
            "confidence": 0.8,
        },
    ]
}

SECOND = """---
title: A later note on the guild (synthetic test fixture)
date: 2026-09-20
type: note
---

# Later

Priya Vantablack spoke at the Quillmark Guild.
"""


def shown_claims(user: str) -> dict[str, str]:
    """claim id -> statement for the claims the people prompt lists (not the prompt's own example)."""
    return dict(CLAIM_RE.findall(user.split("## Claims staged from this", 1)[1]))


def reading_with_links(user: str) -> dict[str, Any]:
    """The essay's people reading, linking each shown claim by the name its statement uses."""
    shown = shown_claims(user)
    out = json.loads(json.dumps(ESSAY_READING))

    def about(name: str) -> list[str]:
        return [cid for cid, statement in shown.items() if name in statement]

    for item in out["people"] + out["organizations"]:
        item["claims"] = about(item["label"])
    # An id that was never shown, and a link on a name whose locator does not resolve: both dropped.
    out["people"][0]["claims"].append("claim_000000000000")
    out["people"][2]["claims"] = list(shown)
    return out


def second_reading(user: str) -> dict[str, Any]:
    shown = shown_claims(user)
    return {
        "people": [{"label": "Priya Vantablack", "aliases": [], "locator": "§1¶1", "claims": list(shown)}],
        "organizations": [{"label": "Quillmark Guild", "aliases": [], "locator": "§1¶1", "claims": []}],
        "memberships": [],
    }


def scripted(claims: Any = None, people: Any = reading_with_links) -> ScriptedLLM:
    return ScriptedLLM(
        {
            EXTRACT_SYSTEM: claims or (lambda _user: ESSAY_CLAIMS),
            PEOPLE_SYSTEM: people,
            SPEC_SYSTEM: lambda _user: {"drinks": []},
        }
    )


def claims_by_statement(repo) -> dict[str, dict[str, Any]]:
    return {c["statement"].split(" holds that ")[1].split(" ")[0]: c for c in read_jsonl(repo.claims_path)}


def labels(repo) -> dict[str, str]:
    """id -> label for every proposal and accepted entity."""
    rows = list(read_jsonl(repo.proposed_entities_path)) + list(read_jsonl(repo.entities_path))
    return {r["id"]: r.get("label", "") for r in rows}


@pytest.fixture
def archive(tmp_path: Path) -> OwnerRepo:
    return init_repo(tmp_path / "personal", "test-personal", profile=["beverage", "people"])


@pytest.fixture
def linked(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)
    result = extract_all(archive, scripted(), principal=AGENT)
    assert not result.failed, result.failed
    return archive, result


# --- proposing links ----------------------------------------------------------------------------


def test_the_people_reading_links_claims_to_who_they_are_about(linked):
    repo, result = linked
    claims = claims_by_statement(repo)
    names = labels(repo)
    assert [names[r] for r in claims["Lantern"]["about"]] == ["Lantern Works"]
    assert [names[r] for r in claims["Priya"]["about"]] == ["Priya Vantablack"]
    assert all(r.startswith("prop_") for c in claims.values() for r in c["about"])
    assert claims["Priya"]["about_proposer"]["version"] == PEOPLE_PROPOSER_VERSION == "propose-people/0.2.0"
    assert result.about_links == 2
    warnings = "\n".join(result.warnings)
    assert "claim_000000000000" in warnings and "not a claim shown" in warnings
    # Nobody Anywhere's locator does not resolve, so the links it asked for are not made.
    assert "Nobody Anywhere" not in {names.get(r) for c in claims.values() for r in c["about"]}
    event = next(e for e in read_jsonl(repo.events_path) if e.get("proposer") == PEOPLE_PROPOSER_VERSION)
    assert event["about_links"] == 2


def test_the_people_reading_is_shown_only_this_artifacts_open_claims(linked):
    repo, _ = linked
    seen: list[str] = []

    def reading(user: str) -> dict[str, Any]:
        seen.append(user)
        out = second_reading(user)
        out["people"][0]["claims"] += [c["id"] for c in read_jsonl(repo.claims_path)]  # the essay's claims
        return out

    add(repo, "2026-09-20-later.md", SECOND)
    later_claim = {
        "claims": [
            {
                **ESSAY_CLAIMS["claims"][1],
                "statement": "Andy holds that Priya Vantablack chose the right guild.",
                "quote": "Priya Vantablack spoke at the Quillmark Guild.",
            }
        ]
    }
    result = extract_all(repo, scripted(lambda _u: later_claim, reading), principal=AGENT)
    assert len(seen) == 1
    assert list(shown_claims(seen[0]).values()) == ["Andy holds that Priya Vantablack chose the right guild."]
    essay_ids = {c["id"] for c in read_jsonl(repo.claims_path) if "guild" not in c["statement"]}
    assert sum(1 for w in result.warnings if "not a claim shown" in w) == len(essay_ids)
    for c in read_jsonl(repo.claims_path):
        if c["id"] in essay_ids:  # untouched by the second artifact's reading
            assert len(c["about"]) == 1


def test_a_link_to_an_accepted_person_uses_the_entity_id(linked):
    repo, _ = linked
    accept_all(repo)
    add(repo, "2026-09-20-later.md", SECOND)
    later_claim = {
        "claims": [{**ESSAY_CLAIMS["claims"][1], "statement": "Andy holds that Priya Vantablack chose well."}]
    }
    later_claim["claims"][0]["locator"] = "§1¶1"
    extract_all(repo, scripted(lambda _u: later_claim, second_reading), principal=AGENT)
    claim = next(c for c in read_jsonl(repo.claims_path) if "chose well" in c["statement"])
    entities = {e["label"]: e["id"] for e in read_jsonl(repo.entities_path)}
    assert claim["about"] == [entities["Priya Vantablack"]]


def test_a_failed_extraction_holds_the_people_reading_until_it_succeeds(archive):
    add(archive, "2026-09-14-offsite.md", ESSAY)

    def boom(_user: str) -> dict:
        raise LLMError("timeout")

    first = scripted(claims=boom)
    extract_all(archive, first, principal=AGENT)
    assert PEOPLE_SYSTEM not in first.calls
    second = scripted()
    extract_all(archive, second, principal=AGENT)
    assert PEOPLE_SYSTEM in second.calls
    assert all(c.get("about") for c in read_jsonl(archive.claims_path))


def test_claims_with_links_round_trip_and_fit_the_schema(linked):
    repo, _ = linked
    schema = json.loads((ROOT / "schemas" / "claim.schema.json").read_text(encoding="utf-8"))
    pattern = re.compile(schema["properties"]["about"]["items"]["pattern"])
    rows = list(read_jsonl(repo.claims_path))
    for claim in rows:
        assert set(claim) <= set(schema["properties"])
        assert all(pattern.match(r) for r in claim["about"])
    write_jsonl(repo.claims_path, rows)
    assert list(read_jsonl(repo.claims_path)) == rows
    # A later run that does not read for people leaves the links alone.
    extract_all(repo, scripted(), principal=AGENT)
    assert [c["about"] for c in read_jsonl(repo.claims_path)] == [c["about"] for c in rows]


# --- privacy -----------------------------------------------------------------------------------


def test_a_link_takes_the_stricter_of_record_and_evidence(linked):
    repo, _ = linked
    claims = claims_by_statement(repo)
    # The essay is published and public; the person proposal is internal and not publishable.
    artifact = repo.get_artifact(claims["Priya"]["evidence"]["artifact_id"])
    assert artifact["sensitivity"] == "public" and artifact["publication_permission"] is True
    [entry] = AboutResolver(repo).for_claims([claims["Priya"]])
    assert entry["sensitivity"] == "internal" and entry["publication_permission"] is False

    # A confidential artifact makes the link confidential, even for a public, publishable record.
    proposals = list(read_jsonl(repo.proposed_entities_path))
    for p in proposals:
        p.update(sensitivity="public", publication_permission=True)
    write_jsonl(repo.proposed_entities_path, proposals)
    manifest = repo.artifact_manifest_path(artifact["id"])
    write_json(manifest, {**artifact, "sensitivity": "confidential"})
    [entry] = AboutResolver(repo).for_claims([claims["Priya"]])
    assert entry["sensitivity"] == "confidential" and entry["publication_permission"] is True


def test_a_link_never_makes_a_person_more_public(linked):
    repo, _ = linked
    accept_all(repo)
    claims = claims_by_statement(repo)
    both = [claims["Priya"], claims["Lantern"]]
    assert {e["label"] for e in AboutResolver(repo, PUBLIC).for_claims(both)} == set()
    # The organization is made public by the curator; the person stays internal.
    rows = list(read_jsonl(repo.entities_path))
    for e in rows:
        if e["label"] == "Lantern Works":
            e.update(sensitivity="public", publication_permission=True)
    write_jsonl(repo.entities_path, rows)
    assert {e["label"] for e in AboutResolver(repo, PUBLIC).for_claims(both)} == {"Lantern Works"}
    assert {e["label"] for e in AboutResolver(repo).for_claims(both)} == {"Lantern Works", "Priya Vantablack"}


# --- the nomination queue ----------------------------------------------------------------------


def test_queue_entries_carry_who_they_are_about(linked):
    repo, _ = linked
    queue = read_json(repo.queue_path)
    about = {e["label"]: e for n in queue["nominations"] for e in n.get("about", [])}
    assert set(about) == {"Lantern Works", "Priya Vantablack"}
    assert about["Priya Vantablack"]["status"] == "proposed" and about["Priya Vantablack"]["kind"] == "person"
    assert about["Priya Vantablack"]["sensitivity"] == "internal"
    assert queue["schema"] == 1 and "curator_person" not in queue
    text = repo.nominations_path.read_text(encoding="utf-8")
    assert "About:\n- Priya Vantablack (person, pending) prop_" in text

    accept_all(repo)
    queue = build_queue(repo)
    about = {e["label"]: e for n in queue["nominations"] for e in n.get("about", [])}
    assert about["Priya Vantablack"]["status"] == "accepted" and about["Priya Vantablack"]["id"].startswith("ent_")


def test_queue_leaves_out_a_record_the_curator_may_not_see(linked):
    repo, _ = linked
    accept_all(repo)
    rows = list(read_jsonl(repo.entities_path))
    for e in rows:
        if e["label"] == "Priya Vantablack":
            e["owner"] = "someone-else"  # owner mismatch: authorize() denies
    write_jsonl(repo.entities_path, rows)
    labels_seen = {e["label"] for n in build_queue(repo)["nominations"] for e in n.get("about", [])}
    assert labels_seen == {"Lantern Works"}


def test_a_queue_without_links_is_unchanged(repo, steelman_source):
    from backbrain.ingest import ingest_directory
    from backbrain.llm import FakeLLM
    from tests.test_position_attribution import FAKE_EXTRACTION

    ingest_directory(repo, steelman_source)
    extract_all(repo, FakeLLM([FAKE_EXTRACTION]), principal=AGENT)
    queue = read_json(repo.queue_path)
    assert all("about" not in n for n in queue["nominations"]) and "curator_person" not in queue
    assert "\nAbout:\n" not in repo.nominations_path.read_text(encoding="utf-8")


# --- deciding with links -----------------------------------------------------------------------


def _nomination_for(repo, word: str) -> dict[str, Any]:
    return next(n for n in build_queue(repo)["nominations"] if word in n["candidate"])


def _web(n: int, nomination: str, action: str = "promote", **extra) -> dict[str, Any]:
    return {
        "decision_id": f"dec_{n:06d}",
        "nomination": nomination,
        "action": action,
        "decided_by": "andy",
        "decided_at": STAMP,
        **extra,
    }


def test_promotion_carries_the_links_to_canon(linked):
    repo, _ = linked
    accept_all(repo)
    entry = _nomination_for(repo, "Priya")
    result = apply_decisions(repo, [_web(1, entry["id"])])
    assert [r["outcome"] for r in result.applied] == ["applied"], result
    [canon] = list(read_jsonl(repo.canon_positions_path))
    assert canon["about"] == [a["id"] for a in entry["about"]]
    assert canon["valid_from"] == "2026-09-14" and canon["promoted_at"] != canon["valid_from"]
    schema = json.loads((ROOT / "schemas" / "canon.schema.json").read_text(encoding="utf-8"))
    assert set(canon) <= set(schema["properties"])
    promote = next(e for e in read_jsonl(repo.events_path) if e["event_type"] == "promote")
    assert promote["about"] == canon["about"]


def test_a_web_decision_may_narrow_the_links_but_never_extend_them(linked):
    repo, _ = linked
    priya = _nomination_for(repo, "Priya")
    lantern = _nomination_for(repo, "Lantern")
    result = apply_decisions(
        repo,
        [
            _web(1, priya["id"], about=[]),
            _web(2, lantern["id"], about=[priya["about"][0]["id"]]),
        ],
    )
    outcomes = {r["decision_id"]: r for r in result.applied + result.refused}
    assert outcomes["dec_000001"]["outcome"] == "applied"
    assert outcomes["dec_000002"]["outcome"] == "refused" and "not linked to" in outcomes["dec_000002"]["detail"]
    [canon] = list(read_jsonl(repo.canon_positions_path))
    assert "about" not in canon
    again = apply_decisions(repo, [_web(3, lantern["id"], action="reject", about=[])])
    assert again.refused and "takes no about" in again.refused[0]["detail"]


def test_deleting_an_about_line_in_the_file_drops_that_link(linked):
    repo, _ = linked
    text = repo.nominations_path.read_text(encoding="utf-8")
    blocks = parse_nominations(text)
    priya = next(b for b in blocks if "Priya" in b.fields["candidate"])
    lantern = next(b for b in blocks if "Lantern" in b.fields["candidate"])
    priya_line = next(line for line in priya.raw.splitlines() if line.startswith("- Priya Vantablack"))
    edited = priya.raw.replace(priya_line + "\n", "").replace("[ ] promote\n", "[x] promote\n", 1)
    stray = lantern.raw.replace("About:\n", f"About:\n{priya_line}\n").replace("[ ] promote\n", "[x] promote\n", 1)
    repo.nominations_path.write_text(text.replace(priya.raw, edited).replace(lantern.raw, stray), encoding="utf-8")
    result = commit_nominations(repo, principal=CURATOR)
    [canon] = result.promoted
    assert "Priya" in canon["statement"] and "about" not in canon
    assert any("not linked to" in e for e in result.errors)


# --- the curator's own person record -----------------------------------------------------------


def _ids(repo) -> dict[str, str]:
    return {e["label"]: e["id"] for e in read_jsonl(repo.entities_path)}


def test_bind_curator_validates_persists_and_exports(linked):
    repo, _ = linked
    accept_all(repo)
    ids = _ids(repo)
    pending = next(p["id"] for p in read_jsonl(repo.proposed_entities_path))
    for bad, match in (
        (ids["Lantern Works"], "not a person"),
        ("ent_000000000000", "not an accepted entity"),
        (pending, "accept it on the entity desk first"),
    ):
        with pytest.raises(BindError, match=match):
            bind_curator(repo, bad, principal=CURATOR)
    with pytest.raises(BindError, match="only the partition's curator"):
        bind_curator(repo, ids["Priya Vantablack"], principal=Principal(id="someone-else", role="curator"))
    with pytest.raises(BindError, match="denied"):
        bind_curator(repo, ids["Priya Vantablack"], principal=AGENT)
    assert open_repo(repo.root).curator_person is None

    assert bind_curator(repo, ids["Priya Vantablack"], principal=CURATOR) == ids["Priya Vantablack"]
    bound = open_repo(repo.root)
    assert bound.curator == "andy" and bound.curator_person == ids["Priya Vantablack"]
    assert read_json(repo.root / "brain.json")["profile"] == ["beverage", "people"]
    event = next(e for e in read_jsonl(repo.events_path) if e["event_type"] == "bind-curator")
    assert event["person"] == ids["Priya Vantablack"] and event["previous"] is None and event["curator"] == "andy"

    person = curator_person(bound)
    assert person == {
        "id": ids["Priya Vantablack"],
        "label": "Priya Vantablack",
        "sensitivity": "internal",
        "publication_permission": False,
    }
    assert curator_person(bound, PUBLIC) is None  # never more public than the record
    assert build_queue(bound)["curator_person"] == person
    from backbrain.entity_queue import build_entity_queue

    entity_queue = build_entity_queue(bound)
    assert entity_queue["curator"] == "andy" and entity_queue["curator_person"] == person

    bind_curator(bound, None, principal=CURATOR)
    assert open_repo(repo.root).curator_person is None


def test_binding_changes_neither_attribution_nor_authorization(linked):
    repo, _ = linked
    accept_all(repo)
    person = _ids(repo)["Priya Vantablack"]
    bind_curator(repo, person, principal=CURATOR)
    bound = open_repo(repo.root)
    claims = list(read_jsonl(bound.claims_path))
    assert {c["asserted_by"]["id"] for c in claims} == {"andy"}
    assert all(is_eligible(c, bound.curator) for c in claims)
    # The person record is not a principal: a claim asserted by it is not the curator's, and it cannot decide.
    assert not is_eligible({**claims[0], "asserted_by": {"id": person, "type": "person"}}, bound.curator)
    entry = _nomination_for(bound, "Priya")
    result = apply_decisions(bound, [{**_web(1, entry["id"]), "decided_by": person}])
    assert result.refused and "only the partition's curator may promote" in result.refused[0]["detail"]


def test_a_malformed_binding_is_refused_when_the_repository_opens(archive):
    config = read_json(archive.root / "brain.json")
    write_json(archive.root / "brain.json", {**config, "curator": {"id": "andy", "person": "Priya"}})
    with pytest.raises(OwnerRepoError, match="curator.person"):
        open_repo(archive.root)


def test_cli_bind_curator(linked, capsys):
    repo, _ = linked
    accept_all(repo)
    ids = _ids(repo)
    assert main(["--repo", str(repo.root), "bind-curator", "--person", ids["Lantern Works"]]) == 2
    assert "not a person" in capsys.readouterr().err
    assert main(["--repo", str(repo.root), "bind-curator", "--person", ids["Priya Vantablack"]]) == 0
    assert read_json(repo.queue_path)["curator_person"]["id"] == ids["Priya Vantablack"]
    assert read_json(repo.entity_queue_path)["curator_person"]["label"] == "Priya Vantablack"
    assert main(["--repo", str(repo.root), "bind-curator", "--clear"]) == 0
    assert "curator_person" not in read_json(repo.queue_path)


# --- the curator's own record (bind-curator --create) --------------------------------------------


def _events(repo, kind: str) -> list[dict[str, Any]]:
    return [e for e in read_jsonl(repo.events_path) if e["event_type"] == kind]


def test_create_writes_an_internal_curator_record_and_binds_it(archive, capsys):
    root = str(archive.root)
    assert main(["--repo", root, "bind-curator", "--create", "Robin  Quellmark", "--alias", "Robin"]) == 0
    assert "created ent_" in capsys.readouterr().out
    [entity] = list(read_jsonl(archive.entities_path))
    assert entity["kind"] == "person" and entity["label"] == "Robin Quellmark" and entity["profile"] == "people"
    assert [a["text"] for a in entity["aliases"]] == ["Robin Quellmark", "Robin"]
    assert entity["sensitivity"] == "internal" and entity["publication_permission"] is False
    assert entity["created_by"] == "curator" and entity["sources"] == [] and "proposal_id" not in entity
    assert entity["decided_by"] == "andy" and entity["decision_id"].startswith("dec_")
    schema = json.loads((ROOT / "schemas" / "entity.schema.json").read_text(encoding="utf-8"))
    assert set(schema["required"]) <= set(entity) <= set(schema["properties"])

    bound = open_repo(archive.root)
    assert bound.curator == "andy" and bound.curator_person == entity["id"]
    expected = {
        "id": entity["id"],
        "label": "Robin Quellmark",
        "sensitivity": "internal",
        "publication_permission": False,
    }
    assert read_json(bound.queue_path)["curator_person"] == expected
    assert read_json(bound.entity_queue_path)["curator_person"] == expected
    assert curator_person(bound, PUBLIC) is None

    [declared] = _events(bound, "declare")
    assert declared["entity_id"] == entity["id"] and declared["decision_id"] == entity["decision_id"]
    assert declared["actor"] == "andy" and declared["subject"] == "entity"
    assert _events(bound, "bind-curator")[0]["person"] == entity["id"]
    [resolution] = list(read_jsonl(bound.entity_resolutions_path))
    assert resolution["decision"] == "declare" and resolution["outcome"] == "applied"
    assert resolution["decision_id"] == entity["decision_id"] and resolution["entity_id"] == entity["id"]
    assert not bound.entity_decisions_path.exists()  # not a desk decision; a later commit has nothing to re-apply


def test_create_is_never_more_public_than_the_partition(tmp_path):
    repo = init_repo(tmp_path / "venue", "test-venue", profile="people", default_sensitivity="confidential")
    eid, proposal = declare_curator_person(repo, "Sable Orrin", principal=CURATOR)
    assert proposal is None
    [entity] = list(read_jsonl(repo.entities_path))
    assert entity["id"] == eid and entity["sensitivity"] == "confidential"


def test_create_is_the_curators_alone(archive, capsys):
    config = read_json(archive.root / "brain.json")
    for principal, match in (
        (Principal(id="someone-else", role="curator"), "only the partition's curator"),
        (AGENT, "role agent may not promote"),
        (Principal(id="andy", role="delegate"), "role delegate may not promote"),
    ):
        with pytest.raises(BindError, match=match):
            declare_curator_person(archive, "Robin Quellmark", principal=principal)
    assert main(["--repo", str(archive.root), "--role", "agent", "bind-curator", "--create", "Robin Quellmark"]) == 2
    assert "creating denied" in capsys.readouterr().err
    assert not archive.entities_path.exists() and not archive.entity_resolutions_path.exists()
    assert read_json(archive.root / "brain.json") == config and not _events(archive, "declare")


def test_create_needs_the_people_profile(tmp_path):
    repo = init_repo(tmp_path / "bare", "test-bare")
    with pytest.raises(BindError, match="no profile"):
        declare_curator_person(repo, "Robin Quellmark", principal=CURATOR)
    beverage = init_repo(tmp_path / "bar", "test-bar", profile="beverage")
    with pytest.raises(BindError, match="no active person kind"):
        declare_curator_person(beverage, "Robin Quellmark", principal=CURATOR)


def test_create_refuses_an_accepted_person_with_that_name(linked, capsys):
    repo, _ = linked
    accept_all(repo)
    priya = _ids(repo)["Priya Vantablack"]
    before = list(read_jsonl(repo.entities_path))
    with pytest.raises(BindError, match=f"--person {priya}"):
        declare_curator_person(repo, "PRIYA VANTABLACK", principal=CURATOR)
    with pytest.raises(BindError, match=f"--person {priya}"):
        declare_curator_person(repo, "Someone Else", ["Priya Vantablack"], principal=CURATOR)
    assert main(["--repo", str(repo.root), "bind-curator", "--create", "Priya Vantablack"]) == 2
    assert f"--person {priya}" in capsys.readouterr().err
    assert list(read_jsonl(repo.entities_path)) == before
    assert open_repo(repo.root).curator_person is None


def test_create_accepts_a_matching_pending_proposal_instead_of_duplicating(linked, capsys):
    repo, _ = linked
    pending = {
        p.get("label") or p["id"]: p for p in read_jsonl(repo.proposed_entities_path) if p["status"] == "pending"
    }
    proposal = pending["Priya Vantablack"]
    assert main(["--repo", str(repo.root), "bind-curator", "--create", "Priya Vantablack", "--alias", "P.V."]) == 0
    assert f"accepted proposal {proposal['id']} as ent_" in capsys.readouterr().out

    [entity] = list(read_jsonl(repo.entities_path))  # one record, made from the proposal
    assert entity["label"] == "Priya Vantablack" and entity["proposal_id"] == proposal["id"]
    assert entity["created_by"] == "nomination" and entity["sources"] == proposal["sources"]
    assert "P.V." in [a["text"] for a in entity["aliases"]]
    assert entity["sensitivity"] == "internal" and entity["publication_permission"] is False
    after = {p["id"]: p for p in read_jsonl(repo.proposed_entities_path)}
    assert after[proposal["id"]]["status"] == "accepted" and after[proposal["id"]]["resolved_to"] == entity["id"]
    # Only this decision was applied: every other proposal is still pending.
    assert all(after[p["id"]]["status"] == "pending" for label, p in pending.items() if label != "Priya Vantablack")

    [decision] = list(read_jsonl(repo.entity_decisions_path))  # the desk's own record of the decision
    assert decision["decision"] == "edit" and decision["target"] == proposal["id"] and decision["curator"] == "andy"
    [resolution] = list(read_jsonl(repo.entity_resolutions_path))
    assert resolution["outcome"] == "applied" and resolution["entity_id"] == entity["id"]
    assert _events(repo, "edit")[0]["proposal_id"] == proposal["id"] and not _events(repo, "declare")

    bound = open_repo(repo.root)
    assert bound.curator_person == entity["id"]
    entity_queue = read_json(bound.entity_queue_path)
    assert entity_queue["curator_person"]["id"] == entity["id"]
    assert proposal["id"] not in {p["id"] for p in entity_queue["proposals"]}
    assert read_json(bound.queue_path)["curator_person"]["label"] == "Priya Vantablack"


def test_create_accepts_a_proposal_as_is_when_it_adds_no_names(linked):
    repo, _ = linked
    proposal = next(p for p in read_jsonl(repo.proposed_entities_path) if p.get("label") == "Priya Vantablack")
    eid, pid = declare_curator_person(repo, "Priya Vantablack", principal=CURATOR)
    assert pid == proposal["id"]
    [decision] = list(read_jsonl(repo.entity_decisions_path))
    assert decision["decision"] == "accept" and "changes" not in decision
    assert [e["id"] for e in read_jsonl(repo.entities_path)] == [eid]


def test_alias_without_create_is_refused(archive, capsys):
    assert main(["--repo", str(archive.root), "bind-curator", "--clear", "--alias", "Robin"]) == 2
    assert "--alias goes with --create" in capsys.readouterr().err
