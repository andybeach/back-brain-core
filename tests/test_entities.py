"""Phase 1 of the entity layer (2026-10-04 amendment). Every name here is invented."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import pytest

from backbrain.auth import Principal
from backbrain.cli import main
from backbrain.entities import PROPOSE_SYSTEM, alias_key, load_edges, load_entities, resolve, resolve_entity
from backbrain.entity_decisions import commit_entity_decisions
from backbrain.extract import SYSTEM as EXTRACT_SYSTEM
from backbrain.extract import extract_all
from backbrain.ingest import ingest_directory
from backbrain.profiles import ProfileError, load_profile
from backbrain.starters import CLASSIFY_SYSTEM
from backbrain.store import OwnerRepo, append_jsonl, init_repo, read_jsonl, write_jsonl
from tests.conftest import FIXTURES, SEED_CONCEPTS
from tests.test_position_attribution import FAKE_EXTRACTION
from tests.test_starters import RoutingLLM

CURATOR = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")
DELEGATE = Principal(id="helper", role="delegate")
PUBLIC = Principal(id="reader", role="public")
STAMP = "2026-10-04T12:00:00+00:00"
_ids = itertools.count(1)


def ent(kind: str, label: str, *aliases: str, loc: str = "§2¶1") -> dict[str, Any]:
    return {"kind": kind, "label": label, "aliases": [{"text": a, "lang": "en"} for a in aliases], "locator": loc}


def rel(fl: str, fk: str, r: str, tl: str, tk: str) -> dict[str, str]:
    return {"from_label": fl, "from_kind": fk, "rel": r, "to_label": tl, "to_kind": tk, "locator": "§2¶1"}


CATALOG = {
    "entities": [
        ent("product", "Quillfeather Rye"),
        ent("producer", "Hollowmere Distilling", "Hollowmere"),
        ent("ingredient", "rye whiskey"),
        ent("ingredient", "whiskey"),
        ent("ingredient", "Lemon Juice"),
        ent("ingredient", "lemon  juice!"),  # same thing, written differently
        ent("ingredient", "saffron honey syrup"),
        ent("drink", "Quillfeather Sour"),  # phase 2 kind: dropped
        ent("technique", "shake", loc="§3¶1"),  # waits for a consumer: dropped
    ],
    "relations": [
        rel("Quillfeather Rye", "product", "instance_of", "rye whiskey", "ingredient"),
        rel("Quillfeather Rye", "product", "made_by", "Hollowmere", "producer"),
        rel("rye whiskey", "ingredient", "is_a", "whiskey", "ingredient"),
        rel("Quillfeather Sour", "drink", "riff_of", "Quillfeather Sour", "drink"),  # inactive relation
        rel("Quillfeather Rye", "product", "made_by", "Nobody Named", "producer"),  # endpoint not in the item
    ],
}
CLASSIFICATION = {"summary": "A synthetic sour.", "concepts": ["concept:not-in-vocabulary"]}


@pytest.fixture
def bev(tmp_path: Path) -> OwnerRepo:
    r = init_repo(tmp_path / "bev-repo", "test-owner", profile="beverage")
    write_jsonl(r.concepts_path, SEED_CONCEPTS)
    return r


def add_starter(repo: OwnerRepo, name: str = "2025-05-01-catalog.md", title: str | None = None) -> None:
    text = (FIXTURES / "starter_catalog.md").read_text(encoding="utf-8")
    if title:  # a different title and body, so ingest does not reject it as a duplicate
        text = text.replace("Quillfeather Sour (synthetic test fixture)", title) + f"\nSee also: {title}.\n"
    (repo.source_dir / name).write_text(text, encoding="utf-8")
    ingest_directory(repo, repo.source_dir)


def run_extract(repo: OwnerRepo, *responses: dict[str, Any], extra: dict[str, list] | None = None):
    queues: dict[str, list] = {
        PROPOSE_SYSTEM: [json.loads(json.dumps(r)) for r in responses],
        CLASSIFY_SYSTEM: [dict(CLASSIFICATION) for _ in responses],
        **(extra or {}),
    }
    return extract_all(repo, RoutingLLM(queues), principal=AGENT)


def proposals(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.proposed_entities_path))


def prop(repo: OwnerRepo, kind: str, label: str) -> dict[str, Any]:
    key = alias_key(label)
    return next(
        p
        for p in proposals(repo)
        if p["type"] == "entity" and p["kind"] == kind and key in {alias_key(a["text"]) for a in p["aliases"]}
    )


def edge_prop(repo: OwnerRepo, rel_name: str) -> dict[str, Any]:
    return next(p for p in proposals(repo) if p["type"] == "edge" and p["rel"] == rel_name)


def decide(repo: OwnerRepo, decision: str, target: str | list[str], **extra: Any) -> str:
    did = f"dec_{next(_ids):04d}"
    row: dict[str, Any] = {"id": did, "decision": decision, "curator": "andy", "decided_at": STAMP, **extra}
    row["targets" if isinstance(target, list) else "target"] = target
    append_jsonl(repo.entity_decisions_path, [row])
    return did


def commit(repo: OwnerRepo, principal: Principal = CURATOR):
    return commit_entity_decisions(repo, principal=principal)


def entities(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.entities_path))


def edges(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.edges_path))


def accept_catalog(repo: OwnerRepo) -> dict[str, str]:
    """Accept every entity and edge from the catalog. Returns label -> entity id."""
    add_starter(repo)
    run_extract(repo, CATALOG)
    pending = [p["id"] for p in proposals(repo) if p["status"] == "pending"]
    decide(repo, "accept", pending)
    result = commit(repo)
    assert not result.refused and not result.waiting and not result.errors
    return {e["label"]: e["id"] for e in entities(repo)}


# --- profile ------------------------------------------------------------------------


def test_beverage_profile_seeds_only_phase_one_kinds_from_starters():
    # The 2026-10-08 amendment activates drinks and specs, but only from the owner's own spec sheets and menus.
    profile = load_profile("beverage")
    assert set(profile.kinds) == {"drink", "spec", "ingredient", "product", "producer", "technique", "glassware"}
    assert {k for k in profile.active_kinds if profile.allows_kind(k, "starter")} == {
        "ingredient",
        "product",
        "producer",
    }
    assert {
        r
        for r, spec in profile.active_relations.items()
        if any(profile.allows_edge(r, f, t, "starter") for f in spec.from_kinds for t in spec.to_kinds)
    } == {"is_a", "instance_of", "made_by"}
    assert profile.allows_edge("instance_of", "product", "ingredient")
    assert not profile.allows_edge("instance_of", "ingredient", "product")
    assert not profile.allows_edge("riff_of", "drink", "drink", "starter")
    with pytest.raises(ProfileError):
        load_profile("no-such-profile")
    with pytest.raises(ProfileError):
        load_profile("../beverage")


def test_repo_without_a_profile_has_no_entity_layer(repo):
    add_starter(repo)
    llm = RoutingLLM({CLASSIFY_SYSTEM: [dict(CLASSIFICATION)]})
    result = extract_all(repo, llm, principal=AGENT)
    assert PROPOSE_SYSTEM not in llm.calls and not result.failed
    assert not repo.proposed_entities_path.exists()


# --- a starter can't produce owner claims or concepts --------------------------------------


def test_starter_proposes_entities_but_never_claims_or_concepts(bev):
    (bev.source_dir / "2025-03-02-steelman.md").write_text((FIXTURES / "steelman_passage.md").read_text())
    add_starter(bev)
    result = run_extract(bev, CATALOG, extra={EXTRACT_SYSTEM: [FAKE_EXTRACTION]})
    sid = next(a["id"] for a in bev.iter_artifacts() if a["type"] == "starter")

    assert result.entity_sources == [sid] and not result.failed
    assert all(c["evidence"]["artifact_id"] != sid for c in bev.claims())
    assert all(p["first_seen_artifact"] != sid for p in bev.proposed_concepts())
    assert bev.starters()[0]["concepts"] == []  # unknown concept id dropped, never proposed
    assert sid not in bev.nominations_path.read_text(encoding="utf-8")

    rows = proposals(bev)
    assert rows
    for p in rows:
        assert not {"asserted_by", "stance", "concepts", "statement"} & set(p)
        assert p["owner"] == "test-owner" and p["status"] == "pending" and p["sources"][0]["artifact_id"] == sid
    kinds = {p["kind"] for p in rows if p["type"] == "entity"}
    assert kinds == {"ingredient", "product", "producer"}  # drink and technique wait
    assert {p["rel"] for p in rows if p["type"] == "edge"} == {"instance_of", "made_by", "is_a"}
    assert any("inactive kind 'drink'" in w for w in result.warnings)

    # Proposing writes nothing approved.
    assert not bev.entities_path.exists() and not bev.edges_path.exists()
    events = [json.loads(line) for line in bev.events_path.read_text().splitlines()]
    assert any(e["event_type"] == "propose" and e["artifact_id"] == sid for e in events)

    # A second run asks nothing new.
    llm = RoutingLLM({})
    again = extract_all(bev, llm, principal=AGENT)
    assert PROPOSE_SYSTEM not in llm.calls and CLASSIFY_SYSTEM not in llm.calls
    assert sid in again.skipped and not again.entity_sources


def test_failed_entity_proposal_is_recorded_and_retried(bev):
    add_starter(bev)
    first = extract_all(bev, RoutingLLM({CLASSIFY_SYSTEM: [dict(CLASSIFICATION)]}), principal=AGENT)
    assert any("entity proposal" in f for f in first.failed) and proposals(bev) == []
    second = extract_all(bev, RoutingLLM({PROPOSE_SYSTEM: [json.loads(json.dumps(CATALOG))]}), principal=AGENT)
    assert not second.failed and second.classified == [] and proposals(bev)


def test_extract_needs_extract_permission_for_entity_proposals(bev):
    add_starter(bev)
    llm = RoutingLLM({})
    result = extract_all(bev, llm, principal=DELEGATE)
    assert result.denied and llm.calls == [] and not bev.proposed_entities_path.exists()


# --- dedup ------------------------------------------------------------------------


def test_proposals_are_deduplicated_by_normalized_alias(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    lemon = [p for p in proposals(bev) if p["type"] == "entity" and alias_key(p["label"]) == "lemon juice"]
    assert len(lemon) == 1 and lemon[0]["review"] == "batch"

    # A second starter names the same things in other ways and other languages.
    add_starter(bev, "2025-05-02-catalog.md", title="Second Sour (synthetic test fixture)")
    second = {
        "entities": [
            ent("ingredient", "The Lemon-Juice"),
            ent("ingredient", "RYE WHISKEY", "whisky de centeno"),
            ent("producer", "hollowmere"),
            ent("product", "Lemon Juice"),  # same name, different kind: not the same thing
        ],
        "relations": [],
    }
    second["entities"][1]["aliases"][0]["lang"] = "es"
    run_extract(bev, second)
    rows = [p for p in proposals(bev) if p["type"] == "entity"]
    keys = [(p["kind"], alias_key(p["label"])) for p in rows]
    assert len(keys) == len(set(keys))
    lemon = prop(bev, "ingredient", "lemon juice")
    assert lemon["count"] == 2 and len(lemon["sources"]) == 2
    rye = prop(bev, "ingredient", "rye whiskey")
    assert {"text": "whisky de centeno", "lang": "es"} in rye["aliases"]
    assert prop(bev, "producer", "Hollowmere Distilling")["count"] == 2
    assert prop(bev, "product", "lemon juice")["id"] != lemon["id"]


def test_likely_duplicates_are_pulled_out_of_the_batch(bev):
    add_starter(bev)
    near = json.loads(json.dumps(CATALOG))
    near["entities"].append(ent("ingredient", "rye whisky"))
    run_extract(bev, near)
    whiskey, whisky = prop(bev, "ingredient", "rye whiskey"), prop(bev, "ingredient", "rye whisky")
    assert whiskey["review"] == whisky["review"] == "individual"
    assert {"reason": "likely_duplicate", "with": whisky["id"]} in whiskey["flags"]
    assert {"reason": "likely_duplicate", "with": whiskey["id"]} in whisky["flags"]

    batch = [p["id"] for p in proposals(bev) if p["type"] == "entity" and p["status"] == "pending"]
    decide(bev, "accept", batch)
    result = commit(bev)
    assert {r.split()[1].rstrip(":") for r in result.refused} == {whiskey["id"], whisky["id"]}
    assert all("individual review" in r for r in result.refused)
    labels = {e["label"] for e in entities(bev)}
    assert "rye whiskey" not in labels and "whiskey" in labels

    # Decided on its own, the curator accepts one and merges the other into it.
    decide(bev, "accept", whiskey["id"])
    decide(bev, "merge", whisky["id"], into=whiskey["id"])
    result = commit(bev)
    assert not result.refused and not result.waiting
    [rye] = [e for e in entities(bev) if e["label"] == "rye whiskey"]
    assert {alias_key(a["text"]) for a in rye["aliases"]} >= {"rye whiskey", "rye whisky"}
    assert prop(bev, "ingredient", "rye whisky")["resolved_to"] == rye["id"]


def test_new_names_for_an_approved_entity_become_a_merge_candidate(bev):
    ids = accept_catalog(bev)
    add_starter(bev, "2025-05-02-catalog.md", title="Second Sour (synthetic test fixture)")
    run_extract(
        bev,
        {
            "entities": [
                ent("ingredient", "whiskey"),  # known exactly: no proposal
                ent("producer", "Hollowmere", "Hollowmere Distillers"),  # a new name for a known producer
            ],
            "relations": [],
        },
    )
    pending = [p for p in proposals(bev) if p["status"] == "pending"]
    [candidate] = pending
    assert candidate["kind"] == "producer" and candidate["review"] == "individual"
    assert candidate["flags"] == [{"reason": "merge_candidate", "with": ids["Hollowmere Distilling"]}]

    decide(bev, "merge", candidate["id"], into=ids["Hollowmere Distilling"])
    assert not commit(bev).refused
    producer = resolve_entity(bev, CURATOR, ids["Hollowmere Distilling"])
    assert "Hollowmere Distillers" in [a["text"] for a in producer["aliases"]]


# --- decisions are required, and applied ------------------------------------------------


def test_nothing_reaches_the_approved_files_without_a_decision(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    assert commit(bev).applied == []
    assert not bev.entities_path.exists() and not bev.edges_path.exists()

    pid = prop(bev, "ingredient", "whiskey")["id"]
    append_jsonl(
        bev.entity_decisions_path,
        [
            {"id": "dec_nocurator", "decision": "accept", "target": pid, "decided_at": STAMP},
            {"id": "dec_notime", "decision": "accept", "target": pid, "curator": "andy"},
            {"id": "dec_naive", "decision": "accept", "target": pid, "curator": "andy", "decided_at": "2026-10-04"},
            {"id": "dec_verb", "decision": "approve", "target": pid, "curator": "andy", "decided_at": STAMP},
        ],
    )
    result = commit(bev)
    assert result.applied == [] and len(result.refused) == 4
    assert not bev.entities_path.exists()
    reasons = {r["decision_id"]: r["reason"] for r in read_jsonl(bev.entity_resolutions_path)}
    assert "no curator" in reasons["dec_nocurator"] and "ISO" in reasons["dec_notime"]
    assert "timezone" in reasons["dec_naive"] and "unknown decision" in reasons["dec_verb"]


def test_decisions_are_applied_once_with_events(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    ingredients = [p["id"] for p in proposals(bev) if p.get("kind") == "ingredient"]
    lemon, syrup = prop(bev, "ingredient", "lemon juice")["id"], prop(bev, "ingredient", "saffron honey syrup")["id"]
    batch = [i for i in ingredients if i not in {lemon, syrup}]
    d_batch = decide(bev, "accept", batch)
    d_reject = decide(bev, "reject", lemon)
    d_edit = decide(
        bev,
        "edit",
        syrup,
        changes={"label": "Saffron Honey Syrup", "aliases": [{"text": "jarabe de azafrán", "lang": "es"}]},
    )
    d_edge = decide(bev, "accept", edge_prop(bev, "is_a")["id"])  # endpoints accepted in the same run
    d_waits = decide(bev, "accept", edge_prop(bev, "made_by")["id"])  # endpoints still pending

    result = commit(bev)
    assert not result.refused and not result.errors
    assert len(result.waiting) == 1 and edge_prop(bev, "made_by")["id"] in result.waiting[0]

    approved = entities(bev)
    by_label = {e["label"]: e for e in approved}
    assert set(by_label) == {"rye whiskey", "whiskey", "Saffron Honey Syrup"}
    assert {"text": "jarabe de azafrán", "lang": "es"} in by_label["Saffron Honey Syrup"]["aliases"]
    decisions = {d["id"] for d in read_jsonl(bev.entity_decisions_path)}
    for e in approved:
        assert e["decision_id"] in decisions and e["decided_by"] == "andy"
        assert e["external_ids"] == {} and e["status"] == "active" and e["merged_into"] is None
        assert e["created_by"] == "nomination" and e["sources"][0]["artifact_id"].startswith("art_")
    [is_a] = edges(bev)
    assert is_a["decision_id"] == d_edge and is_a["rel"] == "is_a"
    assert (is_a["from"], is_a["to"]) == (by_label["rye whiskey"]["id"], by_label["whiskey"]["id"])
    assert is_a["evidence"] == {"artifact_id": is_a["sources"][0]["artifact_id"], "locator": "§2¶1"}
    assert prop(bev, "ingredient", "lemon juice")["status"] == "rejected"

    events = [json.loads(line) for line in bev.events_path.read_text().splitlines()]
    by_decision = {(e["event_type"], e.get("decision_id")) for e in events}
    assert {("accept", d_batch), ("reject", d_reject), ("edit", d_edit), ("accept", d_edge)} <= by_decision
    assert all(e["actor"] == "andy" for e in events if e.get("decision_id"))

    # Re-running applies nothing twice; the waiting edge applies once its endpoints are decided.
    assert commit(bev).applied == []
    decide(bev, "accept", [prop(bev, "product", "Quillfeather Rye")["id"], prop(bev, "producer", "Hollowmere")["id"]])
    result = commit(bev)
    assert any(edge_prop(bev, "made_by")["id"] in line for line in result.applied) and not result.waiting
    assert len(entities(bev)) == 5 and len(edges(bev)) == 2
    assert all(
        r["outcome"] == "applied" for r in read_jsonl(bev.entity_resolutions_path) if r["decision_id"] == d_waits
    )


def test_edges_to_rejected_or_inactive_endpoints_are_refused(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    decide(bev, "reject", prop(bev, "producer", "Hollowmere")["id"])
    decide(bev, "accept", prop(bev, "product", "Quillfeather Rye")["id"])
    decide(bev, "accept", edge_prop(bev, "made_by")["id"])
    decide(bev, "edit", prop(bev, "ingredient", "whiskey")["id"], changes={"kind": "technique"})
    result = commit(bev)
    assert any("was rejected" in r for r in result.refused)
    assert any("not active in profile beverage" in r for r in result.refused)
    assert edges(bev) == []


def test_external_ids_stay_empty(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    decide(bev, "edit", prop(bev, "ingredient", "rye whiskey")["id"], changes={"external_ids": {"gtin": "0"}})
    decide(bev, "accept", prop(bev, "ingredient", "whiskey")["id"])
    commit(bev)
    [whiskey] = entities(bev)
    decide(bev, "edit", whiskey["id"], changes={"external_ids": {"wikidata": "Q0"}})
    result = commit(bev)
    refusals = [r["reason"] for r in read_jsonl(bev.entity_resolutions_path) if r["outcome"] == "refused"]
    assert len(refusals) == 2 and all("external_ids" in r for r in refusals) and result.refused
    assert [e["external_ids"] for e in entities(bev)] == [{}]


# --- merges never break references ---------------------------------------------------------


def test_merges_keep_every_old_id_resolving(bev):
    ids = accept_catalog(bev)
    rye, producer = ids["Quillfeather Rye"], ids["Hollowmere Distilling"]
    # Two more products the curator later decides are the same bottle.
    add_starter(bev, "2025-05-02-catalog.md", title="Second Sour (synthetic test fixture)")
    run_extract(
        bev,
        {
            "entities": [ent("product", "Quillfeather Straight Rye"), ent("product", "QF Rye Bottled in Bond")],
            "relations": [rel("QF Rye Bottled in Bond", "product", "made_by", "QF Rye Bottled in Bond", "product")],
        },
    )
    decide(bev, "accept", [p["id"] for p in proposals(bev) if p["status"] == "pending"])
    assert not commit(bev).refused
    labels = {e["label"]: e["id"] for e in entities(bev)}
    straight, bond = labels["Quillfeather Straight Rye"], labels["QF Rye Bottled in Bond"]
    made_by = next(e for e in edges(bev) if e["rel"] == "made_by")
    assert made_by["from"] == rye

    decide(bev, "merge", rye, into=straight)
    decide(bev, "merge", straight, into=bond)
    decide(bev, "merge", bond, into=rye)  # rye already resolves to bond: refused, no cycle
    decide(bev, "merge", producer, into=bond)  # different kinds: refused
    result = commit(bev)
    assert len(result.refused) == 2

    rows = {e["id"]: e for e in entities(bev)}
    assert rows[rye]["status"] == "merged" and rows[rye]["merged_into"] == straight
    assert rows[straight]["merged_into"] == bond and rows[bond]["status"] == "active"
    survivor = resolve_entity(bev, CURATOR, rye)
    assert survivor["id"] == bond
    assert {"Quillfeather Rye", "Quillfeather Straight Rye", "QF Rye Bottled in Bond"} <= {
        a["text"] for a in survivor["aliases"]
    }

    # Every reference ever written still resolves to an active entity.
    readable = load_entities(bev, CURATOR)
    assert all(resolve(readable, eid) is not None for eid in rows)
    for e in load_edges(bev, CURATOR).values():
        assert resolve(readable, e["from"]) and resolve(readable, e["to"])
    assert made_by["from"] == next(e for e in edges(bev) if e["id"] == made_by["id"])["from"]  # left as written
    assert resolve(readable, made_by["from"])["id"] == bond
    for p in proposals(bev):
        if p["type"] == "entity" and p["resolved_to"]:
            assert resolve(readable, p["resolved_to"]) is not None

    # A starter naming the merged-away bottle is recognised, not re-proposed.
    add_starter(bev, "2025-05-03-catalog.md", title="Third Sour (synthetic test fixture)")
    before = len(proposals(bev))
    run_extract(bev, {"entities": [ent("product", "quillfeather rye")], "relations": []})
    assert len(proposals(bev)) == before


def test_an_edge_to_a_merged_proposal_lands_on_the_survivor(bev):
    ids = accept_catalog(bev)
    add_starter(bev, "2025-05-02-catalog.md", title="Second Sour (synthetic test fixture)")
    run_extract(
        bev,
        {
            "entities": [ent("product", "Bramblewick Cask Rye"), ent("ingredient", "rye")],
            "relations": [rel("Bramblewick Cask Rye", "product", "instance_of", "rye", "ingredient")],
        },
    )
    decide(bev, "merge", prop(bev, "ingredient", "rye")["id"], into=ids["rye whiskey"])
    decide(bev, "accept", prop(bev, "product", "Bramblewick Cask Rye")["id"])
    decide(bev, "accept", _pending_edge(bev))
    result = commit(bev)
    assert not result.refused and not result.waiting
    new_edge = edges(bev)[-1]
    assert new_edge["rel"] == "instance_of" and new_edge["to"] == ids["rye whiskey"]


def _pending_edge(repo: OwnerRepo) -> str:
    return next(p["id"] for p in proposals(repo) if p["type"] == "edge" and p["status"] == "pending")


# --- authorization -----------------------------------------------------------------


def test_only_a_curator_may_apply_decisions_and_denials_are_retried(bev):
    add_starter(bev)
    run_extract(bev, CATALOG)
    decide(bev, "accept", prop(bev, "ingredient", "whiskey")["id"])
    for principal in (AGENT, DELEGATE):
        result = commit(bev, principal)
        assert result.applied == [] and result.errors and "denied" in result.errors[0]
        assert not bev.entities_path.exists() and not bev.entity_resolutions_path.exists()
    assert len(commit(bev).applied) == 1


def test_every_read_of_entities_and_edges_passes_authorize(bev):
    ids = accept_catalog(bev)
    assert set(load_entities(bev, AGENT)) == set(ids.values())
    # Entities inherit a published, public starter's sensitivity; an internal one is hidden from the public.
    assert set(load_entities(bev, PUBLIC)) == set(ids.values())
    rows = entities(bev)
    rows[0]["sensitivity"] = "internal"
    rows[1]["owner"] = "someone-else"  # another owner's row can never be read here
    write_jsonl(bev.entities_path, rows)
    denied: list[str] = []
    public = load_entities(bev, PUBLIC, denied=denied)
    assert rows[0]["id"] not in public and rows[1]["id"] not in public and len(denied) == 2
    assert rows[1]["id"] not in load_entities(bev, CURATOR)
    assert resolve_entity(bev, CURATOR, rows[1]["id"]) is None
    assert resolve_entity(bev, PUBLIC, rows[0]["id"]) is None

    edge_rows = edges(bev)
    edge_rows[0]["owner"] = "someone-else"
    write_jsonl(bev.edges_path, edge_rows)
    assert edge_rows[0]["id"] not in load_edges(bev, CURATOR)
    # A row the curator cannot read is never changed by a decision, but is kept in the file.
    decide(bev, "merge", rows[1]["id"], into=rows[2]["id"])
    result = commit(bev)
    assert result.errors and not result.applied
    assert next(e for e in entities(bev) if e["id"] == rows[1]["id"])["status"] == "active"


def test_unpublished_starter_yields_entities_the_public_cannot_read(bev):
    text = (FIXTURES / "starter_catalog.md").read_text(encoding="utf-8").replace("published: true", "published: false")
    (bev.source_dir / "2025-05-01-catalog.md").write_text(text, encoding="utf-8")
    ingest_directory(bev, bev.source_dir)
    run_extract(bev, CATALOG)
    decide(bev, "accept", [p["id"] for p in proposals(bev) if p["type"] == "entity"])
    commit(bev)
    assert entities(bev) and load_entities(bev, PUBLIC) == {}
    assert load_entities(bev, CURATOR)


# --- CLI ------------------------------------------------------------------------------


def test_commit_nominations_applies_entity_decisions(bev, capsys):
    add_starter(bev)
    run_extract(bev, CATALOG)
    decide(bev, "accept", prop(bev, "ingredient", "whiskey")["id"])
    assert main(["--repo", str(bev.root), "commit-nominations"]) == 0
    out = capsys.readouterr().out
    assert "entity decisions: 1 applied" in out and len(entities(bev)) == 1
    decide(bev, "accept", prop(bev, "ingredient", "rye whiskey")["id"])
    assert main(["--repo", str(bev.root), "--role", "agent", "commit-nominations"]) == 1
    assert len(entities(bev)) == 1


def test_schema_and_profile_files_load():
    root = Path(__file__).resolve().parents[1]
    for name in ("entity", "edge", "entity-proposal", "entity-decision", "profile"):
        schema = json.loads((root / "schemas" / f"{name}.schema.json").read_text(encoding="utf-8"))
        assert schema["$id"].endswith(f"{name}.schema.json")
    entity = json.loads((root / "schemas" / "entity.schema.json").read_text(encoding="utf-8"))
    assert entity["properties"]["external_ids"]["maxProperties"] == 0
    for path in (root / "profiles").glob("*.json"):
        assert load_profile(path.stem).id == path.stem


def test_the_cli_has_the_four_commands_the_curate_desk_and_bind_curator():
    from backbrain.cli import build_parser

    sub = next(a for a in build_parser()._actions if a.dest == "command")
    # The 2026-10-08 curate desk amendment adds export-queue, apply-decisions and recommend, and the 2026-10-10
    # people phase 2 amendment adds bind-curator; everything else stays a flag or a decision file.
    assert set(sub.choices) == {
        "ingest",
        "extract",
        "commit-nominations",
        "connect",
        "export-queue",
        "apply-decisions",
        "recommend",
        "bind-curator",
    }
