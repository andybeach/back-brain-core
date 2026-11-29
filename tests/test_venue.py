"""Venue canon, step one (2026-10-08 amendment): VC-1, VC-2, VC-3, VC-5 and VC-10.

Every venue, drink, bottle and person here is invented. No real menu or spec is
ever committed to this repository.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from backbrain.auth import Context, Principal, Resource, authorize
from backbrain.blocks import artifact_blocks
from backbrain.cli import main
from backbrain.entities import alias_key
from backbrain.entity_decisions import commit_entity_decisions
from backbrain.extract import SYSTEM as EXTRACT_SYSTEM
from backbrain.extract import _normalize_asserter, extract_all
from backbrain.ingest import ingest_directory
from backbrain.llm import LLMError
from backbrain.nominations import is_eligible, parse_nominations
from backbrain.patterns import PATTERN_SYSTEM, accepted_specs, commit_patterns, parse_patterns
from backbrain.specs import SPEC_SYSTEM, parse_amount
from backbrain.store import OwnerRepo, append_jsonl, init_repo, open_repo, read_jsonl, write_jsonl
from tests.conftest import FIXTURES

CURATOR_ID = "bar-lead"
VENUE_CURATOR = Principal(id=CURATOR_ID, role="curator")
ANDY = Principal(id="andy", role="curator")
AGENT = Principal(id="extractor", role="agent")
STAMP = "2026-10-08T12:00:00+00:00"
_ids = itertools.count(1)


@dataclass
class ScriptedLLM:
    """Answers by system prompt with a function of the prompt, so artifact order does not matter."""

    by_system: dict[str, Callable[[str], dict[str, Any]]]
    model_name: str = "fake"
    calls: list[str] = field(default_factory=list)

    def complete_json(self, *, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000):
        self.calls.append(system)
        respond = self.by_system.get(system)
        if respond is None:
            raise LLMError("no response scripted for this call")
        return json.loads(json.dumps(respond(user)))


# --- the model's reading of the synthetic fixtures ---------------------------------------


def ing(label: str, loc: str, amount: str = "", unit: str = "", kind: str = "ingredient") -> dict[str, str]:
    return {"label": label, "kind": kind, "locator": loc, "amount": amount, "unit": unit}


def thing(label: str, loc: str) -> dict[str, str]:
    return {"label": label, "locator": loc}


def drink(label: str, loc: str, ingredients=(), techniques=(), glassware=(), riff_of: str = "") -> dict[str, Any]:
    return {
        "label": label,
        "aliases": [],
        "locator": loc,
        "riff_of": riff_of,
        "ingredients": list(ingredients),
        "techniques": list(techniques),
        "glassware": list(glassware),
    }


DOUBLE = ("Lanternfish Sour", "Mossgate Collins", "Tidewater Daisy", "Copperline Gimlet")
SPEC_READING = {
    "drinks": [
        drink(
            "Lanternfish Sour",
            "§1¶1",
            # The model misreads the rye as 3 oz; the line says 2 oz, and the line wins.
            [ing("rye whiskey", "§1¶1", "3", "oz"), ing("lemon juice", "§1¶2"), ing("rich honey syrup", "§1¶3")],
            [thing("shake", "§1¶4"), thing("double strain", "§1¶4")],
            [thing("coupe", "§1¶5")],
        ),
        drink(
            "Mossgate Collins",
            "§2¶1",
            [
                ing("dry gin", "§2¶1"),
                ing("lemon juice", "§2¶2"),
                ing("simple syrup", "§2¶3"),
                ing("soda water", "§2¶5"),
            ],
            [thing("shake", "§2¶4"), thing("double strain", "§2¶4")],
            [thing("highball", "§2¶6")],
        ),
        drink(
            "Tidewater Daisy",
            "§3¶1",
            [ing("blanco tequila", "§3¶1"), ing("lime juice", "§3¶2"), ing("orange liqueur", "§3¶3")],
            [thing("shake", "§3¶4"), thing("double strain", "§3¶4")],
            [thing("coupe", "§3¶5")],
        ),
        drink(
            "Copperline Gimlet",
            "§4¶1",
            [ing("Quillmark Navy Gin", "§4¶1", kind="product"), ing("lime cordial", "§4¶2")],
            [thing("shake", "§4¶3"), thing("double strain", "§4¶3")],
            [thing("nick and nora", "§4¶4")],
        ),
        drink(
            "Hollow Oak Flip",
            "§5¶1",
            [
                ing("aged rum", "§5¶1"),
                ing("rich demerara syrup", "§5¶2"),
                ing("egg", "§5¶3"),
                ing("aromatic bitters", "§5¶4"),
                ing("cola", "§2¶1"),  # points into another drink's section: dropped
            ],
            [thing("shake", "§5¶5"), thing("fine strain", "§5¶5")],
            [thing("coupe", "§5¶6")],
        ),
    ]
}
EXPECTED_USES = {
    ("Lanternfish Sour", "rye whiskey"): {"amount": 2.0, "unit": "oz"},
    ("Lanternfish Sour", "lemon juice"): {"amount": 0.75, "unit": "oz"},
    ("Lanternfish Sour", "rich honey syrup"): {"amount": 0.5, "unit": "oz"},
    ("Mossgate Collins", "dry gin"): {"amount": 1.5, "unit": "oz"},
    ("Mossgate Collins", "lemon juice"): {"amount": 0.75, "unit": "oz"},
    ("Mossgate Collins", "simple syrup"): {"amount": 0.5, "unit": "oz"},
    ("Mossgate Collins", "soda water"): {},
    ("Tidewater Daisy", "blanco tequila"): {"amount": 45.0, "unit": "ml"},
    ("Tidewater Daisy", "lime juice"): {"amount": 20.0, "unit": "ml"},
    ("Tidewater Daisy", "orange liqueur"): {"amount": 15.0, "unit": "ml"},
    ("Copperline Gimlet", "Quillmark Navy Gin"): {"amount": 2.0, "unit": "oz"},
    ("Copperline Gimlet", "lime cordial"): {"amount": 0.75, "unit": "oz"},
    ("Hollow Oak Flip", "aged rum"): {"amount": 1.5, "unit": "oz"},
    ("Hollow Oak Flip", "rich demerara syrup"): {"amount": 0.5, "unit": "oz"},
    ("Hollow Oak Flip", "egg"): {"amount": 1.0, "unit": None},
    ("Hollow Oak Flip", "aromatic bitters"): {"amount": 2.0, "unit": "dash"},
}
MENU_READING = {
    "drinks": [
        drink("Lanternfish Sour", "§1¶1"),
        drink("Lanternfish Sour, Smoked", "§1¶2", riff_of="Lanternfish Sour"),
        drink("Tidewater Daisy", "§1¶3"),
        drink("Mossgate Collins", "§2¶1"),
        drink("Saltmarsh Spritz", "§2¶2"),
    ]
}
EARLY_SHEET = """---
title: Opening specs (synthetic test fixture)
date: 2026-07-15
type: spec-sheet
---

# Brightwater Sour

- 2 oz example whiskey
- ¾ oz lemon juice
- Shake, double strain
"""
EARLY_READING = {
    "drinks": [
        drink(
            "Brightwater Sour",
            "§1¶1",
            [ing("example whiskey", "§1¶1"), ing("lemon juice", "§1¶2")],
            [thing("shake", "§1¶3"), thing("double strain", "§1¶3")],
        )
    ]
}
PATTERN = "Every shaken drink is double strained."


def read_venue(user: str) -> dict[str, Any]:
    if "Autumn menu" in user:
        return MENU_READING
    if "Opening specs" in user:
        return EARLY_READING
    return SPEC_READING


def spec_ids(user: str) -> dict[str, str]:
    """Drink label -> spec id, read from the spec lines the pattern prompt shows."""
    return {m.group(2).strip(): m.group(1) for m in re.finditer(r"^- (ent_[0-9a-f]{12}) \| ([^|]+) \|", user, re.M)}


def pattern_reading(statement: str = PATTERN, supporters: tuple[str, ...] = DOUBLE) -> Callable[[str], dict]:
    def respond(user: str) -> dict[str, Any]:
        ids = spec_ids(user)
        return {
            "patterns": [
                {
                    "statement": statement,
                    "supporting": [ids[d] for d in supporters if d in ids] + ["ent_000000000000"],  # unknown id dropped
                    "exceptions": [ids["Hollow Oak Flip"]],
                    "reason": "They are all shaken and double strained.",
                },
                {  # too little support: never proposed
                    "statement": "Coupes are used for sours.",
                    "supporting": [ids["Lanternfish Sour"]],
                    "exceptions": [],
                    "reason": "One spec.",
                },
            ]
        }

    return respond


# --- helpers ------------------------------------------------------------------------------


@pytest.fixture
def venue(tmp_path: Path) -> OwnerRepo:
    """A venue partition named for its own curator, with no hand-seeded concepts."""
    return init_repo(
        tmp_path / "venue-repo",
        "example-venue",
        profile="beverage",
        curator={"id": CURATOR_ID, "aliases": ["the bar lead", "bar lead"]},
    )


def add_source(repo: OwnerRepo, fixture: str, name: str | None = None, text: str | None = None) -> None:
    body = text if text is not None else (FIXTURES / fixture).read_text(encoding="utf-8")
    (repo.source_dir / (name or fixture)).write_text(body, encoding="utf-8")
    ingest_directory(repo, repo.source_dir)


def run_extract(repo: OwnerRepo, patterns: Callable[[str], dict] | None = None, force: bool = False):
    llm = ScriptedLLM({SPEC_SYSTEM: read_venue, **({PATTERN_SYSTEM: patterns} if patterns else {})})
    return extract_all(repo, llm, principal=AGENT, force=force), llm


def proposals(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.proposed_entities_path))


def label_of(repo: OwnerRepo, ref: str) -> str:
    rows = {p["id"]: p for p in proposals(repo)} | {e["id"]: e for e in read_jsonl(repo.entities_path)}
    return rows[ref]["label"]


def accept_all(repo: OwnerRepo, principal: Principal = VENUE_CURATOR) -> None:
    """The curator accepts the batch, then decides anything pulled out for individual review on its own."""
    pending = [p for p in proposals(repo) if p["status"] == "pending"]
    batch = [p["id"] for p in pending if p["review"] == "batch"]
    rows = [{"id": f"dec_{next(_ids):04d}", "decision": "accept", "targets": batch, "curator": CURATOR_ID}]
    rows += [
        {"id": f"dec_{next(_ids):04d}", "decision": "accept", "target": p["id"], "curator": CURATOR_ID}
        for p in pending
        if p["review"] == "individual"
    ]
    append_jsonl(repo.entity_decisions_path, [{**r, "decided_at": STAMP} for r in rows])
    result = commit_entity_decisions(repo, principal=principal)
    assert not result.refused and not result.waiting and not result.errors, result


def tick(repo: OwnerRepo, pattern_id: str, box: str, **fields: str) -> None:
    text = repo.patterns_path.read_text(encoding="utf-8")
    head, _, rest = text.partition(f"## {pattern_id}\n")
    block, nxt, tail = rest.partition("\n## ")
    if box:
        block = block.replace(f"[ ] {box}", f"[x] {box}", 1)
    for key, value in fields.items():
        label = key.replace("_", " ").capitalize()
        block = re.sub(rf"^{re.escape(label)}:.*$", f"{label}: {value}", block, count=1, flags=re.M)
    repo.patterns_path.write_text(head + f"## {pattern_id}\n" + block + nxt + tail, encoding="utf-8")


def canon(repo: OwnerRepo) -> list[dict[str, Any]]:
    return list(read_jsonl(repo.canon_positions_path))


def specs_accepted(repo: OwnerRepo, *extra: str) -> None:
    add_source(repo, "venue_spec_sheet.md")
    for name, text in zip(("2026-07-15-opening.md",), extra, strict=False):
        add_source(repo, "", name=name, text=text)
    run_extract(repo)
    accept_all(repo)


# --- VC-1: the partition names its curator ----------------------------------------------


NOTES = """---
title: House notes (synthetic test fixture)
date: 2026-08-01
---

# Notes

We never shake a stirred drink here.

Andy says citrus can be juiced a day ahead.
"""


def claim(statement: str, who: str, loc: str, quote: str) -> dict[str, Any]:
    return {
        "statement": statement,
        "asserted_by": {"id": who, "type": "person"},
        "stance": "endorsed",
        "locator": loc,
        "quote": quote,
        "concepts": [],
        "proposed_concepts": [],
        "confidence": 0.9,
    }


def test_partition_without_curator_key_is_andys(repo):
    assert open_repo(repo.root).curator == "andy"
    assert _normalize_asserter({"id": "The Author"}) == {"id": "andy", "type": "person"}


def test_second_partition_nominates_its_own_curators_claims_and_not_andys(tmp_path):
    other = init_repo(tmp_path / "other", "example-venue", curator={"id": CURATOR_ID, "aliases": ["the bar lead"]})
    (other.source_dir / "notes.md").write_text(NOTES, encoding="utf-8")
    ingest_directory(other, other.source_dir)
    reading = {
        "claims": [
            claim("Stirred drinks are never shaken.", "the bar lead", "§1¶1", "We never shake a stirred drink here."),
            claim("Citrus can be juiced a day ahead.", "andy", "§1¶2", "Andy says citrus can be juiced a day ahead."),
        ]
    }
    prompts: list[str] = []
    llm = ScriptedLLM({EXTRACT_SYSTEM: lambda user: prompts.append(user) or reading})
    extract_all(other, llm, principal=AGENT)
    claims = {c["statement"]: c for c in other.claims()}
    mine, andys = claims["Stirred drinks are never shaken."], claims["Citrus can be juiced a day ahead."]
    assert mine["asserted_by"]["id"] == CURATOR_ID  # the alias resolved to this partition's curator
    assert is_eligible(mine, CURATOR_ID) and not is_eligible(andys, CURATOR_ID)
    blocks = parse_nominations(other.nominations_path.read_text(encoding="utf-8"))
    assert [b.claim_ids for b in blocks] == [[mine["id"]]]
    assert f"`asserted_by.id` is `{CURATOR_ID}`" in prompts[0]


def test_cli_actor_defaults_to_the_partitions_curator(venue):
    (venue.source_dir / "notes.md").write_text(NOTES, encoding="utf-8")
    assert main(["--repo", str(venue.root), "ingest", str(venue.source_dir)]) == 0
    events = list(read_jsonl(venue.events_path))
    assert events and all(e["actor"] == CURATOR_ID for e in events)


def test_only_the_named_curator_may_promote_when_the_context_names_one():
    res = Resource(owner="example-venue", sensitivity="internal")
    named = Context(owner_scope="example-venue", curator=CURATOR_ID)
    assert authorize(VENUE_CURATOR, "promote", res, named).allowed
    assert authorize(ANDY, "promote", res, named).reason == "only the partition's curator may promote"
    assert authorize(ANDY, "retrieve", res, named).allowed
    assert authorize(ANDY, "promote", res, Context(owner_scope="example-venue")).allowed  # unchanged without one


# --- VC-2: venue source types -------------------------------------------------------------


def test_venue_types_round_trip_with_stable_locators_and_default_to_internal(venue):
    for fixture in ("venue_spec_sheet.md", "venue_menu.md", "venue_inventory.md", "venue_interview.md"):
        add_source(venue, fixture)
    arts = {a["type"]: a for a in venue.iter_artifacts()}
    assert set(arts) == {"spec-sheet", "menu", "inventory", "interview"}
    assert {a["sensitivity"] for a in arts.values()} == {"internal"}

    def blocks(atype: str) -> dict[str, str]:
        return {b.locator: b.text for b in artifact_blocks(venue.read_artifact_content(arts[atype]["id"]), arts[atype])}

    spec = blocks("spec-sheet")  # one section per drink, one block per line
    assert spec["§1¶1"] == "- 2 oz rye whiskey" and spec["§1¶5"] == "- Coupe" and "§1¶6" not in spec
    assert spec["§5¶4"] == "- 2 dashes aromatic bitters"
    menu = blocks("menu")  # one section per menu section, one block per drink
    assert menu["§1¶2"].startswith("- Lanternfish Sour, Smoked") and menu["§2¶2"].startswith("- Saltmarsh Spritz")
    inventory = blocks("inventory")  # one block per bottle
    assert inventory == {
        "§1¶1": "Quillmark Navy Gin, 3 bottles",
        "§1¶2": "Example Dry Gin, 2 bottles",
        "§2¶1": "Example Aged Rum, 1 bottle",
    }
    interview = blocks("interview")  # one section per question id, one block per turn
    assert interview["§1¶2"] == "**Bar lead:** Yes, always, since we opened.\nExcept the flip."
    assert interview["§2¶1"].startswith("Interviewer:") and interview["§2¶2"] == "Bar lead: No."
    for a in arts.values():  # the manifest's locator map is the same split
        assert [entry["locator"] for entry in a["locators"]] == list(blocks(a["type"]))

    # Ingesting the same files again creates nothing; the locators are the ones recorded.
    again = ingest_directory(venue, venue.source_dir)
    assert not again.created and len(again.skipped) == 4


def test_default_sensitivity_comes_from_brain_json(tmp_path):
    r = init_repo(tmp_path / "v", "example-venue", default_sensitivity="confidential")
    (r.source_dir / "menu.md").write_text((FIXTURES / "venue_menu.md").read_text(), encoding="utf-8")
    (r.source_dir / "public-menu.md").write_text(
        (FIXTURES / "venue_menu.md").read_text().replace("type: menu", "type: menu\nsensitivity: public")
        + "\n- Example Tonic — a public special\n",
        encoding="utf-8",
    )
    ingest_directory(r, r.source_dir)
    assert sorted(a["sensitivity"] for a in r.iter_artifacts()) == ["confidential", "public"]


def test_inventory_is_never_mined_and_an_interview_is_mined_by_turn_not_for_specs(venue):
    add_source(venue, "venue_inventory.md")
    add_source(venue, "venue_interview.md")
    llm = ScriptedLLM({SPEC_SYSTEM: read_venue, EXTRACT_SYSTEM: lambda user: {"claims": []}})
    result = extract_all(venue, llm, principal=AGENT)
    # Only the interview's turns are read (2026-10-21 amendment); no spec reading, the inventory untouched.
    assert llm.calls == [EXTRACT_SYSTEM] and not result.failed and len(result.skipped) == 1
    assert venue.claims() == [] and proposals(venue) == []


# --- VC-3: house specs are records --------------------------------------------------------


@pytest.mark.parametrize(
    "line,expected",
    [
        ("- 2 oz rye whiskey", (2.0, "oz")),
        ("- ¾ oz lemon juice", (0.75, "oz")),
        ("- 1 ½ oz dry gin", (1.5, "oz")),
        ("- 1/2 oz syrup", (0.5, "oz")),
        ("- 45 ml blanco tequila", (45.0, "ml")),
        ("- 2 dashes aromatic bitters", (2.0, "dash")),
        ("- 1 barspoon maraschino", (1.0, "barspoon")),
        ("- 1 whole egg", (1.0, None)),
        ("rye whiskey, 2oz", (2.0, "oz")),
        ("- Top with soda water", (None, None)),
    ],
)
def test_amounts_parse_from_the_line(line, expected):
    assert parse_amount(line) == expected


def test_five_specs_yield_five_drinks_five_specs_and_correct_uses(venue):
    add_source(venue, "venue_spec_sheet.md")
    result, llm = run_extract(venue)
    assert not result.failed and llm.calls == [SPEC_SYSTEM]  # no position extraction, no reconciliation
    rows = proposals(venue)

    def by_kind(kind: str) -> list[str]:
        return sorted(p["label"] for p in rows if p["type"] == "entity" and p["kind"] == kind)

    assert by_kind("drink") == sorted(DOUBLE + ("Hollow Oak Flip",))
    assert len(by_kind("spec")) == 5 and all(s.endswith("(spec, 2026-09-01)") for s in by_kind("spec"))
    assert by_kind("product") == ["Quillmark Navy Gin"]
    assert by_kind("technique") == ["double strain", "fine strain", "shake"]
    assert "cola" not in by_kind("ingredient")  # its locator was another drink's line
    assert any("cola" in w for w in result.warnings)

    edges = [p for p in rows if p["type"] == "edge"]
    assert sum(e["rel"] == "has_spec" for e in edges) == 5
    has_spec = {e["to"]: label_of(venue, e["from"]) for e in edges if e["rel"] == "has_spec"}
    uses = {(has_spec[e["from"]], label_of(venue, e["to"])): e["attrs"] for e in edges if e["rel"] == "uses"}
    assert uses == EXPECTED_USES

    # Every proposal points at the spec sheet and a line (or, for a spec, its whole section) that resolves.
    art = next(venue.iter_artifacts())
    lines = {b.locator for b in artifact_blocks(venue.read_artifact_content(art["id"]), art)}
    for p in rows:
        for src in p["sources"]:
            assert src["artifact_id"] == art["id"] and src["locator"]
            first = re.sub(r"-\d+$", "", src["locator"])
            assert first in lines
        assert not {"asserted_by", "stance", "concepts"} & set(p)
    assert next(p for p in rows if p.get("kind") == "spec")["sources"][0]["locator"].endswith("¶1-5")

    # A spec never becomes a claim or a nomination.
    assert not venue.claims_path.exists() or venue.claims() == []
    assert not parse_nominations(venue.nominations_path.read_text(encoding="utf-8"))

    # Running again reads nothing twice.
    _, llm = run_extract(venue)
    assert llm.calls == []


def test_menu_item_without_a_spec_is_proposed_and_flagged(venue):
    add_source(venue, "venue_menu.md")
    run_extract(venue)
    drinks = {p["label"]: p for p in proposals(venue) if p.get("kind") == "drink"}
    assert set(drinks) == {
        "Lanternfish Sour",
        "Lanternfish Sour, Smoked",
        "Tidewater Daisy",
        "Mossgate Collins",
        "Saltmarsh Spritz",
    }
    assert all(any(f["reason"] == "no_spec" for f in p["flags"]) for p in drinks.values())
    assert all(p["review"] == "batch" for p in drinks.values())  # informational, not a duplicate
    riff = next(p for p in proposals(venue) if p["type"] == "edge" and p["rel"] == "riff_of")
    assert (label_of(venue, riff["from"]), label_of(venue, riff["to"])) == (
        "Lanternfish Sour, Smoked",
        "Lanternfish Sour",
    )

    # The spec sheet arrives: the drinks it covers lose the flag; the spritz keeps it.
    add_source(venue, "venue_spec_sheet.md")
    run_extract(venue)
    flagged = {p["label"] for p in proposals(venue) if any(f["reason"] == "no_spec" for f in p["flags"])}
    assert flagged == {"Lanternfish Sour, Smoked", "Saltmarsh Spritz"}


def test_specs_are_reviewed_by_batch_and_keep_their_amounts(venue):
    add_source(venue, "venue_spec_sheet.md")
    run_extract(venue)
    accept_all(venue)
    entities = list(read_jsonl(venue.entities_path))
    assert sum(e["kind"] == "drink" for e in entities) == 5 and sum(e["kind"] == "spec" for e in entities) == 5
    edges = list(read_jsonl(venue.edges_path))
    labels = {e["id"]: e["label"] for e in entities}
    drink_of = {e["to"]: labels[e["from"]] for e in edges if e["rel"] == "has_spec"}
    assert {(drink_of[e["from"]], labels[e["to"]]): e["attrs"] for e in edges if e["rel"] == "uses"} == EXPECTED_USES
    assert all(e["evidence"]["locator"] for e in edges)
    assert {e["sensitivity"] for e in entities} == {"internal"}
    assert not venue.claims_path.exists() or venue.claims() == []


def test_edge_edit_may_change_amounts_only(venue):
    add_source(venue, "venue_spec_sheet.md")
    run_extract(venue)
    rows = proposals(venue)
    batch = [p["id"] for p in rows if p["type"] == "entity"]
    uses = [p for p in rows if p["type"] == "edge" and p["rel"] == "uses"]
    fix, bad = uses[0], uses[1]
    decisions = [
        {"id": "dec_e1", "decision": "accept", "targets": batch},
        {"id": "dec_e2", "decision": "edit", "target": fix["id"], "changes": {"attrs": {"amount": 1.0, "unit": "oz"}}},
        {"id": "dec_e3", "decision": "edit", "target": bad["id"], "changes": {"attrs": {"garnish": "lemon"}}},
    ]
    append_jsonl(venue.entity_decisions_path, [{**d, "curator": CURATOR_ID, "decided_at": STAMP} for d in decisions])
    result = commit_entity_decisions(venue, principal=VENUE_CURATOR)
    assert any("uses carries only amount, unit" in r for r in result.refused)
    approved = [e for e in read_jsonl(venue.edges_path) if e["proposal_id"] == fix["id"]]
    assert approved[0]["attrs"] == {"amount": 1.0, "unit": "oz"}


# --- VC-5: patterns from the venue's own specs ---------------------------------------------


def test_pattern_is_proposed_once_with_its_exception_and_nothing_reaches_canon(venue):
    specs_accepted(venue)
    result, llm = run_extract(venue, pattern_reading())
    assert llm.calls == [PATTERN_SYSTEM] and result.patterns_proposed == 1
    assert any("fewer than 3" in w for w in result.warnings)

    blocks = parse_patterns(venue.patterns_path.read_text(encoding="utf-8"))
    assert [b.pattern_id for b in blocks] == ["PATTERN-001"]
    text = venue.patterns_path.read_text(encoding="utf-8")
    assert f"Looks like: {PATTERN}" in text and "Exceptions: Hollow Oak Flip" in text
    assert "Supported by: " in text and "(+1)" in text
    record = next(read_jsonl(venue.patterns_proposed_path))
    assert record["basis"] == "inferred" and len(record["supporting"]) == 4 and len(record["exceptions"]) == 1
    assert record["evidence"] and all(ev["locator"].startswith("§") for ev in record["evidence"])

    # Nothing is written to canon, claims or the nomination queue before a decision.
    assert canon(venue) == [] and venue.claims() == []
    assert "PATTERN" not in venue.nominations_path.read_text(encoding="utf-8")

    # Unchanged specs: no second call. A forced call that sees it again does not repeat it.
    _, llm = run_extract(venue, pattern_reading())
    assert llm.calls == []
    run_extract(venue, pattern_reading(PATTERN.upper()), force=True)
    assert len(list(read_jsonl(venue.patterns_proposed_path))) == 1
    assert len(parse_patterns(venue.patterns_path.read_text(encoding="utf-8"))) == 1


def test_no_is_recorded_and_never_proposed_again(venue):
    specs_accepted(venue)
    run_extract(venue, pattern_reading())
    tick(venue, "PATTERN-001", "no, that's a coincidence")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    assert out.rejected == ["PATTERN-001"] and not out.errors and canon(venue) == []
    record = next(read_jsonl(venue.patterns_proposed_path))
    assert record["status"] == "rejected" and record["decision"]["curator"] == CURATOR_ID
    assert parse_patterns(venue.patterns_path.read_text(encoding="utf-8")) == []

    # A new spec changes the set, so the model is asked again and proposes the same pattern: it is dropped.
    add_source(venue, "", name="2026-07-15-opening.md", text=EARLY_SHEET)
    _, llm = run_extract(venue, pattern_reading("every shaken drink is double-strained"))
    accept_all(venue)
    _, llm = run_extract(venue, pattern_reading("every shaken drink is double-strained"))
    assert PATTERN_SYSTEM in llm.calls
    assert [r["status"] for r in read_jsonl(venue.patterns_proposed_path)] == ["rejected"]
    assert parse_patterns(venue.patterns_path.read_text(encoding="utf-8")) == []
    assert any(e["event_type"] == "pattern-reject" and e["actor"] == CURATOR_ID for e in read_jsonl(venue.events_path))


def test_yes_writes_an_inferred_position_dated_by_its_earliest_spec(venue):
    specs_accepted(venue, EARLY_SHEET)
    run_extract(venue, pattern_reading(supporters=DOUBLE + ("Brightwater Sour",)))
    tick(venue, "PATTERN-001", "yes, that's a house rule", notes="Since day one.")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    assert not out.errors and len(out.confirmed) == 1
    [row] = canon(venue)
    assert row["basis"] == "inferred" and row["statement"] == PATTERN and row["status"] == "active"
    assert row["valid_from"] == "2026-07-15" and row["valid_from_source"] == "evidence"  # the earliest spec
    assert row["promoted_at"].startswith("2026-") and row["promoted_at"][:10] != row["valid_from"]
    assert len(row["evidence"]) == 5 and all(ev["spec_id"].startswith("ent_") for ev in row["evidence"])
    assert len(row["exceptions"]) == 1  # kept beside the position, never blocking it
    record = next(read_jsonl(venue.patterns_proposed_path))
    assert record["status"] == "confirmed" and record["canon_id"] == row["id"]
    assert row["decision_id"] == record["decision"]["id"] and row["note"] == "Since day one."
    assert parse_patterns(venue.patterns_path.read_text(encoding="utf-8")) == []
    event = next(e for e in read_jsonl(venue.events_path) if e["event_type"] == "pattern-confirm")
    assert event["canon_id"] == row["id"] and event["decision_id"] == row["decision_id"]
    assert venue.claims() == []  # a pattern never passes through claims or nominations


def test_condition_keeps_the_qualifier_and_curator_may_override_wording_and_date(venue):
    specs_accepted(venue)
    run_extract(venue, pattern_reading())
    tick(venue, "PATTERN-001", "yes, with a condition — Qualifier: ____")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    assert any("needs a Qualifier" in e for e in out.errors) and canon(venue) == []

    text = venue.patterns_path.read_text(encoding="utf-8")
    venue.patterns_path.write_text(
        text.replace("Qualifier: ____", "Qualifier: except drinks with egg"), encoding="utf-8"
    )
    tick(venue, "PATTERN-001", "", canonical_wording="We double strain every shaken drink.", valid_from="2026-01-01")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    [row] = canon(venue)
    assert row["qualifier"] == "except drinks with egg"
    assert row["statement"] == "We double strain every shaken drink."
    assert row["valid_from"] == "2026-01-01" and row["valid_from_source"] == "curator"


def test_only_the_partitions_curator_may_decide_a_pattern(venue):
    specs_accepted(venue)
    run_extract(venue, pattern_reading())
    tick(venue, "PATTERN-001", "yes, that's a house rule")
    for who in (ANDY, AGENT, Principal(id=CURATOR_ID, role="delegate")):
        out = commit_patterns(venue, principal=who)
        assert out.errors and "denied" in out.errors[0] and canon(venue) == []
        assert next(read_jsonl(venue.patterns_proposed_path))["status"] == "pending"
    assert "[x] yes, that's a house rule" in venue.patterns_path.read_text(encoding="utf-8")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    assert len(out.confirmed) == 1 and len(canon(venue)) == 1


def test_defer_keeps_the_question_open(venue):
    specs_accepted(venue)
    run_extract(venue, pattern_reading())
    tick(venue, "PATTERN-001", "defer")
    out = commit_patterns(venue, principal=VENUE_CURATOR)
    assert out.deferred == ["PATTERN-001"] and canon(venue) == []
    [block] = parse_patterns(venue.patterns_path.read_text(encoding="utf-8"))
    assert block.disposition is None


def test_cli_commit_applies_pattern_decisions(venue, capsys):
    specs_accepted(venue)
    run_extract(venue, pattern_reading())
    tick(venue, "PATTERN-001", "yes, that's a house rule")
    assert main(["--repo", str(venue.root), "commit-nominations"]) == 0
    assert "pattern: confirmed PATTERN-001" in capsys.readouterr().out
    assert canon(venue)[0]["promoted_by"] == CURATOR_ID


def test_starters_and_too_few_specs_are_never_pattern_evidence(venue, monkeypatch):
    specs_accepted(venue)
    starter = (FIXTURES / "starter_catalog.md").read_text(encoding="utf-8")
    add_source(venue, "", name="catalog.md", text=starter)
    sid = next(a["id"] for a in venue.iter_artifacts() if a["type"] == "starter")
    # A spec entity sourced from a starter (as if written by hand) is never shown to the model.
    smuggled = {
        "id": "ent_aaaaaaaaaaaa",
        "owner": venue.owner,
        "profile": "beverage",
        "kind": "spec",
        "label": "Quillfeather Sour (spec)",
        "aliases": [],
        "external_ids": {},
        "status": "active",
        "merged_into": None,
        "created_by": "nomination",
        "sources": [{"artifact_id": sid, "locator": "§2¶1"}],
        "decision_id": "dec_x",
    }
    append_jsonl(venue.entities_path, [smuggled])
    shown = {s.id for s in accepted_specs(venue, AGENT)}
    assert len(shown) == 5 and smuggled["id"] not in shown

    monkeypatch.setenv("BRAIN_PATTERN_MIN", "6")
    _, llm = run_extract(venue, pattern_reading(), force=True)
    assert PATTERN_SYSTEM not in llm.calls  # five accepted specs, fewer than the minimum: no call at all


# --- VC-10: generic seed vocabulary ---------------------------------------------------------


def test_new_partition_starts_with_the_profiles_seed_concepts(venue):
    assert not venue.concepts_path.exists()
    result, _ = run_extract(venue)
    concepts = venue.concepts()
    assert result.concepts_seeded == len(concepts) == 10
    assert {c["id"] for c in concepts} >= {"concept:balance", "concept:dilution", "concept:no-and-low-alcohol"}
    assert all(c["created_by"] == "curator" and c["owner"] == venue.owner for c in concepts)
    assert any(e["event_type"] == "seed" for e in read_jsonl(venue.events_path))

    # The curator retires one; it is never seeded back.
    write_jsonl(venue.concepts_path, [c for c in concepts if c["id"] != "concept:service"])
    result, _ = run_extract(venue)
    assert result.concepts_seeded == 0 and "concept:service" not in {c["id"] for c in venue.concepts()}


def test_existing_partition_is_never_seeded(tmp_path):
    r = init_repo(tmp_path / "taste", "test-owner", profile="beverage")
    write_jsonl(r.concepts_path, [])
    run_extract(r)
    assert r.concepts() == []


def test_seed_vocabulary_is_generic(venue):
    run_extract(venue)
    labels = {alias_key(c["label"]) for c in venue.concepts()}
    assert labels == {
        "balance",
        "dilution",
        "sweetener",
        "citrus",
        "ice",
        "glassware",
        "garnish",
        "substitution",
        "service",
        "no and low alcohol",
    }


# --- 2026-10-12: import batches -----------------------------------------------------------


def batched_sheet(batch: str = "test-import") -> str:
    """The synthetic spec sheet, tagged as one import batch."""
    text = (FIXTURES / "venue_spec_sheet.md").read_text(encoding="utf-8")
    return text.replace("type: spec-sheet\n", f"type: spec-sheet\nbatch: {batch}\n", 1)


def entity_queue(repo: OwnerRepo) -> list[dict[str, Any]]:
    return json.loads(repo.entity_queue_path.read_text(encoding="utf-8"))["proposals"]


def test_batch_front_matter_is_kept_on_the_artifact_and_a_bad_name_is_ignored(venue):
    (venue.source_dir / "house.md").write_text(batched_sheet(), encoding="utf-8")
    other = batched_sheet("Not A Name").replace("# Hollow Oak Flip", "# Other")
    (venue.source_dir / "other.md").write_text(other, encoding="utf-8")
    result = ingest_directory(venue, venue.source_dir)
    by_name = {Path(a["source"]["locator"]).name: a for a in result.created}
    assert by_name["house.md"]["batch"] == "test-import"
    assert "batch" not in by_name["other.md"]
    assert any("batch 'Not A Name'" in w for w in result.warnings)


def test_one_import_is_listed_as_one_batch_and_one_decision_accepts_it(venue):
    add_source(venue, "", name="house.md", text=batched_sheet())
    add_source(venue, "", name="2026-07-15-opening.md", text=EARLY_SHEET)  # not in the batch
    run_extract(venue)
    queue = entity_queue(venue)
    in_batch = [e for e in queue if e.get("batches") == ["test-import"]]
    rest = [e for e in queue if "batches" not in e]
    # Everything the batched sheet proposed carries its batch, edges included; the other sheet's
    # own proposals carry none. A proposal both sheets support carries the batch too.
    assert {e["label"] for e in in_batch if e.get("kind") == "drink"} == {
        "Lanternfish Sour",
        "Mossgate Collins",
        "Tidewater Daisy",
        "Copperline Gimlet",
        "Hollow Oak Flip",
    }
    assert any(e["type"] == "edge" for e in in_batch)
    assert {e["label"] for e in rest if e.get("kind") == "drink"} == {"Brightwater Sour"}
    assert next(e for e in in_batch if e.get("label") == "lemon juice")["batches"] == ["test-import"]

    # One decision: every batch-review proposal in the batch. Nothing else is decided by it.
    targets = [e["id"] for e in in_batch if e["review"] == "batch"]
    assert len(targets) == len(in_batch)  # the synthetic sheet has no likely duplicates
    append_jsonl(
        venue.entity_decisions_path,
        [{"id": "dec_batch", "decision": "accept", "targets": targets, "curator": CURATOR_ID, "decided_at": STAMP}],
    )
    result = commit_entity_decisions(venue, principal=VENUE_CURATOR)
    assert not result.refused and not result.waiting and not result.errors, result
    entities = list(read_jsonl(venue.entities_path))
    assert sum(e["kind"] == "drink" for e in entities) == 5 and sum(e["kind"] == "spec" for e in entities) == 5
    pending = [p for p in proposals(venue) if p["status"] == "pending"]
    assert {p["label"] for p in pending if p.get("kind") == "drink"} == {"Brightwater Sour"}


def test_a_spec_sheet_never_yields_positions_or_people(tmp_path):
    """A partition with the people profile too (like an owner's bar archive): a spec sheet is read
    once for drinks and specs, never mined for positions and never read for people."""
    repo = init_repo(tmp_path / "bar", "example-bar", profile=["beverage", "people"])
    add_source(repo, "", name="house.md", text=batched_sheet())
    result, llm = run_extract(repo)
    assert llm.calls == [SPEC_SYSTEM] and not result.failed
    assert repo.claims() == [] and result.people_sources == []
    assert not any(p.get("kind") in {"person", "organization"} for p in proposals(repo))
    assert "Lanternfish" not in repo.nominations_path.read_text(encoding="utf-8")
