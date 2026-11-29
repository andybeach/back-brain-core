"""House specs are records, not positions (2026-10-08 amendment, VC-3).

``brain extract`` reads each of the owner's own ``menu`` and ``spec-sheet``
artifacts once and proposes what they name into
``staging/entities-proposed.jsonl``, through the same ``ProposalBook`` as
starters, so review is by batch with likely duplicates pulled out:

    menu        a ``drink`` per item (and ``riff_of`` where the text says so)
    spec-sheet  a ``drink`` and a ``spec`` per section, ``has_spec`` between them,
                ``uses`` (with ``{amount, unit}``) to each ingredient or product,
                ``uses_technique`` and ``served_in``

Every proposal carries the artifact and locator it came from. A spec has no
``asserted_by``, no stance and no concepts: it never becomes a claim and never
enters the nomination queue. Amounts are read from the ingredient line itself
where they parse; the model's reading is used only when the line does not.

A drink proposal with no ``has_spec`` edge (a menu item no spec sheet covers)
carries a ``no_spec`` flag. The flag is informational; it does not pull the
drink out of batch review.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from . import SPEC_PROPOSER_VERSION
from .blocks import Block, artifact_blocks, find_block, format_blocks, normalize_locator, parse_locator
from .entities import DEFAULT_SENSITIVITY, ProposalBook, _aliases, alias_key, load_edges
from .llm import LLM
from .prompts import prompt_hash, render
from .store import is_starter

SPEC_SOURCES = frozenset({"menu", "spec-sheet"})

SPEC_SYSTEM = (
    "You list the drinks a venue's own menu or spec sheet names and what each recipe uses, using only the "
    "supplied kinds, and return only JSON matching the schema."
)

_LABELLED = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "locator"],
    "properties": {"label": {"type": "string"}, "locator": {"type": "string"}},
}
SPECS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["drinks"],
    "properties": {
        "drinks": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["label", "aliases", "locator", "riff_of", "ingredients", "techniques", "glassware"],
                "properties": {
                    "label": {"type": "string"},
                    "aliases": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["text", "lang"],
                            "properties": {"text": {"type": "string"}, "lang": {"type": "string"}},
                        },
                    },
                    "locator": {"type": "string"},
                    "riff_of": {"type": "string"},
                    "ingredients": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["label", "kind", "locator", "amount", "unit"],
                            "properties": {
                                "label": {"type": "string"},
                                "kind": {"enum": ["ingredient", "product"]},
                                "locator": {"type": "string"},
                                "amount": {"type": "string"},
                                "unit": {"type": "string"},
                            },
                        },
                    },
                    "techniques": {"type": "array", "items": _LABELLED},
                    "glassware": {"type": "array", "items": _LABELLED},
                },
            },
        }
    },
}


# --- amounts ------------------------------------------------------------------------

_VULGAR = {"½": "1/2", "¼": "1/4", "¾": "3/4", "⅓": "1/3", "⅔": "2/3", "⅛": "1/8"}
_UNITS = {
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "ml": "ml",
    "cl": "cl",
    "dash": "dash",
    "dashes": "dash",
    "drop": "drop",
    "drops": "drop",
    "barspoon": "barspoon",
    "barspoons": "barspoon",
    "bsp": "barspoon",
    "tsp": "tsp",
    "teaspoon": "tsp",
    "teaspoons": "tsp",
    "tbsp": "tbsp",
    "tablespoon": "tbsp",
    "tablespoons": "tbsp",
    "part": "part",
    "parts": "part",
}
_NUMBER = r"(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
_UNIT = r"(" + "|".join(sorted(_UNITS, key=len, reverse=True)) + r")\b"
LEADING_AMOUNT_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?" + _NUMBER + r"\s*(?:" + _UNIT + r")?", re.IGNORECASE)
ANY_AMOUNT_RE = re.compile(_NUMBER + r"\s*" + _UNIT, re.IGNORECASE)


def _number(text: str) -> float | None:
    try:
        total = sum(Fraction(part) for part in text.split())
    except (ValueError, ZeroDivisionError):
        return None
    return round(float(total), 4)


def _plain(text: str) -> str:
    for glyph, frac in _VULGAR.items():
        text = re.sub(rf"(\d)\s*{glyph}", rf"\1 {frac}", text).replace(glyph, frac)
    return text


def parse_amount(text: str) -> tuple[float | None, str | None]:
    """``(amount, unit)`` from an ingredient line such as ``- 1 ½ oz rye`` or ``rye, 45 ml``. Units are normalized."""
    plain = _plain(text)
    m = LEADING_AMOUNT_RE.match(plain) or ANY_AMOUNT_RE.search(plain)
    if not m:
        return None, None
    amount = _number(m.group(1))
    unit = _UNITS.get((m.group(2) or "").lower()) if m.group(2) else None
    return amount, unit


def _attrs(line: Block | None, raw_amount: str, raw_unit: str) -> dict[str, Any]:
    amount, unit = parse_amount(line.text) if line is not None else (None, None)
    if amount is None and raw_amount.strip():
        amount, _ = parse_amount(raw_amount)
    if unit is None and raw_unit.strip():
        unit = _UNITS.get(raw_unit.strip().lower(), raw_unit.strip().lower())
    return {"amount": amount, "unit": unit} if amount is not None else {}


# --- proposing -------------------------------------------------------------------------


def _section_locator(blocks: list[Block], locator: str) -> str | None:
    """``§s¶1-n`` for the whole section a resolvable locator falls in."""
    parsed = parse_locator(locator)
    if parsed is None or find_block(blocks, locator) is None:
        return None
    section = parsed[0]
    paras = [b.paragraph for b in blocks if b.section == section]
    return normalize_locator(f"§{section}¶{min(paras)}-{max(paras)}")


def propose_from_venue(
    book: ProposalBook, llm: LLM, artifact: dict[str, Any], *, warnings: list[str]
) -> tuple[int, int]:
    """Propose drinks (and, from a spec sheet, specs and their edges) from one venue artifact.

    Returns (entities, edges) seen. Only kinds and relations the profile allows
    from this artifact type survive, and every spec edge must point at a line in
    that drink's own section.
    """
    repo, profile = book.repo, book.profile
    atype = str(artifact.get("type"))
    content = repo.read_artifact_content(artifact["id"])
    blocks = artifact_blocks(content, artifact)
    prompt = render(
        "propose_specs",
        owner=repo.owner,
        artifact_type=atype,
        profile=profile.describe(atype),
        title=artifact["title"],
        content=format_blocks(blocks),
    )
    raw = llm.complete_json(system=SPEC_SYSTEM, user=prompt, schema=SPECS_SCHEMA)
    proposer = {"version": SPEC_PROPOSER_VERSION, "prompt_hash": prompt_hash("propose_specs"), "model": llm.model_name}

    def source(locator: str | None) -> dict[str, Any]:
        return {
            "ref": {"artifact_id": artifact["id"], "locator": locator},
            "sensitivity": artifact.get("sensitivity", DEFAULT_SENSITIVITY),
            "published": bool(artifact.get("publication_permission", False)),
        }

    def line(locator: Any) -> tuple[Block | None, str | None]:
        loc = str(locator or "")
        block = find_block(blocks, loc)
        return block, (normalize_locator(loc) if block is not None else None)

    def in_section(locator: Any, section: int, what: str) -> tuple[Block | None, str | None]:
        """A line in the drink's own section, or nothing: a spec edge's evidence is that line."""
        block, loc = line(locator)
        if block is None or block.section != section:
            warnings.append(f"{artifact['id']}: dropped {what}: locator {locator!r} is not its line")
            return None, None
        return block, loc

    n_entities = n_edges = 0

    def entity(kind: str, label: str, aliases: list[dict[str, str]], locator: str | None) -> str | None:
        nonlocal n_entities
        if not profile.allows_kind(kind, atype):
            warnings.append(f"{artifact['id']}: dropped {kind} {label!r}, not proposed from a {atype}")
            return None
        ref = book.add_entity(kind, label, aliases, source(locator), proposer)
        if ref is not None:
            n_entities += 1
        return ref

    def edge(src: str, rel: str, dst: str, locator: str | None, attrs: dict[str, Any] | None = None) -> None:
        nonlocal n_edges
        if not profile.allows_edge(rel, book.kind_of(src) or "", book.kind_of(dst) or "", atype):
            warnings.append(f"{artifact['id']}: dropped relation {rel}, not proposed from a {atype}")
            return
        if book.add_edge(src, rel, dst, source(locator), proposer, attrs) is not None:
            n_edges += 1

    for item in raw.get("drinks") or []:
        label = " ".join(str(item.get("label", "")).split())
        if not label:
            continue
        head, head_loc = line(item.get("locator"))
        drink = entity("drink", label, _aliases(item.get("aliases")), head_loc)
        if drink is None:
            continue
        original = " ".join(str(item.get("riff_of", "")).split())
        if original and alias_key(original) != alias_key(label):
            base = entity("drink", original, [], head_loc)
            if base is not None:
                edge(drink, "riff_of", base, head_loc)
        if atype != "spec-sheet":
            continue

        section = _section_locator(blocks, str(item.get("locator") or ""))
        if section is None or head is None:
            warnings.append(f"{artifact['id']}: no spec for {label!r}: its locator does not resolve")
            continue
        spec = entity("spec", f"{label} (spec, {artifact['evidence_date']})", [], section)
        if spec is None:
            continue
        edge(drink, "has_spec", spec, section)

        for ing in item.get("ingredients") or []:
            name = " ".join(str(ing.get("label", "")).split())
            kind = str(ing.get("kind", "ingredient"))
            block, loc = in_section(ing.get("locator"), head.section, f"ingredient {name!r} for {label!r}")
            if not name or block is None:
                continue
            target = entity(kind, name, [], loc)
            if target is not None:
                edge(spec, "uses", target, loc, _attrs(block, str(ing.get("amount", "")), str(ing.get("unit", ""))))
        for rel, kind, key in (("uses_technique", "technique", "techniques"), ("served_in", "glassware", "glassware")):
            for thing in item.get(key) or []:
                name = " ".join(str(thing.get("label", "")).split())
                block, loc = in_section(thing.get("locator"), head.section, f"{kind} {name!r} for {label!r}")
                if not name or block is None:
                    continue
                target = entity(kind, name, [], loc)
                if target is not None:
                    edge(spec, rel, target, loc)
    return n_entities, n_edges


def flag_drinks_without_spec(book: ProposalBook) -> None:
    """Mark pending drink proposals that no ``has_spec`` edge (proposed or approved) starts from."""
    covered = {book._canon(p["from"]) for p in book.proposals if p["type"] == "edge" and p["rel"] == "has_spec"}
    approved = load_edges(book.repo, book.principal).values()
    covered |= {book._canon(e["from"]) for e in approved if e.get("rel") == "has_spec"}
    for p in book.proposals:
        if p["type"] != "entity" or p["kind"] != "drink" or p["status"] != "pending":
            continue
        flags = [f for f in p["flags"] if f.get("reason") != "no_spec"]
        if book._canon(p["id"]) not in covered:
            flags.append({"reason": "no_spec", "with": p["sources"][0]["artifact_id"] if p["sources"] else ""})
        p["flags"] = flags


def is_spec_source(artifact: dict[str, Any]) -> bool:
    return artifact.get("type") in SPEC_SOURCES and not is_starter(artifact)
