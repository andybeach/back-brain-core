"""Stable identifiers and content hashing."""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime

PREFIXES = {
    "artifact": "art",
    "claim": "claim",
    "canon": "canon",
    "event": "evt",
    "concept": "concept",
    "cluster": "clu",
    "entity": "ent",
    "edge": "edge",
    "proposal": "prop",
    "relation": "rel",
    "pattern": "pat",
    "decision": "dec",
    "recipe_edit": "redit",
}


def new_id(kind: str) -> str:
    """Random, stable-once-assigned identifier such as ``art_3f9a1c2b7d4e``."""
    prefix = PREFIXES[kind]
    return f"{prefix}_{secrets.token_hex(6)}"


def concept_id(label: str) -> str:
    """Deterministic slug id for a curator-seeded concept: ``concept:switching-costs``."""
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in label.strip())
    while "--" in slug:
        slug = slug.replace("--", "-")
    return f"concept:{slug.strip('-')}"


def content_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()
