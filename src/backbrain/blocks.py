"""Structural chunking: split normalized Markdown into section/paragraph blocks.

Locators are ``§<section>¶<paragraph>`` or a range ``§<section>¶<start>-<end>``.
Section 0 is any text before the first heading; every heading starts a new section. Paragraph numbering restarts in
each section. The split is deterministic so locators recorded at extraction
time can be resolved against the artifact content later.

Venue source types (2026-10-08 amendment, VC-2) are lists, not prose, so a
block is smaller than a paragraph. Every type keeps one section per heading:

    menu        one block per drink: a list item (with its continuation lines) or a paragraph
    spec-sheet  one section per drink; every non-blank line (an ingredient, the method) is a block
    inventory   one block per bottle: every non-blank line
    interview   one section per question id; one block per turn, a turn starting at "Speaker:"

A prose artifact whose front matter says ``speaker_attribution: required``
(2026-10-21 amendment) is split into turns like an interview, so every turn has
its own locator and a speaker that code, not the model, reads (``turns.py``).

Everything that resolves a locator must split with the artifact's mode, so
always go through ``artifact_blocks`` when the artifact is known.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
LIST_ITEM_RE = re.compile(r"^\s{0,3}(?:[-*+]|\d+[.)])\s+")
SPEAKER_RE = re.compile(r"^\s*(?:\*\*|__)?([^\W\d_][\w .'’-]{0,40}?)(?:\*\*|__)?\s*:(?:\*\*|__)?(?:\s|$)")

MODES = ("prose", "items", "lines", "turns")
TYPE_MODES = {"menu": "items", "spec-sheet": "lines", "inventory": "lines", "interview": "turns"}


def mode_for(artifact_type: str | None, speaker_attribution: str | None = None) -> str:
    mode = TYPE_MODES.get(artifact_type or "", "prose")
    if mode == "prose" and artifact_type != "starter" and speaker_attribution == "required":
        return "turns"
    return mode


def requires_speaker_attribution(artifact: dict) -> bool:
    """An interview, or a prose artifact marked ``speaker_attribution: required`` (2026-10-21 amendment)."""
    return mode_for(artifact.get("type"), artifact.get("speaker_attribution")) == "turns"


def _starts_block(line: str, mode: str) -> bool:
    if mode == "lines":
        return True
    if mode == "items":
        return bool(LIST_ITEM_RE.match(line))
    if mode == "turns":
        return bool(SPEAKER_RE.match(line))
    return False


@dataclass(frozen=True)
class Block:
    section: int
    paragraph: int
    heading: str
    text: str

    @property
    def locator(self) -> str:
        return f"§{self.section}¶{self.paragraph}"


def split_blocks(text: str, mode: str = "prose") -> list[Block]:
    if mode not in MODES:
        raise ValueError(f"unknown block mode {mode!r}")
    blocks: list[Block] = []
    section = 0
    heading = ""
    paragraph = 0
    buffer: list[str] = []
    in_code = False

    def flush() -> None:
        nonlocal paragraph, buffer
        body = "\n".join(buffer).strip()
        buffer = []
        if body:
            paragraph += 1
            blocks.append(Block(section=section, paragraph=paragraph, heading=heading, text=body))

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            buffer.append(line)
            continue
        if in_code:
            buffer.append(line)
            continue
        m = HEADING_RE.match(line)
        if m:
            flush()
            section += 1
            paragraph = 0
            heading = m.group(2)
            continue
        if not line.strip():
            flush()
            continue
        if _starts_block(line, mode):
            flush()
        buffer.append(line)
    flush()
    return blocks


def artifact_blocks(text: str, artifact: dict) -> list[Block]:
    """Blocks of an artifact's content, split the way its type was split at ingest."""
    return split_blocks(text, mode_for(artifact.get("type"), artifact.get("speaker_attribution")))


def format_locator(section: int, paragraph: int) -> str:
    return f"§{section}¶{paragraph}"


LOCATOR_RE = re.compile(r"^§\s*(\d+)\s*¶\s*(\d+)(?:\s*[-–]\s*(\d+))?$")


def parse_locator(locator: str) -> tuple[int, int, int] | None:
    """Return (section, first paragraph, last paragraph) or None if malformed."""
    m = LOCATOR_RE.match(locator.strip())
    if not m:
        return None
    section, start = int(m.group(1)), int(m.group(2))
    end = int(m.group(3)) if m.group(3) else start
    if end < start:
        return None
    return section, start, end


def normalize_locator(locator: str) -> str | None:
    parsed = parse_locator(locator)
    if parsed is None:
        return None
    section, start, end = parsed
    return f"§{section}¶{start}" if start == end else f"§{section}¶{start}-{end}"


def find_blocks(blocks: list[Block], locator: str) -> list[Block]:
    """Every block covered by the locator; empty if any paragraph in the range is missing."""
    parsed = parse_locator(locator)
    if parsed is None:
        return []
    section, start, end = parsed
    found = [b for b in blocks if b.section == section and start <= b.paragraph <= end]
    return found if len(found) == end - start + 1 else []


def find_block(blocks: list[Block], locator: str) -> Block | None:
    """First block of the locator, or None if the locator does not fully resolve."""
    found = find_blocks(blocks, locator)
    return found[0] if found else None


def format_blocks(blocks: list[Block]) -> str:
    """Blocks with their locators, as shown to the model."""
    out = []
    for b in blocks:
        heading = f" [{b.heading}]" if b.heading else ""
        out.append(f"[{b.locator}]{heading}\n{b.text}\n")
    return "\n".join(out)
