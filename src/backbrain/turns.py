"""Speaker attribution for interviews and speaker-turn notes (2026-10-21 amendment).

An artifact of type ``interview``, or a prose artifact whose front matter says
``speaker_attribution: required``, is split into turns at ingest (one block per
``Speaker:`` line, see ``blocks.py``). Who said a turn is decided here, by code,
never by the model:

- a turn's speaker is the label at the start of its block; with ``speakers:`` in
  the front matter only those labels count, and any other block is unlabeled;
- a speaker is the partition's curator only when the label equals ``curator.id``
  or one of ``curator.aliases`` (case- and whitespace-insensitive);
- a claim's asserter is the speaker of the turn its quote comes from, inside its
  locator. A claim from another speaker keeps that speaker's label and is at most
  ``reported`` or ``uncertain``; a claim from an unlabeled block is ``unknown``;
  a claim whose turn cannot be told apart is dropped.

An artifact that needs attribution but has no labeled turn is not sent to the
model at all, so it yields no claims (it fails closed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .blocks import SPEAKER_RE, Block, find_blocks

CURATOR = "curator"
SPEAKER = "speaker"
UNLABELED = "unlabeled"


def name_key(name: str) -> str:
    """Case- and whitespace-insensitive form of a speaker label or curator name."""
    return " ".join(str(name).split()).casefold()


def curator_keys(curator: str, aliases: tuple[str, ...]) -> frozenset[str]:
    return frozenset(k for k in (name_key(n) for n in (curator, *aliases)) if k)


@dataclass(frozen=True)
class Turn:
    block: Block
    role: str  # curator | speaker | unlabeled
    speaker: str | None  # the label as written, None when unlabeled

    @property
    def locator(self) -> str:
        return self.block.locator

    def asserted_by(self, curator: str) -> dict[str, str]:
        if self.role == CURATOR:
            return {"id": curator, "type": "person"}
        if self.role == SPEAKER and self.speaker:
            return {"id": self.speaker, "type": "person"}
        return {"id": "unknown", "type": "unknown"}

    @property
    def key(self) -> tuple[str, str]:
        return (self.role, name_key(self.speaker or ""))


def speaker_label(block: Block) -> str | None:
    first = block.text.split("\n", 1)[0]
    m = SPEAKER_RE.match(first)
    return " ".join(m.group(1).split()) if m else None


def parse_turns(
    blocks: list[Block], *, curator: str, aliases: tuple[str, ...], speakers: list[str] | None = None
) -> list[Turn]:
    """One turn per block, its speaker matched against the curator by code."""
    mine = curator_keys(curator, aliases)
    declared = {name_key(s) for s in speakers or [] if name_key(s)}
    turns: list[Turn] = []
    for b in blocks:
        label = speaker_label(b)
        if label is not None and declared and name_key(label) not in declared:
            label = None  # "Note:" or "Yes:" is not a speaker when the speakers are declared
        if label is None:
            turns.append(Turn(b, UNLABELED, None))
        elif name_key(label) in mine:
            turns.append(Turn(b, CURATOR, label))
        else:
            turns.append(Turn(b, SPEAKER, label))
    return turns


def _squash(text: str) -> str:
    return " ".join(text.replace("**", "").replace("__", "").split()).casefold()


def turn_for_claim(turns: list[Turn], locator: str, quote: str) -> Turn | None:
    """The turn a claim comes from, or None when it cannot be told.

    The quote decides: the turns inside the locator whose text contains it. When
    the quote is in none of them (or is empty), the locator must cover one speaker
    only. Turns that disagree are never resolved in the curator's favour.
    """
    by_loc = {t.locator: t for t in turns}
    covered = [by_loc[b.locator] for b in find_blocks([t.block for t in turns], locator) if b.locator in by_loc]
    if not covered:
        return None
    needle = _squash(quote)
    hits = [t for t in covered if needle and needle in _squash(t.block.text)] or covered
    if len({t.key for t in hits}) != 1:
        return None
    return hits[0]


def attribute_claims(
    claims: list[dict[str, Any]], turns: list[Turn], *, curator: str, warnings: list[str], artifact_id: str
) -> list[dict[str, Any]]:
    """Set ``asserted_by`` from the turn each claim comes from; drop claims no single turn accounts for."""
    kept: list[dict[str, Any]] = []
    for c in claims:
        ev = c["evidence"]
        turn = turn_for_claim(turns, ev["locator"], ev.get("quote", ""))
        if turn is None:
            warnings.append(
                f"{artifact_id}: dropped claim {c['statement'][:60]!r}: its quote is not in one speaker's turn"
            )
            continue
        c["asserted_by"] = turn.asserted_by(curator)
        if turn.role != CURATOR and c["stance"] != "uncertain":
            c["stance"] = "reported"  # another speaker's view is reported, never the curator's own
        if turn.speaker:
            ev["speaker"] = turn.speaker
        kept.append(c)
    return kept


def format_turns(turns: list[Turn]) -> str:
    """Turns with their locators and the speaker as code matched it, as shown to the model."""
    out = []
    for t in turns:
        heading = f" [{t.block.heading}]" if t.block.heading else ""
        if t.role == CURATOR:
            who = f"speaker: {t.speaker} (the curator)"
        elif t.role == SPEAKER:
            who = f"speaker: {t.speaker} (not the curator)"
        else:
            who = "no speaker label (not the curator)"
        out.append(f"[{t.locator}]{heading} {who}\n{t.block.text}\n")
    return "\n".join(out)
