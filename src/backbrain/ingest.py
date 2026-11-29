"""``brain ingest``: turn bounded source Markdown into immutable artifact records.

No connector architecture. Reads ``*.md`` files from a directory, parses a
small front-matter block, normalizes the body, computes a content hash,
rejects exact duplicates, and writes a manifest plus a content copy under
``artifacts/``.

Front matter keys understood (all optional):

    title:      display title (falls back to first heading, then filename)
    date:       evidence date, YYYY-MM-DD (publication or authored date)
    type:       essay | deep-cut | sidebar | system-alert | reference | note | starter
                | menu | spec-sheet | inventory | interview (venue types; see ``blocks.py``)
    source:     source system name, default "file"
    source_id:  native id in the source system, default the filename
    url:        locator in the source system, default the file path
    sensitivity: public | internal | confidential | privileged. When silent: brain.json
                ``default_sensitivity``, else ``internal`` for a venue type, else ``public``
    published:  true | false (sets publication_permission, default false)
    policies:   comma-separated policy names
    batch:      an import batch name (lowercase letters, digits and hyphens, e.g. ``spring-menu``),
                carried onto the artifact so the entity queue can list one import's proposals
                together for one batch decision (2026-10-12 amendment). Anything else is ignored
                with a warning.
    speaker_attribution: ``required`` (2026-10-21 amendment): the body is "Name: words" turns, split
                one block per turn, and a claim may be the curator's only from the curator's own
                turns (``turns.py``). Always so for ``interview``. Any other value is ignored with
                a warning.
    speakers:   comma-separated speaker labels; with it, only these labels start a speaker's turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .blocks import mode_for, split_blocks
from .ids import content_hash, new_id, now_iso
from .store import VENUE_DEFAULT_SENSITIVITY, VENUE_TYPES, OwnerRepo

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
DATE_IN_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BATCH_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


@dataclass
class IngestResult:
    created: list[dict[str, Any]]
    skipped: list[tuple[Path, str]]
    warnings: list[str]


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    m = FRONT_MATTER_RE.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, _, value = line.partition(":")
        value = value.strip().strip('"').strip("'")
        meta[key.strip().lower()] = value
    return meta, text[m.end() :]


def normalize(body: str) -> str:
    text = body.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"true", "yes", "1"}


def _evidence_date(meta: dict[str, str], path: Path, warnings: list[str]) -> tuple[str, str]:
    stated = meta.get("date")
    if stated and DATE_RE.match(stated):
        return stated, "stated"
    m = DATE_IN_NAME_RE.search(path.name)
    if m:
        return m.group(1), "inferred"
    warnings.append(f"{path.name}: no evidence date in front matter or filename; using capture date")
    return datetime.now(UTC).date().isoformat(), "unknown"


def _title(meta: dict[str, str], body: str, path: Path) -> str:
    if meta.get("title"):
        return meta["title"]
    for line in body.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return path.stem.replace("-", " ").replace("_", " ")


def default_sensitivity(repo: OwnerRepo, artifact_type: str) -> str:
    if repo.default_sensitivity:
        return repo.default_sensitivity
    return VENUE_DEFAULT_SENSITIVITY if artifact_type in VENUE_TYPES else "public"


def build_artifact(
    repo: OwnerRepo, path: Path, *, default_published: bool = False
) -> tuple[dict[str, Any], str, list[str]]:
    warnings: list[str] = []
    raw = path.read_text(encoding="utf-8")
    meta, body = parse_front_matter(raw)
    content = normalize(body)
    artifact_type = meta.get("type", "essay")
    attribution = meta.get("speaker_attribution", "").strip().lower()
    if attribution and attribution != "required":
        warnings.append(f"{path.name}: speaker_attribution {attribution!r} is not 'required'; ignored")
        attribution = ""
    speakers = [s.strip() for s in meta.get("speakers", "").split(",") if s.strip()]
    blocks = split_blocks(content, mode_for(artifact_type, attribution or None))
    evidence_date, confidence = _evidence_date(meta, path, warnings)
    artifact_id = new_id("artifact")
    policies = [p.strip() for p in meta.get("policies", "").split(",") if p.strip()]
    manifest = {
        "id": artifact_id,
        "owner": repo.owner,
        "type": artifact_type,
        "sensitivity": meta.get("sensitivity") or default_sensitivity(repo, artifact_type),
        "policies": policies,
        "publication_permission": _bool(meta.get("published"), default_published),
        "title": _title(meta, body, path),
        "source": {
            "system": meta.get("source", "file"),
            "native_id": meta.get("source_id", path.name),
            "locator": meta.get("url", str(path)),
        },
        "content_hash": content_hash(content),
        "content_path": f"artifacts/{artifact_id}.md",
        "evidence_date": evidence_date,
        "evidence_date_confidence": confidence,
        "captured_at": now_iso(),
        "previous_version": None,
        "locators": [
            {"locator": b.locator, "section": b.section, "paragraph": b.paragraph, "heading": b.heading} for b in blocks
        ],
    }
    if attribution:
        manifest["speaker_attribution"] = attribution
    if speakers:
        manifest["speakers"] = speakers
    batch = meta.get("batch", "").strip()
    if batch and BATCH_RE.match(batch):
        manifest["batch"] = batch
    elif batch:
        warnings.append(f"{path.name}: batch {batch!r} is not a lowercase name (letters, digits, hyphens); ignored")
    return manifest, content, warnings


def ingest_directory(
    repo: OwnerRepo, source_dir: Path, *, default_published: bool = False, actor: str | None = None
) -> IngestResult:
    actor = actor or repo.curator
    repo.ensure_layout()
    existing = list(repo.iter_artifacts())
    by_hash = {a["content_hash"]: a for a in existing}
    by_locator = {a["source"]["locator"]: a for a in existing}
    result = IngestResult(created=[], skipped=[], warnings=[])

    for path in sorted(source_dir.rglob("*.md")):
        manifest, content, warnings = build_artifact(repo, path, default_published=default_published)
        result.warnings.extend(warnings)
        if manifest["content_hash"] in by_hash:
            result.skipped.append((path, f"duplicate of {by_hash[manifest['content_hash']]['id']}"))
            continue
        prior = by_locator.get(manifest["source"]["locator"])
        if prior is not None:
            manifest["previous_version"] = prior["id"]
        repo.write_artifact(manifest, content)
        repo.record_event(
            "ingest",
            actor,
            artifact_id=manifest["id"],
            source=manifest["source"],
            content_hash=manifest["content_hash"],
        )
        by_hash[manifest["content_hash"]] = manifest
        by_locator[manifest["source"]["locator"]] = manifest
        result.created.append(manifest)
    return result
