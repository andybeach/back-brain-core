"""Owner repository layout and plain-file persistence.

An owner repository is a directory (normally its own git repo) with a
``brain.json`` at the root naming the owner. Everything the archive holds for
that owner lives under it as Markdown, JSON, and JSONL. ``index/`` is a
rebuildable projection and is never authoritative.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ids import new_id, now_iso

CONFIG_FILE = "brain.json"

# Artifact types that are reference material to build from, not the owner's own
# argument. They are classified, never mined for positions (see ``starters.py``).
STARTER_TYPES = frozenset({"starter"})

# Venue source types (2026-10-08 amendment, VC-2). They are records of what a venue
# serves, stocks or said, not essays. ``menu`` and ``spec-sheet`` propose drink and
# spec entities (``specs.py``) and are never mined for positions; ``inventory`` is
# ingested with its locators and otherwise left alone. An ``interview`` is mined for
# positions turn by turn, with code setting each claim's asserter from the turn's
# speaker (``turns.py``, 2026-10-21 amendment).
VENUE_TYPES = frozenset({"menu", "spec-sheet", "inventory", "interview"})
VENUE_DEFAULT_SENSITIVITY = "internal"  # house specs are not public unless the venue says so

# The curator when brain.json names none, with the other names the extractor may use for that curator.
DEFAULT_CURATOR = "andy"
DEFAULT_CURATOR_ALIASES = ("author", "andy beach", "the author")
SENSITIVITIES = ("public", "internal", "confidential", "privileged")
# brain.json ``curator.person``: the curator's own person entity (2026-10-10 people phase 2).
ENTITY_ID_RE = re.compile(r"^ent_[0-9a-f]{12}$")


def curator_display(curator_id: str, name: str | None = None) -> str:
    """The name prompts and output use for a curator: ``curator.name`` from brain.json, else the id made readable.

    ``andy`` reads as "Andy" and ``bar-lead`` as "Bar Lead". ``asserted_by`` and ``authorize()`` never use this.
    """
    if name and name.strip():
        return name.strip()
    words = [w for w in re.split(r"[-_\s]+", curator_id) if w]
    return " ".join(w[:1].upper() + w[1:] for w in words) or curator_id


# The display name when brain.json names no curator.
DEFAULT_CURATOR_NAME = curator_display(DEFAULT_CURATOR)


def is_starter(artifact: dict[str, Any]) -> bool:
    return artifact.get("type") in STARTER_TYPES


def is_venue_record(artifact: dict[str, Any]) -> bool:
    return artifact.get("type") in VENUE_TYPES


class OwnerRepoError(RuntimeError):
    pass


@dataclass(frozen=True)
class OwnerRepo:
    root: Path
    owner: str
    profile: str | tuple[str, ...] | None = None  # entity profile(s) named in brain.json; None means no entity layer
    curator: str = DEFAULT_CURATOR  # the partition's one curator (VC-1)
    curator_aliases: tuple[str, ...] = DEFAULT_CURATOR_ALIASES  # other names the extractor may use for the curator
    curator_label: str | None = None  # brain.json ``curator.name``; ``curator_name`` falls back to the id
    default_sensitivity: str | None = None  # for artifacts whose front matter names none (VC-2)
    # The curator's own person entity (brain.json ``curator.person``, set by ``brain bind-curator``). Display and
    # exports only: ``asserted_by`` and ``authorize()`` use the curator id, never this record.
    curator_person: str | None = None
    # brain.json ``admin.id`` (2026-11-25 amendment): may promote on the curator's behalf. None: no admin.
    admin: str | None = None

    @property
    def curator_name(self) -> str:
        """How prompts and output name the curator. Display only."""
        return curator_display(self.curator, self.curator_label)

    # --- layout -----------------------------------------------------------
    @property
    def source_dir(self) -> Path:
        return self.root / "source"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def claims_path(self) -> Path:
        return self.root / "staging" / "claims.jsonl"

    @property
    def proposed_concepts_path(self) -> Path:
        return self.root / "staging" / "concepts-proposed.jsonl"

    @property
    def clusters_path(self) -> Path:
        return self.root / "staging" / "clusters.jsonl"

    @property
    def starters_path(self) -> Path:
        return self.root / "staging" / "starters.jsonl"

    @property
    def proposed_entities_path(self) -> Path:
        return self.root / "staging" / "entities-proposed.jsonl"

    @property
    def entity_decisions_path(self) -> Path:
        return self.root / "staging" / "entity-decisions.jsonl"

    @property
    def entities_path(self) -> Path:
        return self.root / "entities" / "entities.jsonl"

    @property
    def edges_path(self) -> Path:
        return self.root / "entities" / "edges.jsonl"

    @property
    def entity_resolutions_path(self) -> Path:
        return self.root / "entities" / "resolutions.jsonl"

    @property
    def entity_queue_path(self) -> Path:
        return self.root / "entities" / "queue.json"

    @property
    def concepts_path(self) -> Path:
        return self.root / "concepts" / "concepts.jsonl"

    @property
    def nominations_path(self) -> Path:
        return self.root / "nominations" / "nominations.md"

    @property
    def queue_path(self) -> Path:
        return self.root / "nominations" / "queue.json"

    @property
    def recommendations_path(self) -> Path:
        return self.root / "nominations" / "recommendations.json"

    @property
    def applied_decisions_path(self) -> Path:
        return self.root / "nominations" / "applied-decisions.jsonl"

    @property
    def resolutions_path(self) -> Path:
        return self.root / "nominations" / "resolutions.jsonl"

    @property
    def canon_positions_path(self) -> Path:
        return self.root / "canon" / "positions.jsonl"

    @property
    def recipe_edits_path(self) -> Path:
        return self.root / "canon" / "recipe-edits.jsonl"

    @property
    def relations_path(self) -> Path:
        return self.root / "canon" / "relations.jsonl"

    @property
    def conflicts_path(self) -> Path:
        return self.root / "nominations" / "conflicts.md"

    @property
    def conflict_queue_path(self) -> Path:
        return self.root / "staging" / "conflicts-queue.jsonl"

    @property
    def patterns_proposed_path(self) -> Path:
        return self.root / "staging" / "patterns-proposed.jsonl"

    @property
    def patterns_path(self) -> Path:
        return self.root / "nominations" / "patterns.md"

    @property
    def events_path(self) -> Path:
        return self.root / "events" / "events.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "index"

    def ensure_layout(self) -> None:
        for d in (
            self.source_dir,
            self.artifacts_dir,
            self.claims_path.parent,
            self.concepts_path.parent,
            self.nominations_path.parent,
            self.canon_positions_path.parent,
            self.events_path.parent,
            self.index_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        ignore = self.index_dir / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# rebuildable projection; never authoritative\n*\n!.gitignore\n", encoding="utf-8")

    # --- artifacts --------------------------------------------------------
    def artifact_manifest_path(self, artifact_id: str) -> Path:
        return self.artifacts_dir / f"{artifact_id}.json"

    def artifact_content_path(self, artifact_id: str) -> Path:
        return self.artifacts_dir / f"{artifact_id}.md"

    def write_artifact(self, manifest: dict[str, Any], content: str) -> None:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.artifact_manifest_path(manifest["id"]), manifest)
        self.artifact_content_path(manifest["id"]).write_text(content, encoding="utf-8")

    def iter_artifacts(self) -> Iterator[dict[str, Any]]:
        if not self.artifacts_dir.exists():
            return
        for path in sorted(self.artifacts_dir.glob("*.json")):
            yield read_json(path)

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        path = self.artifact_manifest_path(artifact_id)
        return read_json(path) if path.exists() else None

    def read_artifact_content(self, artifact_id: str) -> str:
        return self.artifact_content_path(artifact_id).read_text(encoding="utf-8")

    # --- jsonl collections ------------------------------------------------
    def concepts(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.concepts_path))

    def claims(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.claims_path))

    def canon_positions(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.canon_positions_path))

    def relations(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.relations_path))

    def resolutions(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.resolutions_path))

    def proposed_concepts(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.proposed_concepts_path))

    def clusters(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.clusters_path))

    def starters(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.starters_path))

    # --- events -----------------------------------------------------------
    def record_event(self, event_type: str, actor: str, **payload: Any) -> dict[str, Any]:
        event = {
            "id": new_id("event"),
            "owner": self.owner,
            "event_type": event_type,
            "actor": actor,
            "at": now_iso(),
            **payload,
        }
        append_jsonl(self.events_path, [event])
        return event


def open_repo(path: str | Path) -> OwnerRepo:
    root = Path(path).resolve()
    config = root / CONFIG_FILE
    if not config.exists():
        raise OwnerRepoError(
            f"{root} is not an owner repository: missing {CONFIG_FILE}. "
            'Create it by hand with {"owner": "<owner-id>"}.'
        )
    data = read_json(config)
    owner = data.get("owner")
    if not owner or not isinstance(owner, str):
        raise OwnerRepoError(f"{config} must name exactly one owner")
    profile = data.get("profile")
    if isinstance(profile, list) and profile and all(isinstance(p, str) and p for p in profile):
        profile = tuple(profile)
    elif profile is not None and (not isinstance(profile, str) or not profile):
        raise OwnerRepoError(
            f'{config}: profile must be a profile name such as "beverage", or a list such as ["beverage", "people"]'
        )
    sensitivity = data.get("default_sensitivity")
    if sensitivity is not None and sensitivity not in SENSITIVITIES:
        raise OwnerRepoError(f"{config}: default_sensitivity must be one of {', '.join(SENSITIVITIES)}")
    curator, aliases, person, label = _curator(data.get("curator"), config)
    admin = _admin(data.get("admin"), config)
    return OwnerRepo(
        root=root,
        owner=owner,
        profile=profile,
        curator=curator,
        curator_aliases=aliases,
        curator_label=label,
        default_sensitivity=sensitivity,
        curator_person=person,
        admin=admin,
    )


def _admin(raw: Any, config: Path) -> str | None:
    """``{"id": "..."}``, or nothing for no admin."""
    if raw is None:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"].strip():
        raise OwnerRepoError(f'{config}: admin must be {{"id": "<admin-id>"}}')
    return raw["id"].strip()


def _curator(raw: Any, config: Path) -> tuple[str, tuple[str, ...], str | None, str | None]:
    """``{"id": "...", "name": "...", "aliases": [...], "person": "ent_..."}``, or nothing for the default curator.

    One curator per partition. Only the shape of ``person`` is checked here; ``brain bind-curator``
    checks that it names an accepted person entity, and exports resolve it again on every read.
    """
    if raw is None:
        return DEFAULT_CURATOR, DEFAULT_CURATOR_ALIASES, None, None
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not raw["id"].strip():
        raise OwnerRepoError(f'{config}: curator must be {{"id": "<curator-id>", "aliases": [...]}}')
    aliases = raw.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
        raise OwnerRepoError(f"{config}: curator.aliases must be a list of names")
    person = raw.get("person")
    if person is not None and not (isinstance(person, str) and ENTITY_ID_RE.match(person)):
        raise OwnerRepoError(f"{config}: curator.person must be an entity id such as ent_0123456789ab")
    name = raw.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise OwnerRepoError(f"{config}: curator.name must be the curator's display name")
    return raw["id"].strip(), tuple(a.strip() for a in aliases if a.strip()), person, name.strip() if name else None


def init_repo(
    path: str | Path,
    owner: str,
    profile: str | list[str] | None = None,
    *,
    curator: dict[str, Any] | None = None,
    default_sensitivity: str | None = None,
) -> OwnerRepo:
    """Create an owner repository. Used by tests and documented for hand setup."""
    root = Path(path).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"owner": owner}
    if profile:
        config["profile"] = list(profile) if isinstance(profile, (list, tuple)) else profile
    if curator is not None:
        config["curator"] = curator
    if default_sensitivity is not None:
        config["default_sensitivity"] = default_sensitivity
    write_json(root / CONFIG_FILE, config)
    repo = open_repo(root)
    repo.ensure_layout()
    return repo


# --- plain file helpers ---------------------------------------------------


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
