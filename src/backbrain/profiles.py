"""Profiles: the closed list of entity kinds and relations for one domain.

The core defines the *shape* of an entity and an edge. A profile, a JSON file
in ``profiles/`` next to ``src/``, declares which kinds and relations exist
for one domain and which of them are active. An owner repository names its
profile in ``brain.json``. Nothing in the pipeline may invent a kind or a
relation: anything the profile does not declare as active is dropped at
proposal time and refused at commit time.

A kind may also list the artifact ``sources`` it may be proposed from
(``starter``, ``spec-sheet``, ``menu``, ...). A kind without ``sources`` may be
proposed from any source. Phase 1 seeds only ingredients, products and
producers from starters; drinks and specs come from the owner's own spec sheets
and menus (2026-10-08 amendment). An edge may be proposed from a source when
both of its endpoint kinds may.

A profile may carry ``seed_concepts``: generic domain vocabulary a new partition
starts with as curator-approved concepts (VC-10).

An owner repository may name several profiles (``"profile": ["beverage",
"people"]``, 2026-10-10 amendment). ``load_profiles`` composes them into one:
kinds and relations are the union, a name declared twice is an error, and every
record keeps the id of the profile that declares its kind or relation
(``profile_of``).

A profile holds generic vocabulary only, never an instance learned from an
owner's material.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .datadir import data_dir

PROFILES_DIR = data_dir("profiles", "_profiles")
NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Relation:
    name: str
    from_kinds: frozenset[str]
    to_kinds: frozenset[str]
    attrs: tuple[str, ...] = ()
    active: bool = False
    description: str = ""


@dataclass(frozen=True)
class Profile:
    id: str
    kinds: dict[str, dict[str, Any]] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)
    seed_concepts: tuple[dict[str, Any], ...] = ()
    # Which profile declares each kind and relation; empty for a single profile (it declares them all).
    declared_by: dict[str, str] = field(default_factory=dict)

    def profile_of(self, *, kind: str | None = None, rel: str | None = None) -> str:
        """The id of the profile that declares a kind or relation, for the ``profile`` field of a record."""
        name = f"kind:{kind}" if kind is not None else f"rel:{rel}"
        return self.declared_by.get(name, self.id)

    @property
    def active_kinds(self) -> frozenset[str]:
        return frozenset(k for k, spec in self.kinds.items() if spec.get("active"))

    @property
    def active_relations(self) -> dict[str, Relation]:
        """Active relations whose endpoint kinds are all active too."""
        live = self.active_kinds
        return {
            name: r
            for name, r in self.relations.items()
            if r.active and r.from_kinds <= live and r.to_kinds <= live and r.from_kinds and r.to_kinds
        }

    def allows_kind(self, kind: str, source: str | None = None) -> bool:
        """Active, and (when ``source`` is given) proposable from that artifact type."""
        if kind not in self.active_kinds:
            return False
        sources = self.kinds[kind].get("sources")
        return source is None or sources is None or source in sources

    def allows_edge(self, rel: str, from_kind: str, to_kind: str, source: str | None = None) -> bool:
        r = self.active_relations.get(rel)
        return (
            r is not None
            and from_kind in r.from_kinds
            and to_kind in r.to_kinds
            and self.allows_kind(from_kind, source)
            and self.allows_kind(to_kind, source)
        )

    def describe(self, source: str | None = None) -> str:
        """Active kinds and relations (those proposable from ``source``, if given) as Markdown, for prompts."""
        kinds = sorted(k for k in self.active_kinds if self.allows_kind(k, source))
        lines = ["Kinds:"]
        for k in kinds:
            lines.append(f"- `{k}`: {self.kinds[k].get('description', '')}".rstrip())
        lines.append("\nRelations:")
        for name, r in sorted(self.active_relations.items()):
            if source is not None and not (
                any(self.allows_kind(k, source) for k in r.from_kinds)
                and any(self.allows_kind(k, source) for k in r.to_kinds)
            ):
                continue
            lines.append(
                f"- `{name}`: {'|'.join(sorted(r.from_kinds))} → {'|'.join(sorted(r.to_kinds))}. {r.description}".rstrip()
            )
        return "\n".join(lines)


def parse_profile(data: dict[str, Any]) -> Profile:
    pid = data.get("id")
    if not isinstance(pid, str) or not NAME_RE.match(pid):
        raise ProfileError(f"profile id {pid!r} is not a slug")
    kinds = data.get("kinds")
    if not isinstance(kinds, dict) or not kinds:
        raise ProfileError(f"profile {pid} declares no kinds")
    relations: dict[str, Relation] = {}
    for name, spec in (data.get("relations") or {}).items():
        ends = (frozenset(spec.get("from") or []), frozenset(spec.get("to") or []))
        unknown = (ends[0] | ends[1]) - set(kinds)
        if unknown:
            raise ProfileError(f"profile {pid}: relation {name} names undeclared kinds {sorted(unknown)}")
        relations[name] = Relation(
            name=name,
            from_kinds=ends[0],
            to_kinds=ends[1],
            attrs=tuple(spec.get("attrs") or ()),
            active=bool(spec.get("active")),
            description=str(spec.get("description", "")),
        )
    seeds: list[dict[str, Any]] = []
    for seed in data.get("seed_concepts") or []:
        label = seed.get("label") if isinstance(seed, dict) else None
        if not isinstance(label, str) or not label.strip():
            raise ProfileError(f"profile {pid}: every seed concept needs a label")
        seeds.append(
            {
                "label": label.strip(),
                "aliases": [str(a) for a in seed.get("aliases") or []],
                "description": str(seed.get("description", "")),
            }
        )
    return Profile(
        id=pid, kinds={k: dict(v) for k, v in kinds.items()}, relations=relations, seed_concepts=tuple(seeds)
    )


def load_profile(name: str) -> Profile:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ProfileError(f"profile name {name!r} is not a slug")
    path = PROFILES_DIR / f"{name}.json"
    if not path.exists():
        raise ProfileError(f"unknown profile {name!r}: no {path.name} in {PROFILES_DIR}")
    profile = parse_profile(json.loads(path.read_text(encoding="utf-8")))
    if profile.id != name:
        raise ProfileError(f"{path.name} declares id {profile.id!r}")
    return profile


def compose(profiles: list[Profile]) -> Profile:
    """One profile from several: the union of their kinds and relations. A name declared twice is an error."""
    if not profiles:
        raise ProfileError("no profiles to compose")
    if len(profiles) == 1:
        return profiles[0]
    kinds: dict[str, dict[str, Any]] = {}
    relations: dict[str, Relation] = {}
    declared_by: dict[str, str] = {}
    seeds: list[dict[str, Any]] = []
    for prof in profiles:
        for k, spec in prof.kinds.items():
            if k in kinds:
                raise ProfileError(f"kind {k!r} is declared by both {declared_by['kind:' + k]} and {prof.id}")
            kinds[k] = spec
            declared_by[f"kind:{k}"] = prof.id
        for name, r in prof.relations.items():
            if name in relations:
                raise ProfileError(f"relation {name!r} is declared by both {declared_by['rel:' + name]} and {prof.id}")
            relations[name] = r
            declared_by[f"rel:{name}"] = prof.id
        seeds.extend(prof.seed_concepts)
    return Profile(
        id="+".join(p.id for p in profiles),
        kinds=kinds,
        relations=relations,
        seed_concepts=tuple(seeds),
        declared_by=declared_by,
    )


def load_profiles(names: str | list[str] | tuple[str, ...]) -> Profile:
    """The profile an owner repository names in ``brain.json``: one name, or several composed."""
    if isinstance(names, str):
        return load_profile(names)
    if not names or len(set(names)) != len(names):
        raise ProfileError(f"profile list {list(names)!r} must name each profile once")
    return compose([load_profile(n) for n in names])
