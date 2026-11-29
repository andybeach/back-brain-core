"""Prompt template loading. Templates live in ``prompts/`` next to ``src/`` (shipped as ``backbrain._prompts``)."""

from __future__ import annotations

from .datadir import data_dir
from .ids import content_hash

PROMPTS_DIR = data_dir("prompts", "_prompts")


def render(name: str, **values: str) -> str:
    text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def prompt_hash(name: str) -> str:
    """Hash of the template text, recorded on every claim so prompt changes are traceable."""
    return content_hash((PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8"))


def format_concepts(concepts: list[dict]) -> str:
    if not concepts:
        return "(no seed concepts yet)"
    lines = []
    for c in concepts:
        aliases = f" (aliases: {', '.join(c['aliases'])})" if c.get("aliases") else ""
        desc = f" — {c['description']}" if c.get("description") else ""
        lines.append(f"- `{c['id']}` {c['label']}{aliases}{desc}")
    return "\n".join(lines)
