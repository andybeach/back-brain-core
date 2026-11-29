"""The curator's display name: prompts and output name the partition's own curator, never a fixed person.

``asserted_by`` and ``authorize()`` use the curator id; the display name is for prose only.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from backbrain.connect import Candidate, format_candidates, render_output
from backbrain.prompts import PROMPTS_DIR, render
from backbrain.store import DEFAULT_CURATOR, DEFAULT_CURATOR_NAME, curator_display, init_repo

SRC = Path(__file__).parent.parent / "src" / "backbrain"
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def test_display_name_falls_back_to_a_readable_id():
    assert curator_display("andy") == "Andy"
    assert curator_display("bar-lead") == "Bar Lead"
    assert curator_display("bar-lead", "Sam Rivera") == "Sam Rivera"
    assert DEFAULT_CURATOR_NAME == curator_display(DEFAULT_CURATOR)


def test_brain_json_curator_name(tmp_path):
    named = init_repo(tmp_path / "named", "example-venue", curator={"id": "bar-lead", "name": "Sam Rivera"})
    assert named.curator == "bar-lead"
    assert named.curator_name == "Sam Rivera"
    unnamed = init_repo(tmp_path / "unnamed", "example-venue", curator={"id": "bar-lead"})
    assert unnamed.curator_name == "Bar Lead"
    default = init_repo(tmp_path / "default", "test-owner")
    assert default.curator_name == DEFAULT_CURATOR_NAME


def test_no_template_names_a_fixed_person():
    for path in sorted(PROMPTS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\b(Andy|he|his|him)\b", text), path.name


def test_every_render_call_supplies_exactly_the_template_placeholders():
    """A placeholder nobody fills would reach the model as literal braces."""
    seen: set[str] = set()
    for source in sorted(SRC.glob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "render"):
                continue
            if not (node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                continue
            name = node.args[0].value
            seen.add(name)
            wanted = set(PLACEHOLDER.findall((PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")))
            given = {kw.arg for kw in node.keywords}
            assert given == wanted, (
                f"{source.name}: render({name!r}) gives {sorted(given)}, template wants {sorted(wanted)}"
            )
    assert seen == {p.stem for p in PROMPTS_DIR.glob("*.md")}


def test_a_rendered_prompt_names_this_partitions_curator():
    text = render("canon_conflicts", owner="example-venue", curator_name="Sam Rivera", pairs="(pairs)")
    assert "Sam Rivera changed their mind" in text
    assert "{{" not in text


def test_connect_lineage_names_the_curator():
    cand = Candidate("canon", "art_000000000001", "§1¶1", "Old view.", "Title", "2026-01-01", 1.0)
    cand.revised = "New view. (canon_000000000002, valid_from 2026-05-01)"
    assert "later_revision: Sam Rivera later revised this" in format_candidates([cand], "Sam Rivera")
    judgment = {
        "verdict": "connected",
        "connections": [
            {
                "artifact_id": cand.artifact_id,
                "locator": cand.locator,
                "prior_statement": "Old view.",
                "delta": "Changed.",
                "confidence": "high",
            }
        ],
    }
    assert "Sam Rivera later revised this" in render_output(judgment, [cand], "Sam Rivera")
    assert f"{DEFAULT_CURATOR_NAME} later revised this" in render_output(judgment, [cand])
