"""Every JSON schema handed to ``LLM.complete_json`` must be accepted by structured outputs.

The API rejects a subset of JSON Schema validation keywords (numeric bounds, string
lengths and patterns, ``format``, array bounds). A rejected schema fails the whole
call with a 400, which ``brain extract`` silently absorbs by falling back to
lexical clustering. This test discovers every ``complete_json(... schema=NAME)``
call site in the package and walks the referenced schema so a new bound cannot
regress the model path unnoticed.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest

from backbrain.nominations import _salience

SRC = Path(__file__).resolve().parents[1] / "src" / "backbrain"

UNSUPPORTED = frozenset({"minimum", "maximum", "minLength", "maxLength", "pattern", "format", "minItems", "maxItems"})


def _schema_refs() -> list[tuple[str, str]]:
    """(module, attribute) for the ``schema=`` argument of every ``complete_json`` call."""
    refs: list[tuple[str, str]] = []
    for path in sorted(SRC.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "complete_json"):
                continue
            for kw in node.keywords:
                if kw.arg == "schema":
                    assert isinstance(kw.value, ast.Name), (
                        f"{path.name}: pass a module-level schema constant to complete_json, "
                        f"not an inline expression, so it can be checked here"
                    )
                    refs.append((f"backbrain.{path.stem}", kw.value.id))
    return refs


def _walk(node: Any, trail: str) -> list[str]:
    hits: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{trail}.{key}"
            if key in UNSUPPORTED:
                hits.append(here)
            hits.extend(_walk(value, here))
    elif isinstance(node, list):
        for i, value in enumerate(node):
            hits.extend(_walk(value, f"{trail}[{i}]"))
    return hits


def test_every_complete_json_schema_is_discovered():
    refs = _schema_refs()
    # Guard the discovery itself: every known call site must be present.
    assert {("backbrain.extract", "EXTRACTION_SCHEMA"), ("backbrain.connect", "CONNECT_SCHEMA")} <= set(refs)
    assert ("backbrain.nominations", "RECONCILE_SCHEMA") in refs
    assert {("backbrain.starters", "CLASSIFY_SCHEMA"), ("backbrain.starters", "STARTER_SCHEMA")} <= set(refs)
    assert ("backbrain.entities", "PROPOSE_SCHEMA") in refs
    assert ("backbrain.conflicts", "CONFLICTS_SCHEMA") in refs
    assert {("backbrain.specs", "SPECS_SCHEMA"), ("backbrain.patterns", "PATTERNS_SCHEMA")} <= set(refs)


@pytest.mark.parametrize("module_name,attr", _schema_refs())
def test_schema_uses_only_supported_keywords(module_name: str, attr: str):
    schema = getattr(importlib.import_module(module_name), attr)
    assert isinstance(schema, dict)
    offenders = _walk(schema, attr)
    assert not offenders, f"structured outputs rejects these keywords: {offenders}"


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.9, 0.9),
        (0, 0.0),
        (1, 1.0),
        (1.7, 1.0),
        (-0.3, 0.0),
        (None, 0.5),
        ("high", 0.5),
        ("0.9", 0.5),
        (True, 0.5),
        ([0.9], 0.5),
        (float("nan"), 0.5),
        (float("inf"), 1.0),
    ],
)
def test_model_salience_is_coerced_and_clamped(value, expected):
    assert _salience(value) == expected
