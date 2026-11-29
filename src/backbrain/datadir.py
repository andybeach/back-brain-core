"""Where the profiles and prompt templates are read from."""

from __future__ import annotations

from pathlib import Path


def data_dir(name: str, packaged: str) -> Path:
    """The repository's ``<name>/`` in a checkout, else the copy shipped in the installed package.

    ``profiles/`` and ``prompts/`` live at the repository root and ship as ``backbrain._profiles``
    and ``backbrain._prompts`` (pyproject.toml), so a ``pip install`` of the core finds them too.
    """
    here = Path(__file__).resolve()
    checkout = here.parents[2] / name
    return checkout if checkout.is_dir() else here.parent / packaged
