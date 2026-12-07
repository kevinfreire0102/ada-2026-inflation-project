"""Shared paths and settings used by all notebooks.

Code drafted with Claude (Anthropic) and reviewed by the author.
"""
from pathlib import Path


def project_root() -> Path:
    """Return the repository root, whether run from code/ or from the root."""
    cwd = Path.cwd()
    return cwd.parent if cwd.name == "code" else cwd


ROOT = project_root()
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# Sample period (data vintage retrieved on 7 December 2026)
START = "2005-01-01"
END = "2026-10-31"

RANDOM_STATE = 42