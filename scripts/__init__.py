"""Local CLI entrypoints for TransGuard experiments.

Tests import table-export helpers via the ``scripts`` package even though the
current implementations live under ``results``. Re-export them here to keep the
existing public import surface stable after the directory move.
"""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

if str(RESULTS) not in sys.path:
    sys.path.insert(0, str(RESULTS))

import export_table1_markdown as export_table1_markdown
import export_table2_markdown as export_table2_markdown


__all__ = [
    "export_table1_markdown",
    "export_table2_markdown",
]
