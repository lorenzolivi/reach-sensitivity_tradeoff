"""Structural enforcement of the two-process contract.

The repository separates a SIMULATION process (rstlib/experiments, dispatched
by run.py, writing artifacts under results/) from an ANALYSIS/PLOTTING process
(rstlib/analysis, dispatched by plot.py, reading only persisted artifacts).
rstlib/core is the shared leaf layer. These tests scan every import statement
(including function-local ones) so a violation fails CI instead of silently
eroding the contract:

  * core imports no other rstlib layer and never imports matplotlib;
  * experiments never import matplotlib or rstlib.analysis (figures must be
    derivable from persisted artifacts alone);
  * analysis never imports rstlib.experiments, rstlib.quarantine, or torch
    (changing a figure must never require rerunning or loading an experiment);
  * quarantine never imports matplotlib or rstlib.analysis.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

RSTLIB = Path(__file__).resolve().parent.parent / "rstlib"


def _imported_modules(path: Path) -> set[str]:
    """All dotted module names imported anywhere in the file."""
    tree = ast.parse(path.read_text(), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules.add(node.module)
    return modules


def _violations(package: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    found = []
    for path in sorted((RSTLIB / package).glob("*.py")):
        for module in sorted(_imported_modules(path)):
            if any(
                module == p or module.startswith(p + ".")
                for p in forbidden_prefixes
            ):
                found.append(f"{package}/{path.name} imports {module}")
    return found


class TwoProcessContractTests(unittest.TestCase):
    def test_layout_exists(self) -> None:
        for sub in ("core", "experiments", "analysis", "quarantine"):
            self.assertTrue((RSTLIB / sub / "__init__.py").is_file(), sub)

    def test_core_is_a_leaf_layer(self) -> None:
        self.assertEqual(
            _violations(
                "core",
                (
                    "matplotlib",
                    "rstlib.experiments",
                    "rstlib.analysis",
                    "rstlib.quarantine",
                ),
            ),
            [],
        )

    def test_simulation_process_never_renders(self) -> None:
        self.assertEqual(
            _violations("experiments", ("matplotlib", "rstlib.analysis")),
            [],
        )

    def test_analysis_process_reads_artifacts_only(self) -> None:
        self.assertEqual(
            _violations(
                "analysis",
                ("rstlib.experiments", "rstlib.quarantine", "torch"),
            ),
            [],
        )

    def test_quarantine_stays_quarantined(self) -> None:
        self.assertEqual(
            _violations("quarantine", ("matplotlib", "rstlib.analysis")),
            [],
        )


if __name__ == "__main__":
    unittest.main()
