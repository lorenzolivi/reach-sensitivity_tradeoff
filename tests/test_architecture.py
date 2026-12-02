"""Structural enforcement of the two-process contract.

The repository separates a SIMULATION process (rstlib/experiments, dispatched
by run.py, writing artifacts under results/) from an ANALYSIS/PLOTTING process
(rstlib/analysis, dispatched by plot.py, reading only persisted artifacts).
rstlib/core is the shared leaf layer. These tests scan every import statement
(including function-local ones) so a violation fails CI instead of silently
eroding the contract:

  * core imports no other rstlib layer and never imports matplotlib or torch;
  * experiments never import matplotlib, rstlib.analysis, or quarantine
    (figures must be derivable from persisted artifacts alone);
  * analysis never imports rstlib.experiments, rstlib.quarantine, or torch
    (changing a figure must never require rerunning or loading an experiment);
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

RSTLIB = Path(__file__).resolve().parent.parent / "rstlib"
REPOSITORY_ROOT = RSTLIB.parent


def _package_name(path: Path) -> str:
    relative = path.resolve().relative_to(REPOSITORY_ROOT.resolve())
    parts = list(relative.with_suffix("").parts)
    parts.pop()
    return ".".join(parts)


def _imported_modules(path: Path, *, package: str | None = None) -> set[str]:
    """All absolute module names imported anywhere in the file."""
    tree = ast.parse(path.read_text(), filename=str(path))
    package_parts = (package or _package_name(path)).split(".")
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    modules.add(node.module)
                    modules.update(
                        f"{node.module}.{alias.name}" for alias in node.names
                    )
                continue
            retained = len(package_parts) - (node.level - 1)
            if retained < 0:
                modules.add("<invalid-relative-import>")
                continue
            parts = package_parts[:retained]
            if node.module:
                parts.extend(node.module.split("."))
                modules.add(".".join(parts))
            else:
                modules.update(
                    ".".join(parts + alias.name.split("."))
                    for alias in node.names
                )
    return modules


def _violations(package: str, forbidden_prefixes: tuple[str, ...]) -> list[str]:
    found = []
    for path in sorted((RSTLIB / package).rglob("*.py")):
        for module in sorted(_imported_modules(path)):
            if any(
                module == p or module.startswith(p + ".")
                for p in forbidden_prefixes
            ):
                relative = path.relative_to(RSTLIB)
                found.append(f"{relative} imports {module}")
    return found


class TwoProcessContractTests(unittest.TestCase):
    def test_standalone_diagnostics_are_explicitly_scoped(self) -> None:
        paths = (REPOSITORY_ROOT / "diagnostics").rglob("*.py")
        names = {p.relative_to(REPOSITORY_ROOT / "diagnostics").as_posix() for p in paths}
        self.assertEqual(names, {"__init__.py", "canonical_scaling_exchange.py",
                                 "retention_bridge.py", "retention_sources.py", "retention_analysis.py",
                                 "navigation_information_check.py", "navigation_spectral_ccdf.py",
                                 "mac_mps_check.py",
                                 "navigation_local_exchange.py", "navigation_local_exchange_report.py",
                                 "navigation_local_exchange_manuscript.py",
                                 "fisher_estimators.py", "rnn_decoupling.py"})

    def test_layout_exists(self) -> None:
        for sub in ("core", "experiments", "analysis"):
            self.assertTrue((RSTLIB / sub / "__init__.py").is_file(), sub)

    def test_core_is_a_leaf_layer(self) -> None:
        self.assertEqual(
            _violations(
                "core",
                (
                    "matplotlib",
                    "torch",
                    "rstlib.experiments",
                    "rstlib.analysis",
                    "rstlib.quarantine",
                ),
            ),
            [],
        )

    def test_simulation_process_never_renders(self) -> None:
        self.assertEqual(
            _violations(
                "experiments",
                ("matplotlib", "rstlib.analysis", "rstlib.quarantine"),
            ),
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

    def test_relative_imports_are_resolved_before_policy_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            probe = Path(temporary) / "probe.py"
            probe.write_text(
                "from ..experiments import rnn_navigation\n"
                "from .. import quarantine\n"
            )
            self.assertIn(
                "rstlib.experiments",
                _imported_modules(probe, package="rstlib.analysis"),
            )
            self.assertIn(
                "rstlib.quarantine",
                _imported_modules(probe, package="rstlib.analysis"),
            )

    def test_from_package_import_layer_is_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            probe = Path(temporary) / "probe.py"
            probe.write_text("from rstlib import experiments\n")
            self.assertIn(
                "rstlib.experiments",
                _imported_modules(probe, package="rstlib.analysis"),
            )

    def test_profiles_remain_dependency_light(self) -> None:
        modules = _imported_modules(RSTLIB / "profiles.py")
        forbidden = (
            "matplotlib", "torch", "rstlib.experiments",
            "rstlib.analysis", "rstlib.quarantine",
        )
        self.assertFalse(any(
            module == prefix or module.startswith(prefix + ".")
            for module in modules for prefix in forbidden
        ))

    def test_quarantine_has_no_dispatch_entry(self) -> None:
        from run import DISPATCH

        dispatched = [value for value in DISPATCH.values() if value is not None]
        self.assertFalse(any(".quarantine." in value for value in dispatched))

    def test_manuscript_figures_default_to_repository_latex_tree(self) -> None:
        from rstlib.analysis.manuscript_figures import DEFAULT_OUTDIR

        self.assertEqual(DEFAULT_OUTDIR, REPOSITORY_ROOT / "latex" / "figures")


if __name__ == "__main__":
    unittest.main()
