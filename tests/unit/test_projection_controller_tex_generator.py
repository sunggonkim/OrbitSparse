#!/usr/bin/env python3
"""Mutation tests for the projection-controller TeX generator."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_projection_controller_tex.py"
SUMMARY = (
    ROOT
    / "data"
    / "processed"
    / "jetson"
    / "projection_controller_ab_20260726T_static_preflight_v2_exploratory.json"
)

SPEC = importlib.util.spec_from_file_location("projection_controller_tex", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GENERATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GENERATOR)


class ProjectionControllerTexGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    def test_canonical_cli_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.tex"
            second = Path(directory) / "second.tex"
            for output in (first, second):
                subprocess.run(
                    [
                        "python3",
                        str(SCRIPT),
                        "--summary",
                        str(SUMMARY),
                        "--output",
                        str(output),
                    ],
                    check=True,
                    cwd=ROOT,
                )
            self.assertEqual(first.read_bytes(), second.read_bytes())
            text = first.read_text(encoding="utf-8")
            self.assertIn(r"\newcommand{\ControllerFavorableSpeedup}{1.688798}", text)
            self.assertIn(r"\newcommand{\ControllerRandomSpeedup}{0.979995}", text)
            self.assertIn(r"\newcommand{\ControllerRoiAdmissions}{48}", text)

    def test_rejects_counter_imbalance(self) -> None:
        changed = copy.deepcopy(self.summary)
        changed["campaign_counter_totals"]["mass_epoch_scoped_v2"]["combined"][
            "roi_vetoes"
        ] += 1
        with self.assertRaisesRegex(ValueError, "does not balance evaluations"):
            GENERATOR.render(changed)

    def test_rejects_non_same_binary_primary(self) -> None:
        changed = copy.deepcopy(self.summary)
        changed["comparison_registry"]["comparisons"][
            GENERATOR.PRIMARY_COMPARISON
        ]["same_binary"] = False
        with self.assertRaisesRegex(ValueError, "not same-binary"):
            GENERATOR.render(changed)

    def test_rejects_promotion_reason_change(self) -> None:
        changed = copy.deepcopy(self.summary)
        changed["promotion_gates"]["hold_reasons"] = ["different"]
        with self.assertRaisesRegex(ValueError, "hold reason differs"):
            GENERATOR.render(changed)

    def test_rejects_missing_fidelity_cell(self) -> None:
        changed = copy.deepcopy(self.summary)
        changed["cells"] = [
            cell
            for cell in changed["cells"]
            if not (
                cell["workload"] == "random"
                and cell["variant"] == "f90_sparse"
            )
        ]
        with self.assertRaisesRegex(ValueError, "fidelity crossing differs"):
            GENERATOR.render(changed)


if __name__ == "__main__":
    unittest.main()
