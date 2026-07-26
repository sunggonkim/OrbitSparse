#!/usr/bin/env python3
"""Tests for the hash-bound C8 paper macro generator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import generate_c8_exact_tex as generator  # noqa: E402


SUMMARY = (
    REPOSITORY_ROOT
    / "data/processed/jetson/"
    "diagonal_support_ab_20260726_3ee7720_c8_v4_production.json"
)
MANIFEST = (
    REPOSITORY_ROOT
    / "data/raw/jetson/diagonal-support-ab/"
    "20260726-3ee7720-c8-v4-production/manifest.json"
)
CHECKED_IN = REPOSITORY_ROOT / "paper/generated/c8-exact.tex"


class C8ExactTexGeneratorTest(unittest.TestCase):
    def test_checked_in_output_is_exactly_regenerable(self) -> None:
        summary = generator.validate_and_load(SUMMARY, MANIFEST)
        rendered = generator.render(summary)
        self.assertEqual(rendered, CHECKED_IN.read_text(encoding="utf-8"))
        self.assertIn(
            r"\newcommand{\CExactOneSixtyFourthSpeedup}{4.220808}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\CExactPlannerPolicy}{planner-off}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\CExactFullPeakReduction}{-100.3060}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\CExactFalseZeros}{0}",
            rendered,
        )

    def test_processed_summary_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "summary.json"
            value = json.loads(SUMMARY.read_text(encoding="utf-8"))
            value["densities"][0]["dense_on_over_sparse_on"][
                "geometric_mean"
            ] = 123.0
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "C8 processed summary SHA-256 differs"
            ):
                generator.validate_and_load(mutated, MANIFEST)


if __name__ == "__main__":
    unittest.main()
