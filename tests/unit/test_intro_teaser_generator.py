#!/usr/bin/env python3
"""Hash-binding tests for the measured Introduction teaser."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import generate_intro_teaser_tex as generator  # noqa: E402


SUMMARY = (
    REPOSITORY_ROOT
    / "data/processed/jetson/"
    "fidelity_frontier_20260726T_controller_mass256_v2_static_preflight_"
    "exploratory.json"
)
RAW_DIR = (
    REPOSITORY_ROOT
    / "data/raw/jetson/fidelity-frontier/"
    "20260726T-controller-mass256-v2-static-preflight-exploratory"
)
CHECKED_IN = REPOSITORY_ROOT / "paper/generated/crossover-current.tex"


class IntroTeaserGeneratorTest(unittest.TestCase):
    def test_checked_in_output_is_exactly_regenerable(self) -> None:
        summary = generator.validate_and_load(SUMMARY, RAW_DIR)
        rendered = generator.render(summary)
        self.assertEqual(rendered, CHECKED_IN.read_text(encoding="utf-8"))
        self.assertIn(
            r"\newcommand{\TeaserExactAffinePersistent}{190.34}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\TeaserAffineFourNinesSpeedup}{3.701109}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\TeaserAffineNinetyDeleted}{0}",
            rendered,
        )

    def test_processed_summary_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "summary.json"
            value = json.loads(SUMMARY.read_text(encoding="utf-8"))
            value["groups"][0]["vendor_speedup_geomean"] = 123.0
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "processed current summary SHA-256 differs"
            ):
                generator.validate_and_load(mutated, RAW_DIR)

    def test_raw_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            shadow = Path(temporary) / "raw"
            for source in RAW_DIR.rglob("*"):
                relative = source.relative_to(RAW_DIR)
                target = shadow / relative
                if source.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif source.name == "raw-hash-manifest.json":
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(source, target)

            # A symlink shadow initially resolves to the exact sealed bytes.
            generator.validate_and_load(SUMMARY, shadow)
            target = shadow / "effective-config.json"
            target.unlink()
            shutil.copy2(RAW_DIR / "effective-config.json", target)
            with target.open("ab") as output:
                output.write(b" ")
            with self.assertRaisesRegex(ValueError, "raw hash mismatch"):
                generator.validate_and_load(SUMMARY, shadow)


if __name__ == "__main__":
    unittest.main()
