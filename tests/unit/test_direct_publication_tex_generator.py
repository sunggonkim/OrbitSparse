#!/usr/bin/env python3
"""Mutation tests for the paper's direct-publication evidence generator."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import generate_direct_publication_tex as generator  # noqa: E402


SUMMARY = (
    ROOT
    / "data/processed/jetson/"
    "direct_publication_ab_20260726T_same_binary_v1_exploratory.json"
)
RAW_DIR = (
    ROOT
    / "data/raw/jetson/direct-publication-ab/"
    "20260726T-same-binary-v1-exploratory"
)
CONFIG = (
    ROOT
    / "configs/experiments/jetson-direct-publication-ab.json"
)
PROFILE_SUMMARY = (
    ROOT
    / "data/processed/jetson/"
    "direct_publication_profile_pair_20260726T_v1_exploratory.json"
)
PROFILE_OFF = (
    ROOT
    / "data/raw/jetson/profiles/"
    "20260726T-direct-publication-off-v1/manifest.json"
)
PROFILE_ON = (
    ROOT
    / "data/raw/jetson/profiles/"
    "20260726T-direct-publication-on-v1/manifest.json"
)
CHECKED_IN = ROOT / "paper/generated/direct-publication.tex"


def validate(
    *,
    summary: Path = SUMMARY,
    raw_dir: Path = RAW_DIR,
    profile_summary: Path = PROFILE_SUMMARY,
    profile_off: Path = PROFILE_OFF,
    profile_on: Path = PROFILE_ON,
) -> tuple[dict, dict]:
    return generator.validate_and_load(
        summary,
        raw_dir,
        CONFIG,
        profile_summary,
        profile_off,
        profile_on,
    )


class DirectPublicationTexGeneratorTest(unittest.TestCase):
    def test_checked_in_output_is_exactly_regenerable(self) -> None:
        summary, profile = validate()
        rendered = generator.render(summary, profile)
        self.assertEqual(rendered, CHECKED_IN.read_text(encoding="utf-8"))
        self.assertIn(
            r"\newcommand{\DirectPublicationOneSixtyFourthPairedMedian}{1.160}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\DirectPublicationFullPairedMedian}{0.970}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\DirectPublicationKernelReductionPercent}{19.03}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\DirectPublicationCudaApiIncreasePercent}{5.46}",
            rendered,
        )

    def test_processed_summary_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "summary.json"
            value = json.loads(SUMMARY.read_text(encoding="utf-8"))
            value["densities"]["0.015625"]["paired_ratio_median"] = 99.0
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "processed direct-publication summary SHA-256 differs",
            ):
                validate(summary=mutated)

    def test_raw_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            shadow = Path(temporary) / "raw"
            shadow.mkdir()
            for source in RAW_DIR.iterdir():
                target = shadow / source.name
                if source.name == "raw-hash-manifest.json":
                    shutil.copy2(source, target)
                else:
                    os.symlink(source, target)

            validate(raw_dir=shadow)
            target = shadow / "measure-00-on.jsonl"
            target.unlink()
            shutil.copy2(RAW_DIR / target.name, target)
            with target.open("ab") as output:
                output.write(b" ")
            with self.assertRaisesRegex(
                ValueError, "raw hash manifest differs"
            ):
                validate(raw_dir=shadow)

    def test_profile_summary_and_manifest_mutations_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile_summary = root / "profile.json"
            value = json.loads(PROFILE_SUMMARY.read_text(encoding="utf-8"))
            value["kernel_metrics"]["total_ns"][
                "off_minus_on_fraction_of_off"
            ] = 0.99
            profile_summary.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError,
                "processed direct-publication profile SHA-256 differs",
            ):
                validate(profile_summary=profile_summary)

            profile_off = root / "off-manifest.json"
            shutil.copy2(PROFILE_OFF, profile_off)
            with profile_off.open("ab") as output:
                output.write(b" ")
            with self.assertRaisesRegex(
                ValueError,
                "direct-publication profile manifest SHA-256 differs",
            ):
                validate(profile_off=profile_off)


if __name__ == "__main__":
    unittest.main()
