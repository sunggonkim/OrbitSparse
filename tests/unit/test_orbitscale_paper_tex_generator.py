#!/usr/bin/env python3
"""Tests for the sealed OrbitScale v2 paper macro generator."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import generate_orbitscale_paper_tex as generator  # noqa: E402


PROCESSED = (
    REPOSITORY_ROOT
    / "data/processed/orbitscale-v2/20260728-evidence-primary-v2"
)
RAW = (
    REPOSITORY_ROOT
    / "data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2"
)
SUMMARY = PROCESSED / "summary.json"
MANIFEST = PROCESSED / "manifest.json"
RAW_MANIFEST = RAW / "manifest.json"
RAW_INVENTORY = RAW / "raw-inventory.json"
CHECKED_IN = REPOSITORY_ROOT / "paper/generated/orbitscale-v2.tex"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OrbitScalePaperTexGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.evidence = generator.validate_and_load(
            SUMMARY,
            MANIFEST,
            RAW_MANIFEST,
            RAW_INVENTORY,
        )

    def test_checked_in_output_is_exactly_regenerable(self) -> None:
        rendered = generator.render(self.evidence)
        self.assertEqual(rendered, CHECKED_IN.read_text(encoding="utf-8"))
        self.assertIn(
            r"\newcommand{\OrbitScalePolicyRows}{3,624,264}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleFallbackCells}{360}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleFalsePositiveConversions}{0}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleCalibrationPassing}{24}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleNetworkScope}{not measured}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleRawArtifactCount}{462}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\OrbitScaleFallbackFootprintCoordinates}"
            r"{(1,1.01171875) (1,1.01562500) (2,1.01562500) "
            r"(3,1.01171875) (4,1.01171875)}",
            rendered,
        )

    def test_hadamard_footprint_groups_are_complete(self) -> None:
        footprints = self.evidence.raw_fallback.footprint_bytes[
            "hadamard-prefix"
        ]
        self.assertEqual(
            dict(footprints),
            {4_243_456: 72, 4_259_840: 18},
        )

    def test_processed_summary_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "summary.json"
            value = json.loads(SUMMARY.read_text(encoding="utf-8"))
            value["correctness"]["exactness_failures"] = 1
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "processed summary SHA-256 differs"
            ):
                generator.validate_and_load(
                    mutated,
                    MANIFEST,
                    RAW_MANIFEST,
                    RAW_INVENTORY,
                )

    def test_processed_manifest_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "manifest.json"
            value = json.loads(MANIFEST.read_text(encoding="utf-8"))
            value["network_time_scope"] = "measured"
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "processed manifest SHA-256 differs"
            ):
                generator.validate_and_load(
                    SUMMARY,
                    mutated,
                    RAW_MANIFEST,
                    RAW_INVENTORY,
                )

    def test_raw_manifest_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "manifest.json"
            value = json.loads(RAW_MANIFEST.read_text(encoding="utf-8"))
            value["execution"]["network_time_scope"] = "measured"
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "raw campaign manifest SHA-256 differs"
            ):
                generator.validate_and_load(
                    SUMMARY,
                    MANIFEST,
                    mutated,
                    RAW_INVENTORY,
                )

    def test_raw_inventory_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "raw-inventory.json"
            value = json.loads(RAW_INVENTORY.read_text(encoding="utf-8"))
            value["files"][0]["bytes"] += 1
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "raw inventory SHA-256 differs"
            ):
                generator.validate_and_load(
                    SUMMARY,
                    MANIFEST,
                    RAW_MANIFEST,
                    mutated,
                )

    def test_raw_semantic_artifact_content_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "raw/cells/cell-test/evidence.jsonl.gz"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"sealed semantic bytes")
            records = [
                {
                    "path": artifact.relative_to(root).as_posix(),
                    "bytes": artifact.stat().st_size,
                    "sha256": digest(artifact),
                }
            ]
            inventory = {
                "schema_version": 2,
                "experiment": "orbitscale-jetson-v2",
                "files": records,
                "inventory_digest": generator.canonical_digest(records),
            }
            with (
                mock.patch.object(
                    generator, "EXPECTED_RAW_ARTIFACT_COUNT", 1
                ),
                mock.patch.object(
                    generator,
                    "EXPECTED_RAW_INVENTORY_DIGEST",
                    inventory["inventory_digest"],
                ),
            ):
                generator.validate_inventory_files(root, inventory)
                artifact.write_bytes(b"drifted semantic bytes")
                with self.assertRaisesRegex(
                    ValueError, "content differs"
                ):
                    generator.validate_inventory_files(root, inventory)

    def test_phase_denominator_overclaim_is_rejected_semantically(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mutated = Path(temporary) / "summary.json"
            value = json.loads(SUMMARY.read_text(encoding="utf-8"))
            phase = next(
                row
                for row in value["family_summaries"]
                if row["workload"] == "phase-heavy"
            )
            ratio = phase["paired_cell_ratio_statistics"][
                "ratio_to_dense_static"
            ]
            ratio["defined_cell_count"] = 90
            ratio["undefined_cell_count"] = 0
            mutated.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(
                generator, "EXPECTED_SUMMARY_SHA256", digest(mutated)
            ):
                with self.assertRaisesRegex(
                    ValueError, "phase-heavy denominator coverage differs"
                ):
                    generator.validate_and_load(
                        mutated,
                        MANIFEST,
                        RAW_MANIFEST,
                        RAW_INVENTORY,
                    )


if __name__ == "__main__":
    unittest.main()
