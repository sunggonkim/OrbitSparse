#!/usr/bin/env python3
"""Regression tests for the C5 reordering paper-macro generator."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPOSITORY_ROOT / "scripts/generate_c5_reordering_tex.py"
RAW_DIRECTORY = (
    REPOSITORY_ROOT
    / "data/raw/jetson/c5-reordering/20260726T-exploratory-smoke-v1"
)


class C5ReorderingTexGeneratorTest(unittest.TestCase):
    def test_generator_binds_summary_and_keeps_exploratory_scope(self) -> None:
        summary = RAW_DIRECTORY / "summary.json"
        manifest = RAW_DIRECTORY / "manifest.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "c5-reordering.tex"
            arguments = [
                sys.executable,
                str(GENERATOR),
                "--summary",
                str(summary),
                "--manifest",
                str(manifest),
                "--output",
                str(output),
            ]
            completed = subprocess.run(
                arguments, check=False, capture_output=True, text=True
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            generated = output.read_text(encoding="utf-8")
            self.assertIn(
                "\\newcommand{\\CfivePhaseRfourExecution}{1.171633}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\CfivePhaseRfourCharged}{0.743711}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\CfiveNumberRoneCharged}{1.060787}",
                generated,
            )

            tampered_manifest = Path(directory) / "tampered-manifest.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["summary_sha256"] = "0" * 64
            tampered_manifest.write_text(json.dumps(payload), encoding="utf-8")
            rejected = subprocess.run(
                [
                    *arguments[:5],
                    str(tampered_manifest),
                    *arguments[6:],
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("not bound", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
