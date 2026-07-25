#!/usr/bin/env python3
"""Regression tests for the seal-aware gate-algebra processed-data step."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "summarize_gate_algebra.py"
RUN = ROOT / "data/raw/jetson/gate-algebra/20260725T-fixed-prestate-v1"


class GateAlgebraSummaryTests(unittest.TestCase):
    def test_sealed_campaign_summarizes_and_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            copied_run = Path(temporary) / "run"
            shutil.copytree(RUN, copied_run)
            output = Path(temporary) / "summary.json"
            command = [sys.executable, str(SCRIPT), "--run-dir", str(copied_run),
                       "--output", str(output)]
            completed = subprocess.run(command, check=False, text=True,
                                       capture_output=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            summary = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(summary["qualification"], "exploratory_only")
            self.assertFalse(summary["promotion_eligible"])
            self.assertEqual(len(summary["groups"]), 27)
            self.assertGreater(len(summary["paired_speedups"]), 0)

            records = copied_run / "records.jsonl"
            records.write_text(records.read_text(encoding="utf-8") + "\n",
                               encoding="utf-8")
            rejected = subprocess.run(command, check=False, text=True,
                                      capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("seal verification failed", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
