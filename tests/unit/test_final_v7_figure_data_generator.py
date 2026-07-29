#!/usr/bin/env python3
"""Checks for the final-v7 reader-facing figure data generator."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = (
    ROOT
    / "data/processed/jetson/auto_policy_confirmation_20260729_final_v7_r2.json"
)
GENERATOR = ROOT / "scripts/generate_final_v7_figure_data.py"


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary_directory:
        output = Path(temporary_directory) / "figure-data.tex"
        subprocess.run(
            [
                "python3",
                str(GENERATOR),
                "--summary",
                str(SUMMARY),
                "--output",
                str(output),
            ],
            check=True,
        )
        rendered = output.read_text(encoding="utf-8")

    expected = {
        r"\FinalVSevenReversibleSparseRuntimeMedianMs": "2.472936",
        r"\FinalVSevenMixedSparseRuntimeMedianMs": "6.613927",
        r"\FinalVSevenQFTSparseRuntimeMedianMs": "13.923388",
        r"\FinalVSevenRandomSparseRuntimeMedianMs": "152.086886",
        r"\FinalVSevenReversibleGateMixMeanPercent": "100.00",
        r"\FinalVSevenMixedGateMixMeanPercent": "94.81",
        r"\FinalVSevenQFTGateMixMeanPercent": "9.33",
        r"\FinalVSevenRandomGateMixMeanPercent": "1.76",
        r"\FinalVSevenReversibleSelectedPath": "Sparse path",
        r"\FinalVSevenRandomSelectedPath": "cuStateVec",
    }
    for macro, value in expected.items():
        needle = rf"\newcommand{{{macro}}}{{{value}}}"
        if needle not in rendered:
            raise AssertionError(f"missing generated value: {needle}")

    source = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if len(source["samples"]) != 100:
        raise AssertionError("final-v7 comparison sample count changed")

    print("final-v7 figure data generator checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
