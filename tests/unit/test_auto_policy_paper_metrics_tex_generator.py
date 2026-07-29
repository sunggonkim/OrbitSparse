#!/usr/bin/env python3
"""Tests for the compact Accuracy/Runtime/Throughput TeX generator."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPOSITORY_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import generate_auto_policy_paper_metrics_tex as generator  # noqa: E402


def quantiles(p5: float, median: float, p95: float) -> dict[str, float]:
    return {"p5": p5, "median": median, "p95": p95}


def surface(
    runtime: tuple[float, float, float],
    throughput: tuple[float, float, float],
) -> dict[str, Any]:
    return {
        "runtime_ms": quantiles(*runtime),
        "throughput_million_gates_per_second": quantiles(*throughput),
    }


def family(
    public_name: str,
    source_name: str,
    *,
    sparse: bool,
) -> dict[str, Any]:
    automatic_runtime = (1.9, 2.0, 2.1) if sparse else (5.8, 6.0, 6.2)
    child_runtime = (1.9, 2.0, 2.1) if sparse else (5.8, 6.0, 6.2)
    dense_runtime = (6.7, 7.0, 7.2) if sparse else child_runtime
    automatic = surface(automatic_runtime, (0.09, 0.10, 0.11))
    selected = surface(child_runtime, (0.09, 0.10, 0.11))
    dense = surface(dense_runtime, (0.03, 0.04, 0.05))
    backend = "block_sparse_cuda" if sparse else "dense_cuquantum"
    variant = "certificate" if sparse else "dense"
    median_ratio = (
        automatic["runtime_ms"]["median"]
        / selected["runtime_ms"]["median"]
    )
    p95_ratio = (
        automatic["runtime_ms"]["p95"]
        / selected["runtime_ms"]["p95"]
    )
    return {
        "name": public_name,
        "source_family": source_name,
        "sample_count": 25,
        "selected_fixed_child": {
            "backend": backend,
            "source_variant": variant,
            "observed_backend_counts": {backend: 25},
            "consistent": True,
        },
        "automatic": automatic,
        "cuStateVec": dense,
        "selected_fixed_child_metrics": selected,
        "paper_claim_gate": {
            "median_runtime_ratio": median_ratio,
            "p95_runtime_ratio": p95_ratio,
            "median_pass": True,
            "p95_pass": True,
            "pass": True,
        },
    }


def fixture() -> dict[str, Any]:
    families = [
        family("Reversible", "reversible", sparse=True),
        family("Mixed", "hybrid", sparse=True),
        family("QFT", "qft", sparse=False),
        family("Random", "adverse", sparse=False),
    ]
    return {
        "schema_name": generator.SCHEMA_NAME,
        "schema_version": 1,
        "paper_claim_eligible": True,
        "reasons": [],
        "provenance": {
            "source_summary_sha256": hashlib.sha256(b"summary").hexdigest(),
            "source_summary_schema_name": "verified-upstream-v2",
            "source_summary_schema_version": 2,
        },
        "coverage": {
            "family_count": 4,
            "samples_per_family": 25,
            "pair_count": 100,
            "record_count": 300,
        },
        "accuracy": {
            "maximum_relative_l2_error": 1.8e-6,
            "relative_l2_error_limit": 1.0e-5,
            "structural_false_zero_events": 0,
            "correctness_replay_records": 300,
            "support_trace_replay_records": 300,
            "exact_support_digest_matches": 100,
            "pass": True,
        },
        "selector": {
            "conversion_attempts": 0,
            "representation_conversions": 0,
            "runtime_gate_selector_evaluations": 0,
            "selected_backend_counts": {
                "block_sparse_cuda": 50,
                "dense_cuquantum": 50,
            },
            "deterministic_child_consistency": True,
        },
        "paper_claim_gate": {
            "comparison":
                "automatic_to_selected_fixed_child_distribution_ratio",
            "median_runtime_ratio_limit": 1.05,
            "p95_runtime_ratio_limit": 1.10,
            "all_families_pass": True,
        },
        "families": families,
        "nonblocking_paired_regret_diagnostic": {
            "affects_paper_claim_eligibility": False,
            "source_performance_gate_pass": False,
            "source_failed_families": ["reversible"],
            "overall": {
                "median_signed_regret": 0.001,
                "p95_signed_regret": 0.19,
            },
            "families": [],
        },
    }


class PaperMetricsTexGeneratorTests(unittest.TestCase):
    def test_nonblocking_paired_diagnostic_does_not_block_paper(self) -> None:
        value = fixture()
        rendered = generator.render(value, hashlib.sha256(b"in").hexdigest())
        self.assertIn(r"\newcommand{\AutoPaperClaimEligible}{1}", rendered)
        self.assertIn(
            r"\newcommand{\AutoPaperReversibleAutomaticRuntimeMedianMs}{2.000000}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\AutoPaperRandomCuStateVecThroughputPninetyfiveKGatePerSecond}{50.000}",
            rendered,
        )
        self.assertNotIn("HOLD", rendered)
        self.assertNotIn("regret", rendered.lower())

    def test_rejects_accuracy_or_selector_failure(self) -> None:
        inaccurate = fixture()
        inaccurate["accuracy"]["maximum_relative_l2_error"] = 2.0e-5
        with self.assertRaisesRegex(ValueError, "accuracy gate"):
            generator.validate(inaccurate)

        converted = fixture()
        converted["selector"]["representation_conversions"] = 1
        with self.assertRaisesRegex(ValueError, "selector contract"):
            generator.validate(converted)

    def test_rejects_recomputed_median_or_p95_failure(self) -> None:
        median_failure = fixture()
        entry = median_failure["families"][0]
        entry["automatic"]["runtime_ms"]["median"] = 2.3
        entry["automatic"]["runtime_ms"]["p95"] = 2.3
        with self.assertRaisesRegex(
            ValueError, "median runtime ratio|gate booleans"
        ):
            generator.validate(median_failure)

        p95_failure = fixture()
        entry = p95_failure["families"][1]
        entry["automatic"]["runtime_ms"]["p95"] = 2.5
        with self.assertRaisesRegex(
            ValueError, "P95 runtime ratio|gate booleans"
        ):
            generator.validate(p95_failure)

    def test_rejects_ratio_tampering_and_family_reordering(self) -> None:
        tampered = fixture()
        tampered["families"][0]["paper_claim_gate"][
            "median_runtime_ratio"
        ] = 0.5
        with self.assertRaisesRegex(ValueError, "independently recomputed"):
            generator.validate(tampered)

        reordered = fixture()
        reordered["families"][0], reordered["families"][1] = (
            reordered["families"][1],
            reordered["families"][0],
        )
        with self.assertRaisesRegex(ValueError, "identity or coverage"):
            generator.validate(reordered)

    def test_rejects_ineligible_or_blocking_diagnostic(self) -> None:
        ineligible = fixture()
        ineligible["paper_claim_eligible"] = False
        ineligible["reasons"] = ["failed"]
        with self.assertRaisesRegex(ValueError, "eligibility differs"):
            generator.validate(ineligible)

        blocking = fixture()
        blocking["nonblocking_paired_regret_diagnostic"][
            "affects_paper_claim_eligibility"
        ] = True
        with self.assertRaisesRegex(ValueError, "must remain nonblocking"):
            generator.validate(blocking)

    def test_cli_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "metrics.json"
            first = root / "first.tex"
            second = root / "second.tex"
            source.write_text(
                json.dumps(fixture(), sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(SCRIPTS / "generate_auto_policy_paper_metrics_tex.py"),
                "--metrics",
                str(source),
                "--output",
            ]
            subprocess.run(command + [str(first)], check=True)
            subprocess.run(command + [str(second)], check=True)
            self.assertEqual(first.read_bytes(), second.read_bytes())


if __name__ == "__main__":
    unittest.main()
