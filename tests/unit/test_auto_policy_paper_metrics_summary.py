#!/usr/bin/env python3
"""Tests for the fail-closed paper-facing auto-policy metrics."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPOSITORY_ROOT / "scripts"
TESTS = REPOSITORY_ROOT / "tests/unit"
SUMMARIZER = SCRIPTS / "summarize_auto_policy_paper_metrics.py"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import summarize_auto_policy_confirmation as source_summary  # noqa: E402
import summarize_auto_policy_paper_metrics as paper_metrics  # noqa: E402
import test_auto_policy_confirmation_summary as fixture  # noqa: E402


def raw_sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def add_verified_source(summary: dict[str, Any]) -> dict[str, Any]:
    summary["source"] = {
        "records_sha256": raw_sha("records"),
        "manifest_sha256": raw_sha("manifest"),
        "manifest_records": 300,
        "config_sha256": raw_sha("config"),
        "platform_sha256": raw_sha("platform"),
        "runner_sha256": raw_sha("runner-binary"),
        "runner_source_sha256": raw_sha("runner-source"),
        "schedule_sha256": raw_sha("schedule"),
        "provenance_sha256": raw_sha("provenance"),
        "source_artifacts_verified": True,
        "calibration_artifact_inventory_sha256":
            source_summary._canonical_sha256([]),
        "auto_plan_selector_policy_digest":
            source_summary._auto_plan_selector_policy_digest(),
        "auto_plan_selector_source_sha256":
            raw_sha("apps/sparseq_run.cpp"),
    }
    return summary


def set_inclusive_runtime(record: dict[str, Any], runtime_ns: float) -> None:
    timed = record["timed"]
    timed["elapsed_ns_including_transformation_preprocessing"] = runtime_ns
    timed["elapsed_ns"] = runtime_ns - 5.0
    timed["transformation_preprocessing_elapsed_ns"] = 5.0


RecordMutator = Callable[
    [list[dict[str, Any]], dict[str, Any], dict[str, Any]],
    None,
]


def verified_v2_summary(
    mutator: RecordMutator | None = None,
) -> dict[str, Any]:
    records, manifest, config = fixture.campaign_v2()
    if mutator is not None:
        mutator(records, manifest, config)
        fixture.bind_manifest_record_seals(records, manifest, config)
    result = source_summary.summarize(
        records,
        manifest,
        config,
        artifact_backed=True,
        calibration_selector_plans=None,
    )
    return add_verified_source(result)


def r2_style_order_effect(
    records: list[dict[str, Any]],
    _manifest: dict[str, Any],
    _config: dict[str, Any],
) -> None:
    contexts = sorted(
        {
            (int(record["instance_seed"]), int(record["thermal_block"]))
            for record in records
            if record["family"] == "reversible"
        }
    )
    fixed_distribution = [80.0] * 3 + [100.0] * 19 + [120.0] * 3
    automatic_distribution = [120.0] * 3 + [100.0] * 19 + [80.0] * 3
    runtimes = {
        context: (
            fixed_distribution[index],
            automatic_distribution[index],
        )
        for index, context in enumerate(contexts)
    }
    for record in records:
        if record["family"] != "reversible":
            continue
        context = (
            int(record["instance_seed"]),
            int(record["thermal_block"]),
        )
        fixed_runtime, automatic_runtime = runtimes[context]
        runtime = {
            "auto": automatic_runtime,
            "certificate": fixed_runtime,
            "dense": 120.0,
        }[str(record["variant"])]
        set_inclusive_runtime(record, runtime)


def automatic_family_runtime(
    family: str,
    values: list[float],
) -> RecordMutator:
    def mutate(
        records: list[dict[str, Any]],
        _manifest: dict[str, Any],
        _config: dict[str, Any],
    ) -> None:
        automatic_records = sorted(
            (
                record
                for record in records
                if record["family"] == family
                and record["variant"] == "auto"
            ),
            key=lambda record: (
                int(record["instance_seed"]),
                int(record["thermal_block"]),
            ),
        )
        if len(automatic_records) != len(values):
            raise AssertionError("test runtime vector has the wrong length")
        for record, runtime in zip(automatic_records, values):
            set_inclusive_runtime(record, runtime)

    return mutate


class AutoPolicyPaperMetricsSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.base = verified_v2_summary()
        cls.r2_style = verified_v2_summary(r2_style_order_effect)

    def test_nonblocking_paired_failure_distribution_claim_passes(self) -> None:
        result = paper_metrics.summarize(
            self.r2_style,
            raw_sha("r2-style-summary"),
        )
        self.assertEqual(
            result["schema_name"],
            "jetson_auto_policy_paper_metrics_distribution_v1",
        )
        self.assertTrue(result["paper_claim_eligible"])
        self.assertEqual(result["reasons"], [])
        diagnostic = result["nonblocking_paired_regret_diagnostic"]
        self.assertFalse(diagnostic["affects_paper_claim_eligibility"])
        self.assertFalse(diagnostic["source_performance_gate_pass"])
        self.assertEqual(
            diagnostic["source_failed_families"],
            ["reversible"],
        )
        reversible = result["families"][0]
        self.assertEqual(reversible["name"], "Reversible")
        self.assertEqual(
            reversible["selected_fixed_child"]["backend"],
            "block_sparse_cuda",
        )
        self.assertEqual(
            reversible["paper_claim_gate"]["median_runtime_ratio"],
            1.0,
        )
        self.assertEqual(
            reversible["paper_claim_gate"]["p95_runtime_ratio"],
            1.0,
        )
        self.assertTrue(reversible["paper_claim_gate"]["pass"])
        self.assertGreater(
            diagnostic["families"][0]["p95_signed_regret"],
            0.10,
        )
        self.assertEqual(
            [family["name"] for family in result["families"]],
            ["Reversible", "Mixed", "QFT", "Random"],
        )

    def test_median_distribution_gate_failure_is_claim_blocking(self) -> None:
        summary = verified_v2_summary(
            automatic_family_runtime("hybrid", [106.0] * 25)
        )
        result = paper_metrics.summarize(
            summary,
            raw_sha("median-failure"),
        )
        mixed = result["families"][1]
        self.assertFalse(result["paper_claim_eligible"])
        self.assertFalse(mixed["paper_claim_gate"]["median_pass"])
        self.assertTrue(mixed["paper_claim_gate"]["p95_pass"])
        self.assertAlmostEqual(
            mixed["paper_claim_gate"]["median_runtime_ratio"],
            1.06,
        )
        self.assertTrue(
            any("Mixed" in reason and "median" in reason
                for reason in result["reasons"])
        )

    def test_p95_distribution_gate_failure_is_claim_blocking(self) -> None:
        summary = verified_v2_summary(
            automatic_family_runtime(
                "hybrid",
                [101.0] * 23 + [111.0] * 2,
            )
        )
        result = paper_metrics.summarize(
            summary,
            raw_sha("p95-failure"),
        )
        mixed = result["families"][1]
        self.assertFalse(result["paper_claim_eligible"])
        self.assertTrue(mixed["paper_claim_gate"]["median_pass"])
        self.assertFalse(mixed["paper_claim_gate"]["p95_pass"])
        self.assertAlmostEqual(
            mixed["paper_claim_gate"]["p95_runtime_ratio"],
            1.11,
        )
        self.assertTrue(
            any("Mixed" in reason and "P95" in reason
                for reason in result["reasons"])
        )

    def test_accuracy_source_and_selector_fail_closed(self) -> None:
        mutations = (
            (
                "accuracy",
                lambda value: value["correctness"].__setitem__(
                    "pass", False
                ),
            ),
            (
                "source",
                lambda value: value.__setitem__(
                    "source_artifacts_verified", False
                ),
            ),
            (
                "selector",
                lambda value: value["samples"][0]["auto_telemetry"][
                    "selector"
                ].__setitem__(
                    "runtime_gate_selector_evaluations", 1
                ),
            ),
        )
        for name, mutate in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(self.base)
                mutate(corrupted)
                with self.assertRaises(ValueError):
                    paper_metrics.summarize(
                        corrupted,
                        raw_sha(f"invalid-{name}"),
                    )

    def test_coverage_conversion_and_manifest_fail_closed(self) -> None:
        mutations = (
            lambda value: value.__setitem__("record_count", 299),
            lambda value: value.__setitem__(
                "manifest_claim_eligible", False
            ),
            lambda value: value["samples"][0]["auto_telemetry"].__setitem__(
                "conversion_attempts", 1
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                corrupted = copy.deepcopy(self.base)
                mutate(corrupted)
                with self.assertRaises(ValueError):
                    paper_metrics.summarize(
                        corrupted,
                        raw_sha(f"invalid-coverage-{index}"),
                    )

    def test_source_arithmetic_tampering_is_rejected(self) -> None:
        mutations = (
            lambda value: value["samples"][0]["runtime_ns"].__setitem__(
                "auto",
                float(value["samples"][0]["runtime_ns"]["auto"]) + 1.0,
            ),
            lambda value: value["families"][0]["absolute_runtime_ns"][
                "auto"
            ].__setitem__("median", 123.0),
            lambda value: value["headline_metrics"]["runtime_ms"].__setitem__(
                "automatic", 123.0
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                corrupted = copy.deepcopy(self.base)
                mutate(corrupted)
                with self.assertRaises(ValueError):
                    paper_metrics.summarize(
                        corrupted,
                        raw_sha(f"tampered-{index}"),
                    )

    def test_json_and_cli_are_deterministic_and_hash_bound(self) -> None:
        metrics_a = paper_metrics.summarize(
            self.r2_style,
            raw_sha("deterministic"),
        )
        metrics_b = paper_metrics.summarize(
            copy.deepcopy(self.r2_style),
            raw_sha("deterministic"),
        )
        self.assertEqual(
            paper_metrics.render(metrics_a),
            paper_metrics.render(metrics_b),
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary_path = root / "summary.json"
            output_a = root / "metrics-a.json"
            output_b = root / "metrics-b.json"
            summary_path.write_text(
                json.dumps(
                    self.r2_style,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            expected_sha = hashlib.sha256(
                summary_path.read_bytes()
            ).hexdigest()
            command = [
                sys.executable,
                str(SUMMARIZER),
                "--summary",
                str(summary_path),
                "--output",
            ]
            subprocess.run(
                [*command, str(output_a)],
                check=True,
                cwd=REPOSITORY_ROOT,
            )
            subprocess.run(
                [*command, str(output_b)],
                check=True,
                cwd=REPOSITORY_ROOT,
            )
            self.assertEqual(
                output_a.read_bytes(),
                output_b.read_bytes(),
            )
            decoded = json.loads(output_a.read_text(encoding="utf-8"))
            self.assertEqual(
                decoded["provenance"]["source_summary_sha256"],
                expected_sha,
            )
            self.assertFalse(list(root.glob(".metrics-a.json.*.tmp")))


if __name__ == "__main__":
    unittest.main()
