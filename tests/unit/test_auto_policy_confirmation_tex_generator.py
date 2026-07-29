#!/usr/bin/env python3
"""Tests for the verified auto-policy TeX macro generator."""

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
TESTS = REPOSITORY_ROOT / "tests/unit"
GENERATOR = SCRIPTS / "generate_auto_policy_confirmation_tex.py"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import generate_auto_policy_confirmation_tex as generator  # noqa: E402
import summarize_auto_policy_confirmation as summary_module  # noqa: E402
import test_auto_policy_confirmation_summary as fixture  # noqa: E402


def raw_sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def add_cli_source(summary: dict[str, Any]) -> dict[str, Any]:
    v2 = summary.get("schema_name") == summary_module.SUMMARY_SCHEMA_NAME_V2
    source = {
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
        "calibration_artifact_inventory_sha256": (
            summary_module._canonical_sha256([])
            if v2
            else raw_sha("calibrations")
        ),
    }
    if v2:
        source.update(
            {
                "auto_plan_selector_policy_digest":
                    summary_module._auto_plan_selector_policy_digest(),
                "auto_plan_selector_source_sha256":
                    raw_sha("apps/sparseq_run.cpp"),
            }
        )
    summary["source"] = source
    return summary


def verified_summary(*, fail_qft: bool = False) -> dict[str, Any]:
    records, manifest, config = fixture.campaign()
    if fail_qft:
        for item in records:
            if (
                item["variant"] == "auto"
                and item["family"] == "qft"
                and item["instance_seed"] == 3079
                and item["thermal_block"] in {1, 2}
            ):
                item["timed"]["elapsed_ns"] = 96.0
    result = summary_module.summarize(
        records,
        manifest,
        config,
        artifact_backed=True,
        calibration_selector_plans=fixture.calibration_selector_plans(records),
    )
    return add_cli_source(result)


def verified_summary_v2() -> dict[str, Any]:
    records, manifest, config = fixture.campaign_v2()
    result = summary_module.summarize(
        records,
        manifest,
        config,
        artifact_backed=True,
        calibration_selector_plans=None,
    )
    return add_cli_source(result)


class AutoPolicyConfirmationTexGeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.positive = verified_summary()
        cls.positive_v2 = verified_summary_v2()

    def test_positive_cli_regeneration_is_deterministic_and_hash_bound(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary_path = root / "summary.json"
            output_a = root / "auto-a.tex"
            output_b = root / "auto-b.tex"
            summary_path.write_text(
                json.dumps(
                    self.positive,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )
            digest = hashlib.sha256(summary_path.read_bytes()).hexdigest()
            command = [
                sys.executable,
                str(GENERATOR),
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
            rendered = output_a.read_text(encoding="utf-8")
            self.assertEqual(rendered, output_b.read_text(encoding="utf-8"))
            self.assertIn(f"% Input summary SHA-256: {digest}", rendered)
            self.assertIn(
                rf"\newcommand{{\AutoPolicySummarySha}}{{{digest}}}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyPromotionDecision}{PROMOTE}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyOverallAutoRuntimeMs}{0.000082}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyOverallAutoThroughputMGatePerSecond}"
                r"{24.509804}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyOverallFasterForcedPathRuntimeMs}"
                r"{0.000080}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyOverallMedianRuntimeGapPercent}"
                r"{2.000}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\AutoPolicyQftSampleCount}{25}",
                rendered,
            )
            self.assertFalse(
                list(root.glob(".auto-a.tex.*.tmp")),
                "atomic writer left a temporary sibling",
            )

    def test_v2_dynamic_design_inclusive_runtime_and_simple_macros(
        self,
    ) -> None:
        checked = generator.validate_summary(self.positive_v2)
        self.assertEqual(checked["_validated_version"], 2)
        self.assertEqual(
            tuple(checked["_validated_contract"]["instance_seeds"]),
            (98317, 196613, 393241, 786433, 1572869),
        )
        self.assertNotEqual(
            tuple(checked["_validated_contract"]["instance_seeds"]),
            generator.EXPECTED_INSTANCE_SEEDS,
        )
        rendered = generator.render(
            self.positive_v2,
            raw_sha("v2-summary"),
        )
        expected_macros = (
            r"\newcommand{\AutoPolicySummarySchemaVersion}{2}",
            (
                r"\newcommand"
                r"{\AutoPolicyRuntimeIncludesTransformationPreprocessing}{1}"
            ),
            r"\newcommand{\AutoPolicyPairCount}{100}",
            r"\newcommand{\AutoPolicyRecordCount}{300}",
            r"\newcommand{\AutoPolicyInstanceCount}{5}",
            r"\newcommand{\AutoPolicyMeasurementBatchCount}{5}",
            (
                r"\newcommand{\AutoPolicyCalibrationArtifactInventoryCount}"
                r"{0}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallAutomaticRuntimeMs}"
                r"{0.000101}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallAutomaticThroughput"
                r"MGatePerSecond}{19.801980}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallCuStateVecRuntimeMs}"
                r"{0.000110}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallSelectedSparseBackendCount}"
                r"{50}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallSelectedDenseBackendCount}"
                r"{50}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallSelectedPlannedLayoutCount}"
                r"{50}"
            ),
            (
                r"\newcommand{\AutoPolicyOverallSelectedIdentityLayoutCount}"
                r"{50}"
            ),
            (
                r"\newcommand"
                r"{\AutoPolicyOverallRuntimeGateSelectorEvaluationCount}{0}"
            ),
            # Legacy compatibility remains available to existing paper code.
            r"\newcommand{\AutoPolicyHybridAutoRuntimeMs}{0.000101}",
            r"\newcommand{\AutoPolicyPromotionEligible}{1}",
        )
        for expected in expected_macros:
            self.assertIn(expected, rendered)

    def test_v2_rejects_schema_design_seal_selector_and_metric_tampering(
        self,
    ) -> None:
        mutations = (
            (
                "schema version",
                lambda value: value.__setitem__("schema_version", 1),
                "supported final auto-policy schema",
            ),
            (
                "exclusive timing source",
                lambda value: value["measurement_schema"].__setitem__(
                    "timing_source_field", "timed.elapsed_ns"
                ),
                "timing source",
            ),
            (
                "short held-out axis",
                lambda value: value["campaign_design"].__setitem__(
                    "instance_seeds", [1, 2, 3, 4]
                ),
                "exactly 5 unique",
            ),
            (
                "detached campaign count",
                lambda value: value["campaign_design"].__setitem__(
                    "record_count", 299
                ),
                "4x5x5",
            ),
            (
                "nonempty calibration source seal",
                lambda value: value["source"].__setitem__(
                    "calibration_artifact_inventory_sha256",
                    raw_sha("not-empty"),
                ),
                "sealed empty",
            ),
            (
                "selector policy digest",
                lambda value: value["source"].__setitem__(
                    "auto_plan_selector_policy_digest",
                    "sha256:" + raw_sha("other-policy"),
                ),
                "policy digest differs",
            ),
            (
                "aggregate backend count",
                lambda value: value["overall"]["auto_telemetry"][
                    "selector"
                ]["selected_backend_counts"].__setitem__(
                    "block_sparse_cuda", 49
                ),
                "counts differ from samples",
            ),
            (
                "sample backend layout",
                lambda value: value["samples"][0]["auto_telemetry"][
                    "selector"
                ].__setitem__("selected_wire_layout", "planned"),
                "strict-majority rule",
            ),
            (
                "detached headline runtime",
                lambda value: value["headline_metrics"]["runtime_ms"].__setitem__(
                    "automatic", 123.0
                ),
                "headline runtime automatic",
            ),
            (
                "nonfinite headline throughput",
                lambda value: value["headline_metrics"][
                    "throughput_million_gates_per_second"
                ].__setitem__("automatic", float("inf")),
                "non-finite",
            ),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(self.positive_v2)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    generator.validate_summary(corrupted)

    def test_rejects_schema_coverage_correctness_and_metric_tampering(
        self,
    ) -> None:
        mutations = (
            (
                "schema",
                lambda value: value.__setitem__("schema_name", "other"),
                "schema",
            ),
            (
                "source experiment",
                lambda value: value.__setitem__("source_experiment", "other"),
                "experiment",
            ),
            (
                "unverified source",
                lambda value: value.__setitem__(
                    "source_artifacts_verified", False
                ),
                "not independently verified",
            ),
            (
                "incomplete family coverage",
                lambda value: value["families"].pop(),
                "exactly four",
            ),
            (
                "missing correctness",
                lambda value: value.pop("correctness"),
                "correctness must be an object",
            ),
            (
                "nonfinite metric",
                lambda value: value["overall"]["absolute_runtime_ns"][
                    "auto"
                ].__setitem__("median", float("nan")),
                "non-finite",
            ),
            (
                "detached finite metric",
                lambda value: value["overall"]["absolute_runtime_ns"][
                    "auto"
                ].__setitem__("median", 123.0),
                "sample-derived",
            ),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(self.positive)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    generator.validate_summary(corrupted)

    def test_verified_negative_promotion_renders_hold_and_reason(self) -> None:
        negative = verified_summary(fail_qft=True)
        rendered = generator.render(negative, raw_sha("negative-summary"))
        self.assertIn(
            r"\newcommand{\AutoPolicyPromotionEligible}{0}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\AutoPolicyPromotionDecision}{HOLD}",
            rendered,
        )
        self.assertIn(
            r"\newcommand{\AutoPolicyQftPerformancePass}{0}",
            rendered,
        )
        self.assertIn(
            "family regret threshold failed: qft",
            rendered,
        )

    def test_rejects_exploratory_source_for_paper_output(self) -> None:
        exploratory = copy.deepcopy(self.positive)
        exploratory["source_qualification"] = "exploratory_only"
        exploratory["manifest_claim_eligible"] = False
        exploratory["promotion_eligible"] = False
        exploratory["promotion_reasons"] = [
            "source manifest is not claim eligible"
        ]
        with self.assertRaisesRegex(
            ValueError,
            "paper output requires a claim-eligible source",
        ):
            generator.validate_summary(exploratory)

    def test_invalid_cli_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary_path = root / "summary.json"
            output = root / "macros.tex"
            corrupted = copy.deepcopy(self.positive)
            corrupted["source_artifacts_verified"] = False
            summary_path.write_text(
                json.dumps(corrupted, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            output.write_text("sentinel\n", encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(GENERATOR),
                    "--summary",
                    str(summary_path),
                    "--output",
                    str(output),
                ],
                check=False,
                cwd=REPOSITORY_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(completed.returncode, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "sentinel\n")


if __name__ == "__main__":
    unittest.main()
