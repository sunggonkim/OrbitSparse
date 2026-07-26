#!/usr/bin/env python3
"""Focused fail-closed tests for schema-v4 fidelity paper generation."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))
sys.path.insert(0, str(REPOSITORY_ROOT))

import generate_fidelity_frontier_tex as generator  # noqa: E402
import run_fidelity_frontier as runner  # noqa: E402
import summarize_fidelity_frontier as processor  # noqa: E402
from tests.unit import test_fidelity_frontier_summary_v3 as fixture_module  # noqa: E402


CONFIG = (
    REPOSITORY_ROOT
    / "configs"
    / "experiments"
    / "jetson-fidelity-frontier-q22-heavy-tail.json"
)
PRODUCTION_SEEDS = [41, 73, 107, 149, 193]
PRODUCTION_BLOCKS = [0, 1, 2, 3, 4]


def q8_summary(root: Path) -> dict[str, Any]:
    fixture = fixture_module.FidelityFrontierSummaryV4Test(
        methodName="test_q8_effective_workload_and_qualification_are_preserved"
    )
    fixture._write_q8_fixture(root)
    inventory = runner.read_json(root / "raw-hash-manifest.json")
    verified = {
        "status": "PASS",
        "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
        "campaign_status": "complete",
        "raw_inventory_files": len(inventory["files"]),
        "raw_inventory_aggregate_sha256": inventory["aggregate_sha256"],
        "timed_records": 6,
        "correctness_records": 6,
        "hardware_qualification": "PASS",
        "source_clean": False,
        "paper_promotion_eligible": False,
    }
    with mock.patch.object(
        processor.runner,
        "verify_sealed_campaign",
        return_value=verified,
    ):
        summary = processor.summarize(
            root,
            CONFIG,
            allow_legacy_unsealed=False,
        )
    summary["promotion_decision"]["checks"] = {
        "correctness_replay_complete": True,
        "hardware_qualification_pass": True,
        "no_failed_cells": True,
        "production_mode": False,
        "source_clean": False,
        "timed_complete": True,
    }
    return summary


def set_distribution_samples(
    distribution: dict[str, Any], samples: int
) -> None:
    distribution["samples"] = samples


def assert_unique_commands(
    case: unittest.TestCase, rendered: str
) -> None:
    commands = [
        line.split("}{", 1)[0]
        for line in rendered.splitlines()
        if line.startswith(r"\newcommand{")
    ]
    case.assertEqual(len(commands), len(set(commands)))


def production_group(
    source: dict[str, Any],
    workload: str,
) -> dict[str, Any]:
    group = copy.deepcopy(source)
    group["workload"] = workload
    group["timed_observations"] = 2_500
    group["independent_accuracy_replays"] = 5
    group["target_compliance"]["replays"] = 5
    for distribution in group["timed_metrics"].values():
        set_distribution_samples(distribution, 2_500)
    for field in (
        "speedup_vs_dense_cuquantum",
        "peak_memory_reduction_vs_dense",
        "persistent_memory_reduction_vs_dense",
    ):
        set_distribution_samples(group[field], 2_500)
    for field in (
        "achieved_squared_fidelity",
        "relative_l2",
        "norm_drift",
        "computational_basis_probability_total_variation_distance",
        "max_single_qubit_z_expectation_error",
        "hamming_weight_expectation_error",
    ):
        set_distribution_samples(group[field], 5)
    memory = group["backend_owned_requested_capacity_bytes"]
    set_distribution_samples(memory["current"], 2_500)
    set_distribution_samples(memory["peak"], 2_500)
    cell_template = copy.deepcopy(group["per_seed_thermal_block"][0])
    group["per_seed_thermal_block"] = []
    for seed in PRODUCTION_SEEDS:
        for block in PRODUCTION_BLOCKS:
            cell = copy.deepcopy(cell_template)
            cell["instance_seed"] = seed
            cell["thermal_block"] = block
            cell["timed_repetitions"] = 100
            group["per_seed_thermal_block"].append(cell)
    for field in (
        "speedup_crossed_bootstrap",
        "peak_memory_crossed_bootstrap",
        "persistent_memory_crossed_bootstrap",
    ):
        group[field]["instance_seeds"] = PRODUCTION_SEEDS
        group[field]["thermal_blocks"] = PRODUCTION_BLOCKS
    return group


def as_production(
    smoke: dict[str, Any], *, natural: bool
) -> dict[str, Any]:
    result = copy.deepcopy(smoke)
    result["production"] = True
    result["instance_seeds"] = PRODUCTION_SEEDS
    result["thermal_blocks"] = PRODUCTION_BLOCKS
    result["warmup_iterations"] = 10
    result["measured_repetitions"] = 100
    if natural:
        workloads = [
            {
                "id": "fixed_hamming",
                "builtin": "fixed-hamming",
                "workload_origin": "natural_quantum_kernel",
                "sparsity_regime": "favorable_structured",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 128,
                "active_qubits": 0,
                "epochs": 0,
            },
            {
                "id": "qaoa_ring",
                "builtin": "qaoa-ring",
                "workload_origin": "natural_quantum_algorithm",
                "sparsity_regime": "transitional_mixed_to_dense",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 2,
                "active_qubits": 0,
                "epochs": 0,
            },
            {
                "id": "qft",
                "builtin": "qft-seeded",
                "workload_origin": "natural_quantum_algorithm",
                "sparsity_regime": "adverse_dense",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 0,
                "active_qubits": 0,
                "epochs": 0,
            },
        ]
        workload_ids = [str(workload["id"]) for workload in workloads]
        source_by_variant = {
            str(group["variant"]): group for group in smoke["groups"]
        }
        result["groups"] = [
            production_group(source_by_variant[variant], workload)
            for workload in workload_ids
            for variant in runner.VARIANT_CONTRACT
        ]
    else:
        workloads = [
            {
                **copy.deepcopy(smoke["effective_workloads"][0]),
                "qubits": 22,
                "depth": 192,
                "active_qubits": 14,
                "epochs": 0,
            }
        ]
        result["groups"] = [
            production_group(group, "heavy_tail_monomial")
            for group in smoke["groups"]
        ]
    result["effective_workloads"] = workloads
    workload_count = len(workloads)
    result["paired_cells"] = 2_500 * workload_count
    result["timed_records"] = 15_000 * workload_count
    result["correctness_records"] = 30 * workload_count
    result["sealed_run_verification"].update(
        {
            "timed_records": result["timed_records"],
            "correctness_records": result["correctness_records"],
            "source_clean": True,
            "paper_promotion_eligible": True,
        }
    )
    result["source_cleanliness"].update(
        {
            "status": "PASS",
            "clean": True,
            "git_dirty": False,
            "reasons": [],
        }
    )
    result["promotion_reasons"] = []
    result["promotion_decision"].update(
        {
            "paper_promotion_eligible": True,
            "reasons": [],
            "checks": {
                "correctness_replay_complete": True,
                "hardware_qualification_pass": True,
                "no_failed_cells": True,
                "production_mode": True,
                "source_clean": True,
                "timed_complete": True,
            },
        }
    )
    result["paper_promotion_eligible"] = True
    result["budgeted_witness_totals"].update(
        {
            "timed_records": 10_000 * workload_count,
            "correctness_records": 20 * workload_count,
            "records": 10_020 * workload_count,
        }
    )
    return result


class FidelityFrontierTexV4Test(unittest.TestCase):
    def test_verifier_is_first_and_summary_is_recomputed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            root = Path(temp)
            summary = q8_summary(root)
            events: list[str] = []

            def verify(path: Path) -> dict[str, Any]:
                self.assertEqual(path, root.resolve())
                events.append("verify")
                return summary["sealed_run_verification"]

            def recompute(path: Path) -> dict[str, Any]:
                self.assertEqual(events, ["verify"])
                self.assertEqual(path, root.resolve())
                events.append("recompute")
                return copy.deepcopy(summary)

            with (
                mock.patch.object(
                    generator.summarizer.runner,
                    "verify_sealed_campaign",
                    side_effect=verify,
                ),
                mock.patch.object(
                    generator,
                    "_recompute_strict_v4_summary",
                    side_effect=recompute,
                ),
            ):
                raw_hash = generator.validate_evidence(summary, root)
            self.assertEqual(events, ["verify", "recompute"])
            self.assertEqual(
                raw_hash["aggregate_sha256"],
                summary["raw_hash_aggregate_sha256"],
            )

    def test_processed_mutation_is_rejected_after_verifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            root = Path(temp)
            summary = q8_summary(root)
            mutated = copy.deepcopy(summary)
            mutated["groups"][0]["vendor_speedup_geomean"] = 123.0
            with (
                mock.patch.object(
                    generator.summarizer.runner,
                    "verify_sealed_campaign",
                    return_value=summary["sealed_run_verification"],
                ),
                mock.patch.object(
                    generator,
                    "_recompute_strict_v4_summary",
                    return_value=summary,
                ),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "does not reproduce from sealed evidence",
                ):
                    generator.validate_evidence(mutated, root)

    def test_q8_requires_explicit_exploratory_namespace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            summary = q8_summary(Path(temp))
            for renderer in (
                generator.render,
                generator.render_summary_table,
                generator.render_tier_matrix_artifact,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "headline output requires paper_promotion_eligible=true",
                ):
                    renderer(summary)
            macros = generator.render(
                summary, allow_exploratory_v3=True
            )
            assert_unique_commands(self, macros)
            table = generator.render_summary_table(
                summary, allow_exploratory_v3=True
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailExploratoryTimedRecords",
                macros,
            )
            self.assertNotIn(r"\FidelitySmoke", macros)
            self.assertIn("not a paper result", table)
            self.assertIn(
                r"\label{tab:fidelity-c9-heavy-tail-exploratory}",
                table,
            )

    def test_schema_v3_summary_is_not_reinterpreted_as_legacy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v4-") as temp:
            summary = q8_summary(Path(temp))
            summary["schema_version"] = 3
            summary["record_type"] = "sparseq_fidelity_frontier_summary_v3"
            summary["summary_policy"] = (
                "sparseq-fidelity-frontier-summary-v3"
            )
            for renderer in (
                generator.render,
                generator.render_summary_table,
                generator.render_tier_matrix_artifact,
            ):
                with self.subTest(renderer=renderer.__name__):
                    with self.assertRaisesRegex(
                        ValueError,
                        "schema-v1 legacy or sealed schema-v4",
                    ):
                        renderer(summary)

    def test_timing_authority_and_finalization_mutations_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v4-") as temp:
            root = Path(temp)
            summary = q8_summary(root)
            changed = copy.deepcopy(summary)
            changed["timing_charge_authority"][
                "primary_charged_time_excludes"
            ] = []
            with self.assertRaisesRegex(
                ValueError, "charged-time authority"
            ):
                generator.render(
                    changed, allow_exploratory_v3=True
                )

            records = runner.read_json(root / "records.json")
            budgeted = next(
                item
                for item in records["timed"]
                if item["variant"] == "f99_sparse"
            )
            budgeted["metrics"]["finalization_actions"] = 0
            with self.assertRaisesRegex(
                ValueError, "execution policy seal differs"
            ):
                generator._validate_record_envelope(
                    records,
                    timed_count=6,
                    correctness_count=6,
                    campaign_policy_digest=records[
                        "campaign_policy_digest"
                    ],
                )

    def test_dirty_smoke_cannot_be_relabelled_promoted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            summary = q8_summary(Path(temp))
            summary["production"] = True
            summary["paper_promotion_eligible"] = True
            summary["promotion_reasons"] = []
            summary["promotion_decision"]["paper_promotion_eligible"] = True
            summary["promotion_decision"]["reasons"] = []
            summary["promotion_decision"]["checks"] = {
                key: True
                for key in summary["promotion_decision"]["checks"]
            }
            with self.assertRaisesRegex(
                ValueError,
                "paper-promoted schema-v4 evidence is not fully qualified",
            ):
                generator.render(summary)

    def test_promoted_heavy_tail_uses_collision_free_headline_namespace(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            summary = as_production(q8_summary(Path(temp)), natural=False)
            macros = generator.render(summary)
            assert_unique_commands(self, macros)
            table = generator.render_summary_table(summary)
            self.assertIn(
                r"\newcommand{\FidelityCNineHeavyTailTimedRecords}{15000}",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailExactPNinetyNineNineMilliseconds",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailFourNinesSpeedupCILow",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailNinetyFinalDensityPercent",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailVendorDenseMaximumBornTV",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailExactMaximumZExpectationError",
                macros,
            )
            self.assertIn(
                r"\FidelityCNineHeavyTailFourNinesMaximumHammingWeightError",
                macros,
            )
            self.assertNotIn(r"\FidelitySmoke", macros)
            self.assertIn(
                r"\label{tab:fidelity-c9-heavy-tail}",
                table,
            )
            self.assertIn("P50/P99/P99.9", table)
            self.assertIn("paper-promotion eligible", table)

    def test_promoted_natural_suite_keeps_three_workloads_and_counts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            summary = as_production(q8_summary(Path(temp)), natural=True)
            macros = generator.render(summary)
            assert_unique_commands(self, macros)
            table = generator.render_summary_table(summary)
            artifact = generator.render_tier_matrix_artifact(summary)
            self.assertIn(
                r"\newcommand{\FidelityCNineNaturalTimedRecords}{45000}",
                macros,
            )
            for suffix in ("FixedHamming", "Qaoa", "Qft"):
                self.assertIn(
                    rf"\FidelityCNineNatural{suffix}ExactSpeedup",
                    macros,
                )
                self.assertIn(
                    rf"\FidelityCNineNatural{suffix}NinetyFiveMinimumFidelity",
                    macros,
                )
                self.assertIn(
                    rf"\FidelityCNineNatural{suffix}NinetyFiveMaximumBornTV",
                    macros,
                )
            self.assertIn(
                r"\label{tab:fidelity-c9-natural}",
                table,
            )
            self.assertIn("Fixed-Ham.", table)
            self.assertIn("QAOA ring", table)
            self.assertIn("QFT", artifact)
            self.assertIn(r"Max. TV/\(Z\)/HW", artifact)
            self.assertIn(
                "maximum Born-TV/\\(Z\\)-expectation/Hamming-weight",
                artifact,
            )
            self.assertNotIn(r"\FidelitySmoke", macros)

    def test_production_cardinality_mutation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-c9-tex-v3-") as temp:
            summary = as_production(q8_summary(Path(temp)), natural=True)
            summary["timed_records"] -= 1
            with self.assertRaisesRegex(
                ValueError,
                "cardinality differs from the crossed axes",
            ):
                generator.render(summary)


if __name__ == "__main__":
    unittest.main()
