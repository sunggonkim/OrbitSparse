#!/usr/bin/env python3
"""Focused tests for the sealed fidelity-frontier schema-v4 processor."""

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

import run_fidelity_frontier as runner  # noqa: E402
import summarize_fidelity_frontier as processor  # noqa: E402
from tests.unit.test_fidelity_frontier import fake_execution  # noqa: E402


CURRENT_POLICY_SCOPE = runner.CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2


def _adapt_c9_record(
    record: dict[str, Any], *, correctness: bool
) -> dict[str, Any]:
    if correctness:
        record["verification_backend"] = "cpu_reference"
    policy = record.get("approximation_policy_config")
    if isinstance(policy, dict):
        policy.update(
            {
                "budgeted_projection_mode": "mass_epoch_scoped",
                "minimum_avoided_block_gate_uses": 256,
                "projection_opportunities": [],
            }
        )
        record["approximation_policy_digest_scope"] = (
            CURRENT_POLICY_SCOPE
        )
    return record


class FidelityFrontierSummaryV4Test(unittest.TestCase):
    config_path = (
        REPOSITORY_ROOT
        / "configs"
        / "experiments"
        / "jetson-fidelity-frontier-q22-heavy-tail.json"
    )
    natural_config_path = (
        REPOSITORY_ROOT
        / "configs"
        / "experiments"
        / "jetson-fidelity-frontier-natural.json"
    )

    def _write_smoke_fixture(
        self, root: Path, config_path: Path
    ) -> None:
        config = runner.load_config(config_path)
        policy_digest = runner.campaign_policy_digest(
            config, production=False
        )
        workloads_list = runner.effective_workloads(
            config, production=False
        )
        workloads = {
            str(item["id"]): item for item in workloads_list
        }
        variants = {
            str(item["id"]): item for item in config["variants"]
        }
        schedule = runner.build_schedule(config, production=False)
        replay_schedule = runner.build_correctness_schedule(
            config, production=False
        )
        timed: list[dict[str, Any]] = []
        for task in schedule:
            if task["phase"] != "measured":
                continue
            variant = variants[str(task["variant"])]
            record = _adapt_c9_record(
                fake_execution(
                    config,
                    workloads[str(task["workload"])],
                    variant,
                    task,
                    role=runner.TIMED_ROLE,
                    elapsed_ns=(
                        100.0
                        if task["variant"] == "vendor_dense"
                        else 50.0
                    ),
                    peak_bytes=1024,
                    persistent_bytes=768,
                ),
                correctness=False,
            )
            metrics = runner.validate_execution_record(
                record,
                config,
                workloads[str(task["workload"])],
                variant,
                task,
                role=runner.TIMED_ROLE,
            )
            timed.append(
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": policy_digest,
                    **task,
                    "role": runner.TIMED_ROLE,
                    "record": record,
                    "metrics": metrics,
                    "invocation": {},
                }
            )
        correctness: list[dict[str, Any]] = []
        for task in replay_schedule:
            variant = variants[str(task["variant"])]
            record = _adapt_c9_record(
                fake_execution(
                    config,
                    workloads[str(task["workload"])],
                    variant,
                    task,
                    role=runner.CORRECTNESS_ROLE,
                    elapsed_ns=100.0,
                    peak_bytes=1024,
                    persistent_bytes=768,
                ),
                correctness=True,
            )
            metrics = runner.validate_execution_record(
                record,
                config,
                workloads[str(task["workload"])],
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            correctness.append(
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": policy_digest,
                    **task,
                    "role": runner.CORRECTNESS_ROLE,
                    "record": record,
                    "metrics": metrics,
                    "invocation": {},
                }
            )
        runner.atomic_write_jsonl(root / "schedule.jsonl", schedule)
        runner.atomic_write_jsonl(
            root / "correctness-schedule.jsonl", replay_schedule
        )
        axes = runner.effective_axes(config, production=False)
        runner.atomic_write_json(
            root / "effective-config.json",
            {
                "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                "experiment": config["experiment"],
                "source_config_sha256": runner.sha256(config_path),
                "campaign_policy_history":
                    runner.CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "production": False,
                **axes,
                "effective_workloads": workloads_list,
                "timed_schedule_records": len(schedule),
                "correctness_schedule_records":
                    len(replay_schedule),
            },
        )
        runner.atomic_write_json(
            root / "records.json",
            {
                "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                "campaign_policy_history":
                    runner.CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "timed": timed,
                "correctness_replay": correctness,
            },
        )
        for name in (
            "warmup-checkpoint.json",
            "timed-checkpoint.json",
            "correctness-checkpoint.json",
        ):
            runner.atomic_write_json(root / name, {})
        hardware = {
            "status": "PASS",
            "qualification": "claim_qualified",
            "reasons": [],
        }
        source = {
            "status": "FAIL",
            "clean": False,
            "reasons": ["source_worktree_dirty_or_unknown"],
        }
        promotion = {
            "paper_promotion_eligible": False,
            "reasons": ["production_mode", "source_clean"],
        }
        runner.atomic_write_json(
            root / "thermal" / "qualification.json", hardware
        )
        runner.atomic_write_json(root / "source-cleanliness.json", source)
        runner.atomic_write_json(root / "promotion-decision.json", promotion)
        artifact = lambda path, digest: {  # noqa: E731
            "path": path,
            "sha256": digest,
            "bytes": 1,
        }
        provenance = {
            "artifacts": {
                "config": artifact(
                    "artifacts/config/campaign.json",
                    runner.sha256(config_path),
                ),
                "platform": artifact("artifacts/config/platform.json", "2" * 64),
                "binary": artifact("artifacts/bin/sparseq-run", "3" * 64),
                "runtime_dependencies": artifact(
                    "artifacts/dependencies/runtime-dependencies.json",
                    "4" * 64,
                ),
                "binary_capabilities": artifact(
                    "artifacts/binary-capabilities.txt", "5" * 64
                ),
                "python": {"sha256": "6" * 64},
                "tegrastats": {"sha256": "7" * 64},
                "sources": [
                    artifact(
                        "artifacts/scripts/run_fidelity_frontier.py",
                        "8" * 64,
                    )
                ],
            }
        }
        runner.atomic_write_json(root / "provenance.json", provenance)
        inventory = runner.execution_policy_inventory(
            [*timed, *correctness]
        )
        manifest = {
            "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
            "experiment": config["experiment"],
            "status": "complete",
            "sealed": True,
            "inventory_complete": True,
            "production": False,
            "qualification": "claim_qualified",
            "hardware_qualification": hardware,
            "source_cleanliness": source,
            "promotion_decision": promotion,
            "source_config_sha256": runner.sha256(config_path),
            "effective_config_sha256": runner.sha256(
                root / "effective-config.json"
            ),
            "provenance_sha256": runner.sha256(
                root / "provenance.json"
            ),
            "campaign_policy_history": runner.CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "execution_policy_digest_inventory": inventory,
            "execution_policy_digest_inventory_sha256":
                runner.sha256_bytes(runner.canonical_bytes(inventory)),
            "campaign_execution_policy_binding_digest":
                runner.execution_policy_binding_digest(
                    policy_digest, inventory
                ),
            "budgeted_projection_mode": "mass_epoch_scoped",
            "minimum_avoided_block_gate_uses": 256,
            "minimum_retained_mass": axes["minimum_retained_mass"],
            "approximation_interval": axes["approximation_interval"],
            "budgeted_approximation_publication":
                axes["budgeted_approximation_publication"],
            "primary_charged_time_field":
                axes["primary_charged_time_field"],
            "instance_seeds": list(axes["instance_seeds"]),
            "thermal_blocks": list(axes["thermal_blocks"]),
            "warmup_iterations": axes["warmup_iterations"],
            "measured_repetitions": axes["measured_repetitions"],
            "repetition_scope": axes["repetition_scope"],
            "timed_records": len(timed),
            "expected_timed_records": len(timed),
            "correctness_records": len(correctness),
            "expected_correctness_records": len(correctness),
            "failure_records": 0,
            "timer_accuracy_separation": (
                "timed_unverified_then_timer_external_per_gate_cpu_dense_"
                "and_final_distribution_observable_replay"
            ),
        }
        runner.atomic_write_json(root / "manifest.json", manifest)
        runner.write_raw_hash_manifest(root)

    def _write_q8_fixture(self, root: Path) -> None:
        self._write_smoke_fixture(root, self.config_path)

    def test_verifier_is_first_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(
                processor.runner,
                "verify_sealed_campaign",
                side_effect=ValueError("seal rejected"),
            ) as verifier:
                with self.assertRaisesRegex(
                    ValueError,
                    "sealed run verifier rejected campaign: seal rejected",
                ):
                    processor.summarize(
                        root,
                        self.config_path,
                        allow_legacy_unsealed=False,
                    )
            verifier.assert_called_once_with(root)

            for config_path in (
                self.config_path,
                self.natural_config_path,
            ):
                with (
                    self.subTest(config=config_path.name),
                    mock.patch.object(
                        processor.runner,
                        "verify_sealed_campaign",
                        side_effect=ValueError("seal rejected"),
                    ),
                    mock.patch.object(
                        processor,
                        "verify_raw_hash_manifest",
                    ) as legacy_verifier,
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "C9 schema-v4 artifacts require the sealed run verifier",
                    ):
                        processor.summarize(root, config_path)
                    legacy_verifier.assert_not_called()

    def test_q8_effective_workload_and_qualification_are_preserved(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_q8_fixture(root)
            verified = {
                "status": "PASS",
                "campaign_status": "complete",
                "raw_inventory_files": 12,
            }
            with mock.patch.object(
                processor.runner,
                "verify_sealed_campaign",
                return_value=verified,
            ):
                first = processor.summarize(
                    root,
                    self.config_path,
                    allow_legacy_unsealed=False,
                )
                second = processor.summarize(
                    root,
                    self.config_path,
                    allow_legacy_unsealed=False,
                )
            self.assertEqual(first, second)
            self.assertEqual(first["schema_version"], 4)
            self.assertEqual(first["sealed_run_verification"], verified)
            self.assertEqual(
                first["effective_workloads"][0]["qubits"], 8
            )
            self.assertEqual(first["timed_records"], 6)
            self.assertEqual(first["correctness_records"], 6)
            self.assertEqual(first["paired_cells"], 1)
            self.assertEqual(len(first["groups"]), 6)
            self.assertEqual(
                first["hardware_qualification"],
                json.loads(
                    (root / "thermal" / "qualification.json").read_text()
                ),
            )
            self.assertEqual(
                first["source_cleanliness"],
                json.loads(
                    (root / "source-cleanliness.json").read_text()
                ),
            )
            self.assertEqual(
                first["promotion_decision"],
                json.loads(
                    (root / "promotion-decision.json").read_text()
                ),
            )
            self.assertFalse(first["paper_promotion_eligible"])
            self.assertEqual(
                first["structural_false_zero_audit"][
                    "timed_and_replay_events"
                ],
                0,
            )
            exact = next(
                group
                for group in first["groups"]
                if group["variant"] == "exact_sparse"
            )
            cell = exact["per_seed_thermal_block"][0]
            self.assertEqual(cell["timed_repetitions"], 1)
            self.assertIn("p99_9", cell["elapsed_ns"])
            self.assertIn(
                "p99_9",
                cell[runner.PRIMARY_CHARGED_TIME_FIELD],
            )
            self.assertIn("p99", cell["paired_vendor_speedup"])
            self.assertEqual(
                first["timing_charge_authority"][
                    "primary_charged_time_excludes"
                ],
                list(runner.PRIMARY_CHARGED_TIME_EXCLUSIONS),
            )
            self.assertEqual(
                exact["timed_metrics"]["finalization_actions"]["p50"],
                0.0,
            )
            self.assertEqual(
                exact["backend_owned_requested_capacity_bytes"][
                    "scope"
                ],
                processor.MEMORY_SCOPE,
            )
            self.assertTrue(
                exact["target_compliance"]["all_replays_compliant"]
            )
            mass = first["reference_block_mass_concentration"][
                "heavy_tail_monomial"
            ]
            self.assertEqual(
                mass["cross_variant_reference_agreement"], "PASS"
            )
            self.assertEqual(mass["independent_instance_seeds"], 1)
            self.assertEqual(
                mass["variant_replays_per_seed"],
                len(runner.VARIANT_CONTRACT),
            )
            self.assertEqual(
                mass["mass_boundary_certificate_semantics"],
                runner.REFERENCE_MASS_BOUNDARY_CERTIFICATE_SEMANTICS,
            )
            self.assertEqual(
                mass["sorted_payload_digest_semantics"],
                runner.REFERENCE_MASS_SORTED_PAYLOAD_DIGEST_SEMANTICS,
            )
            self.assertEqual(
                {
                    field: mass[field]
                    for field in (
                        "block_coordinate_system",
                        "mass_definition",
                        "rho_definition",
                        "ranking_and_tie_break",
                        "exact_zero_definition",
                        "nonfinite_policy",
                        "auc_definition",
                    )
                },
                {
                    "block_coordinate_system":
                        "post_layout_physical_state_index_high_bits",
                    "mass_definition":
                        "sum_of_binary64_complex_component_squares_in_"
                        "long_double",
                    "rho_definition":
                        "minimum_retained_blocks_divided_by_all_logical_"
                        "blocks",
                    "ranking_and_tie_break":
                        "descending_block_mass_then_ascending_logical_"
                        "block_id",
                    "exact_zero_definition":
                        "both_components_compare_equal_to_zero_signed_"
                        "zero_is_zero",
                    "nonfinite_policy": "fail_closed",
                    "auc_definition":
                        "right_endpoint_rectangle_over_unit_post_gate_"
                        "intervals",
                },
            )
            self.assertEqual(mass["long_double_max_digits10"], 36)
            self.assertRegex(
                mass["per_seed_curves"][0][
                    "sorted_nonzero_block_payload_digest_by_gate"
                ][0],
                r"^sha256:[0-9a-f]{64}$",
            )
            self.assertEqual(len(mass["aggregate_gate_curves"]), 1)
            self.assertEqual(
                [
                    tier["contract_id"]
                    for tier in mass[
                        "tier_gate_lifetime_distributions"
                    ]
                ],
                ["exact", "f9999", "f99", "f95", "f90"],
            )
            exact_curve = mass["aggregate_gate_curves"][0][
                "tiers"
            ][0]
            self.assertEqual(
                exact_curve["k_f"]["mean"],
                mass["aggregate_gate_curves"][0][
                    "exact_nonzero_blocks"
                ]["mean"],
            )

    def test_natural_q10_smoke_uses_all_three_workloads(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_smoke_fixture(root, self.natural_config_path)
            verified = {
                "status": "PASS",
                "campaign_status": "complete",
                "raw_inventory_files": 12,
            }
            with mock.patch.object(
                processor.runner,
                "verify_sealed_campaign",
                return_value=verified,
            ):
                result = processor.summarize(
                    root,
                    self.natural_config_path,
                    allow_legacy_unsealed=False,
                )
            self.assertEqual(result["schema_version"], 4)
            self.assertEqual(
                {
                    workload["id"]: workload["qubits"]
                    for workload in result["effective_workloads"]
                },
                {
                    "fixed_hamming": 10,
                    "qaoa_ring": 10,
                    "qft": 10,
                },
            )
            self.assertEqual(result["timed_records"], 18)
            self.assertEqual(result["correctness_records"], 18)
            self.assertEqual(result["paired_cells"], 3)
            self.assertEqual(len(result["groups"]), 18)
            self.assertEqual(
                set(result["reference_block_mass_concentration"]),
                {"fixed_hamming", "qaoa_ring", "qft"},
            )
            self.assertTrue(
                all(
                    len(group["per_seed_thermal_block"]) == 1
                    for group in result["groups"]
                )
            )
            self.assertEqual(
                result["hardware_qualification"],
                json.loads(
                    (root / "thermal" / "qualification.json").read_text(
                        encoding="utf-8"
                    )
                ),
            )
            self.assertFalse(result["paper_promotion_eligible"])

    def test_reference_mass_summary_rejects_cross_variant_drift(
        self,
    ) -> None:
        config = runner.load_config(self.config_path)
        workloads = {
            str(item["id"]): item
            for item in runner.effective_workloads(
                config, production=False
            )
        }
        variants = {
            str(item["id"]): item for item in config["variants"]
        }
        correctness: list[dict[str, Any]] = []
        for task in runner.build_correctness_schedule(
            config, production=False
        ):
            workload = workloads[str(task["workload"])]
            variant = variants[str(task["variant"])]
            record = _adapt_c9_record(
                fake_execution(
                    config,
                    workload,
                    variant,
                    task,
                    role=runner.CORRECTNESS_ROLE,
                ),
                correctness=True,
            )
            metrics = runner.validate_execution_record(
                record,
                config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            correctness.append({**task, "metrics": metrics})
        second_seed = copy.deepcopy(correctness)
        for item in second_seed:
            item["instance_seed"] = 73
            item["metrics"]["reference_block_mass_concentration"][
                "auc_definition"
            ] = "left_endpoint_invalid"
        with self.assertRaisesRegex(
            ValueError, "geometry or authority differs across seeds"
        ):
            processor._summarize_reference_block_mass_concentration(
                [*correctness, *second_seed],
                workloads=workloads,
                instance_seeds=[41, 73],
            )

        corrupted = next(
            item
            for item in correctness
            if item["variant"] == "f99_sparse"
        )
        corrupted["metrics"]["reference_block_mass_concentration"][
            "sorted_nonzero_block_payload_digest_by_gate"
        ][0] = "sha256:" + ("0" * 64)
        with self.assertRaisesRegex(
            ValueError, "CPU-reference mass trace differs"
        ):
            processor._summarize_reference_block_mass_concentration(
                correctness,
                workloads=workloads,
                instance_seeds=[41],
            )

    def test_hardened_production_cardinality_contracts(self) -> None:
        expected = {
            "c9_q22_heavy_tail": (1, 2_500, 15_000, 30),
            "c9_natural_frontier": (3, 7_500, 45_000, 90),
        }
        for suite, (
            workload_count,
            paired_cells,
            timed_records,
            correctness_records,
        ) in expected.items():
            with self.subTest(suite=suite):
                config_path = (
                    self.config_path
                    if suite == "c9_q22_heavy_tail"
                    else self.natural_config_path
                )
                config = runner.load_config(config_path)
                axes = runner.effective_axes(
                    config, production=True
                )
                workloads = runner.effective_workloads(
                    config, production=True
                )
                self.assertEqual(len(workloads), workload_count)
                derived_pairs = processor._expected_pair_count(
                    workload_count=len(workloads),
                    seed_count=len(axes["instance_seeds"]),
                    thermal_block_count=len(
                        axes["thermal_blocks"]
                    ),
                    measured_repetitions=axes[
                        "measured_repetitions"
                    ],
                    repetition_scope=axes["repetition_scope"],
                )
                self.assertEqual(derived_pairs, paired_cells)
                processor._validate_hardened_production_cardinality(
                    suite=suite,
                    workload_ids={
                        str(value["id"]) for value in workloads
                    },
                    variant_ids={
                        str(value["id"])
                        for value in config["variants"]
                    },
                    instance_seeds=list(axes["instance_seeds"]),
                    thermal_blocks=list(axes["thermal_blocks"]),
                    warmup_iterations=axes["warmup_iterations"],
                    measured_repetitions=axes[
                        "measured_repetitions"
                    ],
                    repetition_scope=axes["repetition_scope"],
                    paired_cells=derived_pairs,
                    timed_records=derived_pairs
                    * len(config["variants"]),
                    correctness_records=(
                        len(workloads)
                        * len(config["variants"])
                        * len(axes["instance_seeds"])
                    ),
                )
                self.assertEqual(
                    derived_pairs * len(config["variants"]),
                    timed_records,
                )
                self.assertEqual(
                    len(workloads)
                    * len(config["variants"])
                    * len(axes["instance_seeds"]),
                    correctness_records,
                )
        with self.assertRaisesRegex(
            ValueError,
            "c9_natural_frontier: hardened production cardinality differs",
        ):
            processor._validate_hardened_production_cardinality(
                suite="c9_natural_frontier",
                workload_ids={"fixed_hamming", "qaoa_ring", "qft"},
                variant_ids=set(runner.VARIANT_CONTRACT),
                instance_seeds=[41, 73, 107, 149, 193],
                thermal_blocks=[0, 1, 2, 3, 4],
                warmup_iterations=10,
                measured_repetitions=100,
                repetition_scope="per_seed_thermal_block",
                paired_cells=2_500,
                timed_records=15_000,
                correctness_records=30,
            )

    def test_crossed_count_and_bootstrap_are_deterministic(self) -> None:
        self.assertEqual(
            processor._expected_pair_count(
                workload_count=1,
                seed_count=5,
                thermal_block_count=5,
                measured_repetitions=100,
                repetition_scope="per_seed_thermal_block",
            ),
            2_500,
        )
        observations = [
            {
                "instance_seed": seed,
                "thermal_block": block,
                "repetition": repetition,
                "pair_id": f"{seed}-{block}-{repetition}",
                "value": float(seed + block + repetition),
            }
            for seed in (1, 2)
            for block in (3, 4)
            for repetition in range(3)
        ]
        first = processor.crossed_geomean_bootstrap(
            observations,
            resamples=2_000,
            confidence=0.95,
            seed=17,
        )
        second = processor.crossed_geomean_bootstrap(
            list(reversed(observations)),
            resamples=2_000,
            confidence=0.95,
            seed=17,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["confidence_level"], 0.95)
        self.assertLessEqual(first["lower"], first["point_estimate"])
        self.assertGreaterEqual(first["upper"], first["point_estimate"])

    def test_atomic_summary_is_deterministic_and_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.json"
            second = root / "second.json"
            value = {"z": [3, 2, 1], "a": {"finite": 1.0}}
            processor.atomic_write_json(first, value)
            processor.atomic_write_json(second, value)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with self.assertRaisesRegex(
                ValueError, "refusing to overwrite output"
            ):
                processor.atomic_write_json(first, value)


if __name__ == "__main__":
    unittest.main()
