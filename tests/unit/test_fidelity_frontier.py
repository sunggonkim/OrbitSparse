#!/usr/bin/env python3
"""Pure-fixture tests for the Jetson fidelity-frontier campaign."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import run_fidelity_frontier as runner  # noqa: E402
import summarize_fidelity_frontier as summary  # noqa: E402
import generate_fidelity_frontier_tex as tex_generator  # noqa: E402


DIGEST_A = "sha256:" + ("a" * 64)
DIGEST_B = "sha256:" + ("b" * 64)
DIGEST_C = "sha256:" + ("c" * 64)
DIGEST_D = "sha256:" + ("d" * 64)
DIGEST_E = "fnv1a64x4-v1:" + ("e" * 64)


def minimal_checkpoint_item(
    identifier: str, *, role: str = runner.TIMED_ROLE
) -> dict[str, Any]:
    identity = (
        {"replay_id": identifier}
        if role == runner.CORRECTNESS_ROLE
        else {"task_id": identifier}
    )
    return {
        "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
        "campaign_policy_history": runner.CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": DIGEST_A,
        **identity,
        "role": role,
        "record": {
            **{field: None for field in runner.CHECKPOINT_JOIN_FIELDS},
            "backend": "dense_cuquantum",
            "block_bits": 8,
            "circuit_semantic_digest": "fnv1a64:test",
            "execution_policy_digest": DIGEST_A,
            "execution_policy_digest_algorithm": "sha256",
            "execution_policy_digest_scope":
                runner.EXECUTION_POLICY_DIGEST_SCOPE,
            "structural_zero_decisions": 0,
            "structural_zero_authority": "none",
            "structural_false_zero_events": 0,
            "structural_false_zero_measurement": "none",
            "cuda_budgeted_pruning_counters": None,
            "gate_traces": [],
        },
        "metrics": {},
        "invocation": {
            "started_at_utc": "2026-07-26T00:00:00Z",
            "completed_at_utc": "2026-07-26T00:00:01Z",
            "started_at_monotonic_ns": 1,
            "completed_at_monotonic_ns": 2,
        },
    }


def fake_reference_mass_concentration(
    config: dict[str, Any],
    workload: dict[str, Any],
    *,
    gate_count: int = 1,
) -> dict[str, Any]:
    block_bits = int(config["block_bits"])
    logical_blocks = 1 << (int(workload["qubits"]) - block_bits)
    max_digits10 = 36

    def decimal_text(value: Decimal) -> str:
        return format(value, f".{max_digits10}e")

    base_masses = (
        Decimal("0.91"),
        Decimal("0.04"),
        Decimal("0.025"),
        Decimal("0.015"),
        Decimal("0.006"),
        Decimal("0.003"),
        Decimal("0.0009"),
        Decimal("0.0001"),
    )
    exact_nonzero = min(logical_blocks, len(base_masses))
    with localcontext() as context:
        context.prec = 128
        selected = base_masses[:exact_nonzero]
        selected_norm = sum(selected, Decimal(0))
        masses = [mass / selected_norm for mass in selected]
        cumulative: list[Decimal] = []
        running = Decimal(0)
        for mass in masses:
            running += mass
            cumulative.append(running)
        cumulative[-1] = Decimal(1)

        retained: list[int] = []
        certificates: list[dict[str, Any] | None] = []
        for contract_id, numerator, denominator in (
            runner.REFERENCE_MASS_CONCENTRATION_TIERS
        ):
            if contract_id == "exact":
                retained.append(exact_nonzero)
                certificates.append(None)
                continue
            target = Decimal(numerator) / Decimal(denominator)
            retained_blocks = next(
                index + 1
                for index, mass in enumerate(cumulative)
                if mass >= target
            )
            retained_mass = cumulative[retained_blocks - 1]
            previous_mass = (
                Decimal(0)
                if retained_blocks == 1
                else cumulative[retained_blocks - 2]
            )
            retained.append(retained_blocks)
            certificates.append(
                {
                    "numeric_format":
                        runner.REFERENCE_MASS_DECIMAL_FORMAT,
                    "retained_mass_decimal":
                        decimal_text(retained_mass),
                    "previous_retained_mass_decimal":
                        decimal_text(previous_mass),
                    "retained_threshold_lhs_decimal":
                        decimal_text(
                            retained_mass * Decimal(denominator)
                        ),
                    "previous_threshold_lhs_decimal":
                        decimal_text(
                            previous_mass * Decimal(denominator)
                        ),
                    "threshold_rhs_decimal":
                        decimal_text(Decimal(numerator)),
                }
            )
    gates: list[dict[str, Any]] = []
    for gate_index in range(gate_count):
        tiers = [
            {
                "contract_id": contract_id,
                "target_squared_fidelity_numerator": numerator,
                "target_squared_fidelity_denominator": denominator,
                "k_f": retained[tier_index],
                "rho_f": retained[tier_index] / logical_blocks,
                "mass_boundary_certificate":
                    certificates[tier_index],
            }
            for tier_index, (
                contract_id,
                numerator,
                denominator,
            ) in enumerate(runner.REFERENCE_MASS_CONCENTRATION_TIERS)
        ]
        gates.append(
            {
                "gate_index": gate_index,
                "reference_norm2": 1.0,
                "reference_norm2_decimal":
                    decimal_text(Decimal(1)),
                "sorted_nonzero_block_payload_digest":
                    "sha256:"
                    + hashlib.sha256(
                        json.dumps(
                            {
                                "domain": "fake-reference-mass",
                                "gate_index": gate_index,
                                "logical_blocks": logical_blocks,
                                "masses": [
                                    decimal_text(mass)
                                    for mass in masses
                                ],
                            },
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest(),
                "exact_nonzero_blocks": exact_nonzero,
                "exact_nonzero_block_ratio":
                    exact_nonzero / logical_blocks,
                "tiers": tiers,
            }
        )
    summaries = [
        {
            "contract_id": contract_id,
            "target_squared_fidelity_numerator": numerator,
            "target_squared_fidelity_denominator": denominator,
            "gate_lifetime_k_f_auc_block_gate_steps":
                retained[tier_index] * gate_count,
            "gate_lifetime_rho_f_auc_gate_steps":
                (retained[tier_index] / logical_blocks) * gate_count,
            "mean_k_f": float(retained[tier_index]),
            "mean_rho_f": retained[tier_index] / logical_blocks,
            "minimum_k_f": retained[tier_index],
            "maximum_k_f": retained[tier_index],
        }
        for tier_index, (
            contract_id,
            numerator,
            denominator,
        ) in enumerate(runner.REFERENCE_MASS_CONCENTRATION_TIERS)
    ]
    return {
        "schema_version": 1,
        "scope": (
            "timer_external_post_gate_cpu_dense_reference_physical_"
            "block_mass_concentration"
        ),
        "role":
            "one_step_exact_reference_descriptive_oracle_headroom_only",
        "deletion_authority": "none",
        "realized_performance": False,
        "block_coordinate_system":
            "post_layout_physical_state_index_high_bits",
        "mass_definition":
            "sum_of_binary64_complex_component_squares_in_long_double",
        "rho_definition":
            "minimum_retained_blocks_divided_by_all_logical_blocks",
        "ranking_and_tie_break":
            "descending_block_mass_then_ascending_logical_block_id",
        "exact_zero_definition":
            "both_components_compare_equal_to_zero_signed_zero_is_zero",
        "nonfinite_policy": "fail_closed",
        "auc_definition":
            "right_endpoint_rectangle_over_unit_post_gate_intervals",
        "mass_boundary_certificate_semantics":
            runner.REFERENCE_MASS_BOUNDARY_CERTIFICATE_SEMANTICS,
        "sorted_payload_digest_semantics":
            runner.REFERENCE_MASS_SORTED_PAYLOAD_DIGEST_SEMANTICS,
        "long_double_max_digits10": max_digits10,
        "block_bits": block_bits,
        "block_amplitudes": 1 << block_bits,
        "logical_blocks": logical_blocks,
        "gate_count": gate_count,
        "evidence_elapsed_ns": 11.0,
        "gates": gates,
        "tier_gate_lifetime_summaries": summaries,
    }


def fake_execution(
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
    elapsed_ns: float = 100.0,
    transformation_preprocessing_elapsed_ns: float = 10.0,
    peak_bytes: int = 1024,
    persistent_bytes: int = 768,
    false_zeros: int = 0,
    achieved: float | None = None,
    circuit_digest: str = DIGEST_A,
) -> dict[str, Any]:
    sparse = variant["backend"] in runner.SPARSE_BACKENDS
    budgeted = (
        variant["backend"] == runner.BUDGETED_SPARSE_BACKEND
    )
    verified = role == runner.CORRECTNESS_ROLE
    target = float(variant["target_squared_fidelity"])
    target_numerator, target_denominator, budget_lower = (
        runner.ACCURACY_CONTRACT_AUTHORITY[
            str(variant["accuracy_contract"])
        ]
    )
    approximate = variant["accuracy_contract"] != "exact"
    removed_upper = 0.000025
    removed_fraction_upper = math.nextafter(
        removed_upper / 1.0, math.inf
    )
    fidelity_lower = math.nextafter(
        1.0 - removed_fraction_upper, 0.0
    )
    overlap_lower = math.nextafter(math.sqrt(fidelity_lower), 0.0)
    debit = (
        math.nextafter(math.sqrt(removed_fraction_upper), math.inf)
        if approximate
        else 0.0
    )
    receipts = (
        [
            {
                "schema_version":
                    runner.ACCURACY_RECEIPT_SCHEMA_VERSION,
                "receipt_id": 1,
                "gate_index": 0,
                "operation_index": 0,
                "pre_semantic_generation": 0,
                "post_semantic_generation": 1,
                "contract_id": variant["accuracy_contract"],
                "method": "block_retained_mass",
                "policy_digest": DIGEST_E,
                "policy_digest_algorithm": "fnv1a64x4-v1",
                "candidate_pre_norm2_lower": 1.0,
                "removed_norm2_upper": removed_upper,
                "removed_mass_fraction_upper": removed_fraction_upper,
                "local_overlap_abs_lower": overlap_lower,
                "local_fidelity_squared_lower": fidelity_lower,
                "trace_distance_debit_upper": debit,
                "cumulative_debit_before": 0.0,
                "cumulative_debit_after": debit,
            }
        ]
        if approximate
        else []
    )
    logical_blocks = 1 << (
        int(workload["qubits"]) - int(config["block_bits"])
    )
    active_blocks = logical_blocks if not sparse else max(1, logical_blocks // 4)
    authority = (
        "exact_candidate_payload_witness" if sparse else "not_applicable"
    )
    record: dict[str, Any] = {
        "status": "PASS",
        "backend": variant["backend"],
        "precision": config["precision"],
        "qubits": workload["qubits"],
        "block_bits": config["block_bits"],
        "seed": task["effective_seed"],
        "wire_layout": config["wire_layout"],
        "gate_schedule": config["gate_schedule"],
        "numerical_contract": config["numerical_contract"],
        "circuit_semantic_digest": circuit_digest,
        "accuracy_contract_id": variant["accuracy_contract"],
        "accuracy_receipt_schema_version":
            runner.ACCURACY_RECEIPT_SCHEMA_VERSION,
        "accuracy_composition_rule": runner.ACCURACY_COMPOSITION_RULE,
        "accuracy_contract_target_squared_fidelity": target,
        "accuracy_contract_target_squared_fidelity_numerator":
            target_numerator,
        "accuracy_contract_target_squared_fidelity_denominator":
            target_denominator,
        "accuracy_contract_trace_distance_budget": budget_lower,
        "accuracy_contract_rounding_policy":
            runner.ACCURACY_ROUNDING_POLICY,
        "gates_applied": 1,
        "finalization_actions": 1 if budgeted else 0,
        "finalization_elapsed_ns": 2.0 if budgeted else 0.0,
        "structural_zero_authority": authority,
        "structural_zero_decisions": 1 if sparse else 0,
        "structural_false_zero_events": false_zeros,
        "sparse_inverse_radix_sort_builds": 0,
        "sparse_inverse_sorted_validation_builds": 0,
        "external_all_active_direct_commits": 0,
        "external_diagonal_support_fast_path": variant.get(
            "external_diagonal_support_fast_path", True
        ),
        "external_diagonal_support_fast_path_commits": 0,
        "execution_policy_digest": (
            DIGEST_A if role == runner.TIMED_ROLE else DIGEST_B
        ),
        "execution_policy_digest_algorithm": "sha256",
        "execution_policy_digest_scope": (
            runner.EXECUTION_POLICY_DIGEST_SCOPE_V2
            if budgeted
            else runner.EXECUTION_POLICY_DIGEST_SCOPE_V1
        ),
        "structural_false_zero_measurement": (
            "backend_internal_prepublication_exact_candidate_payload_witness"
            if sparse
            else "not_applicable_no_structural_zero_deletion"
        ),
        "gate_traces": [
            {
                "gate_index": 0,
                "active_blocks": active_blocks,
                "allocated_bytes": persistent_bytes,
                "structural_zero_decisions": 1 if sparse else 0,
                "structural_false_zero_events": false_zeros,
                "sparse_inverse_radix_sort_builds": 0,
                "sparse_inverse_sorted_validation_builds": 0,
                "external_all_active_direct_commits": 0,
                "external_diagonal_support_fast_path_commits": 0,
            }
        ],
        "elapsed_ns": elapsed_ns,
        "wire_layout_preprocessing_elapsed_ns":
            transformation_preprocessing_elapsed_ns * 0.6,
        "gate_schedule_preprocessing_elapsed_ns":
            transformation_preprocessing_elapsed_ns * 0.4,
        "transformation_preprocessing_elapsed_ns":
            transformation_preprocessing_elapsed_ns,
        "elapsed_ns_including_transformation_preprocessing":
            elapsed_ns + transformation_preprocessing_elapsed_ns,
        "backend_timed_region_ns": elapsed_ns - 5.0,
        "backend_timed_region_scope":
            runner.BACKEND_TIMED_REGION_SCOPE,
        "peak_allocated_bytes": peak_bytes,
        "verification_requested": verified,
        "final_state_evidence_requested": verified,
        "final_state_verification_requested": verified,
        "verification_mode": (
            runner.CORRECTNESS_VERIFICATION_MODE if verified else "none"
        ),
        "verified_each_gate": verified,
        "verified_gate_count": 1 if verified else 0,
        "verified_final_state": verified,
        "accuracy_scope": (
            "per_gate_cpu_dense_differential"
            if verified
            else "not_computed"
        ),
        "accuracy_validated": verified,
        "final_state_observables_validated": verified,
        "final_state_observable_comparison_scope": (
            "post_timer_normalized_computational_basis_probabilities"
            if verified
            else "not_computed"
        ),
        "timing_scope": (
            runner.CORRECTNESS_EXECUTION_TIMING_SCOPE
            if verified
            else runner.TIMED_EXECUTION_TIMING_SCOPE
        ),
        "approximation_policy_name": (
            "retained-mass" if budgeted else None
        ),
        "approximation_publication_mode": (
            variant["approximation_publication"] if budgeted else None
        ),
        "approximation_deletion_authority": (
            runner.APPROXIMATION_DELETION_AUTHORITY_COMMIT
            if budgeted and approximate
            else "none_exact_contract"
            if budgeted
            else None
        ),
        "shadow_trajectory_role": None,
        "approximation_shadow_cumulative_debit": None,
        "approximation_shadow_receipt_count": None,
        "approximation_shadow_semantic_generation": None,
        "approximation_shadow_receipts": None,
        "approximation_policy_config": (
            {
                "accuracy_receipt_schema_version":
                    runner.ACCURACY_RECEIPT_SCHEMA_VERSION,
                "accuracy_composition_rule":
                    runner.ACCURACY_COMPOSITION_RULE,
                "accuracy_contract_target_squared_fidelity_numerator":
                    target_numerator,
                "accuracy_contract_target_squared_fidelity_denominator":
                    target_denominator,
                "accuracy_contract_rounding_policy":
                    runner.ACCURACY_ROUNDING_POLICY,
                "minimum_retained_mass": config[
                    "minimum_retained_mass"
                ],
                "approximation_interval": config[
                    "approximation_interval"
                ],
                "approximation_publication_mode": variant[
                    "approximation_publication"
                ],
                "block_bits": config["block_bits"],
                "precision": config["precision"],
                "wire_layout": config["wire_layout"],
                "numerical_contract": config["numerical_contract"],
                "budgeted_signed_monomial_fast_path": variant[
                    "budgeted_signed_monomial_fast_path"
                ],
                "budgeted_support_only_fast_path": variant[
                    "budgeted_support_only_fast_path"
                ],
                "budgeted_projection_mode": config[
                    "budgeted_projection_mode"
                ],
                "minimum_avoided_block_gate_uses": config[
                    "minimum_avoided_block_gate_uses"
                ],
                "projection_opportunities": [],
            }
            if budgeted
            else None
        ),
        "approximation_policy_digest": DIGEST_E if budgeted else None,
        "approximation_policy_digest_algorithm": (
            "fnv1a64x4-v1" if budgeted else None
        ),
        "approximation_experiment_policy_digest": (
            DIGEST_A if budgeted else None
        ),
        "approximation_experiment_policy_digest_algorithm": (
            "sha256" if budgeted else None
        ),
        "approximation_policy_digest_scope": (
            runner.CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2
            if budgeted
            else None
        ),
        "approximation_cumulative_debit": debit if budgeted else None,
        "approximation_semantic_generation": 1 if budgeted else None,
        "approximation_receipt_count": (
            len(receipts) if budgeted else None
        ),
        "approximation_receipts": receipts if budgeted else None,
        "cuda_budgeted_pruning_counters": (
            {
                "total_pruning_elapsed_ns": 7.0,
                "approximation_commits": len(receipts),
                "device_renormalizations": len(receipts),
                "exact_contract_commits": (
                    1 if variant["accuracy_contract"] == "exact" else 0
                ),
                "approximately_deleted_blocks": 2 if approximate else 0,
                "exact_zero_blocks_deleted": 3,
                "structural_zero_witnessed_decisions": 1,
                "structural_false_zero_vetoes": false_zeros,
                "structural_zero_witness_payload_bytes_read": 4096,
                "support_only_scans": 1,
                "mass_measurements": 1,
                "shadow_projection_attempts": 0,
                "shadow_admissions": 0,
                "shadow_publication_vetoes": 0,
                "shadow_proposed_approximately_deleted_blocks": 0,
                "shadow_no_delete_exact_commits": 0,
                "shadow_restore_passes": 0,
                "shadow_restore_device_kernel_launches": 0,
                "shadow_restore_host_scalar_bytes": 0,
                "shadow_restore_elapsed_ns": 0.0,
            }
            if budgeted
            else None
        ),
    }
    for key, record_key, _enabled, _disabled in (
        runner.EXACT_EXECUTION_FLAGS
    ):
        if key in variant:
            record[record_key] = variant[key]
    if not verified:
        record.update(
            {
                "achieved_final_fidelity_squared": None,
                "relative_l2": None,
                "norm_drift": None,
                "final_state_digest": None,
                "computational_basis_probability_total_variation_distance":
                    None,
                "max_single_qubit_z_expectation_error": None,
                "hamming_weight_expectation_error": None,
            }
        )
        return record
    if achieved is None:
        achieved = 1.0 if target == 1.0 else min(1.0, target + 0.001)
    record.update(
        {
            "accuracy_validated": True,
            "verified_final_state": True,
            "verified_each_gate": True,
            "verification_backend": "cpu_reference",
            "final_state_finite": True,
            "fidelity_definition": "normalized_squared_state_overlap",
            "achieved_final_fidelity_squared": achieved,
            "fidelity": achieved,
            "relative_l2": 0.0 if target == 1.0 else math.sqrt(1.0 - achieved),
            "norm_drift": 1.0e-14,
            "norm_drift_tolerance": 1.0e-12,
            "final_state_digest": DIGEST_B,
            "final_state_semantic_digest": DIGEST_C,
            "exact_support_digest": DIGEST_D,
            "computational_basis_probability_total_variation_distance":
                0.0 if target == 1.0 else math.sqrt(1.0 - achieved),
            "max_single_qubit_z_expectation_error":
                0.0 if target == 1.0 else math.sqrt(1.0 - achieved),
            "hamming_weight_expectation_error":
                0.0 if target == 1.0 else math.sqrt(1.0 - achieved),
            runner.REFERENCE_MASS_CONCENTRATION_FIELD:
                fake_reference_mass_concentration(config, workload),
        }
    )
    return record


class FidelityFrontierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = (
            REPOSITORY_ROOT
            / "configs"
            / "experiments"
            / "jetson-fidelity-frontier.json"
        )
        cls.config = runner.load_config(cls.config_path)
        cls.workloads = {
            value["id"]: value for value in cls.config["workloads"]
        }
        cls.variants = {
            value["id"]: value for value in cls.config["variants"]
        }

    def test_config_locks_production_axes_and_accuracy_tiers(self) -> None:
        axes = runner.effective_axes(self.config, production=True)
        self.assertGreaterEqual(len(axes["instance_seeds"]), 5)
        self.assertGreaterEqual(len(axes["thermal_blocks"]), 5)
        self.assertEqual(axes["warmup_iterations"], 10)
        self.assertEqual(axes["measured_repetitions"], 100)
        self.assertEqual(
            self.config["accuracy_receipt_schema_version"],
            runner.ACCURACY_RECEIPT_SCHEMA_VERSION,
        )
        self.assertEqual(
            self.config["accuracy_composition_rule"],
            runner.ACCURACY_COMPOSITION_RULE,
        )
        self.assertEqual(
            self.config["accuracy_contract_rounding_policy"],
            runner.ACCURACY_ROUNDING_POLICY,
        )
        self.assertEqual(
            set(self.variants),
            {
                "vendor_dense",
                "exact_sparse",
                "f9999_sparse",
                "f99_sparse",
                "f95_sparse",
                "f90_sparse",
            },
        )
        self.assertIn("heavy_tail_monomial", self.workloads)
        self.assertIs(
            self.variants["exact_sparse"][
                "external_diagonal_support_fast_path"
            ],
            False,
        )
        for identifier in (
            "f9999_sparse",
            "f99_sparse",
            "f95_sparse",
            "f90_sparse",
        ):
            self.assertIs(
                self.variants[identifier][
                    "budgeted_signed_monomial_fast_path"
                ],
                True,
            )
            self.assertIs(
                self.variants[identifier][
                    "budgeted_support_only_fast_path"
                ],
                True,
            )
            self.assertEqual(
                self.variants[identifier]["approximation_publication"],
                runner.APPROXIMATION_PUBLICATION_COMMIT,
            )
        self.assertEqual(
            axes["primary_charged_time_field"],
            runner.PRIMARY_CHARGED_TIME_FIELD,
        )

    def test_config_requires_explicit_commit_publication(self) -> None:
        for replacement in (None, "shadow-no-delete"):
            config = json.loads(
                self.config_path.read_text(encoding="utf-8")
            )
            variant = next(
                value
                for value in config["variants"]
                if value["id"] == "f99_sparse"
            )
            if replacement is None:
                del variant["approximation_publication"]
            else:
                variant["approximation_publication"] = replacement
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "campaign.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError,
                    "approximation publication must be explicitly locked "
                    "to commit",
                ):
                    runner.load_config(path)

    def test_config_rejects_missing_or_trace_v1_accuracy_rule(self) -> None:
        for replacement in (None, "pure_state_trace_distance_sum_v1"):
            config = json.loads(self.config_path.read_text(encoding="utf-8"))
            if replacement is None:
                del config["accuracy_composition_rule"]
            else:
                config["accuracy_composition_rule"] = replacement
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "campaign.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "trace-v2 rational accuracy contract"
                ):
                    runner.load_config(path)

    def test_config_locks_per_gate_cpu_replay_and_qubit_ceiling(self) -> None:
        for mutate, message in (
            (
                lambda config: config["correctness_replay"].update(
                    {"verify_each_gate": False}
                ),
                "correctness replay contract differs",
            ),
            (
                lambda config: config["correctness_replay"].update(
                    {"verification_backend": "dense_cuda"}
                ),
                "correctness replay contract differs",
            ),
            (
                lambda config: config["workloads"][0].update(
                    {"qubits": 25}
                ),
                "per-gate CPU replay is limited to 24 qubits",
            ),
        ):
            config = json.loads(
                self.config_path.read_text(encoding="utf-8")
            )
            mutate(config)
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "campaign.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    runner.load_config(path)

    def test_schedule_is_pair_complete_and_pair_contiguous(self) -> None:
        schedule = runner.build_schedule(self.config)
        measured = [item for item in schedule if item["phase"] == "measured"]
        pairs: dict[str, list[dict[str, Any]]] = {}
        for item in measured:
            pairs.setdefault(item["pair_id"], []).append(item)
        self.assertEqual(len(pairs), 12)
        for items in pairs.values():
            self.assertEqual(
                {item["variant"] for item in items},
                set(runner.VARIANT_CONTRACT),
            )
            self.assertEqual(len({item["effective_seed"] for item in items}), 1)
            self.assertEqual(len({item["block_bits"] for item in items}), 1)
            positions = sorted(
                item["global_randomized_order"] for item in items
            )
            self.assertEqual(positions, list(range(positions[0], positions[0] + 6)))

    def test_command_separates_timer_and_correctness(self) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        timed = runner.command_for(
            Path("/fake/sparseq-run"),
            Path("/fake/platform.json"),
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.TIMED_ROLE,
            output=Path("/tmp/timed.jsonl"),
        )
        replay = runner.command_for(
            Path("/fake/sparseq-run"),
            Path("/fake/platform.json"),
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.CORRECTNESS_ROLE,
            output=Path("/tmp/replay.jsonl"),
        )
        self.assertIn("--no-verify-final-state", timed)
        self.assertIn("--no-verify-each-gate", timed)
        self.assertIn("--no-final-state-evidence", timed)
        self.assertIn("--verify-final-state", replay)
        self.assertIn("--verify-each-gate", replay)
        self.assertIn("--final-state-evidence", replay)
        self.assertEqual(
            replay[replay.index("--verification-backend") + 1],
            "cpu_reference",
        )
        self.assertEqual(
            timed[timed.index("--accuracy-contract") + 1], "f99"
        )
        self.assertEqual(
            timed[timed.index("--approximation-publication") + 1],
            "commit",
        )
        self.assertEqual(
            replay[replay.index("--approximation-publication") + 1],
            "commit",
        )
        self.assertIn(
            "--budgeted-signed-monomial-fast-path", timed
        )
        self.assertIn(
            "--budgeted-signed-monomial-fast-path", replay
        )
        self.assertIn(
            "--budgeted-support-only-fast-path", timed
        )
        self.assertIn(
            "--budgeted-support-only-fast-path", replay
        )
        dense_task = {**task, "variant": "vendor_dense"}
        dense = runner.command_for(
            Path("/fake/sparseq-run"),
            Path("/fake/platform.json"),
            self.config,
            self.workloads[task["workload"]],
            self.variants["vendor_dense"],
            dense_task,
            role=runner.TIMED_ROLE,
            output=Path("/tmp/dense.jsonl"),
        )
        self.assertNotIn("--approximation-policy", dense)
        self.assertNotIn("--approximation-publication", dense)
        self.assertNotIn(
            "--budgeted-signed-monomial-fast-path", dense
        )
        self.assertNotIn(
            "--budgeted-support-only-fast-path", dense
        )
        exact_task = {**task, "variant": "exact_sparse"}
        exact = runner.command_for(
            Path("/fake/sparseq-run"),
            Path("/fake/platform.json"),
            self.config,
            self.workloads[task["workload"]],
            self.variants["exact_sparse"],
            exact_task,
            role=runner.TIMED_ROLE,
            output=Path("/tmp/exact.jsonl"),
        )
        self.assertIn("--no-external-diagonal-support-fast-path", exact)

    def test_replay_validates_target_and_all_required_metrics(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f95_sparse"
        )
        record = fake_execution(
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        metrics = runner.validate_execution_record(
            record,
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        for key in (
            "achieved_squared_fidelity",
            "relative_l2",
            "norm_drift",
            "cumulative_debit",
            "receipt_count",
            "post_prune_block_density",
            "peak_allocated_bytes",
            "persistent_allocated_bytes",
            "elapsed_ns",
            "transformation_preprocessing_elapsed_ns",
            "elapsed_ns_including_transformation_preprocessing",
            "backend_timed_region_ns",
            "pruning_elapsed_ns",
            "computational_basis_probability_total_variation_distance",
            "max_single_qubit_z_expectation_error",
            "hamming_weight_expectation_error",
            "verification_mode",
            "reference_block_mass_concentration",
        ):
            self.assertIn(key, metrics)
        concentration = metrics["reference_block_mass_concentration"]
        self.assertEqual(concentration["gate_count"], 1)
        self.assertEqual(
            [tier["contract_id"] for tier in concentration["tiers"]],
            ["exact", "f9999", "f99", "f95", "f90"],
        )
        self.assertEqual(
            concentration["tiers"][0][
                "gate_lifetime_k_f_auc_block_gate_steps"
            ],
            concentration["exact_nonzero_blocks_by_gate"][0],
        )
        self.assertEqual(
            concentration["mass_boundary_certificate_semantics"],
            runner.REFERENCE_MASS_BOUNDARY_CERTIFICATE_SEMANTICS,
        )
        self.assertEqual(
            concentration["sorted_payload_digest_semantics"],
            runner.REFERENCE_MASS_SORTED_PAYLOAD_DIGEST_SEMANTICS,
        )
        self.assertEqual(
            {
                field: concentration[field]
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
                    "both_components_compare_equal_to_zero_signed_zero_"
                    "is_zero",
                "nonfinite_policy": "fail_closed",
                "auc_definition":
                    "right_endpoint_rectangle_over_unit_post_gate_"
                    "intervals",
            },
        )
        self.assertEqual(concentration["long_double_max_digits10"], 36)
        self.assertRegex(
            concentration[
                "sorted_nonzero_block_payload_digest_by_gate"
            ][0],
            r"^sha256:[0-9a-f]{64}$",
        )
        self.assertEqual(
            concentration["tiers"][0][
                "mass_boundary_certificates_by_gate"
            ],
            [None],
        )
        self.assertEqual(
            concentration["tiers"][2][
                "mass_boundary_certificates_by_gate"
            ][0]["numeric_format"],
            runner.REFERENCE_MASS_DECIMAL_FORMAT,
        )

    def test_budgeted_publication_and_complete_policy_fail_closed(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        mutations = (
            (
                "root publication",
                lambda record: record.update(
                    {"approximation_publication_mode": "shadow_no_delete"}
                ),
                "publication/deletion authority differs",
            ),
            (
                "root deletion authority",
                lambda record: record.update(
                    {
                        "approximation_deletion_authority":
                            "none_shadow_counterfactual_only"
                    }
                ),
                "publication/deletion authority differs",
            ),
            (
                "policy publication",
                lambda record: record["approximation_policy_config"].update(
                    {"approximation_publication_mode": "shadow_no_delete"}
                ),
                "publication/execution policy differs",
            ),
            (
                "minimum retained mass",
                lambda record: record["approximation_policy_config"].update(
                    {"minimum_retained_mass": 0.5}
                ),
                "publication/execution policy differs",
            ),
            (
                "approximation interval",
                lambda record: record["approximation_policy_config"].update(
                    {"approximation_interval": 9}
                ),
                "publication/execution policy differs",
            ),
            (
                "projection mode",
                lambda record: record["approximation_policy_config"].update(
                    {"budgeted_projection_mode": "fixed_scoped"}
                ),
                "publication/execution policy differs",
            ),
            (
                "ROI threshold",
                lambda record: record["approximation_policy_config"].update(
                    {"minimum_avoided_block_gate_uses": 1}
                ),
                "publication/execution policy differs",
            ),
            (
                "signed monomial",
                lambda record: record["approximation_policy_config"].update(
                    {"budgeted_signed_monomial_fast_path": False}
                ),
                "publication/execution policy differs",
            ),
            (
                "support only",
                lambda record: record["approximation_policy_config"].update(
                    {"budgeted_support_only_fast_path": False}
                ),
                "publication/execution policy differs",
            ),
            (
                "execution scope",
                lambda record: record.update(
                    {
                        "execution_policy_digest_scope":
                            runner.EXECUTION_POLICY_DIGEST_SCOPE_V1
                    }
                ),
                "complete CLI execution policy seal is invalid",
            ),
            (
                "timing scope",
                lambda record: record.update(
                    {"timing_scope": "backend gate application only"}
                ),
                "timing scope differs",
            ),
            (
                "backend timing scope",
                lambda record: record.update(
                    {"backend_timed_region_scope": "cuda_event_only"}
                ),
                "timing scope differs",
            ),
            (
                "queued-tail completion fence",
                lambda record: record.update(
                    {"finalization_actions": 0}
                ),
                "queued-tail completion fence",
            ),
            (
                "shadow ledger",
                lambda record: record.update(
                    {"approximation_shadow_receipt_count": 1}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow counter",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_projection_attempts": 1}),
                "commit publication contains shadow-only evidence",
            ),
        )
        for label, mutate, message in mutations:
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )
            mutate(record)
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, message):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.TIMED_ROLE,
                    )

    def test_budgeted_finalization_elapsed_is_nonnegative_for_both_roles(
        self,
    ) -> None:
        timed_task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        replay_task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
            and item["workload"] == timed_task["workload"]
            and item["effective_seed"] == timed_task["effective_seed"]
        )
        workload = self.workloads[timed_task["workload"]]
        variant = self.variants["f99_sparse"]
        for role, task in (
            (runner.TIMED_ROLE, timed_task),
            (runner.CORRECTNESS_ROLE, replay_task),
        ):
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=role,
            )
            record["finalization_elapsed_ns"] = -1.0
            with self.subTest(role=role):
                with self.assertRaisesRegex(
                    ValueError, "finalization elapsed is invalid"
                ):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=role,
                    )

    def test_budgeted_actual_ledger_accounting_is_fail_closed_for_both_roles(
        self,
    ) -> None:
        timed_task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        replay_task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
            and item["workload"] == timed_task["workload"]
            and item["effective_seed"] == timed_task["effective_seed"]
        )
        workload = self.workloads[timed_task["workload"]]
        variant = self.variants["f99_sparse"]
        mutations = (
            (
                "semantic generation",
                lambda record: record.update(
                    {"approximation_semantic_generation": 0}
                ),
                "actual ledger semantic generation differs",
            ),
            (
                "commit count",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"approximation_commits": 0}),
                "receipt, approximate-deletion, commit, and "
                "renormalization accounting differs",
            ),
            (
                "renormalization count",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"device_renormalizations": 0}),
                "receipt, approximate-deletion, commit, and "
                "renormalization accounting differs",
            ),
            (
                "receipt deletion count",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"approximately_deleted_blocks": 0}),
                "receipt, approximate-deletion, commit, and "
                "renormalization accounting differs",
            ),
            (
                "shadow trajectory role",
                lambda record: record.update(
                    {
                        "shadow_trajectory_role":
                            "counterfactual_shadow"
                    }
                ),
                "publication/deletion authority differs",
            ),
            (
                "shadow cumulative debit",
                lambda record: record.update(
                    {"approximation_shadow_cumulative_debit": 0.0}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow receipt count",
                lambda record: record.update(
                    {"approximation_shadow_receipt_count": 0}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow semantic generation",
                lambda record: record.update(
                    {"approximation_shadow_semantic_generation": 0}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow receipt array",
                lambda record: record.update(
                    {"approximation_shadow_receipts": []}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow projection attempt",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_projection_attempts": 1}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow admission",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_admissions": 1}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow publication veto",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_publication_vetoes": 1}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow proposed deletion",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update(
                    {
                        "shadow_proposed_approximately_deleted_blocks":
                            1
                    }
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow exact commit",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_no_delete_exact_commits": 1}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow restore pass",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_restore_passes": 1}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow restore kernel",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update(
                    {"shadow_restore_device_kernel_launches": 1}
                ),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow restore bytes",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_restore_host_scalar_bytes": 8}),
                "commit publication contains shadow-only evidence",
            ),
            (
                "shadow restore time",
                lambda record: record[
                    "cuda_budgeted_pruning_counters"
                ].update({"shadow_restore_elapsed_ns": 1.0}),
                "commit publication contains shadow-only evidence",
            ),
        )
        for role, task in (
            (runner.TIMED_ROLE, timed_task),
            (runner.CORRECTNESS_ROLE, replay_task),
        ):
            for label, mutate, message in mutations:
                record = fake_execution(
                    self.config,
                    workload,
                    variant,
                    task,
                    role=role,
                )
                mutate(record)
                with self.subTest(role=role, mutation=label):
                    with self.assertRaisesRegex(ValueError, message):
                        runner.validate_execution_record(
                            record,
                            self.config,
                            workload,
                            variant,
                            task,
                            role=role,
                        )

    def test_budgeted_actual_ledger_required_fields_cannot_be_omitted(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        root_fields = (
            "approximation_semantic_generation",
            "approximation_shadow_receipts",
        )
        counter_fields = (
            "approximation_commits",
            "device_renormalizations",
            "approximately_deleted_blocks",
            "exact_contract_commits",
            "shadow_projection_attempts",
            "shadow_admissions",
            "shadow_publication_vetoes",
            "shadow_proposed_approximately_deleted_blocks",
            "shadow_no_delete_exact_commits",
            "shadow_restore_passes",
            "shadow_restore_device_kernel_launches",
            "shadow_restore_host_scalar_bytes",
            "shadow_restore_elapsed_ns",
        )
        for field in root_fields:
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )
            del record[field]
            with self.subTest(scope="root", field=field):
                with self.assertRaises(ValueError):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.TIMED_ROLE,
                    )
        for field in counter_fields:
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )
            del record["cuda_budgeted_pruning_counters"][field]
            with self.subTest(scope="counter", field=field):
                with self.assertRaises(ValueError):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.TIMED_ROLE,
                    )

    def test_budgeted_commit_accepts_a_consistent_empty_receipt_ledger(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        record["approximation_cumulative_debit"] = 0.0
        record["approximation_receipt_count"] = 0
        record["approximation_receipts"] = []
        counters = record["cuda_budgeted_pruning_counters"]
        counters["approximation_commits"] = 0
        counters["device_renormalizations"] = 0
        counters["approximately_deleted_blocks"] = 0
        metrics = runner.validate_execution_record(
            record,
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        self.assertEqual(metrics["receipt_count"], 0)
        self.assertEqual(metrics["approximately_deleted_blocks"], 0)

        counters["approximately_deleted_blocks"] = 1
        with self.assertRaisesRegex(
            ValueError,
            "receipt, approximate-deletion, commit, and "
            "renormalization accounting differs",
        ):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )

    def test_budgeted_exact_contract_accounts_every_semantic_commit(
        self,
    ) -> None:
        timed_task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        replay_task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
            and item["workload"] == timed_task["workload"]
            and item["effective_seed"] == timed_task["effective_seed"]
        )
        workload = self.workloads[timed_task["workload"]]
        variant = {
            **self.variants["f99_sparse"],
            "accuracy_contract": "exact",
            "target_squared_fidelity": 1.0,
        }
        for role, task in (
            (runner.TIMED_ROLE, timed_task),
            (runner.CORRECTNESS_ROLE, replay_task),
        ):
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=role,
            )
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=role,
            )
            record["cuda_budgeted_pruning_counters"][
                "exact_contract_commits"
            ] = 0
            with self.subTest(role=role):
                with self.assertRaisesRegex(
                    ValueError,
                    "exact contract does not account for every semantic "
                    "commit",
                ):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=role,
                    )

    def test_receipt_gate_index_is_its_pre_semantic_generation(self) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        record["gates_applied"] = 2
        record["approximation_semantic_generation"] = 2
        second_trace = dict(record["gate_traces"][0])
        second_trace.update(
            {
                "gate_index": 1,
                "structural_zero_decisions": 0,
                "structural_false_zero_events": 0,
            }
        )
        record["gate_traces"].append(second_trace)
        record["approximation_receipts"][0]["gate_index"] = 1
        with self.assertRaisesRegex(
            ValueError, "trace-v2 receipt identity differs"
        ):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )

    def test_nonbudgeted_scope_and_charged_timing_fail_closed(self) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "vendor_dense"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
            elapsed_ns=100.0,
            transformation_preprocessing_elapsed_ns=25.0,
        )
        metrics = runner.validate_execution_record(
            record,
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        self.assertEqual(metrics[runner.EXECUTION_TIME_FIELD], 100.0)
        self.assertEqual(
            metrics[runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD],
            25.0,
        )
        self.assertEqual(metrics[runner.PRIMARY_CHARGED_TIME_FIELD], 125.0)

        for label, mutate in (
            (
                "v2 scope",
                lambda value: value.update(
                    {
                        "execution_policy_digest_scope":
                            runner.EXECUTION_POLICY_DIGEST_SCOPE_V2
                    }
                ),
            ),
            (
                "publication evidence",
                lambda value: value.update(
                    {"approximation_publication_mode": "commit"}
                ),
            ),
            (
                "preprocessing components",
                lambda value: value.update(
                    {"wire_layout_preprocessing_elapsed_ns": 1.0}
                ),
            ),
            (
                "charged total",
                lambda value: value.update(
                    {
                        runner.PRIMARY_CHARGED_TIME_FIELD:
                            value[runner.PRIMARY_CHARGED_TIME_FIELD] - 2.0
                    }
                ),
            ),
        ):
            mutated = json.loads(json.dumps(record))
            mutate(mutated)
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    runner.validate_execution_record(
                        mutated,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.TIMED_ROLE,
                    )
    def test_reference_mass_trace_is_correctness_only_and_required(
        self,
    ) -> None:
        replay_task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[replay_task["workload"]]
        variant = self.variants[replay_task["variant"]]
        replay = fake_execution(
            self.config,
            workload,
            variant,
            replay_task,
            role=runner.CORRECTNESS_ROLE,
        )
        del replay[runner.REFERENCE_MASS_CONCENTRATION_FIELD]
        with self.assertRaisesRegex(
            ValueError, "reference mass trace is absent"
        ):
            runner.validate_execution_record(
                replay,
                self.config,
                workload,
                variant,
                replay_task,
                role=runner.CORRECTNESS_ROLE,
            )

        timed_task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        timed_workload = self.workloads[timed_task["workload"]]
        timed_variant = self.variants[timed_task["variant"]]
        timed = fake_execution(
            self.config,
            timed_workload,
            timed_variant,
            timed_task,
            role=runner.TIMED_ROLE,
        )
        timed[runner.REFERENCE_MASS_CONCENTRATION_FIELD] = (
            fake_reference_mass_concentration(
                self.config, timed_workload
            )
        )
        with self.assertRaisesRegex(
            ValueError, "timed execution exported timer-external"
        ):
            runner.validate_execution_record(
                timed,
                self.config,
                timed_workload,
                timed_variant,
                timed_task,
                role=runner.TIMED_ROLE,
            )

    def test_reference_mass_trace_mutations_fail_closed(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]

        def add_unknown_root(trace: dict[str, Any]) -> None:
            trace["unregistered"] = 1

        def change_scope(trace: dict[str, Any]) -> None:
            trace["scope"] = "backend_timed"

        def change_gate_order(trace: dict[str, Any]) -> None:
            trace["gates"][0]["gate_index"] = 1

        def change_rho(trace: dict[str, Any]) -> None:
            trace["gates"][0]["tiers"][2]["rho_f"] = 0.75

        def break_tier_monotonicity(trace: dict[str, Any]) -> None:
            logical_blocks = trace["logical_blocks"]
            exact_blocks = trace["gates"][0]["exact_nonzero_blocks"]
            trace["gates"][0]["tiers"][1].update(
                {"k_f": 1, "rho_f": 1 / logical_blocks}
            )
            trace["gates"][0]["tiers"][2].update(
                {
                    "k_f": exact_blocks,
                    "rho_f": exact_blocks / logical_blocks,
                }
            )

        def change_lifetime_auc(trace: dict[str, Any]) -> None:
            summary_record = trace["tier_gate_lifetime_summaries"][2]
            summary_record[
                "gate_lifetime_k_f_auc_block_gate_steps"
            ] += 1

        mutations = (
            ("root schema differs", add_unknown_root),
            ("authority or semantics differ", change_scope),
            ("gate order differs", change_gate_order),
            ("rho_F differs from k_F geometry", change_rho),
            (
                "mass boundary certificate inequality differs",
                break_tier_monotonicity,
            ),
            ("lifetime AUC or extrema differ", change_lifetime_auc),
        )
        for message, mutate in mutations:
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            mutate(record[runner.REFERENCE_MASS_CONCENTRATION_FIELD])
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.CORRECTNESS_ROLE,
                    )

    def test_reference_mass_boundary_certificates_fail_closed(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]

        def decimal_text(trace: dict[str, Any], value: Decimal) -> str:
            digits = trace["long_double_max_digits10"]
            return format(value, f".{digits}e")

        monotone_k = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        monotone_trace = monotone_k[
            runner.REFERENCE_MASS_CONCENTRATION_FIELD
        ]
        monotone_tiers = monotone_trace["gates"][0]["tiers"]
        monotone_tiers[2]["k_f"] = monotone_tiers[3]["k_f"]
        monotone_tiers[2]["rho_f"] = monotone_tiers[3]["rho_f"]
        self.assertTrue(
            all(
                monotone_tiers[index]["k_f"]
                >= monotone_tiers[index + 1]["k_f"]
                for index in range(len(monotone_tiers) - 1)
            )
        )
        with self.assertRaisesRegex(
            ValueError, "equal k_F has a different mass boundary"
        ):
            runner.validate_execution_record(
                monotone_k,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

        invalid_boundary = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        boundary_trace = invalid_boundary[
            runner.REFERENCE_MASS_CONCENTRATION_FIELD
        ]
        boundary_certificate = boundary_trace["gates"][0]["tiers"][2][
            "mass_boundary_certificate"
        ]
        boundary_certificate["previous_retained_mass_decimal"] = (
            decimal_text(boundary_trace, Decimal("0.99"))
        )
        boundary_certificate["previous_threshold_lhs_decimal"] = (
            decimal_text(boundary_trace, Decimal("9900"))
        )
        with self.assertRaisesRegex(
            ValueError, "mass boundary certificate inequality differs"
        ):
            runner.validate_execution_record(
                invalid_boundary,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

        invalid_product = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        product_trace = invalid_product[
            runner.REFERENCE_MASS_CONCENTRATION_FIELD
        ]
        product_certificate = product_trace["gates"][0]["tiers"][3][
            "mass_boundary_certificate"
        ]
        retained_lhs = Decimal(
            product_certificate["retained_threshold_lhs_decimal"]
        )
        product_certificate["retained_threshold_lhs_decimal"] = (
            decimal_text(product_trace, retained_lhs + Decimal(1))
        )
        with self.assertRaisesRegex(
            ValueError, "decimal product differs"
        ):
            runner.validate_execution_record(
                invalid_product,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

    def test_trace_v2_authority_and_receipt_schema_are_mandatory(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        for field, replacement in (
            ("accuracy_composition_rule", "pure_state_trace_distance_sum_v1"),
            (
                "accuracy_contract_target_squared_fidelity_numerator",
                9_901,
            ),
            ("accuracy_receipt_schema_version", 1),
        ):
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            record[field] = replacement
            with self.assertRaisesRegex(
                ValueError, "trace-v2 accuracy authority differs"
            ):
                runner.validate_execution_record(
                    record,
                    self.config,
                    workload,
                    variant,
                    task,
                    role=runner.CORRECTNESS_ROLE,
                )

        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        record["approximation_receipts"][0]["schema_version"] = 1
        with self.assertRaisesRegex(
            ValueError, "trace-v2 receipt identity differs"
        ):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

    def test_trace_v2_budget_comparison_has_no_ulp_slack(self) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        budget = record["accuracy_contract_trace_distance_budget"]
        above = math.nextafter(budget, math.inf)
        record["approximation_cumulative_debit"] = above
        receipt = record["approximation_receipts"][0]
        receipt["trace_distance_debit_upper"] = above
        receipt["cumulative_debit_after"] = above
        with self.assertRaisesRegex(ValueError, "exceeds contract"):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )

    def test_trace_v2_receipt_math_and_semantic_chain_are_fail_closed(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        mutations = (
            (
                "removed_mass_fraction_upper",
                0.9,
                "directed bounds are not conservative",
            ),
            (
                "trace_distance_debit_upper",
                1.0e-9,
                "directed bounds are not conservative",
            ),
            (
                "method",
                "lossy_codec",
                "trace-v2 receipt identity differs",
            ),
            (
                "post_semantic_generation",
                2,
                "receipt post-semantic generation is invalid",
            ),
        )
        for field, replacement, message in mutations:
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            record["approximation_receipts"][0][field] = replacement
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, message):
                    runner.validate_execution_record(
                        record,
                        self.config,
                        workload,
                        variant,
                        task,
                        role=runner.CORRECTNESS_ROLE,
                    )

    def test_timed_replay_join_binds_signed_monomial_policy(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        timed = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        replay = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        runner.validate_timed_correctness_join(
            timed, replay, context="sealed join"
        )
        replay["approximation_policy_config"] = dict(
            replay["approximation_policy_config"]
        )
        replay["approximation_policy_config"][
            "budgeted_signed_monomial_fast_path"
        ] = False
        with self.assertRaisesRegex(
            ValueError, "approximation_policy_config"
        ):
            runner.validate_timed_correctness_join(
                timed, replay, context="tampered join"
            )

    def test_below_contract_accuracy_and_false_zero_are_rejected(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        below = fake_execution(
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.CORRECTNESS_ROLE,
            achieved=0.98,
        )
        with self.assertRaisesRegex(ValueError, "violates contract"):
            runner.validate_execution_record(
                below,
                self.config,
                self.workloads[task["workload"]],
                self.variants[task["variant"]],
                task,
                role=runner.CORRECTNESS_ROLE,
            )
        false_zero = fake_execution(
            self.config,
            self.workloads[task["workload"]],
            self.variants[task["variant"]],
            task,
            role=runner.TIMED_ROLE,
            false_zeros=1,
        )
        with self.assertRaisesRegex(ValueError, "false zero"):
            runner.validate_execution_record(
                false_zero,
                self.config,
                self.workloads[task["workload"]],
                self.variants[task["variant"]],
                task,
                role=runner.TIMED_ROLE,
            )

    def test_replay_rejects_mode_or_observable_metric_tampering(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        for field, value, message in (
            (
                "verification_mode",
                "final_state_differential",
                "per-gate CPU/full-state differential evidence",
            ),
            (
                "verified_each_gate",
                False,
                "per-gate CPU/full-state differential evidence",
            ),
            (
                "max_single_qubit_z_expectation_error",
                1.0,
                "distribution/observable metric bounds",
            ),
        ):
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            record[field] = value
            with self.assertRaisesRegex(ValueError, message):
                runner.validate_execution_record(
                    record,
                    self.config,
                    workload,
                    variant,
                    task,
                    role=runner.CORRECTNESS_ROLE,
                )

    def test_replay_rejects_worst_gate_or_tv_fidelity_inconsistency(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]

        low_gate = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        low_gate["fidelity"] = 0.5
        with self.assertRaisesRegex(ValueError, "violates contract"):
            runner.validate_execution_record(
                low_gate,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

        inconsistent_tv = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        inconsistent_tv[
            "computational_basis_probability_total_variation_distance"
        ] = 0.5
        inconsistent_tv["max_single_qubit_z_expectation_error"] = 0.0
        inconsistent_tv["hamming_weight_expectation_error"] = 0.0
        with self.assertRaisesRegex(
            ValueError, "distribution/observable metric bounds"
        ):
            runner.validate_execution_record(
                inconsistent_tv,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

    def test_budgeted_record_requires_independent_witness_evidence(self) -> None:
        task = next(
            item
            for item in runner.build_correctness_schedule(self.config)
            if item["variant"] == "f99_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants[task["variant"]]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        record["structural_false_zero_measurement"] = (
            "not_applicable_no_structural_zero_deletion"
        )
        with self.assertRaisesRegex(ValueError, "witness is not authoritative"):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.CORRECTNESS_ROLE,
        )
        record["cuda_budgeted_pruning_counters"][
            "structural_zero_witnessed_decisions"
        ] = 0
        with self.assertRaisesRegex(ValueError, "witness counters differ"):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )

    def test_execution_policy_digest_and_diagonal_counter_are_sealed(
        self,
    ) -> None:
        task = next(
            item
            for item in runner.build_schedule(self.config)
            if item["phase"] == "measured"
            and item["variant"] == "exact_sparse"
        )
        workload = self.workloads[task["workload"]]
        variant = self.variants["exact_sparse"]
        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        record["execution_policy_digest"] = "sha256:legacy"
        with self.assertRaisesRegex(
            ValueError, "complete CLI execution policy seal"
        ):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )

        record = fake_execution(
            self.config,
            workload,
            variant,
            task,
            role=runner.TIMED_ROLE,
        )
        record["external_diagonal_support_fast_path_commits"] = 1
        with self.assertRaisesRegex(
            ValueError, "trace/root exact-publication totals differ"
        ):
            runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )

    def test_checkpoint_is_schedule_bound_and_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            records = [minimal_checkpoint_item("one")]
            runner.save_checkpoint(
                path,
                records,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                campaign_policy_digest_value=DIGEST_A,
            )
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one"},
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(loaded, records)
            self.assertTrue(runner.checkpoint_log_path(path).is_file())
            self.assertTrue(
                runner.checkpoint_compact_log_path(path).is_file()
            )
            self.assertLess(path.stat().st_size, 2_048)
            self.assertFalse(path.with_suffix(".json.tmp").exists())
            with self.assertRaisesRegex(ValueError, "seal differs"):
                runner.load_checkpoint(
                    path,
                    schedule_sha256="tampered",
                    role=runner.TIMED_ROLE,
                    id_field="task_id",
                    valid_ids={"one"},
                    campaign_policy_digest_value=DIGEST_A,
                )
            runner.atomic_write_json(
                path,
                {
                    "schema_version": 1,
                    "role": runner.TIMED_ROLE,
                    "schedule_sha256": "abc",
                    "records": records,
                },
            )
            with self.assertRaisesRegex(ValueError, "seal differs"):
                runner.load_checkpoint(
                    path,
                    schedule_sha256="abc",
                    role=runner.TIMED_ROLE,
                    id_field="task_id",
                    valid_ids={"one"},
                    campaign_policy_digest_value=DIGEST_A,
                )

    def test_checkpoint_pair_recovers_each_pre_metadata_crash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "timed-checkpoint.json"
            first = minimal_checkpoint_item("one")
            second = minimal_checkpoint_item("two")
            runner.append_checkpoint(
                path,
                first,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=0,
            )
            metadata = runner.read_json(path)
            full_payload = runner.canonical_bytes(second) + b"\n"
            compact_payload = (
                runner.canonical_bytes(
                    runner.compact_checkpoint_item(second)
                )
                + b"\n"
            )

            # Crash after the full-record fsync, before compact append.
            runner._append_checkpoint_payload(
                runner.checkpoint_log_path(path), full_payload
            )
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
                recover_uncommitted_tail=True,
            )
            self.assertEqual([item["task_id"] for item in loaded], ["one"])
            self.assertEqual(
                runner.checkpoint_log_path(path).stat().st_size,
                metadata["committed_bytes"],
            )

            # Crash after both payload fsyncs, before the metadata commit.
            runner._append_checkpoint_payload(
                runner.checkpoint_log_path(path), full_payload
            )
            runner._append_checkpoint_payload(
                runner.checkpoint_compact_log_path(path),
                compact_payload,
            )
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
                recover_uncommitted_tail=True,
            )
            self.assertEqual([item["task_id"] for item in loaded], ["one"])
            self.assertEqual(
                runner.checkpoint_compact_log_path(path).stat().st_size,
                metadata["compact_committed_bytes"],
            )

            runner.append_checkpoint(
                path,
                second,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=1,
            )
            full = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
            )
            compact = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
            )
            self.assertEqual(
                compact,
                [runner.compact_checkpoint_item(item) for item in full],
            )
            quarantined = list(
                (root / "recovery" / "checkpoint-tails").glob("*")
            )
            self.assertGreaterEqual(len(quarantined), 2)

    def test_legacy_checkpoint_remains_read_only_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "timed-checkpoint.json"
            record = minimal_checkpoint_item("one")
            runner.atomic_write_json(
                path,
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "role": runner.TIMED_ROLE,
                    "schedule_sha256": "abc",
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": DIGEST_A,
                    "records": [record],
                },
            )
            original = path.read_bytes()
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one"},
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(loaded, [record])
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(runner.checkpoint_journal_path(path).exists())
            self.assertFalse(runner.checkpoint_log_path(path).exists())

    def test_checkpoint_storage_write_amplification_is_linear(self) -> None:
        def measure(count: int) -> dict[str, int]:
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "timed-checkpoint.json"
                written = {"payload": 0, "metadata": 0}
                original_append = runner._append_checkpoint_payload
                original_atomic = runner.atomic_write_json

                def tracked_append(target: Path, payload: bytes) -> None:
                    written["payload"] += len(payload)
                    original_append(target, payload)

                def tracked_atomic(target: Path, value: Any) -> None:
                    written["metadata"] += len(
                        runner.canonical_bytes(value) + b"\n"
                    )
                    original_atomic(target, value)

                with (
                    mock.patch.object(
                        runner,
                        "_append_checkpoint_payload",
                        side_effect=tracked_append,
                    ),
                    mock.patch.object(
                        runner,
                        "atomic_write_json",
                        side_effect=tracked_atomic,
                    ),
                ):
                    for index in range(count):
                        runner.append_checkpoint(
                            path,
                            minimal_checkpoint_item(f"task-{index:05d}"),
                            schedule_sha256="abc",
                            role=runner.TIMED_ROLE,
                            id_field="task_id",
                            campaign_policy_digest_value=DIGEST_A,
                            expected_record_count=index,
                        )
                metadata = runner.read_json(path)
                return {
                    **written,
                    "files": (
                        path.stat().st_size
                        + runner.checkpoint_log_path(path).stat().st_size
                        + runner.checkpoint_compact_log_path(
                            path
                        ).stat().st_size
                    ),
                    "metadata_file": path.stat().st_size,
                    "records": metadata["record_count"],
                }

        small = measure(64)
        large = measure(512)
        self.assertEqual((small["records"], large["records"]), (64, 512))
        self.assertLess(small["metadata_file"], 2_048)
        self.assertLess(large["metadata_file"], 2_048)
        for field in ("payload", "metadata", "files"):
            ratio = large[field] / small[field]
            self.assertGreater(ratio, 7.0)
            self.assertLess(ratio, 9.0)
        # The same constant-per-record bound covers both sealed production
        # cardinalities (q22: 15k, natural: 45k); no N-squared envelope term.
        per_record_bound = math.ceil(
            large["payload"] / large["records"]
        ) + 2_048
        for production_records in (15_000, 45_000):
            self.assertLessEqual(
                production_records * per_record_bound + 2_048,
                (production_records + 1) * per_record_bound,
            )

    def test_active_telemetry_segment_rolls_back_committed_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "thermal").mkdir()
            path = root / "timed-checkpoint.json"
            runner.append_checkpoint(
                path,
                minimal_checkpoint_item("one"),
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=0,
            )
            runner.write_raw_hash_manifest(root)
            prefix = root / "thermal" / "block-00-segment-000"
            runner.atomic_write_json(
                runner.telemetry_segment_intent_path(prefix),
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "record_type": runner.TELEMETRY_SEGMENT_INTENT,
                    "status": "active",
                    "segment_prefix": prefix.name,
                    "campaign_policy_digest": DIGEST_A,
                    "checkpoint_counts_before_segment": {
                        "warmup": 0,
                        runner.TIMED_ROLE: 1,
                        runner.CORRECTNESS_ROLE: 0,
                    },
                    "collector_pid": None,
                    "started_at_utc": "2026-07-26T00:00:00Z",
                    "started_at_monotonic_ns": 1,
                },
            )
            runner.append_checkpoint(
                path,
                minimal_checkpoint_item("two"),
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=1,
            )
            (prefix.with_name(prefix.name + "-tegrastats.log")).write_text(
                "partial\n", encoding="utf-8"
            )
            (prefix.with_name(prefix.name + "-telemetry.jsonl")).write_text(
                "", encoding="utf-8"
            )
            recovered = runner.recover_interrupted_campaign(
                root,
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(recovered["status"], "recovered")
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
            )
            self.assertEqual([item["task_id"] for item in loaded], ["one"])
            self.assertFalse(
                runner.telemetry_segment_intent_path(prefix).exists()
            )
            runner.verify_raw_hash_manifest_local(root)

    def test_completed_segment_before_inventory_commit_rolls_back(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "thermal").mkdir()
            path = root / "timed-checkpoint.json"
            runner.append_checkpoint(
                path,
                minimal_checkpoint_item("one"),
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=0,
            )
            runner.write_raw_hash_manifest(root)
            prefix = root / "thermal" / "block-00-segment-000"
            intent = runner.begin_telemetry_segment_intent(
                prefix=prefix,
                campaign_policy_digest_value=DIGEST_A,
                checkpoint_counts={
                    "warmup": 0,
                    runner.TIMED_ROLE: 1,
                    runner.CORRECTNESS_ROLE: 0,
                },
            )
            runner.append_checkpoint(
                path,
                minimal_checkpoint_item("two"),
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                campaign_policy_digest_value=DIGEST_A,
                expected_record_count=1,
            )
            collector = prefix.with_name(
                prefix.name + "-collector-identity.json"
            )
            runner.atomic_write_json(collector, {"stable": True})
            runner.atomic_write_jsonl(
                prefix.with_name(prefix.name + "-telemetry.jsonl"),
                [{"sample": 1}],
            )
            runner.complete_telemetry_segment_intent(
                intent,
                collector_identity_path=collector,
            )

            recovered = runner.recover_interrupted_campaign(
                root,
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(recovered["status"], "recovered")
            loaded = runner.load_checkpoint(
                path,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one", "two"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
            )
            self.assertEqual(
                [item["task_id"] for item in loaded], ["one"]
            )
            self.assertFalse(intent.exists())
            self.assertTrue(
                any(
                    (root / "recovery" / "segments").rglob(
                        "*-recovery-intent.json"
                    )
                )
            )
            runner.verify_raw_hash_manifest_local(root)

    def test_finalization_crash_windows_are_replayable(self) -> None:
        for status, refresh_inventory in (
            ("active", False),
            ("complete", False),
            ("complete", True),
        ):
            with self.subTest(
                status=status,
                refresh_inventory=refresh_inventory,
            ), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                (root / "thermal").mkdir()
                path = root / "timed-checkpoint.json"
                runner.append_checkpoint(
                    path,
                    minimal_checkpoint_item("one"),
                    schedule_sha256="abc",
                    role=runner.TIMED_ROLE,
                    id_field="task_id",
                    campaign_policy_digest_value=DIGEST_A,
                    expected_record_count=0,
                )
                runner.write_raw_hash_manifest(root)
                intent = runner.begin_finalization_intent(
                    root,
                    campaign_policy_digest_value=DIGEST_A,
                )
                derived = (
                    root
                    / "thermal"
                    / "task-telemetry-intervals.jsonl"
                )
                runner.atomic_write_jsonl(derived, [{"task": "one"}])
                runner.atomic_write_json(
                    root / "source-cleanliness.json",
                    {"clean": True},
                )
                if status == "complete":
                    runner.complete_finalization_intent(intent)
                if refresh_inventory:
                    runner.write_raw_hash_manifest(root)

                recovered = runner.recover_interrupted_campaign(
                    root,
                    campaign_policy_digest_value=DIGEST_A,
                )
                self.assertEqual(recovered["status"], "recovered")
                self.assertTrue(
                    recovered["recovered_finalization"]
                )
                self.assertFalse(intent.exists())
                self.assertFalse(derived.exists())
                self.assertFalse(
                    (root / "source-cleanliness.json").exists()
                )
                self.assertTrue(
                    any(
                        (
                            root
                            / "recovery"
                            / "finalization"
                        ).rglob("source-cleanliness.json")
                    )
                )
                runner.verify_raw_hash_manifest_local(root)

    def test_collector_is_stopped_when_intent_bind_fails(self) -> None:
        capture = mock.Mock()
        with (
            mock.patch.object(
                runner,
                "start_hardened_telemetry_capture",
                return_value=(capture, {"identity": "before"}),
            ),
            mock.patch.object(
                runner,
                "bind_telemetry_segment_intent_capture",
                side_effect=ValueError("bind failed"),
            ),
            self.assertRaisesRegex(ValueError, "bind failed"),
        ):
            runner.start_bound_hardened_telemetry_capture(
                intent_path=Path("/tmp/intent.json"),
                prefix=Path("/tmp/segment"),
                interval_ms=runner.TELEMETRY_INTERVAL_MS,
                thermal_epoch=0,
            )
        capture.stop.assert_called_once_with()

    def test_interrupted_legacy_migration_is_retry_safe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            logical = root / "timed-checkpoint.json"
            record = minimal_checkpoint_item("one")
            runner.atomic_write_json(
                logical,
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "role": runner.TIMED_ROLE,
                    "schedule_sha256": "abc",
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": DIGEST_A,
                    "records": [record],
                },
            )
            runner.write_raw_hash_manifest(root)
            runner.atomic_write_bytes_new(
                runner.checkpoint_log_path(logical),
                runner.canonical_bytes(record) + b"\n",
            )

            recovered = runner.recover_interrupted_campaign(
                root,
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(
                recovered["recovered_legacy_migrations"], 1
            )
            loaded = runner.load_checkpoint(
                logical,
                schedule_sha256="abc",
                role=runner.TIMED_ROLE,
                id_field="task_id",
                valid_ids={"one"},
                campaign_policy_digest_value=DIGEST_A,
                compact=True,
                migrate_legacy=True,
            )
            self.assertEqual(
                [item["task_id"] for item in loaded], ["one"]
            )
            runner.write_raw_hash_manifest(root)
            runner.verify_raw_hash_manifest_local(root)

    def test_empty_resume_bootstraps_raw_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recovered = runner.recover_interrupted_campaign(
                root,
                campaign_policy_digest_value=DIGEST_A,
            )
            self.assertEqual(
                recovered["status"],
                "bootstrapped_empty_inventory",
            )
            runner.verify_raw_hash_manifest_local(root)

    def test_crossed_bootstrap_and_pareto_are_deterministic(self) -> None:
        observations = [
            {"instance_seed": seed, "thermal_block": block, "value": value}
            for seed, values in ((1, (2.0, 3.0)), (2, (4.0, 5.0)))
            for block, value in enumerate(values)
        ]
        first = summary.crossed_geomean_bootstrap(
            observations, resamples=100, confidence=0.95, seed=7
        )
        second = summary.crossed_geomean_bootstrap(
            observations, resamples=100, confidence=0.95, seed=7
        )
        self.assertEqual(first, second)
        points = [
            {
                "variant": "dominant",
                "vendor_speedup_geomean": 2.0,
                "peak_memory_reduction_geomean": 2.0,
                "persistent_memory_reduction_geomean": 2.0,
                "minimum_achieved_squared_fidelity": 0.99,
            },
            {
                "variant": "dominated",
                "vendor_speedup_geomean": 1.5,
                "peak_memory_reduction_geomean": 1.5,
                "persistent_memory_reduction_geomean": 1.5,
                "minimum_achieved_squared_fidelity": 0.95,
            },
        ]
        annotated = summary.pareto_frontier(points)
        dominated = next(
            point for point in annotated if point["variant"] == "dominated"
        )
        self.assertFalse(dominated["pareto_optimal"])
        self.assertEqual(dominated["dominated_by"], ["dominant"])

    def _write_complete_smoke_fixture(self, root: Path) -> None:
        campaign_digest = runner.campaign_policy_digest(
            self.config, production=False
        )
        schedule = [
            task
            for task in runner.build_schedule(self.config)
            if task["phase"] == "measured"
        ]
        correctness_schedule = runner.build_correctness_schedule(self.config)
        timed: list[dict[str, Any]] = []
        for task in schedule:
            workload = self.workloads[task["workload"]]
            variant = self.variants[task["variant"]]
            elapsed = {
                "vendor_dense": 100.0,
                "exact_sparse": (
                    150.0 if task["workload"] == "random" else 50.0
                ),
                "f9999_sparse": 45.0,
                "f99_sparse": 40.0,
                "f95_sparse": 35.0,
                "f90_sparse": 30.0,
            }[task["variant"]]
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
                elapsed_ns=elapsed,
                peak_bytes=1024 if task["variant"] == "vendor_dense" else 512,
                persistent_bytes=(
                    768 if task["variant"] == "vendor_dense" else 256
                ),
                circuit_digest=(
                    "sha256:"
                    + runner.short_digest(
                        {
                            "workload": task["workload"],
                            "seed": task["instance_seed"],
                        }
                    ).ljust(64, "0")
                ),
            )
            metrics = runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.TIMED_ROLE,
            )
            timed.append(
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": campaign_digest,
                    **task,
                    "role": runner.TIMED_ROLE,
                    "record": record,
                    "metrics": metrics,
                    "invocation": {},
                }
            )
        correctness: list[dict[str, Any]] = []
        for task in correctness_schedule:
            workload = self.workloads[task["workload"]]
            variant = self.variants[task["variant"]]
            record = fake_execution(
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
                elapsed_ns=120.0,
                peak_bytes=1024 if task["variant"] == "vendor_dense" else 512,
                persistent_bytes=(
                    768 if task["variant"] == "vendor_dense" else 256
                ),
                circuit_digest=(
                    "sha256:"
                    + runner.short_digest(
                        {
                            "workload": task["workload"],
                            "seed": task["instance_seed"],
                        }
                    ).ljust(64, "0")
                ),
            )
            metrics = runner.validate_execution_record(
                record,
                self.config,
                workload,
                variant,
                task,
                role=runner.CORRECTNESS_ROLE,
            )
            correctness.append(
                {
                    "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                    "campaign_policy_history":
                        runner.CAMPAIGN_POLICY_HISTORY,
                    "campaign_policy_digest": campaign_digest,
                    **task,
                    "role": runner.CORRECTNESS_ROLE,
                    "record": record,
                    "metrics": metrics,
                    "invocation": {},
                }
            )
        runner.atomic_write_json(
            root / "records.json",
            {
                "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                "campaign_policy_history": runner.CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": campaign_digest,
                "timed": timed,
                "correctness_replay": correctness,
            },
        )
        axes = runner.effective_axes(self.config, production=False)
        runner.atomic_write_json(
            root / "effective-config.json",
            {
                "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                "experiment": self.config["experiment"],
                "source_config_sha256": runner.sha256(self.config_path),
                "campaign_policy_history": runner.CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": campaign_digest,
                "production": False,
                **axes,
                "timed_schedule_records": 108,
                "correctness_schedule_records": 36,
            },
        )
        (root / "thermal").mkdir(parents=True)
        runner.atomic_write_json(
            root / "thermal" / "qualification.json",
            {
                "schema_version": 1,
                "final": True,
                "qualification": "exploratory_only",
                "reasons": ["fixture"],
            },
        )
        runner.atomic_write_json(
            root / "manifest.json",
            {
                "schema_version": runner.ARTIFACT_SCHEMA_VERSION,
                "experiment": self.config["experiment"],
                "status": "complete",
                "production": False,
                "qualification": "exploratory_only",
                "qualification_sha256": runner.sha256(
                    root / "thermal" / "qualification.json"
                ),
                "source_config_sha256": runner.sha256(self.config_path),
                "effective_config_sha256": runner.sha256(
                    root / "effective-config.json"
                ),
                "campaign_policy_history":
                    runner.CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": campaign_digest,
                "execution_policy_digest_inventory":
                    runner.execution_policy_inventory(
                        [*timed, *correctness]
                    ),
                "execution_policy_digest_inventory_sha256":
                    hashlib.sha256(
                        runner.canonical_bytes(
                            runner.execution_policy_inventory(
                                [*timed, *correctness]
                            )
                        )
                    ).hexdigest(),
                "campaign_execution_policy_binding_digest":
                    runner.execution_policy_binding_digest(
                        campaign_digest,
                        runner.execution_policy_inventory(
                            [*timed, *correctness]
                        ),
                    ),
                "budgeted_projection_mode":
                    axes["budgeted_projection_mode"],
                "minimum_avoided_block_gate_uses":
                    axes["minimum_avoided_block_gate_uses"],
                "minimum_retained_mass":
                    axes["minimum_retained_mass"],
                "approximation_interval":
                    axes["approximation_interval"],
                "budgeted_approximation_publication":
                    axes["budgeted_approximation_publication"],
                "primary_charged_time_field":
                    axes["primary_charged_time_field"],
                "instance_seeds": [41],
                "thermal_blocks": [0],
                "warmup_iterations": 1,
                "measured_repetitions": 2,
                "expected_timed_records": 72,
                "timed_records": 72,
                "expected_correctness_records": 36,
                "correctness_records": 36,
                "failure_records": 0,
                "timer_accuracy_separation": (
                    "timed_unverified_then_timer_external_per_gate_cpu_dense_"
                    "and_final_distribution_observable_replay"
                ),
            },
        )
        runner.write_raw_hash_manifest(root)

    def test_complete_fixture_preserves_negative_results_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_smoke_fixture(root)
            result = summary.summarize(root, self.config_path)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["claim_qualification"], "exploratory_only")
            self.assertEqual(len(result["groups"]), 36)
            self.assertTrue(
                result["timing_charge_authority"][
                    "speedup_uses_primary_charged_time"
                ]
            )
            self.assertEqual(
                result["timing_charge_authority"][
                    "primary_charged_time_excludes"
                ],
                list(runner.PRIMARY_CHARGED_TIME_EXCLUSIONS),
            )
            self.assertEqual(
                result["timing_charge_authority"][
                    "budgeted_finalization_requirement"
                ],
                "one_explicit_queued_tail_completion_fence_per_nonempty_"
                "invocation",
            )
            exact = next(
                group
                for group in result["groups"]
                if group["workload"] == "heavy_tail_monomial"
                and group["variant"] == "exact_sparse"
            )
            self.assertAlmostEqual(
                exact["vendor_speedup_geomean"],
                110.0 / 60.0,
            )
            cell = exact["per_seed_thermal_block"][0]
            self.assertEqual(
                cell[runner.PRIMARY_CHARGED_TIME_FIELD]["p50"],
                60.0,
            )
            self.assertEqual(
                cell[runner.EXECUTION_TIME_FIELD]["p50"],
                50.0,
            )
            self.assertEqual(
                cell[
                    runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD
                ]["p50"],
                10.0,
            )
            budgeted = next(
                group
                for group in result["groups"]
                if group["workload"] == "heavy_tail_monomial"
                and group["variant"] == "f99_sparse"
            )
            self.assertEqual(
                budgeted["timed_metrics"]["finalization_actions"]["p50"],
                1.0,
            )
            for group in result["groups"]:
                for field in (
                    "computational_basis_probability_total_variation_distance",
                    "max_single_qubit_z_expectation_error",
                    "hamming_weight_expectation_error",
                ):
                    self.assertEqual(
                        group[field]["samples"],
                        len(
                            runner.effective_axes(
                                self.config, production=False
                            )["instance_seeds"]
                        ),
                    )
            tex_generator.validate_evidence(result, root)
            rendered = tex_generator.render(result)
            self.assertIn(
                r"\newcommand{\FidelitySmokeTimedRecords}{72}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\FidelitySmokeRandomExactSpeedup}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\FidelitySmokeApproxSpeedupMin}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\FidelitySmokeAffineFourNinesSpeedup}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\FidelitySmokeWitnessDecisions}",
                rendered,
            )
            tier_table = tex_generator.render_summary_table(result)
            self.assertIn(
                r"Workload & \multicolumn{3}{c}{Exact sparse}",
                tier_table,
            )
            self.assertIn(
                r"F99.99--F90 speedups",
                tier_table,
            )
            self.assertIn(
                r"\label{tab:fidelity-smoke}",
                tier_table,
            )
            self.assertIn("Affine F99.99/F99/F95/F90", tier_table)
            full_matrix = tex_generator.render_tier_matrix_artifact(result)
            self.assertIn(
                r"Tier & Heavy-tail & Affine rev.",
                full_matrix,
            )
            self.assertIn("Tier & QFT & Random", full_matrix)
            self.assertNotIn(r"\label{tab:fidelity-smoke}", full_matrix)
            slowdowns = result["negative_results_preserved"]["slowdowns"]
            self.assertTrue(
                any(
                    point["workload"] == "random"
                    and point["variant"] == "exact_sparse"
                    for point in slowdowns
                )
            )
            (root / "records.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "raw hash mismatch"):
                summary.verify_raw_hash_manifest(root)

    def test_tex_evidence_rejects_raw_mutation_and_unlisted_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_smoke_fixture(root)
            result = summary.summarize(root, self.config_path)
            tex_generator.validate_evidence(result, root)

            records_path = root / "records.json"
            original = records_path.read_bytes()
            records_path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "raw hash mismatch"):
                tex_generator.validate_evidence(result, root)
            records_path.write_bytes(original)

            unlisted = root / "unlisted.json"
            unlisted.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "raw hash manifest file set differs"
            ):
                tex_generator.validate_evidence(result, root)
            unlisted.unlink()

            # The manifest explicitly permits temporary writer files.
            (root / "allowed.tmp").write_text("in progress\n", encoding="utf-8")
            tex_generator.validate_evidence(result, root)

    def test_tex_evidence_rejects_summary_and_manifest_rebinding(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_smoke_fixture(root)
            result = summary.summarize(root, self.config_path)

            rebound = {
                **result,
                "raw_hash_aggregate_sha256": "0" * 64,
            }
            with self.assertRaisesRegex(
                ValueError, "not bound to this raw hash aggregate"
            ):
                tex_generator.validate_evidence(rebound, root)

            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["measured_repetitions"] = 3
            runner.atomic_write_json(manifest_path, manifest)
            runner.write_raw_hash_manifest(root)
            rebound["raw_hash_aggregate_sha256"] = json.loads(
                (root / "raw-hash-manifest.json").read_text(encoding="utf-8")
            )["aggregate_sha256"]
            with self.assertRaisesRegex(
                ValueError, "repetition count differs"
            ):
                tex_generator.validate_evidence(rebound, root)

    def test_tex_evidence_rejects_unwitnessed_budgeted_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_smoke_fixture(root)
            result = summary.summarize(root, self.config_path)
            records_path = root / "records.json"
            records = json.loads(records_path.read_text(encoding="utf-8"))
            budgeted = next(
                item
                for item in records["timed"]
                if item["variant"] == "f99_sparse"
            )
            budgeted["record"]["structural_false_zero_measurement"] = (
                "not_applicable_no_structural_zero_deletion"
            )
            runner.atomic_write_json(records_path, records)
            runner.write_raw_hash_manifest(root)
            result["raw_hash_aggregate_sha256"] = json.loads(
                (root / "raw-hash-manifest.json").read_text(encoding="utf-8")
            )["aggregate_sha256"]
            with self.assertRaisesRegex(
                ValueError, "lacks authoritative independent witness"
            ):
                tex_generator.validate_evidence(result, root)

    def test_dry_run_seals_schedule_and_raw_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "raw"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(
                        REPOSITORY_ROOT
                        / "scripts"
                        / "run_fidelity_frontier.py"
                    ),
                    "--config",
                    str(self.config_path),
                    "--output-dir",
                    str(output),
                    "--dry-run",
                ],
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "dry_run")
            summary.verify_raw_hash_manifest(output)
            self.assertEqual(
                len(runner.load_jsonl(output / "schedule.jsonl")),
                manifest["schedule_records"],
            )

    def test_c9_q22_heavy_tail_config_is_fully_crossed(self) -> None:
        path = (
            REPOSITORY_ROOT
            / "configs"
            / "experiments"
            / "jetson-fidelity-frontier-q22-heavy-tail.json"
        )
        config = runner.load_config(path)
        axes = runner.effective_axes(config, production=True)
        workloads = runner.effective_workloads(
            config, production=True
        )
        self.assertEqual(axes["instance_seeds"], [41, 73, 107, 149, 193])
        self.assertEqual(axes["thermal_blocks"], [0, 1, 2, 3, 4])
        self.assertEqual(axes["warmup_iterations"], 10)
        self.assertEqual(axes["measured_repetitions"], 100)
        self.assertEqual(axes["repetition_scope"], "per_seed_thermal_block")
        self.assertEqual(
            (
                workloads[0]["qubits"],
                workloads[0]["depth"],
                workloads[0]["active_qubits"],
            ),
            (22, 192, 14),
        )
        schedule = runner.build_schedule(config, production=True)
        replay = runner.build_correctness_schedule(
            config, production=True
        )
        self.assertEqual(len(schedule), 16_500)
        self.assertEqual(
            sum(item["phase"] == "warmup" for item in schedule),
            1_500,
        )
        self.assertEqual(
            sum(item["phase"] == "measured" for item in schedule),
            15_000,
        )
        self.assertEqual(len(replay), 30)
        measured_cells = {
            (
                item["instance_seed"],
                item["thermal_block"],
                item["variant"],
            )
            for item in schedule
            if item["phase"] == "measured"
        }
        self.assertEqual(len(measured_cells), 5 * 5 * 6)
        for cell in measured_cells:
            self.assertEqual(
                sum(
                    item["phase"] == "measured"
                    and (
                        item["instance_seed"],
                        item["thermal_block"],
                        item["variant"],
                    )
                    == cell
                    for item in schedule
                ),
                100,
            )
        smoke = runner.effective_workloads(
            config, production=False
        )[0]
        self.assertEqual(
            (smoke["qubits"], smoke["depth"], smoke["active_qubits"]),
            (8, 16, 8),
        )
        self.assertEqual(
            config["correctness_replay"]["verification_backend"],
            "cpu_reference",
        )
        self.assertIs(
            config["correctness_replay"]["verify_each_gate"], True
        )
        self.assertEqual(
            config["correctness_replay"]["verification_mode"],
            runner.CORRECTNESS_VERIFICATION_MODE,
        )
        self.assertEqual(
            config["budgeted_projection_mode"],
            "mass_epoch_scoped",
        )
        self.assertEqual(
            config["minimum_avoided_block_gate_uses"], 256
        )
        self.assertEqual(
            config["hardened_evidence"]["collector_executable"],
            "/usr/bin/tegrastats",
        )

    def test_telemetry_join_requires_timed_and_replay_roles(self) -> None:
        intervals = [
            {
                "task_id": "timed-a",
                "role": runner.TIMED_ROLE,
                "qualification_required": True,
                "thermal_epoch": 0,
                "started_at_utc": "2026-07-26T00:00:00Z",
                "completed_at_utc": "2026-07-26T00:00:00Z",
                "started_at_monotonic_ns": 200_000_000,
                "completed_at_monotonic_ns": 250_000_000,
            },
            {
                "task_id": "replay:a",
                "role": runner.CORRECTNESS_ROLE,
                "qualification_required": True,
                "thermal_epoch": runner.REPLAY_THERMAL_EPOCH,
                "started_at_utc": "2026-07-26T00:00:01Z",
                "completed_at_utc": "2026-07-26T00:00:01Z",
                "started_at_monotonic_ns": 600_000_000,
                "completed_at_monotonic_ns": 650_000_000,
            },
        ]
        samples = [
            {
                "record_type": "tegrastats_sample",
                "sample_index": index,
                "thermal_epoch": epoch,
                "captured_at_monotonic_ns": timestamp,
            }
            for index, epoch, timestamp in (
                (0, 0, 100_000_000),
                (1, 0, 300_000_000),
                (2, runner.REPLAY_THERMAL_EPOCH, 500_000_000),
                (3, runner.REPLAY_THERMAL_EPOCH, 700_000_000),
            )
        ]
        joined = runner.join_intervals_with_roles(
            intervals,
            samples,
            interval_ms=runner.TELEMETRY_INTERVAL_MS,
        )
        self.assertEqual(
            {item["role"] for item in joined},
            {runner.TIMED_ROLE, runner.CORRECTNESS_ROLE},
        )
        self.assertTrue(
            all(
                item["telemetry_join_status"] == "covered"
                for item in joined
            )
        )
        with self.assertRaisesRegex(
            ValueError, "measured/replay telemetry join is incomplete"
        ):
            runner.join_intervals_with_roles(
                intervals[:1],
                samples,
                interval_ms=runner.TELEMETRY_INTERVAL_MS,
            )
        merged = [
            {
                **samples[0],
                "jetson_sysfs_observation": {
                    "source_status": "complete",
                    "missing_clock_fields": [],
                },
            }
        ]
        runner.validate_telemetry_samples(merged)
        merged[0]["jetson_sysfs_observation"][
            "missing_clock_fields"
        ] = ["gpu"]
        with self.assertRaisesRegex(
            ValueError, "lacks merged sysfs evidence"
        ):
            runner.validate_telemetry_samples(merged)

    def test_source_cleanliness_cannot_relabel_hardware(self) -> None:
        hardware = {
            "status": "PASS",
            "qualification": "claim_qualified",
            "reasons": [],
        }
        dirty_source = {
            "status": "FAIL",
            "clean": False,
            "reasons": ["source_worktree_dirty_or_unknown"],
        }
        decision = runner.derive_promotion_decision(
            production=True,
            hardware=hardware,
            source=dirty_source,
            complete_timed=True,
            complete_replay=True,
            failures=[],
        )
        self.assertEqual(hardware["status"], "PASS")
        self.assertFalse(decision["paper_promotion_eligible"])
        self.assertEqual(
            decision["reasons"], ["source_clean"]
        )
        self.assertTrue(
            decision["hardware_qualification_is_independent"]
        )

    def test_failure_checkpoint_preserves_invocation_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            error = runner.InvocationError(
                "synthetic failure",
                {
                    "returncode": 17,
                    "command": ["/sealed/sparseq-run", "--help"],
                    "stdout": "negative result stdout",
                    "stderr": "negative result stderr",
                    "partial_result_bytes": "{\"status\":\"FAIL\"}\n",
                },
            )
            runner._failure(
                root,
                [],
                identity={"task_id": "failed-cell"},
                role=runner.TIMED_ROLE,
                error=error,
                campaign_policy_digest_value=DIGEST_A,
            )
            envelope = json.loads(
                (root / "failure-checkpoint.json").read_text(
                    encoding="utf-8"
                )
            )
            evidence = envelope["records"][0][
                "invocation_evidence"
            ]
            self.assertEqual(evidence["returncode"], 17)
            self.assertIn("negative result", evidence["stdout"])
            self.assertIn("negative result", evidence["stderr"])
            runner.verify_raw_hash_manifest_local(root)

    def test_final_verifier_rejects_legacy_unsealed_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_complete_smoke_fixture(root)
            with self.assertRaisesRegex(
                ValueError,
                "final manifest is not sealed and complete",
            ):
                runner.verify_sealed_campaign(root)

    def test_atomic_artifact_publication_refuses_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sealed.json"
            runner.atomic_write_bytes_new(path, b"first\n")
            with self.assertRaisesRegex(
                ValueError, "refusing to replace artifact"
            ):
                runner.atomic_write_bytes_new(path, b"second\n")
            self.assertEqual(path.read_bytes(), b"first\n")

    def test_sealed_manifest_recovers_published_hardlink_temporary(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner.write_raw_hash_manifest(root)
            manifest = root / "manifest.json"
            runner.atomic_write_bytes_new(manifest, b"sealed\n")
            stale = root / ".manifest.json.interrupted.tmp"
            stale.hardlink_to(manifest)

            report = runner.recover_interrupted_campaign(
                root,
                campaign_policy_digest_value=DIGEST_A,
            )

            self.assertEqual(report["status"], "clean")
            self.assertFalse(stale.exists())
            self.assertEqual(manifest.read_bytes(), b"sealed\n")
            runner.verify_raw_hash_manifest_local(root)

            unrelated = root / ".manifest.json.unrelated.tmp"
            unrelated.write_bytes(b"different\n")
            with self.assertRaisesRegex(
                ValueError,
                "sealed campaign contains an active recovery transaction",
            ):
                runner.recover_interrupted_campaign(
                    root,
                    campaign_policy_digest_value=DIGEST_A,
                )
            self.assertTrue(unrelated.exists())

    def test_resume_artifact_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "campaign.json"
            platform = root / "platform.json"
            binary = root / "sparseq-run"
            config.write_bytes(b"config-v1\n")
            platform.write_bytes(b"platform-v1\n")
            binary.write_bytes(b"binary-v1\n")
            dependency_path = (
                root / "artifacts" / "dependencies.json"
            )
            runner.atomic_write_json(
                dependency_path,
                {"libraries": []},
            )
            artifacts = {
                name: {
                    "source_path": str(path.resolve()),
                    "sha256": runner.sha256(path),
                }
                for name, path in (
                    ("config", config),
                    ("platform", platform),
                    ("binary", binary),
                )
            }
            artifacts["sources"] = [
                {
                    "source_path": str(
                        (REPOSITORY_ROOT / relative).resolve()
                    ),
                    "sha256": runner.sha256(
                        REPOSITORY_ROOT / relative
                    ),
                }
                for relative in runner.ARTIFACT_SOURCE_FILES
            ]
            tegrastats = {
                "requested_path": "/usr/bin/tegrastats",
                "resolved_path": "/usr/bin/tegrastats",
                "sha256": "0" * 64,
                "bytes": 1,
                "device": 1,
                "inode": 1,
                "mode": 0o755,
                "uid": 0,
                "gid": 0,
                "mtime_ns": 1,
            }
            artifacts["tegrastats"] = tegrastats
            artifacts["runtime_dependencies"] = {
                "path": dependency_path.relative_to(root).as_posix(),
                "sha256": runner.sha256(dependency_path),
            }
            with mock.patch.object(
                runner,
                "trusted_tegrastats_identity",
                return_value=tegrastats,
            ):
                runner.verify_external_artifact_drift(
                    artifacts,
                    output_dir=root,
                    config_path=config,
                    platform=platform,
                    binary=binary,
                )
                binary.write_bytes(b"binary-v2\n")
                with self.assertRaisesRegex(
                    ValueError,
                    "resume binary source drift detected",
                ):
                    runner.verify_external_artifact_drift(
                        artifacts,
                        output_dir=root,
                        config_path=config,
                        platform=platform,
                        binary=binary,
                    )

    def test_q22_dry_run_is_no_clobber(self) -> None:
        config = (
            REPOSITORY_ROOT
            / "configs"
            / "experiments"
            / "jetson-fidelity-frontier-q22-heavy-tail.json"
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "raw"
            command = [
                sys.executable,
                str(
                    REPOSITORY_ROOT
                    / "scripts"
                    / "run_fidelity_frontier.py"
                ),
                "--config",
                str(config),
                "--output-dir",
                str(output),
                "--production",
                "--dry-run",
            ]
            first = subprocess.run(
                command,
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["schedule_records"], 16_500)
            self.assertEqual(
                manifest["correctness_schedule_records"], 30
            )
            second = subprocess.run(
                command,
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(second.returncode, 0)
            self.assertIn(
                "refusing to overwrite output directory",
                second.stderr,
            )
            runner.verify_raw_hash_manifest_local(output)


if __name__ == "__main__":
    unittest.main()
