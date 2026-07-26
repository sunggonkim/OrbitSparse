from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "scheme_isolation",
    ROOT / "scripts" / "run_scheme_isolation.py",
)
assert SPEC is not None and SPEC.loader is not None
scheme = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scheme)


class SchemeIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = scheme.load_config(
            ROOT
            / "configs"
            / "experiments"
            / "jetson-scheme-isolation-smoke.json"
        )
        cls.workload = cls.config["workloads"][0]

    def variant(self, variant_id: str) -> dict:
        return next(
            value
            for value in self.config["variants"]
            if value["id"] == variant_id
        )

    def fake_reference_density_trace(self, gates: int) -> dict:
        logical_blocks = 16
        tier_blocks = {
            "exact": 4,
            "f9999": 4,
            "f99": 3,
            "f95": 2,
            "f90": 1,
        }
        return {
            "schema_version": 1,
            "scope": (
                "timer_external_post_gate_cpu_dense_reference_physical_"
                "block_mass_concentration"
            ),
            "role": (
                "one_step_exact_reference_descriptive_oracle_"
                "headroom_only"
            ),
            "deletion_authority": "none",
            "realized_performance": False,
            "block_coordinate_system":
                "post_layout_physical_state_index_high_bits",
            "nonfinite_policy": "fail_closed",
            "block_bits": 6,
            "logical_blocks": logical_blocks,
            "gate_count": gates,
            "evidence_elapsed_ns": 10.0,
            "gates": [
                {
                    "gate_index": gate_index,
                    "exact_nonzero_blocks": tier_blocks["exact"],
                    "exact_nonzero_block_ratio":
                        tier_blocks["exact"] / logical_blocks,
                    "sorted_nonzero_block_payload_digest":
                        "sha256:" + f"{gate_index + 301:064x}",
                    "tiers": [
                        {
                            "contract_id": contract_id,
                            "target_squared_fidelity_numerator":
                                numerator,
                            "target_squared_fidelity_denominator":
                                denominator,
                            "k_f": tier_blocks[contract_id],
                            "rho_f":
                                tier_blocks[contract_id]
                                / logical_blocks,
                        }
                        for contract_id, numerator, denominator
                        in scheme.REFERENCE_DENSITY_TIERS
                    ],
                }
                for gate_index in range(gates)
            ],
        }

    def fake_record(
        self,
        variant_id: str,
        *,
        role: str = scheme.TIMED,
        shadow_admission: bool = True,
        commit_deletion: bool = True,
    ) -> dict:
        variant = self.variant(variant_id)
        gates = int(self.workload["expected_gates"])
        numerator, denominator = scheme.CONTRACTS[
            variant["accuracy_contract"]
        ]
        record = {
            "schema_version": 1,
            "record_type": "run",
            "status": "PASS",
            "termination_reason": None,
            "backend": variant["backend"],
            "benchmark": self.workload["builtin"],
            "precision": "fp64",
            "qubits": 10,
            "requested_depth": self.workload["depth"],
            "requested_active_qubits": 0,
            "requested_epochs": 0,
            "seed": 41,
            "block_bits": 6,
            "wire_layout": "identity",
            "wire_layout_digest": "sha256:" + "1" * 64,
            "wire_layout_logical_to_physical": list(range(10)),
            "gate_schedule": "identity",
            "numerical_contract": "accumulated-v1",
            "accuracy_contract_id": variant["accuracy_contract"],
            "accuracy_receipt_schema_version":
                scheme.ACCURACY_RECEIPT_SCHEMA_VERSION,
            "accuracy_composition_rule":
                scheme.ACCURACY_COMPOSITION_RULE,
            "accuracy_contract_target_squared_fidelity_numerator":
                numerator,
            "accuracy_contract_target_squared_fidelity_denominator":
                denominator,
            "accuracy_contract_target_squared_fidelity":
                numerator / denominator,
            "accuracy_contract_trace_distance_budget": (
                scheme.TRACE_DISTANCE_BUDGETS[
                    variant["accuracy_contract"]
                ]
            ),
            "accuracy_contract_rounding_policy":
                scheme.ACCURACY_ROUNDING_POLICY,
            "accuracy_contract_deliberate_deletion_allowed":
                variant["accuracy_contract"] != "exact",
            "fidelity_definition":
                "normalized_squared_state_overlap",
            "achieved_final_fidelity_semantics":
                "final_normalized_squared_state_overlap",
            "fidelity_semantics": (
                "minimum_normalized_squared_state_overlap_across_validated_"
                "gate_prefixes_and_final_comparisons"
            ),
            "measured_squared_fidelity_physical_minimum": 0.0,
            "measured_squared_fidelity_physical_maximum": 1.0,
            "measured_squared_fidelity_roundoff_policy": (
                "finite_absolute_boundary_slack_then_endpoint_"
                "normalization_v1"
            ),
            "measured_squared_fidelity_roundoff_absolute_slack":
                2.0e-12,
            "relative_l2_tolerance": 1.0e-12,
            "norm_drift_tolerance": 1.0e-12,
            "elapsed_ns": 90.0,
            "wire_layout_preprocessing_elapsed_ns": 4.0,
            "gate_schedule_preprocessing_elapsed_ns": 6.0,
            "elapsed_ns_including_layout_preprocessing": 94.0,
            "transformation_preprocessing_elapsed_ns": 10.0,
            "elapsed_ns_including_transformation_preprocessing": 100.0,
            "backend_timed_region_ns": 80.0,
            "backend_timed_region_scope":
                scheme.BACKEND_TIMED_REGION_SCOPE,
            "timing_scope": (
                scheme.TIMED_WALL_SCOPE
                if role == scheme.TIMED
                else scheme.CORRECTNESS_WALL_SCOPE
            ),
            "finalization_actions": 0,
            "finalization_elapsed_ns": 0.0,
            "peak_allocated_bytes": 4096,
            "structural_zero_decisions":
                0 if variant["scheme"] == "A0" else 2,
            "structural_false_zero_events": 0,
            "structural_zero_authority": (
                "not_applicable"
                if variant["scheme"] == "A0"
                else "exact_candidate_payload_witness"
            ),
            "structural_false_zero_measurement": (
                "not_applicable_no_structural_zero_deletion"
                if variant["scheme"] == "A0"
                else (
                    "backend_internal_prepublication_exact_candidate_"
                    "payload_witness"
                )
            ),
            "gates_applied": gates,
            "gate_trace_reserve": gates,
            "max_deferred_monomial_actions": 1024,
            "certified_support_fast_path": True,
            "internal_all_active_direct_commit": True,
            "external_all_active_direct_commit": True,
            "external_diagonal_support_fast_path": True,
            "gate_scratch_reuse": True,
            "deferred_monomial_epoch": True,
            "affine_phase_compiler": False,
            "block_phase_frame": True,
            "active_id_orbit_planner": False,
            "sorted_inverse_publication_fast_path": True,
            "gate_traces": [
                {
                    "gate_index": gate_index,
                    "active_blocks": 1,
                    "active_block_ratio": 1.0 / 16.0,
                    "allocated_bytes": 1024,
                    "elapsed_ns": 80.0 / gates,
                    "zero_estimator_prediction_valid": False,
                    "zero_estimator_observation_valid": False,
                    "zero_estimator_observations": 0,
                    "zero_estimator_elapsed_ns": 0.0,
                    "predicted_candidate_zero_block_ratio": None,
                    "observed_candidate_zero_block_ratio": None,
                    "estimator_authority": "disabled",
                    "estimator_model_maturity": None,
                    "structural_zero_authority": (
                        "not_applicable"
                        if variant["scheme"] == "A0"
                        else "exact_candidate_payload_witness"
                    ),
                    "structural_zero_decisions": (
                        0
                        if variant["scheme"] == "A0" or gate_index != 0
                        else 2
                    ),
                    "structural_false_zero_events": 0,
                }
                for gate_index in range(gates)
            ],
            "circuit_digest":
                "fnv1a64-canonical-v1:" + "a" * 16,
            "circuit_semantic_digest": "sha256:" + "2" * 64,
            "execution_circuit_digest":
                "fnv1a64-canonical-v1:" + "a" * 16,
            "execution_circuit_semantic_digest":
                "sha256:" + "2" * 64,
            "scheduled_logical_circuit_digest":
                "fnv1a64-canonical-v1:" + "a" * 16,
            "platform": "jetson-thor",
            "platform_digest": "fnv1a64:" + "d" * 16,
            "git_sha": "0123456789ab",
            "version": "0.1.0",
            "hostname": "jetson",
            "failure_backend_fence_status": None,
            "failure_elapsed_includes_backend_fence": None,
            "failure_wall_elapsed_ns": None,
            "failure_wall_elapsed_scope": None,
            "primary_timing_comparable": True,
            "build_flags": (
                "C++20;-Wall;-Wextra;-Werror;"
                f"core_fingerprint={'1' * 64};"
                f"cuda_fingerprint={'2' * 64};"
                f"cuquantum_fingerprint={'3' * 64}"
            ),
            "compiled_cuda_architectures": "110",
            "cuda_runtime_version": 13000,
            "cuda_driver_version": 13000,
            "gpu_name": "NVIDIA Thor",
            "gpu_compute_capability": "11.0",
            "gpu_global_memory_bytes": 128 * 1024**3,
            "cuquantum_version": "cuStateVec 1.14.0",
            "storage_read_bytes": 0,
            "storage_write_bytes": 0,
            "mpi_bytes": 0,
            "mpi_version": None,
            "calibration_digest": None,
            "trace_orbit_activity": role == scheme.CORRECTNESS,
            "trace_nonzero_amplitudes": role == scheme.CORRECTNESS,
            "zero_estimator_shadow": False,
            "zero_estimator_evaluation_scope": "disabled",
            "zero_estimator_predictions": 0,
            "zero_estimator_observations": 0,
            "zero_estimator_total_elapsed_ns": 0.0,
            "zero_estimator_prequential_mae": None,
            "zero_estimator_prequential_rmse": None,
            "execution_policy_digest": "sha256:" + "a" * 64,
            "execution_policy_digest_algorithm": "sha256",
            "execution_policy_digest_scope":
                scheme.STATE_EVOLUTION_POLICY_DIGEST_SCOPE,
            "observer_evidence_policy_digest": "sha256:" + "8" * 64,
            "observer_evidence_policy_digest_algorithm": "sha256",
            "observer_evidence_policy_digest_scope":
                scheme.OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE,
            "approximation_selection_witness_requested": (
                role == scheme.CORRECTNESS
                and variant["backend"]
                == "block_sparse_budgeted_cuda"
            ),
            "approximation_selection_witness_scope": (
                scheme.SELECTION_WITNESS_SCOPE
                if role == scheme.CORRECTNESS
                and variant["backend"]
                == "block_sparse_budgeted_cuda"
                else "not_requested"
            ),
        }
        if role == scheme.TIMED:
            record.update(
                {
                    "verification_mode": "none",
                    "verified_each_gate": False,
                    "verified_gate_count": 0,
                    "verified_final_state": False,
                    "verification_requested": False,
                    "final_state_verification_requested": False,
                    "verification_backend": None,
                    "final_state_evidence_requested": False,
                    "final_state_evidence_scope": "not_requested",
                    "accuracy_validated": False,
                    "accuracy_scope": "not_computed",
                    "achieved_final_fidelity": None,
                    "achieved_final_fidelity_squared": None,
                    "final_state_digest": None,
                    "relative_l2": None,
                    "norm_drift": None,
                    "fidelity": None,
                    "final_state_semantic_digest": None,
                    "exact_support_digest": None,
                    "computational_basis_probability_total_variation_distance":
                        None,
                    "max_single_qubit_z_expectation_error": None,
                    "hamming_weight_expectation_error": None,
                    "final_state_observables_validated": False,
                    "final_state_observable_comparison_scope":
                        "not_computed",
                    "per_gate_state_digest_trace": [],
                    "per_gate_state_digest_trace_requested": False,
                    "per_gate_state_digest_trace_count": 0,
                    "per_gate_state_digest_trace_scope":
                        "not_requested",
                    "per_gate_state_digest_trace_elapsed_ns": 0.0,
                    "per_gate_state_digest_trace_excluded_from_primary_timing":
                        True,
                    "final_state_amplitudes": None,
                    "final_state_export_elapsed_ns": None,
                    "final_state_digest_elapsed_ns": None,
                    "final_state_layout_restore_elapsed_ns": None,
                    "exact_support_amplitudes": None,
                    "final_state_finite": None,
                    "final_state_digest_method": None,
                    "final_state_semantic_digest_method": None,
                    "exact_support_digest_method": None,
                }
            )
        else:
            record.update(
                {
                    "verification_mode":
                        "per_gate_cpu_dense_and_final_state_differential",
                    "verified_each_gate": True,
                    "verified_gate_count": gates,
                    "verified_final_state": True,
                    "verification_requested": True,
                    "final_state_verification_requested": True,
                    "verification_backend": "cpu_reference",
                    "accuracy_scope":
                        "per_gate_cpu_dense_differential",
                    "final_state_evidence_requested": True,
                    "final_state_evidence_scope":
                        "post_timer_backend_export_and_host_digest",
                    "accuracy_validated": True,
                    "achieved_final_fidelity": 1.0,
                    "achieved_final_fidelity_squared": 1.0,
                    "final_state_digest": "sha256:" + "e" * 64,
                    "final_state_semantic_digest":
                        "sha256:" + "d" * 64,
                    "exact_support_digest": "sha256:" + "f" * 64,
                    "exact_support_amplitudes": 4,
                    "final_state_finite": True,
                    "final_state_amplitudes": 1 << 10,
                    "final_state_export_elapsed_ns": 2.0,
                    "final_state_digest_elapsed_ns": 1.0,
                    "final_state_layout_restore_elapsed_ns": 0.0,
                    "final_state_digest_method":
                        scheme.FINAL_STATE_DIGEST_METHOD,
                    "final_state_semantic_digest_method":
                        scheme.FINAL_STATE_SEMANTIC_DIGEST_METHOD,
                    "exact_support_digest_method":
                        scheme.EXACT_SUPPORT_DIGEST_METHOD,
                    "relative_l2": 0.0,
                    "relative_l2_tolerance": 1.0e-12,
                    "norm_drift": 0.0,
                    "norm_drift_tolerance": 1.0e-12,
                    "fidelity": 1.0,
                    "computational_basis_probability_total_variation_distance":
                        0.0,
                    "max_single_qubit_z_expectation_error": 0.0,
                    "hamming_weight_expectation_error": 0.0,
                    "final_state_observables_validated": True,
                    "final_state_observable_comparison_scope": (
                        "post_timer_normalized_computational_basis_"
                        "probabilities"
                    ),
                    "observer_evidence_policy_digest":
                        "sha256:" + "9" * 64,
                    "per_gate_state_digest_trace": [
                        {
                            "gate_index": gate_index,
                            "final_state_digest": (
                                "sha256:" + "e" * 64
                                if gate_index == gates - 1
                                else "sha256:"
                                + f"{gate_index + 1:064x}"
                            ),
                            "final_state_semantic_digest": (
                                "sha256:" + "d" * 64
                                if gate_index == gates - 1
                                else "sha256:"
                                + f"{gate_index + 101:064x}"
                            ),
                            "exact_support_digest": (
                                "sha256:" + "f" * 64
                                if gate_index == gates - 1
                                else "sha256:"
                                + f"{gate_index + 201:064x}"
                            ),
                            "exact_support_amplitudes": 4,
                            "final_state_finite": True,
                            "state_amplitudes": 1 << 10,
                            "digest_elapsed_ns": 1.0,
                            "evidence_elapsed_ns": 2.0,
                        }
                        for gate_index in range(gates)
                    ],
                    "per_gate_state_digest_trace_requested": True,
                    "per_gate_state_digest_trace_count": gates,
                    "per_gate_state_digest_trace_scope":
                        scheme.PER_GATE_STATE_DIGEST_TRACE_SCOPE,
                    "per_gate_state_digest_trace_elapsed_ns":
                        2.0 * gates,
                    "per_gate_state_digest_trace_excluded_from_primary_timing":
                        True,
                    "reference_block_mass_concentration_trace":
                        self.fake_reference_density_trace(gates),
                }
            )
        if variant["backend"] != "block_sparse_budgeted_cuda":
            record.update(
                {
                    "approximation_policy_name": None,
                    "approximation_receipts": None,
                    "approximation_shadow_receipts": None,
                    "approximation_selection_witnesses": None,
                    "approximation_selection_witness_count": None,
                    "approximation_shadow_selection_witnesses": None,
                    "approximation_shadow_selection_witness_count": None,
                    "cuda_budgeted_pruning_counters": None,
                    "cuda_budgeted_active_blocks": None,
                    "cuda_budgeted_logical_blocks": None,
                }
            )
            return record

        shadow = variant["scheme"] in {"A2", "A3"}
        a2 = variant["scheme"] == "A2"
        is_commit = variant["scheme"] == "A4"
        actual_receipts = 1 if is_commit and commit_deletion else 0
        shadow_receipts = (
            1 if variant["scheme"] == "A3" and shadow_admission else 0
        )
        policy_digest = "fnv1a64x4-v1:" + "c" * 64
        receipt = {
            "schema_version": scheme.ACCURACY_RECEIPT_SCHEMA_VERSION,
            "receipt_id": 1,
            "gate_index": 2,
            "operation_index": 2,
            "pre_semantic_generation": 2,
            "post_semantic_generation": 3,
            "contract_id": variant["accuracy_contract"],
            "method": "block_retained_mass",
            "policy_digest": policy_digest,
            "policy_digest_algorithm": "fnv1a64x4-v1",
            "candidate_pre_norm2_lower": 1.0,
            "removed_norm2_upper": 0.000001,
            "removed_mass_fraction_upper": 0.0000011,
            "local_overlap_abs_lower": 0.999998,
            "local_fidelity_squared_lower": 0.999998,
            "trace_distance_debit_upper": 0.0011,
            "cumulative_debit_before": 0.0,
            "cumulative_debit_after": 0.0011,
        }
        receipts = []
        if actual_receipts:
            receipts.append(dict(receipt))
        shadow_receipt_array = (
            [dict(receipt)] if shadow_receipts else []
        )
        witness = {
            "schema_version": 1,
            "receipt_id": 1,
            "gate_index": 2,
            "operation_index": 2,
            "pre_semantic_generation": 2,
            "policy_digest": policy_digest,
            "policy_digest_algorithm": "fnv1a64x4-v1",
            "approximately_deleted_logical_block_count": 1,
            "selection_digest": "sha256:" + "6" * 64,
            "selection_digest_algorithm": "sha256",
            "selection_digest_scope": scheme.SELECTION_DIGEST_SCOPE,
            "receipt_selection_binding_digest": "",
            "receipt_selection_binding_digest_algorithm": "sha256",
            "receipt_selection_binding_semantics": (
                "receipt_coordinates_and_policy_digest_plus_selected_"
                "logical_block_count_and_digest_not_full_receipt_"
                "numeric_fields"
            ),
            "receipt_selection_binding_digest_scope":
                scheme.SELECTION_BINDING_DIGEST_SCOPE,
        }
        witness["receipt_selection_binding_digest"] = (
            scheme.recompute_selection_binding_digest(witness)
        )
        actual_witnesses = (
            [dict(witness)]
            if role == scheme.CORRECTNESS and actual_receipts
            else []
        )
        shadow_witnesses = (
            [dict(witness)]
            if role == scheme.CORRECTNESS and shadow_receipts
            else []
        )
        mode = str(variant["approximation_publication"])
        record.update(
            {
                "execution_policy_digest_scope":
                    scheme.STATE_EVOLUTION_POLICY_DIGEST_SCOPE,
                "finalization_actions": 1,
                "finalization_elapsed_ns": 1.0,
                "backend_timed_region_ns": 81.0,
                "approximation_policy_name": "retained-mass",
                "approximation_publication_mode":
                    scheme.PUBLICATION_RECORD[mode],
                "approximation_deletion_authority": (
                    "none_exact_contract"
                    if a2
                    else scheme.PUBLICATION_AUTHORITY[mode]
                ),
                "shadow_trajectory_role": (
                    scheme.SHADOW_TRAJECTORY_ROLE
                    if shadow
                    else None
                ),
                "approximation_policy_digest": policy_digest,
                "approximation_policy_digest_algorithm":
                    "fnv1a64x4-v1",
                "approximation_policy_digest_scope":
                    scheme.CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2,
                "approximation_experiment_policy_digest":
                    "sha256:" + "9" * 64,
                "approximation_experiment_policy_digest_algorithm":
                    "sha256",
                "approximation_policy_config": {
                    "accuracy_receipt_schema_version":
                        scheme.ACCURACY_RECEIPT_SCHEMA_VERSION,
                    "accuracy_composition_rule":
                        scheme.ACCURACY_COMPOSITION_RULE,
                    "accuracy_contract_target_squared_fidelity_numerator":
                        numerator,
                    "accuracy_contract_target_squared_fidelity_denominator":
                        denominator,
                    "accuracy_contract_rounding_policy":
                        scheme.ACCURACY_ROUNDING_POLICY,
                    "minimum_retained_mass": 0.0,
                    "block_l2_threshold": 0.0,
                    "approximation_interval": 1,
                    "gate_scratch_reuse": True,
                    "budgeted_projection_mode": "fixed_scoped",
                    "gate_scratch_reuse_effective": False,
                    "minimum_avoided_block_gate_uses": 0,
                    "budgeted_signed_monomial_fast_path": True,
                    "budgeted_support_only_fast_path": True,
                    "projection_opportunities": [],
                    "block_bits": 6,
                    "precision": "fp64",
                    "wire_layout": "identity",
                    "numerical_contract": "accumulated-v1",
                    "approximation_publication_mode":
                        scheme.PUBLICATION_RECORD[mode],
                },
                "approximation_receipt_count": actual_receipts,
                "approximation_receipts": receipts,
                "approximation_cumulative_debit":
                    0.0011 if actual_receipts else 0.0,
                "approximation_semantic_generation": gates,
                "approximation_selection_witness_count":
                    len(actual_witnesses),
                "approximation_selection_witnesses":
                    actual_witnesses,
                "approximation_shadow_receipt_count":
                    shadow_receipts if shadow else None,
                "approximation_shadow_receipts":
                    shadow_receipt_array if shadow else None,
                "approximation_shadow_cumulative_debit":
                    (
                        0.0011
                        if shadow_receipts
                        else (0.0 if shadow else None)
                    ),
                "approximation_shadow_semantic_generation":
                    gates if shadow else None,
                "approximation_shadow_selection_witness_count":
                    len(shadow_witnesses),
                "approximation_shadow_selection_witnesses":
                    shadow_witnesses,
                "structural_zero_authority":
                    "exact_candidate_payload_witness",
                "structural_false_zero_measurement": (
                    "backend_internal_prepublication_exact_candidate_"
                    "payload_witness"
                ),
                "cuda_budgeted_pruning_counters": {
                    "mass_measurements": (
                        0 if a2 else gates
                    ),
                    "support_only_scans": 2 if a2 else 0,
                    "support_only_candidate_blocks":
                        4 if a2 else 0,
                    "exact_contract_commits": gates if a2 else 0,
                    "projection_points": (
                        0 if a2 else gates
                    ),
                    "device_radix_sorts": (
                        1
                        if actual_receipts or shadow_receipts
                        else 0
                    ),
                    "approximation_commits": actual_receipts,
                    "approximately_deleted_blocks": actual_receipts,
                    "exact_zero_blocks_deleted": 2,
                    "device_compactions": 1,
                    "device_renormalizations": actual_receipts,
                    "shadow_projection_attempts": (
                        gates if variant["scheme"] == "A3" else 0
                    ),
                    "shadow_admissions": shadow_receipts,
                    "shadow_publication_vetoes": shadow_receipts,
                    "shadow_proposed_approximately_deleted_blocks":
                        shadow_receipts,
                    "shadow_no_delete_exact_commits":
                        gates if shadow else 0,
                    "shadow_restore_passes": shadow_receipts,
                    "shadow_restore_host_scalar_bytes":
                        64 if shadow_receipts else 0,
                    "shadow_restore_elapsed_ns":
                        5.0 if shadow_receipts else 0.0,
                    "shadow_restore_device_kernel_launches":
                        2 * shadow_receipts,
                    "structural_zero_witnessed_decisions": 2,
                    "structural_false_zero_vetoes": 0,
                    "structural_zero_witness_payload_bytes_read": 512,
                    "host_scalar_bytes": 64,
                    "pruning_payload_bytes_read": 2048,
                    "pruning_payload_bytes_written": 1024,
                    "projection_workspace_peak_bytes": 4096,
                    "logical_publication_spare_bytes_retired": 512,
                },
                "cuda_budgeted_active_blocks": 1,
                "cuda_budgeted_logical_blocks": 16,
            }
        )
        return record

    def validate(self, record: dict, variant_id: str) -> dict:
        return scheme.validate_record(
            record,
            self.config,
            self.workload,
            self.variant(variant_id),
            seed=41,
            role=scheme.TIMED,
            context=variant_id,
        )

    def test_config_has_fixed_ladder_and_position_balance(self) -> None:
        self.assertEqual(len(self.config["variants"]), 11)
        self.assertEqual(self.config["block_bits"], 6)
        orders = [
            scheme.balanced_variant_order(
                index, self.config["campaign_seed"]
            )
            for index in range(self.config["measured_rounds"])
        ]
        expected = {
            variant["id"] for variant in self.config["variants"]
        }
        self.assertTrue(all(set(order) == expected for order in orders))
        for position in range(11):
            self.assertEqual(
                {order[position] for order in orders},
                expected,
            )
        schedule = scheme.build_schedule(
            self.config, include_warmup=False
        )
        validation = scheme.validate_position_balanced_square(
            self.config, schedule
        )
        self.assertTrue(
            validation[
                "each_variant_occupies_each_position_once_per_cell"
            ]
        )
        self.assertTrue(
            validation["each_round_contains_every_variant_once"]
        )
        self.assertEqual(
            [
                task["variant_id"]
                for task in schedule[: len(self.config["variants"])]
            ],
            scheme.balanced_variant_order(
                0, self.config["campaign_seed"]
            ),
        )
        self.assertNotEqual(
            scheme.balanced_variant_order(
                0, self.config["campaign_seed"]
            ),
            scheme.balanced_variant_order(
                0, self.config["campaign_seed"] + 1
            ),
        )

    def test_cmake_cache_contract_is_explicit_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            custatevec_root = root / "cuquantum"
            custatevec_root.mkdir()
            cache_path = root / "CMakeCache.txt"
            policy = self.config["source_policy"]
            tools = policy["tool_paths"]
            entries = {
                "CMAKE_GENERATOR": "Ninja",
                "CMAKE_BUILD_TYPE": "Release",
                "CMAKE_CUDA_ARCHITECTURES": "110",
                "SPARSEQ_ENABLE_CUDA": "ON",
                "SPARSEQ_ENABLE_CUQUANTUM": "ON",
                "SPARSEQ_BUILD_TESTS": "ON",
                "SPARSEQ_BUILD_BENCHMARKS": "ON",
                "CUSTATEVEC_ROOT": str(custatevec_root),
                "CMAKE_COMMAND": tools["cmake"],
                "CMAKE_CTEST_COMMAND": tools["ctest"],
                "CMAKE_MAKE_PROGRAM": tools["ninja"],
                "CMAKE_CXX_COMPILER": tools["cxx"],
                "CMAKE_CUDA_COMPILER": tools["cuda"],
                "CMAKE_CUDA_HOST_COMPILER": tools["cxx"],
                "Python3_EXECUTABLE": tools["python"],
                "PKG_CONFIG_EXECUTABLE": tools["pkg_config"],
                "CMAKE_LINKER": tools["linker"],
                "CMAKE_AR": tools["archiver"],
                "CMAKE_RANLIB": tools["ranlib"],
                **policy["cmake_cache_contract"],
            }
            cache_path.write_text(
                "\n".join(
                    f"{key}:STRING={value}"
                    for key, value in entries.items()
                )
                + "\n",
                encoding="utf-8",
            )
            cache = scheme.parse_cmake_cache(cache_path)
            observed = scheme.validate_cmake_cache_contract(
                cache,
                source_policy=policy,
                custatevec_root=custatevec_root,
            )
            self.assertEqual(observed["CMAKE_BUILD_TYPE"], "Release")
            changed = copy.deepcopy(cache)
            changed["CMAKE_BUILD_TYPE"]["value"] = "Debug"
            with self.assertRaisesRegex(
                ValueError, "CMake cache differs"
            ):
                scheme.validate_cmake_cache_contract(
                    changed,
                    source_policy=policy,
                    custatevec_root=custatevec_root,
                )
            for key in policy["cmake_cache_contract"]:
                changed = copy.deepcopy(cache)
                changed[key]["value"] = (
                    "-O0 -fno-inline"
                    if not policy["cmake_cache_contract"][key]
                    else ""
                )
                with self.subTest(key=key):
                    with self.assertRaisesRegex(
                        ValueError, "CMake cache differs"
                    ):
                        scheme.validate_cmake_cache_contract(
                            changed,
                            source_policy=policy,
                            custatevec_root=custatevec_root,
                        )

    def test_ctest_junit_requires_exact_inventory_and_no_skip(
        self,
    ) -> None:
        expected = ["alpha", "beta"]

        def write_junit(
            path: Path,
            *,
            names: list[str] = expected,
            tests: int = 2,
            failures: int = 0,
            errors: int = 0,
            disabled: int = 0,
            skipped: int = 0,
            status: str = "run",
            child: str | None = None,
        ) -> None:
            child_xml = f"<{child}/>" if child is not None else ""
            cases = "".join(
                f'<testcase name="{name}" status="{status}">'
                f"{child_xml}</testcase>"
                for name in names
            )
            path.write_text(
                (
                    f'<testsuite tests="{tests}" failures="{failures}" '
                    f'errors="{errors}" disabled="{disabled}" '
                    f'skipped="{skipped}">{cases}</testsuite>'
                ),
                encoding="utf-8",
            )

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ctest.xml"
            write_junit(path)
            observed = scheme.validate_junit_evidence(
                path, expected_test_names=expected
            )
            self.assertTrue(observed["all_status_run"])
            attacks = (
                {"names": ["alpha", "gamma"]},
                {"status": "notrun"},
                {"skipped": 1},
                {"disabled": 1},
                {"child": "failure"},
                {"child": "error"},
                {"child": "skipped"},
            )
            for attack in attacks:
                write_junit(path, **attack)
                with self.subTest(attack=attack), self.assertRaisesRegex(
                    ValueError, "JUnit"
                ):
                    scheme.validate_junit_evidence(
                        path, expected_test_names=expected
                    )

    def test_materialized_build_evidence_is_portable_and_read_only(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "build"
            source_dir.mkdir()
            cache = source_dir / "CMakeCache.txt"
            junit = source_dir / "ctest.xml"
            attestation = source_dir / "attestation.json"
            cache.write_text("cache\n", encoding="utf-8")
            junit.write_text("<testsuite/>\n", encoding="utf-8")
            attestation.write_text("{}\n", encoding="utf-8")
            output = root / "raw"
            (output / "attested-inputs").mkdir(parents=True)
            build_attestation = {
                "evidence_files": [
                    {
                        "label": "cmake-cache",
                        "identity": scheme.file_identity(cache),
                    },
                    {
                        "label": "ctest-junit",
                        "identity": scheme.file_identity(junit),
                    },
                ],
                "attestation_identity":
                    scheme.file_identity(attestation),
            }
            materialized = scheme.materialize_build_evidence(
                output, build_attestation
            )
            self.assertTrue(
                scheme.validate_materialized_build_evidence(
                    output, materialized
                )
            )
            manifest = materialized["manifest"]
            self.assertEqual(len(manifest["files"]), 3)
            for item in manifest["files"]:
                self.assertFalse(Path(item["path"]).is_absolute())
                copied = output / item["path"]
                self.assertEqual(os.stat(copied).st_mode & 0o222, 0)
                self.assertNotIn("inode", item)
                self.assertNotIn("device", item)
            copied_cache = output / next(
                item["path"]
                for item in manifest["files"]
                if item["label"] == "cmake-cache"
            )
            os.chmod(copied_cache, 0o644)
            copied_cache.write_text("tampered\n", encoding="utf-8")
            os.chmod(copied_cache, 0o444)
            with self.assertRaisesRegex(
                ValueError, "changed"
            ):
                scheme.validate_materialized_build_evidence(
                    output, materialized
                )
            cache.write_text("mutated\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "changed before copy"
            ):
                other_output = root / "raw-two"
                (other_output / "attested-inputs").mkdir(parents=True)
                scheme.materialize_build_evidence(
                    other_output, build_attestation
                )

    def test_position_balance_rejects_round_and_position_attacks(
        self,
    ) -> None:
        schedule = scheme.build_schedule(
            self.config, include_warmup=False
        )
        missing_variant = copy.deepcopy(schedule)
        missing_variant.pop(0)
        with self.assertRaisesRegex(ValueError, "task count differs"):
            scheme.validate_position_balanced_square(
                self.config, missing_variant
            )

        duplicate_position = copy.deepcopy(schedule)
        first_cell_round = [
            task
            for task in duplicate_position
            if task["workload_id"] == self.workload["id"]
            and task["seed"] == self.config["instance_seeds"][0]
            and task["round"] == 0
        ]
        first_cell_round[1]["position"] = first_cell_round[0]["position"]
        with self.assertRaisesRegex(ValueError, "launch positions differ"):
            scheme.validate_position_balanced_square(
                self.config, duplicate_position
            )

        broken_occupancy = copy.deepcopy(schedule)
        cell_tasks = [
            task
            for task in broken_occupancy
            if task["workload_id"] == self.workload["id"]
            and task["seed"] == self.config["instance_seeds"][0]
        ]
        round_zero = {
            int(task["position"]): task
            for task in cell_tasks
            if task["round"] == 0
        }
        round_one = {
            int(task["position"]): task
            for task in cell_tasks
            if task["round"] == 1
        }
        round_zero[0]["variant_id"], round_zero[1]["variant_id"] = (
            round_zero[1]["variant_id"],
            round_zero[0]["variant_id"],
        )
        round_one[0]["variant_id"], round_one[1]["variant_id"] = (
            round_one[1]["variant_id"],
            round_one[0]["variant_id"],
        )
        with self.assertRaisesRegex(
            ValueError, "does not occupy every launch position once"
        ):
            scheme.validate_position_balanced_square(
                self.config, broken_occupancy
            )

    def test_contract_budget_requires_canonical_binary64_value(self) -> None:
        for contract in ("exact", "f9999", "f99", "f95", "f90"):
            variant_id = (
                "a2_exact_shadow_no_delete"
                if contract == "exact"
                else f"a3_{contract}_shadow_no_delete"
            )
            canonical = scheme.TRACE_DISTANCE_BUDGETS[contract]
            with self.subTest(contract=contract, direction="over"):
                mutated = self.fake_record(variant_id)
                mutated[
                    "accuracy_contract_trace_distance_budget"
                ] = math.nextafter(canonical, math.inf)
                with self.assertRaisesRegex(
                    ValueError, "accuracy contract authority"
                ):
                    self.validate(mutated, variant_id)
            if canonical > 0.0:
                with self.subTest(contract=contract, direction="under"):
                    mutated = self.fake_record(variant_id)
                    mutated[
                        "accuracy_contract_trace_distance_budget"
                    ] = math.nextafter(canonical, 0.0)
                    with self.assertRaisesRegex(
                        ValueError, "accuracy contract authority"
                    ):
                        self.validate(mutated, variant_id)

    def test_commands_separate_timer_and_publication_boundaries(
        self,
    ) -> None:
        output = Path("/tmp/scheme.json")
        platform = Path("/tmp/platform.json")
        binary = Path("/tmp/sparseq-run")
        a2 = scheme.command_for(
            binary,
            platform,
            self.config,
            self.workload,
            self.variant("a2_exact_shadow_no_delete"),
            seed=41,
            role=scheme.TIMED,
            output=output,
        )
        self.assertIn("--approximation-publication", a2)
        self.assertEqual(
            a2[a2.index("--approximation-publication") + 1],
            "shadow-no-delete",
        )
        self.assertIn("--no-verify-each-gate", a2)
        self.assertIn("--no-final-state-evidence", a2)
        self.assertNotIn("--approximation-selection-witness", a2)
        self.assertNotIn("--per-gate-state-digest-trace", a2)

        a4 = scheme.command_for(
            binary,
            platform,
            self.config,
            self.workload,
            self.variant("a4_f90_commit"),
            seed=41,
            role=scheme.CORRECTNESS,
            output=output,
        )
        self.assertEqual(
            a4[a4.index("--approximation-publication") + 1],
            "commit",
        )
        self.assertIn("--verify-each-gate", a4)
        self.assertIn("--final-state-evidence", a4)
        self.assertIn("--approximation-selection-witness", a4)
        self.assertIn("--per-gate-state-digest-trace", a4)
        dense = scheme.command_for(
            binary,
            platform,
            self.config,
            self.workload,
            self.variant("a0_vendor_dense"),
            seed=41,
            role=scheme.TIMED,
            output=output,
        )
        self.assertNotIn("--approximation-publication", dense)
        self.assertNotIn("--approximation-selection-witness", dense)

    def test_a2_a3_a4_mechanism_invariants(self) -> None:
        a2_id = "a2_exact_shadow_no_delete"
        a3_id = "a3_f90_shadow_no_delete"
        a4_id = "a4_f90_commit"
        self.assertEqual(
            self.validate(
                self.fake_record(a2_id), a2_id
            )["mechanism"]["mass_measurements"],
            0,
        )
        self.assertEqual(
            self.validate(
                self.fake_record(a3_id), a3_id
            )["mechanism"]["shadow_admissions"],
            1,
        )
        self.assertEqual(
            self.validate(
                self.fake_record(a4_id), a4_id
            )["mechanism"][
                "actual_approximately_deleted_blocks"
            ],
            1,
        )

        mutated = self.fake_record(a2_id)
        mutated["cuda_budgeted_pruning_counters"][
            "mass_measurements"
        ] = 1
        with self.assertRaisesRegex(ValueError, "A2 exact wrapper"):
            self.validate(mutated, a2_id)

        mutated = self.fake_record(a2_id)
        mutated["cuda_budgeted_pruning_counters"][
            "exact_contract_commits"
        ] = 5
        with self.assertRaisesRegex(ValueError, "A2 exact wrapper"):
            self.validate(mutated, a2_id)

        mutated = self.fake_record(a3_id)
        mutated["cuda_budgeted_pruning_counters"][
            "approximately_deleted_blocks"
        ] = 1
        with self.assertRaisesRegex(ValueError, "changed the published"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a3_id)
        mutated["cuda_budgeted_pruning_counters"][
            "shadow_publication_vetoes"
        ] = 0
        with self.assertRaisesRegex(ValueError, "A3 shadow"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a3_id)
        mutated["cuda_budgeted_pruning_counters"][
            "shadow_restore_passes"
        ] = 0
        with self.assertRaisesRegex(ValueError, "A3 shadow"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a3_id)
        mutated["approximation_shadow_receipts"][0][
            "policy_digest"
        ] = "fnv1a64x4-v1:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "receipt 0 identity"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a3_id)
        mutated["approximation_shadow_receipts"][0][
            "pre_semantic_generation"
        ] = 1
        with self.assertRaisesRegex(ValueError, "semantic chain"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a3_id)
        mutated["approximation_receipts"] = list(
            mutated["approximation_shadow_receipts"]
        )
        mutated["approximation_receipt_count"] = 1
        mutated["approximation_cumulative_debit"] = 0.0011
        with self.assertRaisesRegex(ValueError, "changed the published"):
            self.validate(mutated, a3_id)

        mutated = self.fake_record(a4_id)
        mutated["approximation_receipt_count"] = 0
        with self.assertRaisesRegex(ValueError, "receipt array"):
            self.validate(mutated, a4_id)

    def test_primary_time_charges_transformation_planning(self) -> None:
        variant_id = "a0_vendor_dense"
        record = self.fake_record(variant_id)
        metric = self.validate(record, variant_id)
        self.assertEqual(metric["raw_execution_ns"], 90.0)
        self.assertEqual(
            metric["transformation_preprocessing_ns"], 10.0
        )
        self.assertEqual(metric["charged_execution_ns"], 100.0)
        record["elapsed_ns_including_transformation_preprocessing"] = 90.0
        with self.assertRaisesRegex(ValueError, "charged time"):
            self.validate(record, variant_id)
        for field, value in (
            ("wire_layout_preprocessing_elapsed_ns", 5.0),
            ("gate_schedule_preprocessing_elapsed_ns", 7.0),
            ("elapsed_ns_including_layout_preprocessing", 95.0),
        ):
            record = self.fake_record(variant_id)
            record[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "charged time"
            ):
                self.validate(record, variant_id)

    def test_correctness_rejects_impossible_fidelity(self) -> None:
        variant_id = "a4_f90_commit"
        variant = self.variant(variant_id)
        for field in (
            "achieved_final_fidelity",
            "achieved_final_fidelity_squared",
            "fidelity",
        ):
            record = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            record[field] = 2.0
            with self.subTest(field=field), self.assertRaises(ValueError):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"impossible-{field}",
                )
        aliases_differ = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        aliases_differ["achieved_final_fidelity"] = 0.95
        with self.assertRaisesRegex(ValueError, "accuracy evidence"):
            scheme.validate_record(
                aliases_differ,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="fidelity-aliases-differ",
            )
        worst_above_final = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        worst_above_final["achieved_final_fidelity"] = 0.95
        worst_above_final["achieved_final_fidelity_squared"] = 0.95
        worst_above_final["fidelity"] = 0.96
        with self.assertRaisesRegex(ValueError, "accuracy evidence"):
            scheme.validate_record(
                worst_above_final,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="worst-fidelity-above-final",
            )
        inflated_tolerance = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        inflated_tolerance["relative_l2_tolerance"] = 100.0
        inflated_tolerance["norm_drift_tolerance"] = 100.0
        inflated_tolerance["relative_l2"] = 99.0
        inflated_tolerance["norm_drift"] = 99.0
        with self.assertRaisesRegex(
            ValueError, "registered.*envelope"
        ):
            scheme.validate_record(
                inflated_tolerance,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="inflated-numerical-tolerance",
            )
        impossible_support = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        impossible_support["exact_support_amplitudes"] = 2**80
        impossible_support["per_gate_state_digest_trace"][-1][
            "exact_support_amplitudes"
        ] = 2**80
        with self.assertRaisesRegex(
            ValueError, "exact support amplitudes"
        ):
            scheme.validate_record(
                impossible_support,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="impossible-support",
            )

    def test_observable_errors_are_bound_to_state_accuracy(self) -> None:
        exact_id = "a0_vendor_dense"
        impossible_tv = self.fake_record(
            exact_id, role=scheme.CORRECTNESS
        )
        impossible_tv[
            "computational_basis_probability_total_variation_distance"
        ] = 1.0
        impossible_tv["max_single_qubit_z_expectation_error"] = 2.0
        impossible_tv["hamming_weight_expectation_error"] = 10.0
        with self.assertRaisesRegex(
            ValueError, "observable errors contradict"
        ):
            scheme.validate_record(
                impossible_tv,
                self.config,
                self.workload,
                self.variant(exact_id),
                seed=41,
                role=scheme.CORRECTNESS,
                context="impossible-observable-tv",
            )

        approximate_id = "a4_f99_commit"
        for field, value in (
            ("max_single_qubit_z_expectation_error", 1.0),
            ("hamming_weight_expectation_error", 2.0),
        ):
            record = self.fake_record(
                approximate_id, role=scheme.CORRECTNESS
            )
            record["achieved_final_fidelity"] = 0.99
            record["achieved_final_fidelity_squared"] = 0.99
            record["fidelity"] = 0.99
            record[
                "computational_basis_probability_total_variation_distance"
            ] = 0.1
            record[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "observable errors contradict"
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    self.variant(approximate_id),
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"impossible-observable-{field}",
                )

    def test_pass_verification_state_machine_is_fail_closed(self) -> None:
        timed_id = "a0_vendor_dense"
        for field, value in (
            ("primary_timing_comparable", False),
            ("failure_backend_fence_status", "injected"),
            ("failure_elapsed_includes_backend_fence", False),
            ("failure_wall_elapsed_ns", 1.0),
            ("failure_wall_elapsed_scope", "injected"),
            ("final_state_verification_requested", True),
            ("accuracy_scope", "injected"),
            ("final_state_evidence_scope", "injected"),
            ("final_state_observable_comparison_scope", "injected"),
        ):
            record = self.fake_record(timed_id)
            record[field] = value
            with self.subTest(role="timed", field=field):
                with self.assertRaises(ValueError):
                    self.validate(record, timed_id)

        correctness_id = "a4_f90_commit"
        variant = self.variant(correctness_id)
        for field, value in (
            ("verification_requested", False),
            ("final_state_verification_requested", False),
            ("accuracy_scope", "not_computed"),
            ("final_state_evidence_scope", "not_requested"),
            (
                "final_state_observable_comparison_scope",
                "not_computed",
            ),
        ):
            record = self.fake_record(
                correctness_id, role=scheme.CORRECTNESS
            )
            record[field] = value
            with self.subTest(role="correctness", field=field):
                with self.assertRaises(ValueError):
                    scheme.validate_record(
                        record,
                        self.config,
                        self.workload,
                        variant,
                        seed=41,
                        role=scheme.CORRECTNESS,
                        context=f"state-machine-{field}",
                    )

    def test_budgeted_density_aliases_bind_geometry_and_last_trace(
        self,
    ) -> None:
        variant_id = "a4_f90_commit"
        variant = self.variant(variant_id)
        for mutate in ("logical", "active", "trace"):
            record = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            if mutate == "logical":
                record["cuda_budgeted_logical_blocks"] = 999
            elif mutate == "active":
                record["cuda_budgeted_active_blocks"] = 2
            else:
                record["gate_traces"][-1]["active_blocks"] = 2
                record["gate_traces"][-1]["active_block_ratio"] = 2 / 16
            with self.subTest(mutate=mutate), self.assertRaisesRegex(
                ValueError, "budgeted density aliases"
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"density-alias-{mutate}",
                )
        for mutate in ("zero-blocks", "zero-memory"):
            record = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            if mutate == "zero-blocks":
                for trace in record["gate_traces"]:
                    trace["active_blocks"] = 0
                    trace["active_block_ratio"] = 0.0
                record["cuda_budgeted_active_blocks"] = 0
            else:
                record["peak_allocated_bytes"] = 0
                for trace in record["gate_traces"]:
                    trace["allocated_bytes"] = 0
            with self.subTest(mutate=mutate), self.assertRaises(
                ValueError
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"density-memory-{mutate}",
                )

    def test_role_binds_selection_witness_request_and_scope(self) -> None:
        variant_id = "a3_f99_shadow_no_delete"
        variant = self.variant(variant_id)
        for role in (scheme.TIMED, scheme.CORRECTNESS):
            record = self.fake_record(variant_id, role=role)
            record["approximation_selection_witness_requested"] = (
                not record["approximation_selection_witness_requested"]
            )
            record["approximation_selection_witness_scope"] = (
                scheme.SELECTION_WITNESS_SCOPE
                if record["approximation_selection_witness_requested"]
                else "not_requested"
            )
            with self.subTest(role=role), self.assertRaisesRegex(
                ValueError, "witness request/scope"
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=role,
                    context=f"witness-role-{role}",
                )

    def test_gate_count_is_preregistered_and_cross_variant_bound(
        self,
    ) -> None:
        variant_id = "a4_f90_commit"
        record = self.fake_record(variant_id)
        record["gates_applied"] = 1
        record["gate_trace_reserve"] = 1
        record["gate_traces"] = record["gate_traces"][:1]
        with self.assertRaisesRegex(ValueError, "preregistered"):
            self.validate(record, variant_id)
        records = {
            variant["id"]: self.fake_record(variant["id"])
            for variant in self.config["variants"]
        }
        records[variant_id]["gates_applied"] += 1
        with self.assertRaisesRegex(ValueError, "gates_applied"):
            scheme.validate_same_cell_identity(
                records, context="cross-variant-gate-count"
            )

    def test_selection_witnesses_are_correctness_only_and_receipt_bound(
        self,
    ) -> None:
        variant_id = "a3_f99_shadow_no_delete"
        variant = self.variant(variant_id)
        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        scheme.validate_record(
            correctness,
            self.config,
            self.workload,
            variant,
            seed=41,
            role=scheme.CORRECTNESS,
            context="correctness-selection-witness",
        )

        missing = copy.deepcopy(correctness)
        missing["approximation_shadow_selection_witnesses"] = []
        with self.assertRaisesRegex(
            ValueError, "witness count differs from receipts"
        ):
            scheme.validate_record(
                missing,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="missing-selection-witness",
            )

        mismatched = copy.deepcopy(correctness)
        mismatched["approximation_shadow_selection_witnesses"][0][
            "operation_index"
        ] = 3
        with self.assertRaisesRegex(
            ValueError, "receipt identity differs"
        ):
            scheme.validate_record(
                mismatched,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="mismatched-selection-witness",
            )

        for field, value in (
            ("selection_digest", "sha256:" + "0" * 64),
            ("approximately_deleted_logical_block_count", 2),
            (
                "receipt_selection_binding_digest",
                "sha256:" + "0" * 64,
            ),
        ):
            corrupted = copy.deepcopy(correctness)
            corrupted["approximation_shadow_selection_witnesses"][0][
                field
            ] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "digest evidence is invalid"
            ):
                scheme.validate_record(
                    corrupted,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"corrupted-{field}",
                )

        timed = self.fake_record(variant_id)
        timed["approximation_shadow_selection_witness_count"] = 1
        timed["approximation_shadow_selection_witnesses"] = [
            copy.deepcopy(
                correctness["approximation_shadow_selection_witnesses"][0]
            )
        ]
        with self.assertRaisesRegex(
            ValueError, "timed run contains correctness-only witnesses"
        ):
            self.validate(timed, variant_id)

    def test_selection_binding_rejects_unprefixed_digest(self) -> None:
        record = self.fake_record(
            "a3_f99_shadow_no_delete",
            role=scheme.CORRECTNESS,
        )
        witness = copy.deepcopy(
            record["approximation_shadow_selection_witnesses"][0]
        )
        witness["selection_digest"] = witness[
            "selection_digest"
        ].removeprefix("sha256:")
        with self.assertRaisesRegex(
            ValueError, "selection binding selection digest is invalid"
        ):
            scheme.recompute_selection_binding_digest(witness)

    def test_per_gate_state_digest_trace_is_fail_closed(self) -> None:
        variant_id = "a2_exact_shadow_no_delete"
        variant = self.variant(variant_id)
        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        missing = copy.deepcopy(correctness)
        missing["per_gate_state_digest_trace"] = []
        missing["per_gate_state_digest_trace_count"] = 0
        with self.assertRaisesRegex(
            ValueError, "absent or incomplete"
        ):
            scheme.validate_record(
                missing,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="missing-state-digest-trace",
            )

        density_mismatch = copy.deepcopy(correctness)
        density_mismatch["gate_traces"][0]["active_block_ratio"] = 0.5
        with self.assertRaisesRegex(
            ValueError, "density differs from counts"
        ):
            scheme.validate_record(
                density_mismatch,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="density-trace-mismatch",
            )

        unbound_final = copy.deepcopy(correctness)
        unbound_final["per_gate_state_digest_trace"][-1][
            "final_state_digest"
        ] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(
            ValueError, "does not bind final state evidence"
        ):
            scheme.validate_record(
                unbound_final,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context="unbound-state-digest-trace",
            )

        record = self.fake_record(variant_id)
        record["timing_scope"] = "ambiguous"
        with self.assertRaisesRegex(ValueError, "timing scope"):
            self.validate(record, variant_id)

    def test_state_evidence_cardinality_timing_and_role_are_bound(
        self,
    ) -> None:
        variant_id = "a2_exact_shadow_no_delete"
        variant = self.variant(variant_id)
        mutations = (
            ("final_state_amplitudes", 512),
            (
                "per_gate_state_digest_trace_elapsed_ns",
                2.0 * int(self.workload["expected_gates"]) + 1.0,
            ),
            (
                "per_gate_state_digest_trace_excluded_from_primary_timing",
                False,
            ),
        )
        for field, value in mutations:
            record = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            record[field] = value
            with self.subTest(field=field), self.assertRaises(
                ValueError
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"invalid-{field}",
                )

        for field, value in (
            ("state_amplitudes", 512),
            ("final_state_finite", False),
            ("digest_elapsed_ns", 3.0),
            ("evidence_elapsed_ns", 0.5),
        ):
            record = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            record["per_gate_state_digest_trace"][0][field] = value
            with self.subTest(per_gate_field=field), self.assertRaises(
                ValueError
            ):
                scheme.validate_record(
                    record,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"invalid-per-gate-{field}",
                )

        timed = self.fake_record(variant_id)
        timed["final_state_amplitudes"] = 1 << 10
        with self.assertRaisesRegex(ValueError, "timed run contains"):
            self.validate(timed, variant_id)
        for field, value in (
            ("exact_support_amplitudes", 5),
            ("final_state_finite", True),
            ("final_state_digest_method", "fake"),
            ("final_state_semantic_digest_method", "fake"),
            ("exact_support_digest_method", "fake"),
        ):
            timed = self.fake_record(variant_id)
            timed[field] = value
            with self.subTest(timed_field=field), self.assertRaisesRegex(
                ValueError, "timed run contains"
            ):
                self.validate(timed, variant_id)

        for field in (
            "final_state_digest_method",
            "final_state_semantic_digest_method",
            "exact_support_digest_method",
        ):
            correctness = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            correctness[field] = "fake"
            with self.subTest(
                correctness_field=field
            ), self.assertRaisesRegex(
                ValueError, "final accuracy evidence"
            ):
                scheme.validate_record(
                    correctness,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.CORRECTNESS,
                    context=f"invalid-{field}",
                )

    def test_runtime_and_circuit_provenance_are_fail_closed(self) -> None:
        variant_id = "a1_exact_sparse"
        mutations = (
            (
                "wire_layout_logical_to_physical",
                [1, 0, *range(2, 10)],
            ),
            ("wire_layout_digest", "1" * 64),
            ("circuit_digest", "sha256:" + "1" * 64),
            (
                "execution_circuit_digest",
                "fnv1a64-canonical-v1:invalid",
            ),
            (
                "scheduled_logical_circuit_digest",
                "fnv1a64-canonical-v1:" + "f" * 16,
            ),
            ("circuit_semantic_digest", "sha256:invalid"),
            (
                "execution_circuit_semantic_digest",
                "sha256:" + "f" * 64,
            ),
            ("platform_digest", "sha256:" + "1" * 64),
            ("git_sha", "0123456789abcdef"),
            ("compiled_cuda_architectures", "native"),
            ("cuda_runtime_version", 0),
            ("cuda_driver_version", 12_000),
            ("gpu_name", "different-gpu"),
            ("gpu_compute_capability", "8.0"),
            ("gpu_global_memory_bytes", 0),
            ("cuquantum_version", "unknown"),
        )
        for field, value in mutations:
            record = self.fake_record(variant_id)
            record[field] = value
            with self.subTest(field=field), self.assertRaises(
                ValueError
            ):
                self.validate(record, variant_id)

        record = self.fake_record(variant_id)
        record["build_flags"] = record["build_flags"].replace(
            ";cuquantum_fingerprint=" + "3" * 64, ""
        )
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            self.validate(record, variant_id)

    def test_single_gpu_in_memory_isolation_rejects_confounders(
        self,
    ) -> None:
        variant_id = "a1_exact_sparse"
        for field, value in (
            ("storage_read_bytes", 999),
            ("storage_write_bytes", 999),
            ("mpi_bytes", 999),
            ("mpi_version", "fake-mpi"),
            ("calibration_digest", "sha256:" + "f" * 64),
        ):
            record = self.fake_record(variant_id)
            record[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "execution identity"
            ):
                self.validate(record, variant_id)

    def test_observer_and_estimator_work_are_role_bound(self) -> None:
        variant_id = "a1_exact_sparse"
        for role in (scheme.TIMED, scheme.CORRECTNESS):
            for field, value in (
                (
                    "trace_orbit_activity",
                    role != scheme.CORRECTNESS,
                ),
                (
                    "trace_nonzero_amplitudes",
                    role != scheme.CORRECTNESS,
                ),
                ("zero_estimator_shadow", True),
                ("zero_estimator_predictions", 9),
                ("zero_estimator_observations", 9),
                ("zero_estimator_total_elapsed_ns", 1234.0),
                ("zero_estimator_prequential_mae", 0.1),
                ("zero_estimator_prequential_rmse", 0.1),
            ):
                record = self.fake_record(variant_id, role=role)
                record[field] = value
                with self.subTest(
                    role=role, field=field
                ), self.assertRaisesRegex(
                    ValueError, "observer/zero-estimator"
                ):
                    scheme.validate_record(
                        record,
                        self.config,
                        self.workload,
                        self.variant(variant_id),
                        seed=41,
                        role=role,
                        context=f"observer-{role}-{field}",
                    )

        record = self.fake_record(variant_id)
        record["gate_traces"][0][
            "zero_estimator_prediction_valid"
        ] = True
        with self.assertRaisesRegex(ValueError, "contains zero-estimator"):
            self.validate(record, variant_id)

    def test_state_evolution_policy_fields_are_digest_bound(self) -> None:
        variant_id = "a1_exact_sparse"
        mutations = (
            ("gate_trace_reserve", 0),
            ("max_deferred_monomial_actions", 0),
            ("certified_support_fast_path", False),
            ("internal_all_active_direct_commit", False),
            ("external_all_active_direct_commit", False),
            ("external_diagonal_support_fast_path", False),
            ("gate_scratch_reuse", False),
            ("deferred_monomial_epoch", False),
            ("affine_phase_compiler", True),
            ("block_phase_frame", False),
            ("active_id_orbit_planner", True),
            ("sorted_inverse_publication_fast_path", False),
        )
        for field, value in mutations:
            record = self.fake_record(variant_id)
            record[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "state-evolution policy"
            ):
                self.validate(record, variant_id)

        command = scheme.command_for(
            ROOT / "sparseq-run",
            ROOT / "configs/platforms/jetson-thor.json",
            self.config,
            self.workload,
            self.variant(variant_id),
            seed=41,
            role=scheme.TIMED,
            output=ROOT / "unused.jsonl",
        )
        for option in (
            "--max-deferred-actions",
            "--certified-support",
            "--gate-scratch-reuse",
            "--no-affine-phase-compiler",
            "--no-active-id-orbit-planner",
            "--sorted-inverse-publication-fast-path",
            "--no-zero-estimator-shadow",
        ):
            self.assertIn(option, command)

    def test_budgeted_nested_policy_is_exactly_registered(self) -> None:
        variant_id = "a4_f99_commit"
        mutations = (
            ("accuracy_receipt_schema_version", 999),
            ("accuracy_composition_rule", "fake"),
            (
                "accuracy_contract_target_squared_fidelity_numerator",
                1,
            ),
            ("accuracy_contract_rounding_policy", "fake"),
            ("block_l2_threshold", 123.0),
            ("gate_scratch_reuse", False),
            ("gate_scratch_reuse_effective", True),
            (
                "projection_opportunities",
                [{"gate_index": 1}],
            ),
            ("block_bits", 9),
            ("precision", "fp32"),
            ("wire_layout", "fake"),
            ("numerical_contract", "fake"),
        )
        for field, value in mutations:
            record = self.fake_record(variant_id)
            record["approximation_policy_config"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError, "budgeted policy config"
            ):
                self.validate(record, variant_id)

    def test_timed_correctness_join_binds_realized_density_trace(
        self,
    ) -> None:
        variant_id = "a1_exact_sparse"
        timed = self.fake_record(variant_id)
        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        self.validate(timed, variant_id)
        scheme.validate_record(
            correctness,
            self.config,
            self.workload,
            self.variant(variant_id),
            seed=41,
            role=scheme.CORRECTNESS,
            context="density-correctness",
        )
        for trace in timed["gate_traces"]:
            trace["active_blocks"] = 2
            trace["active_block_ratio"] = 2.0 / 16.0
        self.validate(timed, variant_id)
        with self.assertRaisesRegex(
            ValueError, "realized active-block trace"
        ):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="density-join"
            )

    def test_structural_zero_evidence_is_per_gate_and_preserved(
        self,
    ) -> None:
        a1_id = "a1_exact_sparse"
        valid = self.fake_record(a1_id)
        metrics = self.validate(valid, a1_id)
        self.assertEqual(
            metrics["mechanism"]["structural_zero_witnessed_decisions"],
            2,
        )

        false_gate = self.fake_record(a1_id)
        false_gate["gate_traces"][0][
            "structural_false_zero_events"
        ] = 1
        with self.assertRaisesRegex(ValueError, "structural false zero"):
            self.validate(false_gate, a1_id)

        mismatched_total = self.fake_record(a1_id)
        mismatched_total["structural_zero_decisions"] = 1
        with self.assertRaisesRegex(ValueError, "totals or authority"):
            self.validate(mismatched_total, a1_id)

        dense = self.fake_record("a0_vendor_dense")
        dense["structural_zero_decisions"] = 1
        dense["gate_traces"][0]["structural_zero_decisions"] = 1
        with self.assertRaisesRegex(ValueError, "totals or authority"):
            self.validate(dense, "a0_vendor_dense")

    def test_timed_correctness_join_requires_same_identity(self) -> None:
        variant_id = "a3_f99_shadow_no_delete"
        timed = self.fake_record(variant_id)
        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        scheme.validate_record(
            correctness,
            self.config,
            self.workload,
            self.variant(variant_id),
            seed=41,
            role=scheme.CORRECTNESS,
            context="correctness",
        )
        scheme.validate_timed_correctness_join(
            timed, correctness, context="join"
        )
        correctness["circuit_semantic_digest"] = "sha256:mutated"
        with self.assertRaisesRegex(ValueError, "circuit_semantic_digest"):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="join"
            )

        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        correctness["execution_policy_digest"] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(
            ValueError, "execution_policy_digest"
        ):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="join"
            )

        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        correctness["observer_evidence_policy_digest"] = timed[
            "observer_evidence_policy_digest"
        ]
        with self.assertRaisesRegex(
            ValueError, "observer/synchronization boundary"
        ):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="join"
            )

        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        correctness["approximation_experiment_policy_digest"] = (
            "sha256:" + "0" * 64
        )
        with self.assertRaisesRegex(
            ValueError, "approximation_experiment_policy_digest"
        ):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="join"
            )

        correctness = self.fake_record(
            variant_id, role=scheme.CORRECTNESS
        )
        correctness["cuda_budgeted_pruning_counters"][
            "shadow_restore_passes"
        ] = 2
        with self.assertRaisesRegex(
            ValueError, "shadow_restore_passes"
        ):
            scheme.validate_timed_correctness_join(
                timed, correctness, context="join"
            )

    def test_raw_hash_manifest_rejects_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scheme.atomic_json(root / "raw" / "a.json", {"value": 1})
            binary = root / "attested-inputs" / "sparseq-run"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"not-json-binary")
            scheme.atomic_json(root / "manifest.json", {"status": "PASS"})
            manifest = scheme.raw_hash_manifest(root)
            self.assertIn(
                "attested-inputs/sparseq-run",
                {entry["path"] for entry in manifest["files"]},
            )
            scheme.atomic_json(root / "raw-hash-manifest.json", manifest)
            self.assertEqual(
                scheme.verify_raw_hash_manifest(root),
                manifest,
            )
            (root / "raw" / "a.json").write_text(
                json.dumps({"value": 2}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                scheme.verify_raw_hash_manifest(root)

    def test_validated_record_pin_rejects_load_to_pin_mutation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "raw" / "timed" / "record.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"status":"PASS"}\n', encoding="utf-8")
            record, loaded_identity = (
                scheme.load_single_record_with_identity(path)
            )
            self.assertEqual(record["status"], "PASS")
            path.write_text('{"status":"MUTATED"}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "changed between load and validation"
            ):
                scheme.pin_validated_record_identity(
                    root, path, loaded_identity, {}
                )

    def test_pinned_record_set_rejects_mutation_and_injection(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "raw" / "timed" / "record.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"status":"PASS"}\n', encoding="utf-8")
            _, loaded_identity = scheme.load_single_record_with_identity(
                path
            )
            pinned: dict[str, dict] = {}
            scheme.pin_validated_record_identity(
                root, path, loaded_identity, pinned
            )
            attestation = scheme.verify_pinned_record_identities(
                root, pinned
            )
            raw_manifest = scheme.raw_hash_manifest(root)
            scheme.validate_pins_against_raw_hash_manifest(
                attestation, raw_manifest
            )

            injected = root / "raw" / "timed" / "injected.json"
            injected.write_text('{"status":"PASS"}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "differs from the validated pinned record set"
            ):
                scheme.verify_pinned_record_identities(root, pinned)
            injected.unlink()

            path.write_text('{"status":"MUTATED"}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "pinned record identity changed"
            ):
                scheme.verify_pinned_record_identities(root, pinned)

    def test_raw_manifest_must_match_pinned_record_identity(
        self,
    ) -> None:
        attestation = {
            "records": [
                {
                    "path": "raw/timed/record.json",
                    "size_bytes": 7,
                    "sha256": "1" * 64,
                }
            ]
        }
        raw_manifest = {
            "files": [
                {
                    "path": "raw/timed/record.json",
                    "size_bytes": 7,
                    "sha256": "2" * 64,
                }
            ]
        }
        with self.assertRaisesRegex(
            ValueError, "does not match pinned validated records"
        ):
            scheme.validate_pins_against_raw_hash_manifest(
                attestation, raw_manifest
            )

    def test_attestation_and_raw_manifest_reject_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "target.json"
            target.write_text("{}\n", encoding="utf-8")
            attested_link = root / "platform.json"
            attested_link.symlink_to(target)
            with self.assertRaisesRegex(
                ValueError, "regular non-symlink"
            ):
                scheme.file_identity(attested_link)

            raw_link = root / "raw" / "record.json"
            raw_link.parent.mkdir()
            raw_link.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "contains a symlink"):
                scheme.raw_hash_manifest(root)

    def test_process_wall_evidence_is_persisted_and_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record_path = root / "raw" / "timed" / "record.json"
            record_path.parent.mkdir(parents=True)
            record_path.write_text('{"status":"PASS"}\n', encoding="utf-8")
            child_identity = scheme.record_file_identity(record_path)
            pinned: dict[str, dict] = {}
            scheme.pin_validated_record_identity(
                root, record_path, child_identity, pinned
            )
            evidence = scheme.persist_process_wall_evidence(
                root,
                record_path,
                {
                    "clock": "time.monotonic_ns",
                    "scope": scheme.PROCESS_WALL_SCOPE,
                    "started_monotonic_ns": 100,
                    "ended_monotonic_ns": 175,
                    "process_wall_ns": 75,
                    "command_sha256": "a" * 64,
                    "environment_sha256": "b" * 64,
                },
                phase=scheme.TIMED,
                role=scheme.TIMED,
                workload_id="fixture",
                seed=41,
                variant_id="a0_vendor_dense",
                round_index=0,
                position=0,
                child_record_identity=child_identity,
                pinned=pinned,
            )
            self.assertEqual(evidence["process_wall_ns"], 75)
            attestation = scheme.verify_pinned_record_identities(
                root, pinned
            )
            self.assertEqual(attestation["record_count"], 2)
            sidecar = record_path.with_name(
                "record.process-wall.json"
            )
            sidecar.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "pinned record identity changed"
            ):
                scheme.verify_pinned_record_identities(root, pinned)

    def test_child_timing_must_fit_inside_parent_process_wall(
        self,
    ) -> None:
        self.assertTrue(
            scheme.validate_child_timing_within_process_wall(
                {"charged_execution_ns": 100.0},
                {"process_wall_ns": 101},
                context="timing-join",
            )
        )
        with self.assertRaisesRegex(
            ValueError, "strict component"
        ):
            scheme.validate_child_timing_within_process_wall(
                {"charged_execution_ns": 102.0},
                {"process_wall_ns": 101},
                context="timing-join",
            )

    def test_attested_inputs_are_copied_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rebuilt = root / "build" / "sparseq-run"
            platform = root / "platform.json"
            rebuilt.parent.mkdir()
            rebuilt.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            platform.write_text('{"name":"jetson"}', encoding="utf-8")
            output = root / "raw"
            output.mkdir()
            binary_copy, platform_copy = (
                scheme.materialize_attested_inputs(
                    output,
                    rebuilt_binary=rebuilt,
                    source_platform=platform,
                )
            )
            self.assertEqual(
                binary_copy.read_text(encoding="utf-8"),
                "#!/bin/sh\nexit 0\n",
            )
            self.assertEqual(
                platform_copy.read_text(encoding="utf-8"),
                '{"name":"jetson"}',
            )
            self.assertEqual(os.stat(binary_copy).st_mode & 0o222, 0)
            self.assertEqual(os.stat(platform_copy).st_mode & 0o222, 0)
            sealed = scheme.SealedExecutionInputs(
                binary=binary_copy, platform=platform_copy
            )
            process_wall = scheme.run_one(
                [
                    str(sealed.binary_exec_path),
                    "--platform",
                    str(sealed.platform_read_path),
                ],
                "sealed-runner",
                sealed_inputs=sealed,
                environment={
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C",
                    "LC_ALL": "C",
                },
            )
            self.assertGreater(process_wall["process_wall_ns"], 0)
            os.chmod(binary_copy, 0o755)
            with binary_copy.open("ab") as stream:
                stream.write(b"# mutation\n")
            os.chmod(binary_copy, 0o555)
            with self.assertRaisesRegex(
                ValueError, "pathname identity changed"
            ):
                scheme.run_one(
                    [
                        str(sealed.binary_exec_path),
                        "--platform",
                        str(sealed.platform_read_path),
                    ],
                    "mutated-sealed-runner",
                    sealed_inputs=sealed,
                    environment={
                        "PATH": "/usr/bin:/bin",
                        "LANG": "C",
                        "LC_ALL": "C",
                    },
                )
            sealed.close()

    def test_run_one_uses_only_explicit_child_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "runner"
            platform = root / "platform.json"
            binary.write_text(
                (
                    "#!/bin/sh\n"
                    "test -z \"${SPARSEQ_TEST_PARENT_SENTINEL+x}\"\n"
                ),
                encoding="utf-8",
            )
            os.chmod(binary, 0o555)
            platform.write_text("{}\n", encoding="utf-8")
            os.chmod(platform, 0o444)
            sealed = scheme.SealedExecutionInputs(
                binary=binary, platform=platform
            )
            old = os.environ.get("SPARSEQ_TEST_PARENT_SENTINEL")
            os.environ["SPARSEQ_TEST_PARENT_SENTINEL"] = "must-not-leak"
            environment = {
                "PATH": "/usr/bin:/bin",
                "LANG": "C",
                "LC_ALL": "C",
            }
            try:
                observed = scheme.run_one(
                    [
                        str(sealed.binary_exec_path),
                        "--platform",
                        str(sealed.platform_read_path),
                    ],
                    "environment-isolation",
                    sealed_inputs=sealed,
                    environment=environment,
                )
            finally:
                if old is None:
                    os.environ.pop(
                        "SPARSEQ_TEST_PARENT_SENTINEL", None
                    )
                else:
                    os.environ[
                        "SPARSEQ_TEST_PARENT_SENTINEL"
                    ] = old
                sealed.close()
            self.assertEqual(
                observed["environment_sha256"],
                scheme.sha256_bytes(
                    scheme.canonical_bytes(environment)
                ),
            )

    def test_runtime_dependency_attestation_is_normalized_and_stable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "true"
            platform = root / "platform.json"
            binary.write_bytes(Path("/usr/bin/true").read_bytes())
            os.chmod(binary, 0o555)
            platform.write_text("{}\n", encoding="utf-8")
            os.chmod(platform, 0o444)
            sealed = scheme.SealedExecutionInputs(
                binary=binary, platform=platform
            )
            try:
                start = scheme.runtime_dependency_attestation(
                    sealed, source_policy=self.config["source_policy"]
                )
                end = scheme.runtime_dependency_attestation(
                    sealed, source_policy=self.config["source_policy"]
                )
            finally:
                sealed.close()
            self.assertEqual(start, end)
            self.assertFalse(start["complete_runtime_image_attested"])
            self.assertFalse(start["runtime_dlopen_objects_attested"])
            self.assertTrue(start["dependencies"])
            self.assertNotIn("0x", json.dumps(start["dependencies"]))

    def test_summary_integrity_manifest_is_portable_same_run(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "raw" / "campaign"
            output.mkdir(parents=True)
            (output / "manifest.json").write_text(
                '{"status":"complete"}\n', encoding="utf-8"
            )
            (output / "raw-hash-manifest.json").write_text(
                '{"aggregate_sha256":"abc"}\n', encoding="utf-8"
            )
            summary = root / "processed" / "campaign.json"
            result = {"schema_version": 2, "status": "PASS"}
            integrity_path, manifest = (
                scheme.write_summary_integrity_manifest(
                    summary,
                    output,
                    result,
                    source_git_sha="a" * 40,
                    raw_hash_aggregate_sha256="b" * 64,
                )
            )
            self.assertEqual(
                integrity_path.name, "campaign.sha256.json"
            )
            self.assertFalse(manifest["independent_validation"])
            self.assertFalse(manifest["external_anchor_present"])
            for identity in manifest["files"].values():
                self.assertFalse(Path(identity["path"]).is_absolute())
                self.assertEqual(
                    set(identity), {"path", "size_bytes", "sha256"}
                )
            summary.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "target changed"
            ):
                scheme.validate_summary_integrity_manifest(
                    integrity_path
                )

    def test_sealed_config_unconditionally_rejects_dirty_source(
        self,
    ) -> None:
        changed = copy.deepcopy(self.config)
        changed["source_policy"]["allow_dirty_source"] = True
        with self.assertRaisesRegex(ValueError, "source policy"):
            scheme.validate_config(changed)
        changed["claim_scope"] = scheme.DIRTY_CLAIM_SCOPE
        with self.assertRaisesRegex(ValueError, "identity or claim"):
            scheme.validate_config(changed)
        isolated_claim = copy.deepcopy(self.config)
        isolated_claim["causal_claim_boundary"]["a2_minus_a1_scope"] = (
            "pure_approximation_controller_overhead"
        )
        with self.assertRaisesRegex(ValueError, "causal claim boundary"):
            scheme.validate_config(isolated_claim)

    def test_start_end_input_attestation_rejects_mutation(self) -> None:
        clean_source = {
            "git_sha": "a" * 40,
            "git_sha_short": "a" * 12,
            "git_dirty": False,
        }
        start = {
            "source": clean_source,
            "config": {"sha256": "1"},
            "platform": {"sha256": "2"},
            "binary": {"sha256": "3"},
        }
        self.assertTrue(
            scheme.validate_campaign_input_stability(
                start, copy.deepcopy(start)
            )
        )
        changed = copy.deepcopy(start)
        changed["binary"]["sha256"] = "4"
        with self.assertRaisesRegex(ValueError, "changed during"):
            scheme.validate_campaign_input_stability(start, changed)
        dirty = copy.deepcopy(start)
        dirty["source"]["git_dirty"] = True
        with self.assertRaisesRegex(ValueError, "not Git-clean"):
            scheme.validate_campaign_input_stability(start, dirty)

    def test_per_invocation_sealed_input_attestation_rejects_mutation(
        self,
    ) -> None:
        expected = {
            "platform": {"sha256": "1", "mode": "0o444"},
            "binary": {"sha256": "2", "mode": "0o555"},
        }
        self.assertTrue(
            scheme.validate_execution_input_stability(
                expected, copy.deepcopy(expected)
            )
        )
        changed = copy.deepcopy(expected)
        changed["binary"]["sha256"] = "3"
        with self.assertRaisesRegex(
            ValueError, "changed before invocation"
        ):
            scheme.validate_execution_input_stability(expected, changed)

    def test_summary_preserves_accuracy_and_causal_boundaries(self) -> None:
        timed_records: dict[str, list[dict]] = {}
        timed_metrics: dict[str, list[dict]] = {}
        correctness_metrics: dict[str, dict] = {}
        for variant in self.config["variants"]:
            variant_id = variant["id"]
            correctness = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            timed_records[variant_id] = []
            timed_metrics[variant_id] = []
            for sample in range(len(self.config["variants"])):
                timed = self.fake_record(variant_id)
                charged = (
                    200.0 + 3.0 * sample
                    if variant_id == "a0_vendor_dense"
                    else 100.0 + 7.0 * (10 - sample)
                )
                timed["elapsed_ns"] = charged - 10.0
                timed[
                    "elapsed_ns_including_layout_preprocessing"
                ] = charged - 6.0
                timed[
                    "elapsed_ns_including_transformation_preprocessing"
                ] = charged
                timed_records[variant_id].append(timed)
                metric = scheme.validate_record(
                    timed,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.TIMED,
                    context=f"{variant_id}/timed-{sample}",
                )
                metric["process_wall_ns"] = int(charged * 10.0)
                timed_metrics[variant_id].append(metric)
            correctness_metrics[variant_id] = scheme.validate_record(
                correctness,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context=f"{variant_id}/correctness",
            )
        summary = scheme.summarize_cell(
            timed_records, timed_metrics, correctness_metrics
        )
        evidence = summary["a4_f90_commit"][
            "correctness_accuracy_evidence"
        ]
        self.assertEqual(evidence["achieved_squared_fidelity"], 1.0)
        self.assertTrue(evidence["final_state_digest"].startswith("sha256:"))
        self.assertIn(
            "first_admission_selection_join",
            summary["a3_f90_shadow_no_delete"][
                "causal_interpretation"
            ],
        )
        baseline = [
            item["charged_execution_ns"]
            for item in timed_metrics["a0_vendor_dense"]
        ]
        observed = [
            item["charged_execution_ns"]
            for item in timed_metrics["a1_exact_sparse"]
        ]
        expected_speedup = math.exp(
            sum(math.log(value) for value in baseline) / len(baseline)
            - sum(math.log(value) for value in observed) / len(observed)
        )
        a1 = summary["a1_exact_sparse"]
        self.assertAlmostEqual(
            a1[
                "position_balanced_geometric_mean_dense_over_variant_"
                "charged_speedup"
            ],
            expected_speedup,
        )
        self.assertEqual(
            a1["speedup_pairing"],
            "none_position_balanced_marginal_geometric_means",
        )
        for variant_summary in summary.values():
            self.assertNotIn(
                "median_dense_over_variant_charged_speedup",
                variant_summary,
            )
            self.assertNotIn(
                "p90_dense_over_variant_charged_speedup",
                variant_summary,
            )
            self.assertIn("p50_charged_execution_ns", variant_summary)
            self.assertIn("p90_charged_execution_ns", variant_summary)
            self.assertIn("p50_process_wall_ns", variant_summary)
            self.assertIn("p90_process_wall_ns", variant_summary)
            self.assertIn(
                "p50_backend_reported_peak_allocated_bytes",
                variant_summary,
            )
            self.assertIn(
                "p90_backend_reported_peak_allocated_bytes",
                variant_summary,
            )
            self.assertIn(
                "max_backend_reported_peak_allocated_bytes",
                variant_summary,
            )
            self.assertNotIn("peak_allocated_bytes", variant_summary)
            density_memory = variant_summary[
                "correctness_realized_representation_density_memory_"
                "evidence"
            ]
            self.assertEqual(
                len(density_memory["trace"]),
                self.fake_record(
                    "a0_vendor_dense", role=scheme.CORRECTNESS
                )["gates_applied"],
            )
            self.assertEqual(
                density_memory[
                    "backend_reported_peak_allocated_bytes_scope"
                ],
                scheme.BACKEND_REPORTED_PEAK_MEMORY_SCOPE,
            )
            reference_density = variant_summary[
                "correctness_reference_exact_density_evidence"
            ]
            self.assertEqual(
                reference_density["causal_role"],
                (
                    "intrinsic_reference_density_separate_from_backend_"
                    "representation_and_post_projection_density"
                ),
            )
        a2_interpretation = summary["a2_exact_shadow_no_delete"][
            "causal_interpretation"
        ]
        self.assertIn("whole_backend", a2_interpretation)
        self.assertIn("not_isolated", a2_interpretation)
        self.assertNotIn("pure_controller", a2_interpretation)
        self.assertEqual(
            self.config["causal_claim_boundary"]["a2_minus_a1_scope"],
            (
                "whole_backend_and_wrapper_delta_not_isolated_"
                "approximation_controller_overhead"
            ),
        )
        comparisons = scheme.summarize_a3_a4_shared_prefix(
            correctness_metrics
        )
        self.assertEqual(len(comparisons), 4)
        self.assertTrue(
            all(
                item["comparison_exercised"]
                and item["comparison_status"]
                == "exercised_and_matched"
                and item["first_admission_matches"] is True
                and item["pre_admission_raw_state_digest_equal"]
                for item in comparisons
            )
        )
        exact_digest_comparisons = (
            scheme.validate_a2_a3_exact_state_digest_equality(
                correctness_metrics
            )
        )
        self.assertEqual(len(exact_digest_comparisons), 4)
        self.assertTrue(
            all(
                item["raw_per_gate_state_digest_trace_equal"]
                and item["raw_final_state_digest_equal"]
                for item in exact_digest_comparisons
            )
        )
        reference_density = (
            scheme.validate_reference_exact_density_equality(
                correctness_metrics
            )
        )
        self.assertTrue(reference_density["all_variant_replays_equal"])
        self.assertEqual(reference_density["variant_count"], 11)
        changed_reference_density = copy.deepcopy(correctness_metrics)
        changed_reference_density["a4_f90_commit"][
            "accuracy_evidence"
        ]["reference_exact_density_evidence"]["trace"][0][
            "exact_reference_nonzero_blocks"
        ] = 3
        with self.assertRaisesRegex(
            ValueError, "intrinsic reference density differs"
        ):
            scheme.validate_reference_exact_density_equality(
                changed_reference_density
            )
        changed_digests = copy.deepcopy(correctness_metrics)
        changed_digests["a3_f99_shadow_no_delete"][
            "accuracy_evidence"
        ]["per_gate_state_digest_trace"][1][
            "final_state_digest"
        ] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(
            ValueError, "raw per-gate or final digest differs"
        ):
            scheme.validate_a2_a3_exact_state_digest_equality(
                changed_digests
            )
        missing_digests = copy.deepcopy(correctness_metrics)
        missing_digests["a2_exact_shadow_no_delete"][
            "accuracy_evidence"
        ]["per_gate_state_digest_trace"] = None
        with self.assertRaisesRegex(
            ValueError, "raw per-gate/final state digest evidence is absent"
        ):
            scheme.validate_a2_a3_exact_state_digest_equality(
                missing_digests
            )
        changed = copy.deepcopy(correctness_metrics)
        changed["a4_f90_commit"]["mechanism"][
            "actual_first_receipt_canonical_signature"
        ]["trace_distance_debit_upper"] = 0.0012
        with self.assertRaisesRegex(ValueError, "shared prefix differs"):
            scheme.summarize_a3_a4_shared_prefix(changed)
        changed_selection = copy.deepcopy(correctness_metrics)
        changed_selection["a4_f90_commit"]["mechanism"][
            "actual_first_selection_canonical_signature"
        ]["selection_digest"] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "shared prefix differs"):
            scheme.summarize_a3_a4_shared_prefix(changed_selection)

        changed_pre_admission_state = copy.deepcopy(
            correctness_metrics
        )
        changed_pre_admission_state["a4_f90_commit"][
            "accuracy_evidence"
        ]["per_gate_state_digest_trace"][1][
            "final_state_digest"
        ] = "sha256:" + "7" * 64
        with self.assertRaisesRegex(
            ValueError, "raw state differs before first admission"
        ):
            scheme.summarize_a3_a4_shared_prefix(
                changed_pre_admission_state
            )

        no_admission_metrics: dict[str, dict] = {}
        for variant in self.config["variants"]:
            variant_id = variant["id"]
            record = self.fake_record(
                variant_id,
                role=scheme.CORRECTNESS,
                shadow_admission=False,
                commit_deletion=False,
            )
            no_admission_metrics[variant_id] = scheme.validate_record(
                record,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context=f"{variant_id}/no-admission",
            )
        not_exercised = scheme.summarize_a3_a4_shared_prefix(
            no_admission_metrics
        )
        self.assertTrue(
            all(
                item["comparison_exercised"] is False
                and item["comparison_status"]
                == "not_exercised_no_admission"
                and item["first_admission_matches"] is None
                and item[
                    "no_admission_full_run_raw_state_digest_equal"
                ]
                is True
                for item in not_exercised
            )
        )

    def test_summary_rejects_incomplete_position_balanced_square(
        self,
    ) -> None:
        timed_records: dict[str, list[dict]] = {}
        timed_metrics: dict[str, list[dict]] = {}
        correctness_metrics: dict[str, dict] = {}
        for variant in self.config["variants"]:
            variant_id = variant["id"]
            timed = self.fake_record(variant_id)
            correctness = self.fake_record(
                variant_id, role=scheme.CORRECTNESS
            )
            timed_records[variant_id] = [timed]
            timed_metrics[variant_id] = [
                scheme.validate_record(
                    timed,
                    self.config,
                    self.workload,
                    variant,
                    seed=41,
                    role=scheme.TIMED,
                    context=f"{variant_id}/timed",
                )
            ]
            correctness_metrics[variant_id] = scheme.validate_record(
                correctness,
                self.config,
                self.workload,
                variant,
                seed=41,
                role=scheme.CORRECTNESS,
                context=f"{variant_id}/correctness",
            )
        with self.assertRaisesRegex(
            ValueError, "one complete position-balanced square"
        ):
            scheme.summarize_cell(
                timed_records, timed_metrics, correctness_metrics
            )

    def test_exercise_gate_rejects_unexercised_a3_and_a4(self) -> None:
        scheme.validate_exercise_totals(
            self.config,
            shadow_attempts=4,
            shadow_admissions=1,
            commit_deletions=1,
        )
        with self.assertRaisesRegex(ValueError, "admitted no"):
            scheme.validate_exercise_totals(
                self.config,
                shadow_attempts=4,
                shadow_admissions=0,
                commit_deletions=1,
            )
        with self.assertRaisesRegex(ValueError, "committed no"):
            scheme.validate_exercise_totals(
                self.config,
                shadow_attempts=4,
                shadow_admissions=1,
                commit_deletions=0,
            )


if __name__ == "__main__":
    unittest.main()
