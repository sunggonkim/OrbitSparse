#!/usr/bin/env python3
"""End-to-end regression for calibrated CLI provenance and failure records."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
from decimal import Decimal, getcontext
from pathlib import Path


def run(command: list[str], *, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=True,
        env=environment,
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def selection_binding_digest(witness: dict[str, object]) -> str:
    domain = (
        b"sparseq-cuda-approximation-selection-receipt-coordinate-"
        b"binding-v1"
    )
    policy = bytes.fromhex(str(witness["policy_digest"]).split(":", 1)[1])
    selection = bytes.fromhex(
        str(witness["selection_digest"]).split(":", 1)[1]
    )
    payload = bytearray()
    payload.extend(struct.pack("<Q", len(domain)))
    payload.extend(domain)
    for field in (
        "receipt_id",
        "gate_index",
        "operation_index",
        "pre_semantic_generation",
    ):
        payload.extend(struct.pack("<Q", int(witness[field])))
    payload.extend(policy)
    payload.extend(
        struct.pack(
            "<Q",
            int(witness["approximately_deleted_logical_block_count"]),
        )
    )
    payload.extend(selection)
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def main() -> int:
    getcontext().prec = 80
    if len(sys.argv) != 4:
        raise RuntimeError(
            "usage: test_cli_evidence.py SPARSEQ_RUN CPU_BENCH REPOSITORY_ROOT"
        )
    sparseq_run = Path(sys.argv[1])
    cpu_bench = Path(sys.argv[2])
    repository = Path(sys.argv[3])
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "sparseq-ctest-profile"

    with tempfile.TemporaryDirectory(prefix="sparseq-cli-") as temporary:
        temporary_path = Path(temporary)
        raw = temporary_path / "cpu.jsonl"
        calibration = temporary_path / "calibration.json"
        circuit = temporary_path / "circuit.json"

        help_result = run(
            [str(sparseq_run), "--help"], environment=environment
        )
        require(help_result.returncode == 0, help_result.stderr)
        require(
            "--budgeted-signed-monomial-fast-path"
            in help_result.stdout
            and "--no-budgeted-signed-monomial-fast-path"
            in help_result.stdout
            and "--budgeted-support-only-fast-path"
            in help_result.stdout
            and "--no-budgeted-support-only-fast-path"
            in help_result.stdout,
            "CLI help omitted a CUDA budgeted fast-path control",
        )
        require(
            "--gate-scratch-reuse" in help_result.stdout
            and "--no-gate-scratch-reuse" in help_result.stdout
            and "--external-diagonal-support-fast-path"
            in help_result.stdout
            and "--no-external-diagonal-support-fast-path"
            in help_result.stdout,
            "CLI help omitted a same-binary exact-backend control",
        )

        builtin_cases = (
            ("affine-reversible", 7, 3, 7, 1),
            ("phase-heavy", 7, 2, 9, 4),
            ("controlled-mixing", 7, 3, 8, 9),
        )
        for builtin, depth, active_qubits, expected_gates, expected_support in builtin_cases:
            builtin_command = [
                str(sparseq_run),
                "--builtin",
                builtin,
                "--qubits",
                "6",
                "--depth",
                str(depth),
                "--active-qubits",
                str(active_qubits),
                "--seed",
                "769",
                "--backend",
                "cpu_reference",
                "--precision",
                "fp64",
                "--trace-nonzero-amplitudes",
                "--output",
                "-",
            ]
            first = run(builtin_command, environment=environment)
            second = run(builtin_command, environment=environment)
            require(first.returncode == 0, first.stderr)
            require(second.returncode == 0, second.stderr)
            first_record = json.loads(first.stdout)
            second_record = json.loads(second.stdout)
            require(first_record["status"] == "PASS", f"{builtin} did not pass")
            require(
                first_record["power_profile"] == "sparseq-ctest-profile"
                and second_record["power_profile"]
                == "sparseq-ctest-profile",
                f"{builtin} omitted normal-run power-profile provenance",
            )
            require(
                first_record["accuracy_contract_id"] == "exact"
                and first_record["accuracy_receipt_schema_version"] == 2
                and first_record["accuracy_composition_rule"]
                == "pure_state_trace_distance_sum_v2"
                and first_record[
                    "accuracy_contract_target_squared_fidelity_numerator"
                ]
                == 10_000
                and first_record[
                    "accuracy_contract_target_squared_fidelity_denominator"
                ]
                == 10_000
                and first_record["accuracy_contract_rounding_policy"]
                == (
                    "rational_target_budget_down_projection_interval_"
                    "outward_v2"
                )
                and first_record[
                    "accuracy_contract_target_squared_fidelity"
                ]
                == 1.0
                and first_record[
                    "measured_squared_fidelity_physical_minimum"
                ]
                == 0.0
                and first_record[
                    "measured_squared_fidelity_physical_maximum"
                ]
                == 1.0
                and first_record[
                    "measured_squared_fidelity_roundoff_policy"
                ]
                == (
                    "finite_absolute_boundary_slack_then_endpoint_"
                    "normalization_v1"
                )
                and first_record[
                    "measured_squared_fidelity_roundoff_absolute_slack"
                ]
                == 2.0e-12
                and first_record["approximation_policy_name"] is None
                and first_record["approximation_backend_role"] is None
                and first_record["approximation_policy_digest"] is None
                and first_record[
                    "approximation_policy_digest_algorithm"
                ]
                is None
                and first_record["approximation_receipts"] is None,
                f"{builtin} changed the default exact execution contract",
            )
            require(
                first_record["active_id_orbit_planner"] is False,
                f"{builtin} lost the default-off planner invariant",
            )
            require(
                first_record["external_diagonal_support_fast_path"] is True
                and first_record[
                    "external_diagonal_support_fast_path_commits"
                ]
                == 0
                and isinstance(
                    first_record["execution_policy_digest"], str
                )
                and first_record["execution_policy_digest"].startswith(
                    "sha256:"
                )
                and len(first_record["execution_policy_digest"]) == 71
                and first_record[
                    "execution_policy_digest_algorithm"
                ]
                == "sha256"
                and first_record["execution_policy_digest_scope"]
                == (
                    "complete_cli_state_evolution_policy_v3_"
                    "observer_choices_excluded"
                )
                and first_record[
                    "observer_evidence_policy_digest"
                ].startswith("sha256:")
                and first_record[
                    "observer_evidence_policy_digest_algorithm"
                ]
                == "sha256"
                and first_record[
                    "observer_evidence_policy_digest_scope"
                ]
                == (
                    "complete_cli_observer_evidence_policy_v1_"
                    "sync_export_trace_choices"
                ),
                f"{builtin} omitted exact execution-policy evidence",
            )
            require(
                first_record[
                    "sorted_inverse_publication_fast_path"
                ]
                is True
                and first_record["sparse_inverse_radix_sort_builds"] == 0
                and first_record[
                    "sparse_inverse_sorted_validation_builds"
                ]
                == 0
                and first_record[
                    "external_all_active_direct_commits"
                ]
                == 0,
                f"{builtin} lost default inverse-publication evidence",
            )
            require(
                first_record["zero_estimator_shadow"] is False,
                f"{builtin} enabled the shadow estimator by default",
            )
            require(
                first_record["zero_estimator_evaluation_scope"] == "disabled"
                and first_record["zero_estimator_predictions"] == 0
                and first_record["zero_estimator_observations"] == 0
                and first_record["zero_estimator_total_elapsed_ns"] == 0.0
                and first_record["zero_estimator_prequential_mae"] is None
                and first_record["zero_estimator_prequential_rmse"] is None,
                f"{builtin} fabricated aggregate estimator evidence",
            )
            require(
                first_record["backend_timed_region_scope"]
                == (
                    "backend_gate_or_cuda_event_regions_exclude_"
                    "zero_estimator_host_shadow"
                ),
                f"{builtin} omitted the backend timing-scope boundary",
            )
            require(
                first_record["benchmark"] == builtin,
                f"{builtin} evidence lost its workload identity",
            )
            require(
                first_record["gates_applied"] == expected_gates
                and len(first_record["gate_traces"]) == expected_gates,
                f"{builtin} emitted the wrong gate count",
            )
            require(
                first_record["gate_traces"][-1]["nonzero_amplitudes"]
                == expected_support,
                f"{builtin} emitted unexpected final support",
            )
            require(
                first_record["circuit_digest"] == second_record["circuit_digest"],
                f"{builtin} is not deterministic for a fixed seed",
            )
            require(
                first_record["circuit_semantic_digest"]
                == second_record["circuit_semantic_digest"],
                f"{builtin} semantic digest is not deterministic",
            )
            require(
                first_record["final_state_evidence_requested"] is False
                and first_record["final_state_digest"] is None
                and first_record["exact_support_digest"] is None
                and first_record[
                    "per_gate_state_digest_trace_requested"
                ]
                is False
                and first_record["per_gate_state_digest_trace_count"] == 0
                and first_record["per_gate_state_digest_trace"] == []
                and first_record[
                    "approximation_selection_witness_requested"
                ]
                is False
                and first_record[
                    "approximation_selection_witnesses"
                ]
                is None,
                f"{builtin} enabled timer-external evidence without opt-in",
            )
            if builtin == "affine-reversible":
                observer_disabled = run(
                    builtin_command
                    + [
                        "--no-trace-nonzero-amplitudes",
                        "--no-verify-each-gate",
                    ],
                    environment=environment,
                )
                require(
                    observer_disabled.returncode == 0,
                    observer_disabled.stderr,
                )
                observer_disabled_record = json.loads(
                    observer_disabled.stdout
                )
                require(
                    observer_disabled_record["execution_policy_digest"]
                    == first_record["execution_policy_digest"]
                    and observer_disabled_record[
                        "observer_evidence_policy_digest"
                    ]
                    != first_record[
                        "observer_evidence_policy_digest"
                    ],
                    "observer-only trace/verification choices leaked into "
                    "the state-evolution policy digest",
                )
            require(
                first_record["structural_zero_authority"]
                == "not_applicable"
                and first_record["structural_zero_decisions"] == 0
                and first_record["structural_false_zero_events"] == 0
                and first_record["structural_false_zero_measurement"]
                == "not_applicable_no_structural_zero_deletion",
                f"{builtin} emitted ambiguous dense structural-zero evidence",
            )

            first_trace = first_record["gate_traces"][0]
            require(
                isinstance(first_trace["candidate_blocks"], int)
                and isinstance(first_trace["input_active_blocks"], int)
                and 0.0 <= first_trace["active_block_ratio"] <= 1.0
                and 0.0 <= first_trace["zero_block_ratio"] <= 1.0
                and abs(
                    first_trace["active_block_ratio"]
                    + first_trace["zero_block_ratio"]
                    - 1.0
                )
                <= 1.0e-15
                and first_trace["block_ratio_scope"]
                == "all_logical_blocks_in_representation",
                f"{builtin} omitted block-support telemetry",
            )
            require(
                first_trace["estimator_authority"] == "disabled"
                and first_trace["zero_estimator_prediction_valid"] is False
                and first_trace["zero_estimator_observation_valid"] is False
                and first_trace[
                    "predicted_candidate_zero_block_ratio"
                ]
                is None
                and first_trace[
                    "observed_candidate_zero_block_ratio"
                ]
                is None
                and first_trace["estimator_model_maturity"] is None
                and "predicted_zero_block_ratio" not in first_trace
                and "observed_zero_block_ratio" not in first_trace
                and "zero_estimator_confidence" not in first_trace
                and first_trace["zero_estimator_elapsed_ns"] == 0.0
                and first_trace["zero_estimator_observations"] == 0,
                f"{builtin} fabricated estimator evidence while disabled",
            )
            require(
                first_trace["structural_zero_authority"]
                == "not_applicable"
                and first_trace["structural_zero_decisions"] == 0
                and first_trace["structural_false_zero_events"] == 0,
                f"{builtin} fabricated a dense structural deletion",
            )
            require(
                first_trace["sparse_inverse_radix_sort_builds"] == 0
                and first_trace[
                    "sparse_inverse_sorted_validation_builds"
                ]
                == 0
                and first_trace[
                    "external_all_active_direct_commits"
                ]
                == 0
                and first_trace[
                    "external_diagonal_support_fast_path_commits"
                ]
                == 0,
                f"{builtin} fabricated sparse-inverse construction",
            )

        # A sparse 27-qubit state is cheap to evolve but intentionally exceeds
        # the registered host-export cap.  The failure occurs after one gate
        # and the normal backend Finalize boundary, so the record proves that
        # later failures distinguish an already-completed fence from a
        # pre-execution failure without reclassifying it as "not required".
        post_gate_failure_circuit = (
            temporary_path / "post-gate-export-failure.json"
        )
        hadamard = 1.0 / math.sqrt(2.0)
        post_gate_failure_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 27,
                    "seed": 13,
                    "gates": [
                        {
                            "name": "external-h",
                            "targets": [26],
                            "controls": [],
                            "matrix": [
                                [hadamard, 0.0],
                                [hadamard, 0.0],
                                [hadamard, 0.0],
                                [-hadamard, 0.0],
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        post_gate_failure = run(
            [
                str(sparseq_run),
                "--circuit",
                str(post_gate_failure_circuit),
                "--backend",
                "block_sparse",
                "--precision",
                "fp64",
                "--block-bits",
                "1",
                "--no-verify-each-gate",
                "--final-state-evidence",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(
            post_gate_failure.returncode == 1,
            "post-gate export-cap failure unexpectedly passed",
        )
        post_gate_failure_record = json.loads(post_gate_failure.stdout)
        require(
            post_gate_failure_record["status"] == "FAIL"
            and post_gate_failure_record["gates_applied"] == 1
            and post_gate_failure_record["failure_backend_fence_status"]
            == "already_completed_before_failure_elapsed_measurement"
            and post_gate_failure_record[
                "failure_elapsed_includes_backend_fence"
            ]
            is True
            and post_gate_failure_record[
                "primary_timing_comparable"
            ]
            is False
            and post_gate_failure_record["elapsed_ns"] is None
            and post_gate_failure_record[
                "elapsed_ns_including_transformation_preprocessing"
            ]
            is None
            and isinstance(
                post_gate_failure_record["failure_wall_elapsed_ns"],
                float,
            )
            and post_gate_failure_record[
                "failure_wall_elapsed_scope"
            ]
            == (
                "execution_start through exception and successful backend "
                "fence; may include partial observer/reference work"
            )
            and post_gate_failure_record["timing_scope"]
            == "not_comparable_failure_record_primary_timing_unavailable",
            "post-gate failure did not preserve its completed fence",
        )

        explicit_exact = run(
            [
                str(sparseq_run),
                "--builtin",
                "ghz",
                "--qubits",
                "4",
                "--backend",
                "cpu_reference",
                "--accuracy-contract",
                "exact",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(
            explicit_exact.returncode == 0,
            "a non-budgeted backend rejected the common explicit exact "
            f"contract: {explicit_exact.stderr}",
        )
        explicit_exact_record = json.loads(explicit_exact.stdout)
        require(
            explicit_exact_record["accuracy_contract_id"] == "exact"
            and explicit_exact_record[
                "accuracy_contract_target_squared_fidelity"
            ]
            == 1.0
            and explicit_exact_record["approximation_policy_digest"] is None,
            "the explicit exact contract fabricated approximation evidence",
        )

        budgeted_circuit = temporary_path / "budgeted-rx.json"
        angle = 0.01
        cosine = math.cos(angle / 2.0)
        sine = math.sin(angle / 2.0)
        budgeted_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 4,
                    "seed": 90210,
                    "gates": [
                        {
                            "name": "small-rx",
                            "targets": [2],
                            "controls": [],
                            "matrix": [
                                [cosine, 0.0],
                                [0.0, -sine],
                                [0.0, -sine],
                                [cosine, 0.0],
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        concentration_base = [
            str(sparseq_run),
            "--circuit",
            str(budgeted_circuit),
            "--backend",
            "block_sparse",
            "--precision",
            "fp64",
            "--block-bits",
            "1",
            "--output",
            "-",
        ]
        concentration_replay = run(
            concentration_base + ["--verify-each-gate"],
            environment=environment,
        )
        require(
            concentration_replay.returncode == 0,
            concentration_replay.stderr,
        )
        concentration_record = json.loads(concentration_replay.stdout)
        concentration = concentration_record[
            "reference_block_mass_concentration_trace"
        ]
        require(
            concentration["schema_version"] == 1
            and concentration["scope"]
            == (
                "timer_external_post_gate_cpu_dense_reference_physical_"
                "block_mass_concentration"
            )
            and concentration["deletion_authority"] == "none"
            and concentration["realized_performance"] is False
            and concentration["block_bits"] == 1
            and concentration["block_amplitudes"] == 2
            and concentration["logical_blocks"] == 8
            and concentration["gate_count"] == 1
            and len(concentration["gates"]) == 1
            and 17
            <= concentration["long_double_max_digits10"]
            <= 40
            and concentration["mass_boundary_certificate_semantics"]
            == (
                "approximate_tiers_store_long_double_decimal_boundary_"
                "products_retained_lhs_ge_rhs_previous_lhs_lt_rhs"
            )
            and concentration["sorted_payload_digest_semantics"]
            == (
                "sha256_over_domain_geometry_and_mass_sorted_nonzero_"
                "block_ids_with_canonical_zero_binary64_payload_bits"
            )
            and concentration["evidence_elapsed_ns"] > 0.0,
            "reference mass-concentration scope or geometry is incomplete",
        )
        mass_gate = concentration["gates"][0]
        require(
            mass_gate["gate_index"] == 0
            and Decimal(mass_gate["reference_norm2_decimal"]) > 0
            and len(
                mass_gate["sorted_nonzero_block_payload_digest"]
            )
            == len("sha256:") + 64
            and mass_gate[
                "sorted_nonzero_block_payload_digest"
            ].startswith("sha256:")
            and mass_gate["exact_nonzero_blocks"] == 2
            and math.isclose(
                mass_gate["exact_nonzero_block_ratio"], 0.25
            ),
            "known two-block state has incorrect exact support",
        )
        mass_tiers = mass_gate["tiers"]
        expected_contracts = ["exact", "f9999", "f99", "f95", "f90"]
        require(
            [tier["contract_id"] for tier in mass_tiers]
            == expected_contracts
            and [
                tier["target_squared_fidelity_numerator"]
                for tier in mass_tiers
            ]
            == [10_000, 9_999, 9_900, 9_500, 9_000]
            and all(
                tier["target_squared_fidelity_denominator"] == 10_000
                for tier in mass_tiers
            ),
            "reference mass concentration omitted a fixed rational tier",
        )
        retained_blocks = [tier["k_f"] for tier in mass_tiers]
        require(
            retained_blocks == [2, 1, 1, 1, 1]
            and all(
                retained_blocks[index]
                >= retained_blocks[index + 1]
                for index in range(len(retained_blocks) - 1)
            ),
            "known dominant-block state has invalid or non-monotone k_F",
        )
        require(
            mass_tiers[0]["mass_boundary_certificate"] is None,
            "exact tier must use exact-support rather than a mass boundary",
        )
        reference_norm_decimal = Decimal(
            mass_gate["reference_norm2_decimal"]
        )
        digits = concentration["long_double_max_digits10"]
        for tier in mass_tiers[1:]:
            certificate = tier["mass_boundary_certificate"]
            require(
                certificate["numeric_format"]
                == "scientific_decimal_long_double_max_digits10",
                "approximate tier omitted its numeric witness format",
            )
            retained = Decimal(
                certificate["retained_mass_decimal"]
            )
            previous = Decimal(
                certificate["previous_retained_mass_decimal"]
            )
            retained_lhs = Decimal(
                certificate["retained_threshold_lhs_decimal"]
            )
            previous_lhs = Decimal(
                certificate["previous_threshold_lhs_decimal"]
            )
            rhs = Decimal(certificate["threshold_rhs_decimal"])
            denominator = Decimal(
                tier["target_squared_fidelity_denominator"]
            )
            numerator = Decimal(
                tier["target_squared_fidelity_numerator"]
            )
            product_scale = max(
                abs(retained_lhs),
                abs(previous_lhs),
                abs(rhs),
                Decimal(1),
            )
            tolerance = (
                Decimal(10) ** Decimal(-(digits - 3))
            ) * product_scale
            require(
                retained >= previous >= 0
                and retained_lhs >= rhs
                and previous_lhs < rhs
                and abs(retained_lhs - retained * denominator)
                <= tolerance
                and abs(
                    previous_lhs - previous * denominator
                )
                <= tolerance
                and abs(rhs - reference_norm_decimal * numerator)
                <= tolerance,
                "mass-boundary witness failed its threshold/minimality "
                "self-check",
            )
        summaries = concentration["tier_gate_lifetime_summaries"]
        require(
            len(summaries) == 5
            and [summary["contract_id"] for summary in summaries]
            == expected_contracts
            and all(
                summary[
                    "gate_lifetime_k_f_auc_block_gate_steps"
                ]
                == retained_blocks[index]
                and math.isclose(
                    summary["gate_lifetime_rho_f_auc_gate_steps"],
                    mass_tiers[index]["rho_f"],
                )
                and math.isclose(
                    summary["mean_k_f"], retained_blocks[index]
                )
                for index, summary in enumerate(summaries)
            ),
            "single-gate lifetime AUC is not complete",
        )

        # Four equal-mass physical blocks exercise k_F > 1 and the
        # mass-tie rule. Replaying the same gates with +0.0 versus -0.0
        # matrix components also verifies that the payload fingerprint treats
        # both signed zeros canonically.
        hadamard_scale = 1.0 / math.sqrt(2.0)
        uniform_traces: list[dict[str, object]] = []
        for zero_label, signed_zero in (
            ("positive-zero", 0.0),
            ("negative-zero", -0.0),
        ):
            uniform_circuit = (
                temporary_path / f"uniform-mass-{zero_label}.json"
            )
            hadamard_matrix = [
                [hadamard_scale, signed_zero],
                [hadamard_scale, signed_zero],
                [hadamard_scale, signed_zero],
                [-hadamard_scale, signed_zero],
            ]
            uniform_circuit.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "num_qubits": 4,
                        "seed": 90212,
                        "gates": [
                            {
                                "name": "h-q2",
                                "targets": [2],
                                "controls": [],
                                "matrix": hadamard_matrix,
                            },
                            {
                                "name": "h-q3",
                                "targets": [3],
                                "controls": [],
                                "matrix": hadamard_matrix,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            uniform_replay = run(
                [
                    str(sparseq_run),
                    "--circuit",
                    str(uniform_circuit),
                    "--backend",
                    "block_sparse",
                    "--precision",
                    "fp64",
                    "--block-bits",
                    "1",
                    "--verify-each-gate",
                    "--output",
                    "-",
                ],
                environment=environment,
            )
            require(uniform_replay.returncode == 0, uniform_replay.stderr)
            uniform_traces.append(
                json.loads(uniform_replay.stdout)[
                    "reference_block_mass_concentration_trace"
                ]
            )

        positive_uniform = uniform_traces[0]
        negative_uniform = uniform_traces[1]
        require(
            [
                gate["sorted_nonzero_block_payload_digest"]
                for gate in positive_uniform["gates"]
            ]
            == [
                gate["sorted_nonzero_block_payload_digest"]
                for gate in negative_uniform["gates"]
            ],
            "signed zero changed the canonical reference payload digest",
        )
        uniform_final_gate = positive_uniform["gates"][-1]
        require(
            uniform_final_gate["exact_nonzero_blocks"] == 4
            and [
                tier["k_f"] for tier in uniform_final_gate["tiers"]
            ]
            == [4, 4, 4, 4, 4]
            and all(
                math.isclose(tier["rho_f"], 0.5)
                for tier in uniform_final_gate["tiers"]
            ),
            "equal-mass blocks did not exercise the deterministic k_F tie",
        )
        digest_payload = bytearray()
        digest_domain = (
            b"sparseq-reference-mass-sorted-nonzero-block-payload-v1"
        )
        digest_payload.extend(struct.pack("<Q", len(digest_domain)))
        digest_payload.extend(digest_domain)
        digest_payload.extend(struct.pack("<Q", 2))
        digest_payload.extend(struct.pack("<Q", 8))
        digest_payload.extend(struct.pack("<Q", 4))
        uniform_amplitude = hadamard_scale * hadamard_scale
        for logical_block_id in (0, 2, 4, 6):
            digest_payload.extend(struct.pack("<Q", logical_block_id))
            digest_payload.extend(struct.pack("<d", uniform_amplitude))
            digest_payload.extend(struct.pack("<d", 0.0))
            digest_payload.extend(struct.pack("<d", 0.0))
            digest_payload.extend(struct.pack("<d", 0.0))
        expected_uniform_digest = (
            "sha256:" + hashlib.sha256(digest_payload).hexdigest()
        )
        require(
            uniform_final_gate[
                "sorted_nonzero_block_payload_digest"
            ]
            == expected_uniform_digest,
            "mass-tie payload digest did not use ascending logical IDs",
        )

        concentration_timed = run(
            concentration_base + ["--no-verify-each-gate"],
            environment=environment,
        )
        require(concentration_timed.returncode == 0, concentration_timed.stderr)
        require(
            "reference_block_mass_concentration_trace"
            not in json.loads(concentration_timed.stdout),
            "unverified timed mode performed reference mass concentration",
        )
        empty_circuit = temporary_path / "empty-circuit.json"
        empty_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 3,
                    "seed": 17,
                    "gates": [],
                }
            ),
            encoding="utf-8",
        )
        empty_replay = run(
            [
                str(sparseq_run),
                "--circuit",
                str(empty_circuit),
                "--backend",
                "block_sparse",
                "--precision",
                "fp64",
                "--block-bits",
                "1",
                "--verify-each-gate",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(empty_replay.returncode == 0, empty_replay.stderr)
        empty_record = json.loads(empty_replay.stdout)
        empty_concentration = empty_record[
            "reference_block_mass_concentration_trace"
        ]
        require(
            empty_record["status"] == "PASS"
            and empty_record["verified_gate_count"] == 0
            and empty_record["verified_final_state"] is True
            and empty_concentration["gate_count"] == 0
            and empty_concentration["gates"] == []
            and all(
                summary[
                    "gate_lifetime_k_f_auc_block_gate_steps"
                ]
                == 0
                and summary[
                    "gate_lifetime_rho_f_auc_gate_steps"
                ]
                == 0.0
                and summary["mean_k_f"] == 0.0
                and summary["mean_rho_f"] == 0.0
                and summary["minimum_k_f"] == 0
                and summary["maximum_k_f"] == 0
                for summary in empty_concentration[
                    "tier_gate_lifetime_summaries"
                ]
            ),
            "zero-gate replay did not emit a well-defined empty mass trace",
        )
        diagonal_circuit = temporary_path / "external-rz.json"
        diagonal_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 4,
                    "seed": 90211,
                    "gates": [
                        {
                            "name": "external-rz",
                            "targets": [2],
                            "controls": [],
                            "matrix": [
                                [cosine, -sine],
                                [0.0, 0.0],
                                [0.0, 0.0],
                                [cosine, sine],
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        budgeted_base = [
            str(sparseq_run),
            "--circuit",
            str(budgeted_circuit),
            "--backend",
            "block_sparse_budgeted",
            "--precision",
            "fp64",
            "--block-bits",
            "1",
            "--approximation-interval",
            "1",
            "--output",
            "-",
        ]
        contract_targets = {
            "exact": 1.0,
            "f9999": 0.9999,
            "f99": 0.99,
            "f95": 0.95,
            "f90": 0.90,
        }
        contract_rationals = {
            "exact": (10_000, 10_000),
            "f9999": (9_999, 10_000),
            "f99": (9_900, 10_000),
            "f95": (9_500, 10_000),
            "f90": (9_000, 10_000),
        }
        contract_trace_budgets = {
            "exact": 0.0,
            "f9999": float.fromhex("0x1.47ae147ae147ap-7"),
            "f99": float.fromhex("0x1.9999999999999p-4"),
            "f95": float.fromhex("0x1.c9f25c5bfedd9p-3"),
            "f90": float.fromhex("0x1.43d136248490ep-2"),
        }
        policy_digests: set[str] = set()
        contract_policy_digests: dict[str, str] = {}
        for contract_id, target in contract_targets.items():
            policy_arguments = (
                [
                    "--approximation-policy",
                    "block-l2",
                    "--block-l2-threshold",
                    "0.006",
                ]
                if contract_id == "f90"
                else [
                    "--approximation-policy",
                    "retained-mass",
                    "--minimum-retained-mass",
                    "0",
                ]
            )
            result = run(
                budgeted_base
                + ["--accuracy-contract", contract_id]
                + policy_arguments,
                environment=environment,
            )
            require(result.returncode == 0, result.stderr)
            record = json.loads(result.stdout)
            require(
                record["status"] == "PASS"
                and record["backend"] == "block_sparse_budgeted",
                f"{contract_id} did not execute the budgeted backend",
            )
            require(
                record["approximation_backend_role"]
                == (
                    "export_based_cpu_correctness_oracle_"
                    "not_performance_backend"
                ),
                f"{contract_id} could be mistaken for a performance backend",
            )
            require(
                record["accuracy_contract_id"] == contract_id
                and record["accuracy_receipt_schema_version"] == 2
                and record["accuracy_composition_rule"]
                == "pure_state_trace_distance_sum_v2"
                and (
                    record[
                        "accuracy_contract_target_squared_fidelity_numerator"
                    ],
                    record[
                        "accuracy_contract_target_squared_fidelity_denominator"
                    ],
                )
                == contract_rationals[contract_id]
                and record["accuracy_contract_rounding_policy"]
                == (
                    "rational_target_budget_down_projection_interval_"
                    "outward_v2"
                )
                and abs(
                    record[
                        "accuracy_contract_target_squared_fidelity"
                    ]
                    - target
                )
                <= 1.0e-15
                and record["accuracy_contract_trace_distance_budget"]
                == contract_trace_budgets[contract_id]
                and record["approximation_policy_digest_scope"]
                == (
                    "complete_cli_policy_publication_mode_trace_v3_"
                    "rational_budget_outward_rounding"
                ),
                f"{contract_id} lost its immutable accuracy contract",
            )
            require(
                record["accuracy_validated"] is True
                and record["achieved_final_fidelity"] is not None
                and record["achieved_final_fidelity_squared"]
                == record["achieved_final_fidelity"]
                and 0.0 <= record["achieved_final_fidelity"] <= 1.0
                and 0.0 <= record["fidelity"] <= 1.0
                and record["achieved_final_fidelity"] + 2.0e-12
                >= target
                and record["norm_drift"]
                <= record["norm_drift_tolerance"],
                f"{contract_id} did not satisfy the registered acceptance rule",
            )
            digest = record["approximation_policy_digest"]
            require(
                isinstance(digest, str)
                and digest.startswith("sha256:")
                and len(digest) == 71
                and set(digest[7:]) != {"0"},
                f"{contract_id} emitted an unbound policy digest",
            )
            require(
                record["approximation_policy_digest_algorithm"]
                == "sha256"
                and record[
                    "approximation_experiment_policy_digest_algorithm"
                ]
                == "sha256",
                f"{contract_id} mislabeled a policy digest algorithm",
            )
            policy_digests.add(digest)
            contract_policy_digests[contract_id] = digest
            require(
                record["approximation_semantic_generation"] == 1
                and record["approximation_counters"]["policy_attempts"]
                == (0 if contract_id == "exact" else 1),
                f"{contract_id} emitted inconsistent ledger counters",
            )
            if contract_id == "exact":
                require(
                    record["approximation_receipt_count"] == 0
                    and record["approximation_cumulative_debit"] == 0.0
                    and record["relative_l2"] <= 1.0e-12,
                    "exact contract performed a deliberate deletion",
                )
            else:
                require(
                    record["approximation_receipt_count"] == 1
                    and record["approximation_cumulative_debit"] > 0.0
                    and record["approximation_counters"][
                        "approximation_commits"
                    ]
                    == 1
                    and record["approximation_receipts"][0][
                        "schema_version"
                    ]
                    == 2
                    and record["approximation_receipts"][0][
                        "policy_digest"
                    ]
                    == digest
                    and record["approximation_receipts"][0][
                        "policy_digest_algorithm"
                    ]
                    == "sha256"
                    and record["approximation_receipts"][0][
                        "contract_id"
                    ]
                    == contract_id,
                    f"{contract_id} did not publish a bound receipt",
                )
        require(
            len(policy_digests) == len(contract_targets),
            "policy digest did not bind every accuracy contract and policy",
        )
        digest_variants = (
            [
                "--accuracy-contract",
                "f99",
                "--approximation-policy",
                "retained-mass",
                "--minimum-retained-mass",
                "0.5",
            ],
            [
                "--accuracy-contract",
                "f99",
                "--approximation-policy",
                "retained-mass",
                "--minimum-retained-mass",
                "0",
                "--approximation-interval",
                "2",
            ],
            [
                "--accuracy-contract",
                "f90",
                "--approximation-policy",
                "block-l2",
                "--block-l2-threshold",
                "0.004",
            ],
        )
        variant_digests: set[str] = set()
        for arguments in digest_variants:
            variant = run(
                budgeted_base + arguments,
                environment=environment,
            )
            require(variant.returncode == 0, variant.stderr)
            variant_record = json.loads(variant.stdout)
            variant_digests.add(
                variant_record["approximation_policy_digest"]
            )
        require(
            len(variant_digests) == len(digest_variants)
            and contract_policy_digests["f99"] not in variant_digests
            and contract_policy_digests["f90"] not in variant_digests,
            "policy digest did not bind every policy parameter",
        )

        invalid_budgeted_cases = (
            (
                budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--precision",
                    "fp32",
                ],
                "require fp64",
            ),
            (
                budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--minimum-retained-mass",
                    "1.1",
                ],
                "must be in [0, 1]",
            ),
            (
                budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--approximation-policy",
                    "block-l2",
                    "--minimum-retained-mass",
                    "0.9",
                ],
                "requires --approximation-policy retained-mass",
            ),
            (
                budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--approximation-interval",
                    "0",
                ],
                "must be positive",
            ),
            (
                [
                    str(sparseq_run),
                    "--builtin",
                    "ghz",
                    "--qubits",
                    "4",
                    "--backend",
                    "block_sparse",
                    "--accuracy-contract",
                    "f99",
                    "--output",
                    "-",
                ],
                "require --backend block_sparse_budgeted",
            ),
            (
                budgeted_base
                + [
                    "--verification-backend",
                    "block_sparse_budgeted",
                ],
                "cannot be used as a verification backend",
            ),
            (
                [
                    str(sparseq_run),
                    "--builtin",
                    "ghz",
                    "--qubits",
                    "4",
                    "--backend",
                    "cpu_reference",
                    "--budgeted-signed-monomial-fast-path",
                    "--output",
                    "-",
                ],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                budgeted_base
                + ["--no-budgeted-signed-monomial-fast-path"],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                [
                    str(sparseq_run),
                    "--builtin",
                    "ghz",
                    "--qubits",
                    "4",
                    "--backend",
                    "cpu_reference",
                    "--budgeted-support-only-fast-path",
                    "--output",
                    "-",
                ],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                budgeted_base
                + ["--no-budgeted-support-only-fast-path"],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                budgeted_base
                + [
                    "--budgeted-projection-mode",
                    "mass_epoch_scoped",
                ],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                [
                    str(sparseq_run),
                    "--circuit",
                    str(budgeted_circuit),
                    "--backend",
                    "block_sparse_budgeted_cuda",
                    "--precision",
                    "fp64",
                    "--block-bits",
                    "1",
                    "--accuracy-contract",
                    "f99",
                    "--budgeted-projection-mode",
                    "fixed_scoped",
                    "--minimum-avoided-block-gate-uses",
                    "1",
                    "--output",
                    "-",
                ],
                "requires --budgeted-projection-mode mass_epoch_scoped",
            ),
            (
                [
                    str(sparseq_run),
                    "--builtin",
                    "ghz",
                    "--qubits",
                    "4",
                    "--backend",
                    "cpu_reference",
                    "--approximation-selection-witness",
                    "--output",
                    "-",
                ],
                "require --backend block_sparse_budgeted_cuda",
            ),
            (
                [
                    str(sparseq_run),
                    "--builtin",
                    "ghz",
                    "--qubits",
                    "4",
                    "--backend",
                    "cpu_reference",
                    "--no-verify-each-gate",
                    "--per-gate-state-digest-trace",
                    "--output",
                    "-",
                ],
                "requires --verify-each-gate",
            ),
        )
        for command, diagnostic in invalid_budgeted_cases:
            invalid_budgeted = run(command, environment=environment)
            require(
                invalid_budgeted.returncode == 1,
                f"invalid budgeted arguments passed: {command}",
            )
            require(
                diagnostic in invalid_budgeted.stderr,
                "invalid budgeted arguments lacked diagnostic "
                f"{diagnostic!r}: {invalid_budgeted.stderr}",
            )

        cuda_budgeted_base = [
            str(sparseq_run),
            "--circuit",
            str(budgeted_circuit),
            "--backend",
            "block_sparse_budgeted_cuda",
            "--precision",
            "fp64",
            "--block-bits",
            "1",
            "--accuracy-contract",
            "exact",
            "--approximation-interval",
            "2",
            "--output",
            "-",
        ]
        cuda_fast = run(
            cuda_budgeted_base
            + [
                "--budgeted-signed-monomial-fast-path",
                "--budgeted-support-only-fast-path",
            ],
            environment=environment,
        )
        if cuda_fast.returncode == 0:
            cuda_exact_trace = run(
                cuda_budgeted_base
                + [
                    "--budgeted-signed-monomial-fast-path",
                    "--budgeted-support-only-fast-path",
                    "--approximation-selection-witness",
                    "--per-gate-state-digest-trace",
                    "--verify-each-gate",
                    "--final-state-evidence",
                ],
                environment=environment,
            )
            require(
                cuda_exact_trace.returncode == 0,
                cuda_exact_trace.stderr,
            )
            diagonal_base = [
                str(sparseq_run),
                "--circuit",
                str(diagonal_circuit),
                "--backend",
                "block_sparse_cuda",
                "--precision",
                "fp64",
                "--block-bits",
                "1",
                "--no-certified-support",
                "--final-state-evidence",
                "--output",
                "-",
            ]
            diagonal_fast = run(
                diagonal_base
                + ["--external-diagonal-support-fast-path"],
                environment=environment,
            )
            diagonal_slow = run(
                diagonal_base
                + ["--no-external-diagonal-support-fast-path"],
                environment=environment,
            )
            require(diagonal_fast.returncode == 0, diagonal_fast.stderr)
            require(diagonal_slow.returncode == 0, diagonal_slow.stderr)
            diagonal_fast_record = json.loads(diagonal_fast.stdout)
            diagonal_slow_record = json.loads(diagonal_slow.stdout)
            fast_trace = diagonal_fast_record["gate_traces"][0]
            slow_trace = diagonal_slow_record["gate_traces"][0]
            require(
                diagonal_fast_record["final_state_digest"]
                == diagonal_slow_record["final_state_digest"]
                and diagonal_fast_record["exact_support_digest"]
                == diagonal_slow_record["exact_support_digest"],
                "external diagonal fast-path A/B changed exact state evidence",
            )
            require(
                diagonal_fast_record["execution_policy_digest"]
                != diagonal_slow_record["execution_policy_digest"],
                "execution-policy digest did not bind the external diagonal "
                "fast-path ablation",
            )
            require(
                fast_trace["support_proof"]
                == "diagonal_support_nonexpanding"
                and fast_trace["data_motion"]
                == "sparse_payload_support_nonexpanding"
                and fast_trace["candidate_blocks"] == 1
                and fast_trace[
                    "external_diagonal_support_fast_path_commits"
                ]
                == 1
                and slow_trace["support_proof"]
                == "post_gate_exact_reduction"
                and slow_trace["candidate_blocks"] == 2
                and slow_trace[
                    "external_diagonal_support_fast_path_commits"
                ]
                == 0
                and diagonal_fast_record["peak_allocated_bytes"]
                < diagonal_slow_record["peak_allocated_bytes"],
                "external diagonal fast-path CLI evidence did not expose "
                "support and memory savings",
            )
            cuda_default_support = run(
                cuda_budgeted_base
                + ["--budgeted-signed-monomial-fast-path"],
                environment=environment,
            )
            require(
                cuda_default_support.returncode == 0,
                cuda_default_support.stderr,
            )
            cuda_slow = run(
                cuda_budgeted_base
                + [
                    "--no-budgeted-signed-monomial-fast-path",
                    "--budgeted-support-only-fast-path",
                ],
                environment=environment,
            )
            require(cuda_slow.returncode == 0, cuda_slow.stderr)
            cuda_support_slow = run(
                cuda_budgeted_base
                + [
                    "--budgeted-signed-monomial-fast-path",
                    "--no-budgeted-support-only-fast-path",
                ],
                environment=environment,
            )
            require(
                cuda_support_slow.returncode == 0,
                cuda_support_slow.stderr,
            )
            cuda_scratch_off = run(
                cuda_budgeted_base
                + [
                    "--budgeted-signed-monomial-fast-path",
                    "--budgeted-support-only-fast-path",
                    "--no-gate-scratch-reuse",
                ],
                environment=environment,
            )
            require(
                cuda_scratch_off.returncode == 0,
                cuda_scratch_off.stderr,
            )
            cuda_fixed_scoped = run(
                cuda_budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--approximation-interval",
                    "1",
                    "--minimum-retained-mass",
                    "0",
                    "--budgeted-projection-mode",
                    "fixed_scoped",
                    "--approximation-selection-witness",
                    "--per-gate-state-digest-trace",
                    "--verify-each-gate",
                    "--final-state-evidence",
                ],
                environment=environment,
            )
            require(
                cuda_fixed_scoped.returncode == 0,
                cuda_fixed_scoped.stderr,
            )
            cuda_shadow = run(
                cuda_budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--approximation-interval",
                    "1",
                    "--minimum-retained-mass",
                    "0",
                    "--budgeted-projection-mode",
                    "fixed_scoped",
                    "--approximation-publication",
                    "shadow-no-delete",
                    "--approximation-selection-witness",
                    "--per-gate-state-digest-trace",
                    "--final-state-evidence",
                    "--verify-each-gate",
                    "--verify-final-state",
                ],
                environment=environment,
            )
            require(cuda_shadow.returncode == 0, cuda_shadow.stderr)
            cuda_mass_epoch = run(
                cuda_budgeted_base
                + [
                    "--accuracy-contract",
                    "f99",
                    "--budgeted-projection-mode",
                    "mass_epoch_scoped",
                    "--minimum-avoided-block-gate-uses",
                    "0",
                ],
                environment=environment,
            )
            require(
                cuda_mass_epoch.returncode == 0,
                cuda_mass_epoch.stderr,
            )
            fast_record = json.loads(cuda_fast.stdout)
            default_support_record = json.loads(
                cuda_default_support.stdout
            )
            slow_record = json.loads(cuda_slow.stdout)
            support_slow_record = json.loads(
                cuda_support_slow.stdout
            )
            scratch_off_record = json.loads(cuda_scratch_off.stdout)
            exact_trace_record = json.loads(cuda_exact_trace.stdout)
            fixed_scoped_record = json.loads(cuda_fixed_scoped.stdout)
            shadow_record = json.loads(cuda_shadow.stdout)
            mass_epoch_record = json.loads(cuda_mass_epoch.stdout)
            expected_scope = (
                "cuda_backend_contract_trigger_retained_mass_precision_"
                "geometry_signed_monomial_support_only_projection_mode_"
                "publication_mode_ordered_epoch_plan_roi_threshold_"
                "trace_v2_rational_budget_outward_rounding"
            )
            require(
                fast_record["approximation_policy_config"][
                    "budgeted_signed_monomial_fast_path"
                ]
                is True
                and slow_record["approximation_policy_config"][
                    "budgeted_signed_monomial_fast_path"
                ]
                is False,
                "CUDA budgeted CLI did not record the explicit fast-path "
                "ablation",
            )
            require(
                fast_record["approximation_policy_config"][
                    "budgeted_support_only_fast_path"
                ]
                is True
                and slow_record["approximation_policy_config"][
                    "budgeted_support_only_fast_path"
                ]
                is True
                and support_slow_record[
                    "approximation_policy_config"
                ]["budgeted_support_only_fast_path"]
                is False,
                "CUDA budgeted records omitted the explicit support-only "
                "classifier ablation",
            )
            require(
                default_support_record[
                    "approximation_policy_config"
                ]["budgeted_support_only_fast_path"]
                is True
                and default_support_record[
                    "approximation_policy_digest"
                ]
                == fast_record["approximation_policy_digest"]
                and default_support_record[
                    "approximation_experiment_policy_digest"
                ]
                == fast_record[
                    "approximation_experiment_policy_digest"
                ],
                "CUDA budgeted support-only default differs from explicit "
                "enablement",
            )
            require(
                fast_record["approximation_policy_digest"]
                != slow_record["approximation_policy_digest"]
                and fast_record[
                    "approximation_experiment_policy_digest"
                ]
                != slow_record[
                    "approximation_experiment_policy_digest"
                ],
                "CUDA and experiment policy digests did not bind the "
                "fast-path ablation",
            )
            require(
                fast_record["approximation_policy_digest"]
                != support_slow_record[
                    "approximation_policy_digest"
                ]
                and fast_record[
                    "approximation_experiment_policy_digest"
                ]
                != support_slow_record[
                    "approximation_experiment_policy_digest"
                ],
                "CUDA and experiment policy digests did not bind the "
                "support-only ablation",
            )
            require(
                fast_record["gate_scratch_reuse"] is True
                and fast_record["approximation_policy_config"][
                    "gate_scratch_reuse"
                ]
                is True
                and scratch_off_record["gate_scratch_reuse"] is False
                and scratch_off_record["approximation_policy_config"][
                    "gate_scratch_reuse"
                ]
                is False
                and fast_record["approximation_policy_config"][
                    "gate_scratch_reuse_effective"
                ]
                is False
                and scratch_off_record["approximation_policy_config"][
                    "gate_scratch_reuse_effective"
                ]
                is False
                and fast_record["approximation_policy_digest"]
                == scratch_off_record["approximation_policy_digest"]
                and fast_record[
                    "approximation_experiment_policy_digest"
                ]
                == scratch_off_record[
                    "approximation_experiment_policy_digest"
                ],
                "unused exact-backend gate scratch flag leaked into the "
                "CUDA budgeted semantic policy digest",
            )
            require(
                fast_record["approximation_policy_digest_scope"]
                == expected_scope
                and slow_record["approximation_policy_digest_scope"]
                == expected_scope
                and support_slow_record[
                    "approximation_policy_digest_scope"
                ]
                == expected_scope
                and scratch_off_record[
                    "approximation_policy_digest_scope"
                ]
                == expected_scope,
                "CUDA policy digest scope omitted the fast path",
            )
            require(
                fixed_scoped_record["approximation_policy_config"][
                    "budgeted_projection_mode"
                ]
                == "fixed_scoped"
                and mass_epoch_record["approximation_policy_config"][
                    "budgeted_projection_mode"
                ]
                == "mass_epoch_scoped"
                and mass_epoch_record["approximation_policy_config"][
                    "minimum_avoided_block_gate_uses"
                ]
                == 0
                and len(
                    mass_epoch_record["approximation_policy_config"][
                        "projection_opportunities"
                    ]
                )
                == 1
                and fixed_scoped_record["approximation_policy_digest"]
                != mass_epoch_record["approximation_policy_digest"]
                and fixed_scoped_record[
                    "approximation_experiment_policy_digest"
                ]
                != mass_epoch_record[
                    "approximation_experiment_policy_digest"
                ],
                "CUDA projection mode/epoch plan was not bound to evidence",
            )
            shadow_receipts = shadow_record.get(
                "approximation_shadow_receipts"
            )
            shadow_counters = shadow_record.get(
                "cuda_budgeted_pruning_counters"
            )
            require(
                shadow_record["approximation_publication_mode"]
                == "shadow_no_delete"
                and shadow_record["approximation_deletion_authority"]
                == "none_shadow_counterfactual_only"
                and shadow_record["shadow_trajectory_role"]
                == (
                    "exact_state_counterfactual_decision_trace_plus_shadow_"
                    "restoration_charged_proxy_not_pure_controller_and_not_"
                    "realized_approximate_trajectory"
                ),
                "CUDA shadow publication identity is incomplete",
            )
            require(
                shadow_record["approximation_receipt_count"] == 0
                and shadow_record["approximation_receipts"] == []
                and shadow_record["approximation_cumulative_debit"] == 0.0
                and shadow_record["approximation_semantic_generation"]
                == shadow_record["gates_applied"],
                "CUDA shadow publication changed the authoritative ledger",
            )
            require(
                isinstance(shadow_receipts, list)
                and len(shadow_receipts) == 1
                and shadow_record["approximation_shadow_receipt_count"] == 1
                and shadow_record["approximation_shadow_cumulative_debit"]
                > 0.0
                and shadow_receipts[0]["policy_digest"]
                == shadow_record["approximation_policy_digest"]
                and shadow_record[
                    "approximation_shadow_semantic_generation"
                ]
                == shadow_record["gates_applied"]
                and shadow_receipts[0]["post_semantic_generation"] == 1,
                "CUDA shadow receipt chain is not independently auditable: "
                f"receipts={shadow_receipts!r}, "
                f"count={shadow_record['approximation_shadow_receipt_count']!r}, "
                f"debit={shadow_record['approximation_shadow_cumulative_debit']!r}, "
                f"policy={shadow_record['approximation_policy_digest']!r}, "
                "generations="
                f"{shadow_record['approximation_semantic_generation']!r}/"
                f"{shadow_record['approximation_shadow_semantic_generation']!r}/"
                f"{shadow_record['gates_applied']!r}",
            )
            actual_selection_witnesses = fixed_scoped_record[
                "approximation_selection_witnesses"
            ]
            shadow_selection_witnesses = shadow_record[
                "approximation_shadow_selection_witnesses"
            ]
            require(
                fixed_scoped_record[
                    "approximation_selection_witness_requested"
                ]
                is True
                and shadow_record[
                    "approximation_selection_witness_requested"
                ]
                is True
                and fixed_scoped_record[
                    "approximation_selection_witness_count"
                ]
                == 1
                and fixed_scoped_record[
                    "approximation_shadow_selection_witness_count"
                ]
                == 0
                and len(actual_selection_witnesses) == 1
                and shadow_record[
                    "approximation_selection_witness_count"
                ]
                == 0
                and shadow_record[
                    "approximation_shadow_selection_witness_count"
                ]
                == 1
                and len(shadow_selection_witnesses) == 1,
                "CUDA commit/shadow witnesses were not routed to their "
                "receipt authorities",
            )
            actual_selection = actual_selection_witnesses[0]
            shadow_selection = shadow_selection_witnesses[0]
            require(
                actual_selection[
                    "approximately_deleted_logical_block_count"
                ]
                == 1
                and shadow_selection[
                    "approximately_deleted_logical_block_count"
                ]
                == 1
                and actual_selection["selection_digest"]
                == shadow_selection["selection_digest"]
                and actual_selection[
                    "receipt_selection_binding_semantics"
                ]
                == (
                    "receipt_coordinates_and_policy_digest_plus_selected_"
                    "logical_block_count_and_digest_not_full_receipt_"
                    "numeric_fields"
                )
                and shadow_selection[
                    "receipt_selection_binding_semantics"
                ]
                == actual_selection[
                    "receipt_selection_binding_semantics"
                ]
                and actual_selection[
                    "receipt_selection_binding_digest"
                ]
                == selection_binding_digest(actual_selection)
                and shadow_selection[
                    "receipt_selection_binding_digest"
                ]
                == selection_binding_digest(shadow_selection)
                and actual_selection[
                    "receipt_selection_binding_digest"
                ]
                != shadow_selection[
                    "receipt_selection_binding_digest"
                ],
                "shared first selection did not have a deterministic "
                "receipt-bound logical-ID witness",
            )
            mutated_count_selection = dict(actual_selection)
            mutated_count_selection[
                "approximately_deleted_logical_block_count"
            ] += 1
            require(
                selection_binding_digest(mutated_count_selection)
                != actual_selection[
                    "receipt_selection_binding_digest"
                ],
                "selection binding digest did not bind the serialized "
                "deletion count",
            )
            for receipt, witness in (
                (
                    fixed_scoped_record["approximation_receipts"][0],
                    actual_selection,
                ),
                (shadow_receipts[0], shadow_selection),
            ):
                require(
                    all(
                        receipt[field] == witness[field]
                        for field in (
                            "receipt_id",
                            "gate_index",
                            "operation_index",
                            "pre_semantic_generation",
                            "policy_digest",
                        )
                    ),
                    "selection witness identity is not 1:1 with its receipt",
                )
            require(
                exact_trace_record[
                    "approximation_selection_witness_requested"
                ]
                is True
                and exact_trace_record[
                    "approximation_selection_witness_count"
                ]
                == 0
                and exact_trace_record[
                    "approximation_selection_witnesses"
                ]
                == []
                and exact_trace_record[
                    "approximation_shadow_selection_witness_count"
                ]
                == 0
                and exact_trace_record[
                    "approximation_shadow_selection_witnesses"
                ]
                == [],
                "exact CUDA correctness replay fabricated selection evidence",
            )
            require(
                exact_trace_record["per_gate_state_digest_trace_count"] == 1
                and shadow_record["per_gate_state_digest_trace_count"] == 1
                and exact_trace_record["per_gate_state_digest_trace"][0][
                    "gate_index"
                ]
                == 0
                and exact_trace_record["per_gate_state_digest_trace"][0][
                    "final_state_digest"
                ]
                == shadow_record["per_gate_state_digest_trace"][0][
                    "final_state_digest"
                ]
                and exact_trace_record["final_state_digest"]
                == shadow_record["final_state_digest"]
                and exact_trace_record["execution_policy_digest"]
                == fast_record["execution_policy_digest"]
                and exact_trace_record["observer_evidence_policy_digest"]
                != fast_record["observer_evidence_policy_digest"],
                "exact A2 and shadow A3 are not bitwise comparable at every "
                "gate or observer choices leaked into state evolution",
            )
            require(
                isinstance(shadow_counters, dict)
                and shadow_counters["shadow_projection_attempts"] == 1
                and shadow_counters["shadow_admissions"] == 1
                and shadow_counters["shadow_publication_vetoes"] == 1
                and shadow_counters["shadow_restore_passes"] == 1
                and shadow_counters[
                    "shadow_restore_device_kernel_launches"
                ]
                == 2
                and shadow_counters["shadow_restore_host_scalar_bytes"] > 0
                and shadow_counters["shadow_restore_elapsed_ns"] > 0.0
                and shadow_counters["approximately_deleted_blocks"] == 0
                and shadow_counters["device_renormalizations"] == 0
                and shadow_counters["selection_witness_captures"] == 1
                and shadow_counters[
                    "selection_witness_device_to_host_bytes"
                ]
                > 0
                and shadow_counters["selection_witness_elapsed_ns"] >= 0.0,
                "CUDA shadow restoration counters are inconsistent",
            )
            require(
                shadow_record["relative_l2"] <= 1.0e-12
                and shadow_record["achieved_final_fidelity_squared"]
                >= 1.0 - 1.0e-12,
                "CUDA shadow publication changed the verified exact state",
            )
            require(
                fixed_scoped_record["approximation_publication_mode"]
                == "commit"
                and fixed_scoped_record[
                    "approximation_shadow_receipts"
                ]
                is None
                and fixed_scoped_record["approximation_policy_digest"]
                != shadow_record["approximation_policy_digest"]
                and fixed_scoped_record[
                    "approximation_experiment_policy_digest"
                ]
                != shadow_record[
                    "approximation_experiment_policy_digest"
                ]
                and fixed_scoped_record["execution_policy_digest"]
                != shadow_record["execution_policy_digest"],
                "publication mode was not isolated by all policy digests",
            )
            mass_counters = mass_epoch_record[
                "cuda_budgeted_pruning_counters"
            ]
            require(
                mass_counters["mass_epoch_opportunities"] == 1
                and mass_counters["roi_preflight_vetoes"] == 1
                and mass_counters["roi_evaluations"] == 0
                and mass_epoch_record["approximation_receipt_count"] == 0,
                "zero-horizon mass epoch did not fail closed before selection",
            )
            for label, record in (
                ("fast", fast_record),
                ("slow", slow_record),
            ):
                counters = record.get(
                    "cuda_budgeted_pruning_counters"
                )
                require(
                    isinstance(counters, dict)
                    and counters.get("support_only_scans") == 1
                    and counters.get("support_only_candidate_blocks") == 2
                    and counters.get("mass_measurements") == 0
                    and counters.get("device_radix_sorts") == 0
                    and counters.get(
                        "structural_zero_witnessed_decisions"
                    )
                    == 0
                    and counters.get(
                        "structural_false_zero_vetoes"
                    )
                    == 0
                    and counters.get(
                        "structural_zero_witness_payload_bytes_read"
                    )
                    == 0,
                    f"CUDA budgeted {label} record did not serialize the "
                    "all-active support-only scan exactly",
                )
            support_slow_counters = support_slow_record.get(
                "cuda_budgeted_pruning_counters"
            )
            require(
                isinstance(support_slow_counters, dict)
                and support_slow_counters.get("support_only_scans") == 0
                and support_slow_counters.get(
                    "support_only_candidate_blocks"
                )
                == 0
                and support_slow_counters.get("mass_measurements") == 1
                and support_slow_counters.get("device_radix_sorts") == 0
                and support_slow_counters.get(
                    "structural_zero_witnessed_decisions"
                )
                == 0,
                "disabled support-only CLI ablation did not recover the "
                "legacy exact mass scan",
            )
        else:
            require(
                "unknown or unavailable backend: block_sparse_budgeted_cuda"
                in cuda_fast.stderr,
                "CUDA budgeted CLI test failed for an unexpected reason: "
                + cuda_fast.stderr,
            )

        schedule_circuit = temporary_path / "schedule.json"
        hadamard_scale = 1.0 / math.sqrt(2.0)
        schedule_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 3,
                    "seed": 4401,
                    "gates": [
                        {
                            "name": "h0",
                            "targets": [0],
                            "controls": [],
                            "matrix": [
                                [hadamard_scale, 0.0],
                                [hadamard_scale, 0.0],
                                [hadamard_scale, 0.0],
                                [-hadamard_scale, 0.0],
                            ],
                        },
                        {
                            "name": "x1",
                            "targets": [1],
                            "controls": [],
                            "matrix": [
                                [0.0, 0.0],
                                [1.0, 0.0],
                                [1.0, 0.0],
                                [0.0, 0.0],
                            ],
                        },
                        {
                            "name": "z0",
                            "targets": [0],
                            "controls": [],
                            "matrix": [
                                [1.0, 0.0],
                                [0.0, 0.0],
                                [0.0, 0.0],
                                [-1.0, 0.0],
                            ],
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        scheduled = run(
            [
                str(sparseq_run),
                "--circuit",
                str(schedule_circuit),
                "--backend",
                "block_sparse",
                "--precision",
                "fp64",
                "--block-bits",
                "0",
                "--gate-schedule",
                "greedy-locality",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(scheduled.returncode == 0, scheduled.stderr)
        scheduled_record = json.loads(scheduled.stdout)
        require(
            scheduled_record["status"] == "PASS"
            and scheduled_record["gate_schedule"]
            == "greedy_payload_locality"
            and scheduled_record[
                "gate_schedule_scheduled_to_original"
            ]
            == [0, 2, 1]
            and scheduled_record[
                "gate_schedule_reordered_pair_proof_count"
            ]
            == 1
            and scheduled_record[
                "gate_schedule_reordered_pair_proofs"
            ][0]["kind"]
            == "disjoint_resources"
            and scheduled_record["accuracy_validated"] is True
            and scheduled_record["accuracy_scope"]
            == (
                "per_gate_scheduled_cpu_dense_and_"
                "original_order_final_differential"
            )
            and scheduled_record["verified_each_gate"] is True
            and scheduled_record["verified_gate_count"]
            == scheduled_record["gates_applied"]
            and scheduled_record["verified_final_state"] is True
            and scheduled_record["final_state_observables_validated"] is True
            and scheduled_record[
                "computational_basis_probability_total_variation_distance"
            ]
            <= 1.0e-12
            and scheduled_record[
                "max_single_qubit_z_expectation_error"
            ]
            <= 1.0e-12
            and scheduled_record["hamming_weight_expectation_error"]
            <= 1.0e-12
            and scheduled_record["relative_l2"] <= 1.0e-12
            and scheduled_record[
                "elapsed_ns_including_transformation_preprocessing"
            ]
            >= scheduled_record[
                "elapsed_ns_including_layout_preprocessing"
            ],
            "proof-valid CLI scheduling did not preserve original semantics",
        )
        require(
            (
                "scheduled CPU-dense per-gate differential verification"
                in scheduled_record["timing_scope"]
            )
            and (
                "original-order final-state exports and comparisons, "
                "distribution, and observable metrics are performed after "
                "and excluded from this timer"
                in scheduled_record["timing_scope"]
            ),
            "scheduled verification timing scope is ambiguous",
        )

        shadow_flag = run(
            builtin_command + ["--zero-estimator-shadow"],
            environment=environment,
        )
        require(shadow_flag.returncode == 0, shadow_flag.stderr)
        shadow_record = json.loads(shadow_flag.stdout)
        require(
            shadow_record["zero_estimator_shadow"] is True
            and shadow_record["execution_policy_digest"]
            == first_record["execution_policy_digest"]
            and shadow_record["observer_evidence_policy_digest"]
            != first_record["observer_evidence_policy_digest"],
            "CLI did not preserve the explicit zero-estimator policy",
        )
        require(
            shadow_record["zero_estimator_evaluation_scope"]
            == "enabled_but_no_supported_predictions"
            and shadow_record["zero_estimator_predictions"] == 0
            and shadow_record["zero_estimator_observations"] == 0,
            "unsupported CPU shadow mode did not remain explicit",
        )
        require(
            all(
                trace["estimator_authority"] == "disabled"
                and trace["zero_estimator_prediction_valid"] is False
                and trace["zero_estimator_observation_valid"] is False
                for trace in shadow_record["gate_traces"]
            ),
            "CPU execution claimed CUDA shadow-estimator evidence",
        )

        evidence_command = [
            str(sparseq_run),
            "--builtin",
            "controlled-mixing",
            "--qubits",
            "6",
            "--depth",
            "7",
            "--active-qubits",
            "3",
            "--seed",
            "769",
            "--precision",
            "fp64",
            "--block-bits",
            "3",
            "--no-verify-each-gate",
            "--final-state-evidence",
            "--output",
            "-",
        ]
        evidence_records: list[dict[str, object]] = []
        for backend in ("cpu_reference", "block_sparse"):
            result = run(
                evidence_command
                + [
                    "--backend",
                    backend,
                ],
                environment=environment,
            )
            require(result.returncode == 0, result.stderr)
            record = json.loads(result.stdout)
            evidence_records.append(record)
            require(
                record["final_state_evidence_requested"] is True
                and record["final_state_evidence_scope"]
                == "post_timer_backend_export_and_host_digest",
                f"{backend} did not emit timer-external state evidence",
            )
            for field in (
                "circuit_semantic_digest",
                "final_state_digest",
                "final_state_semantic_digest",
                "exact_support_digest",
            ):
                value = record[field]
                require(
                    isinstance(value, str)
                    and value.startswith("sha256:")
                    and len(value) == 71,
                    f"{backend} emitted malformed {field}",
                )
            require(
                record["exact_support_amplitudes"] == 9
                and record["final_state_amplitudes"] == 64
                and record["final_state_finite"] is True,
                f"{backend} emitted invalid support evidence",
            )
            require(
                record["accuracy_validated"] is False
                and "final validation excluded" in record["timing_scope"],
                f"{backend} evidence contaminated the performance scope",
            )
            require(
                record["structural_false_zero_events"] == 0
                and record["structural_zero_decisions"] >= 0
                and (
                    (
                        backend == "block_sparse"
                        and record["structural_zero_authority"]
                        == "exact_candidate_payload_witness"
                        and record["structural_false_zero_measurement"]
                        == (
                            "backend_internal_prepublication_"
                            "exact_candidate_payload_witness"
                        )
                    )
                    or (
                        backend == "cpu_reference"
                        and record["structural_zero_authority"]
                        == "not_applicable"
                        and record["structural_zero_decisions"] == 0
                        and record["structural_false_zero_measurement"]
                        == "not_applicable_no_structural_zero_deletion"
                    )
                ),
                f"{backend} omitted backend-internal structural-zero evidence",
            )
        for field in (
            "circuit_digest",
            "circuit_semantic_digest",
            "final_state_digest",
            "final_state_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
        ):
            require(
                evidence_records[0][field] == evidence_records[1][field],
                f"CPU and sparse evidence differ in {field}",
            )
        verified_replay = run(
            evidence_command
            + [
                "--backend",
                "block_sparse",
                "--verify-final-state",
                "--verification-backend",
                "cpu_reference",
            ],
            environment=environment,
        )
        require(verified_replay.returncode == 0, verified_replay.stderr)
        verified_record = json.loads(verified_replay.stdout)
        require(
            verified_record["accuracy_validated"] is True
            and verified_record["verified_final_state"] is True
            and verified_record["final_state_observables_validated"] is True
            and verified_record["accuracy_scope"]
            == "final_state_cpu_reference_differential"
            and verified_record["verification_mode"]
            == "final_state_differential"
            and verified_record[
                "computational_basis_probability_total_variation_distance"
            ]
            <= 1.0e-12
            and verified_record[
                "max_single_qubit_z_expectation_error"
            ]
            <= 1.0e-12
            and verified_record["hamming_weight_expectation_error"]
            <= 1.0e-12
            and verified_record["relative_l2"] <= 1.0e-12,
            "timer-external final-state differential was not validated",
        )
        require(
            "final exports, digest, and comparison excluded"
            in verified_record["timing_scope"],
            "final-state verification scope is ambiguous",
        )
        per_gate_replay = run(
            evidence_command
            + [
                "--backend",
                "block_sparse",
                "--verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                "cpu_reference",
            ],
            environment=environment,
        )
        require(per_gate_replay.returncode == 0, per_gate_replay.stderr)
        per_gate_record = json.loads(per_gate_replay.stdout)
        require(
            per_gate_record["accuracy_scope"]
            == "per_gate_cpu_dense_differential"
            and per_gate_record["verification_mode"]
            == "per_gate_cpu_dense_and_final_state_differential"
            and per_gate_record["verified_each_gate"] is True
            and per_gate_record["verified_gate_count"]
            == per_gate_record["gates_applied"]
            and per_gate_record["verified_final_state"] is True
            and per_gate_record["final_state_observables_validated"] is True
            and per_gate_record[
                "final_state_observable_comparison_scope"
            ]
            == "post_timer_normalized_computational_basis_probabilities"
            and per_gate_record[
                "computational_basis_probability_total_variation_distance"
            ]
            <= 1.0e-12
            and per_gate_record[
                "max_single_qubit_z_expectation_error"
            ]
            <= 1.0e-12
            and per_gate_record["hamming_weight_expectation_error"]
            <= 1.0e-12,
            "per-gate CPU replay omitted final-state/observable evidence",
        )
        require(
            "distribution, and observable metrics are performed after"
            in per_gate_record["timing_scope"],
            "per-gate replay did not exclude final metrics from its timer",
        )
        per_gate_mass = per_gate_record[
            "reference_block_mass_concentration_trace"
        ]
        require(
            per_gate_mass["gate_count"]
            == per_gate_record["gates_applied"]
            and len(per_gate_mass["gates"])
            == per_gate_record["gates_applied"]
            and [
                gate["gate_index"] for gate in per_gate_mass["gates"]
            ]
            == list(range(per_gate_record["gates_applied"])),
            "per-gate mass concentration is not gate-complete",
        )
        for gate in per_gate_mass["gates"]:
            gate_k = [tier["k_f"] for tier in gate["tiers"]]
            require(
                gate[
                    "sorted_nonzero_block_payload_digest"
                ].startswith("sha256:")
                and len(
                    gate[
                        "sorted_nonzero_block_payload_digest"
                    ]
                )
                == len("sha256:") + 64
                and [tier["contract_id"] for tier in gate["tiers"]]
                == ["exact", "f9999", "f99", "f95", "f90"]
                and gate_k[0] == gate["exact_nonzero_blocks"]
                and gate["tiers"][0][
                    "mass_boundary_certificate"
                ]
                is None
                and all(
                    tier["mass_boundary_certificate"] is not None
                    for tier in gate["tiers"][1:]
                )
                and all(
                    gate_k[index] >= gate_k[index + 1]
                    for index in range(len(gate_k) - 1)
                ),
                "per-gate k_F is incomplete or non-monotone",
            )
        for tier_index, summary in enumerate(
            per_gate_mass["tier_gate_lifetime_summaries"]
        ):
            require(
                summary[
                    "gate_lifetime_k_f_auc_block_gate_steps"
                ]
                == sum(
                    gate["tiers"][tier_index]["k_f"]
                    for gate in per_gate_mass["gates"]
                )
                and math.isclose(
                    summary[
                        "gate_lifetime_rho_f_auc_gate_steps"
                    ],
                    sum(
                        gate["tiers"][tier_index]["rho_f"]
                        for gate in per_gate_mass["gates"]
                    ),
                ),
                "gate-lifetime mass summary is not trace-complete",
            )

        block_builtin_cases = (
            ("block-monomial-epoch", 1, 8),
            ("monomial-mixing-hybrid", 2, 20),
        )
        for builtin, epochs, expected_gates in block_builtin_cases:
            builtin_command = [
                str(sparseq_run),
                "--builtin",
                builtin,
                "--qubits",
                "8",
                "--block-bits",
                "3",
                "--depth",
                "8",
                "--epochs",
                str(epochs),
                "--seed",
                "1543",
                "--backend",
                "cpu_reference",
                "--precision",
                "fp64",
                "--trace-nonzero-amplitudes",
                "--output",
                "-",
            ]
            first = run(builtin_command, environment=environment)
            second = run(builtin_command, environment=environment)
            require(first.returncode == 0, first.stderr)
            require(second.returncode == 0, second.stderr)
            first_record = json.loads(first.stdout)
            second_record = json.loads(second.stdout)
            require(first_record["status"] == "PASS", f"{builtin} did not pass")
            require(
                first_record["benchmark"] == builtin
                and first_record["block_bits"] == 3,
                f"{builtin} evidence lost its block-boundary identity",
            )
            require(
                first_record["requested_depth"] == 8
                and first_record["requested_epochs"] == epochs,
                f"{builtin} evidence lost its epoch parameters",
            )
            require(
                first_record["gates_applied"] == expected_gates
                and len(first_record["gate_traces"]) == expected_gates,
                f"{builtin} emitted the wrong epoch gate count",
            )
            require(
                first_record["circuit_digest"] == second_record["circuit_digest"],
                f"{builtin} is not deterministic for a fixed seed",
            )
            if builtin == "block-monomial-epoch":
                require(
                    first_record["gate_traces"][-1]["nonzero_amplitudes"] == 1,
                    "block-monomial epoch changed support cardinality",
                )
            else:
                require(
                    first_record["gate_traces"][7]["nonzero_amplitudes"] == 1
                    and first_record["gate_traces"][8]["nonzero_amplitudes"] == 2
                    and first_record["gate_traces"][9]["nonzero_amplitudes"] == 2,
                    "hybrid H/Rz boundary did not expose 1 -> 2 -> 2 support",
                )

        invalid_boundary = run(
            [
                str(sparseq_run),
                "--builtin",
                "block-monomial-epoch",
                "--qubits",
                "6",
                "--block-bits",
                "5",
                "--depth",
                "8",
                "--backend",
                "cpu_reference",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(invalid_boundary.returncode == 1, "invalid block boundary passed")
        require(
            "at least 2 external qubits" in invalid_boundary.stderr,
            "invalid block boundary did not produce a clear diagnostic",
        )

        benchmark = run(
            [
                str(cpu_bench),
                "--qubits",
                "4",
                "--block-bits",
                "2",
                "--warmup",
                "1",
                "--iterations",
                "2",
            ],
            environment=environment,
        )
        require(benchmark.returncode == 0, benchmark.stderr)
        raw.write_text(benchmark.stdout, encoding="utf-8")

        calibrated = run(
            [
                sys.executable,
                str(repository / "scripts" / "calibrate_auto.py"),
                "--sparse-backend",
                "block_sparse",
                "--dense-backend",
                "cpu_reference",
                "--where",
                "qubits=4",
                "--where",
                "block_bits=2",
                "--where",
                "gate=rz",
                "--where",
                "target=0",
                "--where",
                "precision=fp64",
                "--output",
                str(calibration),
                "--source-root",
                str(temporary_path),
                str(raw),
            ],
            environment=environment,
        )
        require(calibrated.returncode == 0, calibrated.stderr)
        calibration_payload = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        require(
            calibration_payload["schema_version"] == 3
            and calibration_payload["domain"]["arity"] == 1
            and calibration_payload["domain"]["target_signature"] == "0"
            and calibration_payload["domain"]["control_count"] == 0
            and calibration_payload["domain"]["control_signature"] == "none"
            and isinstance(
                calibration_payload["domain"]["algebra_class"], str
            )
            and str(
                calibration_payload["domain"]["gate_semantic_digest"]
            ).startswith("fnv1a64-gate-v1:"),
            "calibration generator omitted the schema-v2 gate identity",
        )

        angle = 0.44879895051282759
        import cmath

        low = cmath.exp(complex(0.0, -angle / 2.0))
        high = cmath.exp(complex(0.0, angle / 2.0))
        gate = {
            "name": "rz",
            "targets": [0],
            "controls": [],
            "matrix": [
                [low.real, low.imag],
                [0.0, 0.0],
                [0.0, 0.0],
                [high.real, high.imag],
            ],
        }
        circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 4,
                    "seed": 41,
                    "gates": [gate, gate, gate],
                }
            ),
            encoding="utf-8",
        )

        base_command = [
            str(sparseq_run),
            "--circuit",
            str(circuit),
            "--backend",
            "auto",
            "--precision",
            "fp64",
            "--block-bits",
            "2",
            "--calibration",
            str(calibration),
            "--output",
            "-",
        ]
        valid = run(base_command, environment=environment)
        require(valid.returncode == 0, valid.stderr)
        valid_record = json.loads(valid.stdout)
        require(valid_record["status"] == "PASS", "valid run did not pass")
        require(
            valid_record["active_id_orbit_planner"] is False,
            "calibrated CLI run lost the planner execution-policy field",
        )
        require(
            valid_record["gate_trace_reserve"] == 3,
            "CLI did not preallocate the complete circuit trace",
        )
        require(
            valid_record["accuracy_validated"],
            "valid calibrated run was not differentially checked",
        )
        require(
            isinstance(valid_record["calibration_digest"], str),
            "calibration digest was not recorded",
        )

        legacy = dict(calibration_payload)
        legacy["schema_version"] = 1
        legacy_path = temporary_path / "legacy-calibration.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        legacy_command = list(base_command)
        legacy_command[legacy_command.index(str(calibration))] = str(
            legacy_path
        )
        legacy_result = run(legacy_command, environment=environment)
        require(
            legacy_result.returncode == 1,
            "legacy unbound calibration schema was accepted",
        )
        require(
            "legacy calibration schema_version is not executable"
            in legacy_result.stderr,
            "legacy calibration rejection lacked a precise diagnostic",
        )
        legacy_v2 = dict(calibration_payload)
        legacy_v2["schema_version"] = 2
        legacy_v2_path = temporary_path / "legacy-v2-calibration.json"
        legacy_v2_path.write_text(
            json.dumps(legacy_v2), encoding="utf-8"
        )
        legacy_v2_command = list(base_command)
        legacy_v2_command[
            legacy_v2_command.index(str(calibration))
        ] = str(legacy_v2_path)
        legacy_v2_result = run(
            legacy_v2_command, environment=environment
        )
        require(
            legacy_v2_result.returncode == 1
            and "regenerate a schema-v3 exact-policy-bound calibration"
            in legacy_v2_result.stderr,
            "schema-v2 calibration migration was not fail-closed",
        )

        mismatched = json.loads(calibration.read_text(encoding="utf-8"))
        mismatched["domain"]["hostname"] = "not-this-host"
        mismatch_path = temporary_path / "mismatch.json"
        mismatch_path.write_text(json.dumps(mismatched), encoding="utf-8")
        invalid_command = list(base_command)
        invalid_command[invalid_command.index(str(calibration))] = str(
            mismatch_path
        )
        invalid = run(invalid_command, environment=environment)
        require(invalid.returncode == 1, "provenance mismatch was accepted")
        require(
            invalid.stdout.strip() == ""
            and (
                "backend initialization did not complete; suppressing "
                "potentially unfenced machine-readable backend evidence"
            )
            in invalid.stderr,
            "initialization failure emitted potentially unsafe backend "
            "evidence",
        )

        policy_mismatched = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        policy_mismatched["domain"]["block_phase_frame"] = False
        policy_mismatch_path = temporary_path / "policy-mismatch.json"
        policy_mismatch_path.write_text(
            json.dumps(policy_mismatched), encoding="utf-8"
        )
        policy_command = list(base_command)
        policy_command[policy_command.index(str(calibration))] = str(
            policy_mismatch_path
        )
        policy_invalid = run(policy_command, environment=environment)
        require(
            policy_invalid.returncode == 1,
            "execution-policy calibration mismatch was accepted",
        )
        require(
            policy_invalid.stdout.strip() == ""
            and "backend initialization did not complete"
            in policy_invalid.stderr,
            "policy mismatch emitted unfenced initialization evidence",
        )

        estimator_mismatched = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        estimator_mismatched["domain"]["zero_estimator_shadow"] = True
        estimator_mismatch_path = temporary_path / "estimator-mismatch.json"
        estimator_mismatch_path.write_text(
            json.dumps(estimator_mismatched), encoding="utf-8"
        )
        estimator_command = list(base_command)
        estimator_command[estimator_command.index(str(calibration))] = str(
            estimator_mismatch_path
        )
        estimator_invalid = run(estimator_command, environment=environment)
        require(
            estimator_invalid.returncode == 1,
            "zero-estimator calibration mismatch was accepted",
        )
        require(
            estimator_invalid.stdout.strip() == ""
            and "backend initialization did not complete"
            in estimator_invalid.stderr,
            "zero-estimator mismatch emitted unfenced initialization "
            "evidence",
        )

    print("CLI evidence integration test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
