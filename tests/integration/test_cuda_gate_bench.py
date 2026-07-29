#!/usr/bin/env python3
"""Regression test for fixed-pre-state CUDA gate microbenchmark rows."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    if len(sys.argv) not in (2, 3):
        raise RuntimeError(
            "usage: test_cuda_gate_bench.py CUDA_GATE_BENCH [HAS_CUQUANTUM]"
        )
    benchmark = Path(sys.argv[1])
    has_cuquantum = len(sys.argv) == 3 and sys.argv[2] == "1"
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "sparseq-ctest-profile"
    completed = subprocess.run(
        [
            str(benchmark), "--qubits", "12", "--block-bits", "6",
            "--target", "8", "--gate", "h", "--precision", "fp32",
            "--warmup", "1", "--iterations", "3",
            "--trace-orbit-activity", "off", "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--active-id-orbit-planner", "on",
            "--external-all-active-direct-commit", "off",
            "--sorted-inverse-publication-fast-path", "on",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(completed.returncode == 0, completed.stderr)
    rows = [json.loads(line) for line in completed.stdout.splitlines()]
    raw_rows = [row for row in rows if row.get("record_type") == "cuda_gate_raw"]
    finalize_rows = [
        row for row in rows if row.get("record_type") == "cuda_gate_finalize"
    ]
    require(raw_rows, "benchmark emitted no raw rows")
    require(
        all(
            row.get("external_diagonal_support_fast_path") is True
            and row.get("finiteness_precondition") == "none"
            and isinstance(
                row.get(
                    "external_diagonal_support_fast_path_commits"
                ),
                int,
            )
            for row in raw_rows
        ),
        "raw rows omitted diagonal fast-path policy/counter provenance",
    )
    require(
        finalize_rows
        and all(
            row.get("external_all_active_direct_commits") == 0
            and row.get("external_diagonal_support_fast_path") is True
            and row.get("gate_scratch_reuse") is True
            and row.get("finiteness_precondition") == "none"
            and isinstance(
                row.get(
                    "external_diagonal_support_fast_path_commits"
                ),
                int,
            )
            for row in finalize_rows
        ),
        "finalize evidence lost diagonal/direct-publication authority",
    )
    require(
        all(
            row.get("current_allocated_bytes_scope")
            == (
                "backend_owned_requested_capacity_excluding_cuda_"
                "allocator_pool_reservation"
            )
            and row.get("cuda_default_mempool_metrics_emitted") is False
            and row.get("cuda_default_mempool_metrics_scope")
            == "process_global_not_backend_attributable"
            for row in raw_rows
        )
        and all(
            row.get("peak_allocated_bytes_scope")
            == (
                "backend_owned_requested_capacity_excluding_cuda_"
                "allocator_pool_reservation"
            )
            and row.get("cuda_default_mempool_metrics_emitted") is False
            and row.get("cuda_default_mempool_metrics_scope")
            == "process_global_not_backend_attributable"
            for row in finalize_rows
        ),
        "CUDA allocator telemetry is not explicitly scoped",
    )
    by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in raw_rows:
        case_id = row.get("case_id")
        require(isinstance(case_id, str) and case_id, "raw row lacks case ID")
        by_case[case_id].append(row)
    for case_id, case_rows in by_case.items():
        require(len(case_rows) == 6, f"{case_id}: expected 3 dense + 3 sparse rows")
        require(
            {row.get("backend") for row in case_rows}
            == {"dense_cuda", "block_sparse_cuda"},
            f"{case_id}: backend coverage is incomplete",
        )
        for backend in ("dense_cuda", "block_sparse_cuda"):
            backend_rows = [row for row in case_rows if row["backend"] == backend]
            require(len(backend_rows) == 3, f"{case_id}: wrong {backend} count")
            require(
                all(
                    row.get("pre_state_policy")
                    == "fresh_backend_import_per_iteration"
                    and row.get("gate_trace_reserve") == 1
                    for row in backend_rows
                ),
                f"{case_id}: timed rows lack fixed-pre-state provenance",
            )
            require(
                len({row.get("pre_state_digest") for row in backend_rows}) == 1,
                f"{case_id}: {backend} changed its timed input state",
            )
            require(
                len({row.get("active_blocks") for row in backend_rows}) == 1,
                f"{case_id}: {backend} changed representation support between samples",
            )
            require(
                all(
                    row.get("zero_estimator_shadow") is False
                    and row.get("zero_estimator_prediction_valid") is False
                    and row.get("zero_estimator_observation_valid") is False
                    and row.get("predicted_candidate_zero_block_ratio") is None
                    and row.get("observed_candidate_zero_block_ratio") is None
                    and row.get("estimator_model_maturity") is None
                    and "predicted_zero_block_ratio" not in row
                    and "observed_zero_block_ratio" not in row
                    and "zero_estimator_confidence" not in row
                    for row in backend_rows
                ),
                f"{case_id}: estimator-off rows fabricated candidate evidence",
            )
            require(
                all(
                    isinstance(row.get("structural_zero_decisions"), int)
                    and row.get("structural_false_zero_events") == 0
                    and (
                        (
                            backend == "block_sparse_cuda"
                            and row.get("structural_zero_authority")
                            == "exact_candidate_payload_witness"
                        )
                        or (
                            backend == "dense_cuda"
                            and row.get("structural_zero_authority")
                            == "not_applicable"
                            and row.get("structural_zero_decisions") == 0
                        )
                    )
                    for row in backend_rows
                ),
                f"{case_id}: backend-internal zero authority is ambiguous",
            )
            require(
                all(
                    row.get("sorted_inverse_publication_fast_path") is True
                    and row.get("external_all_active_direct_commits") == 0
                    and isinstance(
                        row.get("sparse_inverse_radix_sort_builds"), int
                    )
                    and isinstance(
                        row.get(
                            "sparse_inverse_sorted_validation_builds"
                        ),
                        int,
                    )
                    and (
                        (
                            backend == "block_sparse_cuda"
                            and row.get("sparse_inverse_radix_sort_builds") == 0
                            and row.get(
                                "sparse_inverse_sorted_validation_builds"
                            )
                            == 1
                        )
                        or (
                            backend == "dense_cuda"
                            and row.get("sparse_inverse_radix_sort_builds") == 0
                            and row.get(
                                "sparse_inverse_sorted_validation_builds"
                            )
                            == 0
                        )
                    )
                    for row in backend_rows
                ),
                f"{case_id}: validated sorted publication evidence is wrong",
            )
        require(
            len({row.get("pre_state_digest") for row in case_rows}) == 1,
            f"{case_id}: dense and sparse did not receive the same input state",
        )

    boundary_completed = subprocess.run(
        [
            str(benchmark), "--qubits", "8", "--block-bits", "0",
            "--target", "7", "--gate", "x", "--precision", "fp32",
            "--warmup", "0", "--iterations", "1",
            "--trace-orbit-activity", "off",
            "--certified-support", "on",
            "--deferred-monomial-epoch", "on",
            "--affine-phase-compiler", "on",
            "--measurement-boundary", "apply-gate-finalize",
            "--dense-backend",
            "dense_cuquantum" if has_cuquantum else "dense_cuda",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(boundary_completed.returncode == 0, boundary_completed.stderr)
    boundary_rows = [
        json.loads(line)
        for line in boundary_completed.stdout.splitlines()
        if json.loads(line).get("record_type") == "cuda_gate_raw"
    ]
    boundary_dense_backend = (
        "dense_cuquantum" if has_cuquantum else "dense_cuda"
    )
    require(boundary_rows, "boundary-inclusive run emitted no raw rows")
    require(
        all(
            row.get("measurement_boundary")
            == "apply_gate_then_finalize_v1"
            and row.get("timing_scope")
            == "host_wall_Backend::ApplyGate_plus_Backend::Finalize"
            and row.get("boundary_finalize_invoked") is True
            and row.get(
                "post_boundary_metadata_program_actions_pending"
            )
            == 0
            and math.isclose(
                float(row["elapsed_ns"]),
                float(row["apply_gate_elapsed_ns"])
                + float(row["boundary_finalize_elapsed_ns"]),
                rel_tol=1e-12,
                abs_tol=1e-6,
            )
            for row in boundary_rows
        ),
        "boundary-inclusive timing proof is incomplete or inconsistent",
    )
    sparse_boundary_rows = [
        row
        for row in boundary_rows
        if row.get("backend") == "block_sparse_cuda"
    ]
    dense_boundary_rows = [
        row
        for row in boundary_rows
        if row.get("backend") == boundary_dense_backend
    ]
    require(
        sparse_boundary_rows
        and all(
            row.get("data_motion")
            in {"metadata_program_append", "metadata_affine_compose"}
            and row.get("metadata_program_actions_pending") == 1
            and row.get("boundary_finalization_actions") == 1
            and row.get(
                "boundary_finalization_metadata_bytes_read"
            )
            > 0
            and row.get(
                "boundary_finalization_metadata_bytes_written"
            )
            > 0
            and row.get(
                "boundary_backend_finalization_elapsed_ns"
            )
            > 0.0
            and row.get(
                "boundary_backend_finalization_elapsed_ns"
            )
            <= row.get("boundary_finalize_elapsed_ns") + 1.0
            for row in sparse_boundary_rows
        ),
        "sparse boundary did not preserve and then materialize its append",
    )
    require(
        dense_boundary_rows
        and all(
            row.get("metadata_program_actions_pending") == 0
            and row.get("boundary_finalization_actions") == 0
            and row.get(
                "boundary_finalization_metadata_bytes_read"
            )
            == 0
            and row.get(
                "boundary_finalization_metadata_bytes_written"
            )
            == 0
            and row.get(
                "boundary_backend_finalization_elapsed_ns"
            )
            == 0.0
            for row in dense_boundary_rows
        ),
        "dense boundary fabricated deferred metadata work",
    )

    shadow_completed = subprocess.run(
        [
            str(benchmark), "--qubits", "8", "--block-bits", "4",
            "--target", "6", "--gate", "h", "--precision", "fp32",
            "--warmup", "0", "--iterations", "1",
            "--trace-orbit-activity", "off", "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--active-id-orbit-planner", "on",
            "--external-all-active-direct-commit", "off",
            "--sorted-inverse-publication-fast-path", "off",
            "--zero-estimator-shadow", "on",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(shadow_completed.returncode == 0, shadow_completed.stderr)
    shadow_all_rows = [
        json.loads(line) for line in shadow_completed.stdout.splitlines()
    ]
    shadow_rows = [
        row
        for row in shadow_all_rows
        if row.get("record_type") == "cuda_gate_raw"
    ]
    require(shadow_rows, "shadow benchmark emitted no raw rows")
    for row in shadow_rows:
        if row.get("backend") == "block_sparse_cuda":
            require(
                row.get("estimator_authority") == "cost_only"
                and row.get("zero_estimator_prediction_valid") is True
                and row.get("zero_estimator_observation_valid") is True
                and isinstance(
                    row.get("predicted_candidate_zero_block_ratio"),
                    (int, float),
                )
                and isinstance(
                    row.get("observed_candidate_zero_block_ratio"),
                    (int, float),
                )
                and isinstance(
                    row.get("estimator_model_maturity"), (int, float)
                ),
                "sparse shadow row omitted cost-only candidate telemetry",
            )
            require(
                row.get("sorted_inverse_publication_fast_path") is False
                and row.get("sparse_inverse_radix_sort_builds") == 1
                and row.get(
                    "sparse_inverse_sorted_validation_builds"
                )
                == 0
                and row.get("external_all_active_direct_commits") == 0,
                "fast-path-off benchmark did not retain generic radix build",
            )
        else:
            require(
                row.get("backend") == "dense_cuda"
                and row.get("estimator_authority") == "disabled"
                and row.get("zero_estimator_prediction_valid") is False
                and row.get("zero_estimator_observation_valid") is False
                and row.get("predicted_candidate_zero_block_ratio") is None
                and row.get("observed_candidate_zero_block_ratio") is None
                and row.get("estimator_model_maturity") is None,
                "dense shadow-policy row fabricated estimator telemetry",
            )
            require(
                row.get("external_all_active_direct_commits") == 0,
                "dense row fabricated a direct publication",
            )

    geometry_command = [
        str(benchmark), "--qubits", "4", "--block-bits", "0",
        "--target", "3", "--gate", "h", "--precision", "fp32",
        "--warmup", "0", "--iterations", "1",
        "--trace-orbit-activity", "off", "--certified-support", "off",
        "--deferred-monomial-epoch", "off",
        "--dense-backend",
        "dense_cuquantum" if has_cuquantum else "dense_cuda",
    ]
    geometry_completed = subprocess.run(
        geometry_command,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(geometry_completed.returncode == 0, geometry_completed.stderr)
    geometry_all_rows = [
        json.loads(line) for line in geometry_completed.stdout.splitlines()
    ]
    geometry_rows = [
        row
        for row in geometry_all_rows
        if row.get("record_type") == "cuda_gate_raw"
    ]
    geometry_finalize_rows = [
        row
        for row in geometry_all_rows
        if row.get("record_type") == "cuda_gate_finalize"
    ]
    expected_dense = "dense_cuquantum" if has_cuquantum else "dense_cuda"
    require(
        geometry_rows
        and {row.get("block_bits") for row in geometry_rows} == {0}
        and {row.get("backend") for row in geometry_rows}
        == {"block_sparse_cuda", expected_dense},
        "b=0/vendor calibration coverage is incomplete",
    )
    require(
        len({row.get("build_flags") for row in geometry_rows}) == 1,
        "paired calibration rows do not share build provenance",
    )
    require(
        all(
            (
                row.get("backend") == "block_sparse_cuda"
                and row.get("external_all_active_direct_commits") == 1
            )
            or (
                row.get("backend") == expected_dense
                and row.get("external_all_active_direct_commits") == 0
            )
            for row in geometry_rows
        ),
        "external all-active direct-publication counter is not authoritative",
    )
    require(
        geometry_finalize_rows
        and all(
            (
                row.get("backend") == "block_sparse_cuda"
                and row.get("external_all_active_direct_commits") == 1
            )
            or (
                row.get("backend") == expected_dense
                and row.get("external_all_active_direct_commits") == 0
            )
            for row in geometry_finalize_rows
        ),
        "finalize record lost aggregate direct-publication authority",
    )

    diagonal_rows_by_policy: dict[bool, list[dict[str, object]]] = {}
    diagonal_finalize_by_policy: dict[bool, list[dict[str, object]]] = {}
    for fast_path_enabled in (False, True):
        diagonal_completed = subprocess.run(
            [
                str(benchmark), "--qubits", "8", "--block-bits", "4",
                "--target", "6", "--gate", "rz", "--precision", "fp32",
                "--warmup", "0", "--iterations", "1",
                "--trace-orbit-activity", "off",
                "--certified-support", "off",
                "--deferred-monomial-epoch", "off",
                "--external-all-active-direct-commit", "off",
                "--external-diagonal-support-fast-path",
                "on" if fast_path_enabled else "off",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
        require(diagonal_completed.returncode == 0, diagonal_completed.stderr)
        diagonal_all_rows = [
            json.loads(line)
            for line in diagonal_completed.stdout.splitlines()
        ]
        diagonal_rows_by_policy[fast_path_enabled] = [
            row
            for row in diagonal_all_rows
            if row.get("record_type") == "cuda_gate_raw"
        ]
        diagonal_finalize_by_policy[fast_path_enabled] = [
            row
            for row in diagonal_all_rows
            if row.get("record_type") == "cuda_gate_finalize"
        ]

    for fast_path_enabled in (False, True):
        expected_commits = 1 if fast_path_enabled else 0
        expected_finiteness = (
            "known_finite_certificate" if fast_path_enabled else "none"
        )
        require(
            diagonal_rows_by_policy[fast_path_enabled]
            and diagonal_finalize_by_policy[fast_path_enabled],
            "diagonal benchmark emitted incomplete raw/finalize evidence",
        )
        for row in (
            diagonal_rows_by_policy[fast_path_enabled]
            + diagonal_finalize_by_policy[fast_path_enabled]
        ):
            backend = row.get("backend")
            require(
                row.get("external_diagonal_support_fast_path")
                is fast_path_enabled
                and row.get("finiteness_precondition")
                == expected_finiteness
                and row.get(
                    "external_diagonal_support_fast_path_commits"
                )
                == (
                    expected_commits
                    if backend == "block_sparse_cuda"
                    else 0
                ),
                "diagonal benchmark counter/policy evidence is not "
                "authoritative",
            )

    runtime_scan_completed = subprocess.run(
        [
            str(benchmark), "--qubits", "8", "--block-bits", "4",
            "--target", "6", "--gate", "rz", "--precision", "fp32",
            "--warmup", "0", "--iterations", "1",
            "--trace-orbit-activity", "off",
            "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--external-all-active-direct-commit", "off",
            "--external-diagonal-support-fast-path", "on",
            "--finiteness-mode", "runtime-scan",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(runtime_scan_completed.returncode == 0,
            runtime_scan_completed.stderr)
    runtime_scan_rows = [
        json.loads(line)
        for line in runtime_scan_completed.stdout.splitlines()
    ]
    require(
        runtime_scan_rows
        and all(
            row.get("finiteness_precondition")
            == "runtime_scan_included"
            and row.get("pre_state_policy")
            == "fresh_backend_import_then_clear_finiteness_certificate"
            for row in runtime_scan_rows
        ),
        "runtime-scan calibration did not bind its pre-state contract",
    )
    runtime_scan_raw = [
        row
        for row in runtime_scan_rows
        if row.get("record_type") == "cuda_gate_raw"
    ]
    require(
        runtime_scan_raw
        and all(
            (
                row.get("backend") == "block_sparse_cuda"
                and row.get("finiteness_certificate_scanned") is True
            )
            or (
                row.get("backend") != "block_sparse_cuda"
                and row.get("finiteness_certificate_scanned") is False
            )
            for row in runtime_scan_raw
        ),
        "runtime-scan sparse timing did not include the mandatory scan",
    )

    differential_completed = subprocess.run(
        [
            str(benchmark), "--qubits", "8", "--block-bits", "4",
            "--target", "6", "--gate", "rz", "--precision", "fp32",
            "--warmup", "0", "--iterations", "1",
            "--trace-orbit-activity", "off",
            "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--external-all-active-direct-commit", "off",
            "--external-diagonal-support-fast-path", "on",
            "--finiteness-mode", "runtime-scan",
            "--final-export", "on",
            "--dense-backend",
            "dense_cuquantum" if has_cuquantum else "dense_cuda",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(
        differential_completed.returncode == 0,
        differential_completed.stderr,
    )
    differential_all_rows = [
        json.loads(line)
        for line in differential_completed.stdout.splitlines()
    ]
    differential_rows = [
        row
        for row in differential_all_rows
        if row.get("record_type") == "cuda_gate_differential"
    ]
    require(
        len(differential_rows) == 4,
        "final-export run did not emit one differential row per density",
    )
    expected_differential_dense = (
        "dense_cuquantum" if has_cuquantum else "dense_cuda"
    )
    require(
        all(
            row.get("dense_backend") == expected_differential_dense
            and row.get("sparse_backend") == "block_sparse_cuda"
            and row.get("semantic_identity_match") is True
            and row.get("finite") is True
            and row.get("shape_match") is True
            and row.get("final_state_amplitudes") == 256
            and isinstance(row.get("dense_final_state_digest"), str)
            and isinstance(row.get("sparse_final_state_digest"), str)
            and isinstance(row.get("bitwise_match"), bool)
            and row.get("accuracy_contract")
            == "full_state_dense_differential_v1"
            and row.get("accuracy_pass") is True
            and isinstance(row.get("relative_l2"), (int, float))
            and row["relative_l2"] <= row["relative_l2_tolerance"]
            and row["dense_norm_drift"] <= row["norm_drift_tolerance"]
            and row["sparse_norm_drift"] <= row["norm_drift_tolerance"]
            and row["infidelity"] <= row["infidelity_tolerance"]
            for row in differential_rows
        ),
        "numerical dense/sparse full-state differential contract failed",
    )
    print(f"CUDA fixed-pre-state benchmark test passed: {len(by_case)} cases")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
