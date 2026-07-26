#!/usr/bin/env python3
"""Run a same-binary A0--A4 Jetson scheme-isolation smoke.

The production six-variant fidelity frontier intentionally remains unchanged.
This diagnostic charges transformation planning, rotates all eleven variants
through every launch position, and performs correctness replays only after the
timed runs.  Shadow modes execute the retained-mass decision machinery but
must publish the exact candidate state.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import stat
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
TIMED = "timed"
CORRECTNESS = "correctness"
ROLES = frozenset({TIMED, CORRECTNESS})
BACKEND_TIMED_REGION_SCOPE = (
    "backend_gate_or_cuda_event_regions_exclude_zero_estimator_host_shadow"
)
TIMED_WALL_SCOPE = (
    "backend gate application loop plus explicit backend finalization; "
    "final validation excluded"
)
CORRECTNESS_WALL_SCOPE = (
    "backend gate application plus CPU per-gate differential verification "
    "and explicit backend finalization; exact-reference block-mass "
    "concentration is paused out of this interval; final-state exports, "
    "comparison, distribution, and observable metrics are performed after "
    "and excluded from this timer"
)
PROCESS_WALL_SCOPE = (
    "parent_monotonic_wall_around_subprocess_run_includes_process_launch_"
    "child_cli_and_circuit_parse_backend_initialization_gate_execution_"
    "finalization_and_record_materialization_write_excludes_parent_record_"
    "load_and_validation"
)
OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE = (
    "complete_cli_observer_evidence_policy_v1_sync_export_trace_choices"
)
STATE_EVOLUTION_POLICY_DIGEST_SCOPE = (
    "complete_cli_state_evolution_policy_v3_observer_choices_excluded"
)
SELECTION_BINDING_DIGEST_DOMAIN = (
    "sparseq-cuda-approximation-selection-receipt-coordinate-binding-v1"
)
SELECTION_DIGEST_SCOPE = (
    "domain_length_and_domain_then_count_then_strictly_increasing_"
    "logical_block_ids_all_uint64_little_endian"
)
SELECTION_BINDING_DIGEST_SCOPE = (
    "domain_length_and_domain_then_receipt_id_gate_index_operation_"
    "index_pre_semantic_generation_policy_digest_approximately_"
    "deleted_count_and_selection_digest"
)
SELECTION_WITNESS_SCOPE = (
    "correctness_only_pre_restoration_candidate_logical_ids_"
    "and_approximate_keep_flags_device_to_host_sha256_"
    "outside_timed_runs"
)
PER_GATE_STATE_DIGEST_TRACE_SCOPE = (
    "correctness_only_post_gate_canonical_logical_state_digest_"
    "outside_primary_backend_timing_claim"
)
FINAL_STATE_DIGEST_METHOD = (
    "sha256 over domain-separated amplitude count and ordered IEEE-754 "
    "binary64 real/imaginary bit patterns"
)
FINAL_STATE_SEMANTIC_DIGEST_METHOD = (
    "sha256 over final-state bits with +0 and -0 canonicalized; no "
    "numerical tolerance"
)
EXACT_SUPPORT_DIGEST_METHOD = (
    "sha256 over ordered basis indices whose real or imaginary component "
    "compares unequal to exact zero; signed zero is zero and NaN/Inf is "
    "active"
)
REFERENCE_DENSITY_FIELD = "reference_block_mass_concentration_trace"
REFERENCE_DENSITY_TIERS = (
    ("exact", 10_000, 10_000),
    ("f9999", 9_999, 10_000),
    ("f99", 9_900, 10_000),
    ("f95", 9_500, 10_000),
    ("f90", 9_000, 10_000),
)
BACKEND_REPORTED_PEAK_MEMORY_SCOPE = (
    "backend_stats_explicit_state_payload_metadata_workspace_and_"
    "transactional_peak_only_excludes_cuda_context_driver_library_"
    "untracked_allocator_reservations_process_rss_and_system_memory"
)
CLEAN_CLAIM_SCOPE = (
    "exploratory_natural_workload_mechanism_smoke_not_paper_evidence"
)
DIRTY_CLAIM_SCOPE = (
    "exploratory_dirty_source_natural_workload_mechanism_smoke_"
    "not_paper_evidence"
)
SHADOW_TRAJECTORY_ROLE = (
    "exact_state_counterfactual_decision_trace_plus_shadow_restoration_"
    "charged_proxy_not_pure_controller_and_not_realized_approximate_"
    "trajectory"
)
CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2 = (
    "cuda_backend_contract_trigger_retained_mass_precision_"
    "geometry_signed_monomial_support_only_projection_mode_"
    "publication_mode_ordered_epoch_plan_roi_threshold_trace_v2_"
    "rational_budget_outward_rounding"
)
ACCURACY_RECEIPT_SCHEMA_VERSION = 2
ACCURACY_COMPOSITION_RULE = "pure_state_trace_distance_sum_v2"
ACCURACY_ROUNDING_POLICY = (
    "rational_target_budget_down_projection_interval_outward_v2"
)
EXPECTED_CAUSAL_CLAIM_BOUNDARY = {
    "a2_minus_a1_scope": (
        "whole_backend_and_wrapper_delta_not_isolated_approximation_"
        "controller_overhead"
    ),
    "a3_timing_role": (
        "decision_plus_shadow_restoration_charged_proxy_on_exact_"
        "trajectory_not_pure_controller"
    ),
    "a3_a4_direct_comparison_scope": (
        "first_admission_receipt_and_selected_set_equality_plus_"
        "correctness_state_prefix_before_admission_only"
    ),
    "a4_minus_a3_full_run_scope": (
        "whole_policy_trajectory_effect_not_pure_publication_overhead_"
        "and_not_additive"
    ),
}
EXPECTED_STATE_EVOLUTION_POLICY = {
    "gate_trace_reserve": "exact_workload_gate_count",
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
}
SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")
TAGGED_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
CANONICAL_CIRCUIT_DIGEST_RE = re.compile(
    r"^fnv1a64-canonical-v1:[0-9a-f]{16}$"
)
PLATFORM_DIGEST_RE = re.compile(r"^fnv1a64:[0-9a-f]{16}$")
SHORT_GIT_SHA_RE = re.compile(r"^[0-9a-f]{12}$")
CUQUANTUM_VERSION_RE = re.compile(
    r"^cuStateVec [0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$"
)
POLICY_DIGEST_RE = re.compile(
    r"^(?:sha256|fnv1a64x4-v1):[0-9a-f]{64}$"
)
PUBLICATION_AUTHORITY = {
    "commit": "accuracy_ledger_commit",
    "shadow-no-delete": "none_shadow_counterfactual_only",
}
PUBLICATION_RECORD = {
    "commit": "commit",
    "shadow-no-delete": "shadow_no_delete",
}
CONTRACTS = {
    "exact": (10_000, 10_000),
    "f9999": (9_999, 10_000),
    "f99": (9_900, 10_000),
    "f95": (9_500, 10_000),
    "f90": (9_000, 10_000),
}
# These are the exact binary64 values registered by
# sparseq::MakeAccuracyContract.  Comparing only `budget > 0` would allow an
# under-budget record to fabricate a stricter contract or an over-budget
# record to silently weaken one.
TRACE_DISTANCE_BUDGETS = {
    "exact": 0.0,
    "f9999": float.fromhex("0x1.47ae147ae147ap-7"),
    "f99": float.fromhex("0x1.9999999999999p-4"),
    "f95": float.fromhex("0x1.c9f25c5bfedd9p-3"),
    "f90": float.fromhex("0x1.43d136248490ep-2"),
}
EXPECTED_CTEST_INVENTORY_SHA256 = (
    "a5f25919c20843648c651a439363e85eda4d8a6bff15e0c963e5a816d33eeb1f"
)
EXPECTED_TOOL_PATHS = {
    "python": "/usr/bin/python3",
    "cmake": "/usr/bin/cmake",
    "ctest": "/usr/bin/ctest",
    "ninja": "/usr/bin/ninja",
    "cxx": "/usr/bin/c++",
    "cuda": "/usr/local/cuda-13.0/bin/nvcc",
    "linker": "/usr/bin/ld",
    "archiver": "/usr/bin/ar",
    "ranlib": "/usr/bin/ranlib",
    "ldd": "/usr/bin/ldd",
    "git": "/usr/bin/git",
    "pkg_config": "/usr/bin/pkg-config",
    "ripgrep": (
        "/home/thor/.vscode-server/extensions/"
        "openai.chatgpt-26.715.61943-linux-arm64/bin/"
        "linux-aarch64/rg"
    ),
}
EXPECTED_CMAKE_CACHE_CONTRACT = {
    "CMAKE_CXX_FLAGS": "",
    "CMAKE_CXX_FLAGS_RELEASE": "-O3 -DNDEBUG",
    "CMAKE_CUDA_FLAGS": "",
    "CMAKE_CUDA_FLAGS_RELEASE": "-O3 -DNDEBUG",
    "CMAKE_EXE_LINKER_FLAGS": "",
    "CMAKE_EXE_LINKER_FLAGS_RELEASE": "",
    "CMAKE_SHARED_LINKER_FLAGS": "",
    "CMAKE_SHARED_LINKER_FLAGS_RELEASE": "",
    "CMAKE_MODULE_LINKER_FLAGS": "",
    "CMAKE_MODULE_LINKER_FLAGS_RELEASE": "",
    "CMAKE_CXX_COMPILER_LAUNCHER": "",
    "CMAKE_CUDA_COMPILER_LAUNCHER": "",
    "CMAKE_TOOLCHAIN_FILE": "",
    "CMAKE_INTERPROCEDURAL_OPTIMIZATION": "OFF",
    "CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE": "OFF",
}
EXPECTED_BUILD_ENVIRONMENT = {
    "PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
    "TZ": "UTC",
}
EXPECTED_RUNTIME_ENVIRONMENT = {
    "PATH": "/usr/local/cuda-13.0/bin:/usr/bin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
    "TZ": "UTC",
    "TMPDIR": "/tmp",
    "CUDA_CACHE_DISABLE": "1",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUDA_MODULE_LOADING": "EAGER",
    "CUDA_VISIBLE_DEVICES": "0",
    "OMP_NUM_THREADS": "1",
}
EXPECTED_CTEST_ENVIRONMENT = {
    **EXPECTED_RUNTIME_ENVIRONMENT,
    "PATH": (
        "/home/thor/.vscode-server/extensions/"
        "openai.chatgpt-26.715.61943-linux-arm64/bin/linux-aarch64:"
        "/usr/local/cuda-13.0/bin:/usr/bin:/bin"
    ),
}
EXPECTED_VARIANTS = (
    {
        "id": "a0_vendor_dense",
        "scheme": "A0",
        "backend": "dense_cuquantum",
        "accuracy_contract": "exact",
        "approximation_publication": None,
    },
    {
        "id": "a1_exact_sparse",
        "scheme": "A1",
        "backend": "block_sparse_cuda",
        "accuracy_contract": "exact",
        "approximation_publication": None,
    },
    {
        "id": "a2_exact_shadow_no_delete",
        "scheme": "A2",
        "backend": "block_sparse_budgeted_cuda",
        "accuracy_contract": "exact",
        "approximation_publication": "shadow-no-delete",
    },
    *(
        {
            "id": f"a3_{contract}_shadow_no_delete",
            "scheme": "A3",
            "backend": "block_sparse_budgeted_cuda",
            "accuracy_contract": contract,
            "approximation_publication": "shadow-no-delete",
        }
        for contract in ("f9999", "f99", "f95", "f90")
    ),
    *(
        {
            "id": f"a4_{contract}_commit",
            "scheme": "A4",
            "backend": "block_sparse_budgeted_cuda",
            "accuracy_contract": contract,
            "approximation_publication": "commit",
        }
        for contract in ("f9999", "f99", "f95", "f90")
    ),
)
COMMON_IDENTITY_FIELDS = (
    "schema_version",
    "record_type",
    "benchmark",
    "precision",
    "qubits",
    "block_bits",
    "wire_layout",
    "wire_layout_digest",
    "wire_layout_logical_to_physical",
    "gate_schedule",
    "seed",
    "circuit_digest",
    "circuit_semantic_digest",
    "execution_circuit_digest",
    "execution_circuit_semantic_digest",
    "scheduled_logical_circuit_digest",
    "gates_applied",
    "platform",
    "platform_digest",
    "git_sha",
    "version",
    "hostname",
    "build_flags",
    "compiled_cuda_architectures",
    "cuda_runtime_version",
    "cuda_driver_version",
    "gpu_name",
    "gpu_compute_capability",
    "gpu_global_memory_bytes",
    "cuquantum_version",
)
POLICY_JOIN_FIELDS = (
    "accuracy_receipt_schema_version",
    "accuracy_composition_rule",
    "accuracy_contract_target_squared_fidelity_numerator",
    "accuracy_contract_target_squared_fidelity_denominator",
    "accuracy_contract_rounding_policy",
    "accuracy_contract_deliberate_deletion_allowed",
    "approximation_policy_name",
    "approximation_policy_config",
    "approximation_policy_digest",
    "approximation_policy_digest_algorithm",
    "approximation_experiment_policy_digest",
    "approximation_experiment_policy_digest_algorithm",
    "approximation_policy_digest_scope",
    "approximation_publication_mode",
    "approximation_deletion_authority",
    "shadow_trajectory_role",
    "execution_policy_digest_scope",
    "execution_policy_digest_algorithm",
    "execution_policy_digest",
)
OBSERVER_NEUTRAL_RECORD_FIELDS = (
    "gates_applied",
    "structural_zero_decisions",
    "structural_false_zero_events",
    "structural_zero_authority",
    "structural_false_zero_measurement",
    "finalization_actions",
    "finalization_metadata_bytes_read",
    "finalization_metadata_bytes_written",
    "approximation_receipt_count",
    "approximation_receipts",
    "approximation_cumulative_debit",
    "approximation_semantic_generation",
    "approximation_shadow_receipt_count",
    "approximation_shadow_receipts",
    "approximation_shadow_cumulative_debit",
    "approximation_shadow_semantic_generation",
    "cuda_budgeted_active_blocks",
    "cuda_budgeted_logical_blocks",
)
OBSERVER_NEUTRAL_COUNTER_FIELDS = (
    "mass_measurements",
    "support_only_scans",
    "exact_contract_commits",
    "projection_points",
    "device_radix_sorts",
    "approximation_commits",
    "approximately_deleted_blocks",
    "device_renormalizations",
    "shadow_projection_attempts",
    "shadow_admissions",
    "shadow_publication_vetoes",
    "shadow_proposed_approximately_deleted_blocks",
    "shadow_no_delete_exact_commits",
    "shadow_restore_passes",
    "shadow_restore_host_scalar_bytes",
    "shadow_restore_device_kernel_launches",
    "structural_zero_witnessed_decisions",
    "structural_false_zero_vetoes",
    "structural_zero_witness_payload_bytes_read",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def recompute_selection_binding_digest(
    witness: dict[str, Any],
) -> str:
    domain = SELECTION_BINDING_DIGEST_DOMAIN.encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(domain).to_bytes(8, "little"))
    digest.update(domain)
    for field in (
        "receipt_id",
        "gate_index",
        "operation_index",
        "pre_semantic_generation",
    ):
        value = integer(
            witness.get(field),
            f"selection binding {field}",
        )
        digest.update(value.to_bytes(8, "little"))
    policy_digest = witness.get("policy_digest")
    require(
        isinstance(policy_digest, str)
        and POLICY_DIGEST_RE.fullmatch(policy_digest) is not None,
        "selection binding policy digest is invalid",
    )
    digest.update(bytes.fromhex(policy_digest.split(":", 1)[1]))
    deleted = integer(
        witness.get("approximately_deleted_logical_block_count"),
        "selection binding deletion count",
        1,
    )
    digest.update(deleted.to_bytes(8, "little"))
    selection_digest = witness.get("selection_digest")
    require(
        isinstance(selection_digest, str)
        and selection_digest.startswith("sha256:")
        and SHA256_RE.fullmatch(selection_digest) is not None,
        "selection binding selection digest is invalid",
    )
    digest.update(bytes.fromhex(selection_digest.split(":", 1)[1]))
    return "sha256:" + digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    require(not temporary.exists(), f"temporary output exists: {temporary}")
    try:
        with temporary.open("xb") as stream:
            stream.write(
                json.dumps(
                    value,
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            )
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    require(
        not path.exists() and not temporary.exists(),
        f"atomic byte output or temporary exists: {path}",
    )
    try:
        with temporary.open("xb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def integer(
    value: Any,
    label: str,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
        and (maximum is None or value <= maximum),
        f"{label} is invalid",
    )
    return value


def finite(value: Any, label: str, minimum: float | None = None) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} is invalid",
    )
    result = float(value)
    require(
        minimum is None or result >= minimum,
        f"{label} is below {minimum}",
    )
    return result


def registered_numerical_tolerances(
    *,
    precision: str,
    numerical_contract: str,
    gate_count: int,
) -> tuple[float, float]:
    require(
        precision in {"fp32", "fp64"} and gate_count >= 1,
        "registered numerical tolerance inputs are invalid",
    )
    base = 1.0e-5 if precision == "fp32" else 1.0e-12
    if numerical_contract == "strict":
        return base, base
    require(
        numerical_contract == "accumulated-v1",
        "registered numerical contract is unknown",
    )
    epsilon = 2.0**-23 if precision == "fp32" else 2.0**-52
    operations = 4.0 * float(gate_count)
    denominator = 1.0 - operations * epsilon
    require(
        denominator > 0.0,
        "registered numerical contract gate count is not representable",
    )
    gamma = operations * epsilon / denominator
    require(
        math.isfinite(gamma) and gamma >= 0.0,
        "registered numerical contract gamma is invalid",
    )
    return base, max(base, gamma)


def percentile_nearest_rank(
    values: Iterable[float], probability: float
) -> float:
    ordered = sorted(values)
    require(ordered, "percentile input is empty")
    require(0.0 < probability <= 1.0, "percentile is invalid")
    return ordered[max(1, math.ceil(probability * len(ordered))) - 1]


def _expected_variant_list() -> list[dict[str, Any]]:
    return [dict(item) for item in EXPECTED_VARIANTS]


def validate_config(value: Any) -> dict[str, Any]:
    require(isinstance(value, dict), "config root is not an object")
    require(
        value.get("schema_version") == 2
        and value.get("experiment") == "jetson-scheme-isolation-smoke"
        and value.get("claim_scope") == CLEAN_CLAIM_SCOPE,
        "config identity or claim boundary differs",
    )
    source_policy = value.get("source_policy")
    require(
        isinstance(source_policy, dict)
        and source_policy.get("allow_dirty_source") is False
        and source_policy.get("configure_before_build") is True
        and source_policy.get("require_nonexistent_build_directory")
        is True
        and source_policy.get("cmake_generator") == "Ninja"
        and source_policy.get("cmake_build_type") == "Release"
        and source_policy.get("cuda_architectures") == "110"
        and source_policy.get("enable_cuda") is True
        and source_policy.get("enable_cuquantum") is True
        and source_policy.get("build_tests") is True
        and source_policy.get("build_benchmarks") is True
        and source_policy.get("custatevec_root_environment")
        == "SPARSEQ_CUSTATEVEC_ROOT"
        and source_policy.get("build_parallelism") == 2
        and source_policy.get("run_ctest_before_attestation") is True
        and source_policy.get("expected_ctest_count") == 55
        and source_policy.get("expected_ctest_inventory_sha256")
        == EXPECTED_CTEST_INVENTORY_SHA256
        and source_policy.get("tool_paths") == EXPECTED_TOOL_PATHS
        and source_policy.get("cmake_cache_contract")
        == EXPECTED_CMAKE_CACHE_CONTRACT
        and source_policy.get("build_environment")
        == EXPECTED_BUILD_ENVIRONMENT
        and source_policy.get("runtime_environment")
        == EXPECTED_RUNTIME_ENVIRONMENT
        and source_policy.get("ctest_environment")
        == EXPECTED_CTEST_ENVIRONMENT,
        "source policy is invalid",
    )
    integer(value.get("campaign_seed"), "campaign seed")
    require(
        value.get("precision") == "fp64"
        and value.get("numerical_contract") == "accumulated-v1"
        and value.get("block_bits") == 6
        and value.get("wire_layout") == "identity"
        and value.get("gate_schedule") == "identity"
        and value.get("approximation_policy") == "retained-mass"
        and value.get("minimum_retained_mass") == 0.0
        and value.get("approximation_interval") == 1
        and value.get("budgeted_projection_mode") == "fixed_scoped"
        and value.get("minimum_avoided_block_gate_uses") == 0
        and value.get("budgeted_signed_monomial_fast_path") is True
        and value.get("budgeted_support_only_fast_path") is True,
        "mechanism-isolation execution policy differs",
    )
    require(
        value.get("variants") == _expected_variant_list(),
        "A0--A4 variant ladder differs",
    )
    require(
        value.get("causal_claim_boundary")
        == EXPECTED_CAUSAL_CLAIM_BOUNDARY,
        "A3/A4 causal claim boundary differs",
    )
    require(
        value.get("state_evolution_policy")
        == EXPECTED_STATE_EVOLUTION_POLICY,
        "state-evolution policy is invalid",
    )
    seeds = value.get("instance_seeds")
    require(
        isinstance(seeds, list)
        and seeds
        and len(set(seeds)) == len(seeds),
        "instance seeds are invalid",
    )
    for index, seed in enumerate(seeds):
        integer(seed, f"instance seed {index}")
    warmups = integer(value.get("warmup_rounds"), "warmup rounds", 1)
    measured = integer(
        value.get("measured_rounds"), "measured rounds", 1
    )
    require(
        measured == len(EXPECTED_VARIANTS)
        and value.get("order_policy")
        == "alternating_extremes_cyclic_position_balanced_v1",
        "measured schedule is not one position-balanced cyclic design",
    )
    require(warmups <= measured, "warmups exceed measured rounds")
    workloads = value.get("workloads")
    require(
        isinstance(workloads, list) and workloads,
        "workload suite is empty",
    )
    workload_ids: set[str] = set()
    for index, workload in enumerate(workloads):
        require(isinstance(workload, dict), f"workload {index} is invalid")
        workload_id = workload.get("id")
        require(
            isinstance(workload_id, str)
            and re.fullmatch(r"[a-z0-9_]+", workload_id) is not None
            and workload_id not in workload_ids,
            f"workload {index} ID is invalid",
        )
        workload_ids.add(workload_id)
        require(
            workload.get("origin")
            in {
                "natural_quantum_kernel",
                "natural_quantum_algorithm",
                "deletion_designed_diagnostic",
            },
            f"{workload_id}: origin is invalid",
        )
        require(
            integer(workload.get("qubits"), f"{workload_id}: qubits", 1)
            == 10,
            f"{workload_id}: initial smoke must use q10",
        )
        for key in ("depth", "active_qubits", "epochs"):
            integer(workload.get(key), f"{workload_id}: {key}")
        integer(
            workload.get("expected_gates"),
            f"{workload_id}: expected gates",
            1,
        )
        require(
            isinstance(workload.get("builtin"), str),
            f"{workload_id}: builtin is invalid",
        )
    replay = value.get("correctness_replay")
    require(
        isinstance(replay, dict)
        and replay.get("frequency")
        == "once_per_workload_seed_variant_after_all_timed_runs"
        and replay.get("verify_each_gate") is True
        and replay.get("verify_final_state") is True
        and replay.get("verification_backend") == "cpu_reference"
        and replay.get("final_state_evidence") is True
        and integer(
            replay.get("maximum_qubits"),
            "correctness maximum qubits",
            1,
        )
        >= max(int(item["qubits"]) for item in workloads),
        "correctness replay policy differs",
    )
    exercise = value.get("exercise_policy")
    require(
        isinstance(exercise, dict)
        and exercise.get("require_shadow_projection_attempt") is True
        and exercise.get("require_shadow_admission") is True
        and exercise.get("require_commit_deletion") is True
        and exercise.get("fallback_if_natural_suite_does_not_exercise")
        == (
            "add_separately_labeled_deletion_designed_heavy_tail_fixture_"
            "and_rerun"
        ),
        "shadow/commit exercise gate is not strict",
    )
    return value


def load_config(path: Path) -> dict[str, Any]:
    return validate_config(json.loads(path.read_text(encoding="utf-8")))


def alternating_extremes(values: list[str]) -> list[str]:
    require(values and len(set(values)) == len(values), "values differ")
    if len(values) == 1:
        return list(values)
    result = [values[0]]
    low = 1
    high = len(values) - 1
    take_low = True
    while low <= high:
        if take_low:
            result.append(values[low])
            low += 1
        else:
            result.append(values[high])
            high -= 1
        take_low = not take_low
    require(set(result) == set(values), "alternating order is invalid")
    return result


def balanced_variant_order(
    round_index: int, campaign_seed: int = 0
) -> list[str]:
    integer(round_index, "round index")
    integer(campaign_seed, "campaign seed")
    base = alternating_extremes(
        [str(item["id"]) for item in EXPECTED_VARIANTS]
    )
    offset = (campaign_seed + round_index) % len(base)
    return base[offset:] + base[:offset]


def build_schedule(
    config: dict[str, Any], *, include_warmup: bool = True
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    phases: list[tuple[str, int]] = []
    if include_warmup:
        phases.append(("warmup", int(config["warmup_rounds"])))
    phases.append((TIMED, int(config["measured_rounds"])))
    for workload in config["workloads"]:
        for seed in config["instance_seeds"]:
            for phase, rounds in phases:
                for round_index in range(rounds):
                    order = balanced_variant_order(
                        round_index, int(config["campaign_seed"])
                    )
                    for position, variant_id in enumerate(order):
                        tasks.append(
                            {
                                "phase": phase,
                                "workload_id": workload["id"],
                                "seed": seed,
                                "round": round_index,
                                "position": position,
                                "variant_id": variant_id,
                            }
                        )
    return tasks


def validate_position_balanced_square(
    config: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fail closed unless every measured cell is one complete Latin square."""
    variant_ids = {
        str(variant["id"]) for variant in config["variants"]
    }
    variant_count = len(variant_ids)
    measured_rounds = int(config["measured_rounds"])
    require(
        measured_rounds == variant_count,
        "position-balanced design is not one complete square",
    )
    expected_cells = {
        (str(workload["id"]), int(seed))
        for workload in config["workloads"]
        for seed in config["instance_seeds"]
    }
    measured = [task for task in tasks if task.get("phase") == TIMED]
    observed_cells = {
        (str(task.get("workload_id")), int(task.get("seed")))
        for task in measured
    }
    require(
        observed_cells == expected_cells,
        "position-balanced measured cell set differs",
    )
    expected_positions = set(range(variant_count))
    expected_rounds = set(range(measured_rounds))
    for cell in sorted(expected_cells):
        cell_tasks = [
            task
            for task in measured
            if (
                str(task.get("workload_id")),
                int(task.get("seed")),
            )
            == cell
        ]
        require(
            len(cell_tasks)
            == variant_count * measured_rounds,
            f"{cell}: position-balanced task count differs",
        )
        rounds = {int(task.get("round")) for task in cell_tasks}
        require(
            rounds == expected_rounds,
            f"{cell}: measured round set differs",
        )
        occupancy = {
            variant_id: {position: 0 for position in expected_positions}
            for variant_id in variant_ids
        }
        for round_index in sorted(expected_rounds):
            round_tasks = [
                task
                for task in cell_tasks
                if int(task.get("round")) == round_index
            ]
            round_variants = [
                str(task.get("variant_id")) for task in round_tasks
            ]
            round_positions = [
                int(task.get("position")) for task in round_tasks
            ]
            require(
                len(round_tasks) == variant_count
                and set(round_variants) == variant_ids
                and len(set(round_variants)) == variant_count,
                f"{cell}/round-{round_index}: variant set differs",
            )
            require(
                set(round_positions) == expected_positions
                and len(set(round_positions)) == variant_count,
                f"{cell}/round-{round_index}: launch positions differ",
            )
            for task in round_tasks:
                variant_id = str(task["variant_id"])
                position = int(task["position"])
                occupancy[variant_id][position] += 1
        require(
            all(
                count == 1
                for positions in occupancy.values()
                for count in positions.values()
            ),
            f"{cell}: a variant does not occupy every launch position once",
        )
    return {
        "design": "complete_position_balanced_square",
        "cells": len(expected_cells),
        "variants": variant_count,
        "measured_rounds": measured_rounds,
        "each_round_contains_every_variant_once": True,
        "each_round_contains_every_launch_position_once": True,
        "each_variant_occupies_each_position_once_per_cell": True,
    }


def build_correctness_schedule(
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "phase": CORRECTNESS,
            "workload_id": workload["id"],
            "seed": seed,
            "variant_id": variant["id"],
        }
        for workload in config["workloads"]
        for seed in config["instance_seeds"]
        for variant in config["variants"]
    ]


def _variant_by_id(
    config: dict[str, Any], variant_id: str
) -> dict[str, Any]:
    matches = [
        variant
        for variant in config["variants"]
        if variant["id"] == variant_id
    ]
    require(len(matches) == 1, f"unknown variant: {variant_id}")
    return matches[0]


def _workload_by_id(
    config: dict[str, Any], workload_id: str
) -> dict[str, Any]:
    matches = [
        workload
        for workload in config["workloads"]
        if workload["id"] == workload_id
    ]
    require(len(matches) == 1, f"unknown workload: {workload_id}")
    return matches[0]


def command_for(
    binary: Path,
    platform: Path,
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    *,
    seed: int,
    role: str,
    output: Path,
) -> list[str]:
    require(role in ROLES, "invocation role is invalid")
    command = [
        str(binary),
        "--builtin",
        str(workload["builtin"]),
        "--qubits",
        str(workload["qubits"]),
        "--depth",
        str(workload["depth"]),
        "--active-qubits",
        str(workload["active_qubits"]),
        "--epochs",
        str(workload["epochs"]),
        "--seed",
        str(seed),
        "--backend",
        str(variant["backend"]),
        "--precision",
        str(config["precision"]),
        "--block-bits",
        str(config["block_bits"]),
        "--wire-layout",
        str(config["wire_layout"]),
        "--gate-schedule",
        str(config["gate_schedule"]),
        "--platform",
        str(platform),
        "--numerical-contract",
        str(config["numerical_contract"]),
        "--accuracy-contract",
        str(variant["accuracy_contract"]),
    ]
    state_policy = config["state_evolution_policy"]
    command.extend(
        [
            "--max-deferred-actions",
            str(state_policy["max_deferred_monomial_actions"]),
            "--certified-support",
            "--internal-all-active-direct-commit",
            "--external-all-active-direct-commit",
            "--external-diagonal-support-fast-path",
            "--gate-scratch-reuse",
            "--deferred-monomial-epoch",
            "--no-affine-phase-compiler",
            "--block-phase-frame",
            "--no-active-id-orbit-planner",
            "--sorted-inverse-publication-fast-path",
            "--no-zero-estimator-shadow",
        ]
    )
    if variant["backend"] == "block_sparse_budgeted_cuda":
        command.extend(
            [
                "--approximation-policy",
                str(config["approximation_policy"]),
                "--minimum-retained-mass",
                str(config["minimum_retained_mass"]),
                "--approximation-interval",
                str(config["approximation_interval"]),
                "--budgeted-projection-mode",
                str(config["budgeted_projection_mode"]),
                "--approximation-publication",
                str(variant["approximation_publication"]),
                (
                    "--budgeted-signed-monomial-fast-path"
                    if config["budgeted_signed_monomial_fast_path"]
                    else "--no-budgeted-signed-monomial-fast-path"
                ),
                (
                    "--budgeted-support-only-fast-path"
                    if config["budgeted_support_only_fast_path"]
                    else "--no-budgeted-support-only-fast-path"
                ),
            ]
        )
        if config["budgeted_projection_mode"] == "mass_epoch_scoped":
            command.extend(
                [
                    "--minimum-avoided-block-gate-uses",
                    str(config["minimum_avoided_block_gate_uses"]),
                ]
            )
        if role == CORRECTNESS:
            command.append("--approximation-selection-witness")
    if role == TIMED:
        command.extend(
            [
                "--no-verify-each-gate",
                "--no-verify-final-state",
                "--no-final-state-evidence",
                "--no-trace-orbit-activity",
                "--no-trace-nonzero-amplitudes",
            ]
        )
    else:
        command.extend(
            [
                "--verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                str(config["correctness_replay"]["verification_backend"]),
                "--final-state-evidence",
                "--trace-orbit-activity",
                "--trace-nonzero-amplitudes",
                "--per-gate-state-digest-trace",
            ]
        )
    command.extend(["--output", str(output)])
    return command


def _validate_receipt_chain(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    array_field: str,
    count_field: str,
    debit_field: str,
    generation_field: str,
    context: str,
) -> dict[str, Any]:
    receipts = record.get(array_field)
    count = integer(
        record.get(count_field),
        f"{context}: receipt count",
    )
    cumulative = finite(
        record.get(debit_field),
        f"{context}: cumulative debit",
        0.0,
    )
    gates = integer(record.get("gates_applied"), f"{context}: gates", 1)
    generation = integer(
        record.get(generation_field),
        f"{context}: semantic generation",
    )
    require(
        isinstance(receipts, list)
        and len(receipts) == count
        and generation == gates,
        f"{context}: receipt array differs",
    )
    previous = 0.0
    previous_gate_index = -1
    previous_operation_index = -1
    previous_semantic_generation = -1
    first_canonical_signature: dict[str, Any] | None = None
    policy_digest = record.get("approximation_policy_digest")
    policy_digest_algorithm = record.get(
        "approximation_policy_digest_algorithm"
    )
    require(
        isinstance(policy_digest, str)
        and POLICY_DIGEST_RE.fullmatch(policy_digest) is not None,
        f"{context}: approximation policy digest is invalid",
    )
    require(
        policy_digest_algorithm == "fnv1a64x4-v1"
        and policy_digest.startswith("fnv1a64x4-v1:"),
        f"{context}: approximation policy digest algorithm differs",
    )
    for index, receipt in enumerate(receipts):
        require(isinstance(receipt, dict), f"{context}: receipt is invalid")
        gate_index = integer(
            receipt.get("gate_index"),
            f"{context}: receipt gate index",
            maximum=gates - 1,
        )
        operation_index = integer(
            receipt.get("operation_index"),
            f"{context}: receipt operation index",
            maximum=gates - 1,
        )
        pre_generation = integer(
            receipt.get("pre_semantic_generation"),
            f"{context}: receipt pre-semantic generation",
            maximum=gates - 1,
        )
        post_generation = integer(
            receipt.get("post_semantic_generation"),
            f"{context}: receipt post-semantic generation",
            minimum=1,
            maximum=gates,
        )
        require(
            receipt.get("schema_version")
            == ACCURACY_RECEIPT_SCHEMA_VERSION
            and receipt.get("receipt_id") == index + 1
            and receipt.get("contract_id")
            == variant["accuracy_contract"]
            and receipt.get("method") == "block_retained_mass"
            and receipt.get("policy_digest") == policy_digest,
            f"{context}: receipt {index} identity differs",
        )
        require(
            receipt.get("policy_digest_algorithm")
            == policy_digest_algorithm
            and gate_index > previous_gate_index
            and operation_index > previous_operation_index
            and pre_generation > previous_semantic_generation
            and gate_index == pre_generation
            and post_generation == pre_generation + 1,
            f"{context}: receipt {index} semantic chain differs",
        )
        candidate_lower = finite(
            receipt.get("candidate_pre_norm2_lower"),
            f"{context}: receipt {index} candidate norm lower",
            0.0,
        )
        removed = finite(
            receipt.get("removed_norm2_upper"),
            f"{context}: receipt {index} removed norm",
            0.0,
        )
        debit = finite(
            receipt.get("trace_distance_debit_upper"),
            f"{context}: receipt {index} debit",
            0.0,
        )
        before = finite(
            receipt.get("cumulative_debit_before"),
            f"{context}: receipt {index} debit before",
            0.0,
        )
        after = finite(
            receipt.get("cumulative_debit_after"),
            f"{context}: receipt {index} debit after",
            0.0,
        )
        removed_fraction = finite(
            receipt.get("removed_mass_fraction_upper"),
            f"{context}: receipt {index} removed fraction",
            0.0,
        )
        overlap_lower = finite(
            receipt.get("local_overlap_abs_lower"),
            f"{context}: receipt {index} overlap lower",
            0.0,
        )
        fidelity_lower = finite(
            receipt.get("local_fidelity_squared_lower"),
            f"{context}: receipt {index} fidelity lower",
            0.0,
        )
        require(
            candidate_lower > 0.0
            and 0.0 < removed < candidate_lower
            and 0.0 < removed_fraction < 1.0
            and 0.0 < overlap_lower <= 1.0
            and 0.0 < fidelity_lower <= 1.0
            and debit > 0.0
            and before == previous
            and after >= before + debit
            and Fraction.from_float(removed_fraction)
            >= Fraction.from_float(removed)
            / Fraction.from_float(candidate_lower)
            and Fraction.from_float(debit) ** 2
            >= Fraction.from_float(removed_fraction)
            and Fraction.from_float(fidelity_lower)
            <= 1 - Fraction.from_float(removed_fraction)
            and Fraction.from_float(overlap_lower) ** 2
            <= Fraction.from_float(fidelity_lower),
            f"{context}: receipt {index} debit chain differs",
        )
        if first_canonical_signature is None:
            # Deliberately exclude policy_digest: A3 and A4 bind distinct
            # publication modes and therefore distinct policy identities.
            # Every numeric decision witness and its operation/generation
            # coordinate must nevertheless match bit-for-bit after JSON
            # binary64 decoding at their shared-prefix admission.
            first_canonical_signature = {
                "candidate_pre_norm2_lower": candidate_lower,
                "removed_norm2_upper": removed,
                "removed_mass_fraction_upper": removed_fraction,
                "local_overlap_abs_lower": overlap_lower,
                "local_fidelity_squared_lower": fidelity_lower,
                "trace_distance_debit_upper": debit,
                "operation_index": operation_index,
                "pre_semantic_generation": pre_generation,
            }
        previous = after
        previous_gate_index = gate_index
        previous_operation_index = operation_index
        previous_semantic_generation = pre_generation
    require(
        (count == 0 and cumulative == 0.0)
        or (count > 0 and cumulative == previous > 0.0),
        f"{context}: final ledger debit differs",
    )
    budget = finite(
        record.get("accuracy_contract_trace_distance_budget"),
        f"{context}: trace-distance budget",
        0.0,
    )
    require(
        cumulative <= budget,
        f"{context}: cumulative ledger debit exceeds contract",
    )
    return {
        "count": count,
        "cumulative_debit": cumulative,
        "semantic_generation": generation,
        "first_gate_index":
            int(receipts[0]["gate_index"]) if receipts else None,
        "last_gate_index":
            int(receipts[-1]["gate_index"]) if receipts else None,
        "first_canonical_signature": first_canonical_signature,
        "first_canonical_signature_sha256": (
            sha256_bytes(canonical_bytes(first_canonical_signature))
            if first_canonical_signature is not None
            else None
        ),
        "chain_sha256": sha256_bytes(canonical_bytes(receipts)),
    }


def _validate_selection_witness_chain(
    record: dict[str, Any],
    *,
    receipts_field: str,
    witnesses_field: str,
    count_field: str,
    role: str,
    context: str,
) -> dict[str, Any]:
    receipts_value = record.get(receipts_field)
    receipts = [] if receipts_value is None else receipts_value
    witnesses = record.get(witnesses_field)
    count = integer(record.get(count_field), f"{context}: witness count")
    require(
        isinstance(receipts, list) and isinstance(witnesses, list),
        f"{context}: witness/receipt arrays are absent",
    )
    if role == TIMED:
        require(
            count == 0 and witnesses == [],
            f"{context}: timed run contains correctness-only witnesses",
        )
        return {
            "count": 0,
            "deleted_logical_blocks_total": 0,
            "chain_sha256": sha256_bytes(canonical_bytes([])),
            "first_canonical_signature": None,
            "first_canonical_signature_sha256": None,
        }
    require(
        count == len(witnesses) == len(receipts),
        f"{context}: correctness witness count differs from receipts",
    )
    first_canonical_signature: dict[str, Any] | None = None
    deleted_total = 0
    for index, (witness, receipt) in enumerate(
        zip(witnesses, receipts, strict=True)
    ):
        require(
            isinstance(witness, dict)
            and isinstance(receipt, dict)
            and witness.get("schema_version") == 1
            and witness.get("receipt_id") == receipt.get("receipt_id")
            and witness.get("gate_index") == receipt.get("gate_index")
            and witness.get("operation_index")
            == receipt.get("operation_index")
            and witness.get("pre_semantic_generation")
            == receipt.get("pre_semantic_generation")
            and witness.get("policy_digest")
            == receipt.get("policy_digest"),
            f"{context}: witness {index} receipt identity differs",
        )
        deleted = integer(
            witness.get("approximately_deleted_logical_block_count"),
            f"{context}: witness {index} deletion count",
            1,
        )
        selection_digest = witness.get("selection_digest")
        binding_digest = witness.get(
            "receipt_selection_binding_digest"
        )
        require(
            deleted > 0
            and witness.get("policy_digest_algorithm")
            == receipt.get("policy_digest_algorithm")
            and isinstance(selection_digest, str)
            and SHA256_RE.fullmatch(selection_digest) is not None
            and witness.get("selection_digest_algorithm") == "sha256"
            and witness.get("selection_digest_scope")
            == SELECTION_DIGEST_SCOPE
            and isinstance(binding_digest, str)
            and SHA256_RE.fullmatch(binding_digest) is not None
            and witness.get(
                "receipt_selection_binding_digest_algorithm"
            )
            == "sha256"
            and witness.get("receipt_selection_binding_semantics")
            == (
                "receipt_coordinates_and_policy_digest_plus_selected_"
                "logical_block_count_and_digest_not_full_receipt_"
                "numeric_fields"
            )
            and witness.get("receipt_selection_binding_digest_scope")
            == SELECTION_BINDING_DIGEST_SCOPE
            and binding_digest
            == recompute_selection_binding_digest(witness),
            f"{context}: witness {index} digest evidence is invalid",
        )
        if first_canonical_signature is None:
            first_canonical_signature = {
                "receipt_id": int(witness["receipt_id"]),
                "gate_index": int(witness["gate_index"]),
                "operation_index": int(witness["operation_index"]),
                "pre_semantic_generation": int(
                    witness["pre_semantic_generation"]
                ),
                "approximately_deleted_logical_block_count": deleted,
                "selection_digest": str(selection_digest),
            }
        deleted_total += deleted
    return {
        "count": count,
        "deleted_logical_blocks_total": deleted_total,
        "chain_sha256": sha256_bytes(canonical_bytes(witnesses)),
        "first_canonical_signature": first_canonical_signature,
        "first_canonical_signature_sha256": (
            sha256_bytes(canonical_bytes(first_canonical_signature))
            if first_canonical_signature is not None
            else None
        ),
    }


def _counter(
    counters: dict[str, Any], key: str, context: str
) -> int:
    return integer(counters.get(key), f"{context}: {key}")


def validate_density_memory_trace(
    record: dict[str, Any],
    *,
    qubits: int,
    block_bits: int,
    context: str,
) -> dict[str, Any]:
    traces = record.get("gate_traces")
    gates = integer(record.get("gates_applied"), f"{context}: gates", 1)
    logical_blocks = 1 << (qubits - min(qubits, block_bits))
    peak_allocated = integer(
        record.get("peak_allocated_bytes"),
        f"{context}: peak allocated bytes",
        1,
    )
    require(
        isinstance(traces, list) and len(traces) == gates,
        f"{context}: per-gate density/memory trace is absent or incomplete",
    )
    retained: list[dict[str, Any]] = []
    for gate_index, trace in enumerate(traces):
        require(
            isinstance(trace, dict)
            and integer(
                trace.get("gate_index"),
                f"{context}: trace gate index",
            )
            == gate_index,
            f"{context}: per-gate trace order differs",
        )
        active_blocks = integer(
            trace.get("active_blocks"),
            f"{context}: trace {gate_index} active blocks",
            1,
            maximum=logical_blocks,
        )
        allocated_bytes = integer(
            trace.get("allocated_bytes"),
            f"{context}: trace {gate_index} allocated bytes",
            1,
            maximum=peak_allocated,
        )
        active_ratio = finite(
            trace.get("active_block_ratio"),
            f"{context}: trace {gate_index} active-block ratio",
            0.0,
        )
        expected_ratio = active_blocks / logical_blocks
        require(
            active_ratio <= 1.0
            and math.isclose(
                active_ratio,
                expected_ratio,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ),
            f"{context}: trace {gate_index} density differs from counts",
        )
        retained.append(
            {
                "gate_index": gate_index,
                "active_blocks": active_blocks,
                "logical_blocks": logical_blocks,
                "active_block_ratio": expected_ratio,
                "allocated_bytes": allocated_bytes,
            }
        )
    if record.get("backend") == "block_sparse_budgeted_cuda":
        reported_logical_blocks = integer(
            record.get("cuda_budgeted_logical_blocks"),
            f"{context}: final budgeted logical blocks",
            1,
        )
        reported_active_blocks = integer(
            record.get("cuda_budgeted_active_blocks"),
            f"{context}: final budgeted active blocks",
            maximum=logical_blocks,
        )
        require(
            reported_logical_blocks == logical_blocks
            and retained[-1]["active_blocks"] == reported_active_blocks,
            f"{context}: final budgeted density aliases differ from "
            "geometry or last post-gate trace",
        )
    else:
        require(
            record.get("cuda_budgeted_logical_blocks") is None
            and record.get("cuda_budgeted_active_blocks") is None,
            f"{context}: non-budgeted backend reports budgeted density",
        )
    return {
        "scope": (
            "realized_backend_representation_post_gate_active_blocks_"
            "and_backend_reported_current_allocated_bytes_from_"
            "correctness_replay"
        ),
        "causal_role": (
            "realized_representation_density_is_an_execution_outcome_"
            "not_intrinsic_workload_density"
        ),
        "logical_blocks": logical_blocks,
        "final_active_blocks": retained[-1]["active_blocks"],
        "backend_reported_peak_allocated_bytes": peak_allocated,
        "backend_reported_peak_allocated_bytes_scope":
            BACKEND_REPORTED_PEAK_MEMORY_SCOPE,
        "trace": retained,
        "trace_sha256": sha256_bytes(canonical_bytes(retained)),
    }


def validate_structural_zero_evidence(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    context: str,
) -> dict[str, int | str]:
    sparse_backend = variant["backend"] in {
        "block_sparse_cuda",
        "block_sparse_budgeted_cuda",
    }
    expected_authority = (
        "exact_candidate_payload_witness"
        if sparse_backend
        else "not_applicable"
    )
    expected_measurement = (
        "backend_internal_prepublication_exact_candidate_payload_witness"
        if sparse_backend
        else "not_applicable_no_structural_zero_deletion"
    )
    traces = record.get("gate_traces")
    require(
        isinstance(traces, list) and traces,
        f"{context}: structural-zero gate trace is absent",
    )
    decisions_sum = 0
    false_sum = 0
    for gate_index, trace in enumerate(traces):
        require(
            isinstance(trace, dict)
            and trace.get("structural_zero_authority")
            == expected_authority,
            f"{context}: gate {gate_index} structural-zero authority "
            "differs",
        )
        decisions = integer(
            trace.get("structural_zero_decisions"),
            f"{context}: gate {gate_index} structural-zero decisions",
        )
        false_events = integer(
            trace.get("structural_false_zero_events"),
            f"{context}: gate {gate_index} structural false zeros",
        )
        require(
            false_events == 0 and false_events <= decisions,
            f"{context}: gate {gate_index} structural false zero observed",
        )
        decisions_sum += decisions
        false_sum += false_events
    top_decisions = integer(
        record.get("structural_zero_decisions"),
        f"{context}: structural-zero decisions",
    )
    top_false = integer(
        record.get("structural_false_zero_events"),
        f"{context}: structural false zeros",
    )
    require(
        record.get("structural_zero_authority") == expected_authority
        and record.get("structural_false_zero_measurement")
        == expected_measurement
        and top_decisions == decisions_sum
        and top_false == false_sum == 0
        and (sparse_backend or top_decisions == 0),
        f"{context}: structural-zero totals or authority differ",
    )
    return {
        "authority": expected_authority,
        "decisions": top_decisions,
        "false_zero_events": top_false,
    }


def validate_reference_exact_density_trace(
    record: dict[str, Any],
    *,
    role: str,
    qubits: int,
    block_bits: int,
    context: str,
) -> dict[str, Any] | None:
    value = record.get(REFERENCE_DENSITY_FIELD)
    if role == TIMED:
        require(
            value is None,
            f"{context}: timed run contains timer-external reference "
            "density evidence",
        )
        return None

    logical_blocks = 1 << (qubits - min(qubits, block_bits))
    gates_applied = integer(
        record.get("gates_applied"), f"{context}: gates", 1
    )
    require(
        isinstance(value, dict)
        and value.get("schema_version") == 1
        and value.get("scope")
        == (
            "timer_external_post_gate_cpu_dense_reference_physical_"
            "block_mass_concentration"
        )
        and value.get("role")
        == "one_step_exact_reference_descriptive_oracle_headroom_only"
        and value.get("deletion_authority") == "none"
        and value.get("realized_performance") is False
        and value.get("block_coordinate_system")
        == "post_layout_physical_state_index_high_bits"
        and value.get("nonfinite_policy") == "fail_closed"
        and integer(
            value.get("block_bits"),
            f"{context}: reference density block bits",
        )
        == block_bits
        and integer(
            value.get("logical_blocks"),
            f"{context}: reference density logical blocks",
            1,
        )
        == logical_blocks
        and integer(
            value.get("gate_count"),
            f"{context}: reference density gate count",
            1,
        )
        == gates_applied
        and finite(
            value.get("evidence_elapsed_ns"),
            f"{context}: reference density evidence elapsed",
            0.0,
        )
        > 0.0,
        f"{context}: reference exact-density authority differs",
    )
    gates = value.get("gates")
    require(
        isinstance(gates, list) and len(gates) == gates_applied,
        f"{context}: reference exact-density trace is incomplete",
    )
    retained: list[dict[str, Any]] = []
    for gate_index, gate in enumerate(gates):
        gate_context = f"{context}: reference density gate {gate_index}"
        require(
            isinstance(gate, dict)
            and integer(
                gate.get("gate_index"), f"{gate_context}: index"
            )
            == gate_index,
            f"{gate_context}: order differs",
        )
        exact_blocks = integer(
            gate.get("exact_nonzero_blocks"),
            f"{gate_context}: exact nonzero blocks",
            1,
            logical_blocks,
        )
        exact_ratio = finite(
            gate.get("exact_nonzero_block_ratio"),
            f"{gate_context}: exact nonzero ratio",
            0.0,
        )
        payload_digest = gate.get(
            "sorted_nonzero_block_payload_digest"
        )
        require(
            exact_ratio <= 1.0
            and math.isclose(
                exact_ratio,
                exact_blocks / logical_blocks,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            )
            and isinstance(payload_digest, str)
            and SHA256_RE.fullmatch(payload_digest) is not None,
            f"{gate_context}: exact support evidence differs",
        )
        tiers = gate.get("tiers")
        require(
            isinstance(tiers, list)
            and len(tiers) == len(REFERENCE_DENSITY_TIERS),
            f"{gate_context}: retained-mass tier inventory differs",
        )
        normalized_tiers: list[dict[str, Any]] = []
        previous_k = exact_blocks
        for tier_index, (
            contract_id,
            numerator,
            denominator,
        ) in enumerate(REFERENCE_DENSITY_TIERS):
            tier = tiers[tier_index]
            tier_context = f"{gate_context}: {contract_id}"
            require(
                isinstance(tier, dict)
                and tier.get("contract_id") == contract_id
                and integer(
                    tier.get(
                        "target_squared_fidelity_numerator"
                    ),
                    f"{tier_context}: target numerator",
                    1,
                )
                == numerator
                and integer(
                    tier.get(
                        "target_squared_fidelity_denominator"
                    ),
                    f"{tier_context}: target denominator",
                    1,
                )
                == denominator,
                f"{tier_context}: target differs",
            )
            kept_blocks = integer(
                tier.get("k_f"),
                f"{tier_context}: retained blocks",
                1,
                exact_blocks,
            )
            kept_ratio = finite(
                tier.get("rho_f"),
                f"{tier_context}: retained block ratio",
                0.0,
            )
            require(
                kept_blocks <= previous_k
                and kept_ratio <= 1.0
                and math.isclose(
                    kept_ratio,
                    kept_blocks / logical_blocks,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-15,
                )
                and (
                    contract_id != "exact"
                    or (
                        kept_blocks == exact_blocks
                        and kept_ratio == exact_ratio
                    )
                ),
                f"{tier_context}: retained density geometry differs",
            )
            previous_k = kept_blocks
            normalized_tiers.append(
                {
                    "accuracy_contract": contract_id,
                    "minimum_retained_blocks": kept_blocks,
                    "minimum_retained_block_ratio": kept_ratio,
                }
            )
        retained.append(
            {
                "gate_index": gate_index,
                "exact_reference_nonzero_blocks": exact_blocks,
                "exact_reference_nonzero_block_ratio": exact_ratio,
                "sorted_nonzero_block_payload_digest": payload_digest,
                "one_step_retained_mass_headroom": normalized_tiers,
            }
        )
    return {
        "scope": (
            "cpu_dense_exact_reference_intrinsic_post_gate_block_"
            "density_plus_one_step_retained_mass_headroom"
        ),
        "causal_role": (
            "intrinsic_reference_density_separate_from_backend_"
            "representation_and_post_projection_density"
        ),
        "deletion_authority": "none",
        "realized_performance": False,
        "mass_boundary_validation": (
            "cli_certificate_geometry_and_cross_variant_fingerprint_"
            "only_not_independent_raw_mass_reconstruction"
        ),
        "logical_blocks": logical_blocks,
        "trace": retained,
        "trace_sha256": sha256_bytes(canonical_bytes(retained)),
    }


def validate_per_gate_state_digest_trace(
    record: dict[str, Any],
    *,
    role: str,
    context: str,
) -> list[dict[str, Any]] | None:
    traces = record.get("per_gate_state_digest_trace")
    requested = record.get("per_gate_state_digest_trace_requested")
    count = integer(
        record.get("per_gate_state_digest_trace_count"),
        f"{context}: per-gate state digest trace count",
    )
    state_amplitudes = 1 << integer(
        record.get("qubits"), f"{context}: qubits", 1, 62
    )
    trace_elapsed = finite(
        record.get("per_gate_state_digest_trace_elapsed_ns"),
        f"{context}: per-gate state digest trace elapsed",
        0.0,
    )
    require(
        record.get(
            "per_gate_state_digest_trace_excluded_from_primary_timing"
        )
        is True,
        f"{context}: per-gate state digest timing exclusion differs",
    )
    if role == TIMED:
        require(
            traces == []
            and requested is False
            and count == 0
            and trace_elapsed == 0.0
            and record.get("per_gate_state_digest_trace_scope")
            == "not_requested",
            f"{context}: timed run contains per-gate state digest evidence",
        )
        return None
    gates = integer(record.get("gates_applied"), f"{context}: gates", 1)
    require(
        isinstance(traces, list)
        and requested is True
        and count == gates
        and len(traces) == gates
        and record.get("per_gate_state_digest_trace_scope")
        == PER_GATE_STATE_DIGEST_TRACE_SCOPE,
        f"{context}: per-gate state digest trace is absent or incomplete",
    )
    retained: list[dict[str, Any]] = []
    evidence_elapsed_sum = 0.0
    for gate_index, trace in enumerate(traces):
        require(
            isinstance(trace, dict)
            and integer(
                trace.get("gate_index"),
                f"{context}: state digest gate index",
            )
            == gate_index,
            f"{context}: per-gate state digest trace order differs",
        )
        retained_trace = {"gate_index": gate_index}
        for field in (
            "final_state_digest",
            "final_state_semantic_digest",
            "exact_support_digest",
        ):
            digest = trace.get(field)
            require(
                isinstance(digest, str)
                and SHA256_RE.fullmatch(digest) is not None,
                f"{context}: gate {gate_index} {field} is invalid",
            )
            retained_trace[field] = digest
        support = integer(
            trace.get("exact_support_amplitudes"),
            f"{context}: gate {gate_index} exact support amplitudes",
            1,
            state_amplitudes,
        )
        digest_elapsed = finite(
            trace.get("digest_elapsed_ns"),
            f"{context}: gate {gate_index} digest elapsed",
            0.0,
        )
        evidence_elapsed = finite(
            trace.get("evidence_elapsed_ns"),
            f"{context}: gate {gate_index} evidence elapsed",
            0.0,
        )
        require(
            trace.get("final_state_finite") is True
            and integer(
                trace.get("state_amplitudes"),
                f"{context}: gate {gate_index} state amplitudes",
                state_amplitudes,
                state_amplitudes,
            )
            == state_amplitudes
            and digest_elapsed <= evidence_elapsed,
            f"{context}: gate {gate_index} state cardinality, finiteness, "
            "support, or timing evidence differs",
        )
        retained_trace["exact_support_amplitudes"] = support
        retained_trace["state_amplitudes"] = state_amplitudes
        retained_trace["final_state_finite"] = True
        evidence_elapsed_sum += evidence_elapsed
        retained.append(retained_trace)
    require(
        math.isclose(
            trace_elapsed,
            evidence_elapsed_sum,
            rel_tol=1.0e-12,
            abs_tol=1.0e-3,
        )
        and retained[-1]["exact_support_amplitudes"]
        == record.get("exact_support_amplitudes")
        and all(
            retained[-1][field] == record.get(field)
            for field in (
                "final_state_digest",
                "final_state_semantic_digest",
                "exact_support_digest",
            )
        ),
        f"{context}: final per-gate digest does not bind final state evidence",
    )
    return retained


def validate_embedded_build_flags(value: Any, *, context: str) -> None:
    require(isinstance(value, str), f"{context}: build flags are absent")
    fields = value.split(";")
    require(
        "-Wall" in fields
        and "-Wextra" in fields
        and "-Werror" in fields
        and any(
            re.fullmatch(r"core_fingerprint=[0-9a-f]{64}", item)
            is not None
            for item in fields
        )
        and any(
            re.fullmatch(r"cuda_fingerprint=[0-9a-f]{64}", item)
            is not None
            for item in fields
        )
        and any(
            re.fullmatch(
                r"cuquantum_fingerprint=[0-9a-f]{64}", item
            )
            is not None
            for item in fields
        ),
        f"{context}: strict embedded source fingerprints are absent",
    )


def validate_runtime_provenance(
    record: dict[str, Any],
    config: dict[str, Any],
    *,
    context: str,
) -> None:
    qubits = integer(record.get("qubits"), f"{context}: qubits", 1, 62)
    expected_wire_map = list(range(qubits))
    source_policy = config["source_policy"]
    compiled_architectures = str(
        source_policy["cuda_architectures"]
    )
    require(
        compiled_architectures == "110",
        f"{context}: registered CUDA architecture is unsupported",
    )
    require(
        record.get("wire_layout_logical_to_physical")
        == expected_wire_map
        and isinstance(record.get("wire_layout_digest"), str)
        and TAGGED_SHA256_RE.fullmatch(
            str(record["wire_layout_digest"])
        )
        is not None,
        f"{context}: identity wire-layout provenance is invalid",
    )
    for field in (
        "circuit_digest",
        "execution_circuit_digest",
        "scheduled_logical_circuit_digest",
    ):
        require(
            isinstance(record.get(field), str)
            and CANONICAL_CIRCUIT_DIGEST_RE.fullmatch(
                str(record[field])
            )
            is not None,
            f"{context}: {field} is invalid",
        )
    for field in (
        "circuit_semantic_digest",
        "execution_circuit_semantic_digest",
    ):
        require(
            isinstance(record.get(field), str)
            and TAGGED_SHA256_RE.fullmatch(str(record[field]))
            is not None,
            f"{context}: {field} is invalid",
        )
    require(
        record.get("circuit_digest")
        == record.get("execution_circuit_digest")
        == record.get("scheduled_logical_circuit_digest")
        and record.get("circuit_semantic_digest")
        == record.get("execution_circuit_semantic_digest"),
        f"{context}: identity layout/schedule changed circuit identity",
    )
    hostname = record.get("hostname")
    gpu_name = record.get("gpu_name")
    compute_capability = record.get("gpu_compute_capability")
    cuquantum_version = record.get("cuquantum_version")
    runtime_version = integer(
        record.get("cuda_runtime_version"),
        f"{context}: CUDA runtime version",
        1,
    )
    driver_version = integer(
        record.get("cuda_driver_version"),
        f"{context}: CUDA driver version",
        runtime_version,
    )
    require(
        record.get("platform") == "jetson-thor"
        and isinstance(record.get("platform_digest"), str)
        and PLATFORM_DIGEST_RE.fullmatch(
            str(record["platform_digest"])
        )
        is not None
        and isinstance(record.get("git_sha"), str)
        and SHORT_GIT_SHA_RE.fullmatch(str(record["git_sha"]))
        is not None
        and record.get("version") == "0.1.0"
        and isinstance(hostname, str)
        and 0 < len(hostname) <= 255
        and hostname != "unknown"
        and record.get("compiled_cuda_architectures")
        == compiled_architectures
        and runtime_version == 13_000
        and driver_version >= runtime_version
        and isinstance(gpu_name, str)
        and gpu_name == "NVIDIA Thor"
        and compute_capability == "11.0"
        and integer(
            record.get("gpu_global_memory_bytes"),
            f"{context}: GPU global memory",
            1 << 30,
        )
        >= 1 << 30
        and isinstance(cuquantum_version, str)
        and CUQUANTUM_VERSION_RE.fullmatch(cuquantum_version)
        is not None,
        f"{context}: Jetson/CUDA/cuQuantum provenance is invalid",
    )


def validate_observer_execution_boundary(
    record: dict[str, Any],
    *,
    role: str,
    context: str,
) -> None:
    expected_trace = role == CORRECTNESS
    require(
        record.get("trace_orbit_activity") is expected_trace
        and record.get("trace_nonzero_amplitudes") is expected_trace
        and record.get("zero_estimator_shadow") is False
        and record.get("zero_estimator_evaluation_scope") == "disabled"
        and integer(
            record.get("zero_estimator_predictions"),
            f"{context}: zero-estimator predictions",
        )
        == 0
        and integer(
            record.get("zero_estimator_observations"),
            f"{context}: zero-estimator observations",
        )
        == 0
        and finite(
            record.get("zero_estimator_total_elapsed_ns"),
            f"{context}: zero-estimator elapsed",
            0.0,
        )
        == 0.0
        and record.get("zero_estimator_prequential_mae") is None
        and record.get("zero_estimator_prequential_rmse") is None,
        f"{context}: observer/zero-estimator execution boundary differs",
    )
    traces = record.get("gate_traces")
    require(
        isinstance(traces, list),
        f"{context}: gate traces are absent",
    )
    for gate_index, trace in enumerate(traces):
        require(
            isinstance(trace, dict)
            and trace.get("zero_estimator_prediction_valid") is False
            and trace.get("zero_estimator_observation_valid") is False
            and trace.get("zero_estimator_observations") == 0
            and trace.get("zero_estimator_elapsed_ns") == 0.0
            and trace.get("predicted_candidate_zero_block_ratio")
            is None
            and trace.get("observed_candidate_zero_block_ratio") is None
            and trace.get("estimator_authority") == "disabled"
            and trace.get("estimator_model_maturity") is None,
            f"{context}: gate {gate_index} contains zero-estimator work",
        )


def validate_state_evolution_policy(
    record: dict[str, Any],
    config: dict[str, Any],
    *,
    gate_count: int,
    context: str,
) -> None:
    policy = config["state_evolution_policy"]
    require(
        record.get("execution_policy_digest_scope")
        == STATE_EVOLUTION_POLICY_DIGEST_SCOPE
        and record.get("execution_policy_digest_algorithm") == "sha256"
        and isinstance(record.get("execution_policy_digest"), str)
        and TAGGED_SHA256_RE.fullmatch(
            str(record["execution_policy_digest"])
        )
        is not None
        and record.get("gate_trace_reserve") == gate_count
        and record.get("max_deferred_monomial_actions")
        == policy["max_deferred_monomial_actions"]
        and record.get("certified_support_fast_path")
        is policy["certified_support_fast_path"]
        and record.get("internal_all_active_direct_commit")
        is policy["internal_all_active_direct_commit"]
        and record.get("external_all_active_direct_commit")
        is policy["external_all_active_direct_commit"]
        and record.get("external_diagonal_support_fast_path")
        is policy["external_diagonal_support_fast_path"]
        and record.get("gate_scratch_reuse")
        is policy["gate_scratch_reuse"]
        and record.get("deferred_monomial_epoch")
        is policy["deferred_monomial_epoch"]
        and record.get("affine_phase_compiler")
        is policy["affine_phase_compiler"]
        and record.get("block_phase_frame")
        is policy["block_phase_frame"]
        and record.get("active_id_orbit_planner")
        is policy["active_id_orbit_planner"]
        and record.get("sorted_inverse_publication_fast_path")
        is policy["sorted_inverse_publication_fast_path"],
        f"{context}: state-evolution policy fields or digest differ",
    )


def _validate_budgeted_mechanism(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    role: str,
    context: str,
) -> dict[str, Any]:
    mode = str(variant["approximation_publication"])
    deletion_authority = (
        "none_exact_contract"
        if variant["accuracy_contract"] == "exact"
        else PUBLICATION_AUTHORITY[mode]
    )
    require(
        record.get("approximation_policy_name") == "retained-mass"
        and record.get("approximation_publication_mode")
        == PUBLICATION_RECORD[mode]
        and record.get("approximation_deletion_authority")
        == deletion_authority,
        f"{context}: publication mode/authority differs",
    )
    require(
        record.get("execution_policy_digest_scope")
        == STATE_EVOLUTION_POLICY_DIGEST_SCOPE
        and record.get("execution_policy_digest_algorithm") == "sha256"
        and isinstance(record.get("execution_policy_digest"), str)
        and SHA256_RE.fullmatch(
            str(record["execution_policy_digest"])
        )
        is not None,
        f"{context}: explicit publication is not bound to state evolution v3",
    )
    require(
        record.get("approximation_policy_digest_scope")
        == CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2
        and record.get("approximation_experiment_policy_digest_algorithm")
        == "sha256"
        and isinstance(
            record.get("approximation_experiment_policy_digest"), str
        )
        and SHA256_RE.fullmatch(
            str(record["approximation_experiment_policy_digest"])
        )
        is not None,
        f"{context}: approximation experiment policy digest differs",
    )
    policy = record.get("approximation_policy_config")
    numerator, denominator = CONTRACTS[str(variant["accuracy_contract"])]
    expected_policy = {
        "accuracy_receipt_schema_version":
            ACCURACY_RECEIPT_SCHEMA_VERSION,
        "accuracy_composition_rule": ACCURACY_COMPOSITION_RULE,
        "accuracy_contract_target_squared_fidelity_numerator":
            numerator,
        "accuracy_contract_target_squared_fidelity_denominator":
            denominator,
        "accuracy_contract_rounding_policy": ACCURACY_ROUNDING_POLICY,
        "minimum_retained_mass": 0.0,
        "block_l2_threshold": 0.0,
        "approximation_interval": 1,
        "approximation_publication_mode": PUBLICATION_RECORD[mode],
        "gate_scratch_reuse": True,
        "budgeted_signed_monomial_fast_path": True,
        "budgeted_support_only_fast_path": True,
        "budgeted_projection_mode": "fixed_scoped",
        "gate_scratch_reuse_effective": False,
        "minimum_avoided_block_gate_uses": 0,
        "projection_opportunities": [],
        "block_bits": 6,
        "precision": "fp64",
        "wire_layout": "identity",
        "numerical_contract": "accumulated-v1",
    }
    require(
        policy == expected_policy,
        f"{context}: budgeted policy config differs",
    )
    actual_ledger = _validate_receipt_chain(
        record,
        variant,
        array_field="approximation_receipts",
        count_field="approximation_receipt_count",
        debit_field="approximation_cumulative_debit",
        generation_field="approximation_semantic_generation",
        context=f"{context}: actual ledger",
    )
    actual_selection_witnesses = _validate_selection_witness_chain(
        record,
        receipts_field="approximation_receipts",
        witnesses_field="approximation_selection_witnesses",
        count_field="approximation_selection_witness_count",
        role=role,
        context=f"{context}: actual selection witness",
    )
    count = int(actual_ledger["count"])
    debit = float(actual_ledger["cumulative_debit"])
    counters = record.get("cuda_budgeted_pruning_counters")
    require(isinstance(counters, dict), f"{context}: counters are absent")
    gates = integer(record.get("gates_applied"), f"{context}: gates", 1)
    mass = _counter(counters, "mass_measurements", context)
    support_scans = _counter(counters, "support_only_scans", context)
    projection_points = _counter(counters, "projection_points", context)
    radix_sorts = _counter(counters, "device_radix_sorts", context)
    commits = _counter(counters, "approximation_commits", context)
    deleted = _counter(
        counters, "approximately_deleted_blocks", context
    )
    renormalizations = _counter(
        counters, "device_renormalizations", context
    )
    shadow_attempts = _counter(
        counters, "shadow_projection_attempts", context
    )
    shadow_admissions = _counter(counters, "shadow_admissions", context)
    shadow_vetoes = _counter(
        counters, "shadow_publication_vetoes", context
    )
    shadow_proposed = _counter(
        counters, "shadow_proposed_approximately_deleted_blocks", context
    )
    shadow_exact = _counter(
        counters, "shadow_no_delete_exact_commits", context
    )
    shadow_restore_passes = _counter(
        counters, "shadow_restore_passes", context
    )
    shadow_restore_host_scalar_bytes = _counter(
        counters, "shadow_restore_host_scalar_bytes", context
    )
    shadow_restore_kernel_launches = _counter(
        counters, "shadow_restore_device_kernel_launches", context
    )
    shadow_restore_elapsed_ns = finite(
        counters.get("shadow_restore_elapsed_ns"),
        f"{context}: shadow_restore_elapsed_ns",
        0.0,
    )
    exact_contract_commits = _counter(
        counters, "exact_contract_commits", context
    )
    shadow_count_value = record.get("approximation_shadow_receipt_count")
    shadow_debit_value = record.get(
        "approximation_shadow_cumulative_debit"
    )
    if mode == "shadow-no-delete":
        require(
            record.get("shadow_trajectory_role") == SHADOW_TRAJECTORY_ROLE,
            f"{context}: shadow trajectory claim boundary differs",
        )
        shadow_ledger = _validate_receipt_chain(
            record,
            variant,
            array_field="approximation_shadow_receipts",
            count_field="approximation_shadow_receipt_count",
            debit_field="approximation_shadow_cumulative_debit",
            generation_field="approximation_shadow_semantic_generation",
            context=f"{context}: shadow ledger",
        )
        shadow_selection_witnesses = _validate_selection_witness_chain(
            record,
            receipts_field="approximation_shadow_receipts",
            witnesses_field="approximation_shadow_selection_witnesses",
            count_field="approximation_shadow_selection_witness_count",
            role=role,
            context=f"{context}: shadow selection witness",
        )
        shadow_count = int(shadow_ledger["count"])
        shadow_debit = float(shadow_ledger["cumulative_debit"])
        shadow_generation = int(shadow_ledger["semantic_generation"])
        actual_generation = int(actual_ledger["semantic_generation"])
        require(
            count == 0
            and debit == 0.0
            and commits == 0
            and deleted == 0
            and renormalizations == 0
            and shadow_exact == gates
            and shadow_generation == actual_generation == gates,
            f"{context}: shadow mode changed the published state",
        )
        if variant["scheme"] == "A2":
            require(
                mass == 0
                and support_scans > 0
                and projection_points == 0
                and radix_sorts == 0
                and shadow_attempts == 0
                and shadow_admissions == 0
                and shadow_vetoes == 0
                and shadow_proposed == 0
                and shadow_count == 0
                and shadow_debit == 0.0
                and shadow_restore_passes == 0
                and shadow_restore_host_scalar_bytes == 0
                and shadow_restore_kernel_launches == 0
                and shadow_restore_elapsed_ns == 0.0
                and exact_contract_commits == gates,
                f"{context}: A2 exact wrapper evaluated approximation",
            )
        else:
            require(
                exact_contract_commits == 0
                and mass > 0
                and projection_points > 0
                and shadow_attempts > 0
                and shadow_admissions == shadow_vetoes == shadow_count
                and shadow_restore_passes == shadow_admissions
                and shadow_restore_kernel_launches
                == 2 * shadow_restore_passes
                and (
                    (
                        shadow_restore_passes == 0
                        and shadow_restore_host_scalar_bytes == 0
                        and shadow_restore_elapsed_ns == 0.0
                    )
                    or (
                        shadow_restore_passes > 0
                        and shadow_restore_host_scalar_bytes > 0
                        and shadow_restore_elapsed_ns >= 0.0
                    )
                )
                and shadow_proposed >= shadow_admissions
                and (
                    (shadow_count == 0 and shadow_debit == 0.0)
                    or (shadow_count > 0 and shadow_debit > 0.0)
                )
                and (radix_sorts > 0 or shadow_proposed == 0),
                f"{context}: A3 shadow decision path is not isolated",
            )
    else:
        shadow_selection_witnesses = _validate_selection_witness_chain(
            record,
            receipts_field="approximation_shadow_receipts",
            witnesses_field="approximation_shadow_selection_witnesses",
            count_field="approximation_shadow_selection_witness_count",
            role=role,
            context=f"{context}: shadow selection witness",
        )
        require(
            record.get("shadow_trajectory_role") is None
            and record.get("approximation_shadow_receipts") is None
            and shadow_count_value in (None, 0)
            and shadow_debit_value in (None, 0, 0.0)
            and shadow_attempts == 0
            and shadow_admissions == 0
            and shadow_vetoes == 0
            and shadow_proposed == 0
            and shadow_exact == 0
            and shadow_restore_passes == 0
            and shadow_restore_host_scalar_bytes == 0
            and shadow_restore_kernel_launches == 0
            and shadow_restore_elapsed_ns == 0.0
            and exact_contract_commits == 0
            and mass > 0
            and projection_points > 0
            and commits == count
            and renormalizations == commits
            and (
                (commits == 0 and deleted == 0)
                or (commits > 0 and deleted >= commits and debit > 0.0)
            ),
            f"{context}: A4 commit accounting differs",
        )
    if role == CORRECTNESS:
        require(
            actual_selection_witnesses[
                "deleted_logical_blocks_total"
            ]
            == deleted
            and shadow_selection_witnesses[
                "deleted_logical_blocks_total"
            ]
            <= shadow_proposed,
            f"{context}: selection-witness deletion accounting differs",
        )
    structural_decisions = integer(
        record.get("structural_zero_decisions"),
        f"{context}: structural decisions",
    )
    witnessed = _counter(
        counters, "structural_zero_witnessed_decisions", context
    )
    witness_bytes = _counter(
        counters, "structural_zero_witness_payload_bytes_read", context
    )
    support_only_candidate_blocks = _counter(
        counters, "support_only_candidate_blocks", context
    )
    exact_zero_blocks_deleted = _counter(
        counters, "exact_zero_blocks_deleted", context
    )
    device_compactions = _counter(
        counters, "device_compactions", context
    )
    host_scalar_bytes = _counter(counters, "host_scalar_bytes", context)
    pruning_payload_bytes_read = _counter(
        counters, "pruning_payload_bytes_read", context
    )
    pruning_payload_bytes_written = _counter(
        counters, "pruning_payload_bytes_written", context
    )
    projection_workspace_peak_bytes = _counter(
        counters, "projection_workspace_peak_bytes", context
    )
    logical_publication_spare_bytes_retired = _counter(
        counters, "logical_publication_spare_bytes_retired", context
    )
    require(
        record.get("structural_zero_authority")
        == "exact_candidate_payload_witness"
        and record.get("structural_false_zero_measurement")
        == (
            "backend_internal_prepublication_exact_candidate_payload_"
            "witness"
        )
        and integer(
            record.get("structural_false_zero_events"),
            f"{context}: false zeros",
        )
        == 0
        and _counter(counters, "structural_false_zero_vetoes", context)
        == 0
        and witnessed == structural_decisions
        and (witness_bytes > 0 or witnessed == 0),
        f"{context}: exact structural-zero witness differs",
    )
    return {
        "mass_measurements": mass,
        "support_only_scans": support_scans,
        "support_only_candidate_blocks":
            support_only_candidate_blocks,
        "exact_contract_commits": exact_contract_commits,
        "projection_points": projection_points,
        "device_radix_sorts": radix_sorts,
        "actual_receipt_count": count,
        "actual_cumulative_debit": debit,
        "actual_receipt_chain_sha256": actual_ledger["chain_sha256"],
        "actual_first_receipt_gate_index":
            actual_ledger["first_gate_index"],
        "actual_last_receipt_gate_index":
            actual_ledger["last_gate_index"],
        "actual_first_receipt_canonical_signature":
            actual_ledger["first_canonical_signature"],
        "actual_first_receipt_canonical_signature_sha256":
            actual_ledger["first_canonical_signature_sha256"],
        "actual_approximately_deleted_blocks": deleted,
        "exact_zero_blocks_deleted": exact_zero_blocks_deleted,
        "device_compactions": device_compactions,
        "actual_device_renormalizations": renormalizations,
        "structural_zero_witnessed_decisions": witnessed,
        "structural_zero_witness_payload_bytes_read": witness_bytes,
        "host_scalar_bytes": host_scalar_bytes,
        "pruning_payload_bytes_read": pruning_payload_bytes_read,
        "pruning_payload_bytes_written":
            pruning_payload_bytes_written,
        "projection_workspace_peak_bytes":
            projection_workspace_peak_bytes,
        "logical_publication_spare_bytes_retired":
            logical_publication_spare_bytes_retired,
        "metadata_traffic_bytes_available": False,
        "shadow_projection_attempts": shadow_attempts,
        "shadow_admissions": shadow_admissions,
        "shadow_publication_vetoes": shadow_vetoes,
        "shadow_proposed_approximately_deleted_blocks": shadow_proposed,
        "shadow_no_delete_exact_commits": shadow_exact,
        "shadow_restore_passes": shadow_restore_passes,
        "shadow_restore_host_scalar_bytes":
            shadow_restore_host_scalar_bytes,
        "shadow_restore_device_kernel_launches":
            shadow_restore_kernel_launches,
        "shadow_receipt_count":
            shadow_count if mode == "shadow-no-delete" else 0,
        "shadow_cumulative_debit":
            shadow_debit if mode == "shadow-no-delete" else 0.0,
        "shadow_receipt_chain_sha256": (
            shadow_ledger["chain_sha256"]
            if mode == "shadow-no-delete"
            else None
        ),
        "shadow_first_receipt_gate_index": (
            shadow_ledger["first_gate_index"]
            if mode == "shadow-no-delete"
            else None
        ),
        "shadow_last_receipt_gate_index": (
            shadow_ledger["last_gate_index"]
            if mode == "shadow-no-delete"
            else None
        ),
        "shadow_first_receipt_canonical_signature": (
            shadow_ledger["first_canonical_signature"]
            if mode == "shadow-no-delete"
            else None
        ),
        "shadow_first_receipt_canonical_signature_sha256": (
            shadow_ledger["first_canonical_signature_sha256"]
            if mode == "shadow-no-delete"
            else None
        ),
        "shadow_restore_elapsed_ns": shadow_restore_elapsed_ns,
        "actual_selection_witness_count":
            actual_selection_witnesses["count"],
        "actual_selection_witness_deleted_logical_blocks_total":
            actual_selection_witnesses[
                "deleted_logical_blocks_total"
            ],
        "actual_selection_witness_chain_sha256":
            actual_selection_witnesses["chain_sha256"],
        "actual_first_selection_canonical_signature":
            actual_selection_witnesses["first_canonical_signature"],
        "actual_first_selection_canonical_signature_sha256":
            actual_selection_witnesses[
                "first_canonical_signature_sha256"
            ],
        "shadow_selection_witness_count":
            shadow_selection_witnesses["count"],
        "shadow_selection_witness_deleted_logical_blocks_total":
            shadow_selection_witnesses[
                "deleted_logical_blocks_total"
            ],
        "shadow_selection_witness_chain_sha256":
            shadow_selection_witnesses["chain_sha256"],
        "shadow_first_selection_canonical_signature":
            shadow_selection_witnesses["first_canonical_signature"],
        "shadow_first_selection_canonical_signature_sha256":
            shadow_selection_witnesses[
                "first_canonical_signature_sha256"
            ],
    }


def validate_record(
    record: Any,
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    *,
    seed: int,
    role: str,
    context: str,
) -> dict[str, Any]:
    require(role in ROLES, f"{context}: role is invalid")
    require(isinstance(record, dict), f"{context}: record is invalid")
    require(
        record.get("schema_version") == 1
        and record.get("record_type") == "run"
        and record.get("status") == "PASS"
        and record.get("termination_reason") is None
        and record.get("failure_backend_fence_status") is None
        and record.get("failure_elapsed_includes_backend_fence") is None
        and record.get("failure_wall_elapsed_ns") is None
        and record.get("failure_wall_elapsed_scope") is None
        and record.get("primary_timing_comparable") is True
        and record.get("backend") == variant["backend"]
        and record.get("benchmark") == workload["builtin"]
        and record.get("precision") == config["precision"]
        and record.get("qubits") == workload["qubits"]
        and record.get("requested_depth") == workload["depth"]
        and record.get("requested_active_qubits")
        == workload["active_qubits"]
        and record.get("requested_epochs") == workload["epochs"]
        and record.get("seed") == seed
        and record.get("block_bits") == config["block_bits"]
        and record.get("wire_layout") == config["wire_layout"]
        and record.get("gate_schedule") == config["gate_schedule"]
        and record.get("numerical_contract")
        == config["numerical_contract"]
        and record.get("accuracy_contract_id")
        == variant["accuracy_contract"]
        and record.get("storage_read_bytes") == 0
        and record.get("storage_write_bytes") == 0
        and record.get("mpi_bytes") == 0
        and record.get("mpi_version") is None
        and record.get("calibration_digest") is None,
        f"{context}: execution identity differs",
    )
    numerator, denominator = CONTRACTS[str(variant["accuracy_contract"])]
    target = numerator / denominator
    require(
        record.get(
            "accuracy_contract_target_squared_fidelity_numerator"
        )
        == numerator
        and record.get(
            "accuracy_contract_target_squared_fidelity_denominator"
        )
        == denominator
        and record.get(
            "accuracy_contract_target_squared_fidelity"
        )
        == target,
        f"{context}: rational accuracy contract differs",
    )
    trace_budget = finite(
        record.get("accuracy_contract_trace_distance_budget"),
        f"{context}: trace-distance budget",
        0.0,
    )
    canonical_trace_budget = TRACE_DISTANCE_BUDGETS[
        str(variant["accuracy_contract"])
    ]
    require(
        record.get("accuracy_receipt_schema_version")
        == ACCURACY_RECEIPT_SCHEMA_VERSION
        and record.get("accuracy_composition_rule")
        == ACCURACY_COMPOSITION_RULE
        and record.get("accuracy_contract_rounding_policy")
        == ACCURACY_ROUNDING_POLICY
        and trace_budget == canonical_trace_budget
        and (
            (
                variant["accuracy_contract"] == "exact"
                and canonical_trace_budget == 0.0
                and record.get(
                    "accuracy_contract_deliberate_deletion_allowed"
                )
                is False
            )
            or (
                variant["accuracy_contract"] != "exact"
                and canonical_trace_budget > 0.0
                and record.get(
                    "accuracy_contract_deliberate_deletion_allowed"
                )
                is True
            )
        ),
        f"{context}: accuracy contract authority differs",
    )
    require(
        record.get("fidelity_definition")
        == "normalized_squared_state_overlap"
        and record.get("achieved_final_fidelity_semantics")
        == "final_normalized_squared_state_overlap"
        and record.get("fidelity_semantics")
        == (
            "minimum_normalized_squared_state_overlap_across_validated_"
            "gate_prefixes_and_final_comparisons"
        )
        and record.get("measured_squared_fidelity_physical_minimum")
        == 0.0
        and record.get("measured_squared_fidelity_physical_maximum")
        == 1.0
        and record.get("measured_squared_fidelity_roundoff_policy")
        == (
            "finite_absolute_boundary_slack_then_endpoint_"
            "normalization_v1"
        )
        and record.get(
            "measured_squared_fidelity_roundoff_absolute_slack"
        )
        == 2.0e-12,
        f"{context}: measured fidelity physical-range policy differs",
    )
    validate_embedded_build_flags(
        record.get("build_flags"), context=context
    )
    validate_runtime_provenance(record, config, context=context)
    require(
        record.get("observer_evidence_policy_digest_algorithm") == "sha256"
        and record.get("observer_evidence_policy_digest_scope")
        == OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE
        and isinstance(
            record.get("observer_evidence_policy_digest"), str
        )
        and SHA256_RE.fullmatch(
            str(record["observer_evidence_policy_digest"])
        )
        is not None,
        f"{context}: observer/evidence policy digest is invalid",
    )
    gate_count = integer(
        record.get("gates_applied"), f"{context}: gates", 1
    )
    validate_state_evolution_policy(
        record,
        config,
        gate_count=gate_count,
        context=context,
    )
    state_amplitude_count = 1 << int(workload["qubits"])
    require(
        gate_count == workload["expected_gates"],
        f"{context}: applied gate count differs from the preregistered "
        "builtin/q/depth workload",
    )
    expected_relative_l2_tolerance, expected_norm_drift_tolerance = (
        registered_numerical_tolerances(
            precision=str(config["precision"]),
            numerical_contract=str(config["numerical_contract"]),
            gate_count=gate_count,
        )
    )
    relative_l2_tolerance = finite(
        record.get("relative_l2_tolerance"),
        f"{context}: relative L2 tolerance",
        0.0,
    )
    norm_drift_tolerance = finite(
        record.get("norm_drift_tolerance"),
        f"{context}: norm drift tolerance",
        0.0,
    )
    require(
        relative_l2_tolerance == expected_relative_l2_tolerance
        and norm_drift_tolerance == expected_norm_drift_tolerance,
        f"{context}: numerical tolerances differ from the registered "
        "precision/contract/gate-count envelope",
    )
    raw_elapsed = finite(
        record.get("elapsed_ns"), f"{context}: raw execution", 0.0
    )
    layout_preprocessing = finite(
        record.get("wire_layout_preprocessing_elapsed_ns"),
        f"{context}: wire-layout preprocessing",
        0.0,
    )
    schedule_preprocessing = finite(
        record.get("gate_schedule_preprocessing_elapsed_ns"),
        f"{context}: gate-schedule preprocessing",
        0.0,
    )
    layout_inclusive = finite(
        record.get("elapsed_ns_including_layout_preprocessing"),
        f"{context}: layout-inclusive execution",
        0.0,
    )
    preprocessing = finite(
        record.get("transformation_preprocessing_elapsed_ns"),
        f"{context}: transformation preprocessing",
        0.0,
    )
    charged = finite(
        record.get("elapsed_ns_including_transformation_preprocessing"),
        f"{context}: charged execution",
        0.0,
    )
    timing_traces = record.get("gate_traces")
    require(
        isinstance(timing_traces, list)
        and len(timing_traces) == gate_count,
        f"{context}: backend timing trace is absent or incomplete",
    )
    validate_observer_execution_boundary(
        record, role=role, context=context
    )
    gate_elapsed_sum = sum(
        finite(
            trace.get("elapsed_ns") if isinstance(trace, dict) else None,
            f"{context}: gate timing {index}",
            0.0,
        )
        for index, trace in enumerate(timing_traces)
    )
    backend_timed_region = finite(
        record.get("backend_timed_region_ns"),
        f"{context}: backend timed region",
        0.0,
    )
    finalization_actions = integer(
        record.get("finalization_actions"),
        f"{context}: finalization actions",
    )
    finalization_elapsed = finite(
        record.get("finalization_elapsed_ns"),
        f"{context}: finalization elapsed",
        0.0,
    )
    budgeted_backend = (
        variant["backend"] == "block_sparse_budgeted_cuda"
    )
    require(
        raw_elapsed > 0.0
        and charged > 0.0
        and backend_timed_region > 0.0
        and backend_timed_region <= raw_elapsed
        and finalization_actions == (1 if budgeted_backend else 0)
        and (budgeted_backend or finalization_elapsed == 0.0)
        and math.isclose(
            backend_timed_region,
            gate_elapsed_sum + finalization_elapsed,
            rel_tol=1.0e-12,
            abs_tol=1.0e-3,
        )
        and math.isclose(
            preprocessing,
            layout_preprocessing + schedule_preprocessing,
            rel_tol=1.0e-12,
            abs_tol=1.0e-3,
        )
        and math.isclose(
            layout_inclusive,
            raw_elapsed + layout_preprocessing,
            rel_tol=1.0e-12,
            abs_tol=1.0e-3,
        )
        and math.isclose(
            charged,
            raw_elapsed + preprocessing,
            rel_tol=1.0e-12,
            abs_tol=1.0e-3,
        ),
        f"{context}: charged time does not equal execution plus planning",
    )
    require(
        record.get("backend_timed_region_scope")
        == BACKEND_TIMED_REGION_SCOPE
        and record.get("timing_scope")
        == (TIMED_WALL_SCOPE if role == TIMED else CORRECTNESS_WALL_SCOPE),
        f"{context}: raw/backend timing scope differs",
    )
    structural_zero_evidence = validate_structural_zero_evidence(
        record,
        variant,
        context=context,
    )
    per_gate_state_digest_trace = validate_per_gate_state_digest_trace(
        record, role=role, context=context
    )
    selection_witness_requested = (
        role == CORRECTNESS
        and variant["backend"] == "block_sparse_budgeted_cuda"
    )
    require(
        record.get("approximation_selection_witness_requested")
        is selection_witness_requested
        and record.get("approximation_selection_witness_scope")
        == (
            SELECTION_WITNESS_SCOPE
            if selection_witness_requested
            else "not_requested"
        ),
        f"{context}: approximation selection witness request/scope "
        "differs from the registered role",
    )
    reference_exact_density_evidence = (
        validate_reference_exact_density_trace(
            record,
            role=role,
            qubits=int(workload["qubits"]),
            block_bits=int(config["block_bits"]),
            context=context,
        )
    )
    density_memory_evidence = validate_density_memory_trace(
        record,
        qubits=int(workload["qubits"]),
        block_bits=int(config["block_bits"]),
        context=context,
    )
    accuracy_evidence: dict[str, Any] | None = None
    if role == TIMED:
        require(
            record.get("verification_mode") == "none"
            and record.get("verified_each_gate") is False
            and record.get("verified_gate_count") == 0
            and record.get("verified_final_state") is False
            and record.get("verification_requested") is False
            and record.get("final_state_verification_requested") is False
            and record.get("verification_backend") is None
            and record.get("final_state_evidence_requested") is False
            and record.get("final_state_evidence_scope")
            == "not_requested"
            and record.get("accuracy_validated") is False
            and record.get("accuracy_scope") == "not_computed"
            and record.get("final_state_observables_validated") is False
            and record.get("final_state_observable_comparison_scope")
            == "not_computed"
            and record.get("achieved_final_fidelity") is None
            and record.get("achieved_final_fidelity_squared") is None
            and record.get("final_state_digest") is None,
            f"{context}: timed run contains timer-external correctness work",
        )
        for field in (
            "relative_l2",
            "norm_drift",
            "fidelity",
            "final_state_semantic_digest",
            "exact_support_digest",
            "computational_basis_probability_total_variation_distance",
            "max_single_qubit_z_expectation_error",
            "hamming_weight_expectation_error",
        ):
            require(
                record.get(field) is None,
                f"{context}: timed run contains {field}",
            )
        for field in (
            "final_state_amplitudes",
            "final_state_export_elapsed_ns",
            "final_state_digest_elapsed_ns",
            "final_state_layout_restore_elapsed_ns",
            "exact_support_amplitudes",
            "final_state_finite",
            "final_state_digest_method",
            "final_state_semantic_digest_method",
            "exact_support_digest_method",
        ):
            require(
                record.get(field) is None,
                f"{context}: timed run contains {field}",
            )
    else:
        achieved_alias = finite(
            record.get("achieved_final_fidelity"),
            f"{context}: achieved fidelity alias",
            0.0,
        )
        achieved = finite(
            record.get("achieved_final_fidelity_squared"),
            f"{context}: achieved squared fidelity",
            0.0,
        )
        require(
            record.get("verification_mode")
            == "per_gate_cpu_dense_and_final_state_differential"
            and record.get("verified_each_gate") is True
            and integer(
                record.get("verified_gate_count"),
                f"{context}: verified gates",
                1,
            )
            == integer(
                record.get("gates_applied"),
                f"{context}: gates",
                1,
            )
            and record.get("verified_final_state") is True
            and record.get("verification_requested") is True
            and record.get("final_state_verification_requested") is True
            and record.get("verification_backend") == "cpu_reference"
            and record.get("accuracy_scope")
            == "per_gate_cpu_dense_differential"
            and record.get("accuracy_validated") is True
            and record.get("final_state_observables_validated") is True
            and record.get("final_state_observable_comparison_scope")
            == "post_timer_normalized_computational_basis_probabilities"
            and record.get("final_state_evidence_requested") is True
            and record.get("final_state_evidence_scope")
            == "post_timer_backend_export_and_host_digest"
            and isinstance(record.get("final_state_digest"), str)
            and SHA256_RE.fullmatch(str(record["final_state_digest"]))
            is not None
            and 0.0 <= achieved <= 1.0
            and achieved + 1.0e-12 >= target,
            f"{context}: correctness replay authority differs",
        )
        relative_l2 = finite(
            record.get("relative_l2"),
            f"{context}: relative L2",
            0.0,
        )
        norm_drift = finite(
            record.get("norm_drift"),
            f"{context}: norm drift",
            0.0,
        )
        fidelity = finite(
            record.get("fidelity"),
            f"{context}: fidelity",
            0.0,
        )
        probability_tv = finite(
            record.get(
                "computational_basis_probability_total_variation_distance"
            ),
            f"{context}: probability TV",
            0.0,
        )
        max_z_error = finite(
            record.get("max_single_qubit_z_expectation_error"),
            f"{context}: max Z error",
            0.0,
        )
        hamming_error = finite(
            record.get("hamming_weight_expectation_error"),
            f"{context}: Hamming-weight error",
            0.0,
        )
        pure_state_trace_distance_bound = math.sqrt(
            max(0.0, 1.0 - achieved)
        )
        observable_consistency_slack = max(
            2.0e-12,
            relative_l2_tolerance,
            norm_drift_tolerance,
        )
        final_digest = record.get("final_state_digest")
        semantic_digest = record.get("final_state_semantic_digest")
        support_digest = record.get("exact_support_digest")
        final_state_export_elapsed = finite(
            record.get("final_state_export_elapsed_ns"),
            f"{context}: final-state export elapsed",
            0.0,
        )
        final_state_digest_elapsed = finite(
            record.get("final_state_digest_elapsed_ns"),
            f"{context}: final-state digest elapsed",
            0.0,
        )
        final_state_layout_restore_elapsed = finite(
            record.get("final_state_layout_restore_elapsed_ns"),
            f"{context}: final-state layout restore elapsed",
            0.0,
        )
        require(
            achieved_alias <= 1.0
            and achieved_alias == achieved
            and 0.0 <= fidelity <= 1.0
            and fidelity + 1.0e-12 >= target
            and fidelity <= achieved + 2.0e-12
            and norm_drift <= norm_drift_tolerance
            and 0.0 <= probability_tv <= 1.0
            and 0.0 <= max_z_error <= 2.0
            and 0.0
            <= hamming_error
            <= float(workload["qubits"])
            and record.get("final_state_finite") is True
            and integer(
                record.get("final_state_amplitudes"),
                f"{context}: final-state amplitudes",
                state_amplitude_count,
                state_amplitude_count,
            )
            == state_amplitude_count
            and final_state_export_elapsed > 0.0
            and final_state_digest_elapsed > 0.0
            and final_state_layout_restore_elapsed >= 0.0
            and isinstance(final_digest, str)
            and SHA256_RE.fullmatch(final_digest) is not None
            and isinstance(semantic_digest, str)
            and SHA256_RE.fullmatch(semantic_digest) is not None
            and isinstance(support_digest, str)
            and SHA256_RE.fullmatch(support_digest) is not None
            and record.get("final_state_digest_method")
            == FINAL_STATE_DIGEST_METHOD
            and record.get("final_state_semantic_digest_method")
            == FINAL_STATE_SEMANTIC_DIGEST_METHOD
            and record.get("exact_support_digest_method")
            == EXACT_SUPPORT_DIGEST_METHOD,
            f"{context}: final accuracy evidence differs",
        )
        require(
            probability_tv
            <= (
                pure_state_trace_distance_bound
                + observable_consistency_slack
            )
            and max_z_error
            <= (
                2.0 * probability_tv
                + 2.0 * observable_consistency_slack
            )
            and hamming_error
            <= (
                float(workload["qubits"]) * probability_tv
                + float(workload["qubits"])
                * observable_consistency_slack
            ),
            f"{context}: observable errors contradict final-state "
            "fidelity or probability distance",
        )
        if variant["scheme"] in {"A0", "A1", "A2", "A3"}:
            require(
                achieved >= 1.0 - 1.0e-12
                and relative_l2 <= relative_l2_tolerance,
                f"{context}: no-delete scheme is not exact-output",
            )
        accuracy_evidence = {
            "achieved_final_fidelity_alias_semantics":
                "final_normalized_squared_state_overlap",
            "fidelity_semantics":
                "minimum_normalized_squared_state_overlap_across_"
                "verified_gate_prefixes_and_final_comparisons",
            "achieved_alias_pair_exactly_equal": True,
            "worst_prefix_fidelity_not_above_final_with_slack": True,
            "achieved_squared_fidelity": achieved,
            "achieved_contract_squared_fidelity": achieved,
            "observed_normalized_squared_state_overlap": fidelity,
            "relative_l2": relative_l2,
            "norm_drift": norm_drift,
            "fidelity": fidelity,
            "computational_basis_probability_total_variation_distance":
                probability_tv,
            "max_single_qubit_z_expectation_error": max_z_error,
            "hamming_weight_expectation_error": hamming_error,
            "pure_state_trace_distance_upper_bound":
                pure_state_trace_distance_bound,
            "observable_consistency_slack":
                observable_consistency_slack,
            "observable_bounds_validated": True,
            "final_state_digest": final_digest,
            "final_state_semantic_digest": semantic_digest,
            "exact_support_digest": support_digest,
            "exact_support_amplitudes": integer(
                record.get("exact_support_amplitudes"),
                f"{context}: exact support amplitudes",
                1,
                1 << int(workload["qubits"]),
            ),
            "per_gate_density_memory_evidence":
                density_memory_evidence,
            "reference_exact_density_evidence":
                reference_exact_density_evidence,
            "per_gate_state_digest_trace":
                per_gate_state_digest_trace,
            "per_gate_state_digest_trace_sha256": sha256_bytes(
                canonical_bytes(per_gate_state_digest_trace)
            ),
        }
    mechanism: dict[str, Any]
    if variant["backend"] == "block_sparse_budgeted_cuda":
        require(
            integer(
                record.get("finalization_actions"),
                f"{context}: finalization actions",
            )
            == 1
            and finite(
                record.get("finalization_elapsed_ns"),
                f"{context}: finalization elapsed",
                0.0,
            )
            >= 0.0,
            f"{context}: CUDA completion fence is absent",
        )
        mechanism = _validate_budgeted_mechanism(
            record, variant, role=role, context=context
        )
    else:
        require(
            record.get("approximation_policy_name") is None
            and record.get("approximation_receipts") is None
            and record.get("approximation_shadow_receipts") is None
            and record.get("approximation_selection_witnesses") is None
            and record.get("approximation_selection_witness_count") is None
            and record.get("approximation_shadow_selection_witnesses")
            is None
            and record.get("approximation_shadow_selection_witness_count")
            is None
            and record.get("cuda_budgeted_pruning_counters") is None,
            f"{context}: nonbudgeted baseline fabricated a ledger",
        )
        mechanism = {
            "mass_measurements": 0,
            "support_only_scans": 0,
            "support_only_candidate_blocks": 0,
            "exact_contract_commits": 0,
            "projection_points": 0,
            "device_radix_sorts": 0,
            "actual_receipt_count": 0,
            "actual_cumulative_debit": 0.0,
            "actual_approximately_deleted_blocks": 0,
            "exact_zero_blocks_deleted": 0,
            "device_compactions": 0,
            "actual_device_renormalizations": 0,
            "structural_zero_witnessed_decisions":
                structural_zero_evidence["decisions"],
            "structural_zero_witness_payload_bytes_read": 0,
            "host_scalar_bytes": 0,
            "pruning_payload_bytes_read": 0,
            "pruning_payload_bytes_written": 0,
            "projection_workspace_peak_bytes": 0,
            "logical_publication_spare_bytes_retired": 0,
            "metadata_traffic_bytes_available": False,
            "shadow_projection_attempts": 0,
            "shadow_admissions": 0,
            "shadow_publication_vetoes": 0,
            "shadow_proposed_approximately_deleted_blocks": 0,
            "shadow_no_delete_exact_commits": 0,
            "shadow_restore_passes": 0,
            "shadow_restore_host_scalar_bytes": 0,
            "shadow_restore_device_kernel_launches": 0,
            "shadow_restore_elapsed_ns": 0.0,
            "actual_selection_witness_count": 0,
            "actual_selection_witness_deleted_logical_blocks_total": 0,
            "actual_selection_witness_chain_sha256": None,
            "actual_first_selection_canonical_signature": None,
            "actual_first_selection_canonical_signature_sha256": None,
            "shadow_selection_witness_count": 0,
            "shadow_selection_witness_deleted_logical_blocks_total": 0,
            "shadow_selection_witness_chain_sha256": None,
            "shadow_first_selection_canonical_signature": None,
            "shadow_first_selection_canonical_signature_sha256": None,
            "actual_receipt_chain_sha256": None,
            "actual_first_receipt_gate_index": None,
            "actual_last_receipt_gate_index": None,
            "actual_first_receipt_canonical_signature": None,
            "actual_first_receipt_canonical_signature_sha256": None,
            "shadow_receipt_count": 0,
            "shadow_cumulative_debit": 0.0,
            "shadow_receipt_chain_sha256": None,
            "shadow_first_receipt_gate_index": None,
            "shadow_last_receipt_gate_index": None,
            "shadow_first_receipt_canonical_signature": None,
            "shadow_first_receipt_canonical_signature_sha256": None,
        }
    return {
        "raw_execution_ns": raw_elapsed,
        "transformation_preprocessing_ns": preprocessing,
        "charged_execution_ns": charged,
        "backend_timed_region_ns": finite(
            record.get("backend_timed_region_ns"),
            f"{context}: backend timed region",
            0.0,
        ),
        "backend_reported_peak_allocated_bytes": integer(
            record.get("peak_allocated_bytes"),
            f"{context}: peak allocated bytes",
            1,
        ),
        "identity": {
            key: record.get(key) for key in COMMON_IDENTITY_FIELDS
        },
        "mechanism": mechanism,
        "accuracy_evidence": accuracy_evidence,
    }


def validate_same_cell_identity(
    records: dict[str, dict[str, Any]], *, context: str
) -> None:
    require(
        set(records) == {str(item["id"]) for item in EXPECTED_VARIANTS},
        f"{context}: variant set differs",
    )
    baseline = records["a0_vendor_dense"]
    for variant_id, record in records.items():
        for field in COMMON_IDENTITY_FIELDS:
            if field == "backend":
                continue
            require(
                record.get(field) == baseline.get(field),
                f"{context}/{variant_id}: {field} differs across variants",
            )


def validate_timed_correctness_join(
    timed: dict[str, Any],
    correctness: dict[str, Any],
    *,
    context: str,
) -> None:
    for field in COMMON_IDENTITY_FIELDS:
        require(
            timed.get(field) == correctness.get(field),
            f"{context}: timed/correctness {field} differs",
        )
    for field in POLICY_JOIN_FIELDS:
        require(
            timed.get(field) == correctness.get(field),
            f"{context}: timed/correctness policy field {field} differs",
        )
    for field in OBSERVER_NEUTRAL_RECORD_FIELDS:
        require(
            timed.get(field) == correctness.get(field),
            f"{context}: observer-neutral field {field} differs",
        )
    timed_density_trace = [
        {
            "gate_index": trace.get("gate_index"),
            "active_blocks": trace.get("active_blocks"),
            "active_block_ratio": trace.get("active_block_ratio"),
            "structural_zero_authority":
                trace.get("structural_zero_authority"),
            "structural_zero_decisions":
                trace.get("structural_zero_decisions"),
            "structural_false_zero_events":
                trace.get("structural_false_zero_events"),
        }
        for trace in timed.get("gate_traces", [])
        if isinstance(trace, dict)
    ]
    correctness_density_trace = [
        {
            "gate_index": trace.get("gate_index"),
            "active_blocks": trace.get("active_blocks"),
            "active_block_ratio": trace.get("active_block_ratio"),
            "structural_zero_authority":
                trace.get("structural_zero_authority"),
            "structural_zero_decisions":
                trace.get("structural_zero_decisions"),
            "structural_false_zero_events":
                trace.get("structural_false_zero_events"),
        }
        for trace in correctness.get("gate_traces", [])
        if isinstance(trace, dict)
    ]
    require(
        timed_density_trace
        and timed_density_trace == correctness_density_trace
        and sha256_bytes(canonical_bytes(timed_density_trace))
        == sha256_bytes(canonical_bytes(correctness_density_trace)),
        f"{context}: timed/correctness realized active-block trace differs",
    )
    timed_counters = timed.get("cuda_budgeted_pruning_counters")
    correctness_counters = correctness.get(
        "cuda_budgeted_pruning_counters"
    )
    require(
        (timed_counters is None) == (correctness_counters is None),
        f"{context}: budgeted mechanism presence differs",
    )
    if timed_counters is not None:
        require(
            isinstance(timed_counters, dict)
            and isinstance(correctness_counters, dict),
            f"{context}: budgeted counters are invalid",
        )
        for field in OBSERVER_NEUTRAL_COUNTER_FIELDS:
            require(
                timed_counters.get(field)
                == correctness_counters.get(field),
                f"{context}: observer-neutral counter {field} differs",
            )
    require(
        isinstance(timed.get("execution_policy_digest"), str)
        and isinstance(correctness.get("execution_policy_digest"), str)
        and SHA256_RE.fullmatch(
            str(timed["execution_policy_digest"])
        )
        is not None
        and SHA256_RE.fullmatch(
            str(correctness["execution_policy_digest"])
        )
        is not None
        and timed.get("execution_policy_digest")
        == correctness.get("execution_policy_digest"),
        f"{context}: semantic/state-evolution policy differs",
    )
    require(
        timed.get("observer_evidence_policy_digest_scope")
        == OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE
        and correctness.get("observer_evidence_policy_digest_scope")
        == OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE
        and timed.get("observer_evidence_policy_digest_algorithm")
        == "sha256"
        and correctness.get("observer_evidence_policy_digest_algorithm")
        == "sha256"
        and isinstance(
            timed.get("observer_evidence_policy_digest"), str
        )
        and isinstance(
            correctness.get("observer_evidence_policy_digest"), str
        )
        and timed.get("observer_evidence_policy_digest")
        != correctness.get("observer_evidence_policy_digest")
        and timed.get("timing_scope") == TIMED_WALL_SCOPE
        and correctness.get("timing_scope") == CORRECTNESS_WALL_SCOPE,
        f"{context}: observer/synchronization boundary is not explicit",
    )


def summarize_cell(
    timed_records: dict[str, list[dict[str, Any]]],
    timed_metrics: dict[str, list[dict[str, Any]]],
    correctness_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    baseline = timed_metrics["a0_vendor_dense"]
    expected_samples = len(EXPECTED_VARIANTS)
    require(
        len(baseline) == expected_samples,
        "summary requires one complete position-balanced square",
    )
    baseline_charged = [
        float(item["charged_execution_ns"]) for item in baseline
    ]
    baseline_log_mean = (
        math.fsum(math.log(value) for value in baseline_charged)
        / len(baseline_charged)
    )
    result: dict[str, Any] = {}
    for variant in EXPECTED_VARIANTS:
        variant_id = str(variant["id"])
        metrics = timed_metrics[variant_id]
        require(
            len(metrics) == expected_samples
            and len(timed_records[variant_id]) == expected_samples,
            f"{variant_id}: summary requires one complete "
            "position-balanced square",
        )
        charged = [float(item["charged_execution_ns"]) for item in metrics]
        raw = [float(item["raw_execution_ns"]) for item in metrics]
        preprocessing = [
            float(item["transformation_preprocessing_ns"])
            for item in metrics
        ]
        process_wall = [
            float(item["process_wall_ns"]) for item in metrics
        ]
        peak_allocated = [
            int(item["backend_reported_peak_allocated_bytes"])
            for item in metrics
        ]
        require(
            all(value > 0.0 for value in charged),
            f"{variant_id}: charged latency is not strictly positive",
        )
        variant_log_mean = (
            math.fsum(math.log(value) for value in charged) / len(charged)
        )
        position_balanced_speedup = math.exp(
            baseline_log_mean - variant_log_mean
        )
        first_record = timed_records[variant_id][0]
        first_mechanism = dict(metrics[0]["mechanism"])
        shadow_restore_elapsed = [
            float(item["mechanism"]["shadow_restore_elapsed_ns"])
            for item in metrics
        ]
        deterministic_mechanism = dict(first_mechanism)
        deterministic_mechanism.pop("shadow_restore_elapsed_ns")
        for item in metrics[1:]:
            observed_mechanism = dict(item["mechanism"])
            observed_mechanism.pop("shadow_restore_elapsed_ns")
            require(
                observed_mechanism == deterministic_mechanism,
                f"{variant_id}: deterministic mechanism counters drift",
            )
        correctness_accuracy = correctness_metrics[variant_id][
            "accuracy_evidence"
        ]
        require(
            isinstance(correctness_accuracy, dict),
            f"{variant_id}: correctness accuracy evidence is absent",
        )
        causal_interpretation = {
            "A0": "vendor_dense_reference",
            "A1": "exact_block_sparse_execution",
            "A2": (
                "exact_budgeted_backend_wrapper_whole_backend_delta_"
                "from_A1_not_isolated_approximation_controller_overhead"
            ),
            "A3": (
                "exact_state_counterfactual_decision_plus_charged_shadow_"
                "restoration_proxy_not_pure_controller_first_admission_"
                "selection_join_with_A4_only"
            ),
            "A4": (
                "realized_commit_policy_whole_trajectory_after_first_"
                "admitted_deletion_not_additively_decomposable_from_A3"
            ),
        }[str(variant["scheme"])]
        result[variant_id] = {
            "scheme": variant["scheme"],
            "accuracy_contract": variant["accuracy_contract"],
            "approximation_publication":
                variant["approximation_publication"],
            "samples": len(charged),
            "position_balanced_square_samples": expected_samples,
            "primary_charged_time_scope":
                "elapsed_ns_including_transformation_preprocessing",
            "p50_charged_execution_ns": statistics.median(charged),
            "p90_charged_execution_ns":
                percentile_nearest_rank(charged, 0.90),
            "p50_raw_execution_ns": statistics.median(raw),
            "p50_transformation_preprocessing_ns":
                statistics.median(preprocessing),
            "process_wall_scope": PROCESS_WALL_SCOPE,
            "p50_process_wall_ns": statistics.median(process_wall),
            "p90_process_wall_ns":
                percentile_nearest_rank(process_wall, 0.90),
            (
                "position_balanced_geometric_mean_dense_over_variant_"
                "charged_speedup"
            ): position_balanced_speedup,
            "speedup_estimator": (
                "exp(mean(log(A0_charged_ns))-"
                "mean(log(variant_charged_ns)))"
            ),
            "speedup_pairing": (
                "none_position_balanced_marginal_geometric_means"
            ),
            "backend_reported_peak_allocated_bytes_scope":
                BACKEND_REPORTED_PEAK_MEMORY_SCOPE,
            "memory_comparison_qualification":
                "backend_reported_only_not_total_gpu_or_process_memory",
            "p50_backend_reported_peak_allocated_bytes":
                statistics.median(peak_allocated),
            "p90_backend_reported_peak_allocated_bytes":
                percentile_nearest_rank(peak_allocated, 0.90),
            "max_backend_reported_peak_allocated_bytes":
                max(peak_allocated),
            "causal_interpretation": causal_interpretation,
            "mechanism_counters_per_run": deterministic_mechanism,
            "median_shadow_restore_elapsed_ns":
                statistics.median(shadow_restore_elapsed),
            "p90_shadow_restore_elapsed_ns":
                percentile_nearest_rank(shadow_restore_elapsed, 0.90),
            "correctness_mechanism_counters":
                correctness_metrics[variant_id]["mechanism"],
            "correctness_accuracy_evidence": correctness_accuracy,
            "correctness_realized_representation_density_memory_evidence":
                correctness_accuracy[
                    "per_gate_density_memory_evidence"
                ],
            "correctness_reference_exact_density_evidence":
                correctness_accuracy[
                    "reference_exact_density_evidence"
                ],
            "execution_policy_digest": first_record[
                "execution_policy_digest"
            ],
            "approximation_policy_digest":
                first_record.get("approximation_policy_digest"),
            "approximation_experiment_policy_digest":
                first_record.get(
                    "approximation_experiment_policy_digest"
                ),
        }
    return result


def validate_exercise_totals(
    config: dict[str, Any],
    *,
    shadow_attempts: int,
    shadow_admissions: int,
    commit_deletions: int,
) -> None:
    exercise = config["exercise_policy"]
    if exercise["require_shadow_projection_attempt"]:
        require(
            shadow_attempts > 0,
            "A3 shadow projection path was never attempted",
        )
    if exercise["require_shadow_admission"]:
        require(
            shadow_admissions > 0,
            "A3 shadow path admitted no counterfactual deletion; add the "
            "configured deletion-designed fixture",
        )
    if exercise["require_commit_deletion"]:
        require(
            commit_deletions > 0,
            "A4 committed no approximate deletion; add the configured "
            "deletion-designed fixture",
        )


def summarize_a3_a4_shared_prefix(
    correctness_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for contract in ("f9999", "f99", "f95", "f90"):
        a3_metrics = correctness_metrics[
            f"a3_{contract}_shadow_no_delete"
        ]
        a4_metrics = correctness_metrics[f"a4_{contract}_commit"]
        a3 = a3_metrics["mechanism"]
        a4 = a4_metrics["mechanism"]
        shadow_first = a3["shadow_first_receipt_gate_index"]
        commit_first = a4["actual_first_receipt_gate_index"]
        shadow_signature = a3[
            "shadow_first_receipt_canonical_signature"
        ]
        commit_signature = a4[
            "actual_first_receipt_canonical_signature"
        ]
        shadow_selection_signature = a3[
            "shadow_first_selection_canonical_signature"
        ]
        commit_selection_signature = a4[
            "actual_first_selection_canonical_signature"
        ]
        require(
            (shadow_first is None) == (commit_first is None)
            and (
                shadow_first is None
                or int(shadow_first) == int(commit_first)
            )
            and shadow_signature == commit_signature
            and shadow_selection_signature
            == commit_selection_signature
            and (
                shadow_first is None
                or shadow_selection_signature is not None
            ),
            f"{contract}: A3/A4 first-admission shared prefix differs",
        )
        a3_accuracy = a3_metrics.get("accuracy_evidence")
        a4_accuracy = a4_metrics.get("accuracy_evidence")
        require(
            isinstance(a3_accuracy, dict)
            and isinstance(a4_accuracy, dict)
            and isinstance(
                a3_accuracy.get("per_gate_state_digest_trace"), list
            )
            and isinstance(
                a4_accuracy.get("per_gate_state_digest_trace"), list
            ),
            f"{contract}: A3/A4 correctness state trace is absent",
        )
        a3_trace = a3_accuracy["per_gate_state_digest_trace"]
        a4_trace = a4_accuracy["per_gate_state_digest_trace"]
        require(
            len(a3_trace) == len(a4_trace) and len(a3_trace) > 0,
            f"{contract}: A3/A4 correctness state trace length differs",
        )
        comparison_exercised = shadow_first is not None
        if comparison_exercised:
            pre_admission_gate_count = int(shadow_first)
            require(
                pre_admission_gate_count <= len(a3_trace)
                and a3_trace[:pre_admission_gate_count]
                == a4_trace[:pre_admission_gate_count],
                f"{contract}: A3/A4 raw state differs before first "
                "admission",
            )
            comparison_status = "exercised_and_matched"
            first_admission_matches: bool | None = True
            no_admission_full_run_state_equal: bool | None = None
        else:
            pre_admission_gate_count = len(a3_trace)
            require(
                a3_trace == a4_trace
                and a3_accuracy.get("final_state_digest")
                == a4_accuracy.get("final_state_digest"),
                f"{contract}: no-admission A3/A4 exact run differs",
            )
            comparison_status = "not_exercised_no_admission"
            first_admission_matches = None
            no_admission_full_run_state_equal = True
        retained_state_prefix = a3_trace[:pre_admission_gate_count]
        comparisons.append(
            {
                "accuracy_contract": contract,
                "comparison_exercised": comparison_exercised,
                "comparison_status": comparison_status,
                "first_admitted_deletion_gate_index": shadow_first,
                "first_admission_matches": first_admission_matches,
                "first_receipt_canonical_signature": shadow_signature,
                "first_receipt_canonical_signature_sha256": a3[
                    "shadow_first_receipt_canonical_signature_sha256"
                ],
                "first_selection_canonical_signature":
                    shadow_selection_signature,
                "first_selection_canonical_signature_sha256": a3[
                    "shadow_first_selection_canonical_signature_sha256"
                ],
                "signature_scope": (
                    "candidate_norm_removed_norm_and_fraction_overlap_"
                    "fidelity_debit_operation_and_pre_generation_"
                    "plus_selected_logical_block_count_and_selection_"
                    "digest_excluding_publication_bound_policy_digest_"
                    "and_binding_digest"
                ),
                "comparison_scope": (
                    "correctness_replay_raw_state_digest_equality_for_"
                    "post_gate_states_strictly_before_first_admission_"
                    "plus_first_receipt_numeric_and_selected_logical_"
                    "block_set_equality_at_admission"
                ),
                "pre_admission_raw_state_digest_equal": True,
                "pre_admission_post_gate_state_count":
                    pre_admission_gate_count,
                "pre_admission_state_trace_sha256": sha256_bytes(
                    canonical_bytes(retained_state_prefix)
                ),
                "no_admission_full_run_raw_state_digest_equal":
                    no_admission_full_run_state_equal,
                "full_run_delta_interpretation": (
                    "whole_policy_trajectory_effect_not_pure_"
                    "publication_overhead"
                ),
            }
        )
    return comparisons


def validate_a2_a3_exact_state_digest_equality(
    correctness_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    baseline_accuracy = correctness_metrics[
        "a2_exact_shadow_no_delete"
    ].get("accuracy_evidence")
    require(
        isinstance(baseline_accuracy, dict),
        "A2 correctness accuracy evidence is absent",
    )
    baseline_trace = baseline_accuracy.get(
        "per_gate_state_digest_trace"
    )
    baseline_final = baseline_accuracy.get("final_state_digest")
    require(
        isinstance(baseline_trace, list)
        and baseline_trace
        and isinstance(baseline_final, str)
        and SHA256_RE.fullmatch(baseline_final) is not None,
        "A2 raw per-gate/final state digest evidence is absent",
    )
    comparisons: list[dict[str, Any]] = []
    for contract in ("f9999", "f99", "f95", "f90"):
        variant_id = f"a3_{contract}_shadow_no_delete"
        accuracy = correctness_metrics[variant_id].get(
            "accuracy_evidence"
        )
        require(
            isinstance(accuracy, dict),
            f"{variant_id}: correctness accuracy evidence is absent",
        )
        observed_trace = accuracy.get("per_gate_state_digest_trace")
        observed_final = accuracy.get("final_state_digest")
        require(
            isinstance(observed_trace, list)
            and observed_trace == baseline_trace
            and observed_final == baseline_final,
            f"{variant_id}: raw per-gate or final digest differs from A2",
        )
        comparisons.append(
            {
                "accuracy_contract": contract,
                "a2_variant": "a2_exact_shadow_no_delete",
                "a3_variant": variant_id,
                "raw_per_gate_state_digest_trace_equal": True,
                "raw_final_state_digest_equal": True,
                "per_gate_state_digest_trace_sha256": sha256_bytes(
                    canonical_bytes(baseline_trace)
                ),
                "final_state_digest": baseline_final,
                "scope": (
                    "correctness_only_exact_state_raw_digest_equality_"
                    "at_every_gate_and_final_state"
                ),
            }
        )
    return comparisons


def validate_reference_exact_density_equality(
    correctness_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    baseline_accuracy = correctness_metrics["a0_vendor_dense"].get(
        "accuracy_evidence"
    )
    require(
        isinstance(baseline_accuracy, dict)
        and isinstance(
            baseline_accuracy.get("reference_exact_density_evidence"),
            dict,
        ),
        "A0 intrinsic reference-density evidence is absent",
    )
    baseline = baseline_accuracy["reference_exact_density_evidence"]
    baseline_digest = baseline.get("trace_sha256")
    require(
        isinstance(baseline_digest, str)
        and SHA256_RE.fullmatch(baseline_digest) is not None,
        "A0 intrinsic reference-density digest is invalid",
    )
    for variant_id, metrics in correctness_metrics.items():
        accuracy = metrics.get("accuracy_evidence")
        observed = (
            accuracy.get("reference_exact_density_evidence")
            if isinstance(accuracy, dict)
            else None
        )
        require(
            isinstance(observed, dict)
            and observed.get("trace_sha256") == baseline_digest
            and observed.get("trace") == baseline.get("trace"),
            f"{variant_id}: intrinsic reference density differs across "
            "scheme replays",
        )
    return {
        "all_variant_replays_equal": True,
        "variant_count": len(correctness_metrics),
        "scope": baseline["scope"],
        "causal_role": baseline["causal_role"],
        "deletion_authority": "none",
        "realized_performance": False,
        "trace_sha256": baseline_digest,
        "trace": baseline["trace"],
    }


def _git_output(arguments: list[str]) -> bytes | None:
    try:
        completed = subprocess.run(
            [EXPECTED_TOOL_PATHS["git"], *arguments],
            cwd=ROOT,
            env={
                "LC_ALL": "C",
                "LANG": "C",
                "PATH": "/usr/bin:/bin",
            },
            capture_output=True,
            check=False,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def source_identity() -> dict[str, Any]:
    head = _git_output(["rev-parse", "HEAD"])
    short_head = _git_output(["rev-parse", "--short=12", "HEAD"])
    status = _git_output(["status", "--porcelain=v1", "-z"])
    tracked = _git_output(["ls-files", "-z"])
    require(
        head is not None
        and short_head is not None
        and status is not None
        and tracked is not None,
        "Git source identity is unavailable",
    )
    digest = hashlib.sha256()
    count = 0
    paths = [
        Path(item.decode("utf-8", errors="surrogateescape"))
        for item in tracked.split(b"\0")
        if item
    ]
    for relative in sorted(paths, key=lambda item: item.as_posix()):
        absolute = ROOT / relative
        if not absolute.is_file():
            continue
        encoded = relative.as_posix().encode(
            "utf-8", errors="surrogateescape"
        )
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        with absolute.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        count += 1
    return {
        "git_sha": head.decode("ascii").strip(),
        "git_sha_short": short_head.decode("ascii").strip(),
        "git_dirty": bool(status),
        "working_tree_status_sha256": sha256_bytes(status),
        "tracked_worktree_sha256": digest.hexdigest(),
        "tracked_files": count,
    }


def file_identity(path: Path) -> dict[str, Any]:
    try:
        stat_result = path.lstat()
    except OSError as error:
        raise ValueError(f"attested input is absent: {path}") from error
    require(
        not stat.S_ISLNK(stat_result.st_mode)
        and stat.S_ISREG(stat_result.st_mode),
        f"attested input is not a regular non-symlink file: {path}",
    )
    return {
        "path": str(path),
        "size_bytes": stat_result.st_size,
        "sha256": sha256(path),
        "mode": oct(stat_result.st_mode & 0o777),
        "device": stat_result.st_dev,
        "inode": stat_result.st_ino,
    }


def _fd_identity(descriptor: int) -> dict[str, Any]:
    stat_result = os.fstat(descriptor)
    require(
        stat.S_ISREG(stat_result.st_mode),
        "sealed execution descriptor is not a regular file",
    )
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    require(
        offset == stat_result.st_size,
        "sealed execution descriptor size changed while hashing",
    )
    return {
        "size_bytes": stat_result.st_size,
        "sha256": digest.hexdigest(),
        "mode": oct(stat_result.st_mode & 0o777),
        "device": stat_result.st_dev,
        "inode": stat_result.st_ino,
    }


def _file_identity_core(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        key: identity[key]
        for key in (
            "size_bytes",
            "sha256",
            "mode",
            "device",
            "inode",
        )
    }


class SealedExecutionInputs:
    """Hold inode-pinned input descriptors and launch only through those FDs."""

    def __init__(self, *, binary: Path, platform: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        self.binary_path = binary
        self.platform_path = platform
        self.binary_fd = -1
        self.platform_fd = -1
        try:
            self.binary_fd = os.open(binary, flags)
            self.platform_fd = os.open(platform, flags)
            self.expected_paths = {
                "binary": file_identity(binary),
                "platform": file_identity(platform),
            }
            self.expected_fds = {
                "binary": _fd_identity(self.binary_fd),
                "platform": _fd_identity(self.platform_fd),
            }
            self.validate()
        except BaseException:
            self.close()
            raise

    @property
    def binary_exec_path(self) -> Path:
        return Path(f"/proc/self/fd/{self.binary_fd}")

    @property
    def platform_read_path(self) -> Path:
        return Path(f"/proc/self/fd/{self.platform_fd}")

    @property
    def pass_fds(self) -> tuple[int, int]:
        return (self.binary_fd, self.platform_fd)

    def validate(self) -> dict[str, Any]:
        require(
            self.binary_fd >= 0 and self.platform_fd >= 0,
            "sealed execution descriptors are closed",
        )
        observed_paths = {
            "binary": file_identity(self.binary_path),
            "platform": file_identity(self.platform_path),
        }
        observed_fds = {
            "binary": _fd_identity(self.binary_fd),
            "platform": _fd_identity(self.platform_fd),
        }
        require(
            observed_paths == self.expected_paths,
            "sealed execution input pathname identity changed",
        )
        require(
            observed_fds == self.expected_fds,
            "sealed execution input descriptor identity changed",
        )
        require(
            all(
                _file_identity_core(observed_paths[key])
                == observed_fds[key]
                for key in ("binary", "platform")
            ),
            "sealed execution pathname no longer names the pinned inode",
        )
        return {
            "paths": observed_paths,
            "descriptors": observed_fds,
        }

    def close(self) -> None:
        for attribute in ("platform_fd", "binary_fd"):
            descriptor = getattr(self, attribute, -1)
            if descriptor >= 0:
                os.close(descriptor)
                setattr(self, attribute, -1)

    def __del__(self) -> None:
        self.close()


def runtime_dependency_attestation(
    sealed_inputs: SealedExecutionInputs,
    *,
    source_policy: dict[str, Any],
) -> dict[str, Any]:
    runtime_environment = dict(source_policy["runtime_environment"])
    resolver = Path(source_policy["tool_paths"]["ldd"]).resolve()
    sealed_inputs.validate()
    completed = subprocess.run(
        [str(resolver), str(sealed_inputs.binary_exec_path)],
        cwd=ROOT,
        env=runtime_environment,
        pass_fds=(sealed_inputs.binary_fd,),
        capture_output=True,
        check=False,
    )
    sealed_inputs.validate()
    require(
        completed.returncode == 0,
        "ELF dynamic-loader dependency resolution failed: "
        + completed.stderr.decode(
            "utf-8", errors="replace"
        ).strip(),
    )
    dependencies: list[dict[str, Any]] = []
    virtual_objects: list[str] = []
    for raw_line in completed.stdout.decode(
        "utf-8", errors="strict"
    ).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        require(
            "not found" not in line,
            f"ELF dependency is unresolved: {line}",
        )
        if "=>" in line:
            soname, remainder = (
                part.strip() for part in line.split("=>", 1)
            )
            resolved_text = remainder.rsplit(" (", 1)[0].strip()
            require(
                resolved_text.startswith("/"),
                f"ELF dependency resolution is invalid: {line}",
            )
        else:
            resolved_text = line.rsplit(" (", 1)[0].strip()
            if not resolved_text.startswith("/"):
                require(
                    resolved_text.startswith("linux-vdso"),
                    f"unexpected ELF dependency resolver output: {line}",
                )
                virtual_objects.append(resolved_text)
                continue
            soname = Path(resolved_text).name
        resolved = Path(resolved_text).resolve()
        identity = file_identity(resolved)
        dependencies.append(
            {
                "soname": soname,
                "resolved_path": str(resolved),
                "size_bytes": identity["size_bytes"],
                "sha256": identity["sha256"],
                "device": identity["device"],
                "inode": identity["inode"],
            }
        )
    dependencies.sort(
        key=lambda item: (item["soname"], item["resolved_path"])
    )
    require(
        dependencies
        and len(dependencies)
        == len(
            {
                (item["soname"], item["resolved_path"])
                for item in dependencies
            }
        ),
        "ELF dependency resolution is empty or duplicated",
    )
    normalized = {
        "dependencies": dependencies,
        "virtual_objects": sorted(virtual_objects),
    }
    return {
        "schema_version": 1,
        "scope": (
            "ldd_reported_ELF_dynamic_loader_resolution_closure_for_"
            "the_descriptor_executed_binary_including_transitive_NEEDED_"
            "objects"
        ),
        "limitation": (
            "runtime_dlopen_objects_including_the_CUDA_driver_are_not_"
            "covered; this_is_not_a_complete_runtime_image_attestation"
        ),
        "complete_runtime_image_attested": False,
        "runtime_dlopen_objects_attested": False,
        "binary_descriptor": _fd_identity(sealed_inputs.binary_fd),
        "runtime_environment": _environment_attestation(
            runtime_environment
        ),
        "resolver": _version_attestation(
            "dynamic-loader resolver",
            resolver,
            ["--version"],
            environment=runtime_environment,
        ),
        **normalized,
        "normalized_resolution_sha256": sha256_bytes(
            canonical_bytes(normalized)
        ),
    }


def materialize_attested_inputs(
    output_dir: Path,
    *,
    rebuilt_binary: Path,
    source_platform: Path,
) -> tuple[Path, Path]:
    attested_dir = output_dir / "attested-inputs"
    attested_dir.mkdir(parents=True, exist_ok=False)
    attested_binary = attested_dir / "sparseq-run"
    attested_platform = attested_dir / "platform.json"
    for source, destination, mode in (
        (rebuilt_binary, attested_binary, 0o555),
        (source_platform, attested_platform, 0o444),
    ):
        source_identity = file_identity(source)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        require(not temporary.exists(), f"temporary input exists: {temporary}")
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, destination)
        require(
            source_identity["sha256"] == file_identity(destination)["sha256"],
            f"attested copy differs from source: {source}",
        )
    return attested_binary, attested_platform


def portable_file_identity(
    path: Path,
    *,
    relative_to: Path,
) -> dict[str, Any]:
    identity = file_identity(path)
    relative = Path(
        os.path.relpath(path.resolve(), relative_to.resolve())
    )
    require(
        not relative.is_absolute(),
        "portable evidence identity unexpectedly became absolute",
    )
    return {
        "path": relative.as_posix(),
        "size_bytes": identity["size_bytes"],
        "sha256": identity["sha256"],
    }


def validate_summary_integrity_manifest(
    manifest_path: Path,
    *,
    expected_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    observed = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(
        isinstance(observed, dict)
        and observed.get("schema_version") == 1
        and observed.get("kind") == "same_run_integrity_manifest"
        and observed.get("independent_validation") is False
        and observed.get("external_anchor_present") is False,
        "summary integrity manifest identity or scope is invalid",
    )
    if expected_manifest is not None:
        require(
            observed == expected_manifest,
            "summary integrity manifest differs after write",
        )
    files = observed.get("files")
    require(
        isinstance(files, dict)
        and set(files)
        == {
            "processed_summary",
            "raw_manifest",
            "raw_hash_manifest",
        },
        "summary integrity manifest file set is invalid",
    )
    for label, identity in files.items():
        require(
            isinstance(identity, dict)
            and set(identity) == {"path", "size_bytes", "sha256"}
            and isinstance(identity["path"], str)
            and not Path(identity["path"]).is_absolute()
            and isinstance(identity["size_bytes"], int)
            and identity["size_bytes"] >= 0
            and isinstance(identity["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])
            is not None,
            f"summary integrity identity is invalid: {label}",
        )
        target = (manifest_path.parent / identity["path"]).resolve()
        require(
            portable_file_identity(
                target, relative_to=manifest_path.parent
            )
            == identity,
            f"summary integrity target changed: {label}",
        )
    return observed


def write_summary_integrity_manifest(
    summary_path: Path,
    output_dir: Path,
    result: dict[str, Any],
    *,
    source_git_sha: str,
    raw_hash_aggregate_sha256: str,
) -> tuple[Path, dict[str, Any]]:
    integrity_path = summary_path.with_suffix(".sha256.json")
    require(
        not summary_path.exists() and not integrity_path.exists(),
        "summary or same-run integrity manifest already exists",
    )
    atomic_json(summary_path, result)
    require(
        json.loads(summary_path.read_text(encoding="utf-8")) == result,
        "processed summary differs after write",
    )
    manifest = {
        "schema_version": 1,
        "kind": "same_run_integrity_manifest",
        "algorithm": "sha256",
        "scope": (
            "same_runner_post_validation_integrity_for_processed_summary_"
            "and_raw_manifests"
        ),
        "independent_validation": False,
        "external_anchor_present": False,
        "source_git_sha": source_git_sha,
        "raw_hash_aggregate_sha256": raw_hash_aggregate_sha256,
        "files": {
            "processed_summary": portable_file_identity(
                summary_path, relative_to=integrity_path.parent
            ),
            "raw_manifest": portable_file_identity(
                output_dir / "manifest.json",
                relative_to=integrity_path.parent,
            ),
            "raw_hash_manifest": portable_file_identity(
                output_dir / "raw-hash-manifest.json",
                relative_to=integrity_path.parent,
            ),
        },
    }
    atomic_json(integrity_path, manifest)
    validate_summary_integrity_manifest(
        integrity_path, expected_manifest=manifest
    )
    return integrity_path, manifest


def materialize_build_evidence(
    output_dir: Path,
    build_attestation: dict[str, Any],
) -> dict[str, Any]:
    destination_dir = (
        output_dir / "attested-inputs" / "build-evidence"
    )
    destination_dir.mkdir(parents=True, exist_ok=False)
    sources = list(build_attestation.get("evidence_files", []))
    sources.append(
        {
            "label": "build-attestation",
            "identity": build_attestation.get("attestation_identity"),
        }
    )
    require(sources, "build evidence source inventory is empty")
    entries: list[dict[str, Any]] = []
    destination_names: set[str] = set()
    for item in sources:
        require(
            isinstance(item, dict)
            and isinstance(item.get("label"), str)
            and isinstance(item.get("identity"), dict)
            and isinstance(item["identity"].get("path"), str),
            "build evidence source entry is invalid",
        )
        source_identity = item["identity"]
        source = Path(source_identity["path"])
        require(
            file_identity(source) == source_identity,
            f"build evidence source changed before copy: {source}",
        )
        destination_name = source.name
        require(
            destination_name not in destination_names,
            f"build evidence destination collides: {destination_name}",
        )
        destination_names.add(destination_name)
        destination = destination_dir / destination_name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        require(
            not temporary.exists(),
            f"temporary build evidence exists: {temporary}",
        )
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o444)
        os.replace(temporary, destination)
        copied = file_identity(destination)
        require(
            copied["sha256"] == source_identity["sha256"]
            and copied["size_bytes"] == source_identity["size_bytes"],
            f"build evidence copy differs from source: {source}",
        )
        entries.append(
            {
                "label": item["label"],
                **portable_file_identity(
                    destination, relative_to=output_dir
                ),
            }
        )
    manifest = {
        "schema_version": 1,
        "scope": (
            "same_run_cmake_cache_ctest_junit_build_attestation_and_"
            "configure_build_inventory_ctest_streams"
        ),
        "files": sorted(entries, key=lambda item: item["path"]),
        "aggregate_sha256": sha256_bytes(
            canonical_bytes(
                sorted(entries, key=lambda item: item["path"])
            )
        ),
    }
    manifest_path = destination_dir / "manifest.json"
    atomic_json(manifest_path, manifest)
    os.chmod(manifest_path, 0o444)
    require(
        json.loads(manifest_path.read_text(encoding="utf-8"))
        == manifest,
        "materialized build evidence manifest differs after write",
    )
    return {
        "manifest": manifest,
        "manifest_identity": portable_file_identity(
            manifest_path, relative_to=output_dir
        ),
    }


def validate_materialized_build_evidence(
    output_dir: Path,
    materialized: dict[str, Any],
) -> bool:
    expected_manifest = materialized.get("manifest")
    manifest_identity = materialized.get("manifest_identity")
    require(
        isinstance(expected_manifest, dict)
        and isinstance(manifest_identity, dict)
        and isinstance(manifest_identity.get("path"), str),
        "materialized build evidence attestation is invalid",
    )
    manifest_path = output_dir / manifest_identity["path"]
    require(
        portable_file_identity(
            manifest_path, relative_to=output_dir
        )
        == manifest_identity,
        "materialized build evidence manifest changed",
    )
    observed_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )
    require(
        observed_manifest == expected_manifest,
        "materialized build evidence manifest content changed",
    )
    entries = expected_manifest.get("files")
    require(
        isinstance(entries, list) and entries,
        "materialized build evidence file inventory is invalid",
    )
    observed_entries: list[dict[str, Any]] = []
    for entry in entries:
        require(
            isinstance(entry, dict)
            and isinstance(entry.get("label"), str)
            and isinstance(entry.get("path"), str),
            "materialized build evidence file entry is invalid",
        )
        path = output_dir / entry["path"]
        portable = portable_file_identity(path, relative_to=output_dir)
        observed = {"label": entry["label"], **portable}
        require(
            observed == entry
            and os.stat(path).st_mode & 0o222 == 0,
            f"materialized build evidence changed or became writable: "
            f"{entry['path']}",
        )
        observed_entries.append(observed)
    ordered = sorted(observed_entries, key=lambda item: item["path"])
    require(
        expected_manifest.get("aggregate_sha256")
        == sha256_bytes(canonical_bytes(ordered)),
        "materialized build evidence aggregate differs",
    )
    return True


def campaign_input_snapshot(
    *,
    config_path: Path,
    platform: Path,
    binary: Path,
    source_platform: Path | None = None,
    rebuilt_binary: Path | None = None,
) -> dict[str, Any]:
    snapshot = {
        "source": source_identity(),
        "config": file_identity(config_path),
        "platform": file_identity(platform),
        "binary": file_identity(binary),
    }
    if source_platform is not None:
        snapshot["source_platform"] = file_identity(source_platform)
    if rebuilt_binary is not None:
        snapshot["rebuilt_binary"] = file_identity(rebuilt_binary)
    return snapshot


def execution_input_snapshot(
    *, platform: Path, binary: Path
) -> dict[str, Any]:
    return {
        "platform": file_identity(platform),
        "binary": file_identity(binary),
    }


def validate_execution_input_stability(
    expected: dict[str, Any], observed: dict[str, Any]
) -> bool:
    require(
        observed == expected,
        "sealed execution binary/platform changed before invocation",
    )
    return True


def validate_campaign_input_stability(
    start: dict[str, Any],
    end: dict[str, Any],
) -> bool:
    require(
        start["source"]["git_dirty"] is False
        and end["source"]["git_dirty"] is False,
        "campaign source is not Git-clean",
    )
    require(
        start == end,
        "source/config/platform/binary changed during the campaign",
    )
    same_binary = start["binary"] == end["binary"]
    require(same_binary, "campaign binary changed")
    return same_binary


def parse_cmake_cache(path: Path) -> dict[str, dict[str, str]]:
    identity = file_identity(path)
    require(
        identity["size_bytes"] > 0,
        "CMake cache is empty",
    )
    entries: dict[str, dict[str, str]] = {}
    for line in path.read_text(
        encoding="utf-8", errors="strict"
    ).splitlines():
        if (
            not line
            or line.startswith("#")
            or line.startswith("//")
            or "=" not in line
        ):
            continue
        typed_key, value = line.split("=", 1)
        if ":" not in typed_key:
            continue
        key, entry_type = typed_key.rsplit(":", 1)
        require(
            key not in entries,
            f"CMake cache key is duplicated: {key}",
        )
        entries[key] = {"type": entry_type, "value": value}
    require(entries, "CMake cache contains no typed entries")
    return entries


def _cache_value(
    cache: dict[str, dict[str, str]], key: str
) -> str:
    entry = cache.get(key)
    require(
        isinstance(entry, dict)
        and isinstance(entry.get("value"), str),
        f"CMake cache key is absent: {key}",
    )
    return str(entry["value"])


def validate_cmake_cache_contract(
    cache: dict[str, dict[str, str]],
    *,
    source_policy: dict[str, Any],
    custatevec_root: Path,
) -> dict[str, str]:
    tool_paths = source_policy["tool_paths"]
    expected = {
        "CMAKE_GENERATOR": str(source_policy["cmake_generator"]),
        "CMAKE_BUILD_TYPE": str(source_policy["cmake_build_type"]),
        "CMAKE_CUDA_ARCHITECTURES":
            str(source_policy["cuda_architectures"]),
        "SPARSEQ_ENABLE_CUDA": "ON",
        "SPARSEQ_ENABLE_CUQUANTUM": "ON",
        "SPARSEQ_BUILD_TESTS": "ON",
        "SPARSEQ_BUILD_BENCHMARKS": "ON",
        **{
            str(key): str(value)
            for key, value in source_policy[
                "cmake_cache_contract"
            ].items()
        },
    }
    observed = {key: _cache_value(cache, key) for key in expected}
    require(
        observed == expected,
        "fresh build CMake cache differs from the sealed Release/CUDA "
        "contract",
    )
    observed_root = Path(
        _cache_value(cache, "CUSTATEVEC_ROOT")
    ).resolve()
    require(
        observed_root == custatevec_root,
        "fresh build cuStateVec root differs from the requested root",
    )
    tool_cache_fields = {
        "CMAKE_COMMAND": str(tool_paths["cmake"]),
        "CMAKE_CTEST_COMMAND": str(tool_paths["ctest"]),
        "CMAKE_MAKE_PROGRAM": str(tool_paths["ninja"]),
        "CMAKE_CXX_COMPILER": _cache_value(
            cache, "CMAKE_CXX_COMPILER"
        ),
        "CMAKE_CUDA_COMPILER": _cache_value(
            cache, "CMAKE_CUDA_COMPILER"
        ),
        "CMAKE_CUDA_HOST_COMPILER": _cache_value(
            cache, "CMAKE_CUDA_HOST_COMPILER"
        ),
        "Python3_EXECUTABLE": _cache_value(
            cache, "Python3_EXECUTABLE"
        ),
        "PKG_CONFIG_EXECUTABLE": _cache_value(
            cache, "PKG_CONFIG_EXECUTABLE"
        ),
        "CMAKE_LINKER": _cache_value(cache, "CMAKE_LINKER"),
        "CMAKE_AR": _cache_value(cache, "CMAKE_AR"),
        "CMAKE_RANLIB": _cache_value(cache, "CMAKE_RANLIB"),
    }
    expected_tool_fields = {
        "CMAKE_COMMAND": str(tool_paths["cmake"]),
        "CMAKE_CTEST_COMMAND": str(tool_paths["ctest"]),
        "CMAKE_MAKE_PROGRAM": str(tool_paths["ninja"]),
        "CMAKE_CXX_COMPILER": str(tool_paths["cxx"]),
        "CMAKE_CUDA_COMPILER": str(tool_paths["cuda"]),
        "CMAKE_CUDA_HOST_COMPILER": str(tool_paths["cxx"]),
        "Python3_EXECUTABLE": str(tool_paths["python"]),
        "PKG_CONFIG_EXECUTABLE": str(tool_paths["pkg_config"]),
        "CMAKE_LINKER": str(tool_paths["linker"]),
        "CMAKE_AR": str(tool_paths["archiver"]),
        "CMAKE_RANLIB": str(tool_paths["ranlib"]),
    }
    for key in ("CMAKE_COMMAND", "CMAKE_CTEST_COMMAND"):
        tool_cache_fields[key] = _cache_value(cache, key)
    for key, value in tool_cache_fields.items():
        require(
            Path(value).resolve().is_file()
            and Path(value).resolve()
            == Path(expected_tool_fields[key]).resolve(),
            f"fresh build tool differs or is absent: {key}",
        )
    return {
        **observed,
        "CUSTATEVEC_ROOT": str(observed_root),
        **tool_cache_fields,
    }


def _version_attestation(
    label: str,
    executable: Path,
    arguments: list[str],
    *,
    environment: dict[str, str],
) -> dict[str, Any]:
    resolved = executable.resolve()
    require(resolved.is_file(), f"{label} executable is absent")
    completed = subprocess.run(
        [str(resolved), *arguments],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        check=False,
    )
    require(
        completed.returncode == 0,
        f"{label} version query failed",
    )
    combined = completed.stdout + completed.stderr
    first_line = combined.decode(
        "utf-8", errors="replace"
    ).splitlines()
    require(first_line, f"{label} version output is empty")
    return {
        "executable": file_identity(resolved),
        "arguments": arguments,
        "first_line": first_line[0],
        "output_sha256": sha256_bytes(combined),
    }


def toolchain_attestation(
    source_policy: dict[str, Any],
) -> dict[str, Any]:
    tool_paths = source_policy["tool_paths"]
    environment = source_policy["build_environment"]
    require(
        Path(sys.executable).resolve()
        == Path(tool_paths["python"]).resolve(),
        "campaign Python interpreter differs from the sealed tool path",
    )
    queries = {
        "python": ("Python", ["--version"]),
        "cmake": ("CMake", ["--version"]),
        "ctest": ("CTest", ["--version"]),
        "ninja": ("Ninja", ["--version"]),
        "cxx": ("C++ compiler", ["--version"]),
        "cuda": ("CUDA compiler", ["--version"]),
        "linker": ("linker", ["--version"]),
        "archiver": ("archiver", ["--version"]),
        "ranlib": ("ranlib", ["--version"]),
        "ldd": ("dynamic-loader resolver", ["--version"]),
        "git": ("Git", ["--version"]),
        "pkg_config": ("pkg-config", ["--version"]),
        "ripgrep": ("ripgrep", ["--version"]),
    }
    return {
        key: _version_attestation(
            label,
            Path(tool_paths[key]),
            arguments,
            environment=environment,
        )
        for key, (label, arguments) in queries.items()
    }


def _environment_attestation(
    environment: dict[str, str],
) -> dict[str, Any]:
    require(
        environment
        and all(
            isinstance(key, str)
            and key
            and isinstance(value, str)
            and "\0" not in key
            and "\0" not in value
            for key, value in environment.items()
        ),
        "sealed environment is invalid",
    )
    return {
        "inherit_parent_environment": False,
        "entries": dict(sorted(environment.items())),
        "sha256": sha256_bytes(canonical_bytes(environment)),
        "explicitly_absent_injection_variables": [
            "CFLAGS",
            "CPPFLAGS",
            "CXXFLAGS",
            "CUDAFLAGS",
            "LDFLAGS",
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "NVCC_APPEND_FLAGS",
            "NVCC_PREPEND_FLAGS",
        ],
    }


def validate_junit_evidence(
    path: Path,
    *,
    expected_test_names: list[str],
) -> dict[str, Any]:
    require(
        len(expected_test_names) == len(set(expected_test_names)),
        "expected JUnit test names are duplicated",
    )
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError("CTest JUnit evidence is invalid XML") from error
    require(root.tag == "testsuite", "CTest JUnit root is not testsuite")

    def attribute_count(name: str) -> int:
        value = root.attrib.get(name, "0")
        require(
            isinstance(value, str)
            and re.fullmatch(r"[0-9]+", value) is not None,
            f"CTest JUnit {name} count is invalid",
        )
        return int(value)

    testcases = root.findall(".//testcase")
    names = [item.attrib.get("name") for item in testcases]
    expected = sorted(expected_test_names)
    observed = sorted(
        str(name) for name in names if isinstance(name, str)
    )
    child_failures = sum(
        len(item.findall("failure")) for item in testcases
    )
    child_errors = sum(len(item.findall("error")) for item in testcases)
    child_skips = sum(len(item.findall("skipped")) for item in testcases)
    require(
        attribute_count("tests") == len(expected)
        and attribute_count("failures") == 0
        and attribute_count("errors") == 0
        and attribute_count("disabled") == 0
        and attribute_count("skipped") == 0
        and len(testcases) == len(expected)
        and len(names) == len(set(names))
        and observed == expected
        and all(item.attrib.get("status") == "run" for item in testcases)
        and child_failures == 0
        and child_errors == 0
        and child_skips == 0,
        "CTest JUnit permits a failure, error, skip, disable, missing test, "
        "or non-run status",
    )
    return {
        "tests": len(testcases),
        "failures": 0,
        "errors": 0,
        "disabled": 0,
        "skipped": 0,
        "all_status_run": True,
        "test_name_inventory_sha256": sha256_bytes(
            canonical_bytes(expected)
        ),
    }


def configure_and_rebuild_runner(
    build_dir: Path,
    source_policy: dict[str, Any],
) -> dict[str, Any]:
    require(
        not build_dir.exists()
        and (ROOT / "build").resolve() in build_dir.parents,
        "sealed campaign requires a nonexistent build directory under "
        "the repository build/ tree",
    )
    custatevec_environment = str(
        source_policy["custatevec_root_environment"]
    )
    custatevec_text = os.environ.get(custatevec_environment)
    require(
        isinstance(custatevec_text, str) and custatevec_text,
        f"{custatevec_environment} is required for the sealed build",
    )
    custatevec_root = Path(custatevec_text).resolve()
    require(
        custatevec_root.is_dir(),
        f"{custatevec_environment} is not a directory",
    )
    tool_paths = source_policy["tool_paths"]
    build_environment = dict(source_policy["build_environment"])
    runtime_environment = dict(source_policy["runtime_environment"])
    ctest_environment = dict(source_policy["ctest_environment"])
    build_environment_attestation = _environment_attestation(
        build_environment
    )
    runtime_environment_attestation = _environment_attestation(
        runtime_environment
    )
    ctest_environment_attestation = _environment_attestation(
        ctest_environment
    )
    toolchain_start = toolchain_attestation(source_policy)
    build_dir.mkdir(parents=True, exist_ok=False)

    def execute_logged(
        label: str,
        command: list[str],
        *,
        environment: dict[str, str] = build_environment,
    ) -> tuple[subprocess.CompletedProcess[bytes], dict[str, Any]]:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            capture_output=True,
            check=False,
        )
        stdout_path = build_dir / f"{label}.stdout.log"
        stderr_path = build_dir / f"{label}.stderr.log"
        atomic_bytes(stdout_path, completed.stdout)
        atomic_bytes(stderr_path, completed.stderr)
        os.chmod(stdout_path, 0o444)
        os.chmod(stderr_path, 0o444)
        execution = {
            "label": label,
            "command": command,
            "command_sha256": sha256_bytes(canonical_bytes(command)),
            "environment_sha256": sha256_bytes(
                canonical_bytes(environment)
            ),
            "returncode": completed.returncode,
            "stdout": file_identity(stdout_path),
            "stderr": file_identity(stderr_path),
        }
        if completed.returncode != 0:
            diagnostic = (
                completed.stdout + completed.stderr
            ).decode("utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"fresh {label} failed with exit "
                f"{completed.returncode}: {diagnostic}"
            )
        return completed, execution

    bool_value = lambda value: "ON" if value is True else "OFF"
    configure_command = [
        str(tool_paths["cmake"]),
        "-S",
        str(ROOT),
        "-B",
        str(build_dir),
        "-G",
        str(source_policy["cmake_generator"]),
        "-DCMAKE_BUILD_TYPE="
        + str(source_policy["cmake_build_type"]),
        "-DCMAKE_CUDA_ARCHITECTURES="
        + str(source_policy["cuda_architectures"]),
        "-DCMAKE_MAKE_PROGRAM=" + str(tool_paths["ninja"]),
        "-DCMAKE_CXX_COMPILER=" + str(tool_paths["cxx"]),
        "-DCMAKE_CUDA_COMPILER=" + str(tool_paths["cuda"]),
        "-DCMAKE_CUDA_HOST_COMPILER=" + str(tool_paths["cxx"]),
        "-DPython3_EXECUTABLE=" + str(tool_paths["python"]),
        "-DPKG_CONFIG_EXECUTABLE=" + str(tool_paths["pkg_config"]),
        "-DCMAKE_LINKER=" + str(tool_paths["linker"]),
        "-DCMAKE_AR=" + str(tool_paths["archiver"]),
        "-DCMAKE_RANLIB=" + str(tool_paths["ranlib"]),
        "-DSPARSEQ_ENABLE_CUDA="
        + bool_value(source_policy["enable_cuda"]),
        "-DSPARSEQ_ENABLE_CUQUANTUM="
        + bool_value(source_policy["enable_cuquantum"]),
        "-DSPARSEQ_BUILD_TESTS="
        + bool_value(source_policy["build_tests"]),
        "-DSPARSEQ_BUILD_BENCHMARKS="
        + bool_value(source_policy["build_benchmarks"]),
        "-DCUSTATEVEC_ROOT=" + str(custatevec_root),
        *[
            f"-D{key}={value}"
            for key, value in source_policy[
                "cmake_cache_contract"
            ].items()
        ],
    ]
    build_command = [
        str(tool_paths["cmake"]),
        "--build",
        str(build_dir),
        "--parallel",
        str(source_policy["build_parallelism"]),
    ]
    executions: list[dict[str, Any]] = []
    for label, command in (
        ("configure", configure_command),
        ("build", build_command),
    ):
        _, execution = execute_logged(label, command)
        executions.append(execution)

    cache_path = build_dir / "CMakeCache.txt"
    cache = parse_cmake_cache(cache_path)
    cache_contract = validate_cmake_cache_contract(
        cache,
        source_policy=source_policy,
        custatevec_root=custatevec_root,
    )
    listing_command = [
        str(tool_paths["ctest"]),
        "--test-dir",
        str(build_dir),
        "--show-only=json-v1",
    ]
    listing, listing_execution = execute_logged(
        "ctest-inventory", listing_command
    )
    executions.append(listing_execution)
    try:
        listing_json = json.loads(listing.stdout)
    except json.JSONDecodeError as error:
        raise ValueError("CTest inventory is not valid JSON") from error
    tests = listing_json.get("tests")
    require(
        isinstance(tests, list)
        and len(tests) == source_policy["expected_ctest_count"],
        "fresh build CTest count differs from the sealed contract",
    )
    test_names = [
        str(test.get("name"))
        for test in tests
        if isinstance(test, dict)
        and isinstance(test.get("name"), str)
    ]
    inventory_sha256 = sha256_bytes(
        canonical_bytes(sorted(test_names))
    )
    require(
        len(test_names) == len(tests)
        and len(set(test_names)) == len(test_names)
        and inventory_sha256
        == source_policy["expected_ctest_inventory_sha256"],
        "fresh build CTest inventory differs from the preregistered "
        "name-set digest",
    )
    junit_path = build_dir / "scheme-isolation-ctest.xml"
    ctest_command = [
        str(tool_paths["ctest"]),
        "--test-dir",
        str(build_dir),
        "--output-on-failure",
        "--no-tests=error",
        "--parallel",
        "1",
        "--output-junit",
        str(junit_path),
    ]
    _, ctest_execution = execute_logged(
        "ctest", ctest_command, environment=ctest_environment
    )
    executions.append(ctest_execution)
    require(
        junit_path.is_file(),
        "fresh build CTest did not write JUnit evidence",
    )
    junit_validation = validate_junit_evidence(
        junit_path, expected_test_names=test_names
    )
    require(
        junit_validation["test_name_inventory_sha256"]
        == inventory_sha256,
        "CTest JUnit inventory differs from the preregistered listing",
    )
    toolchain_end = toolchain_attestation(source_policy)
    require(
        toolchain_start == toolchain_end,
        "sealed build toolchain changed during configure/build/CTest",
    )
    cache_identity = file_identity(cache_path)
    junit_identity = file_identity(junit_path)
    evidence_files = [
        {"label": "cmake-cache", "identity": cache_identity},
        {"label": "ctest-junit", "identity": junit_identity},
        *[
            {
                "label": f"{execution['label']}-{stream}",
                "identity": execution[stream],
            }
            for execution in executions
            for stream in ("stdout", "stderr")
        ],
    ]
    attestation_payload = {
        "schema_version": 2,
        "fresh_nonexistent_build_directory_required": True,
        "configure_before_build": True,
        "build_all_targets_before_ctest": True,
        "ctest_before_campaign": True,
        "ctest_count": len(test_names),
        "ctest_test_name_inventory_sha256": inventory_sha256,
        "ctest_junit_validation": junit_validation,
        "cache_contract": cache_contract,
        "cache_identity": cache_identity,
        "junit_identity": junit_identity,
        "build_environment": build_environment_attestation,
        "runtime_environment": runtime_environment_attestation,
        "ctest_environment": ctest_environment_attestation,
        "toolchain_start_end_equal": True,
        "toolchain": toolchain_start,
        "executions": executions,
        "evidence_files": evidence_files,
        "dynamic_runtime_scope": (
            "ELF_loader_resolution_closure_attested_separately; "
            "runtime_dlopen_objects_not_covered"
        ),
    }
    attestation_path = build_dir / "scheme-isolation-build-attestation.json"
    atomic_json(attestation_path, attestation_payload)
    os.chmod(attestation_path, 0o444)
    return {
        **attestation_payload,
        "attestation_identity": file_identity(attestation_path),
        "parallelism": source_policy["build_parallelism"],
    }


def validate_build_attestation_stability(
    build_attestation: dict[str, Any],
) -> bool:
    identities = [
        build_attestation.get("cache_identity"),
        build_attestation.get("junit_identity"),
        build_attestation.get("attestation_identity"),
    ]
    evidence_files = build_attestation.get("evidence_files")
    require(
        isinstance(evidence_files, list) and evidence_files,
        "build attestation evidence file inventory is invalid",
    )
    identities.extend(
        item.get("identity")
        for item in evidence_files
        if isinstance(item, dict)
    )
    for expected in identities:
        require(
            isinstance(expected, dict)
            and isinstance(expected.get("path"), str),
            "build attestation file identity is invalid",
        )
        require(
            file_identity(Path(expected["path"])) == expected,
            "build attestation evidence changed during campaign",
        )
    return True


def raw_hash_manifest(output_dir: Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        stat_result = path.lstat()
        require(
            not stat.S_ISLNK(stat_result.st_mode),
            f"raw hash tree contains a symlink: {path}",
        )
        if stat.S_ISDIR(stat_result.st_mode):
            continue
        require(
            stat.S_ISREG(stat_result.st_mode),
            f"raw hash tree contains a non-regular file: {path}",
        )
        if (
            path.name == "raw-hash-manifest.json"
            or path.name.endswith(".tmp")
        ):
            continue
        entries.append(
            {
                "path": path.relative_to(output_dir).as_posix(),
                "size_bytes": stat_result.st_size,
                "sha256": sha256(path),
            }
        )
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": (
            "all_recursive_regular_files_except_raw_hash_manifest_and_"
            "temporary_files"
        ),
        "files": entries,
        "aggregate_sha256": sha256_bytes(canonical_bytes(entries)),
    }


def verify_raw_hash_manifest(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "raw-hash-manifest.json"
    require(path.is_file(), "raw hash manifest is absent")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    expected = raw_hash_manifest(output_dir)
    require(recorded == expected, "raw hash manifest differs")
    return recorded


def load_single_record_with_identity(
    path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path}: record is not UTF-8") from error
    lines = [
        line
        for line in text.splitlines()
        if line.strip()
    ]
    require(len(lines) == 1, f"{path}: expected exactly one run record")
    value = json.loads(lines[0])
    require(isinstance(value, dict), f"{path}: record is invalid")
    return value, {
        "size_bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def load_single_record(path: Path) -> dict[str, Any]:
    value, _ = load_single_record_with_identity(path)
    return value


def record_file_identity(path: Path) -> dict[str, Any]:
    try:
        stat_result = path.lstat()
    except OSError as error:
        raise ValueError(f"record is absent: {path}") from error
    require(
        not stat.S_ISLNK(stat_result.st_mode)
        and stat.S_ISREG(stat_result.st_mode),
        f"record is not a regular non-symlink file: {path}",
    )
    payload = path.read_bytes()
    require(
        len(payload) == stat_result.st_size,
        f"record size changed while reading: {path}",
    )
    return {
        "size_bytes": len(payload),
        "sha256": sha256_bytes(payload),
    }


def pin_validated_record_identity(
    output_dir: Path,
    path: Path,
    loaded_identity: dict[str, Any],
    pinned: dict[str, dict[str, Any]],
) -> None:
    relative = path.relative_to(output_dir).as_posix()
    require(
        relative.startswith("raw/"),
        f"{relative}: validated record is outside the raw record tree",
    )
    require(
        relative not in pinned,
        f"{relative}: validated record identity was already pinned",
    )
    require(
        record_file_identity(path) == loaded_identity,
        f"{relative}: record changed between load and validation",
    )
    pinned[relative] = dict(loaded_identity)


def verify_pinned_record_identities(
    output_dir: Path,
    pinned: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    raw_dir = output_dir / "raw"
    observed_paths: set[str] = set()
    for path in raw_dir.rglob("*"):
        stat_result = path.lstat()
        require(
            not stat.S_ISLNK(stat_result.st_mode),
            f"raw record tree contains a symlink: {path}",
        )
        if stat.S_ISDIR(stat_result.st_mode):
            continue
        require(
            stat.S_ISREG(stat_result.st_mode),
            f"raw record tree contains a non-regular file: {path}",
        )
        observed_paths.add(path.relative_to(output_dir).as_posix())
    require(
        observed_paths == set(pinned),
        "raw record tree differs from the validated pinned record set",
    )
    entries: list[dict[str, Any]] = []
    for relative in sorted(pinned):
        current = record_file_identity(output_dir / relative)
        require(
            current == pinned[relative],
            f"{relative}: pinned record identity changed",
        )
        entries.append(
            {
                "path": relative,
                "size_bytes": current["size_bytes"],
                "sha256": current["sha256"],
            }
        )
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": (
            "all_successfully_loaded_and_validated_child_run_records_and_"
            "parent_process_wall_evidence_files"
        ),
        "record_count": len(entries),
        "records": entries,
        "aggregate_sha256": sha256_bytes(canonical_bytes(entries)),
    }


def validate_pins_against_raw_hash_manifest(
    pinned_attestation: dict[str, Any],
    raw_manifest: dict[str, Any],
) -> None:
    expected = {
        str(entry["path"]): {
            "size_bytes": int(entry["size_bytes"]),
            "sha256": str(entry["sha256"]),
        }
        for entry in pinned_attestation["records"]
    }
    observed = {
        str(entry["path"]): {
            "size_bytes": int(entry["size_bytes"]),
            "sha256": str(entry["sha256"]),
        }
        for entry in raw_manifest["files"]
        if str(entry["path"]).startswith("raw/")
    }
    require(
        observed == expected,
        "raw hash manifest does not match pinned validated records",
    )


def run_one(
    command: list[str],
    label: str,
    *,
    sealed_inputs: SealedExecutionInputs,
    environment: dict[str, str],
) -> dict[str, Any]:
    require(
        command
        and command[0] == str(sealed_inputs.binary_exec_path),
        "command does not execute the pinned binary descriptor",
    )
    if "--platform" in command:
        platform_index = command.index("--platform")
        require(
            platform_index + 1 < len(command)
            and command[platform_index + 1]
            == str(sealed_inputs.platform_read_path),
            "command does not read the pinned platform descriptor",
        )
    # Hash both the retained descriptors and their original pathnames
    # immediately adjacent to process creation.  The child receives the same
    # open descriptions via pass_fds and never re-resolves the source paths.
    sealed_inputs.validate()
    started_ns = time.monotonic_ns()
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        pass_fds=sealed_inputs.pass_fds,
    )
    ended_ns = time.monotonic_ns()
    process_wall_ns = ended_ns - started_ns
    sealed_inputs.validate()
    if completed.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    require(process_wall_ns > 0, f"{label}: process wall time is invalid")
    return {
        "clock": "time.monotonic_ns",
        "scope": PROCESS_WALL_SCOPE,
        "started_monotonic_ns": started_ns,
        "ended_monotonic_ns": ended_ns,
        "process_wall_ns": process_wall_ns,
        "command_sha256": sha256_bytes(canonical_bytes(command)),
        "environment_sha256": _environment_attestation(
            environment
        )["sha256"],
    }


def persist_process_wall_evidence(
    output_dir: Path,
    record_path: Path,
    invocation: dict[str, Any],
    *,
    phase: str,
    role: str,
    workload_id: str,
    seed: int,
    variant_id: str,
    round_index: int | None,
    position: int | None,
    child_record_identity: dict[str, Any],
    pinned: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    relative_record = record_path.relative_to(output_dir).as_posix()
    evidence_path = record_path.with_name(
        record_path.stem + ".process-wall.json"
    )
    require(
        not evidence_path.exists(),
        f"process wall evidence already exists: {evidence_path}",
    )
    evidence = {
        "schema_version": 1,
        "record_type": "parent_process_wall",
        "clock": invocation["clock"],
        "scope": invocation["scope"],
        "child_record_path": relative_record,
        "child_record_size_bytes": child_record_identity["size_bytes"],
        "child_record_sha256": child_record_identity["sha256"],
        "phase": phase,
        "role": role,
        "workload_id": workload_id,
        "seed": seed,
        "variant_id": variant_id,
        "round": round_index,
        "position": position,
        "started_monotonic_ns": invocation["started_monotonic_ns"],
        "ended_monotonic_ns": invocation["ended_monotonic_ns"],
        "process_wall_ns": invocation["process_wall_ns"],
        "command_sha256": invocation["command_sha256"],
        "environment_sha256": invocation["environment_sha256"],
    }
    atomic_json(evidence_path, evidence)
    observed = json.loads(evidence_path.read_text(encoding="utf-8"))
    require(
        observed == evidence
        and observed["clock"] == "time.monotonic_ns"
        and observed["scope"] == PROCESS_WALL_SCOPE
        and integer(
            observed["ended_monotonic_ns"],
            "process wall end",
            1,
        )
        - integer(
            observed["started_monotonic_ns"],
            "process wall start",
            1,
        )
        == integer(observed["process_wall_ns"], "process wall duration", 1)
        and isinstance(observed["command_sha256"], str)
        and re.fullmatch(r"[0-9a-f]{64}", observed["command_sha256"])
        is not None
        and isinstance(observed["environment_sha256"], str)
        and re.fullmatch(
            r"[0-9a-f]{64}", observed["environment_sha256"]
        )
        is not None,
        f"{evidence_path}: persisted process wall evidence differs",
    )
    evidence_identity = record_file_identity(evidence_path)
    pin_validated_record_identity(
        output_dir,
        evidence_path,
        evidence_identity,
        pinned,
    )
    return observed


def validate_child_timing_within_process_wall(
    metrics: dict[str, Any],
    process_wall_evidence: dict[str, Any],
    *,
    context: str,
) -> bool:
    charged = finite(
        metrics.get("charged_execution_ns"),
        f"{context}: charged child execution",
        0.0,
    )
    process_wall = integer(
        process_wall_evidence.get("process_wall_ns"),
        f"{context}: parent process wall",
        1,
    )
    require(
        0.0 < charged <= float(process_wall),
        f"{context}: charged child timing is not a strict component of "
        "the parent process wall",
    )
    return True


def _record_path(
    output_dir: Path,
    *,
    phase: str,
    workload_id: str,
    seed: int,
    variant_id: str,
    round_index: int | None = None,
    position: int | None = None,
) -> Path:
    directory = output_dir / "raw" / phase / workload_id / f"seed-{seed}"
    if round_index is None:
        return directory / f"{variant_id}.json"
    require(position is not None, "timed record position is absent")
    return directory / (
        f"round-{round_index:02d}-position-{position:02d}-{variant_id}.json"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-scheme-isolation-smoke.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()

    config_path = (ROOT / arguments.config).resolve()
    config = load_config(config_path)
    build_dir = (ROOT / arguments.build_dir).resolve()
    rebuilt_binary = (build_dir / "sparseq-run").resolve()
    source_platform = (ROOT / config["platform_profile"]).resolve()
    output_dir = (ROOT / arguments.output_dir).resolve()
    summary_path = (ROOT / arguments.summary).resolve()
    summary_integrity_path = summary_path.with_suffix(".sha256.json")
    require(
        source_platform.is_file(),
        f"platform profile is absent: {source_platform}",
    )
    require(not output_dir.exists(), f"output directory exists: {output_dir}")
    require(
        summary_path != output_dir
        and output_dir not in summary_path.parents,
        "summary must be outside the raw hash tree",
    )
    require(
        not summary_path.exists(),
        f"refusing to replace summary: {summary_path}",
    )
    require(
        not summary_integrity_path.exists(),
        "refusing to replace summary integrity manifest: "
        f"{summary_integrity_path}",
    )
    prebuild_source = source_identity()
    require(
        prebuild_source["git_dirty"] is False,
        "dirty source is rejected by the sealed config",
    )
    build_attestation = configure_and_rebuild_runner(
        build_dir, config["source_policy"]
    )
    require(
        rebuilt_binary.is_file(),
        f"runner is absent after rebuild: {rebuilt_binary}",
    )
    output_dir.mkdir(parents=True)
    binary, platform = materialize_attested_inputs(
        output_dir,
        rebuilt_binary=rebuilt_binary,
        source_platform=source_platform,
    )
    build_evidence = materialize_build_evidence(
        output_dir, build_attestation
    )
    inputs_start = campaign_input_snapshot(
        config_path=config_path,
        platform=platform,
        binary=binary,
        source_platform=source_platform,
        rebuilt_binary=rebuilt_binary,
    )
    execution_inputs_start = execution_input_snapshot(
        platform=platform, binary=binary
    )
    sealed_inputs = SealedExecutionInputs(
        binary=binary, platform=platform
    )
    sealed_inputs_start = sealed_inputs.validate()
    runtime_environment = dict(
        config["source_policy"]["runtime_environment"]
    )
    runtime_dependencies_start = runtime_dependency_attestation(
        sealed_inputs, source_policy=config["source_policy"]
    )
    runtime_dependencies_path = (
        output_dir
        / "attested-inputs"
        / "runtime-dependencies.json"
    )
    atomic_json(runtime_dependencies_path, runtime_dependencies_start)
    os.chmod(runtime_dependencies_path, 0o444)
    runtime_dependencies_identity = file_identity(
        runtime_dependencies_path
    )
    require(
        execution_inputs_start
        == {
            "platform": inputs_start["platform"],
            "binary": inputs_start["binary"],
        },
        "sealed execution input snapshot differs from campaign start",
    )
    require(
        inputs_start["source"] == prebuild_source
        and inputs_start["source"]["git_dirty"] is False,
        "configure/build changed the attested source",
    )
    started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    schedule = build_schedule(config)
    position_balance = validate_position_balanced_square(config, schedule)
    schedule_path = output_dir / "schedule.json"
    atomic_json(
        schedule_path,
        {
            "schema_version": 2,
            "order_policy": config["order_policy"],
            "campaign_seed": config["campaign_seed"],
            "initial_rotation":
                int(config["campaign_seed"]) % len(EXPECTED_VARIANTS),
            "position_balance_validation": position_balance,
            "timed_and_warmup_tasks": schedule,
            "correctness_replay_tasks":
                build_correctness_schedule(config),
        },
    )
    schedule_identity = file_identity(schedule_path)

    pinned_records: dict[str, dict[str, Any]] = {}
    timed_records: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
    timed_metrics: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
    for workload in config["workloads"]:
        for seed in config["instance_seeds"]:
            cell = (str(workload["id"]), int(seed))
            timed_records[cell] = {
                str(item["id"]): [] for item in EXPECTED_VARIANTS
            }
            timed_metrics[cell] = {
                str(item["id"]): [] for item in EXPECTED_VARIANTS
            }

    for task in schedule:
        workload = _workload_by_id(config, str(task["workload_id"]))
        variant = _variant_by_id(config, str(task["variant_id"]))
        phase = str(task["phase"])
        record_role = TIMED
        path = _record_path(
            output_dir,
            phase=phase,
            workload_id=str(workload["id"]),
            seed=int(task["seed"]),
            variant_id=str(variant["id"]),
            round_index=int(task["round"]),
            position=int(task["position"]),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        process_wall_invocation = run_one(
            command_for(
                sealed_inputs.binary_exec_path,
                sealed_inputs.platform_read_path,
                config,
                workload,
                variant,
                seed=int(task["seed"]),
                role=record_role,
                output=path,
            ),
            path.name,
            sealed_inputs=sealed_inputs,
            environment=runtime_environment,
        )
        record, loaded_identity = load_single_record_with_identity(path)
        require(
            record.get("git_sha")
            == inputs_start["source"]["git_sha_short"],
            f"{path.name}: runner Git SHA differs from rebuilt source",
        )
        metrics = validate_record(
            record,
            config,
            workload,
            variant,
            seed=int(task["seed"]),
            role=record_role,
            context=path.relative_to(output_dir).as_posix(),
        )
        pin_validated_record_identity(
            output_dir,
            path,
            loaded_identity,
            pinned_records,
        )
        process_wall_evidence = persist_process_wall_evidence(
            output_dir,
            path,
            process_wall_invocation,
            phase=phase,
            role=record_role,
            workload_id=str(workload["id"]),
            seed=int(task["seed"]),
            variant_id=str(variant["id"]),
            round_index=int(task["round"]),
            position=int(task["position"]),
            child_record_identity=loaded_identity,
            pinned=pinned_records,
        )
        metrics["process_wall_ns"] = int(
            process_wall_evidence["process_wall_ns"]
        )
        validate_child_timing_within_process_wall(
            metrics,
            process_wall_evidence,
            context=path.relative_to(output_dir).as_posix(),
        )
        if phase == TIMED:
            cell = (str(workload["id"]), int(task["seed"]))
            timed_records[cell][str(variant["id"])].append(record)
            timed_metrics[cell][str(variant["id"])].append(metrics)

    correctness_records: dict[
        tuple[str, int], dict[str, dict[str, Any]]
    ] = {}
    correctness_metrics: dict[
        tuple[str, int], dict[str, dict[str, Any]]
    ] = {}
    for workload in config["workloads"]:
        for seed in config["instance_seeds"]:
            cell = (str(workload["id"]), int(seed))
            correctness_records[cell] = {}
            correctness_metrics[cell] = {}
            for variant in config["variants"]:
                path = _record_path(
                    output_dir,
                    phase=CORRECTNESS,
                    workload_id=str(workload["id"]),
                    seed=int(seed),
                    variant_id=str(variant["id"]),
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                process_wall_invocation = run_one(
                    command_for(
                        sealed_inputs.binary_exec_path,
                        sealed_inputs.platform_read_path,
                        config,
                        workload,
                        variant,
                        seed=int(seed),
                        role=CORRECTNESS,
                        output=path,
                    ),
                    path.name,
                    sealed_inputs=sealed_inputs,
                    environment=runtime_environment,
                )
                record, loaded_identity = load_single_record_with_identity(
                    path
                )
                require(
                    record.get("git_sha")
                    == inputs_start["source"]["git_sha_short"],
                    f"{path.name}: runner Git SHA differs from rebuilt source",
                )
                metrics = validate_record(
                    record,
                    config,
                    workload,
                    variant,
                    seed=int(seed),
                    role=CORRECTNESS,
                    context=path.relative_to(output_dir).as_posix(),
                )
                pin_validated_record_identity(
                    output_dir,
                    path,
                    loaded_identity,
                    pinned_records,
                )
                process_wall_evidence = persist_process_wall_evidence(
                    output_dir,
                    path,
                    process_wall_invocation,
                    phase=CORRECTNESS,
                    role=CORRECTNESS,
                    workload_id=str(workload["id"]),
                    seed=int(seed),
                    variant_id=str(variant["id"]),
                    round_index=None,
                    position=None,
                    child_record_identity=loaded_identity,
                    pinned=pinned_records,
                )
                metrics["process_wall_ns"] = int(
                    process_wall_evidence["process_wall_ns"]
                )
                validate_child_timing_within_process_wall(
                    metrics,
                    process_wall_evidence,
                    context=path.relative_to(output_dir).as_posix(),
                )
                correctness_records[cell][str(variant["id"])] = record
                correctness_metrics[cell][str(variant["id"])] = metrics

    cells: list[dict[str, Any]] = []
    shadow_attempts = 0
    shadow_admissions = 0
    commit_deletions = 0
    for workload in config["workloads"]:
        for seed in config["instance_seeds"]:
            cell = (str(workload["id"]), int(seed))
            first_timed = {
                variant_id: records[0]
                for variant_id, records in timed_records[cell].items()
            }
            validate_same_cell_identity(
                first_timed,
                context=f"{cell[0]}/seed-{cell[1]}/timed",
            )
            validate_same_cell_identity(
                correctness_records[cell],
                context=f"{cell[0]}/seed-{cell[1]}/correctness",
            )
            for variant in EXPECTED_VARIANTS:
                variant_id = str(variant["id"])
                require(
                    len(timed_records[cell][variant_id])
                    == config["measured_rounds"],
                    f"{cell}/{variant_id}: timed sample count differs",
                )
                for index, timed in enumerate(
                    timed_records[cell][variant_id]
                ):
                    validate_timed_correctness_join(
                        timed,
                        correctness_records[cell][variant_id],
                        context=(
                            f"{cell[0]}/seed-{cell[1]}/{variant_id}/"
                            f"round-{index:02d}"
                        ),
                    )
            cell_summary = summarize_cell(
                timed_records[cell],
                timed_metrics[cell],
                correctness_metrics[cell],
            )
            for variant_id, summary in cell_summary.items():
                mechanism = summary["mechanism_counters_per_run"]
                if variant_id.startswith("a3_"):
                    shadow_attempts += int(
                        mechanism["shadow_projection_attempts"]
                    )
                    shadow_admissions += int(
                        mechanism["shadow_admissions"]
                    )
                elif variant_id.startswith("a4_"):
                    commit_deletions += int(
                        mechanism[
                            "actual_approximately_deleted_blocks"
                        ]
                    )
            cells.append(
                {
                    "workload_id": cell[0],
                    "seed": cell[1],
                    "logical_blocks": 1
                    << (
                        int(workload["qubits"])
                        - int(config["block_bits"])
                    ),
                    "a3_a4_shared_prefix":
                        summarize_a3_a4_shared_prefix(
                            correctness_metrics[cell]
                        ),
                    "a2_a3_exact_state_digest_equality":
                        validate_a2_a3_exact_state_digest_equality(
                            correctness_metrics[cell]
                        ),
                    "intrinsic_reference_exact_density":
                        validate_reference_exact_density_equality(
                            correctness_metrics[cell]
                        ),
                    "variants": cell_summary,
                }
            )
    validate_exercise_totals(
        config,
        shadow_attempts=shadow_attempts,
        shadow_admissions=shadow_admissions,
        commit_deletions=commit_deletions,
    )

    inputs_end = campaign_input_snapshot(
        config_path=config_path,
        platform=platform,
        binary=binary,
        source_platform=source_platform,
        rebuilt_binary=rebuilt_binary,
    )
    same_binary = validate_campaign_input_stability(
        inputs_start, inputs_end
    )
    sealed_inputs_end = sealed_inputs.validate()
    require(
        sealed_inputs_start == sealed_inputs_end,
        "sealed descriptor identity changed during the campaign",
    )
    runtime_dependencies_end = runtime_dependency_attestation(
        sealed_inputs, source_policy=config["source_policy"]
    )
    require(
        runtime_dependencies_start == runtime_dependencies_end,
        "ELF dependency resolution or a resolved object changed during "
        "the campaign",
    )
    require(
        file_identity(runtime_dependencies_path)
        == runtime_dependencies_identity,
        "persisted runtime dependency evidence changed during campaign",
    )
    require(
        file_identity(schedule_path) == schedule_identity,
        "schedule changed after it was written and pinned",
    )
    build_attestation_stable = validate_build_attestation_stability(
        build_attestation
    )
    materialized_build_evidence_stable = (
        validate_materialized_build_evidence(
            output_dir, build_evidence
        )
    )
    result = {
        "schema_version": 2,
        "experiment": config["experiment"],
        "status": "PASS",
        "claim_scope": config["claim_scope"],
        "evidence_level": "exploratory",
        "paper_promotion_eligible": False,
        "primary_timing_metric":
            "elapsed_ns_including_transformation_preprocessing",
        "timing_charge_rule":
            "charged_execution_ns_equals_raw_execution_ns_plus_"
            "transformation_preprocessing_ns",
        "process_wall_scope": PROCESS_WALL_SCOPE,
        "timed_correctness_replay_contract": {
            "semantic_state_evolution_policy_digest_equal": True,
            "observer_evidence_policy_digest_must_differ": True,
            "correctness_replay_has_identical_synchronization_or_timing":
                False,
            "correctness_replay_is_outside_primary_timing_samples": True,
            "timed_accuracy_linkage": (
                "deterministic_policy_replay_and_observer_neutral_"
                "counter_join_not_direct_timed_trajectory_state_or_"
                "selection_commitment"
            ),
            "timed_trajectory_accuracy_directly_proven": False,
        },
        "same_binary": same_binary,
        "same_ldd_reported_elf_dependency_resolution": True,
        "complete_runtime_image_attested": False,
        "runtime_dependency_attestation_limitation":
            runtime_dependencies_start["limitation"],
        "input_attestation": {
            "git_clean_before_build": True,
            "configure_and_rebuild_before_start_snapshot": True,
            "start_end_source_config_platform_binary_equal": True,
            "sealed_binary_and_platform_rehashed_before_each_invocation":
                True,
            "binary_and_platform_opened_once_with_nofollow_and_passed_by_fd":
                True,
            "sealed_descriptor_start_end_equal": True,
            "sealed_descriptors": sealed_inputs_start,
            "schedule_pinned_after_write": schedule_identity,
            "build_cache_junit_and_attestation_stable":
                build_attestation_stable,
            "materialized_build_evidence": build_evidence,
            "materialized_build_evidence_stable":
                materialized_build_evidence_stable,
            "runtime_environment": _environment_attestation(
                runtime_environment
            ),
            "runtime_dependencies_start_end_equal": True,
            "runtime_dependencies": runtime_dependencies_start,
            "runtime_dependencies_evidence":
                portable_file_identity(
                    runtime_dependencies_path,
                    relative_to=output_dir,
                ),
            "embedded_source_fingerprints_required": True,
            "runner_git_sha_binding": "cmake_git_rev_parse_short_12_exact",
            "build": build_attestation,
            "start": inputs_start,
            "end": inputs_end,
        },
        "causal_claim_boundary": config["causal_claim_boundary"],
        "position_balance": {
            "policy": config["order_policy"],
            "campaign_seed": config["campaign_seed"],
            "initial_rotation":
                int(config["campaign_seed"]) % len(EXPECTED_VARIANTS),
            "launch_position_balanced": True,
            "first_order_carryover_balanced": False,
            "statistical_inference_allowed": False,
            "limitation": (
                "single_cyclic_square_balances_position_but_not_"
                "predecessor_cache_or_thermal_carryover"
            ),
            **position_balance,
        },
        "exercise_totals": {
            "shadow_projection_attempts": shadow_attempts,
            "shadow_admissions": shadow_admissions,
            "committed_approximately_deleted_blocks": commit_deletions,
        },
        "cells": cells,
    }
    pinned_attestation = verify_pinned_record_identities(
        output_dir, pinned_records
    )
    result["validated_raw_record_attestation"] = pinned_attestation
    manifest = {
        "schema_version": 2,
        "experiment": config["experiment"],
        "status": "complete",
        "started_utc": started,
        "completed_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source_config": str(arguments.config),
        "source_config_sha256": inputs_start["config"]["sha256"],
        "source_identity": inputs_start["source"],
        "input_attestation": {
            "build": build_attestation,
            "materialized_build_evidence": build_evidence,
            "runtime_environment": _environment_attestation(
                runtime_environment
            ),
            "runtime_dependencies": runtime_dependencies_start,
            "runtime_dependencies_start_end_equal": True,
            "start": inputs_start,
            "end": inputs_end,
            "start_end_equal": True,
        },
        "binary": str(binary),
        "rebuilt_binary": str(rebuilt_binary),
        "binary_sha256": inputs_start["binary"]["sha256"],
        "platform_profile": str(config["platform_profile"]),
        "attested_platform": str(platform),
        "platform_profile_sha256":
            inputs_start["platform"]["sha256"],
        "validated_raw_record_attestation": pinned_attestation,
        "schedule_identity": schedule_identity,
        "result": result,
    }
    require(
        all(
            record["git_sha"]
            == inputs_start["source"]["git_sha_short"]
            for cell in timed_records.values()
            for records in cell.values()
            for record in records
        ),
        "runner Git SHA differs from source HEAD",
    )
    verify_pinned_record_identities(output_dir, pinned_records)
    validate_materialized_build_evidence(
        output_dir, build_evidence
    )
    atomic_json(output_dir / "manifest.json", manifest)
    hashes = raw_hash_manifest(output_dir)
    validate_pins_against_raw_hash_manifest(
        pinned_attestation, hashes
    )
    atomic_json(output_dir / "raw-hash-manifest.json", hashes)
    verify_raw_hash_manifest(output_dir)
    verify_pinned_record_identities(output_dir, pinned_records)
    result["source_config_sha256"] = manifest["source_config_sha256"]
    result["binary_sha256"] = manifest["binary_sha256"]
    result["source_git_sha"] = inputs_start["source"]["git_sha"]
    result["source_git_sha_short"] = inputs_start["source"][
        "git_sha_short"
    ]
    result["source_tracked_worktree_sha256"] = inputs_start["source"][
        "tracked_worktree_sha256"
    ]
    result["raw_hash_aggregate_sha256"] = hashes["aggregate_sha256"]
    result["raw_hash_file_count"] = len(hashes["files"])
    verify_pinned_record_identities(output_dir, pinned_records)
    require(
        file_identity(schedule_path) == schedule_identity,
        "schedule changed before summary commit",
    )
    summary_integrity_path, summary_integrity = (
        write_summary_integrity_manifest(
            summary_path,
            output_dir,
            result,
            source_git_sha=inputs_start["source"]["git_sha"],
            raw_hash_aggregate_sha256=hashes["aggregate_sha256"],
        )
    )
    summary_identity = file_identity(summary_path)
    summary_integrity_identity = file_identity(
        summary_integrity_path
    )
    validate_summary_integrity_manifest(
        summary_integrity_path,
        expected_manifest=summary_integrity,
    )
    sealed_inputs.close()
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_dir": str(output_dir),
                "summary": str(summary_path),
                "summary_sha256": summary_identity["sha256"],
                "summary_integrity_manifest":
                    str(summary_integrity_path),
                "summary_integrity_manifest_sha256":
                    summary_integrity_identity["sha256"],
                "shadow_admissions": shadow_admissions,
                "committed_approximately_deleted_blocks":
                    commit_deletions,
                "raw_hash_aggregate_sha256":
                    hashes["aggregate_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        ValueError,
    ) as error:
        print(f"run_scheme_isolation: {error}", file=sys.stderr)
        raise SystemExit(1)
