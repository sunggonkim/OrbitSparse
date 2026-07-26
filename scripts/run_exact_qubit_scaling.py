#!/usr/bin/env python3
"""Run the sealed, exploratory Jetson exact-qubit scaling campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "jetson-exact-qubit-scaling-v2"
SCHEMA_VERSION = 2
TIMED_ROLES = frozenset({"warmup", "measured"})
ALL_ROLES = frozenset({*TIMED_ROLES, "correctness_replay"})
VARIANT_IDS = ("vendor_dense", "exact_sparse")
POLICY_FIELDS = (
    "certified_support",
    "internal_all_active_direct_commit",
    "gate_scratch_reuse",
    "deferred_monomial_epoch",
    "affine_phase_compiler",
    "block_phase_frame",
    "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path",
    "external_all_active_direct_commit",
    "external_diagonal_support_fast_path",
)
POLICY_RECORD_FIELDS = {
    "certified_support": "certified_support_fast_path",
    "internal_all_active_direct_commit":
        "internal_all_active_direct_commit",
    "gate_scratch_reuse": "gate_scratch_reuse",
    "deferred_monomial_epoch": "deferred_monomial_epoch",
    "affine_phase_compiler": "affine_phase_compiler",
    "block_phase_frame": "block_phase_frame",
    "active_id_orbit_planner": "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path":
        "sorted_inverse_publication_fast_path",
    "external_all_active_direct_commit":
        "external_all_active_direct_commit",
    "external_diagonal_support_fast_path":
        "external_diagonal_support_fast_path",
}
BUILD_JOIN_FIELDS = (
    "git_sha",
    "version",
    "build_flags",
    "compiled_cuda_architectures",
    "cuda_runtime_version",
    "cuda_driver_version",
    "gpu_name",
    "gpu_compute_capability",
    "cuquantum_version",
)
PLATFORM_JOIN_FIELDS = ("platform", "platform_digest")
CIRCUIT_JOIN_FIELDS = (
    "circuit_digest",
    "circuit_semantic_digest",
    "execution_circuit_digest",
    "execution_circuit_semantic_digest",
    "seed",
    "qubits",
)
COUNTER_FIELDS = (
    "structural_zero_decisions",
    "structural_false_zero_events",
    "sparse_inverse_radix_sort_builds",
    "sparse_inverse_sorted_validation_builds",
    "external_all_active_direct_commits",
    "external_diagonal_support_fast_path_commits",
)
TRACE_EXACT_COUNTER_FIELDS = (
    "structural_zero_decisions",
    "structural_false_zero_events",
    "external_all_active_direct_commits",
    "external_diagonal_support_fast_path_commits",
)
INVERSE_COUNTER_FIELDS = (
    "sparse_inverse_radix_sort_builds",
    "sparse_inverse_sorted_validation_builds",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def value_digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha256_domain(digest: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(struct.pack("<Q", len(encoded)))
    digest.update(encoded)


def _sha256_uint64(digest: Any, value: int) -> None:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < (1 << 64),
        "execution-policy uint64 is out of range",
    )
    digest.update(struct.pack("<Q", value))


def _sha256_bool(digest: Any, value: bool) -> None:
    require(type(value) is bool, "execution-policy boolean is malformed")
    _sha256_uint64(digest, int(value))


def _sha256_double_bits(
    digest: Any, value: float, *, canonical_zero: bool
) -> None:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        "execution-policy floating-point value is malformed",
    )
    numeric = 0.0 if canonical_zero and float(value) == 0.0 else float(value)
    digest.update(struct.pack("<d", numeric))


def execution_policy_digest(
    config: dict[str, Any], variant: dict[str, Any]
) -> str:
    """Reproduce sparseq-run's complete CLI policy digest, byte for byte."""
    contract = config["execution_policy_digest_contract"]
    digest = hashlib.sha256()
    _sha256_domain(digest, contract["domain"])

    def domain(label: str, value: str) -> None:
        _sha256_domain(digest, label)
        _sha256_domain(digest, value)

    def boolean(label: str, value: bool) -> None:
        _sha256_domain(digest, label)
        _sha256_bool(digest, value)

    def uint64(label: str, value: int) -> None:
        _sha256_domain(digest, label)
        _sha256_uint64(digest, value)

    domain("backend", variant["backend"])
    domain("precision", config["precision"])
    uint64("block-bits", config["block_bits"])
    boolean(
        "trace-nonzero-amplitudes",
        contract["trace_nonzero_amplitudes"],
    )
    boolean("trace-orbit-activity", contract["trace_orbit_activity"])
    boolean("certified-support-fast-path", variant["certified_support"])
    boolean(
        "internal-all-active-direct-commit",
        variant["internal_all_active_direct_commit"],
    )
    boolean(
        "external-all-active-direct-commit",
        variant["external_all_active_direct_commit"],
    )
    boolean(
        "external-diagonal-support-fast-path",
        variant["external_diagonal_support_fast_path"],
    )
    boolean("gate-scratch-reuse", variant["gate_scratch_reuse"])
    boolean(
        "deferred-monomial-epoch",
        variant["deferred_monomial_epoch"],
    )
    boolean("affine-phase-compiler", variant["affine_phase_compiler"])
    boolean("block-phase-frame", variant["block_phase_frame"])
    boolean(
        "active-id-orbit-planner",
        variant["active_id_orbit_planner"],
    )
    boolean(
        "sorted-inverse-publication-fast-path",
        variant["sorted_inverse_publication_fast_path"],
    )
    boolean("zero-estimator-shadow", contract["zero_estimator_shadow"])
    uint64("max-deferred-monomial-actions",
           contract["max_deferred_actions"])
    domain("gate-schedule", variant["gate_schedule"])
    domain("wire-layout", variant["wire_layout"])
    domain("numerical-contract", config["numerical_contract"])
    domain("accuracy-contract", contract["accuracy_contract"])
    domain("approximation-policy", contract["approximation_policy"])
    _sha256_domain(digest, "minimum-retained-mass")
    _sha256_double_bits(
        digest,
        contract["minimum_retained_mass"],
        canonical_zero=True,
    )
    _sha256_domain(digest, "block-l2-threshold")
    _sha256_double_bits(
        digest,
        contract["block_l2_threshold"],
        canonical_zero=True,
    )
    uint64("approximation-interval", contract["approximation_interval"])
    boolean(
        "budgeted-signed-monomial-fast-path",
        contract["budgeted_signed_monomial_fast_path"],
    )
    boolean(
        "budgeted-support-only-fast-path",
        contract["budgeted_support_only_fast_path"],
    )
    domain(
        "budgeted-projection-mode",
        contract["budgeted_projection_mode"],
    )
    uint64(
        "minimum-avoided-block-gate-uses",
        contract["minimum_avoided_block_gate_uses"],
    )
    opportunities = contract["projection_opportunities"]
    uint64("projection-opportunity-count", len(opportunities))
    for opportunity in opportunities:
        _sha256_uint64(digest, opportunity["gate_index"])
        _sha256_uint64(
            digest, opportunity["epoch_end_gate_exclusive"]
        )
        _sha256_uint64(
            digest, opportunity["future_payload_gates_lower_bound"]
        )
        _sha256_domain(digest, opportunity["gate_semantic_digest"])
    return "sha256:" + digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path: Path, value: Any) -> None:
    _atomic_write(path, canonical_bytes(value) + b"\n")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    payload = b"".join(canonical_bytes(record) + b"\n" for record in records)
    _atomic_write(path, payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line:
            continue
        value = json.loads(line)
        require(
            isinstance(value, dict),
            f"{path}:{line_number}: expected a JSON object",
        )
        records.append(value)
    return records


def _exact_keys(value: dict[str, Any], expected: set[str], label: str) -> None:
    require(set(value) == expected, f"{label} keys differ from sealed schema")


def load_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    require(isinstance(config, dict), "scaling config must be an object")
    _exact_keys(
        config,
        {
            "schema_version",
            "experiment",
            "exploratory_only",
            "promotion_eligible",
            "platform_profile",
            "precision",
            "numerical_contract",
            "block_bits",
            "seed",
            "qubits",
            "warmup_pairs",
            "measured_pairs",
            "thermal_blocks",
            "correctness_replays_per_cell_variant",
            "verification_backend",
            "execution_policy_digest_contract",
            "correctness",
            "families",
            "variants",
            "evidence_policy",
        },
        "scaling config",
    )
    require(
        config.get("schema_version") == SCHEMA_VERSION,
        "unsupported scaling schema",
    )
    require(config.get("experiment") == EXPERIMENT, "wrong experiment")
    require(config.get("exploratory_only") is True,
            "exploratory_only must be true")
    require(config.get("promotion_eligible") is False,
            "promotion_eligible must be false")
    require(config.get("precision") == "fp64", "precision must be fp64")
    require(config.get("numerical_contract") == "strict",
            "numerical contract must be strict")
    require(config.get("block_bits") == 8, "block_bits must be 8")
    require(config.get("seed") == 41, "seed must be 41")
    require(config.get("qubits") == [18, 20, 22, 24, 26],
            "qubit scaling points differ")
    require(config.get("warmup_pairs") == 3, "warmup_pairs must be 3")
    require(config.get("measured_pairs") == 10,
            "measured_pairs must be 10")
    require(config.get("thermal_blocks") == [0],
            "exactly one thermal block is required")
    require(config.get("correctness_replays_per_cell_variant") == 1,
            "one correctness replay per cell/variant is required")
    require(config.get("verification_backend") == "dense_cuquantum",
            "verification backend must be dense_cuquantum")
    require(
        isinstance(config.get("platform_profile"), str)
        and bool(config["platform_profile"]),
        "platform_profile is missing",
    )

    execution_contract = config.get("execution_policy_digest_contract")
    expected_execution_contract = {
        "domain": "sparseq-execution-policy-v1",
        "algorithm": "sha256",
        "scope": "complete_cli_backend_execution_policy_v1",
        "trace_nonzero_amplitudes": False,
        "trace_orbit_activity": False,
        "zero_estimator_shadow": False,
        "max_deferred_actions": 1024,
        "accuracy_contract": "exact",
        "approximation_policy": "retained-mass",
        "minimum_retained_mass": 1.0,
        "block_l2_threshold": 0.0,
        "approximation_interval": 1,
        "budgeted_signed_monomial_fast_path": True,
        "budgeted_support_only_fast_path": True,
        "budgeted_projection_mode": "legacy_fixed_retain",
        "minimum_avoided_block_gate_uses": 0,
        "projection_opportunities": [],
    }
    require(
        isinstance(execution_contract, dict)
        and canonical_bytes(execution_contract)
        == canonical_bytes(expected_execution_contract),
        "execution policy digest contract differs from sealed CLI v1 policy",
    )

    correctness = config.get("correctness")
    require(isinstance(correctness, dict), "correctness contract is missing")
    _exact_keys(
        correctness,
        {
            "relative_l2_max",
            "fidelity_min",
            "false_zero_events_max",
            "require_final_state_evidence",
        },
        "correctness",
    )
    require(correctness["relative_l2_max"] == 1.0e-12,
            "FP64 relative-L2 limit differs")
    require(correctness["fidelity_min"] == 0.99999999999,
            "FP64 fidelity limit differs")
    require(correctness["false_zero_events_max"] == 0,
            "false-zero limit must be zero")
    require(correctness["require_final_state_evidence"] is True,
            "final-state evidence must be required")

    families = config.get("families")
    require(isinstance(families, list), "families must be a list")
    expected_families = {
        "affine_reversible": ("affine-reversible", 256, 0, 0),
        "fixed_hamming": ("fixed-hamming", 128, 0, 0),
        "heavy_tail_monomial": ("heavy-tail-monomial", 192, 14, 0),
    }
    require(len(families) == len(expected_families),
            "family count differs")
    require(
        all(isinstance(family, dict) for family in families),
        "every family must be an object",
    )
    require(
        [family.get("id") for family in families]
        == [
            "affine_reversible",
            "fixed_hamming",
            "heavy_tail_monomial",
        ],
        "family order differs from sealed schedule",
    )
    seen_families: set[str] = set()
    for family in families:
        require(isinstance(family, dict), "family must be an object")
        _exact_keys(
            family,
            {"id", "builtin", "depth", "active_qubits", "epochs"},
            "family",
        )
        identifier = family.get("id")
        require(
            isinstance(identifier, str)
            and identifier in expected_families
            and identifier not in seen_families,
            "family identity is invalid or duplicated",
        )
        seen_families.add(identifier)
        expected = expected_families[identifier]
        require(
            (
                family["builtin"],
                family["depth"],
                family["active_qubits"],
                family["epochs"],
            )
            == expected,
            f"family {identifier} parameters differ",
        )

    variants = config.get("variants")
    require(isinstance(variants, list) and len(variants) == 2,
            "two variants are required")
    by_variant: dict[str, dict[str, Any]] = {}
    expected_variant_keys = {
        "id",
        "backend",
        "wire_layout",
        "gate_schedule",
        *POLICY_FIELDS,
    }
    for variant in variants:
        require(isinstance(variant, dict), "variant must be an object")
        _exact_keys(variant, expected_variant_keys, "variant")
        identifier = variant.get("id")
        require(
            isinstance(identifier, str)
            and identifier in VARIANT_IDS
            and identifier not in by_variant,
            "variant identity is invalid or duplicated",
        )
        require(variant["wire_layout"] == "identity",
                "wire layout must be identity")
        require(variant["gate_schedule"] == "identity",
                "gate schedule must be identity")
        for field in POLICY_FIELDS:
            require(type(variant[field]) is bool,
                    f"{identifier}.{field} must be bool")
        by_variant[identifier] = variant
    require(by_variant["vendor_dense"]["backend"] == "dense_cuquantum",
            "vendor dense backend differs")
    require(by_variant["exact_sparse"]["backend"] == "block_sparse_cuda",
            "exact sparse backend differs")
    require(
        all(by_variant["exact_sparse"][field] is True
            for field in POLICY_FIELDS),
        "exact sparse production policy must be fully enabled",
    )
    require(
        all(by_variant["vendor_dense"][field] is False
            for field in POLICY_FIELDS),
        "dense sparse-only policy must be explicitly disabled",
    )

    policy = config.get("evidence_policy")
    require(isinstance(policy, dict) and policy,
            "evidence policy is missing")
    _exact_keys(
        policy,
        {
            "same_binary_required",
            "timed_export_forbidden",
            "timed_verification_forbidden",
            "timed_trace_forbidden",
            "correctness_replay_timer_external",
            "preserve_negative_results",
            "raw_inventory_hash_required",
            "execution_policy_digest_required",
            "single_seed_forces_exploratory_only",
            "unlocked_clocks_force_exploratory_only",
        },
        "evidence_policy",
    )
    require(all(type(value) is bool and value is True
                for value in policy.values()),
            "every evidence policy must be explicitly true")
    return config


def platform_path(config: dict[str, Any]) -> Path:
    candidate = Path(str(config["platform_profile"]))
    return (
        candidate if candidate.is_absolute() else REPOSITORY_ROOT / candidate
    ).resolve()


def build_schedule(config: dict[str, Any]) -> list[dict[str, Any]]:
    variants = [str(variant["id"]) for variant in config["variants"]]
    require(tuple(variants) == VARIANT_IDS,
            "variant order must be vendor_dense then exact_sparse")
    schedule: list[dict[str, Any]] = []
    schedule_index = 0
    for family in config["families"]:
        for qubits in config["qubits"]:
            cell_id = f"{family['id']}:q{qubits}"
            for role, pair_count in (
                ("warmup", config["warmup_pairs"]),
                ("measured", config["measured_pairs"]),
            ):
                for pair_index in range(pair_count):
                    order = (
                        variants if pair_index % 2 == 0
                        else list(reversed(variants))
                    )
                    pair_id = f"{cell_id}:{role}:pair{pair_index:02d}"
                    for pair_position, variant_id in enumerate(order):
                        task_id = f"{pair_id}:{variant_id}"
                        schedule.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "schedule_index": schedule_index,
                                "task_id": task_id,
                                "role": role,
                                "cell_id": cell_id,
                                "family": family["id"],
                                "builtin": family["builtin"],
                                "qubits": qubits,
                                "depth": family["depth"],
                                "active_qubits": family["active_qubits"],
                                "epochs": family["epochs"],
                                "variant": variant_id,
                                "pair_id": pair_id,
                                "pair_index": pair_index,
                                "pair_position": pair_position,
                                "thermal_block": 0,
                                "seed": config["seed"],
                            }
                        )
                        schedule_index += 1
            for variant_id in variants:
                task_id = f"{cell_id}:correctness_replay:{variant_id}"
                schedule.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "schedule_index": schedule_index,
                        "task_id": task_id,
                        "role": "correctness_replay",
                        "cell_id": cell_id,
                        "family": family["id"],
                        "builtin": family["builtin"],
                        "qubits": qubits,
                        "depth": family["depth"],
                        "active_qubits": family["active_qubits"],
                        "epochs": family["epochs"],
                        "variant": variant_id,
                        "pair_id": None,
                        "pair_index": None,
                        "pair_position": None,
                        "thermal_block": 0,
                        "seed": config["seed"],
                    }
                )
                schedule_index += 1
    require(len(schedule) == 420, "sealed schedule must contain 420 tasks")
    task_ids = [str(task["task_id"]) for task in schedule]
    require(len(set(task_ids)) == len(task_ids),
            "schedule task IDs are duplicated")
    return schedule


def command_for(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
    output: Path,
) -> list[str]:
    role = str(task["role"])
    require(role in ALL_ROLES, "task role is invalid")
    require(task.get("variant") == variant.get("id"),
            "task/variant identity differs")
    command = [
        str(runner),
        "--builtin",
        str(task["builtin"]),
        "--qubits",
        str(task["qubits"]),
        "--depth",
        str(task["depth"]),
        "--active-qubits",
        str(task["active_qubits"]),
        "--epochs",
        str(task["epochs"]),
        "--seed",
        str(task["seed"]),
        "--backend",
        str(variant["backend"]),
        "--precision",
        "fp64",
        "--block-bits",
        "8",
        "--wire-layout",
        "identity",
        "--gate-schedule",
        "identity",
        "--numerical-contract",
        "strict",
        "--accuracy-contract",
        "exact",
        "--platform",
        str(platform),
        "--no-trace-orbit-activity",
        "--no-trace-nonzero-amplitudes",
        "--no-zero-estimator-shadow",
        "--max-deferred-actions",
        "1024",
    ]
    flag_options = (
        ("certified_support", "--certified-support",
         "--no-certified-support"),
        (
            "internal_all_active_direct_commit",
            "--internal-all-active-direct-commit",
            "--no-internal-all-active-direct-commit",
        ),
        (
            "gate_scratch_reuse",
            "--gate-scratch-reuse",
            "--no-gate-scratch-reuse",
        ),
        ("deferred_monomial_epoch", "--deferred-monomial-epoch",
         "--no-deferred-monomial-epoch"),
        ("affine_phase_compiler", "--affine-phase-compiler",
         "--no-affine-phase-compiler"),
        ("block_phase_frame", "--block-phase-frame",
         "--no-block-phase-frame"),
        ("active_id_orbit_planner", "--active-id-orbit-planner",
         "--no-active-id-orbit-planner"),
        (
            "sorted_inverse_publication_fast_path",
            "--sorted-inverse-publication-fast-path",
            "--no-sorted-inverse-publication-fast-path",
        ),
        (
            "external_all_active_direct_commit",
            "--external-all-active-direct-commit",
            "--no-external-all-active-direct-commit",
        ),
        (
            "external_diagonal_support_fast_path",
            "--external-diagonal-support-fast-path",
            "--no-external-diagonal-support-fast-path",
        ),
    )
    for key, enabled, disabled in flag_options:
        command.append(enabled if variant[key] else disabled)
    if role in TIMED_ROLES:
        command.extend(
            [
                "--no-verify-each-gate",
                "--no-verify-final-state",
                "--no-final-state-evidence",
            ]
        )
    else:
        command.extend(
            [
                "--no-verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                "dense_cuquantum",
                "--final-state-evidence",
            ]
        )
    command.extend(["--output", str(output)])
    return command


def _nonnegative_integer(record: dict[str, Any], field: str, role: str) -> int:
    value = record.get(field)
    require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{role}: {field} must be a non-negative integer",
    )
    return value


def _positive_number(record: dict[str, Any], field: str, role: str) -> float:
    value = record.get(field)
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0,
        f"{role}: {field} must be positive and finite",
    )
    return float(value)


def _nonnegative_number(
    record: dict[str, Any], field: str, role: str
) -> float:
    value = record.get(field)
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0,
        f"{role}: {field} must be non-negative and finite",
    )
    return float(value)


def _join_digest(
    record: dict[str, Any], fields: tuple[str, ...], label: str
) -> str:
    values: dict[str, Any] = {}
    for field in fields:
        require(field in record and record[field] is not None,
                f"{label}: missing join field {field}")
        values[field] = record[field]
    return value_digest(values)


def extract_metrics(
    record: dict[str, Any], task: dict[str, Any]
) -> dict[str, Any]:
    role = str(task["role"])
    traces = record.get("gate_traces")
    require(isinstance(traces, list) and traces,
            f"{role}: gate traces are missing")
    logical_blocks = 1 << (int(task["qubits"]) - 8)
    candidate_blocks_total = 0
    peak_active_blocks = 0
    trace_counter_totals = {field: 0 for field in COUNTER_FIELDS}
    for gate_index, trace in enumerate(traces):
        require(isinstance(trace, dict),
                f"{role}: gate trace is not an object")
        require(trace.get("gate_index") == gate_index,
                f"{role}: gate trace order differs")
        active_blocks = _nonnegative_integer(
            trace, "active_blocks", f"{role} trace {gate_index}"
        )
        require(active_blocks <= logical_blocks,
                f"{role}: active blocks exceed logical universe")
        candidate_blocks_total += _nonnegative_integer(
            trace, "candidate_blocks", f"{role} trace {gate_index}"
        )
        peak_active_blocks = max(peak_active_blocks, active_blocks)
        trace_counters = {
            field: _nonnegative_integer(
                trace, field, f"{role} trace {gate_index}"
            )
            for field in trace_counter_totals
        }
        require(
            trace_counters["external_all_active_direct_commits"] <= 1
            and trace_counters[
                "external_diagonal_support_fast_path_commits"
            ] <= 1
            and (
                trace_counters["external_all_active_direct_commits"]
                + trace_counters[
                    "external_diagonal_support_fast_path_commits"
                ]
            ) <= 1,
            f"{role}: mutually exclusive external fast paths overlap at "
            f"gate {gate_index}",
        )
        for field, count in trace_counters.items():
            trace_counter_totals[field] += count
    final_trace = traces[-1]
    final_active_blocks = _nonnegative_integer(
        final_trace, "active_blocks", role
    )
    persistent_bytes = _nonnegative_integer(
        final_trace, "allocated_bytes", role
    )
    peak_bytes = _nonnegative_integer(record, "peak_allocated_bytes", role)
    require(peak_bytes >= persistent_bytes,
            f"{role}: peak memory is below persistent memory")
    root_counter_totals = {
        field: _nonnegative_integer(record, field, role)
        for field in COUNTER_FIELDS
    }
    for field in TRACE_EXACT_COUNTER_FIELDS:
        require(
            root_counter_totals[field] == trace_counter_totals[field],
            f"{role}: aggregate {field} differs from gate traces",
        )
    for field in INVERSE_COUNTER_FIELDS:
        require(
            root_counter_totals[field] >= trace_counter_totals[field],
            f"{role}: root {field} is below its gate-trace total",
        )
    finalization_actions = _nonnegative_integer(
        record, "finalization_actions", role
    )
    finalization_inverse_builds = sum(
        root_counter_totals[field] - trace_counter_totals[field]
        for field in INVERSE_COUNTER_FIELDS
    )
    require(
        0 <= finalization_inverse_builds <= finalization_actions,
        f"{role}: finalization inverse-build delta exceeds "
        "finalization actions",
    )
    require(
        root_counter_totals["external_all_active_direct_commits"]
        + root_counter_totals[
            "external_diagonal_support_fast_path_commits"
        ] <= len(traces),
        f"{role}: external fast-path commits exceed applied gates",
    )
    require(
        trace_counter_totals["structural_false_zero_events"] == 0,
        f"{role}: structural false zero observed",
    )
    return {
        "elapsed_ns": _positive_number(record, "elapsed_ns", role),
        "final_active_blocks": final_active_blocks,
        "peak_active_blocks": peak_active_blocks,
        "logical_blocks": logical_blocks,
        "final_block_density": final_active_blocks / logical_blocks,
        "peak_block_density": peak_active_blocks / logical_blocks,
        "candidate_blocks_total": candidate_blocks_total,
        "peak_allocated_bytes": peak_bytes,
        "persistent_allocated_bytes": persistent_bytes,
        "finalization_actions": finalization_actions,
        "finalization_sparse_inverse_builds":
            finalization_inverse_builds,
        **root_counter_totals,
    }


def validate_record(
    record: dict[str, Any],
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
) -> tuple[dict[str, str], dict[str, Any]]:
    role = str(task["role"])
    require(role in ALL_ROLES, "record task role is invalid")
    require(task.get("variant") == variant.get("id"),
            "record task/variant identity differs")
    require(record.get("status") == "PASS", f"{role}: status is not PASS")
    require(record.get("backend") == variant["backend"],
            f"{role}: backend differs")
    require(record.get("benchmark") == task["builtin"],
            f"{role}: builtin identity differs")
    require(record.get("precision") == "fp64",
            f"{role}: precision differs")
    require(record.get("qubits") == task["qubits"],
            f"{role}: qubits differ")
    require(record.get("block_bits") == 8,
            f"{role}: block_bits differs")
    require(record.get("seed") == 41, f"{role}: seed differs")
    require(record.get("requested_depth") == task["depth"],
            f"{role}: requested depth differs")
    require(
        record.get("requested_active_qubits") == task["active_qubits"],
        f"{role}: requested active-qubit count differs",
    )
    require(record.get("requested_epochs") == task["epochs"],
            f"{role}: requested epoch count differs")
    require(record.get("wire_layout") == "identity",
            f"{role}: wire layout differs")
    require(record.get("gate_schedule") == "identity",
            f"{role}: gate schedule differs")
    require(record.get("numerical_contract") == "strict",
            f"{role}: numerical contract differs")
    require(record.get("accuracy_contract_id") == "exact",
            f"{role}: accuracy contract differs")
    require(record.get("trace_orbit_activity") is False,
            f"{role}: orbit trace entered invocation")
    require(record.get("trace_nonzero_amplitudes") is False,
            f"{role}: amplitude trace entered invocation")
    require(record.get("zero_estimator_shadow") is False,
            f"{role}: zero estimator entered invocation")
    require(record.get("verified_each_gate") is False,
            f"{role}: per-gate verification entered invocation")
    for config_field, record_field in POLICY_RECORD_FIELDS.items():
        require(
            record.get(record_field) is variant[config_field],
            f"{role}: {config_field} policy differs",
        )
    execution_contract = config["execution_policy_digest_contract"]
    expected_execution_policy_digest = execution_policy_digest(
        config, variant
    )
    require(
        record.get("execution_policy_digest")
        == expected_execution_policy_digest,
        f"{role}: execution policy digest differs from sealed CLI policy",
    )
    require(
        record.get("execution_policy_digest_algorithm")
        == execution_contract["algorithm"],
        f"{role}: execution policy digest algorithm differs",
    )
    require(
        record.get("execution_policy_digest_scope")
        == execution_contract["scope"],
        f"{role}: execution policy digest scope differs",
    )
    require(_nonnegative_integer(
        record, "structural_false_zero_events", role
    ) == 0, f"{role}: false-zero count is nonzero")
    gates_applied = _nonnegative_integer(record, "gates_applied", role)
    traces = record.get("gate_traces")
    require(isinstance(traces, list) and len(traces) == gates_applied,
            f"{role}: gate trace cardinality differs")
    if not variant["external_diagonal_support_fast_path"]:
        require(
            _nonnegative_integer(
                record,
                "external_diagonal_support_fast_path_commits",
                role,
            ) == 0,
            f"{role}: disabled external diagonal fast path committed",
        )

    if role in TIMED_ROLES:
        require(record.get("verification_requested") is False,
                f"{role}: verification entered timed invocation")
        require(record.get("final_state_verification_requested") is False,
                f"{role}: final verification was requested")
        require(record.get("verified_final_state") is False,
                f"{role}: final verification entered timed invocation")
        require(record.get("verification_backend") is None,
                f"{role}: verification backend entered timed invocation")
        require(record.get("final_state_evidence_requested") is False,
                f"{role}: final export entered timed invocation")
        require(record.get("final_state_evidence_scope") == "not_requested",
                f"{role}: final evidence scope entered timed invocation")
        for field in (
            "final_state_digest",
            "final_state_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
            "final_state_finite",
            "final_state_amplitudes",
            "final_state_export_elapsed_ns",
            "final_state_digest_elapsed_ns",
            "final_state_layout_restore_elapsed_ns",
        ):
            require(record.get(field) is None,
                    f"{role}: {field} leaked into timed invocation")
        require(record.get("accuracy_validated") is False,
                f"{role}: timed invocation fabricated accuracy")
        require(record.get("accuracy_scope") == "not_computed",
                f"{role}: timed invocation fabricated accuracy scope")
        for field in ("relative_l2", "norm_drift", "fidelity"):
            require(record.get(field) is None,
                    f"{role}: timed {field} is not null")
    else:
        require(record.get("verification_requested") is True,
                "correctness replay did not request verification")
        require(record.get("final_state_verification_requested") is True,
                "correctness replay did not request final verification")
        require(record.get("verified_final_state") is True,
                "correctness replay did not verify final state")
        require(record.get("verification_backend") == "dense_cuquantum",
                "correctness replay verifier differs")
        require(
            record.get("accuracy_scope")
            == "final_state_dense_cuquantum_differential",
            "correctness replay accuracy scope differs",
        )
        require(record.get("accuracy_validated") is True,
                "correctness replay accuracy was not validated")
        require(record.get("final_state_evidence_requested") is True,
                "correctness replay omitted final-state evidence")
        require(
            record.get("final_state_evidence_scope")
            == "post_timer_backend_export_and_host_digest",
            "correctness replay evidence entered timed region",
        )
        require(record.get("final_state_finite") is True,
                "correctness replay state is non-finite")
        relative_l2 = record.get("relative_l2")
        fidelity = record.get("fidelity")
        norm_drift = record.get("norm_drift")
        norm_tolerance = record.get("norm_drift_tolerance")
        require(
            isinstance(relative_l2, (int, float))
            and not isinstance(relative_l2, bool)
            and 0.0 <= float(relative_l2)
            <= config["correctness"]["relative_l2_max"],
            "correctness replay relative-L2 exceeds FP64 contract",
        )
        require(
            isinstance(fidelity, (int, float))
            and not isinstance(fidelity, bool)
            and config["correctness"]["fidelity_min"]
            <= float(fidelity) <= 1.0 + 1.0e-12,
            "correctness replay fidelity exceeds FP64 contract",
        )
        require(
            isinstance(norm_drift, (int, float))
            and not isinstance(norm_drift, bool)
            and isinstance(norm_tolerance, (int, float))
            and not isinstance(norm_tolerance, bool)
            and 0.0 <= float(norm_drift) <= float(norm_tolerance),
            "correctness replay norm drift exceeds its bound",
        )
        require(
            record.get("final_state_amplitudes") == 1 << int(task["qubits"]),
            "correctness replay is not a full-state export",
        )
        exact_support = _nonnegative_integer(
            record, "exact_support_amplitudes", role
        )
        require(
            exact_support <= int(record["final_state_amplitudes"]),
            "correctness replay support exceeds the full state",
        )
        for field in (
            "final_state_export_elapsed_ns",
            "final_state_digest_elapsed_ns",
            "final_state_layout_restore_elapsed_ns",
        ):
            _nonnegative_number(record, field, role)
        for field in (
            "final_state_digest",
            "final_state_semantic_digest",
            "exact_support_digest",
            "circuit_semantic_digest",
        ):
            value = record.get(field)
            require(
                isinstance(value, str)
                and value.startswith("sha256:")
                and len(value) == 71,
                f"correctness replay {field} is malformed",
            )

    policy_values = {
        "backend": variant["backend"],
        "wire_layout": variant["wire_layout"],
        "gate_schedule": variant["gate_schedule"],
        **{field: variant[field] for field in POLICY_FIELDS},
        "precision": "fp64",
        "block_bits": 8,
        "numerical_contract": "strict",
        "accuracy_contract": "exact",
        "trace_orbit_activity": False,
        "trace_nonzero_amplitudes": False,
        "zero_estimator_shadow": False,
        "execution_policy_digest": expected_execution_policy_digest,
        "execution_policy_digest_algorithm":
            execution_contract["algorithm"],
        "execution_policy_digest_scope": execution_contract["scope"],
        "execution_policy_digest_contract": execution_contract,
    }
    joins = {
        "circuit_digest": _join_digest(
            record, CIRCUIT_JOIN_FIELDS, "circuit join"
        ),
        "policy_digest": value_digest(policy_values),
        "execution_policy_digest": expected_execution_policy_digest,
        "build_digest": _join_digest(
            record, BUILD_JOIN_FIELDS, "build join"
        ),
        "platform_digest": _join_digest(
            record, PLATFORM_JOIN_FIELDS, "platform join"
        ),
    }
    return joins, extract_metrics(record, task)


def make_envelope(
    record: dict[str, Any],
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
) -> dict[str, Any]:
    joins, metrics = validate_record(record, config, task, variant)
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "task_id": task["task_id"],
        "role": task["role"],
        "task": task,
        "record_sha256": value_digest(record),
        "joins": joins,
        "metrics": metrics,
        "record": record,
    }


def validate_envelope(
    envelope: dict[str, Any],
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
) -> None:
    require(envelope.get("schema_version") == SCHEMA_VERSION,
            "envelope schema differs")
    require(envelope.get("experiment") == EXPERIMENT,
            "envelope experiment differs")
    require(envelope.get("task_id") == task["task_id"],
            "envelope task ID differs")
    require(envelope.get("role") == task["role"],
            "envelope role differs")
    require(envelope.get("task") == task,
            "envelope schedule task was mutated")
    record = envelope.get("record")
    require(isinstance(record, dict), "envelope record is missing")
    require(envelope.get("record_sha256") == value_digest(record),
            "envelope record hash differs")
    expected = make_envelope(record, config, task, variant)
    require(envelope == expected,
            "envelope derived evidence differs from raw record")


def checkpoint_document(
    role: str,
    records: list[dict[str, Any]],
    *,
    config_sha256: str,
    schedule_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "role": role,
        "config_sha256": config_sha256,
        "schedule_sha256": schedule_sha256,
        "records": records,
    }


def load_checkpoint(
    path: Path,
    role: str,
    *,
    config: dict[str, Any],
    schedule_by_id: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    config_sha256: str,
    schedule_sha256: str,
) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    checkpoint = read_json(path)
    require(isinstance(checkpoint, dict), "checkpoint must be an object")
    require(checkpoint.get("schema_version") == SCHEMA_VERSION,
            "checkpoint schema differs")
    require(checkpoint.get("experiment") == EXPERIMENT,
            "checkpoint experiment differs")
    require(checkpoint.get("role") == role, "checkpoint role differs")
    require(checkpoint.get("config_sha256") == config_sha256,
            "checkpoint config hash differs")
    require(checkpoint.get("schedule_sha256") == schedule_sha256,
            "checkpoint schedule hash differs")
    records = checkpoint.get("records")
    require(isinstance(records, list), "checkpoint records must be a list")
    seen: set[str] = set()
    for envelope in records:
        require(isinstance(envelope, dict),
                "checkpoint envelope must be an object")
        task_id = envelope.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id not in seen
            and task_id in schedule_by_id,
            "checkpoint task is unknown, duplicated, or replayed",
        )
        task = schedule_by_id[task_id]
        require(task["role"] == role,
                "checkpoint contains a task from another role")
        validate_envelope(
            envelope, config, task, variants[str(task["variant"])]
        )
        seen.add(task_id)
    return records


def save_progress(
    checkpoint_path: Path,
    raw_path: Path,
    role: str,
    records: list[dict[str, Any]],
    *,
    config_sha256: str,
    schedule_sha256: str,
) -> None:
    write_json(
        checkpoint_path,
        checkpoint_document(
            role,
            records,
            config_sha256=config_sha256,
            schedule_sha256=schedule_sha256,
        ),
    )
    write_jsonl(raw_path, records)


def invoke(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(
        prefix="sparseq-exact-scaling-"
    ) as temporary:
        output = Path(temporary) / "result.jsonl"
        command = command_for(
            runner, platform, config, task, variant, output
        )
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"task {task['task_id']} failed ({completed.returncode}): "
                f"{completed.stderr[-4096:]}"
            )
        records = read_jsonl(output)
        if len(records) != 1:
            raise RuntimeError(
                f"task {task['task_id']} emitted {len(records)} records"
            )
        return make_envelope(records[0], config, task, variant)


def validate_campaign_joins(
    measured: list[dict[str, Any]],
    replays: list[dict[str, Any]],
    schedule: list[dict[str, Any]],
) -> None:
    measured_tasks = {
        str(task["task_id"]): task
        for task in schedule
        if task["role"] == "measured"
    }
    replay_tasks = {
        str(task["task_id"]): task
        for task in schedule
        if task["role"] == "correctness_replay"
    }
    require(
        {str(item["task_id"]) for item in measured}
        == set(measured_tasks),
        "measured checkpoint is incomplete",
    )
    require(
        {str(item["task_id"]) for item in replays} == set(replay_tasks),
        "correctness replay checkpoint is incomplete",
    )
    replay_by_cell_variant = {
        (
            str(item["task"]["cell_id"]),
            str(item["task"]["variant"]),
        ): item
        for item in replays
    }
    require(len(replay_by_cell_variant) == len(replays),
            "correctness replay cell/variant is duplicated")
    pairs: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for envelope in measured:
        task = envelope["task"]
        key = (str(task["cell_id"]), int(task["pair_index"]))
        pairs.setdefault(key, []).append(envelope)
        replay = replay_by_cell_variant[
            (str(task["cell_id"]), str(task["variant"]))
        ]
        for field in (
            "circuit_digest",
            "policy_digest",
            "execution_policy_digest",
            "build_digest",
            "platform_digest",
        ):
            require(
                envelope["joins"][field] == replay["joins"][field],
                f"timed/replay {field} differs",
            )
    require(len(pairs) == 150, "measured pair count differs")
    for pair in pairs.values():
        require(
            len(pair) == 2
            and {str(item["task"]["variant"]) for item in pair}
            == set(VARIANT_IDS),
            "measured dense/sparse pair is incomplete",
        )
        by_variant = {
            str(item["task"]["variant"]): item for item in pair
        }
        dense = by_variant["vendor_dense"]
        sparse = by_variant["exact_sparse"]
        for field in ("circuit_digest", "build_digest", "platform_digest"):
            require(
                dense["joins"][field] == sparse["joins"][field],
                f"paired dense/sparse {field} differs",
            )


def validate_progress_completeness(
    progress: dict[str, list[dict[str, Any]]],
    schedule: list[dict[str, Any]],
    roles: Iterable[str],
) -> None:
    for role in roles:
        require(role in ALL_ROLES, f"unknown completeness role: {role}")
        expected = {
            str(task["task_id"])
            for task in schedule
            if task["role"] == role
        }
        records = progress.get(role)
        require(
            isinstance(records, list),
            f"{role} progress is missing",
        )
        observed = [str(envelope.get("task_id")) for envelope in records]
        require(
            len(observed) == len(expected) and set(observed) == expected,
            f"{role} progress is incomplete or duplicated",
        )


def records_index(
    measured: list[dict[str, Any]],
    replays: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    replay_by_key = {
        (
            str(item["task"]["cell_id"]),
            str(item["task"]["variant"]),
        ): item
        for item in replays
    }
    result: list[dict[str, Any]] = []
    for envelope in measured:
        key = (
            str(envelope["task"]["cell_id"]),
            str(envelope["task"]["variant"]),
        )
        replay = replay_by_key[key]
        result.append(
            {
                "schema_version": SCHEMA_VERSION,
                "experiment": EXPERIMENT,
                "task_id": envelope["task_id"],
                "cell_id": key[0],
                "variant": key[1],
                "pair_index": envelope["task"]["pair_index"],
                "thermal_block": envelope["task"]["thermal_block"],
                "seed": envelope["task"]["seed"],
                "record_sha256": envelope["record_sha256"],
                "replay_task_id": replay["task_id"],
                "replay_record_sha256": replay["record_sha256"],
                "joins": envelope["joins"],
                "metrics": envelope["metrics"],
            }
        )
    return result


def build_raw_inventory(
    output_dir: Path, relative_paths: Iterable[str]
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for relative in sorted(relative_paths):
        path = Path(relative)
        require(
            not path.is_absolute()
            and ".." not in path.parts
            and relative not in seen,
            "raw inventory path is unsafe or duplicated",
        )
        seen.add(relative)
        absolute = output_dir / path
        require(absolute.is_file(), f"raw inventory file is missing: {relative}")
        entries.append(
            {
                "path": relative,
                "sha256": file_sha256(absolute),
                "bytes": absolute.stat().st_size,
                "records": (
                    len(read_jsonl(absolute))
                    if absolute.suffix == ".jsonl"
                    else None
                ),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "files": entries,
        "inventory_digest": value_digest(entries),
    }


def verify_raw_inventory(output_dir: Path, inventory: dict[str, Any]) -> None:
    require(inventory.get("schema_version") == SCHEMA_VERSION,
            "raw inventory schema differs")
    require(inventory.get("experiment") == EXPERIMENT,
            "raw inventory experiment differs")
    files = inventory.get("files")
    require(isinstance(files, list), "raw inventory files are missing")
    paths: set[str] = set()
    for entry in files:
        require(isinstance(entry, dict), "raw inventory entry is invalid")
        relative = entry.get("path")
        require(
            isinstance(relative, str)
            and relative not in paths
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts,
            "raw inventory contains an unsafe or duplicate path",
        )
        paths.add(relative)
        absolute = output_dir / relative
        require(absolute.is_file(),
                f"raw inventory file disappeared: {relative}")
        require(entry.get("sha256") == file_sha256(absolute),
                f"raw inventory hash mismatch: {relative}")
        require(entry.get("bytes") == absolute.stat().st_size,
                f"raw inventory size mismatch: {relative}")
        if entry.get("records") is not None:
            require(entry["records"] == len(read_jsonl(absolute)),
                    f"raw inventory record count mismatch: {relative}")
    require(inventory.get("inventory_digest") == value_digest(files),
            "raw inventory digest differs")


def verify_sealed_artifact(
    output_dir: Path,
    *,
    config_sha256: str | None = None,
    runner_sha256: str | None = None,
    platform_sha256: str | None = None,
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed manifest is missing")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), "manifest must be an object")
    require(manifest.get("schema_version") == SCHEMA_VERSION,
            "manifest schema differs")
    require(manifest.get("experiment") == EXPERIMENT,
            "manifest experiment differs")
    require(manifest.get("status") == "sealed",
            "campaign is not sealed")
    require(manifest.get("exploratory_only") is True,
            "sealed campaign lost exploratory qualification")
    require(manifest.get("promotion_eligible") is False,
            "sealed campaign became promotion eligible")
    require(
        manifest.get("execution_policy_digest_required") is True,
        "sealed campaign does not require execution policy digests",
    )
    require(
        manifest.get("execution_policy_digest_scope")
        == "complete_cli_backend_execution_policy_v1",
        "sealed execution policy digest scope differs",
    )
    if config_sha256 is not None:
        require(manifest.get("config_sha256") == config_sha256,
                "sealed config hash differs")
    if runner_sha256 is not None:
        require(manifest.get("runner_sha256") == runner_sha256,
                "sealed runner hash differs")
    if platform_sha256 is not None:
        require(manifest.get("platform_sha256") == platform_sha256,
                "sealed platform hash differs")
    for field, relative in (
        ("schedule_sha256", "schedule.jsonl"),
        ("provenance_sha256", "provenance.json"),
        ("records_sha256", "records.jsonl"),
        ("raw_inventory_sha256", "raw-inventory.json"),
    ):
        require(
            manifest.get(field) == file_sha256(output_dir / relative),
            f"sealed {field} differs",
        )
    inventory = read_json(output_dir / "raw-inventory.json")
    require(isinstance(inventory, dict), "raw inventory must be an object")
    verify_raw_inventory(output_dir, inventory)
    require(
        manifest.get("raw_inventory_digest")
        == inventory.get("inventory_digest"),
        "manifest/raw inventory digest differs",
    )
    provenance = read_json(output_dir / "provenance.json")
    require(isinstance(provenance, dict), "provenance must be an object")
    for field in (
        "config_sha256",
        "runner_sha256",
        "orchestrator_sha256",
        "platform_sha256",
        "schedule_sha256",
    ):
        require(
            manifest.get(field) == provenance.get(field),
            f"manifest/provenance {field} differs",
        )
    return manifest


def _write_dry_run(
    output_dir: Path,
    config_file: Path,
    config: dict[str, Any],
    schedule: list[dict[str, Any]],
) -> None:
    schedule_path = output_dir / "schedule.jsonl"
    write_jsonl(schedule_path, schedule)
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "mode": "dry_run",
        "created_at": utc_now(),
        "config_sha256": file_sha256(config_file),
        "schedule_sha256": file_sha256(schedule_path),
        "platform_profile": str(platform_path(config)),
        "clock_lock_asserted": os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1",
    }
    write_json(output_dir / "provenance.json", provenance)
    role_counts = {
        role: sum(task["role"] == role for task in schedule)
        for role in ALL_ROLES
    }
    write_json(
        output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": "dry_run",
            "exploratory_only": True,
            "promotion_eligible": False,
            "execution_policy_digest_required": True,
            "execution_policy_digest_scope":
                config["execution_policy_digest_contract"]["scope"],
            "qualification_reasons": [
                "single_seed",
                "single_thermal_block",
                "dry_run",
            ],
            "config_sha256": file_sha256(config_file),
            "schedule_sha256": file_sha256(schedule_path),
            "schedule_records": len(schedule),
            "role_counts": role_counts,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-exact-qubit-scaling.json"
        ),
    )
    parser.add_argument("--build-dir", type=Path,
                        default=Path("build-cuquantum"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--phase", choices=("all", "timed", "replay"), default="all"
    )
    args = parser.parse_args()

    config_file = args.config.resolve()
    config = load_config(config_file)
    schedule = build_schedule(config)
    runner = (args.build_dir.resolve() / "sparseq-run")
    platform = platform_path(config)
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and not args.resume:
        raise ValueError("refusing to overwrite output directory")
    if args.resume and args.dry_run:
        raise ValueError("--resume cannot be combined with --dry-run")
    if args.phase == "replay" and not args.resume:
        raise ValueError("replay phase requires --resume")
    output_dir.mkdir(parents=True, exist_ok=args.resume)

    if args.dry_run:
        _write_dry_run(
            output_dir, config_file, config, schedule
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "dry_run",
                    "schedule_records": len(schedule),
                    "output_dir": str(output_dir),
                }
            )
        )
        return 0

    require(platform.is_file(), "platform profile is missing")
    require(runner.is_file() and os.access(runner, os.X_OK),
            "sparseq-run is not executable")
    config_sha256 = file_sha256(config_file)
    runner_sha256 = file_sha256(runner)
    orchestrator_path = Path(__file__).resolve()
    orchestrator_sha256 = file_sha256(orchestrator_path)
    platform_sha256 = file_sha256(platform)
    schedule_path = output_dir / "schedule.jsonl"
    if args.resume:
        require(schedule_path.is_file(), "resume schedule is missing")
        require(read_jsonl(schedule_path) == schedule,
                "resume schedule differs from sealed config")
    else:
        write_jsonl(schedule_path, schedule)
    schedule_sha256 = file_sha256(schedule_path)

    manifest_path = output_dir / "manifest.json"
    if args.resume and manifest_path.is_file():
        manifest = verify_sealed_artifact(
            output_dir,
            config_sha256=config_sha256,
            runner_sha256=runner_sha256,
            platform_sha256=platform_sha256,
        )
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "sealed_resume",
                    "records": manifest["records"],
                    "output_dir": str(output_dir),
                }
            )
        )
        return 0

    provenance_path = output_dir / "provenance.json"
    if args.resume:
        require(provenance_path.is_file(), "resume provenance is missing")
        provenance = read_json(provenance_path)
        require(isinstance(provenance, dict), "provenance must be an object")
        for field, expected in (
            ("config_sha256", config_sha256),
            ("runner_sha256", runner_sha256),
            ("orchestrator_sha256", orchestrator_sha256),
            ("platform_sha256", platform_sha256),
            ("schedule_sha256", schedule_sha256),
        ):
            require(provenance.get(field) == expected,
                    f"resume provenance {field} differs")
    else:
        provenance = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "started_at": utc_now(),
            "hostname": socket.gethostname(),
            "python": sys.version,
            "config_path": str(config_file),
            "runner_path": str(runner),
            "orchestrator_path": str(orchestrator_path),
            "platform_path": str(platform),
            "config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "orchestrator_sha256": orchestrator_sha256,
            "platform_sha256": platform_sha256,
            "schedule_sha256": schedule_sha256,
            "clock_lock_asserted":
                os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1",
            "observed_environment":
                ["SPARSEQ_CLOCKS_VERIFIED"],
        }
        write_json(provenance_path, provenance)

    schedule_by_id = {
        str(task["task_id"]): task for task in schedule
    }
    variants = {
        str(variant["id"]): variant for variant in config["variants"]
    }
    checkpoint_dir = output_dir / "checkpoints"
    raw_dir = output_dir / "raw"
    progress_specs = {
        "warmup": (
            checkpoint_dir / "warmup-progress.json",
            raw_dir / "warmups.jsonl",
        ),
        "measured": (
            checkpoint_dir / "measured-progress.json",
            raw_dir / "measured.jsonl",
        ),
        "correctness_replay": (
            checkpoint_dir / "replay-progress.json",
            raw_dir / "replays.jsonl",
        ),
    }
    progress: dict[str, list[dict[str, Any]]] = {}
    for role, (checkpoint_path, _) in progress_specs.items():
        progress[role] = load_checkpoint(
            checkpoint_path,
            role,
            config=config,
            schedule_by_id=schedule_by_id,
            variants=variants,
            config_sha256=config_sha256,
            schedule_sha256=schedule_sha256,
        )
    if args.resume:
        # Checkpoints are the validated write-ahead authority. Re-materialize
        # raw JSONL so a crash between the two atomic replacements cannot
        # leave a stale or partial raw view.
        for role, (_, raw_path) in progress_specs.items():
            write_jsonl(raw_path, progress[role])

    if args.phase != "replay":
        for role in ("warmup", "measured"):
            checkpoint_path, raw_path = progress_specs[role]
            completed = {
                str(envelope["task_id"]) for envelope in progress[role]
            }
            for task in schedule:
                if task["role"] != role or task["task_id"] in completed:
                    continue
                envelope = invoke(
                    runner,
                    platform,
                    config,
                    task,
                    variants[str(task["variant"])],
                )
                progress[role].append(envelope)
                completed.add(str(task["task_id"]))
                save_progress(
                    checkpoint_path,
                    raw_path,
                    role,
                    progress[role],
                    config_sha256=config_sha256,
                    schedule_sha256=schedule_sha256,
                )
        validate_progress_completeness(
            progress, schedule, ("warmup", "measured")
        )
        if args.phase == "timed":
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "phase": "timed",
                        "warmups": len(progress["warmup"]),
                        "measured": len(progress["measured"]),
                        "output_dir": str(output_dir),
                    }
                )
            )
            return 0
    else:
        validate_progress_completeness(
            progress, schedule, ("warmup", "measured")
        )

    replay_checkpoint, replay_raw = progress_specs["correctness_replay"]
    completed_replays = {
        str(envelope["task_id"])
        for envelope in progress["correctness_replay"]
    }
    for task in schedule:
        if (
            task["role"] != "correctness_replay"
            or task["task_id"] in completed_replays
        ):
            continue
        envelope = invoke(
            runner,
            platform,
            config,
            task,
            variants[str(task["variant"])],
        )
        progress["correctness_replay"].append(envelope)
        completed_replays.add(str(task["task_id"]))
        save_progress(
            replay_checkpoint,
            replay_raw,
            "correctness_replay",
            progress["correctness_replay"],
            config_sha256=config_sha256,
            schedule_sha256=schedule_sha256,
        )

    validate_progress_completeness(progress, schedule, ALL_ROLES)
    validate_campaign_joins(
        progress["measured"],
        progress["correctness_replay"],
        schedule,
    )
    index = records_index(
        progress["measured"], progress["correctness_replay"]
    )
    records_path = output_dir / "records.jsonl"
    write_jsonl(records_path, index)
    raw_inventory_paths = (
        "schedule.jsonl",
        "provenance.json",
        "records.jsonl",
        "checkpoints/warmup-progress.json",
        "checkpoints/measured-progress.json",
        "checkpoints/replay-progress.json",
        "raw/warmups.jsonl",
        "raw/measured.jsonl",
        "raw/replays.jsonl",
    )
    inventory = build_raw_inventory(output_dir, raw_inventory_paths)
    inventory_path = output_dir / "raw-inventory.json"
    write_json(inventory_path, inventory)
    for label, path, expected in (
        ("config", config_file, config_sha256),
        ("runner binary", runner, runner_sha256),
        ("orchestrator", orchestrator_path, orchestrator_sha256),
        ("platform", platform, platform_sha256),
    ):
        require(
            file_sha256(path) == expected,
            f"{label} changed during campaign execution",
        )
    qualification_reasons = ["single_seed", "single_thermal_block"]
    if not bool(provenance["clock_lock_asserted"]):
        qualification_reasons.append("unlocked_clocks")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "status": "sealed",
        "sealed_at": utc_now(),
        "qualification": "exploratory_only",
        "exploratory_only": True,
        "promotion_eligible": False,
        "qualification_reasons": qualification_reasons,
        "negative_results_preserved": True,
        "config_sha256": config_sha256,
        "runner_sha256": runner_sha256,
        "orchestrator_sha256": orchestrator_sha256,
        "platform_sha256": platform_sha256,
        "schedule_sha256": schedule_sha256,
        "provenance_sha256": file_sha256(provenance_path),
        "records_sha256": file_sha256(records_path),
        "raw_inventory_sha256": file_sha256(inventory_path),
        "raw_inventory_digest": inventory["inventory_digest"],
        "schedule_records": len(schedule),
        "warmup_records": len(progress["warmup"]),
        "measured_records": len(progress["measured"]),
        "correctness_replay_records":
            len(progress["correctness_replay"]),
        "records": len(index),
        "seed_count": 1,
        "thermal_block_count": 1,
        "same_binary_required": True,
        "timed_export_forbidden": True,
        "timed_verification_forbidden": True,
        "timed_trace_forbidden": True,
        "execution_policy_digest_required": True,
        "execution_policy_digest_scope":
            config["execution_policy_digest_contract"]["scope"],
    }
    write_json(manifest_path, manifest)
    verify_sealed_artifact(
        output_dir,
        config_sha256=config_sha256,
        runner_sha256=runner_sha256,
        platform_sha256=platform_sha256,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "qualification": "exploratory_only",
                "promotion_eligible": False,
                "records": len(index),
                "output_dir": str(output_dir),
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
