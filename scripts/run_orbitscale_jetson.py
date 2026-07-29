#!/usr/bin/env python3
"""Run and seal the preregistered OrbitScale Jetson campaign.

This runner records local execution time and emulated semantic traffic. It
does not measure or claim network time, MPI scaling, or multi-node speedup.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import UTC, datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, BinaryIO, Iterable, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPOSITORY_ROOT / "configs/experiments/orbitscale-jetson.json"
)
EXPERIMENT = "orbitscale-jetson-v2"
SCHEMA_VERSION = 2
CONTROLLER_VERSION = "orbitscale-certified-owner-controller-v3"
EVIDENCE_SCHEMA_NAME = "sparseq.orbitscale.policy_epoch.v2"
MATRIX_RUN_ID_DOMAIN = "orbitscale-user-run-matrix-cell-v2"
MATRIX_CONFIG_ID_DOMAIN = "orbitscale-user-config-matrix-cell-v2"
POLICIES = (
    "dense_static_range_partition",
    "static_sparse_owner",
    "full_replica_sparse",
    "topology_blind_active_routing",
    "certified_orbit_ownership",
    "sparse_to_dense_fallback",
)
POLICY_BITS = {
    policy: 1 << index for index, policy in enumerate(POLICIES)
}
ALL_POLICY_BITS = (1 << len(POLICIES)) - 1
WORKLOADS = (
    "affine-reversible",
    "phase-heavy",
    "monomial-local-mixing-hybrid",
    "fixed-hamming",
    "controlled-mixing",
    "qft-seeded",
    "hadamard-prefix",
    "random",
    "qaoa-ring",
)
DEVELOPMENT_SEEDS = (11, 41, 73, 101, 149)
PRIMARY_SEEDS = (211, 223, 227, 229, 233)
PRIMARY_RANKS = (2, 4, 8)
PRIMARY_TOPOLOGIES = ("ring", "two_group_hierarchical")
PRIMARY_HORIZONS = (1, 4, 8)
CORRECTNESS_QUBITS = (8, 12)
CORRECTNESS_DEPTHS = (32, 96)
CORRECTNESS_PRECISIONS = ("fp64", "fp32")
CORRECTNESS_BLOCK_BITS = (4, 6)
CORRECTNESS_TOPOLOGIES = ("uniform",)
CORRECTNESS_HORIZONS = (1, 4)
SENSITIVITY_QUBITS = (20, 22)
SENSITIVITY_DEPTHS = (128, 512)
SENSITIVITY_SEEDS = (41, 101)
SENSITIVITY_PRECISIONS = ("fp32", "fp64")
SENSITIVITY_BLOCK_BITS = (8, 12)
SENSITIVITY_HORIZONS = (4, 8)
SUSTAINED_SPARSE_FAMILIES = (
    "affine-reversible",
    "phase-heavy",
    "monomial-local-mixing-hybrid",
)
FALLBACK_REQUIRED_FAMILIES = (
    "qft-seeded",
    "hadamard-prefix",
    "random",
    "qaoa-ring",
)
PREDECESSOR_EVIDENCE = {
    "experiment": "orbitscale-jetson-v1",
    "campaign": "20260727-evidence-primary-v4",
    "raw_manifest_digest":
        "sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572",
    "raw_inventory_digest":
        "sha256:024c6c4e34edfb5ae8c320b63857bb399481f1c24e3cc361ab2b1aed5b63f56e",
    "processed_manifest_digest":
        "sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808",
    "eligibility": "development_only_excluded_from_v2_aggregates",
}
ENVIRONMENT = {
    "LC_ALL": "C",
    "LANG": "C",
    "TZ": "UTC",
    "PYTHONHASHSEED": "0",
}
POLICY_COEFFICIENTS = {
    "uniform_remote_distance_cost": 1,
    "ring_hop_distance_cost": 1,
    "hierarchy_intra_group_distance_cost": 1,
    "hierarchy_inter_group_distance_cost": 4,
    "fallback_density_guard_enabled": True,
    "fallback_density_numerator": 1,
    "fallback_density_denominator": 2,
    "fallback_routed_byte_weight": 1,
    "fallback_message_weight": 1,
    "fallback_migration_byte_weight": 1,
    "fallback_rank_imbalance_weight": 1,
    "fallback_metadata_byte_weight": 1,
    "fallback_conversion_byte_weight": 1,
    "fallback_minimum_savings": 1,
    "metadata_bytes_per_block": 32,
    "metadata_bytes_per_orbit": 32,
    "controller_base_time_ns": 1,
    "controller_time_per_orbit_ns": 1,
    "controller_time_per_lookahead_orbit_ns": 1,
}
POLICY_DEFINITIONS = {
    "static_sparse_owner": {
        "mapping": "stable_fnv1a64_logical_block_mapping",
        "mapping_domain":
            "sparseq-static-sparse-logical-block-owner-v1",
    },
    "full_replica_sparse": {
        "replication_rule": "replicate_complete_active_support",
        "charged_payloads":
            "every present output block to rank_count_minus_one peers, "
            "plus initial present support once",
        "evidence_scope": "canonical_executor_traffic_upper_bound",
        "independent_replica_execution": "not_implemented",
        "zero_synchronization_replica_claim": "not_claimed",
    },
    "certified_orbit_ownership": {
        "implemented_action_model":
            "canonical_owner_selection_with_authoritative_migration",
        "open_action_candidates": [
            "explicit_keep",
            "route_without_migration",
            "explicit_co_locate",
            "short_lived_read_replica",
        ],
    },
}
GENERATOR_RULES = {
    "affine-reversible": "requested_depth_argument",
    "phase-heavy": "requested_depth_argument",
    "monomial-local-mixing-hybrid": "fixed_monomial_epoch_length",
    "fixed-hamming": "requested_depth_argument",
    "controlled-mixing": "requested_depth_argument",
    "qft-seeded": "fixed_seeded_qft_requested_depth_ignored",
    "hadamard-prefix": "requested_depth_argument",
    "random": "random_layers_requested_depth",
    "qaoa-ring": "qaoa_layers_ceil_requested_depth_over_5q",
}
FAULT_GATE = {
    "suites": [
        {
            "name": "certified_ownership",
            "ctest": "test_certified_ownership",
            "virtual_ranks": [2, 4, 8],
            "faults": [
                "delay",
                "duplicate",
                "reorder",
                "drop",
                "stale_generation",
                "stale_payload_version",
                "checksum_corruption",
                "migrate_during_transaction",
            ],
        },
        {
            "name": "virtual_rank_backend",
            "ctest": "test_virtual_rank_backend",
            "virtual_ranks": [2, 4, 8],
            "faults": [
                "delay_route",
                "delay_acknowledgement",
                "duplicate_route",
                "duplicate_execution",
                "duplicate_acknowledgement",
                "reorder_execute_before_prepare",
                "drop_route",
                "drop_acknowledgement",
                "stale_generation",
                "stale_owner_epoch",
                "stale_fencing_token",
                "wrong_payload_version",
                "checksum_corruption",
                "wrong_block_id",
                "target_allocation_failure",
                "migration_transfer_failure",
                "migration_during_transaction",
                "incomplete_directory",
                "support_directory_digest_mismatch",
                "partial_epoch_prepare",
                "false_zero_proposal",
            ],
        },
    ],
    "scope":
        "deterministic CTest fault-template coverage, not "
        "workload-by-seed campaign fault cells; excluded from no-fault "
        "semantic traffic ratios",
}


class CampaignError(RuntimeError):
    """A fail-closed campaign validation or execution error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CampaignError(message)


@dataclasses.dataclass(frozen=True)
class PolicyCoverageSummary:
    replay_count: int
    epoch_count: int
    row_count: int
    epoch_slots_visited: int


class PolicyCoverage:
    """Strict six-policy replay coverage with one bitmask per epoch."""

    def __init__(self) -> None:
        self._epoch_masks: dict[tuple[str, int], dict[int, int]] = {}
        self._row_count = 0

    def add(
        self,
        replay: tuple[str, int],
        epoch: int,
        policy: str,
        *,
        context: str,
    ) -> None:
        require(policy in POLICY_BITS, f"{context}: unknown policy row")
        bit = POLICY_BITS[policy]
        epoch_masks = self._epoch_masks.setdefault(replay, {})
        prior = epoch_masks.get(epoch, 0)
        require(
            prior & bit == 0,
            f"{context}: duplicate policy row",
        )
        epoch_masks[epoch] = prior | bit
        self._row_count += 1

    def validate(
        self,
        expected_replays: set[tuple[str, int]],
        *,
        context: str,
    ) -> PolicyCoverageSummary:
        require(
            set(self._epoch_masks) == expected_replays,
            f"{context}: replay cells differ",
        )
        canonical_epoch_count: int | None = None
        epoch_slots_visited = 0
        for replay in sorted(expected_replays):
            epoch_masks = self._epoch_masks[replay]
            epoch_count = len(epoch_masks)
            require(
                epoch_count > 0
                and set(epoch_masks) == set(range(epoch_count)),
                f"{context}: noncontiguous epochs in {replay}",
            )
            if canonical_epoch_count is None:
                canonical_epoch_count = epoch_count
            require(
                epoch_count == canonical_epoch_count,
                f"{context}: replay epoch sets differ",
            )
            for epoch in range(epoch_count):
                epoch_slots_visited += 1
                require(
                    epoch_masks[epoch] == ALL_POLICY_BITS,
                    f"{context}: six-policy epoch coverage differs "
                    f"in {replay}/{epoch}",
                )

        epoch_count = canonical_epoch_count or 0
        expected_rows = (
            len(expected_replays) * epoch_count * len(POLICIES)
        )
        require(
            self._row_count == expected_rows,
            f"{context}: policy row cardinality differs",
        )
        return PolicyCoverageSummary(
            replay_count=len(expected_replays),
            epoch_count=epoch_count,
            row_count=self._row_count,
            epoch_slots_visited=epoch_slots_visited,
        )


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_bytes(value)).hexdigest()


def bind_matrix_cell_identity(
    domain: str, base: str, topology: str, horizon: int
) -> str:
    value = 14695981039346656037

    def add_bytes(content: bytes) -> None:
        nonlocal value
        for byte in content:
            value ^= byte
            value = (value * 1099511628211) & ((1 << 64) - 1)

    def add_uint64(number: int) -> None:
        require(0 <= number < (1 << 64), "matrix identity integer overflow")
        add_bytes(number.to_bytes(8, "little"))

    def add_string(text: str) -> None:
        encoded = text.encode("utf-8")
        add_uint64(len(encoded))
        add_bytes(encoded)

    add_string(domain)
    add_string(base)
    add_string(topology)
    add_uint64(horizon)
    return f"fnv1a64-orbitscale-matrix-cell-v2:{value:016x}"


def coefficient_digest(
    policy_coefficients: Mapping[str, Any],
    horizon: int,
    topology: str,
) -> str:
    """Mirror orbitscale-run's matrix-bound ComputeCoefficientDigest."""
    topology_codes = {
        "uniform": 0,
        "ring": 1,
        "two_group_hierarchical": 2,
    }
    require(topology in topology_codes, f"unknown topology: {topology}")
    require(
        isinstance(horizon, int)
        and not isinstance(horizon, bool)
        and horizon > 0,
        "controller horizon must be positive",
    )
    value = 14695981039346656037

    def add_bytes(content: bytes) -> None:
        nonlocal value
        for byte in content:
            value ^= byte
            value = (value * 1099511628211) & ((1 << 64) - 1)

    def add_uint64(number: int) -> None:
        require(
            isinstance(number, int)
            and not isinstance(number, bool)
            and 0 <= number < (1 << 64),
            "coefficient digest integer is invalid",
        )
        add_bytes(number.to_bytes(8, "little"))

    def add_string(text: str) -> None:
        encoded = text.encode("utf-8")
        add_uint64(len(encoded))
        add_bytes(encoded)

    add_string("orbitscale-policy-coefficients-v2")
    add_uint64(horizon)
    add_uint64(topology_codes[topology])
    for field in (
        "uniform_remote_distance_cost",
        "ring_hop_distance_cost",
        "hierarchy_intra_group_distance_cost",
        "hierarchy_inter_group_distance_cost",
        "fallback_density_guard_enabled",
        "fallback_density_numerator",
        "fallback_density_denominator",
        "fallback_routed_byte_weight",
        "fallback_message_weight",
        "fallback_migration_byte_weight",
        "fallback_rank_imbalance_weight",
        "fallback_metadata_byte_weight",
        "fallback_conversion_byte_weight",
        "fallback_minimum_savings",
        "metadata_bytes_per_block",
        "metadata_bytes_per_orbit",
        "controller_base_time_ns",
        "controller_time_per_orbit_ns",
        "controller_time_per_lookahead_orbit_ns",
    ):
        coefficient = policy_coefficients[field]
        add_uint64(
            int(coefficient)
            if isinstance(coefficient, bool)
            else coefficient
        )
    return f"fnv1a64-orbitscale-policy-coefficients-v2:{value:016x}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _reject_constant(value: str) -> None:
    raise CampaignError(f"non-finite JSON constant is forbidden: {value}")


def _object_without_duplicates(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CampaignError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(
                stream,
                object_pairs_hook=_object_without_duplicates,
                parse_constant=_reject_constant,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CampaignError(f"cannot read JSON {path}: {error}") from error


def atomic_bytes(path: Path, content: bytes, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise CampaignError(f"refusing to overwrite evidence file: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path: Path, value: Any, *, replace: bool = False) -> None:
    atomic_bytes(path, canonical_bytes(value), replace=replace)


def write_once_or_verify(path: Path, content: bytes, *, resume: bool) -> None:
    if path.exists():
        require(resume, f"evidence file already exists: {path}")
        require(
            path.read_bytes() == content,
            f"resume identity differs from existing evidence: {path}",
        )
        return
    atomic_bytes(path, content)


def _string_list(value: Any, label: str) -> list[str]:
    require(isinstance(value, list) and value, f"{label} must be a list")
    result: list[str] = []
    for item in value:
        require(
            isinstance(item, str) and item,
            f"{label} contains an invalid string",
        )
        result.append(item)
    require(len(result) == len(set(result)), f"{label} contains duplicates")
    return result


def _integer_list(value: Any, label: str) -> list[int]:
    require(isinstance(value, list) and value, f"{label} must be a list")
    result: list[int] = []
    for item in value:
        require(
            isinstance(item, int)
            and not isinstance(item, bool)
            and item >= 0,
            f"{label} contains an invalid integer",
        )
        result.append(item)
    require(len(result) == len(set(result)), f"{label} contains duplicates")
    return result


def _positive_integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value > 0,
        f"{label} must be a positive integer",
    )
    return value


def validate_config(config: Mapping[str, Any]) -> None:
    require(
        config.get("schema_version") == SCHEMA_VERSION
        and config.get("experiment") == EXPERIMENT,
        "campaign schema or experiment identity differs",
    )
    require(
        config.get("predecessor_evidence") == PREDECESSOR_EVIDENCE,
        "sealed v4 predecessor exclusion contract differs",
    )
    runner = config.get("runner")
    require(isinstance(runner, dict), "runner config is missing")
    require(
        runner.get("binary_name") == "orbitscale-run",
        "runner must use orbitscale-run",
    )
    require(
        runner.get("controller_version") == CONTROLLER_VERSION,
        "controller version differs from the preregistered semantic repair",
    )
    require(
        runner.get("network_time_scope") == "not_measured",
        "Jetson campaign must not claim network time",
    )
    require(
        runner.get("traffic_scope")
        == "emulated_semantic_state_bytes_and_messages",
        "traffic scope differs from the preregistration",
    )
    require(
        runner.get("policy_coefficients") == POLICY_COEFFICIENTS,
        "policy coefficient vector differs from the preregistration",
    )
    require(
        runner.get("policy_definitions") == POLICY_DEFINITIONS,
        "policy baseline/action definitions differ from the preregistration",
    )
    require(
        runner.get("environment") == ENVIRONMENT,
        "locale/timezone/hash environment is not sealed",
    )
    _positive_integer(
        runner.get("subprocess_timeout_seconds"),
        "subprocess timeout",
    )
    _positive_integer(runner.get("ctest_timeout_seconds"), "CTest timeout")
    gzip_threshold = runner.get("gzip_threshold_bytes")
    require(
        isinstance(gzip_threshold, int)
        and not isinstance(gzip_threshold, bool)
        and gzip_threshold >= 0,
        "gzip threshold is invalid",
    )
    ctest_names = _string_list(runner.get("ctest_names"), "CTest names")
    required_ctests = {
        "test_gate_semantic_exactness",
        "test_virtual_rank_backend",
        "test_orbit_policy",
        "test_orbit_evidence",
    }
    require(
        required_ctests.issubset(ctest_names),
        "focused correctness/fault CTest gate is incomplete",
    )
    require(
        runner.get("fault_gate") == FAULT_GATE
        and all(
            suite["ctest"] in ctest_names for suite in FAULT_GATE["suites"]
        ),
        "2/4/8 deterministic fault gate differs",
    )
    calibration = runner.get("local_calibration")
    require(isinstance(calibration, dict), "local calibration config is missing")
    require(
        calibration.get("cuda_gate_binary") == "cuda_gate_bench"
        and calibration.get("conversion_binary")
        == "cuda_custatevec_conversion_bench",
        "local calibration binaries differ",
    )
    require(
        calibration.get("mechanism_binary")
        == "orbitscale_mechanism_bench",
        "mechanism calibration binary differs",
    )
    require(
        tuple(calibration.get("gate_cases", ()))
        == ("diagonal_external", "monomial_external", "mixing_internal")
        and calibration.get("conversion_densities") == [0.125, 0.5, 1.0],
        "local calibration matrix differs",
    )
    require(
        calibration.get("mechanism_cases")
        == [
            {
                "name": "ownership-directory",
                "workload": "affine-reversible",
                "depth": 6,
                "adaptive_controller": "default",
                "allow_no_fallback": True,
            },
            {
                "name": "adaptive-fallback",
                "workload": "hadamard-rich",
                "depth": 18,
                "adaptive_controller": "default",
                "allow_no_fallback": False,
            },
        ]
        and calibration.get("mechanism_minimum_warmups") == 5
        and calibration.get("mechanism_minimum_repetitions") == 10,
        "mechanism calibration matrix differs",
    )
    _string_list(
        calibration.get("required_separated_fields"),
        "local calibration separated fields",
    )

    workload_records = config.get("workloads")
    require(
        isinstance(workload_records, list)
        and len(workload_records) == len(WORKLOADS),
        "workload definitions are incomplete",
    )
    observed_workloads: list[str] = []
    for record in workload_records:
        require(isinstance(record, dict), "workload record is invalid")
        name = record.get("name")
        require(isinstance(name, str), "workload name is invalid")
        observed_workloads.append(name)
        require(
            record.get("role")
            in {
                "sustained_sparse",
                "conservation_structured",
                "bounded_support_transition",
                "sparse_to_dense",
                "adversarial_dense",
            },
            f"{name}: workload role is invalid",
        )
        _positive_integer(record.get("active_qubits"), f"{name} active qubits")
        _positive_integer(record.get("epochs"), f"{name} epochs")
        require(
            record.get("generator_rule") == GENERATOR_RULES.get(name),
            f"{name}: generator depth rule differs",
        )
        if name == "monomial-local-mixing-hybrid":
            require(
                record.get("generator_epoch_length") == 16,
                "monomial-local-mixing epoch length differs",
            )
        else:
            require(
                "generator_epoch_length" not in record,
                f"{name}: unexpected fixed generator epoch length",
            )
    require(
        tuple(observed_workloads) == WORKLOADS,
        "workload order/content differs from the preregistration",
    )

    profiles = config.get("profiles")
    require(
        isinstance(profiles, dict)
        and set(profiles)
        == {
            "smoke",
            "correctness-small",
            "evidence-primary",
            "sensitivity",
        },
        "required campaign profiles are missing",
    )
    for name, profile in profiles.items():
        require(isinstance(profile, dict), f"{name}: profile is invalid")
        qubits = _integer_list(profile.get("qubits"), f"{name} qubits")
        depths = _integer_list(profile.get("depths"), f"{name} depths")
        seeds = _integer_list(profile.get("seeds"), f"{name} seeds")
        precisions = _string_list(
            profile.get("precisions"), f"{name} precisions"
        )
        block_bits = _integer_list(
            profile.get("block_bits"), f"{name} block bits"
        )
        ranks = _integer_list(
            profile.get("virtual_ranks"), f"{name} virtual ranks"
        )
        topologies = _string_list(
            profile.get("topologies"), f"{name} topologies"
        )
        horizons = _integer_list(
            profile.get("controller_horizons"),
            f"{name} controller horizons",
        )
        workloads = _string_list(
            profile.get("workloads"), f"{name} workloads"
        )
        require(set(workloads).issubset(WORKLOADS), f"{name}: unknown workload")
        require(
            all(value > 0 for value in qubits + depths + horizons)
            and all(value in PRIMARY_RANKS for value in ranks)
            and all(value in {"fp32", "fp64"} for value in precisions),
            f"{name}: matrix axis is out of range",
        )
        require(
            all(bits <= qubit for bits in block_bits for qubit in qubits),
            f"{name}: block_bits exceeds a qubit geometry",
        )
        require(
            profile.get("timing_mode") in {"measured", "zero"},
            f"{name}: timing mode is invalid",
        )
        require(
            profile.get("semantic_repetitions") == 1,
            f"{name}: semantic trace must execute exactly once per task",
        )
        warmups = profile.get("timing_warmups")
        repetitions = profile.get("timing_measured_repetitions")
        require(
            isinstance(warmups, int)
            and not isinstance(warmups, bool)
            and warmups >= 0
            and isinstance(repetitions, int)
            and not isinstance(repetitions, bool)
            and repetitions > 0,
            f"{name}: timing repetition declaration is invalid",
        )

    correctness = profiles["correctness-small"]
    require(
        tuple(correctness["qubits"]) == CORRECTNESS_QUBITS
        and tuple(correctness["depths"]) == CORRECTNESS_DEPTHS
        and tuple(correctness["seeds"]) == DEVELOPMENT_SEEDS
        and tuple(correctness["precisions"]) == CORRECTNESS_PRECISIONS
        and tuple(correctness["block_bits"]) == CORRECTNESS_BLOCK_BITS
        and tuple(correctness["virtual_ranks"]) == PRIMARY_RANKS
        and tuple(correctness["topologies"]) == CORRECTNESS_TOPOLOGIES
        and tuple(correctness["controller_horizons"])
        == CORRECTNESS_HORIZONS
        and tuple(correctness["workloads"]) == WORKLOADS,
        "correctness-small differs from docs/experiment-matrix.md",
    )
    primary = profiles["evidence-primary"]
    require(
        primary.get("promotable") is True
        and tuple(primary["qubits"]) == (18,)
        and tuple(primary["depths"]) == (256,)
        and tuple(primary["seeds"]) == PRIMARY_SEEDS
        and tuple(primary["precisions"]) == ("fp64",)
        and tuple(primary["block_bits"]) == (8,)
        and tuple(primary["virtual_ranks"]) == PRIMARY_RANKS
        and tuple(primary["topologies"]) == PRIMARY_TOPOLOGIES
        and tuple(primary["controller_horizons"]) == PRIMARY_HORIZONS
        and tuple(primary["workloads"]) == WORKLOADS
        and primary.get("timing_mode") == "measured"
        and primary.get("timing_warmups") == 5
        and primary.get("timing_measured_repetitions") == 10,
        "evidence-primary differs from docs/experiment-matrix.md",
    )
    require(
        set(primary["seeds"]).isdisjoint(DEVELOPMENT_SEEDS)
        and set(primary["seeds"]).isdisjoint(SENSITIVITY_SEEDS),
        "evidence-primary seeds are not held out from development profiles",
    )
    require(
        all(
            definition.get("adaptive_controller") == "default"
            for definition in calibration["mechanism_cases"]
        ),
        "promotable calibration forbids forced fallback profiles",
    )
    sensitivity = profiles["sensitivity"]
    require(
        sensitivity.get("promotable") is False
        and tuple(sensitivity["qubits"]) == SENSITIVITY_QUBITS
        and tuple(sensitivity["depths"]) == SENSITIVITY_DEPTHS
        and tuple(sensitivity["seeds"]) == SENSITIVITY_SEEDS
        and tuple(sensitivity["precisions"]) == SENSITIVITY_PRECISIONS
        and tuple(sensitivity["block_bits"]) == SENSITIVITY_BLOCK_BITS
        and tuple(sensitivity["virtual_ranks"]) == PRIMARY_RANKS
        and tuple(sensitivity["topologies"]) == PRIMARY_TOPOLOGIES
        and tuple(sensitivity["controller_horizons"])
        == SENSITIVITY_HORIZONS
        and tuple(sensitivity["workloads"]) == WORKLOADS,
        "sensitivity differs from docs/experiment-matrix.md",
    )

    decision = config.get("decision_rule")
    require(isinstance(decision, dict), "decision rule is missing")
    require(
        decision.get("maximum_traffic_ratio") == 0.5
        and decision.get("minimum_passing_sustained_sparse_families") == 2
        and tuple(decision.get("sustained_sparse_families", ()))
        == SUSTAINED_SPARSE_FAMILIES
        and tuple(decision.get("fallback_required_families", ()))
        == FALLBACK_REQUIRED_FAMILIES
        and tuple(decision.get("required_policies", [])) == POLICIES,
        "mechanical decision thresholds/policies differ",
    )


def load_config(path: Path) -> dict[str, Any]:
    value = load_json(path)
    require(isinstance(value, dict), "campaign config must be an object")
    validate_config(value)
    return value


@dataclasses.dataclass(frozen=True)
class CampaignTask:
    workload: str
    role: str
    qubits: int
    depth: int
    generator_rule: str
    generator_depth_argument: int
    generator_layers: int | None
    generator_epoch_length: int | None
    generator_gate_count: int | None
    generator_gate_count_minimum: int | None
    generator_gate_count_maximum: int | None
    seed: int
    precision: str
    block_bits: int
    ranks: int
    active_qubits: int
    epochs: int
    topologies: tuple[str, ...]
    controller_horizons: tuple[int, ...]
    timing_mode: str
    task_id: str

    def identity(self) -> dict[str, Any]:
        value = dataclasses.asdict(self)
        value["topologies"] = list(self.topologies)
        value["controller_horizons"] = list(self.controller_horizons)
        return value


def workload_map(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {record["name"]: record for record in config["workloads"]}


def generator_geometry(
    workload: str,
    qubits: int,
    requested_depth: int,
    seed: int,
    *,
    active_qubits: int,
    epochs: int,
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    require(qubits > 0 and requested_depth > 0, "invalid generator geometry")
    rule = GENERATOR_RULES[workload]
    if workload == "qaoa-ring":
        divisor = 5 * qubits
        layers = max(1, (requested_depth + divisor - 1) // divisor)
        return {
            "generator_rule": rule,
            "generator_depth_argument": layers,
            "generator_layers": layers,
            "generator_epoch_length": None,
            "generator_gate_count": qubits + layers * 4 * qubits,
            "generator_gate_count_minimum":
                qubits + layers * 4 * qubits,
            "generator_gate_count_maximum":
                qubits + layers * 4 * qubits,
        }
    if workload == "qft-seeded":
        qft_gates = qubits * (qubits + 1) // 2 + qubits // 2
        prepared_ones = (seed & ((1 << qubits) - 1)).bit_count()
        return {
            "generator_rule": rule,
            "generator_depth_argument": requested_depth,
            "generator_layers": None,
            "generator_epoch_length": None,
            "generator_gate_count": qft_gates + prepared_ones,
            "generator_gate_count_minimum": qft_gates + prepared_ones,
            "generator_gate_count_maximum": qft_gates + prepared_ones,
        }
    if workload == "monomial-local-mixing-hybrid":
        epoch_length = definition["generator_epoch_length"]
        return {
            "generator_rule": rule,
            "generator_depth_argument": epoch_length,
            "generator_layers": None,
            "generator_epoch_length": epoch_length,
            "generator_gate_count":
                active_qubits + epochs * (epoch_length + 2),
            "generator_gate_count_minimum":
                active_qubits + epochs * (epoch_length + 2),
            "generator_gate_count_maximum":
                active_qubits + epochs * (epoch_length + 2),
        }
    if workload == "random":
        minimum = qubits * requested_depth
        maximum = minimum + requested_depth
        return {
            "generator_rule": rule,
            "generator_depth_argument": requested_depth,
            "generator_layers": requested_depth,
            "generator_epoch_length": None,
            "generator_gate_count": None,
            "generator_gate_count_minimum": minimum,
            "generator_gate_count_maximum": maximum,
        }
    return {
        "generator_rule": rule,
        "generator_depth_argument": requested_depth,
        "generator_layers": None,
        "generator_epoch_length": None,
        "generator_gate_count": None,
        "generator_gate_count_minimum": None,
        "generator_gate_count_maximum": None,
    }


def expand_schedule(
    config: Mapping[str, Any], profile_name: str
) -> list[CampaignTask]:
    profiles = config["profiles"]
    require(profile_name in profiles, f"unknown profile: {profile_name}")
    profile = profiles[profile_name]
    definitions = workload_map(config)
    tasks: list[CampaignTask] = []
    for workload in profile["workloads"]:
        definition = definitions[workload]
        for qubits in profile["qubits"]:
            for depth in profile["depths"]:
                for seed in profile["seeds"]:
                    for precision in profile["precisions"]:
                        for block_bits in profile["block_bits"]:
                            for ranks in profile["virtual_ranks"]:
                                task_active_qubits = min(
                                    qubits,
                                    definition["active_qubits"],
                                )
                                if (
                                    workload
                                    == "monomial-local-mixing-hybrid"
                                ):
                                    task_active_qubits = min(
                                        task_active_qubits,
                                        qubits - block_bits,
                                    )
                                generator = generator_geometry(
                                    workload,
                                    qubits,
                                    depth,
                                    seed,
                                    active_qubits=task_active_qubits,
                                    epochs=definition["epochs"],
                                    definition=definition,
                                )
                                identity = {
                                    "experiment": EXPERIMENT,
                                    "profile": profile_name,
                                    "workload": workload,
                                    "qubits": qubits,
                                    "depth": depth,
                                    "seed": seed,
                                    "precision": precision,
                                    "block_bits": block_bits,
                                    "ranks": ranks,
                                }
                                digest = hashlib.sha256(
                                    canonical_bytes(identity)
                                ).hexdigest()[:24]
                                tasks.append(
                                    CampaignTask(
                                        workload=workload,
                                        role=definition["role"],
                                        qubits=qubits,
                                        depth=depth,
                                        generator_rule=generator[
                                            "generator_rule"
                                        ],
                                        generator_depth_argument=generator[
                                            "generator_depth_argument"
                                        ],
                                        generator_layers=generator[
                                            "generator_layers"
                                        ],
                                        generator_epoch_length=generator[
                                            "generator_epoch_length"
                                        ],
                                        generator_gate_count=generator[
                                            "generator_gate_count"
                                        ],
                                        generator_gate_count_minimum=generator[
                                            "generator_gate_count_minimum"
                                        ],
                                        generator_gate_count_maximum=generator[
                                            "generator_gate_count_maximum"
                                        ],
                                        seed=seed,
                                        precision=precision,
                                        block_bits=block_bits,
                                        ranks=ranks,
                                        active_qubits=task_active_qubits,
                                        epochs=definition["epochs"],
                                        topologies=tuple(
                                            profile["topologies"]
                                        ),
                                        controller_horizons=tuple(
                                            profile[
                                                "controller_horizons"
                                            ]
                                        ),
                                        timing_mode=profile["timing_mode"],
                                        task_id=f"cell-{digest}",
                                    )
                                )
    require(
        len(tasks) == len({task.task_id for task in tasks}),
        "deterministic schedule contains duplicate task IDs",
    )
    return tasks


def _run_readonly(
    command: Sequence[str], *, cwd: Path, timeout: int
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.update(ENVIRONMENT)
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            env=environment,
            check=False,
            capture_output=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "command": list(command),
            "returncode": None,
            "stdout": "",
            "stderr": str(error),
        }
    return {
        "command": list(command),
        "returncode": result.returncode,
        "stdout": result.stdout.decode("utf-8", errors="replace"),
        "stderr": result.stderr.decode("utf-8", errors="replace"),
    }


def capture_source_identity(repository_root: Path) -> dict[str, Any]:
    commit_result = _run_readonly(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, timeout=30
    )
    status_result = _run_readonly(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=repository_root,
        timeout=30,
    )
    files_result = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        cwd=repository_root,
        check=False,
        capture_output=True,
        timeout=60,
        env={**os.environ, **ENVIRONMENT},
    )
    require(files_result.returncode == 0, "cannot inventory source tree")
    entries: list[dict[str, Any]] = []
    for encoded in sorted(filter(None, files_result.stdout.split(b"\0"))):
        relative = encoded.decode("utf-8", errors="surrogateescape")
        path = repository_root / relative
        if path.is_file() and not path.is_symlink():
            entries.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    identity = {
        "repository_root": str(repository_root.resolve()),
        "git_commit": commit_result["stdout"].strip()
        if commit_result["returncode"] == 0
        else "unavailable",
        "git_status_porcelain_z_sha256": hashlib.sha256(
            status_result["stdout"].encode(
                "utf-8", errors="surrogateescape"
            )
        ).hexdigest(),
        "source_files": entries,
    }
    identity["source_tree_digest"] = canonical_digest(entries)
    return identity


def _read_optional(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def capture_platform_identity() -> dict[str, Any]:
    thermal: dict[str, str] = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        zone_type = _read_optional(zone / "type")
        temperature = _read_optional(zone / "temp")
        if zone_type is not None and temperature is not None:
            thermal[zone_type] = temperature
    commands = {
        "uname": ["uname", "-a"],
        "lscpu": ["lscpu"],
        "nvidia_smi": [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        "nvcc": ["nvcc", "--version"],
    }
    command_results = {
        name: _run_readonly(command, cwd=REPOSITORY_ROOT, timeout=30)
        for name, command in commands.items()
    }
    return {
        "platform": "jetson-local-mechanism-or-host-test",
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "node": platform.node(),
        "jetson_model": _read_optional(Path("/proc/device-tree/model")),
        "meminfo": _read_optional(Path("/proc/meminfo")),
        "os_release": _read_optional(Path("/etc/os-release")),
        "thermal_zone_millicelsius": thermal,
        "clock_lock_status": "not_asserted",
        "throttling_status": "captured_if_exposed_in_read_only_sysfs",
        "temperature_clock_throttle_scope":
            "observed_endpoint_snapshot_not_continuous_monitoring",
        "commands": command_results,
        "evidence_labels": [
            "measured_local_cuda_time",
            "measured_local_requested_memory",
            "emulated_semantic_state_bytes",
            "emulated_message_count",
            "emulated_owner_transition",
        ],
        "network_time_scope": "not_measured",
    }


def capture_build_identity(binary: Path, build_dir: Path) -> dict[str, Any]:
    require(binary.is_file(), f"orbitscale-run binary is missing: {binary}")
    require(os.access(binary, os.X_OK), f"binary is not executable: {binary}")
    schema = _run_readonly(
        [str(binary), "--describe-schema"],
        cwd=REPOSITORY_ROOT,
        timeout=60,
    )
    require(
        schema["returncode"] == 0,
        f"orbitscale-run schema query failed: {schema['stderr']}",
    )
    try:
        schema_value = json.loads(
            schema["stdout"], parse_constant=_reject_constant
        )
    except json.JSONDecodeError as error:
        raise CampaignError("orbitscale-run schema output is invalid") from error
    require(
        schema_value.get("schema_name") == EVIDENCE_SCHEMA_NAME
        and schema_value.get("schema_version") == SCHEMA_VERSION
        and schema_value.get("rows_per_epoch") == 6
        and schema_value.get("network_timing_scope") == "not_measured",
        "orbitscale-run schema contract differs",
    )
    cache = build_dir / "CMakeCache.txt"
    return {
        "binary_path": str(binary.resolve()),
        "binary_bytes": binary.stat().st_size,
        "binary_sha256": sha256_file(binary),
        "schema": schema_value,
        "schema_stdout_sha256": hashlib.sha256(
            schema["stdout"].encode("utf-8")
        ).hexdigest(),
        "cmake_cache_path": str(cache.resolve()) if cache.is_file() else None,
        "cmake_cache_sha256": sha256_file(cache) if cache.is_file() else None,
    }


@dataclasses.dataclass
class ProcessResult:
    returncode: int | None
    timed_out: bool
    elapsed_ns: int


def _terminate_process_group(
    process: subprocess.Popen[bytes],
    *,
    grace_seconds: int = 5,
) -> None:
    """Terminate and reap a captured process after timeout or interruption."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_captured(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    stdout: BinaryIO,
    stderr: BinaryIO,
    timeout: int,
) -> ProcessResult:
    started = time.monotonic_ns()
    try:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(environment),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    except OSError as error:
        stderr.write((str(error) + "\n").encode("utf-8"))
        return ProcessResult(None, False, time.monotonic_ns() - started)
    timed_out = False
    try:
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_group(process)
    except BaseException:
        _terminate_process_group(process)
        raise
    return ProcessResult(
        process.returncode, timed_out, time.monotonic_ns() - started
    )


def ctest_command(ctest: Path, build_dir: Path, names: Sequence[str]) -> list[str]:
    expression = "^(" + "|".join(names) + ")$"
    return [
        str(ctest),
        "--test-dir",
        str(build_dir),
        "--output-on-failure",
        "-R",
        expression,
    ]


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    relative = path.relative_to(root).as_posix()
    require(
        not relative.startswith("../") and relative not in {"", "."},
        "unsafe evidence path",
    )
    return {
        "path": relative,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _validate_existing_record(root: Path, record: Mapping[str, Any]) -> None:
    relative = record.get("path")
    require(
        isinstance(relative, str)
        and relative
        and not relative.startswith("/")
        and ".." not in Path(relative).parts,
        "resume file record has an unsafe path",
    )
    path = root / relative
    require(path.is_file(), f"resume evidence file is missing: {relative}")
    require(
        record.get("bytes") == path.stat().st_size
        and record.get("sha256") == sha256_file(path),
        f"resume evidence file changed: {relative}",
    )


def run_ctest_gate(
    output_dir: Path,
    *,
    ctest: Path,
    build_dir: Path,
    names: Sequence[str],
    timeout: int,
    environment: Mapping[str, str],
    resume: bool,
) -> dict[str, Any]:
    target = output_dir / "raw/ctest"
    metadata_path = target / "ctest.json"
    if target.exists():
        require(resume, "CTest evidence already exists without --resume")
        require(metadata_path.is_file(), "partial CTest evidence exists")
        metadata = load_json(metadata_path)
        require(
            isinstance(metadata, dict) and metadata.get("status") == "pass",
            "existing CTest gate did not pass",
        )
        _validate_existing_record(output_dir, metadata["stdout"])
        _validate_existing_record(output_dir, metadata["stderr"])
        return metadata

    staging_root = output_dir / "raw/.staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="ctest-", dir=staging_root))
    stdout_path = staging / "stdout.txt"
    stderr_path = staging / "stderr.txt"
    command = ctest_command(ctest, build_dir, names)
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        result = run_captured(
            command,
            cwd=REPOSITORY_ROOT,
            environment=environment,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
        )
    status = (
        "timeout"
        if result.timed_out
        else "pass"
        if result.returncode == 0
        else "failed"
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "command": command,
        "environment": dict(ENVIRONMENT),
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "elapsed_ns": result.elapsed_ns,
        "test_names": list(names),
        "stdout": {
            "path": "raw/ctest/stdout.txt",
            "bytes": stdout_path.stat().st_size,
            "sha256": sha256_file(stdout_path),
        },
        "stderr": {
            "path": "raw/ctest/stderr.txt",
            "bytes": stderr_path.stat().st_size,
            "sha256": sha256_file(stderr_path),
        },
    }
    atomic_json(staging / "ctest.json", metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    require(status == "pass", f"focused CTest gate {status}")
    return metadata


def task_command(
    task: CampaignTask,
    *,
    binary: Path,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    controller_version: str,
    policy_coefficients: Mapping[str, Any],
) -> list[str]:
    command = [
        str(binary),
        "--workload",
        task.workload,
        "--qubits",
        str(task.qubits),
        "--depth",
        str(task.generator_depth_argument),
        "--active-qubits",
        str(task.active_qubits),
        "--epochs",
        str(task.epochs),
        "--seed",
        str(task.seed),
        "--precision",
        task.precision,
        "--block-bits",
        str(task.block_bits),
        "--ranks",
        str(task.ranks),
        "--controller-horizons",
        ",".join(str(value) for value in task.controller_horizons),
        "--topologies",
        ",".join(task.topologies),
        "--run-id",
        task.task_id,
        "--source-digest",
        source_digest,
        "--build-digest",
        build_digest,
        "--binary-digest",
        binary_digest,
        "--config-digest",
        config_digest,
        "--controller-version",
        controller_version,
        "--uniform-remote-distance-cost",
        str(policy_coefficients["uniform_remote_distance_cost"]),
        "--ring-hop-distance-cost",
        str(policy_coefficients["ring_hop_distance_cost"]),
        "--hierarchy-intra-group-distance-cost",
        str(policy_coefficients["hierarchy_intra_group_distance_cost"]),
        "--hierarchy-inter-group-distance-cost",
        str(policy_coefficients["hierarchy_inter_group_distance_cost"]),
        "--fallback-density-guard-enabled",
        (
            "true"
            if policy_coefficients["fallback_density_guard_enabled"]
            else "false"
        ),
        "--fallback-density-numerator",
        str(policy_coefficients["fallback_density_numerator"]),
        "--fallback-density-denominator",
        str(policy_coefficients["fallback_density_denominator"]),
        "--fallback-routed-byte-weight",
        str(policy_coefficients["fallback_routed_byte_weight"]),
        "--fallback-message-weight",
        str(policy_coefficients["fallback_message_weight"]),
        "--fallback-migration-byte-weight",
        str(policy_coefficients["fallback_migration_byte_weight"]),
        "--fallback-rank-imbalance-weight",
        str(policy_coefficients["fallback_rank_imbalance_weight"]),
        "--fallback-metadata-byte-weight",
        str(policy_coefficients["fallback_metadata_byte_weight"]),
        "--fallback-conversion-byte-weight",
        str(policy_coefficients["fallback_conversion_byte_weight"]),
        "--fallback-minimum-savings",
        str(policy_coefficients["fallback_minimum_savings"]),
        "--metadata-bytes-per-block",
        str(policy_coefficients["metadata_bytes_per_block"]),
        "--metadata-bytes-per-orbit",
        str(policy_coefficients["metadata_bytes_per_orbit"]),
        "--controller-base-time-ns",
        str(policy_coefficients["controller_base_time_ns"]),
        "--controller-time-per-orbit-ns",
        str(policy_coefficients["controller_time_per_orbit_ns"]),
        "--controller-time-per-lookahead-orbit-ns",
        str(policy_coefficients[
            "controller_time_per_lookahead_orbit_ns"
        ]),
        "--timing-mode",
        task.timing_mode,
        "--output-format",
        "jsonl",
    ]
    return command


def stream_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                require(line.endswith("\n"), f"JSONL line {line_number} is partial")
                if not line.strip():
                    continue
                try:
                    value = json.loads(line, parse_constant=_reject_constant)
                except json.JSONDecodeError as error:
                    raise CampaignError(
                        f"invalid JSONL at {path}:{line_number}"
                    ) from error
                require(
                    isinstance(value, dict),
                    f"JSONL row {line_number} is not an object",
                )
                yield value
    except (OSError, UnicodeError, gzip.BadGzipFile) as error:
        raise CampaignError(f"cannot stream JSONL {path}: {error}") from error


def validate_task_rows(
    path: Path,
    task: CampaignTask,
    *,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    policy_coefficients: Mapping[str, Any],
    controller_version: str,
) -> dict[str, Any]:
    required_fields = {
        "schema_version",
        "schema_name",
        "run_id",
        "workload_name",
        "seed",
        "precision",
        "num_qubits",
        "block_bits",
        "virtual_rank_count",
        "topology_digest",
        "controller_horizon",
        "policy",
        "epoch_index",
        "circuit_digest",
        "semantic_trace_digest",
        "source_digest",
        "build_digest",
        "binary_digest",
        "config_digest",
        "exactness_pass",
        "support_mismatch_count",
        "external_target_mask",
        "fallback_sparse_epochs_considered",
        "fallback_dense_epochs_considered",
        "fallback_sparse_representation_bytes",
        "fallback_dense_representation_bytes",
        "controller_version",
        "coefficient_digest",
        *POLICY_COEFFICIENTS.keys(),
    }
    coverage = PolicyCoverage()
    circuit_digests: set[str] = set()
    semantic_digests: set[str] = set()
    evidence_digests: set[str] = set()
    row_count = 0
    for row in stream_jsonl(path):
        missing = required_fields - row.keys()
        require(not missing, f"{task.task_id}: row fields missing: {sorted(missing)}")
        require(
            row["schema_version"] == SCHEMA_VERSION
            and row["schema_name"] == EVIDENCE_SCHEMA_NAME,
            f"{task.task_id}: evidence schema differs",
        )
        require(
            row["workload_name"] == task.workload
            and row["seed"] == task.seed
            and row["precision"] == task.precision
            and row["num_qubits"] == task.qubits
            and row["block_bits"] == task.block_bits
            and row["virtual_rank_count"] == task.ranks,
            f"{task.task_id}: row/task identity differs",
        )
        require(
            row["topology_digest"] in task.topologies
            and row["controller_horizon"] in task.controller_horizons
            and row["policy"] in POLICIES,
            f"{task.task_id}: row matrix coordinate is unexpected",
        )
        require(
            row["source_digest"] == source_digest
            and row["build_digest"] == build_digest
            and row["binary_digest"] == binary_digest,
            f"{task.task_id}: row provenance digest differs",
        )
        matrix = (
            len(task.topologies) > 1
            or len(task.controller_horizons) > 1
        )
        expected_run_id = task.task_id
        expected_config_digest = config_digest
        if matrix:
            expected_run_id = bind_matrix_cell_identity(
                MATRIX_RUN_ID_DOMAIN,
                task.task_id,
                row["topology_digest"],
                row["controller_horizon"],
            )
            expected_config_digest = bind_matrix_cell_identity(
                MATRIX_CONFIG_ID_DOMAIN,
                config_digest,
                row["topology_digest"],
                row["controller_horizon"],
            )
        require(
            row["run_id"] == expected_run_id
            and row["config_digest"] == expected_config_digest,
            f"{task.task_id}: matrix-cell run/config digest differs",
        )
        require(
            row["controller_version"].split("|", 1)[0]
            == controller_version
            and row["coefficient_digest"]
            == coefficient_digest(
                policy_coefficients,
                row["controller_horizon"],
                row["topology_digest"],
            )
            and all(
                row.get(field) == value
                for field, value in policy_coefficients.items()
            ),
            f"{task.task_id}: policy coefficient evidence differs",
        )
        require(
            isinstance(row["epoch_index"], int)
            and not isinstance(row["epoch_index"], bool)
            and row["epoch_index"] >= 0,
            f"{task.task_id}: invalid epoch index",
        )
        require(
            not any(
                key in row
                for key in (
                    "network_time_ns",
                    "physical_network_time_ns",
                    "mpi_speedup",
                    "distributed_scaling",
                )
            ),
            f"{task.task_id}: forbidden network/scaling claim in evidence",
        )
        replay = (
            row["topology_digest"],
            row["controller_horizon"],
        )
        coverage.add(
            replay,
            row["epoch_index"],
            row["policy"],
            context=task.task_id,
        )
        circuit_digests.add(str(row["circuit_digest"]))
        semantic_digests.add(str(row["semantic_trace_digest"]))
        evidence_digests.add(str(row.get("evidence_digest", "")))
        row_count += 1
    require(row_count > 0, f"{task.task_id}: CLI produced no evidence rows")
    expected_cells = {
        (topology, horizon)
        for topology in task.topologies
        for horizon in task.controller_horizons
    }
    coverage_summary = coverage.validate(
        expected_cells, context=task.task_id
    )
    require(
        len(circuit_digests) == 1
        and len(semantic_digests) == 1
        and "" not in evidence_digests,
        f"{task.task_id}: circuit/semantic/evidence digests are inconsistent",
    )
    epoch_count = coverage_summary.epoch_count
    if task.generator_gate_count is not None:
        require(
            epoch_count == task.generator_gate_count,
            f"{task.task_id}: generated gate/semantic epoch count differs",
        )
    if task.generator_gate_count_minimum is not None:
        require(
            task.generator_gate_count_minimum
            <= epoch_count
            <= task.generator_gate_count_maximum,
            f"{task.task_id}: generated gate count is outside sealed bounds",
        )
    expected_rows = len(expected_cells) * epoch_count * len(POLICIES)
    require(
        row_count == expected_rows
        and coverage_summary.row_count == expected_rows,
        f"{task.task_id}: row cardinality differs",
    )
    return {
        "row_count": row_count,
        "epoch_count": epoch_count,
        "matrix_cell_count": len(expected_cells),
        "circuit_digest": next(iter(circuit_digests)),
        "semantic_trace_digest": next(iter(semantic_digests)),
        "evidence_digest_count": len(evidence_digests),
    }


def deterministic_gzip(source: Path, destination: Path) -> None:
    with source.open("rb") as input_stream, destination.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0
        ) as output_stream:
            shutil.copyfileobj(input_stream, output_stream, 1024 * 1024)
        raw.flush()
        os.fsync(raw.fileno())


def run_task(
    output_dir: Path,
    task: CampaignTask,
    *,
    command: Sequence[str],
    environment: Mapping[str, str],
    timeout: int,
    gzip_threshold: int,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    policy_coefficients: Mapping[str, Any],
    controller_version: str,
    resume: bool,
) -> dict[str, Any]:
    target = output_dir / "raw/cells" / task.task_id
    metadata_path = target / "task.json"
    if target.exists():
        require(resume, f"task evidence exists without --resume: {task.task_id}")
        require(metadata_path.is_file(), f"partial task evidence: {task.task_id}")
        metadata = load_json(metadata_path)
        require(
            isinstance(metadata, dict)
            and metadata.get("status") == "pass"
            and metadata.get("task") == task.identity()
            and metadata.get("command") == list(command),
            f"resume task identity/status differs: {task.task_id}",
        )
        _validate_existing_record(output_dir, metadata["evidence"])
        _validate_existing_record(output_dir, metadata["stderr"])
        return metadata

    staging_root = output_dir / "raw/.staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{task.task_id}-", dir=staging_root))
    stdout_path = staging / "stdout.jsonl"
    stderr_path = staging / "stderr.txt"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        result = run_captured(
            command,
            cwd=REPOSITORY_ROOT,
            environment=environment,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
        )
    status = (
        "timeout"
        if result.timed_out
        else "pass"
        if result.returncode == 0
        else "failed"
    )
    if status != "pass":
        failed_stdout = staging / "stdout.failed.txt"
        os.replace(stdout_path, failed_stdout)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "task": task.identity(),
            "command": list(command),
            "environment": dict(ENVIRONMENT),
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "elapsed_ns": result.elapsed_ns,
            "stdout": _file_record(failed_stdout, staging),
            "stderr": _file_record(stderr_path, staging),
        }
        atomic_json(staging / "task.json", metadata)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, target)
        raise CampaignError(f"{task.task_id}: orbitscale-run {status}")

    row_identity = validate_task_rows(
        stdout_path,
        task,
        source_digest=source_digest,
        build_digest=build_digest,
        binary_digest=binary_digest,
        config_digest=config_digest,
        policy_coefficients=policy_coefficients,
        controller_version=controller_version,
    )
    if stdout_path.stat().st_size >= gzip_threshold:
        evidence_path = staging / "evidence.jsonl.gz"
        deterministic_gzip(stdout_path, evidence_path)
        stdout_path.unlink()
        compression = "gzip-mtime-zero"
    else:
        evidence_path = staging / "evidence.jsonl"
        os.replace(stdout_path, evidence_path)
        compression = "none"

    evidence_record = {
        "path": f"raw/cells/{task.task_id}/{evidence_path.name}",
        "bytes": evidence_path.stat().st_size,
        "sha256": sha256_file(evidence_path),
        "compression": compression,
        **row_identity,
    }
    stderr_record = {
        "path": f"raw/cells/{task.task_id}/stderr.txt",
        "bytes": stderr_path.stat().st_size,
        "sha256": sha256_file(stderr_path),
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "task": task.identity(),
        "task_digest": canonical_digest(task.identity()),
        "command": list(command),
        "command_shell_escaped": shlex.join(command),
        "environment": dict(ENVIRONMENT),
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "elapsed_ns": result.elapsed_ns,
        "evidence": evidence_record,
        "stderr": stderr_record,
        "semantic_execution_count": 1,
        "network_time_scope": "not_measured",
    }
    atomic_json(staging / "task.json", metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    return metadata


def build_inventory(output_dir: Path) -> dict[str, Any]:
    raw_root = output_dir / "raw"
    paths = sorted(
        path
        for path in raw_root.rglob("*")
        if path.is_file() and ".staging" not in path.parts
    )
    require(paths, "raw evidence inventory is empty")
    files = [_file_record(path, output_dir) for path in paths]
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "files": files,
        "inventory_digest": canonical_digest(files),
    }


def verify_inventory(output_dir: Path, inventory: Mapping[str, Any]) -> None:
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "raw inventory identity differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list) and files, "raw inventory files are missing")
    observed: set[str] = set()
    for record in files:
        require(isinstance(record, dict), "raw inventory record is invalid")
        _validate_existing_record(output_dir, record)
        relative = record["path"]
        require(relative not in observed, "raw inventory path is duplicated")
        observed.add(relative)
    actual = {
        path.relative_to(output_dir).as_posix()
        for path in (output_dir / "raw").rglob("*")
        if path.is_file() and ".staging" not in path.parts
    }
    require(observed == actual, "raw inventory does not exhaust raw evidence")
    require(
        inventory.get("inventory_digest") == canonical_digest(files),
        "raw inventory aggregate digest differs",
    )


def verify_sealed_manifest(
    output_dir: Path,
    *,
    profile: str,
    config_sha256: str,
    binary_sha256: str,
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed manifest is missing")
    manifest = load_json(manifest_path)
    require(isinstance(manifest, dict), "sealed manifest is invalid")
    digest = manifest.get("manifest_digest")
    unsigned = dict(manifest)
    unsigned.pop("manifest_digest", None)
    require(
        digest == canonical_digest(unsigned),
        "sealed manifest digest differs",
    )
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("predecessor_evidence") == PREDECESSOR_EVIDENCE
        and manifest.get("status") == "sealed"
        and manifest.get("profile") == profile
        and manifest.get("config", {}).get("sha256") == config_sha256
        and manifest.get("build", {}).get("binary_sha256") == binary_sha256,
        "resume manifest identity differs",
    )
    inventory_record = manifest.get("raw_inventory")
    require(isinstance(inventory_record, dict), "raw inventory seal is missing")
    inventory_path = output_dir / inventory_record["path"]
    require(
        inventory_path.is_file()
        and inventory_record.get("sha256") == sha256_file(inventory_path),
        "raw inventory file changed",
    )
    inventory = load_json(inventory_path)
    require(isinstance(inventory, dict), "raw inventory is invalid")
    verify_inventory(output_dir, inventory)
    return manifest


def calibration_commands(
    config: Mapping[str, Any],
    profile_name: str,
    build_dir: Path,
) -> list[dict[str, Any]]:
    profile = config["profiles"][profile_name]
    calibration = config["runner"]["local_calibration"]
    warmups = profile["timing_warmups"]
    iterations = profile["timing_measured_repetitions"]
    gate_binary = build_dir / calibration["cuda_gate_binary"]
    conversion_binary = build_dir / calibration["conversion_binary"]
    mechanism_binary = build_dir / calibration["mechanism_binary"]
    commands: list[dict[str, Any]] = []
    for qubits in profile["qubits"]:
        for block_bits in profile["block_bits"]:
            for precision in profile["precisions"]:
                geometry = (
                    f"q{qubits}-b{block_bits}-{precision}"
                )
                gate_definitions = {
                    "diagonal_external": ("rz", qubits - 1),
                    "monomial_external": ("x", qubits - 1),
                    "mixing_internal": ("h", max(0, block_bits - 1)),
                }
                for case in calibration["gate_cases"]:
                    gate, target = gate_definitions[case]
                    commands.append(
                        {
                            "kind": "cuda_gate",
                            "case_id": f"{case}-{geometry}",
                            "command": [
                                str(gate_binary),
                                "--qubits",
                                str(qubits),
                                "--block-bits",
                                str(block_bits),
                                "--precision",
                                precision,
                                "--warmup",
                                str(warmups),
                                "--iterations",
                                str(iterations),
                                "--seed",
                                str(profile["seeds"][0]),
                                "--gate",
                                gate,
                                "--target",
                                str(target),
                                "--final-export",
                                "off",
                            ],
                        }
                    )
                for density in calibration["conversion_densities"]:
                    density_label = str(density).replace(".", "p")
                    commands.append(
                        {
                            "kind": "conversion",
                            "case_id": (
                                f"conversion-d{density_label}-{geometry}"
                            ),
                            "command": [
                                str(conversion_binary),
                                "--qubits",
                                str(qubits),
                                "--block-bits",
                                str(block_bits),
                                "--density",
                                str(density),
                                "--precision",
                                precision,
                                "--warmup",
                                str(warmups),
                                "--iterations",
                                str(iterations),
                                "--seed",
                                str(profile["seeds"][0]),
                            ],
                        }
                    )
                mechanism_warmups = max(
                    warmups, calibration["mechanism_minimum_warmups"]
                )
                mechanism_repetitions = max(
                    iterations,
                    calibration["mechanism_minimum_repetitions"],
                )
                for ranks in profile["virtual_ranks"]:
                    for horizon in profile["controller_horizons"]:
                        for definition in calibration["mechanism_cases"]:
                            case_id = (
                                f"mechanism-{definition['name']}-{geometry}"
                                f"-r{ranks}-h{horizon}"
                            )
                            command = [
                                str(mechanism_binary),
                                "--workload",
                                definition["workload"],
                                "--qubits",
                                str(qubits),
                                "--depth",
                                str(definition["depth"]),
                                "--seed",
                                str(profile["seeds"][0]),
                                "--precision",
                                precision,
                                "--block-bits",
                                str(block_bits),
                                "--ranks",
                                str(ranks),
                                "--controller-horizon",
                                str(horizon),
                                "--warmups",
                                str(mechanism_warmups),
                                "--repetitions",
                                str(mechanism_repetitions),
                                "--adaptive-controller",
                                definition["adaptive_controller"],
                            ]
                            if definition["allow_no_fallback"]:
                                command.append("--allow-no-fallback")
                            commands.append(
                                {
                                    "kind": "mechanism",
                                    "case_id": case_id,
                                    "command": command,
                                }
                            )
    return commands


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value == value
        and abs(float(value)) != float("inf")
    )


def _nonnegative_calibration_integer(
    row: Mapping[str, Any], field: str
) -> int:
    value = row.get(field)
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0,
        f"calibration field is invalid: {field}",
    )
    return value


def inspect_calibration_rows(
    path: Path, kind: str, power_profile: str
) -> dict[str, Any]:
    rows = list(stream_jsonl(path))
    require(rows, f"{kind} calibration emitted no JSON rows")
    local_kernel: list[float] = []
    metadata: list[float] = []
    isolated_directory: list[float] = []
    ownership_directory_protocol_residual: list[int] = []
    committed_view_validation: list[int] = []
    controller: list[float] = []
    conversion: list[float] = []
    conversion_bytes: list[int] = []
    conversion_accounted_allocations: list[int] = []
    mechanism_virtual_total: list[int] = []
    mechanism_kernel: list[int] = []
    policy_replay: list[int] = []
    adaptive_conversion: list[int] = []
    adaptive_conversion_bytes: list[int] = []
    adaptive_accounted_simultaneous: list[int] = []
    adaptive_accounted_process_allocations: list[int] = []
    adaptive_residual: list[int] = []
    mechanism_policy_samples: dict[int, set[str]] = {}
    mechanism_virtual_counts: dict[int, int] = {}
    mechanism_adaptive_counts: dict[int, int] = {}
    mechanism_gate_count: int | None = None
    mechanism_repetitions: int | None = None
    for row in rows:
        require(row.get("schema_version") == 1, "calibration schema differs")
        require(
            row.get("power_profile") == power_profile,
            "calibration power profile differs",
        )
        record_type = row.get("record_type")
        if kind == "cuda_gate" and record_type == "cuda_gate_raw":
            for field in (
                "cuda_event_region_ns",
                "metadata_program_append_ns",
                "metadata_program_boundary_ns",
            ):
                require(
                    _finite_number(row.get(field))
                    and float(row[field]) >= 0.0,
                    f"CUDA gate calibration field is invalid: {field}",
                )
            local_kernel.append(float(row["cuda_event_region_ns"]))
            metadata.append(
                float(row["metadata_program_append_ns"])
                + float(row["metadata_program_boundary_ns"])
            )
            if _finite_number(row.get("measured_controller_time_ns")):
                controller.append(float(row["measured_controller_time_ns"]))
        elif (
            kind == "conversion"
            and record_type == "cuda_custatevec_conversion_raw"
        ):
            require(
                row.get("state_digest_verified") is True
                and _finite_number(row.get("elapsed_ns"))
                and float(row["elapsed_ns"]) > 0.0,
                "conversion exactness/timing is invalid",
            )
            byte_fields = (
                "estimated_transfer_bytes",
                "sparse_peak_allocated_bytes",
                "dense_peak_allocated_bytes",
                "host_staging_bytes",
            )
            require(
                all(
                    isinstance(row.get(field), int)
                    and not isinstance(row[field], bool)
                    and row[field] > 0
                    for field in byte_fields
                ),
                "conversion byte/peak accounting is invalid",
            )
            conversion.append(float(row["elapsed_ns"]))
            conversion_bytes.append(row["estimated_transfer_bytes"])
            conversion_accounted_allocations.append(
                row["sparse_peak_allocated_bytes"]
                + row["dense_peak_allocated_bytes"]
                + row["host_staging_bytes"]
            )
        elif kind == "mechanism":
            require(
                row.get("schema_name")
                == "sparseq.orbitscale.mechanism_bench.v1"
                and row.get("timing_scope") == "local_cpu_only"
                and row.get("network_timing_scope") == "not_measured"
                and row.get("traffic_scope")
                == "virtual_semantic_state_bytes_and_messages"
                and row.get("exactness_pass") is True
                and row.get("support_mismatch_count") == 0
                and row.get("semantic_violation_count") == 0,
                "mechanism benchmark scope/exactness differs",
            )
            sample = row.get("sample_index")
            repetitions = row.get("measured_repetitions")
            gate_count = row.get("circuit_gate_count")
            require(
                isinstance(sample, int)
                and not isinstance(sample, bool)
                and sample >= 0
                and isinstance(repetitions, int)
                and repetitions >= 10
                and isinstance(row.get("warmup_repetitions"), int)
                and row["warmup_repetitions"] >= 5
                and isinstance(gate_count, int)
                and gate_count > 0,
                "mechanism benchmark repetition/geometry differs",
            )
            if mechanism_gate_count is None:
                mechanism_gate_count = gate_count
                mechanism_repetitions = repetitions
            require(
                gate_count == mechanism_gate_count
                and repetitions == mechanism_repetitions,
                "mechanism benchmark rows disagree on geometry",
            )
            if record_type == "virtual_rank_epoch":
                total = _nonnegative_calibration_integer(
                    row, "epoch_wall_time_ns"
                )
                kernel = _nonnegative_calibration_integer(
                    row, "exact_orbit_kernel_sum_ns"
                )
                residual = _nonnegative_calibration_integer(
                    row,
                    "residual_local_ownership_directory_protocol_time_ns",
                )
                directory_snapshot = _nonnegative_calibration_integer(
                    row, "committed_directory_snapshot_time_ns"
                )
                directory_entries = _nonnegative_calibration_integer(
                    row, "committed_directory_entry_count"
                )
                view_validation = _nonnegative_calibration_integer(
                    row, "committed_view_validation_time_ns"
                )
                output_active_blocks = _nonnegative_calibration_integer(
                    row, "output_active_blocks"
                )
                require(
                    row.get("timing_decomposition_pass") is True
                    and total == kernel + residual
                    and row.get("committed_view_valid") is True
                    and row.get("fault_detection_count") == 0
                    and directory_entries == output_active_blocks,
                    "virtual-rank timing/protocol decomposition differs",
                )
                mechanism_virtual_total.append(total)
                mechanism_kernel.append(kernel)
                isolated_directory.append(float(directory_snapshot))
                ownership_directory_protocol_residual.append(residual)
                committed_view_validation.append(view_validation)
                mechanism_virtual_counts[sample] = (
                    mechanism_virtual_counts.get(sample, 0) + 1
                )
            elif record_type == "policy_controller_replay":
                wall = _nonnegative_calibration_integer(
                    row, "replay_wall_time_ns"
                )
                policy = row.get("policy")
                require(
                    policy in POLICIES,
                    "mechanism policy replay contains an unknown policy",
                )
                policies = mechanism_policy_samples.setdefault(sample, set())
                require(
                    policy not in policies,
                    "mechanism policy replay duplicates a policy/sample",
                )
                policies.add(policy)
                policy_replay.append(wall)
            elif record_type == "adaptive_lifecycle":
                gate_wall = _nonnegative_calibration_integer(
                    row, "gate_wall_time_ns"
                )
                controller_value = _nonnegative_calibration_integer(
                    row, "controller_time_ns"
                )
                conversion_value = _nonnegative_calibration_integer(
                    row, "conversion_time_ns"
                )
                residual = _nonnegative_calibration_integer(
                    row, "residual_gate_execution_time_ns"
                )
                require(
                    row.get("timing_decomposition_pass") is True
                    and gate_wall
                    == controller_value + conversion_value + residual
                    and row.get("conversion_failure") in {"none", ""}
                    and (
                        row.get("conversion_attempted") is False
                        or row.get("conversion_succeeded") is True
                    ),
                    "adaptive lifecycle timing/conversion differs",
                )
                controller.append(float(controller_value))
                adaptive_conversion.append(conversion_value)
                adaptive_conversion_bytes.append(
                    _nonnegative_calibration_integer(
                        row, "conversion_bytes"
                    )
                )
                adaptive_accounted_simultaneous.append(
                    _nonnegative_calibration_integer(
                        row, "simultaneous_sparse_dense_resident_bytes"
                    )
                )
                adaptive_accounted_process_allocations.append(
                    _nonnegative_calibration_integer(
                        row, "conversion_process_peak_bytes"
                    )
                )
                adaptive_residual.append(residual)
                mechanism_adaptive_counts[sample] = (
                    mechanism_adaptive_counts.get(sample, 0) + 1
                )
            else:
                raise CampaignError(
                    f"unknown mechanism record type: {record_type}"
                )
    if kind == "cuda_gate":
        require(local_kernel, "CUDA gate calibration has no raw gate rows")
    elif kind == "conversion":
        require(conversion, "conversion calibration has no raw rows")
    else:
        require(
            mechanism_repetitions is not None
            and set(mechanism_policy_samples)
            == set(range(mechanism_repetitions))
            and all(
                policies == set(POLICIES)
                for policies in mechanism_policy_samples.values()
            )
            and all(
                mechanism_virtual_counts.get(sample) == mechanism_gate_count
                and mechanism_adaptive_counts.get(sample)
                == mechanism_gate_count
                for sample in range(mechanism_repetitions)
            ),
            "mechanism benchmark sample/policy/gate coverage differs",
        )
    return {
        "row_count": len(rows),
        "local_cuda_kernel_time_ns": local_kernel,
        "metadata_time_ns": metadata,
        "directory_time_ns": isolated_directory,
        "ownership_directory_protocol_residual_time_ns":
            ownership_directory_protocol_residual,
        "committed_view_validation_time_ns": committed_view_validation,
        "controller_time_ns": controller,
        "conversion_time_ns": conversion,
        "conversion_bytes": conversion_bytes,
        "conversion_accounted_simultaneous_allocation_bytes":
            conversion_accounted_allocations,
        "mechanism_virtual_total_time_ns": mechanism_virtual_total,
        "mechanism_exact_orbit_kernel_time_ns": mechanism_kernel,
        "policy_replay_time_ns": policy_replay,
        "adaptive_conversion_time_ns": adaptive_conversion,
        "adaptive_conversion_bytes": adaptive_conversion_bytes,
        "adaptive_accounted_simultaneous_sparse_dense_resident_bytes":
            adaptive_accounted_simultaneous,
        "adaptive_accounted_conversion_process_allocation_bytes":
            adaptive_accounted_process_allocations,
        "adaptive_residual_gate_execution_time_ns": adaptive_residual,
    }


def run_local_calibration(
    output_dir: Path,
    *,
    config: Mapping[str, Any],
    profile_name: str,
    build_dir: Path,
    environment: Mapping[str, str],
    timeout: int,
    gzip_threshold: int,
    power_profile: str | None,
    resume: bool,
) -> dict[str, Any]:
    target = output_dir / "raw/calibration"
    metadata_path = target / "calibration.json"
    if target.exists():
        require(resume, "calibration evidence exists without --resume")
        require(metadata_path.is_file(), "partial calibration evidence exists")
        metadata = load_json(metadata_path)
        require(isinstance(metadata, dict), "calibration metadata is invalid")
        for case in metadata.get("cases", []):
            if "evidence" in case:
                _validate_existing_record(output_dir, case["evidence"])
            if "stderr" in case:
                _validate_existing_record(output_dir, case["stderr"])
        return metadata

    staging_root = output_dir / "raw/.staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="calibration-", dir=staging_root))
    effective_power = power_profile or "UNSPECIFIED"
    calibration_environment = dict(environment)
    calibration_environment["SPARSEQ_POWER_PROFILE"] = effective_power
    commands = calibration_commands(config, profile_name, build_dir)
    cases: list[dict[str, Any]] = []
    merged = {
        "local_cuda_kernel_time_ns": [],
        "metadata_time_ns": [],
        "directory_time_ns": [],
        "ownership_directory_protocol_residual_time_ns": [],
        "committed_view_validation_time_ns": [],
        "controller_time_ns": [],
        "conversion_time_ns": [],
        "conversion_bytes": [],
        "conversion_accounted_simultaneous_allocation_bytes": [],
        "mechanism_virtual_total_time_ns": [],
        "mechanism_exact_orbit_kernel_time_ns": [],
        "policy_replay_time_ns": [],
        "adaptive_conversion_time_ns": [],
        "adaptive_conversion_bytes": [],
        "adaptive_accounted_simultaneous_sparse_dense_resident_bytes": [],
        "adaptive_accounted_conversion_process_allocation_bytes": [],
        "adaptive_residual_gate_execution_time_ns": [],
    }
    for case in commands:
        case_directory = staging / case["case_id"]
        case_directory.mkdir(parents=True)
        stdout_path = case_directory / "stdout.jsonl"
        stderr_path = case_directory / "stderr.txt"
        binary = Path(case["command"][0])
        if not binary.is_file() or not os.access(binary, os.X_OK):
            result = ProcessResult(None, False, 0)
            status = "binary_unavailable"
            stdout_path.write_bytes(b"")
            stderr_path.write_text(
                f"missing calibration binary: {binary}\n",
                encoding="utf-8",
            )
        else:
            with stdout_path.open("wb") as stdout, stderr_path.open(
                "wb"
            ) as stderr:
                result = run_captured(
                    case["command"],
                    cwd=REPOSITORY_ROOT,
                    environment=calibration_environment,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=timeout,
                )
            status = (
                "timeout"
                if result.timed_out
                else "device_unavailable"
                if result.returncode == 77
                else "pass"
                if result.returncode == 0
                else "failed"
            )
        observations: dict[str, Any] | None = None
        if status == "pass":
            try:
                observations = inspect_calibration_rows(
                    stdout_path, case["kind"], effective_power
                )
            except CampaignError as error:
                status = "invalid_output"
                with stderr_path.open("ab") as stream:
                    stream.write((str(error) + "\n").encode("utf-8"))
            else:
                for field in merged:
                    merged[field].extend(observations[field])

        if stdout_path.stat().st_size >= gzip_threshold:
            evidence_path = case_directory / "evidence.jsonl.gz"
            deterministic_gzip(stdout_path, evidence_path)
            stdout_path.unlink()
            compression = "gzip-mtime-zero"
        else:
            evidence_path = case_directory / "evidence.jsonl"
            os.replace(stdout_path, evidence_path)
            compression = "none"
        relative_prefix = (
            f"raw/calibration/{case['case_id']}"
        )
        cases.append(
            {
                "case_id": case["case_id"],
                "kind": case["kind"],
                "status": status,
                "command": case["command"],
                "returncode": result.returncode,
                "timed_out": result.timed_out,
                "elapsed_ns": result.elapsed_ns,
                "observations": observations,
                "evidence": {
                    "path": f"{relative_prefix}/{evidence_path.name}",
                    "bytes": evidence_path.stat().st_size,
                    "sha256": sha256_file(evidence_path),
                    "compression": compression,
                },
                "stderr": {
                    "path": f"{relative_prefix}/stderr.txt",
                    "bytes": stderr_path.stat().st_size,
                    "sha256": sha256_file(stderr_path),
                },
            }
        )

    availability = {
        field: bool(values) for field, values in merged.items()
    }
    availability["power_profile"] = power_profile is not None
    status = (
        "complete"
        if all(availability.values())
        and all(case["status"] == "pass" for case in cases)
        else "incomplete"
    )
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "power_profile": effective_power,
        "power_profile_explicit": power_profile is not None,
        "cases": cases,
        "availability": availability,
        "summary": {
            field: {
                "count": len(values),
                "sum": sum(values),
                "minimum": min(values) if values else None,
                "maximum": max(values) if values else None,
            }
            for field, values in merged.items()
        },
        "scope": {
            "local_cuda_kernel_time_ns":
                "cuda_event_region_ns from cuda_gate_bench",
            "metadata_time_ns":
                "metadata append plus boundary time from cuda_gate_bench",
            "controller_time_ns":
                "adaptive lifecycle controller region measured by "
                "orbitscale_mechanism_bench on the local CPU",
            "conversion_time_ns":
                "host-staged exact sparse-to-cuStateVec conversion",
            "directory_time_ns":
                "committed directory snapshot time measured by "
                "orbitscale_mechanism_bench",
            "ownership_directory_protocol_residual_time_ns":
                "combined local ownership/directory/protocol/runtime "
                "bookkeeping residual after exact orbit kernel sum; not "
                "isolated directory time",
            "committed_view_validation_time_ns":
                "committed-view validation time measured independently "
                "from directory snapshot construction",
            "policy_replay_time_ns":
                "six-policy replay wall time measured on the local CPU",
            "mechanism_virtual_total_time_ns":
                "virtual-rank epoch wall time measured on the local CPU",
            "mechanism_exact_orbit_kernel_time_ns":
                "exact orbit kernel sum measured on the local CPU",
            "adaptive_conversion_time_ns":
                "adaptive lifecycle conversion region on the local CPU; "
                "separate from cuStateVec conversion calibration",
            "adaptive_conversion_bytes":
                "adaptive lifecycle sparse/dense conversion bytes",
            "conversion_accounted_simultaneous_allocation_bytes":
                "sum of requested sparse, dense, and host-staging "
                "allocations; not measured RSS/HWM",
            "adaptive_accounted_simultaneous_sparse_dense_resident_bytes":
                "accounted simultaneous adaptive sparse+dense resident "
                "allocation bytes; not measured RSS/HWM",
            "adaptive_accounted_conversion_process_allocation_bytes":
                "accounted process allocation bytes during adaptive "
                "conversion; not measured RSS/HWM",
            "adaptive_residual_gate_execution_time_ns":
                "adaptive gate residual after controller/conversion",
            "network_time": "not_measured",
        },
    }
    atomic_json(staging / "calibration.json", metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    return metadata


def run_campaign(
    *,
    config_path: Path,
    profile_name: str,
    output_dir: Path,
    binary: Path,
    build_dir: Path,
    ctest: Path,
    resume: bool,
    power_profile: str | None = None,
    subprocess_timeout: int | None = None,
    ctest_timeout: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    binary = binary.resolve()
    build_dir = build_dir.resolve()
    ctest = ctest.resolve()
    config = load_config(config_path)
    schedule = expand_schedule(config, profile_name)
    config_sha256 = sha256_file(config_path)
    binary_sha256 = sha256_file(binary)

    if output_dir.exists() and not resume:
        raise CampaignError(f"output directory already exists: {output_dir}")
    if resume and (output_dir / "manifest.json").is_file():
        return verify_sealed_manifest(
            output_dir,
            profile=profile_name,
            config_sha256=config_sha256,
            binary_sha256=binary_sha256,
        )

    source_identity = capture_source_identity(REPOSITORY_ROOT)
    platform_before_path = output_dir / "raw/platform-before.json"
    if resume and platform_before_path.is_file():
        platform_before_identity = load_json(platform_before_path)
        require(
            isinstance(platform_before_identity, dict),
            "platform-before identity is invalid",
        )
    else:
        platform_before_identity = capture_platform_identity()
    build_identity = capture_build_identity(binary, build_dir)
    runner_config = config["runner"]
    profile = config["profiles"][profile_name]
    timeout = (
        subprocess_timeout
        if subprocess_timeout is not None
        else runner_config["subprocess_timeout_seconds"]
    )
    gate_timeout = (
        ctest_timeout
        if ctest_timeout is not None
        else runner_config["ctest_timeout_seconds"]
    )
    _positive_integer(timeout, "effective subprocess timeout")
    _positive_integer(gate_timeout, "effective CTest timeout")
    gzip_threshold = profile.get(
        "gzip_threshold_bytes", runner_config["gzip_threshold_bytes"]
    )
    require(
        isinstance(gzip_threshold, int)
        and not isinstance(gzip_threshold, bool)
        and gzip_threshold >= 0,
        "effective gzip threshold is invalid",
    )

    output_dir.mkdir(parents=True, exist_ok=resume)
    lock = output_dir / ".campaign.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise CampaignError("another campaign process holds the output lock") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()}\n")
        environment = os.environ.copy()
        environment.update(runner_config["environment"])
        identities = {
            "source": source_identity,
            "platform-before": platform_before_identity,
            "build": build_identity,
        }
        for name, value in identities.items():
            write_once_or_verify(
                output_dir / f"raw/{name}.json",
                canonical_bytes(value),
                resume=resume,
            )
        schedule_records = [task.identity() for task in schedule]
        schedule_bytes = b"".join(
            canonical_bytes(record) for record in schedule_records
        )
        write_once_or_verify(
            output_dir / "raw/schedule.jsonl",
            schedule_bytes,
            resume=resume,
        )

        ctest_metadata = run_ctest_gate(
            output_dir,
            ctest=ctest,
            build_dir=build_dir,
            names=runner_config["ctest_names"],
            timeout=gate_timeout,
            environment=environment,
            resume=resume,
        )
        calibration_metadata = run_local_calibration(
            output_dir,
            config=config,
            profile_name=profile_name,
            build_dir=build_dir,
            environment=environment,
            timeout=timeout,
            gzip_threshold=gzip_threshold,
            power_profile=power_profile,
            resume=resume,
        )
        source_digest = source_identity["source_tree_digest"]
        build_digest = canonical_digest(build_identity)
        binary_digest = "sha256:" + binary_sha256
        cell_metadata: list[dict[str, Any]] = []
        for task in schedule:
            task_config_digest = canonical_digest(
                {
                    "campaign_config_sha256": config_sha256,
                    "profile": profile_name,
                    "task": task.identity(),
                }
            )
            command = task_command(
                task,
                binary=binary,
                source_digest=source_digest,
                build_digest=build_digest,
                binary_digest=binary_digest,
                config_digest=task_config_digest,
                controller_version=runner_config["controller_version"],
                policy_coefficients=runner_config[
                    "policy_coefficients"
                ],
            )
            cell_metadata.append(
                run_task(
                    output_dir,
                    task,
                    command=command,
                    environment=environment,
                    timeout=timeout,
                    gzip_threshold=gzip_threshold,
                    source_digest=source_digest,
                    build_digest=build_digest,
                    binary_digest=binary_digest,
                    config_digest=task_config_digest,
                    policy_coefficients=runner_config[
                        "policy_coefficients"
                    ],
                    controller_version=runner_config[
                        "controller_version"
                    ],
                    resume=resume,
                )
            )

        platform_after_path = output_dir / "raw/platform-after.json"
        if resume and platform_after_path.is_file():
            platform_after_identity = load_json(platform_after_path)
            require(
                isinstance(platform_after_identity, dict),
                "platform-after identity is invalid",
            )
        else:
            platform_after_identity = capture_platform_identity()
            write_once_or_verify(
                platform_after_path,
                canonical_bytes(platform_after_identity),
                resume=resume,
            )

        inventory = build_inventory(output_dir)
        inventory_path = output_dir / "raw-inventory.json"
        if inventory_path.exists():
            require(resume, "raw inventory exists without --resume")
            require(
                load_json(inventory_path) == inventory,
                "resume raw inventory differs",
            )
        else:
            atomic_json(inventory_path, inventory)
        verify_inventory(output_dir, inventory)

        expected_policy_cells = sum(
            len(task.topologies) * len(task.controller_horizons)
            for task in schedule
        )
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "predecessor_evidence": dict(PREDECESSOR_EVIDENCE),
            "status": "sealed",
            "profile": profile_name,
            "promotable_profile": profile.get("promotable") is True,
            "created_at_utc": utc_now(),
            "config": {
                "path": str(config_path),
                "sha256": config_sha256,
                "canonical_digest": canonical_digest(config),
                "decision_contract": config["decision_contract"],
            },
            "source": {
                "git_commit": source_identity["git_commit"],
                "source_tree_digest": source_digest,
                "identity_path": "raw/source.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/source.json"
                ),
            },
            "platform": {
                "observation_scope":
                    "before/after endpoint snapshots, not continuous "
                    "temperature/clock/throttle monitoring",
                "before": {
                    "identity_path": "raw/platform-before.json",
                    "identity_sha256": sha256_file(platform_before_path),
                    "identity_digest":
                        canonical_digest(platform_before_identity),
                },
                "after": {
                    "identity_path": "raw/platform-after.json",
                    "identity_sha256": sha256_file(platform_after_path),
                    "identity_digest":
                        canonical_digest(platform_after_identity),
                },
            },
            "build": {
                "binary_path": str(binary),
                "binary_sha256": binary_sha256,
                "build_digest": build_digest,
                "identity_path": "raw/build.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/build.json"
                ),
            },
            "execution": {
                "environment": dict(ENVIRONMENT),
                "semantic_execution_policy":
                    "once_per_scheduled_workload_seed_geometry_rank; "
                    "topology_horizon_policy_matrix_replayed_in_cli",
                "semantic_tasks": len(schedule),
                "expected_policy_cells": expected_policy_cells,
                "expected_policy_rows": sum(
                    metadata["evidence"]["row_count"]
                    for metadata in cell_metadata
                ),
                "timing_mode": profile["timing_mode"],
                "declared_timing_warmups": profile["timing_warmups"],
                "declared_timing_measured_repetitions":
                    profile["timing_measured_repetitions"],
                "retained_semantic_repetitions":
                    profile["semantic_repetitions"],
                "network_time_scope": "not_measured",
                "traffic_scope":
                    "emulated_semantic_state_bytes_and_messages",
                "policy_coefficients": dict(POLICY_COEFFICIENTS),
                "policy_coefficients_digest":
                    canonical_digest(POLICY_COEFFICIENTS),
                "policy_definitions": dict(POLICY_DEFINITIONS),
                "policy_definitions_digest":
                    canonical_digest(POLICY_DEFINITIONS),
                "controller_version": runner_config["controller_version"],
                "generator_rules": dict(GENERATOR_RULES),
                "generator_rules_digest": canonical_digest(GENERATOR_RULES),
                "fault_gate": dict(FAULT_GATE),
                "fault_gate_digest": canonical_digest(FAULT_GATE),
                "subprocess_timeout_seconds": timeout,
            },
            "ctest_gate": ctest_metadata,
            "local_calibration": calibration_metadata,
            "cells": cell_metadata,
            "raw_inventory": {
                "path": "raw-inventory.json",
                "sha256": sha256_file(inventory_path),
                "inventory_digest": inventory["inventory_digest"],
                "files": len(inventory["files"]),
            },
        }
        manifest["manifest_digest"] = canonical_digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        return manifest
    finally:
        if lock.exists():
            lock.unlink()


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--profile",
        choices=(
            "smoke",
            "correctness-small",
            "evidence-primary",
            "sensitivity",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--binary",
        type=Path,
        default=REPOSITORY_ROOT / "build/jetson-thor/orbitscale-run",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=REPOSITORY_ROOT / "build/jetson-thor",
    )
    parser.add_argument(
        "--ctest", type=Path, default=Path(shutil.which("ctest") or "ctest")
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--power-profile",
        default=os.environ.get("SPARSEQ_POWER_PROFILE"),
        help="sealed Jetson clock/power profile supplied to CUDA calibrations",
    )
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--ctest-timeout-seconds", type=int)
    parser.add_argument(
        "--print-schedule",
        action="store_true",
        help="validate and print the deterministic schedule without execution",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        if arguments.print_schedule:
            config = load_config(arguments.config.resolve())
            schedule = expand_schedule(config, arguments.profile)
            for task in schedule:
                sys.stdout.buffer.write(canonical_bytes(task.identity()))
            return 0
        if arguments.output_dir is None:
            raise CampaignError(
                "--output-dir is required unless --print-schedule is used"
            )
        manifest = run_campaign(
            config_path=arguments.config,
            profile_name=arguments.profile,
            output_dir=arguments.output_dir.resolve(),
            binary=arguments.binary,
            build_dir=arguments.build_dir,
            ctest=arguments.ctest,
            resume=arguments.resume,
            power_profile=arguments.power_profile,
            subprocess_timeout=arguments.timeout_seconds,
            ctest_timeout=arguments.ctest_timeout_seconds,
        )
        print(
            f"OrbitScale campaign sealed: {manifest['manifest_digest']}; "
            "network_time=not_measured",
            file=sys.stderr,
        )
        return 0
    except (CampaignError, OSError, ValueError) as error:
        print(f"run_orbitscale_jetson: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
