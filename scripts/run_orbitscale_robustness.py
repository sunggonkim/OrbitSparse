#!/usr/bin/env python3
"""Run and seal the additive OrbitScale robustness campaign.

The campaign is deliberately smaller than the general sensitivity profile.
It records deterministic virtual-rank policy evidence and local CPU timing;
it never measures or claims physical network time.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile
from typing import Any, Mapping, Sequence

import run_orbitscale_jetson as campaign


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPOSITORY_ROOT / "configs/experiments/orbitscale-robustness.json"
)
DEFAULT_BINARY = REPOSITORY_ROOT / "build/jetson-thor/orbitscale-run"
DEFAULT_BUILD_DIR = REPOSITORY_ROOT / "build/jetson-thor"

SCHEMA_VERSION = 1
EXPERIMENT = "orbitscale-robustness-v1"
CONTROLLER_VERSION = "orbitscale-certified-owner-controller-v3"
EVIDENCE_SCHEMA_NAME = "sparseq.orbitscale.policy_epoch.v2"
EXCLUDED_RANDOM_REASON = "measured_probe_827.75s_without_completion"

BLOCK_WORKLOADS = (
    "affine-reversible",
    "monomial-local-mixing-hybrid",
    "controlled-mixing",
    "hadamard-prefix",
    "qft-seeded",
)
COEFFICIENT_WORKLOADS = (
    "affine-reversible",
    "monomial-local-mixing-hybrid",
    "fixed-hamming",
    "controlled-mixing",
    "hadamard-prefix",
)
WORKLOADS = (
    "affine-reversible",
    "monomial-local-mixing-hybrid",
    "fixed-hamming",
    "controlled-mixing",
    "hadamard-prefix",
    "qft-seeded",
)
COEFFICIENT_PROFILES = (
    "default",
    "communication-heavy",
    "metadata-heavy",
    "conversion-averse",
    "imbalance-heavy",
)
ZERO_VIOLATION_FIELDS = (
    "false_zero_violations",
    "duplicate_kernel_invocations",
    "double_execution_violations",
    "accepted_stale_messages",
    "accepted_wrong_version_messages",
    "lost_updates",
    "authoritative_owner_conflicts",
    "present_without_owner",
    "unfenced_stale_writes",
    "partial_epoch_publications",
    "support_directory_digest_mismatches",
    "absent_payload_objects",
    "absent_directory_entries",
)
EXPECTED_RESIDUAL_SCOPE = (
    "epoch wall time minus exact orbit kernel sum; includes local ownership, "
    "directory, protocol, and general runtime bookkeeping; not ownership-only"
)


class RobustnessError(RuntimeError):
    """A fail-closed robustness validation or execution error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RobustnessError(message)


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def canonical_bytes(value: Any) -> bytes:
    return campaign.canonical_bytes(value)


def canonical_digest(value: Any) -> str:
    return campaign.canonical_digest(value)


def sha256_file(path: Path) -> str:
    return campaign.sha256_file(path)


def load_json(path: Path) -> Any:
    try:
        return campaign.load_json(path)
    except campaign.CampaignError as error:
        raise RobustnessError(str(error)) from error


def atomic_json(path: Path, value: Any, *, replace: bool = False) -> None:
    try:
        campaign.atomic_json(path, value, replace=replace)
    except campaign.CampaignError as error:
        raise RobustnessError(str(error)) from error


def write_once_or_verify(
    path: Path, content: bytes, *, resume: bool
) -> None:
    try:
        campaign.write_once_or_verify(path, content, resume=resume)
    except campaign.CampaignError as error:
        raise RobustnessError(str(error)) from error


def _mapping(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    return dict(value)


def _string_list(value: Any, label: str) -> list[str]:
    require(isinstance(value, list) and value, f"{label} must be a list")
    result: list[str] = []
    for item in value:
        require(
            isinstance(item, str) and item,
            f"{label} contains an invalid string",
        )
        result.append(item)
    require(len(result) == len(set(result)), f"{label} has duplicates")
    return result


def _integer_list(value: Any, label: str) -> list[int]:
    require(isinstance(value, list) and value, f"{label} must be a list")
    result: list[int] = []
    for item in value:
        require(
            isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0,
            f"{label} contains an invalid positive integer",
        )
        result.append(item)
    require(len(result) == len(set(result)), f"{label} has duplicates")
    return result


def _exact_sequence(value: Any, expected: Sequence[Any], label: str) -> None:
    require(
        isinstance(value, list) and value == list(expected),
        f"{label} differs from the frozen robustness matrix",
    )


def _validate_policy_coefficients(
    value: Mapping[str, Any], *, label: str
) -> None:
    require(
        set(value) == set(campaign.POLICY_COEFFICIENTS),
        f"{label} coefficient fields differ",
    )
    for field, coefficient in value.items():
        if field == "fallback_density_guard_enabled":
            require(
                isinstance(coefficient, bool),
                f"{label}/{field} must be boolean",
            )
        else:
            require(
                isinstance(coefficient, int)
                and not isinstance(coefficient, bool)
                and coefficient >= 0,
                f"{label}/{field} must be a nonnegative integer",
            )
    require(
        value["fallback_density_denominator"] > 0
        and value["fallback_density_numerator"]
        <= value["fallback_density_denominator"],
        f"{label} density guard is invalid",
    )


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate every frozen matrix and interpretation boundary."""
    require(
        config.get("schema_version") == SCHEMA_VERSION
        and config.get("experiment") == EXPERIMENT,
        "robustness config identity differs",
    )
    require(
        config.get("network_time_scope") == "not_measured"
        and config.get("traffic_scope")
        == "emulated_semantic_state_bytes_and_messages"
        and config.get("timing_scope")
        == "measured_local_virtual_rank_orbit_kernel_steady_clock_only",
        "robustness measurement scope differs",
    )
    require(
        config.get("excluded_random_reason") == EXCLUDED_RANDOM_REASON,
        "frozen random exclusion reason differs",
    )

    primary = _mapping(config.get("primary_anchor"), "primary anchor")
    require(
        primary.get("experiment") == "orbitscale-jetson-v2"
        and primary.get("campaign") == "20260728-evidence-primary-v2"
        and primary.get("raw_manifest_sha256")
        == "25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b"
        and primary.get("raw_manifest_digest")
        == "sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d"
        and primary.get("raw_inventory_sha256")
        == "f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d"
        and primary.get("processed_manifest_sha256")
        == "d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a"
        and primary.get("processed_manifest_digest")
        == "sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d"
        and primary.get("summary_sha256")
        == "5f51834e33ae8e132064701575adf8800bce8e4dd4349c4acfaba93691b392c9",
        "canonical primary evidence anchor differs",
    )
    random_anchor = _mapping(
        primary.get("random_anchor"), "primary random anchor"
    )
    require(
        random_anchor.get("source") == "sealed primary b8 evidence only"
        and random_anchor.get("qubits") == 18
        and random_anchor.get("precision") == "fp64"
        and random_anchor.get("block_bits") == 8
        and random_anchor.get("expected_conversion") is True,
        "existing primary random anchor differs",
    )
    _exact_sequence(
        random_anchor.get("seeds"),
        (211, 223, 227, 229, 233),
        "primary random seeds",
    )
    _exact_sequence(
        random_anchor.get("virtual_ranks"),
        (2, 4, 8),
        "primary random ranks",
    )
    _exact_sequence(
        random_anchor.get("topologies"),
        ("ring", "two_group_hierarchical"),
        "primary random topologies",
    )
    _exact_sequence(
        random_anchor.get("controller_horizons"),
        (1, 4, 8),
        "primary random horizons",
    )

    runner = _mapping(config.get("runner"), "runner")
    require(
        runner.get("binary_name") == "orbitscale-run"
        and runner.get("controller_version") == CONTROLLER_VERSION,
        "runner binary/controller identity differs",
    )
    require(
        runner.get("environment") == campaign.ENVIRONMENT,
        "runner environment differs",
    )
    require(
        runner.get("gzip_threshold_bytes") == 0,
        "robustness JSONL must always be gzip-compressed",
    )
    timeout = runner.get("subprocess_timeout_seconds")
    require(
        isinstance(timeout, int)
        and not isinstance(timeout, bool)
        and timeout > 0,
        "runner timeout is invalid",
    )
    base = _mapping(
        runner.get("base_policy_coefficients"),
        "base policy coefficients",
    )
    require(
        base == campaign.POLICY_COEFFICIENTS,
        "default policy coefficients differ from primary",
    )
    _validate_policy_coefficients(base, label="default")

    workload_records = config.get("workloads")
    require(
        isinstance(workload_records, list),
        "workload definitions must be a list",
    )
    definitions: dict[str, dict[str, Any]] = {}
    for record_value in workload_records:
        record = _mapping(record_value, "workload definition")
        name = record.get("name")
        require(
            isinstance(name, str)
            and name in WORKLOADS
            and name not in definitions,
            "workload name is invalid or duplicated",
        )
        require(
            isinstance(record.get("expected_conversion"), bool)
            and isinstance(record.get("active_qubits"), int)
            and record["active_qubits"] > 0
            and isinstance(record.get("epochs"), int)
            and record["epochs"] > 0
            and isinstance(record.get("requested_depth"), int)
            and record["requested_depth"] > 0,
            f"{name}: workload geometry is invalid",
        )
        require(
            record.get("generator_rule")
            == campaign.GENERATOR_RULES[name],
            f"{name}: generator rule differs",
        )
        definitions[name] = record
    require(
        tuple(definitions) == WORKLOADS,
        "workload definition order differs",
    )
    require(
        definitions["affine-reversible"]["requested_depth"] == 64
        and definitions["monomial-local-mixing-hybrid"][
            "requested_depth"
        ]
        == 64
        and definitions["fixed-hamming"]["requested_depth"] == 64
        and definitions["controlled-mixing"]["requested_depth"] == 64
        and definitions["hadamard-prefix"]["requested_depth"] == 18
        and definitions["qft-seeded"]["requested_depth"] == 64
        and definitions["monomial-local-mixing-hybrid"].get(
            "generator_epoch_length"
        )
        == 16,
        "frozen per-generator depth override differs",
    )

    block = _mapping(config.get("block_sensitivity"), "block sensitivity")
    require(
        block.get("qubits") == 18
        and block.get("precision") == "fp64"
        and block.get("coefficient_profile") == "default"
        and block.get("timing_mode") == "measured",
        "block sensitivity common geometry differs",
    )
    _exact_sequence(block.get("block_bits"), (4, 8, 12), "block bits")
    _exact_sequence(block.get("seeds"), (211, 233), "block seeds")
    _exact_sequence(block.get("virtual_ranks"), (2, 8), "block ranks")
    _exact_sequence(
        block.get("topologies"),
        ("ring", "two_group_hierarchical"),
        "block topologies",
    )
    _exact_sequence(
        block.get("controller_horizons"),
        (1, 8),
        "block horizons",
    )
    _exact_sequence(
        block.get("workloads"), BLOCK_WORKLOADS, "block workloads"
    )

    coefficient = _mapping(
        config.get("coefficient_sensitivity"),
        "coefficient sensitivity",
    )
    require(
        coefficient.get("qubits") == 18
        and coefficient.get("precision") == "fp64"
        and coefficient.get("block_bits") == 8
        and coefficient.get("timing_mode") == "measured",
        "coefficient sensitivity common geometry differs",
    )
    _exact_sequence(
        coefficient.get("seeds"), (211, 233), "coefficient seeds"
    )
    _exact_sequence(
        coefficient.get("virtual_ranks"), (4,), "coefficient ranks"
    )
    _exact_sequence(
        coefficient.get("topologies"),
        ("ring", "two_group_hierarchical"),
        "coefficient topologies",
    )
    _exact_sequence(
        coefficient.get("controller_horizons"),
        (4,),
        "coefficient horizons",
    )
    _exact_sequence(
        coefficient.get("workloads"),
        COEFFICIENT_WORKLOADS,
        "coefficient workloads",
    )
    profiles = coefficient.get("coefficient_profiles")
    require(
        isinstance(profiles, list) and len(profiles) == 5,
        "coefficient profiles are missing",
    )
    expected_overrides = {
        "default": {},
        "communication-heavy": {
            "fallback_routed_byte_weight": 4,
            "fallback_message_weight": 4,
            "fallback_migration_byte_weight": 4,
        },
        "metadata-heavy": {"fallback_metadata_byte_weight": 4},
        "conversion-averse": {"fallback_conversion_byte_weight": 4},
        "imbalance-heavy": {"fallback_rank_imbalance_weight": 4},
    }
    observed_profiles: list[str] = []
    for profile_value in profiles:
        profile = _mapping(profile_value, "coefficient profile")
        name = profile.get("name")
        require(
            isinstance(name, str) and name in expected_overrides,
            "coefficient profile name is invalid",
        )
        overrides = _mapping(
            profile.get("overrides"), f"{name} coefficient overrides"
        )
        require(
            overrides == expected_overrides[name],
            f"{name}: coefficient overrides differ",
        )
        merged = {**base, **overrides}
        _validate_policy_coefficients(merged, label=name)
        observed_profiles.append(name)
    require(
        tuple(observed_profiles) == COEFFICIENT_PROFILES,
        "coefficient profile order differs",
    )

    interpretation = _mapping(
        config.get("interpretation_contract"),
        "interpretation contract",
    )
    require(
        interpretation.get("ownership_residual_scope")
        == EXPECTED_RESIDUAL_SCOPE
        and interpretation.get("random_scope")
        == (
            "new random runs excluded after the sealed measured probe; "
            "only the existing primary b8 random anchor may be summarized"
        )
        and "not a performance-optimal oracle"
        in str(interpretation.get("role_mismatch_definition", "")),
        "interpretation boundary differs",
    )


def load_config(path: Path) -> dict[str, Any]:
    value = load_json(path)
    require(isinstance(value, dict), "robustness config must be an object")
    validate_config(value)
    return value


def workload_map(config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {record["name"]: dict(record) for record in config["workloads"]}


def coefficient_profiles(
    config: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    base = dict(config["runner"]["base_policy_coefficients"])
    return {
        record["name"]: {**base, **record["overrides"]}
        for record in config["coefficient_sensitivity"][
            "coefficient_profiles"
        ]
    }


@dataclasses.dataclass(frozen=True)
class RobustnessTask:
    phase: str
    coefficient_profile: str
    workload: str
    role: str
    expected_conversion: bool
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

    def campaign_task(self) -> campaign.CampaignTask:
        return campaign.CampaignTask(
            workload=self.workload,
            role=self.role,
            qubits=self.qubits,
            depth=self.depth,
            generator_rule=self.generator_rule,
            generator_depth_argument=self.generator_depth_argument,
            generator_layers=self.generator_layers,
            generator_epoch_length=self.generator_epoch_length,
            generator_gate_count=self.generator_gate_count,
            generator_gate_count_minimum=self.generator_gate_count_minimum,
            generator_gate_count_maximum=self.generator_gate_count_maximum,
            seed=self.seed,
            precision=self.precision,
            block_bits=self.block_bits,
            ranks=self.ranks,
            active_qubits=self.active_qubits,
            epochs=self.epochs,
            topologies=self.topologies,
            controller_horizons=self.controller_horizons,
            timing_mode=self.timing_mode,
            task_id=self.task_id,
        )


def _make_task(
    *,
    phase: str,
    coefficient_profile: str,
    matrix: Mapping[str, Any],
    definition: Mapping[str, Any],
    seed: int,
    block_bits: int,
    ranks: int,
) -> RobustnessTask:
    workload = definition["name"]
    active_qubits = min(int(matrix["qubits"]), definition["active_qubits"])
    if workload == "monomial-local-mixing-hybrid":
        active_qubits = min(
            active_qubits, int(matrix["qubits"]) - block_bits
        )
    generator = campaign.generator_geometry(
        workload,
        int(matrix["qubits"]),
        int(definition["requested_depth"]),
        seed,
        active_qubits=active_qubits,
        epochs=int(definition["epochs"]),
        definition=definition,
    )
    coordinate = {
        "experiment": EXPERIMENT,
        "phase": phase,
        "coefficient_profile": coefficient_profile,
        "workload": workload,
        "qubits": matrix["qubits"],
        "depth": definition["requested_depth"],
        "seed": seed,
        "precision": matrix["precision"],
        "block_bits": block_bits,
        "ranks": ranks,
        "topologies": matrix["topologies"],
        "controller_horizons": matrix["controller_horizons"],
    }
    digest = hashlib.sha256(canonical_bytes(coordinate)).hexdigest()[:24]
    prefix = "b" if phase == "block_sensitivity" else "c"
    return RobustnessTask(
        phase=phase,
        coefficient_profile=coefficient_profile,
        workload=workload,
        role=definition["role"],
        expected_conversion=definition["expected_conversion"],
        qubits=matrix["qubits"],
        depth=definition["requested_depth"],
        generator_rule=generator["generator_rule"],
        generator_depth_argument=generator["generator_depth_argument"],
        generator_layers=generator["generator_layers"],
        generator_epoch_length=generator["generator_epoch_length"],
        generator_gate_count=generator["generator_gate_count"],
        generator_gate_count_minimum=generator[
            "generator_gate_count_minimum"
        ],
        generator_gate_count_maximum=generator[
            "generator_gate_count_maximum"
        ],
        seed=seed,
        precision=matrix["precision"],
        block_bits=block_bits,
        ranks=ranks,
        active_qubits=active_qubits,
        epochs=definition["epochs"],
        topologies=tuple(matrix["topologies"]),
        controller_horizons=tuple(matrix["controller_horizons"]),
        timing_mode=matrix["timing_mode"],
        task_id=f"robust-{prefix}-{digest}",
    )


def expand_schedule(config: Mapping[str, Any]) -> list[RobustnessTask]:
    definitions = workload_map(config)
    tasks: list[RobustnessTask] = []
    block = config["block_sensitivity"]
    for workload in block["workloads"]:
        for seed in block["seeds"]:
            for block_bits in block["block_bits"]:
                for ranks in block["virtual_ranks"]:
                    tasks.append(
                        _make_task(
                            phase="block_sensitivity",
                            coefficient_profile="default",
                            matrix=block,
                            definition=definitions[workload],
                            seed=seed,
                            block_bits=block_bits,
                            ranks=ranks,
                        )
                    )
    coefficient = config["coefficient_sensitivity"]
    for workload in coefficient["workloads"]:
        for seed in coefficient["seeds"]:
            for profile in coefficient["coefficient_profiles"]:
                for ranks in coefficient["virtual_ranks"]:
                    tasks.append(
                        _make_task(
                            phase="coefficient_sensitivity",
                            coefficient_profile=profile["name"],
                            matrix=coefficient,
                            definition=definitions[workload],
                            seed=seed,
                            block_bits=coefficient["block_bits"],
                            ranks=ranks,
                        )
                    )
    require(
        len(tasks) == 110,
        "frozen robustness schedule must contain 110 semantic tasks",
    )
    require(
        len({task.task_id for task in tasks}) == len(tasks),
        "robustness task IDs are not unique",
    )
    require(
        sum(task.phase == "block_sensitivity" for task in tasks) == 60
        and sum(
            task.phase == "coefficient_sensitivity" for task in tasks
        )
        == 50,
        "robustness phase task cardinality differs",
    )
    return tasks


def task_config_digest(
    config_sha256: str, task: RobustnessTask
) -> str:
    return canonical_digest(
        {
            "campaign_config_sha256": config_sha256,
            "experiment": EXPERIMENT,
            "task": task.identity(),
        }
    )


def task_command(
    task: RobustnessTask,
    *,
    binary: Path,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    controller_version: str,
    policy_coefficients: Mapping[str, Any],
) -> list[str]:
    return campaign.task_command(
        task.campaign_task(),
        binary=binary,
        source_digest=source_digest,
        build_digest=build_digest,
        binary_digest=binary_digest,
        config_digest=config_digest,
        controller_version=controller_version,
        policy_coefficients=policy_coefficients,
    )


def _nonnegative_integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0,
        f"{label} must be a nonnegative integer",
    )
    return value


def validate_semantic_rows(
    path: Path, task: RobustnessTask
) -> dict[str, Any]:
    replay_conversions: dict[tuple[str, int], list[int]] = {}
    replay_metrics: dict[tuple[str, int], dict[str, int]] = {}
    violation_totals = {field: 0 for field in ZERO_VIOLATION_FIELDS}
    exactness_failures = 0
    support_mismatch_total = 0
    row_count = 0
    for row in campaign.stream_jsonl(path):
        row_count += 1
        require(
            row.get("exactness_pass") is True,
            f"{task.task_id}: exactness failure",
        )
        exactness_failures += int(row["exactness_pass"] is not True)
        support_mismatch_total += _nonnegative_integer(
            row.get("support_mismatch_count"),
            f"{task.task_id}/support_mismatch_count",
        )
        for field in ZERO_VIOLATION_FIELDS:
            violation_totals[field] += _nonnegative_integer(
                row.get(field), f"{task.task_id}/{field}"
            )
        replay = (
            str(row["topology_digest"]),
            int(row["controller_horizon"]),
        )
        metrics = replay_metrics.setdefault(
            replay,
            {
                "certified_policy_state_traffic_bytes": 0,
                "certified_policy_messages": 0,
                "fallback_policy_state_traffic_bytes": 0,
                "fallback_policy_messages": 0,
                "full_replica_state_traffic_bytes": 0,
                "dense_static_exchange_equivalent_bytes": 0,
            },
        )
        state_traffic = sum(
            _nonnegative_integer(
                row.get(field), f"{task.task_id}/{field}"
            )
            for field in (
                "policy_routed_bytes",
                "policy_migration_bytes",
                "policy_replica_bytes",
                "sparse_to_dense_conversion_bytes",
            )
        )
        message_count = _nonnegative_integer(
            row.get("policy_message_count"),
            f"{task.task_id}/policy_message_count",
        )
        policy = row.get("policy")
        if policy == "certified_orbit_ownership":
            metrics["certified_policy_state_traffic_bytes"] += (
                state_traffic
            )
            metrics["certified_policy_messages"] += message_count
        elif policy == "sparse_to_dense_fallback":
            metrics["fallback_policy_state_traffic_bytes"] += state_traffic
            metrics["fallback_policy_messages"] += message_count
        elif policy == "full_replica_sparse":
            metrics["full_replica_state_traffic_bytes"] += state_traffic
        elif policy == "dense_static_range_partition":
            metrics["dense_static_exchange_equivalent_bytes"] += (
                _nonnegative_integer(
                    row.get("dense_static_equivalent_bytes"),
                    f"{task.task_id}/dense_static_equivalent_bytes",
                )
            )
        if (
            policy == "sparse_to_dense_fallback"
            and row.get("converted_to_dense") is True
        ):
            replay_conversions.setdefault(replay, []).append(
                int(row["epoch_index"])
            )
    require(row_count > 0, f"{task.task_id}: no semantic rows")
    require(
        exactness_failures == 0
        and support_mismatch_total == 0
        and all(value == 0 for value in violation_totals.values()),
        f"{task.task_id}: semantic violation gate failed",
    )
    expected_replays = {
        (topology, horizon)
        for topology in task.topologies
        for horizon in task.controller_horizons
    }
    first_conversion_epochs: dict[str, int | None] = {}
    cell_metrics: list[dict[str, Any]] = []
    conversion_count = 0
    for replay in sorted(expected_replays):
        require(
            replay in replay_metrics,
            f"{task.task_id}: replay metrics are missing for {replay}",
        )
        epochs = replay_conversions.get(replay, [])
        require(
            len(epochs) <= 1,
            f"{task.task_id}: fallback converted more than once in {replay}",
        )
        conversion_count += len(epochs)
        key = f"{replay[0]}|h{replay[1]}"
        first_conversion_epochs[key] = epochs[0] if epochs else None
        observed_conversion = bool(epochs)
        cell_metrics.append(
            {
                "topology": replay[0],
                "controller_horizon": replay[1],
                "observed_conversion": observed_conversion,
                "first_conversion_epoch": epochs[0] if epochs else None,
                "expected_conversion": task.expected_conversion,
                "role_mismatch":
                    observed_conversion != task.expected_conversion,
                **replay_metrics[replay],
            }
        )
    return {
        "row_count": row_count,
        "exactness_failures": exactness_failures,
        "support_mismatch_total": support_mismatch_total,
        "zero_violation_totals": violation_totals,
        "conversion_count": conversion_count,
        "first_conversion_epochs": first_conversion_epochs,
        "cell_metrics": cell_metrics,
        "role_mismatch_count": sum(
            (epoch is not None) != task.expected_conversion
            for epoch in first_conversion_epochs.values()
        ),
        "role_mismatch_scope":
            "frozen expected role; not a performance-optimal oracle",
    }


def validate_task_output(
    path: Path,
    task: RobustnessTask,
    *,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    policy_coefficients: Mapping[str, Any],
    controller_version: str,
) -> dict[str, Any]:
    try:
        coverage = campaign.validate_task_rows(
            path,
            task.campaign_task(),
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            policy_coefficients=policy_coefficients,
            controller_version=controller_version,
        )
    except campaign.CampaignError as error:
        raise RobustnessError(str(error)) from error
    semantic = validate_semantic_rows(path, task)
    require(
        semantic["row_count"] == coverage["row_count"],
        f"{task.task_id}: semantic/coverage row counts differ",
    )
    return {**coverage, **semantic}


def _safe_record_path(root: Path, record: Mapping[str, Any]) -> Path:
    relative = record.get("path")
    require(
        isinstance(relative, str)
        and relative
        and not Path(relative).is_absolute()
        and ".." not in Path(relative).parts,
        "evidence record path is unsafe",
    )
    path = root / relative
    require(path.is_file(), f"evidence file is missing: {relative}")
    require(
        record.get("bytes") == path.stat().st_size
        and record.get("sha256") == sha256_file(path),
        f"evidence file changed: {relative}",
    )
    return path


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _next_failure_directory(
    output_dir: Path, task_id: str
) -> Path:
    root = output_dir / "raw/failures" / task_id
    attempt = 1
    while (root / f"attempt-{attempt:04d}").exists():
        attempt += 1
    return root / f"attempt-{attempt:04d}"


def run_task(
    output_dir: Path,
    task: RobustnessTask,
    *,
    command: Sequence[str],
    environment: Mapping[str, str],
    timeout: int,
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
        require(resume, f"task exists without --resume: {task.task_id}")
        require(
            metadata_path.is_file(),
            f"partial canonical task evidence: {task.task_id}",
        )
        metadata = load_json(metadata_path)
        require(
            isinstance(metadata, dict)
            and metadata.get("status") == "pass"
            and metadata.get("task") == task.identity()
            and metadata.get("command") == list(command)
            and metadata.get("command_digest")
            == canonical_digest(list(command)),
            f"resume task identity differs: {task.task_id}",
        )
        _safe_record_path(output_dir, metadata["evidence"])
        _safe_record_path(output_dir, metadata["stderr"])
        return metadata

    staging_root = output_dir / "raw/.staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f"{task.task_id}-", dir=staging_root)
    )
    stdout_path = staging / "stdout.jsonl"
    stderr_path = staging / "stderr.txt"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        result = campaign.run_captured(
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
        failed_stdout = staging / "stdout.failed.jsonl"
        os.replace(stdout_path, failed_stdout)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": status,
            "task": task.identity(),
            "command": list(command),
            "command_shell_escaped": shlex.join(command),
            "command_digest": canonical_digest(list(command)),
            "environment": dict(campaign.ENVIRONMENT),
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "elapsed_ns": result.elapsed_ns,
            "stdout": _file_record(failed_stdout, staging),
            "stderr": _file_record(stderr_path, staging),
        }
        atomic_json(staging / "task.json", metadata)
        failure = _next_failure_directory(output_dir, task.task_id)
        failure.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, failure)
        raise RobustnessError(
            f"{task.task_id}: orbitscale-run {status}; "
            f"retained at {failure.relative_to(output_dir)}"
        )

    validation = validate_task_output(
        stdout_path,
        task,
        source_digest=source_digest,
        build_digest=build_digest,
        binary_digest=binary_digest,
        config_digest=config_digest,
        policy_coefficients=policy_coefficients,
        controller_version=controller_version,
    )
    evidence_path = staging / "evidence.jsonl.gz"
    campaign.deterministic_gzip(stdout_path, evidence_path)
    stdout_path.unlink()
    evidence = {
        "path": f"raw/cells/{task.task_id}/evidence.jsonl.gz",
        "bytes": evidence_path.stat().st_size,
        "sha256": sha256_file(evidence_path),
        "compression": "gzip-mtime-zero",
        **validation,
    }
    stderr_record = {
        "path": f"raw/cells/{task.task_id}/stderr.txt",
        "bytes": stderr_path.stat().st_size,
        "sha256": sha256_file(stderr_path),
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "status": "pass",
        "task": task.identity(),
        "task_digest": canonical_digest(task.identity()),
        "command": list(command),
        "command_shell_escaped": shlex.join(command),
        "command_digest": canonical_digest(list(command)),
        "environment": dict(campaign.ENVIRONMENT),
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "elapsed_ns": result.elapsed_ns,
        "evidence": evidence,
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
    require(paths, "raw robustness inventory is empty")
    files = [_file_record(path, output_dir) for path in paths]
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "files": files,
        "inventory_digest": canonical_digest(files),
    }


def verify_inventory(
    output_dir: Path, inventory: Mapping[str, Any]
) -> None:
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "raw robustness inventory identity differs",
    )
    files = inventory.get("files")
    require(
        isinstance(files, list) and files,
        "raw robustness inventory files are missing",
    )
    observed: set[str] = set()
    for value in files:
        record = _mapping(value, "raw inventory record")
        _safe_record_path(output_dir, record)
        relative = str(record["path"])
        require(
            relative not in observed,
            "raw robustness inventory path is duplicated",
        )
        observed.add(relative)
    actual = {
        path.relative_to(output_dir).as_posix()
        for path in (output_dir / "raw").rglob("*")
        if path.is_file() and ".staging" not in path.parts
    }
    require(
        observed == actual,
        "raw robustness inventory does not exhaust raw evidence",
    )
    require(
        inventory.get("inventory_digest") == canonical_digest(files),
        "raw robustness inventory digest differs",
    )


def _verify_manifest_digest(manifest: Mapping[str, Any]) -> None:
    unsigned = dict(manifest)
    observed = unsigned.pop("manifest_digest", None)
    require(
        observed == canonical_digest(unsigned),
        "sealed robustness manifest digest differs",
    )


def verify_sealed_manifest(
    output_dir: Path,
    *,
    config_sha256: str,
    binary_sha256: str,
    runner_sha256: str,
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed robustness manifest is missing")
    manifest = load_json(manifest_path)
    require(
        isinstance(manifest, dict),
        "sealed robustness manifest is invalid",
    )
    _verify_manifest_digest(manifest)
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("config", {}).get("sha256") == config_sha256
        and manifest.get("build", {}).get("binary_sha256")
        == binary_sha256
        and manifest.get("runner", {}).get("sha256") == runner_sha256,
        "sealed robustness manifest identity differs",
    )
    inventory_record = _mapping(
        manifest.get("raw_inventory"), "raw inventory seal"
    )
    inventory_path = _safe_record_path(output_dir, inventory_record)
    inventory = load_json(inventory_path)
    require(
        isinstance(inventory, dict),
        "sealed robustness inventory is invalid",
    )
    verify_inventory(output_dir, inventory)
    return manifest


def _runner_identity(config_path: Path) -> dict[str, Any]:
    helper = Path(campaign.__file__).resolve()
    runner = Path(__file__).resolve()
    return {
        "runner_path": str(runner),
        "runner_bytes": runner.stat().st_size,
        "runner_sha256": sha256_file(runner),
        "campaign_helper_path": str(helper),
        "campaign_helper_bytes": helper.stat().st_size,
        "campaign_helper_sha256": sha256_file(helper),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
    }


def run_campaign(
    *,
    config_path: Path,
    output_dir: Path,
    binary: Path,
    build_dir: Path,
    resume: bool,
    subprocess_timeout: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    binary = binary.resolve()
    build_dir = build_dir.resolve()
    config = load_config(config_path)
    schedule = expand_schedule(config)
    profiles = coefficient_profiles(config)
    config_sha256 = sha256_file(config_path)
    runner_identity = _runner_identity(config_path)
    binary_sha256 = sha256_file(binary)

    if output_dir.exists() and not resume:
        raise RobustnessError(
            f"output directory already exists: {output_dir}"
        )
    if resume and (output_dir / "manifest.json").is_file():
        return verify_sealed_manifest(
            output_dir,
            config_sha256=config_sha256,
            binary_sha256=binary_sha256,
            runner_sha256=runner_identity["runner_sha256"],
        )

    source_identity = campaign.capture_source_identity(REPOSITORY_ROOT)
    build_identity = campaign.capture_build_identity(binary, build_dir)
    platform_before_path = output_dir / "raw/platform-before.json"
    if resume and platform_before_path.is_file():
        platform_before = load_json(platform_before_path)
        require(
            isinstance(platform_before, dict),
            "platform-before identity is invalid",
        )
    else:
        platform_before = campaign.capture_platform_identity()
    timeout = (
        subprocess_timeout
        if subprocess_timeout is not None
        else config["runner"]["subprocess_timeout_seconds"]
    )
    require(
        isinstance(timeout, int)
        and not isinstance(timeout, bool)
        and timeout > 0,
        "effective subprocess timeout is invalid",
    )

    output_dir.mkdir(parents=True, exist_ok=resume)
    lock = output_dir / ".robustness.lock"
    try:
        descriptor = os.open(
            lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
        )
    except FileExistsError as error:
        raise RobustnessError(
            "another robustness campaign process holds the output lock"
        ) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()}\n")
        identities = {
            "source": source_identity,
            "build": build_identity,
            "runner": runner_identity,
            "platform-before": platform_before,
        }
        for name, identity in identities.items():
            write_once_or_verify(
                output_dir / f"raw/{name}.json",
                canonical_bytes(identity),
                resume=resume,
            )
        schedule_records = [task.identity() for task in schedule]
        schedule_content = b"".join(
            canonical_bytes(record) for record in schedule_records
        )
        schedule_path = output_dir / "raw/schedule.jsonl"
        write_once_or_verify(
            schedule_path, schedule_content, resume=resume
        )

        environment = os.environ.copy()
        environment.update(config["runner"]["environment"])
        source_digest = source_identity["source_tree_digest"]
        build_digest = canonical_digest(build_identity)
        binary_digest = "sha256:" + binary_sha256
        task_metadata: list[dict[str, Any]] = []
        for task in schedule:
            coefficients = profiles[task.coefficient_profile]
            config_digest = task_config_digest(config_sha256, task)
            command = task_command(
                task,
                binary=binary,
                source_digest=source_digest,
                build_digest=build_digest,
                binary_digest=binary_digest,
                config_digest=config_digest,
                controller_version=config["runner"][
                    "controller_version"
                ],
                policy_coefficients=coefficients,
            )
            task_metadata.append(
                run_task(
                    output_dir,
                    task,
                    command=command,
                    environment=environment,
                    timeout=timeout,
                    source_digest=source_digest,
                    build_digest=build_digest,
                    binary_digest=binary_digest,
                    config_digest=config_digest,
                    policy_coefficients=coefficients,
                    controller_version=config["runner"][
                        "controller_version"
                    ],
                    resume=resume,
                )
            )

        platform_after_path = output_dir / "raw/platform-after.json"
        if resume and platform_after_path.is_file():
            platform_after = load_json(platform_after_path)
            require(
                isinstance(platform_after, dict),
                "platform-after identity is invalid",
            )
        else:
            platform_after = campaign.capture_platform_identity()
            write_once_or_verify(
                platform_after_path,
                canonical_bytes(platform_after),
                resume=resume,
            )

        inventory = build_inventory(output_dir)
        inventory_path = output_dir / "raw-inventory.json"
        if inventory_path.exists():
            require(
                resume,
                "raw robustness inventory exists without --resume",
            )
            require(
                load_json(inventory_path) == inventory,
                "resume raw robustness inventory differs",
            )
        else:
            atomic_json(inventory_path, inventory)
        verify_inventory(output_dir, inventory)

        block_tasks = [
            metadata
            for metadata in task_metadata
            if metadata["task"]["phase"] == "block_sensitivity"
        ]
        coefficient_tasks = [
            metadata
            for metadata in task_metadata
            if metadata["task"]["phase"] == "coefficient_sensitivity"
        ]
        expected_cells = sum(
            len(metadata["task"]["topologies"])
            * len(metadata["task"]["controller_horizons"])
            for metadata in task_metadata
        )
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": "sealed",
            "created_at_utc": utc_now(),
            "purpose": config["purpose"],
            "config": {
                "path": str(config_path),
                "sha256": config_sha256,
                "canonical_digest": canonical_digest(config),
            },
            "runner": {
                "path": runner_identity["runner_path"],
                "sha256": runner_identity["runner_sha256"],
                "helper_path": runner_identity["campaign_helper_path"],
                "helper_sha256": runner_identity[
                    "campaign_helper_sha256"
                ],
                "identity_path": "raw/runner.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/runner.json"
                ),
            },
            "source": {
                "git_commit": source_identity["git_commit"],
                "source_tree_digest": source_digest,
                "identity_path": "raw/source.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/source.json"
                ),
            },
            "build": {
                "binary_path": str(binary),
                "binary_sha256": binary_sha256,
                "binary_digest": binary_digest,
                "build_digest": build_digest,
                "identity_path": "raw/build.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/build.json"
                ),
            },
            "platform": {
                "observation_scope":
                    "before/after endpoint snapshots only",
                "before": {
                    "identity_path": "raw/platform-before.json",
                    "identity_sha256": sha256_file(
                        output_dir / "raw/platform-before.json"
                    ),
                    "identity_digest": canonical_digest(platform_before),
                },
                "after": {
                    "identity_path": "raw/platform-after.json",
                    "identity_sha256": sha256_file(platform_after_path),
                    "identity_digest": canonical_digest(platform_after),
                },
            },
            "primary_anchor": config["primary_anchor"],
            "excluded_random_reason": config[
                "excluded_random_reason"
            ],
            "interpretation_contract": config[
                "interpretation_contract"
            ],
            "execution": {
                "environment": dict(campaign.ENVIRONMENT),
                "controller_version": config["runner"][
                    "controller_version"
                ],
                "network_time_scope": "not_measured",
                "traffic_scope":
                    "emulated_semantic_state_bytes_and_messages",
                "timing_scope": config["timing_scope"],
                "subprocess_timeout_seconds": timeout,
                "semantic_tasks": len(task_metadata),
                "block_sensitivity_tasks": len(block_tasks),
                "coefficient_sensitivity_tasks": len(coefficient_tasks),
                "expected_policy_cells": expected_cells,
                "expected_policy_rows": sum(
                    metadata["evidence"]["row_count"]
                    for metadata in task_metadata
                ),
                "semantic_execution_count": sum(
                    metadata["semantic_execution_count"]
                    for metadata in task_metadata
                ),
                "coefficient_profiles": profiles,
                "zero_violation_fields": list(ZERO_VIOLATION_FIELDS),
            },
            "schedule": {
                **_file_record(schedule_path, output_dir),
                "task_count": len(schedule),
                "schedule_digest": canonical_digest(schedule_records),
            },
            "tasks": task_metadata,
            "raw_inventory": {
                "path": "raw-inventory.json",
                "bytes": inventory_path.stat().st_size,
                "sha256": sha256_file(inventory_path),
                "inventory_digest": inventory["inventory_digest"],
                "files": len(inventory["files"]),
            },
        }
        manifest["manifest_digest"] = canonical_digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        return manifest
    except campaign.CampaignError as error:
        raise RobustnessError(str(error)) from error
    finally:
        if lock.exists():
            lock.unlink()


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run and seal the bounded OrbitScale b/coefficient robustness "
            "campaign. Physical network time is not measured."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument(
        "--print-schedule",
        action="store_true",
        help="validate and print the frozen schedule without execution",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        config = load_config(arguments.config.resolve())
        if arguments.print_schedule:
            schedule = expand_schedule(config)
            for task in schedule:
                print(
                    json.dumps(
                        task.identity(),
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            print(
                "run_orbitscale_robustness: "
                f"{len(schedule)} tasks; random excluded: "
                f"{config['excluded_random_reason']}",
                file=os.sys.stderr,
            )
            return 0
        require(
            arguments.output_dir is not None,
            "--output-dir is required unless --print-schedule is used",
        )
        manifest = run_campaign(
            config_path=arguments.config,
            output_dir=arguments.output_dir,
            binary=arguments.binary,
            build_dir=arguments.build_dir,
            resume=arguments.resume,
            subprocess_timeout=arguments.timeout_seconds,
        )
        print(
            "OrbitScale robustness campaign sealed: "
            f"{manifest['manifest_digest']}; "
            f"{manifest['execution']['semantic_tasks']} tasks; "
            "network_time=not_measured",
            file=os.sys.stderr,
        )
        return 0
    except (RobustnessError, OSError, ValueError) as error:
        print(
            f"run_orbitscale_robustness: error: {error}",
            file=os.sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
