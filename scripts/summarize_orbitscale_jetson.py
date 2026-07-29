#!/usr/bin/env python3
"""Validate and summarize a sealed OrbitScale Jetson campaign.

The analysis is intentionally fail closed.  It accepts only a complete sealed
raw inventory, reconstructs every preregistered task and replay cell, and
streams JSONL (including gzip) without rewriting the raw evidence.  All traffic
is labelled as emulated semantic traffic; no value is interpreted as network
time or multi-node speedup.
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
if str(SCRIPT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))

import run_orbitscale_jetson as campaign  # noqa: E402
import orbitscale_statistics as statistics  # noqa: E402


POLICIES = campaign.POLICIES
CERTIFIED_POLICY = "certified_orbit_ownership"
REPLICA_POLICY = "full_replica_sparse"
DENSE_POLICY = "dense_static_range_partition"
FALLBACK_POLICY = "sparse_to_dense_fallback"
TOLERANCES = {"fp32": 2.0e-5, "fp64": 2.0e-12}
PAIRED_STATISTIC_CSV_FIELDS = (
    "paired_cell_count",
    "paired_cell_bootstrap_confidence_level",
    "paired_cell_bootstrap_method",
    "paired_cell_bootstrap_random_generator",
    "paired_cell_bootstrap_random_seed",
    "paired_cell_bootstrap_resamples",
    "paired_cell_ratio_to_full_replica_status",
    "paired_cell_ratio_to_full_replica_total_count",
    "paired_cell_ratio_to_full_replica_defined_count",
    "paired_cell_ratio_to_full_replica_undefined_count",
    "paired_cell_ratio_to_full_replica_undefined_cells",
    "paired_cell_ratio_to_full_replica_median",
    "paired_cell_ratio_to_full_replica_minimum",
    "paired_cell_ratio_to_full_replica_maximum",
    "paired_cell_ratio_to_full_replica_ci_lower",
    "paired_cell_ratio_to_full_replica_ci_upper",
    "paired_cell_ratio_to_dense_static_status",
    "paired_cell_ratio_to_dense_static_total_count",
    "paired_cell_ratio_to_dense_static_defined_count",
    "paired_cell_ratio_to_dense_static_undefined_count",
    "paired_cell_ratio_to_dense_static_undefined_cells",
    "paired_cell_ratio_to_dense_static_median",
    "paired_cell_ratio_to_dense_static_minimum",
    "paired_cell_ratio_to_dense_static_maximum",
    "paired_cell_ratio_to_dense_static_ci_lower",
    "paired_cell_ratio_to_dense_static_ci_upper",
)

SUM_FIELDS = (
    "policy_routed_bytes",
    "policy_migration_bytes",
    "policy_replica_bytes",
    "sparse_to_dense_conversion_bytes",
    "dense_static_equivalent_bytes",
    "policy_message_count",
    "policy_migration_count",
    "metadata_bytes",
    "rank_imbalance_time_ns",
    "local_kernel_time_ns",
    "controller_time_ns",
    "communication_bytes",
    "total_charged_bytes",
    "total_charged_time_ns",
)
PEAK_FIELDS = ("sparse_to_dense_simultaneous_peak_bytes",)
PREDICTED_COST_FIELDS = (
    "routed_bytes",
    "messages",
    "migration_bytes",
    "rank_imbalance_units",
    "metadata_bytes",
    "conversion_bytes",
    "routed_cost",
    "message_cost",
    "migration_cost",
    "rank_imbalance_cost",
    "metadata_cost",
    "conversion_cost",
    "total_cost",
)
OBSERVATION_SUM_FIELDS = (
    "input_active_blocks",
    "output_active_blocks",
    "support_created_blocks",
    "support_deleted_blocks",
    "support_churn_blocks",
    "complete_orbit_count",
    "complete_orbit_members",
    "nonempty_input_members",
    "cross_owner_orbits",
    "cross_owner_input_members",
)
FAULT_COUNTER_FIELDS = (
    "delayed_messages",
    "deduplicated_routes",
    "deduplicated_execution_requests",
    "deduplicated_acknowledgements",
    "rejected_phase_messages",
    "rejected_stale_messages",
    "rejected_wrong_version_messages",
    "rejected_checksum_messages",
    "rejected_wrong_block_messages",
    "rejected_incomplete_directory_lookups",
    "rejected_support_directory_mismatches",
    "retryable_aborts",
    "migration_retries",
)
FORBIDDEN_CLAIM_FIELDS = (
    "network_time_ns",
    "physical_network_time_ns",
    "mpi_speedup",
    "distributed_scaling",
)
REQUIRED_ROW_FIELDS = {
    "schema_version",
    "schema_name",
    "evidence_digest",
    "run_id",
    "source_digest",
    "build_digest",
    "binary_digest",
    "config_digest",
    "circuit_digest",
    "semantic_trace_digest",
    "workload_name",
    "seed",
    "precision",
    "num_qubits",
    "block_bits",
    "virtual_rank_count",
    "topology_digest",
    "controller_horizon",
    "controller_version",
    "coefficient_digest",
    "uniform_remote_distance_cost",
    "ring_hop_distance_cost",
    "hierarchy_intra_group_distance_cost",
    "hierarchy_inter_group_distance_cost",
    "timing_scope",
    "policy",
    "epoch_index",
    "input_generation",
    "output_generation",
    "controller_decision",
    "controller_reason",
    "dense_before",
    "dense_after",
    "converted_to_dense",
    "fallback_epoch",
    "fallback_generation",
    "external_target_mask",
    "fallback_sparse_epochs_considered",
    "fallback_dense_epochs_considered",
    "fallback_sparse_representation_bytes",
    "fallback_dense_representation_bytes",
    "relative_l2",
    "max_absolute_error",
    "squared_fidelity",
    "support_mismatch_count",
    "exactness_pass",
    *SUM_FIELDS,
    *PEAK_FIELDS,
    *OBSERVATION_SUM_FIELDS,
    *FAULT_COUNTER_FIELDS,
    *campaign.POLICY_COEFFICIENTS.keys(),
}


def require(condition: bool, message: str) -> None:
    campaign.require(condition, message)


def _safe_relative(root: Path, value: Any, label: str) -> Path:
    require(isinstance(value, str) and value, f"{label}: path is invalid")
    relative = Path(value)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"{label}: unsafe relative path",
    )
    return root / relative


def _nonnegative_number(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0,
        f"{label}: expected a finite nonnegative number",
    )
    return float(value)


def _nonnegative_integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0,
        f"{label}: expected a nonnegative integer",
    )
    return value


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    if denominator <= 0:
        return None
    value = float(numerator) / float(denominator)
    require(math.isfinite(value), "traffic ratio is non-finite")
    return value


def _blank_policy_totals() -> dict[str, int | float]:
    return {
        **{field: 0 for field in SUM_FIELDS},
        **{field: 0 for field in OBSERVATION_SUM_FIELDS},
        **{field: 0 for field in PEAK_FIELDS},
        "row_count": 0,
        "active_orbit_state_traffic_bytes": 0,
        "policy_state_traffic_bytes": 0,
    }


def _add_policy_totals(
    target: dict[str, int | float], source: Mapping[str, Any]
) -> None:
    for field in SUM_FIELDS + OBSERVATION_SUM_FIELDS:
        target[field] += source[field]
    for field in PEAK_FIELDS:
        target[field] = max(target[field], source[field])
    target["row_count"] += source.get("row_count", 1)


def _finish_policy_totals(value: dict[str, int | float]) -> None:
    active = value["policy_routed_bytes"] + value["policy_migration_bytes"]
    value["active_orbit_state_traffic_bytes"] = active
    value["policy_state_traffic_bytes"] = (
        active
        + value["policy_replica_bytes"]
        + value["sparse_to_dense_conversion_bytes"]
    )


def _verify_manifest_digest(manifest: Mapping[str, Any]) -> None:
    unsigned = dict(manifest)
    observed = unsigned.pop("manifest_digest", None)
    require(
        observed == campaign.canonical_digest(unsigned),
        "sealed manifest digest differs",
    )


def _load_campaign(
    root: Path,
    config: Mapping[str, Any],
    config_path: Path,
    *,
    expected_profile: str | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    manifest_value = campaign.load_json(root / "manifest.json")
    require(isinstance(manifest_value, dict), "campaign manifest is invalid")
    manifest: dict[str, Any] = manifest_value
    _verify_manifest_digest(manifest)
    profile = manifest.get("profile")
    require(
        isinstance(profile, str) and profile in config["profiles"],
        "manifest profile is invalid",
    )
    if expected_profile is not None:
        require(profile == expected_profile, f"expected {expected_profile} campaign")
    require(
        manifest.get("schema_version") == campaign.SCHEMA_VERSION
        and manifest.get("experiment") == campaign.EXPERIMENT
        and manifest.get("predecessor_evidence")
        == campaign.PREDECESSOR_EVIDENCE
        and manifest.get("status") == "sealed",
        "campaign manifest identity/status differs",
    )
    require(
        manifest.get("config", {}).get("sha256")
        == campaign.sha256_file(config_path)
        and manifest.get("config", {}).get("canonical_digest")
        == campaign.canonical_digest(config),
        "campaign/config identity differs",
    )
    require(
        manifest.get("execution", {}).get("network_time_scope")
        == "not_measured"
        and manifest.get("execution", {}).get("traffic_scope")
        == "emulated_semantic_state_bytes_and_messages",
        "campaign timing/traffic scope differs",
    )
    platform_seal = manifest.get("platform")
    require(
        isinstance(platform_seal, dict)
        and platform_seal.get("observation_scope")
        == "before/after endpoint snapshots, not continuous "
        "temperature/clock/throttle monitoring",
        "platform endpoint scope differs",
    )
    for endpoint in ("before", "after"):
        record = platform_seal.get(endpoint)
        require(
            isinstance(record, dict),
            f"platform {endpoint} endpoint seal is missing",
        )
        path = _safe_relative(
            root,
            record.get("identity_path"),
            f"platform {endpoint} identity",
        )
        identity = campaign.load_json(path)
        require(
            isinstance(identity, dict)
            and record.get("identity_sha256")
            == campaign.sha256_file(path)
            and record.get("identity_digest")
            == campaign.canonical_digest(identity)
            and identity.get("temperature_clock_throttle_scope")
            == "observed_endpoint_snapshot_not_continuous_monitoring",
            f"platform {endpoint} endpoint identity differs",
        )
    require(
        manifest.get("execution", {}).get("policy_coefficients")
        == config["runner"]["policy_coefficients"]
        and manifest.get("execution", {}).get(
            "policy_coefficients_digest"
        )
        == campaign.canonical_digest(
            config["runner"]["policy_coefficients"]
        ),
        "campaign policy coefficient seal differs",
    )
    require(
        manifest.get("execution", {}).get("policy_definitions")
        == config["runner"]["policy_definitions"]
        == campaign.POLICY_DEFINITIONS
        and manifest.get("execution", {}).get("policy_definitions_digest")
        == campaign.canonical_digest(campaign.POLICY_DEFINITIONS),
        "campaign policy baseline/action definition seal differs",
    )
    require(
        manifest.get("execution", {}).get("generator_rules")
        == campaign.GENERATOR_RULES
        and manifest.get("execution", {}).get("generator_rules_digest")
        == campaign.canonical_digest(campaign.GENERATOR_RULES),
        "campaign workload generator rule seal differs",
    )
    require(
        manifest.get("execution", {}).get("fault_gate")
        == campaign.FAULT_GATE
        and manifest.get("execution", {}).get("fault_gate_digest")
        == campaign.canonical_digest(campaign.FAULT_GATE),
        "campaign deterministic fault gate seal differs",
    )

    inventory_record = manifest.get("raw_inventory")
    require(isinstance(inventory_record, dict), "raw inventory seal is missing")
    inventory_path = _safe_relative(
        root, inventory_record.get("path"), "raw inventory"
    )
    require(
        inventory_path.is_file()
        and inventory_record.get("sha256")
        == campaign.sha256_file(inventory_path),
        "raw inventory file changed",
    )
    inventory_value = campaign.load_json(inventory_path)
    require(isinstance(inventory_value, dict), "raw inventory is invalid")
    campaign.verify_inventory(root, inventory_value)
    require(
        inventory_record.get("inventory_digest")
        == inventory_value.get("inventory_digest"),
        "manifest/raw inventory digest differs",
    )
    ctest_gate = manifest.get("ctest_gate")
    require(isinstance(ctest_gate, dict), "focused CTest gate is missing")
    raw_ctest_gate = campaign.load_json(root / "raw/ctest/ctest.json")
    require(
        raw_ctest_gate == ctest_gate
        and ctest_gate.get("status") == "pass"
        and ctest_gate.get("test_names")
        == config["runner"]["ctest_names"],
        "focused CTest fault/correctness gate differs",
    )
    campaign._validate_existing_record(root, ctest_gate["stdout"])
    campaign._validate_existing_record(root, ctest_gate["stderr"])

    schedule = campaign.expand_schedule(config, profile)
    expected_tasks = {task.task_id: task for task in schedule}
    require(
        manifest.get("execution", {}).get("semantic_tasks") == len(schedule),
        "manifest semantic task count differs",
    )
    expected_bundle_count = sum(
        len(task.topologies) * len(task.controller_horizons)
        for task in schedule
    )
    require(
        manifest.get("execution", {}).get("expected_policy_cells")
        == expected_bundle_count,
        "manifest replay bundle count differs",
    )

    schedule_rows = list(campaign.stream_jsonl(root / "raw/schedule.jsonl"))
    require(
        schedule_rows == [task.identity() for task in schedule],
        "raw deterministic schedule differs",
    )
    manifest_cells = manifest.get("cells")
    require(isinstance(manifest_cells, list), "manifest cells are missing")
    observed_cells: dict[str, dict[str, Any]] = {}
    for cell in manifest_cells:
        require(isinstance(cell, dict), "manifest cell is invalid")
        task_identity = cell.get("task")
        require(isinstance(task_identity, dict), "cell task identity is missing")
        task_id = task_identity.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id in expected_tasks
            and task_id not in observed_cells,
            "manifest cell task ID is unexpected or duplicated",
        )
        task = expected_tasks[task_id]
        require(
            task_identity == task.identity()
            and cell.get("task_digest")
            == campaign.canonical_digest(task.identity())
            and cell.get("status") == "pass"
            and cell.get("semantic_execution_count") == 1
            and cell.get("network_time_scope") == "not_measured",
            f"{task_id}: cell seal differs",
        )
        metadata_path = root / "raw/cells" / task_id / "task.json"
        metadata = campaign.load_json(metadata_path)
        require(metadata == cell, f"{task_id}: task metadata/manifest differs")
        evidence = cell.get("evidence")
        require(isinstance(evidence, dict), f"{task_id}: evidence record missing")
        campaign._validate_existing_record(root, evidence)
        observed_cells[task_id] = cell
    require(
        set(observed_cells) == set(expected_tasks),
        "sealed campaign is missing or adds scheduled tasks",
    )
    return {
        "root": root,
        "manifest": manifest,
        "profile": profile,
        "schedule": schedule,
        "tasks": expected_tasks,
        "cells": observed_cells,
        "inventory": inventory_value,
    }


def _row_identity_checks(
    row: Mapping[str, Any],
    task: campaign.CampaignTask,
    bundle: Mapping[str, Any],
    expected_config_digest: str,
) -> None:
    missing = REQUIRED_ROW_FIELDS - row.keys()
    require(not missing, f"{task.task_id}: row fields missing: {sorted(missing)}")
    require(
        row["schema_version"] == campaign.SCHEMA_VERSION
        and row["schema_name"] == campaign.EVIDENCE_SCHEMA_NAME,
        f"{task.task_id}: evidence schema differs",
    )
    matrix = len(task.topologies) > 1 or len(task.controller_horizons) > 1
    expected_run_id = task.task_id
    bound_config_digest = expected_config_digest
    if matrix:
        expected_run_id = campaign.bind_matrix_cell_identity(
            campaign.MATRIX_RUN_ID_DOMAIN,
            task.task_id,
            row["topology_digest"],
            row["controller_horizon"],
        )
        bound_config_digest = campaign.bind_matrix_cell_identity(
            campaign.MATRIX_CONFIG_ID_DOMAIN,
            expected_config_digest,
            row["topology_digest"],
            row["controller_horizon"],
        )
    require(
        row["run_id"] == expected_run_id
        and row["workload_name"] == task.workload
        and row["seed"] == task.seed
        and row["precision"] == task.precision
        and row["num_qubits"] == task.qubits
        and row["block_bits"] == task.block_bits
        and row["virtual_rank_count"] == task.ranks,
        f"{task.task_id}: evidence/task identity differs",
    )
    manifest = bundle["manifest"]
    require(
        row["source_digest"] == manifest["source"]["source_tree_digest"]
        and row["build_digest"] == manifest["build"]["build_digest"]
        and row["binary_digest"]
        == "sha256:" + manifest["build"]["binary_sha256"]
        and row["config_digest"] == bound_config_digest,
        f"{task.task_id}: row provenance differs",
    )
    require(
        row["topology_digest"] in task.topologies
        and row["controller_horizon"] in task.controller_horizons
        and row["policy"] in POLICIES,
        f"{task.task_id}: unexpected replay coordinate",
    )
    coefficients = manifest["execution"]["policy_coefficients"]
    require(
        row["controller_version"].split("|", 1)[0]
        == manifest["execution"]["controller_version"]
        and row["coefficient_digest"]
        == campaign.coefficient_digest(
            coefficients,
            row["controller_horizon"],
            row["topology_digest"],
        )
        and row["uniform_remote_distance_cost"]
        == coefficients["uniform_remote_distance_cost"]
        and row["ring_hop_distance_cost"]
        == coefficients["ring_hop_distance_cost"]
        and row["hierarchy_intra_group_distance_cost"]
        == coefficients["hierarchy_intra_group_distance_cost"]
        and row["hierarchy_inter_group_distance_cost"]
        == coefficients["hierarchy_inter_group_distance_cost"]
        and all(
            row.get(field) == value
            for field, value in coefficients.items()
        ),
        f"{task.task_id}: controller coefficient provenance differs",
    )
    require(
        not any(field in row for field in FORBIDDEN_CLAIM_FIELDS),
        f"{task.task_id}: forbidden network/scaling claim",
    )
    expected_scope = (
        "local_virtual_rank_orbit_kernel_steady_clock_only"
        if task.timing_mode == "measured"
        else "excluded_deterministic_zero"
    )
    require(
        row["timing_scope"] == expected_scope,
        f"{task.task_id}: timing scope differs",
    )


def _validate_accounting(row: Mapping[str, Any], task_id: str) -> None:
    for field in SUM_FIELDS + PEAK_FIELDS + OBSERVATION_SUM_FIELDS:
        if field.endswith("_time_ns") and not isinstance(row[field], int):
            _nonnegative_number(row[field], f"{task_id}/{field}")
        else:
            _nonnegative_integer(row[field], f"{task_id}/{field}")
    expected_communication = (
        row["policy_routed_bytes"]
        + row["policy_migration_bytes"]
        + row["policy_replica_bytes"]
        + row["sparse_to_dense_conversion_bytes"]
    )
    require(
        row["communication_bytes"] == expected_communication,
        f"{task_id}: communication component accounting differs",
    )
    require(
        row["total_charged_bytes"]
        == row["communication_bytes"] + row["metadata_bytes"],
        f"{task_id}: total charged byte accounting differs",
    )
    require(
        row["total_charged_time_ns"]
        == row["local_kernel_time_ns"]
        + row["controller_time_ns"]
        + row["rank_imbalance_time_ns"],
        f"{task_id}: total charged time accounting differs",
    )


def _validate_exactness_shape(row: Mapping[str, Any], task_id: str) -> bool:
    tolerance = TOLERANCES[row["precision"]]
    relative = _nonnegative_number(row["relative_l2"], f"{task_id}/relative_l2")
    maximum = _nonnegative_number(
        row["max_absolute_error"], f"{task_id}/max_absolute_error"
    )
    fidelity = _nonnegative_number(
        row["squared_fidelity"], f"{task_id}/squared_fidelity"
    )
    mismatch = _nonnegative_integer(
        row["support_mismatch_count"], f"{task_id}/support_mismatch_count"
    )
    require(
        isinstance(row["exactness_pass"], bool),
        f"{task_id}: exactness_pass is not Boolean",
    )
    computed = (
        relative <= tolerance
        and maximum <= tolerance
        and fidelity >= 1.0 - 10.0 * tolerance
        and mismatch == 0
    )
    require(
        row["exactness_pass"] == computed,
        f"{task_id}: exactness_pass disagrees with raw metrics",
    )
    return computed


def _analyze_task(
    bundle: Mapping[str, Any],
    task: campaign.CampaignTask,
    config_sha256: str,
    zero_fields: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata = bundle["cells"][task.task_id]
    evidence_path = _safe_relative(
        bundle["root"],
        metadata["evidence"].get("path"),
        f"{task.task_id} evidence",
    )
    expected_config_digest = campaign.canonical_digest(
        {
            "campaign_config_sha256": config_sha256,
            "profile": bundle["profile"],
            "task": task.identity(),
        }
    )
    cell_totals: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    fallback_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
    coverage = campaign.PolicyCoverage()
    circuit_digests: set[str] = set()
    semantic_digests: set[str] = set()
    evidence_digests_by_replay: dict[tuple[str, int], set[str]] = {}
    correctness = {
        "rows": 0,
        "exactness_failures": 0,
        "support_mismatch_total": 0,
        "zero_counter_failures": 0,
        "zero_counter_totals": {
            field: 0 for field in tuple(zero_fields) + FAULT_COUNTER_FIELDS
        },
    }
    for row in campaign.stream_jsonl(evidence_path):
        _row_identity_checks(row, task, bundle, expected_config_digest)
        _validate_accounting(row, task.task_id)
        epoch = _nonnegative_integer(
            row["epoch_index"], f"{task.task_id}/epoch_index"
        )
        replay = (row["topology_digest"], row["controller_horizon"])
        coverage.add(
            replay,
            epoch,
            row["policy"],
            context=task.task_id,
        )
        policy_totals = cell_totals.setdefault(
            replay, {policy: _blank_policy_totals() for policy in POLICIES}
        )[row["policy"]]
        _add_policy_totals(policy_totals, row)
        if row["policy"] == FALLBACK_POLICY:
            fallback_rows.setdefault(replay, []).append(dict(row))

        correctness["rows"] += 1
        exact = _validate_exactness_shape(row, task.task_id)
        if not exact:
            correctness["exactness_failures"] += 1
        correctness["support_mismatch_total"] += row["support_mismatch_count"]
        for field in correctness["zero_counter_totals"]:
            value = _nonnegative_integer(
                row.get(field), f"{task.task_id}/{field}"
            )
            correctness["zero_counter_totals"][field] += value
            if value != 0:
                correctness["zero_counter_failures"] += 1
        circuit_digests.add(row["circuit_digest"])
        semantic_digests.add(row["semantic_trace_digest"])
        evidence_digest = row["evidence_digest"]
        require(
            isinstance(evidence_digest, str) and evidence_digest,
            f"{task.task_id}: evidence digest is invalid",
        )
        evidence_digests_by_replay.setdefault(replay, set()).add(
            evidence_digest
        )

    expected_replays = {
        (topology, horizon)
        for topology in task.topologies
        for horizon in task.controller_horizons
    }
    coverage_summary = coverage.validate(
        expected_replays, context=task.task_id
    )
    epoch_count = coverage_summary.epoch_count
    replay_evidence_digests: dict[tuple[str, int], str] = {}
    for replay in sorted(expected_replays):
        replay_digests = evidence_digests_by_replay.get(replay, set())
        require(
            len(replay_digests) == 1,
            f"{task.task_id}: replay evidence digest is not stable in {replay}",
        )
        replay_evidence_digests[replay] = next(iter(replay_digests))
    expected_rows = len(expected_replays) * epoch_count * len(POLICIES)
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
    require(
        correctness["rows"] == expected_rows
        and coverage_summary.row_count == expected_rows
        and metadata["evidence"].get("row_count") == expected_rows
        and metadata["evidence"].get("epoch_count")
        == epoch_count
        and metadata["evidence"].get("matrix_cell_count")
        == len(expected_replays),
        f"{task.task_id}: row cardinality seal differs",
    )
    require(
        len(circuit_digests) == 1
        and len(semantic_digests) == 1
        and metadata["evidence"].get("circuit_digest")
        == next(iter(circuit_digests))
        and metadata["evidence"].get("semantic_trace_digest")
        == next(iter(semantic_digests)),
        f"{task.task_id}: circuit/semantic identity differs",
    )
    require(
        len(set(replay_evidence_digests.values())) == len(expected_replays)
        and metadata["evidence"].get("evidence_digest_count")
        == len(expected_replays),
        f"{task.task_id}: replay evidence digest cardinality seal differs",
    )

    cells: list[dict[str, Any]] = []
    for topology, horizon in sorted(expected_replays):
        policies = cell_totals[(topology, horizon)]
        for value in policies.values():
            _finish_policy_totals(value)
        certified = policies[CERTIFIED_POLICY]
        replica = policies[REPLICA_POLICY]
        dense = policies[DENSE_POLICY]
        numerator = certified["policy_state_traffic_bytes"]
        replica_denominator = replica["policy_state_traffic_bytes"]
        dense_denominator = dense["dense_static_equivalent_bytes"]
        cells.append(
            {
                "task_id": task.task_id,
                "workload": task.workload,
                "role": task.role,
                "seed": task.seed,
                "qubits": task.qubits,
                "depth": task.depth,
                "generator_rule": task.generator_rule,
                "generator_depth_argument":
                    task.generator_depth_argument,
                "generator_layers": task.generator_layers,
                "generator_epoch_length": task.generator_epoch_length,
                "generator_gate_count": task.generator_gate_count,
                "generator_gate_count_minimum":
                    task.generator_gate_count_minimum,
                "generator_gate_count_maximum":
                    task.generator_gate_count_maximum,
                "actual_generator_gate_count":
                    epoch_count,
                "precision": task.precision,
                "block_bits": task.block_bits,
                "virtual_ranks": task.ranks,
                "topology": topology,
                "controller_horizon": horizon,
                "epoch_count": epoch_count,
                "policy_totals": policies,
                "certified_active_orbit_state_traffic_bytes":
                    certified["active_orbit_state_traffic_bytes"],
                "certified_policy_state_traffic_bytes": numerator,
                "full_replica_sparse_state_traffic_bytes":
                    replica_denominator,
                "dense_static_exchange_equivalent_bytes": dense_denominator,
                "ratio_to_full_replica": _ratio(
                    numerator, replica_denominator
                ),
                "ratio_to_dense_static": _ratio(
                    numerator, dense_denominator
                ),
                "fallback_rows": sorted(
                    fallback_rows[(topology, horizon)],
                    key=lambda row: row["epoch_index"],
                ),
            }
        )
    correctness["pass"] = (
        correctness["exactness_failures"] == 0
        and correctness["support_mismatch_total"] == 0
        and correctness["zero_counter_failures"] == 0
    )
    return cells, correctness


def _merge_correctness(parts: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    result = {
        "rows": 0,
        "exactness_failures": 0,
        "support_mismatch_total": 0,
        "zero_counter_failures": 0,
        "zero_counter_totals": {},
    }
    for part in parts:
        for field in (
            "rows",
            "exactness_failures",
            "support_mismatch_total",
            "zero_counter_failures",
        ):
            result[field] += part[field]
        for field, value in part["zero_counter_totals"].items():
            result["zero_counter_totals"][field] = (
                result["zero_counter_totals"].get(field, 0) + value
            )
    result["pass"] = (
        result["exactness_failures"] == 0
        and result["support_mismatch_total"] == 0
        and result["zero_counter_failures"] == 0
    )
    return result


def analyze_campaign(
    bundle: Mapping[str, Any], config: Mapping[str, Any], config_path: Path
) -> dict[str, Any]:
    zero_fields = tuple(config["decision_rule"]["required_zero_violation_fields"])
    config_sha256 = campaign.sha256_file(config_path)
    cells: list[dict[str, Any]] = []
    correctness_parts: list[dict[str, Any]] = []
    for task in bundle["schedule"]:
        task_cells, correctness = _analyze_task(
            bundle, task, config_sha256, zero_fields
        )
        cells.extend(task_cells)
        correctness_parts.append(correctness)
    require(
        len(cells)
        == bundle["manifest"]["execution"]["expected_policy_cells"],
        "analyzed replay cell count differs",
    )
    return {
        "cells": cells,
        "correctness": _merge_correctness(correctness_parts),
    }


def _paired_cell_identity(cell: Mapping[str, Any]) -> dict[str, Any]:
    task_id = str(cell["task_id"])
    seed = int(cell["seed"])
    virtual_ranks = int(cell["virtual_ranks"])
    topology = str(cell["topology"])
    controller_horizon = int(cell["controller_horizon"])
    return {
        "identity":
            f"task={task_id};seed={seed};ranks={virtual_ranks};"
            f"topology={topology};horizon={controller_horizon}",
        "task_id": task_id,
        "seed": seed,
        "virtual_ranks": virtual_ranks,
        "topology": topology,
        "controller_horizon": controller_horizon,
    }


def _paired_ratio_statistics(
    cells: Sequence[Mapping[str, Any]],
    denominator_field: str,
) -> dict[str, Any]:
    defined = [
        cell for cell in cells if cell[denominator_field] > 0
    ]
    undefined = [
        cell for cell in cells if cell[denominator_field] <= 0
    ]
    undefined_cells = sorted(
        (_paired_cell_identity(cell) for cell in undefined),
        key=lambda identity: (
            identity["task_id"],
            identity["seed"],
            identity["virtual_ranks"],
            identity["topology"],
            identity["controller_horizon"],
        ),
    )
    common = {
        "status":
            "all_undefined"
            if not defined
            else "partially_defined"
            if undefined
            else "defined",
        "total_cell_count": len(cells),
        "defined_cell_count": len(defined),
        "undefined_cell_count": len(undefined),
        "undefined_cells": undefined_cells,
        "undefined_condition": "denominator_not_strictly_positive",
        "denominator_field": denominator_field,
        "descriptive_statistics_scope":
            "denominator_positive_cells_only",
    }
    if not defined:
        return {
            **common,
            "bootstrap_95_percent_ci": None,
            "effect": "ratio",
            "effect_definition": "left_over_right",
            "maximum": None,
            "median": None,
            "minimum": None,
            "pair_count": 0,
            "pairing": "same_index_experiment_cell",
        }

    result = statistics.paired_ratio_summary(
        (
            cell["certified_policy_state_traffic_bytes"]
            for cell in defined
        ),
        (cell[denominator_field] for cell in defined),
    )
    require(
        result["pair_count"] == len(defined),
        "paired traffic statistic defined-cell count differs",
    )
    return {**result, **common}


def _aggregate_families(
    cells: Sequence[Mapping[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for cell in cells:
        family = groups.setdefault(
            cell["workload"],
            {
                "workload": cell["workload"],
                "role": cell["role"],
                "cell_count": 0,
                "certified_active_orbit_state_traffic_bytes": 0,
                "certified_policy_state_traffic_bytes": 0,
                "full_replica_sparse_state_traffic_bytes": 0,
                "dense_static_exchange_equivalent_bytes": 0,
                "policy_totals": {
                    policy: _blank_policy_totals() for policy in POLICIES
                },
                "_seeds": {},
                "_cell_ratios": [],
                "_cell_ratios_by_seed": {},
                "_generator_geometries": set(),
            },
        )
        seed = family["_seeds"].setdefault(
            cell["seed"],
            {
                "seed": cell["seed"],
                "cell_count": 0,
                "certified_active_orbit_state_traffic_bytes": 0,
                "certified_policy_state_traffic_bytes": 0,
                "full_replica_sparse_state_traffic_bytes": 0,
                "dense_static_exchange_equivalent_bytes": 0,
            },
        )
        for target in (family, seed):
            target["cell_count"] += 1
            for field in (
                "certified_active_orbit_state_traffic_bytes",
                "certified_policy_state_traffic_bytes",
                "full_replica_sparse_state_traffic_bytes",
                "dense_static_exchange_equivalent_bytes",
            ):
                target[field] += cell[field]
        for policy in POLICIES:
            _add_policy_totals(
                family["policy_totals"][policy],
                cell["policy_totals"][policy],
            )
        cell_ratio = {
            "task_id": cell["task_id"],
            "seed": cell["seed"],
            "virtual_ranks": cell["virtual_ranks"],
            "topology": cell["topology"],
            "controller_horizon": cell["controller_horizon"],
            "certified_policy_state_traffic_bytes":
                cell["certified_policy_state_traffic_bytes"],
            "full_replica_sparse_state_traffic_bytes":
                cell["full_replica_sparse_state_traffic_bytes"],
            "dense_static_exchange_equivalent_bytes":
                cell["dense_static_exchange_equivalent_bytes"],
            "ratio_to_full_replica": cell["ratio_to_full_replica"],
            "ratio_to_dense_static": cell["ratio_to_dense_static"],
        }
        family["_cell_ratios"].append(cell_ratio)
        family["_cell_ratios_by_seed"].setdefault(
            cell["seed"], []
        ).append(cell_ratio)
        family["_generator_geometries"].add(
            (
                cell["qubits"],
                cell["depth"],
                cell["generator_rule"],
                cell["generator_depth_argument"],
                cell["generator_layers"],
                cell["generator_epoch_length"],
                cell["generator_gate_count"],
                cell["generator_gate_count_minimum"],
                cell["generator_gate_count_maximum"],
                cell["actual_generator_gate_count"],
            )
        )

    result: list[dict[str, Any]] = []
    for workload in sorted(groups):
        family = groups[workload]
        for policy in POLICIES:
            _finish_policy_totals(family["policy_totals"][policy])
        seed_values = []
        cell_ratios_by_seed = family.pop("_cell_ratios_by_seed")
        for seed in sorted(family.pop("_seeds").values(), key=lambda row: row["seed"]):
            seed["ratio_to_full_replica"] = _ratio(
                seed["certified_policy_state_traffic_bytes"],
                seed["full_replica_sparse_state_traffic_bytes"],
            )
            seed["ratio_to_dense_static"] = _ratio(
                seed["certified_policy_state_traffic_bytes"],
                seed["dense_static_exchange_equivalent_bytes"],
            )
            matching_cells = cell_ratios_by_seed[seed["seed"]]
            seed["worst_cell_ratio_to_full_replica"] = (
                max(
                    value["ratio_to_full_replica"]
                    for value in matching_cells
                    if value["ratio_to_full_replica"] is not None
                )
                if matching_cells
                and all(
                    value["ratio_to_full_replica"] is not None
                    for value in matching_cells
                )
                else None
            )
            seed["worst_cell_ratio_to_dense_static"] = (
                max(
                    value["ratio_to_dense_static"]
                    for value in matching_cells
                    if value["ratio_to_dense_static"] is not None
                )
                if matching_cells
                and all(
                    value["ratio_to_dense_static"] is not None
                    for value in matching_cells
                )
                else None
            )
            seed["all_cells_pass"] = bool(matching_cells) and all(
                value["ratio_to_full_replica"] is not None
                and value["ratio_to_dense_static"] is not None
                and value["ratio_to_full_replica"] <= threshold
                and value["ratio_to_dense_static"] <= threshold
                for value in matching_cells
            )
            seed_values.append(seed)
        family["per_seed"] = seed_values
        family["ratio_to_full_replica"] = _ratio(
            family["certified_policy_state_traffic_bytes"],
            family["full_replica_sparse_state_traffic_bytes"],
        )
        family["ratio_to_dense_static"] = _ratio(
            family["certified_policy_state_traffic_bytes"],
            family["dense_static_exchange_equivalent_bytes"],
        )
        cell_ratios = family.pop("_cell_ratios")
        family["paired_cell_ratio_statistics"] = {
            "analysis_unit":
                "preregistered_seed_rank_topology_horizon_replay_cell",
            "pair_count": len(cell_ratios),
            "ratio_to_full_replica": _paired_ratio_statistics(
                cell_ratios,
                "full_replica_sparse_state_traffic_bytes",
            ),
            "ratio_to_dense_static": _paired_ratio_statistics(
                cell_ratios,
                "dense_static_exchange_equivalent_bytes",
            ),
        }
        family["generator_geometries"] = [
            {
                "qubits": geometry[0],
                "requested_depth": geometry[1],
                "generator_rule": geometry[2],
                "generator_depth_argument": geometry[3],
                "generator_layers": geometry[4],
                "generator_epoch_length": geometry[5],
                "generator_gate_count": geometry[6],
                "generator_gate_count_minimum": geometry[7],
                "generator_gate_count_maximum": geometry[8],
                "actual_generator_gate_count": geometry[9],
            }
            for geometry in sorted(
                family.pop("_generator_geometries"),
                key=lambda value: (
                    value[0],
                    value[1],
                    value[2],
                    value[3],
                    -1 if value[4] is None else value[4],
                    -1 if value[5] is None else value[5],
                    -1 if value[6] is None else value[6],
                    -1 if value[7] is None else value[7],
                    -1 if value[8] is None else value[8],
                    value[9],
                ),
            )
        ]
        family["worst_cell_ratio_to_full_replica"] = (
            max(
                value["ratio_to_full_replica"]
                for value in cell_ratios
                if value["ratio_to_full_replica"] is not None
            )
            if cell_ratios
            and all(
                value["ratio_to_full_replica"] is not None
                for value in cell_ratios
            )
            else None
        )
        family["worst_cell_ratio_to_dense_static"] = (
            max(
                value["ratio_to_dense_static"]
                for value in cell_ratios
                if value["ratio_to_dense_static"] is not None
            )
            if cell_ratios
            and all(
                value["ratio_to_dense_static"] is not None
                for value in cell_ratios
            )
            else None
        )
        family["worst_seed_ratio_to_full_replica"] = (
            max(
                seed["ratio_to_full_replica"]
                for seed in seed_values
                if seed["ratio_to_full_replica"] is not None
            )
            if seed_values
            and all(
                seed["ratio_to_full_replica"] is not None
                for seed in seed_values
            )
            else None
        )
        family["worst_seed_ratio_to_dense_static"] = (
            max(
                seed["ratio_to_dense_static"]
                for seed in seed_values
                if seed["ratio_to_dense_static"] is not None
            )
            if seed_values
            and all(
                seed["ratio_to_dense_static"] is not None
                for seed in seed_values
            )
            else None
        )
        family["traffic_gate_scope"] = (
            "every preregistered seed/rank/topology/horizon cell"
        )
        family["traffic_gate_pass"] = bool(
            cell_ratios
            and seed_values
            and all(seed["all_cells_pass"] for seed in seed_values)
        )
        result.append(family)
    return result


def _predicted_cost(
    row: Mapping[str, Any], prefix: str
) -> dict[str, int] | None:
    nested = row.get(prefix)
    if isinstance(nested, dict):
        if not all(field in nested for field in PREDICTED_COST_FIELDS):
            return None
        return {
            field: _nonnegative_integer(nested[field], f"{prefix}.{field}")
            for field in PREDICTED_COST_FIELDS
        }
    flat_names = {
        field: f"{prefix}_{field}" for field in PREDICTED_COST_FIELDS
    }
    if not all(name in row for name in flat_names.values()):
        return None
    return {
        field: _nonnegative_integer(row[name], name)
        for field, name in flat_names.items()
    }


def _representation_footprint(
    row: Mapping[str, Any], coefficients: Mapping[str, Any]
) -> tuple[int, int, list[str]]:
    precision_bytes = {"fp32": 8, "fp64": 16}
    precision = row.get("precision")
    require(
        precision in precision_bytes,
        "fallback representation precision is invalid",
    )
    qubits = _nonnegative_integer(row.get("num_qubits"), "num_qubits")
    block_bits = _nonnegative_integer(row.get("block_bits"), "block_bits")
    require(
        block_bits <= qubits,
        "fallback representation block geometry is invalid",
    )
    active_blocks = _nonnegative_integer(
        row.get("input_active_blocks"), "input_active_blocks"
    )
    complete_orbits = _nonnegative_integer(
        row.get("complete_orbit_count"), "complete_orbit_count"
    )
    block_bytes = (1 << block_bits) * precision_bytes[precision]
    logical_blocks = 1 << (qubits - block_bits)
    sparse_bytes = (
        active_blocks * block_bytes
        + active_blocks * coefficients["metadata_bytes_per_block"]
        + complete_orbits * coefficients["metadata_bytes_per_orbit"]
    )
    dense_bytes = logical_blocks * block_bytes
    observed_sparse = _nonnegative_integer(
        row.get("fallback_sparse_representation_bytes"),
        "fallback_sparse_representation_bytes",
    )
    observed_dense = _nonnegative_integer(
        row.get("fallback_dense_representation_bytes"),
        "fallback_dense_representation_bytes",
    )
    errors: list[str] = []
    if observed_sparse != sparse_bytes:
        errors.append("sparse representation footprint differs")
    if observed_dense != dense_bytes:
        errors.append("dense representation footprint differs")
    return sparse_bytes, dense_bytes, errors


def _cost_proof_errors(
    row: Mapping[str, Any], coefficients: Mapping[str, Any]
) -> list[str]:
    errors: list[str] = []
    sparse = _predicted_cost(row, "predicted_sparse_current_cost")
    dense = _predicted_cost(row, "predicted_dense_suffix_cost")
    if sparse is None or dense is None:
        return ["full sparse and dense predicted-cost records are unavailable"]
    weights = {
        "routed": coefficients["fallback_routed_byte_weight"],
        "message": coefficients["fallback_message_weight"],
        "migration": coefficients["fallback_migration_byte_weight"],
        "rank_imbalance": coefficients[
            "fallback_rank_imbalance_weight"
        ],
        "metadata": coefficients["fallback_metadata_byte_weight"],
        "conversion": coefficients["fallback_conversion_byte_weight"],
    }
    raw_names = {
        "routed": "routed_bytes",
        "message": "messages",
        "migration": "migration_bytes",
        "rank_imbalance": "rank_imbalance_units",
        "metadata": "metadata_bytes",
        "conversion": "conversion_bytes",
    }
    for label, raw in raw_names.items():
        cost = f"{label}_cost"
        if sparse[cost] != sparse[raw] * weights[label]:
            errors.append(f"sparse {label} weighted cost differs")
        if dense[cost] != dense[raw] * weights[label]:
            errors.append(f"dense {label} weighted cost differs")
    cost_fields = (
        "routed_cost",
        "message_cost",
        "migration_cost",
        "rank_imbalance_cost",
        "metadata_cost",
        "conversion_cost",
    )
    if sparse["total_cost"] != sum(sparse[field] for field in cost_fields):
        errors.append("sparse predicted total differs from six-term sum")
    if dense["total_cost"] != sum(dense[field] for field in cost_fields):
        errors.append("dense predicted total differs from six-term sum")
    sparse_representation, dense_representation, footprint_errors = (
        _representation_footprint(row, coefficients)
    )
    errors.extend(footprint_errors)
    reason = row.get("fallback_reason")
    guard = row.get("fallback_density_guard_passed")
    expected_savings = (
        sparse["total_cost"] - dense["total_cost"]
        if sparse["total_cost"] > dense["total_cost"]
        else 0
    )
    if not isinstance(guard, bool):
        errors.append("fallback density guard result is unavailable")
        expected_reason = None
    elif not guard:
        expected_reason = "density_guard_blocked"
    elif sparse_representation >= dense_representation:
        expected_reason = "sparse_representation_not_smaller"
    elif sparse["total_cost"] <= dense["total_cost"]:
        expected_reason = "sparse_cost_not_higher"
    else:
        expected_reason = "cost_advantage"
    if expected_reason == "cost_advantage" and (
        expected_savings < coefficients["fallback_minimum_savings"]
    ):
        expected_reason = "dense_savings_below_minimum"
    elif expected_reason == "cost_advantage":
        expected_reason = "dense_cost_lower"
    savings = _nonnegative_integer(
        row.get("predicted_fallback_savings"),
        "predicted_fallback_savings",
    )
    if savings != expected_savings:
        errors.append("predicted fallback savings differs from cost delta")
    if expected_reason is not None and reason != expected_reason:
        errors.append(
            f"typed fallback reason {reason!r} differs from "
            f"{expected_reason!r}"
        )
    if expected_reason is not None and (
        row.get("converted_to_dense")
        is not (
            expected_reason
            in {
                "dense_cost_lower",
                "sparse_representation_not_smaller",
            }
        )
    ):
        errors.append("conversion decision disagrees with predicted-cost proof")
    candidates = row.get("fallback_sparse_candidate_owner_ranks")
    if not (
        isinstance(candidates, list)
        and all(
            isinstance(rank, int)
            and not isinstance(rank, bool)
            and 0 <= rank < row["virtual_rank_count"]
            for rank in candidates
        )
    ):
        errors.append("fallback sparse candidate owners are invalid")
    considered = row.get("fallback_dense_epochs_considered")
    sparse_considered = row.get("fallback_sparse_epochs_considered")
    if not (
        isinstance(considered, int)
        and not isinstance(considered, bool)
        and considered >= 1
        and isinstance(sparse_considered, int)
        and not isinstance(sparse_considered, bool)
        and sparse_considered == considered
    ):
        errors.append("fallback sparse/dense horizon is invalid or asymmetric")
    if not (
        isinstance(row.get("external_target_mask"), int)
        and not isinstance(row["external_target_mask"], bool)
        and row["external_target_mask"] >= 0
    ):
        errors.append("fallback external-target mask is invalid")
    return errors


def _audit_fallback_cell(
    cell: Mapping[str, Any], coefficients: Mapping[str, Any]
) -> dict[str, Any]:
    rows = cell["fallback_rows"]
    sparse_rows = [row for row in rows if row["dense_before"] is False]
    conversions = [row for row in rows if row["converted_to_dense"] is True]
    reasons: list[str] = []
    auditable = bool(sparse_rows) and all(
        "fallback_reason" in row
        and "fallback_density_guard_passed" in row
        and "predicted_fallback_savings" in row
        and "fallback_sparse_candidate_owner_ranks" in row
        and "external_target_mask" in row
        and "fallback_sparse_epochs_considered" in row
        and "fallback_dense_epochs_considered" in row
        and "fallback_sparse_representation_bytes" in row
        and "fallback_dense_representation_bytes" in row
        and _predicted_cost(row, "predicted_sparse_current_cost") is not None
        and _predicted_cost(row, "predicted_dense_suffix_cost") is not None
        for row in sparse_rows
    )
    if not auditable:
        reasons.append(
            "typed footprint and six-term fallback evidence is unavailable"
        )
    else:
        for row in sparse_rows:
            reasons.extend(_cost_proof_errors(row, coefficients))
    if len(conversions) != 1:
        reasons.append(
            f"expected exactly one conversion, observed {len(conversions)}"
        )
    conversion_epoch: int | None = None
    if len(conversions) == 1:
        conversion = conversions[0]
        conversion_epoch = conversion["epoch_index"]
        if not (
            conversion["dense_before"] is False
            and conversion["dense_after"] is True
            and conversion["fallback_epoch"] == conversion_epoch
            and isinstance(conversion["fallback_generation"], int)
            and conversion["controller_decision"] == "convert_sparse_to_dense"
            and conversion["sparse_to_dense_conversion_bytes"] > 0
        ):
            reasons.append(
                "conversion row does not seal an explicit dense handoff"
            )
        for row in rows:
            if row["epoch_index"] < conversion_epoch and (
                row["dense_before"] is not False
                or row["dense_after"] is not False
            ):
                reasons.append("dense state appears before fallback")
                break
            if row["epoch_index"] > conversion_epoch and not (
                row["dense_before"] is True
                and row["dense_after"] is True
                and row["converted_to_dense"] is False
                and row["controller_decision"] == "continue_dense_suffix"
                and row.get("fallback_reason")
                == "one_way_dense_already_committed"
                and row["fallback_epoch"] == conversion_epoch
            ):
                reasons.append("dense suffix is not one-way and explicit")
                break
    return {
        "task_id": cell["task_id"],
        "seed": cell["seed"],
        "virtual_ranks": cell["virtual_ranks"],
        "topology": cell["topology"],
        "controller_horizon": cell["controller_horizon"],
        "conversion_epoch": conversion_epoch,
        "audit_complete": auditable,
        "pass": not reasons,
        "reasons": sorted(set(reasons)),
    }


def audit_fallbacks(
    cells: Sequence[Mapping[str, Any]],
    required_families: Sequence[str],
    coefficients: Mapping[str, Any],
) -> dict[str, Any]:
    cells_by_workload: dict[str, list[Mapping[str, Any]]] = {}
    for cell in cells:
        cells_by_workload.setdefault(cell["workload"], []).append(cell)
    result: dict[str, Any] = {}
    for workload in required_families:
        matching = cells_by_workload.get(workload, [])
        audits = [
            _audit_fallback_cell(cell, coefficients) for cell in matching
        ]
        result[workload] = {
            "cell_count": len(matching),
            "passing_cells": sum(1 for audit in audits if audit["pass"]),
            "audit_complete": bool(audits)
            and all(audit["audit_complete"] for audit in audits),
            "pass": bool(audits) and all(audit["pass"] for audit in audits),
            "cells": audits,
        }
    return result


def _audit_sparse_false_positive_cell(
    cell: Mapping[str, Any], coefficients: Mapping[str, Any]
) -> dict[str, Any]:
    rows = cell["fallback_rows"]
    sparse_rows = [row for row in rows if row["dense_before"] is False]
    required_cost_fields = (
        "fallback_reason",
        "fallback_density_guard_passed",
        "predicted_fallback_savings",
        "fallback_sparse_candidate_owner_ranks",
        "external_target_mask",
        "fallback_sparse_epochs_considered",
        "fallback_dense_epochs_considered",
        "fallback_sparse_representation_bytes",
        "fallback_dense_representation_bytes",
    )
    auditable = bool(rows) and bool(sparse_rows) and all(
        all(field in row for field in required_cost_fields)
        and _predicted_cost(row, "predicted_sparse_current_cost") is not None
        and _predicted_cost(row, "predicted_dense_suffix_cost") is not None
        for row in sparse_rows
    )
    reasons: list[str] = []
    if not auditable:
        reasons.append(
            "typed footprint and six-term fallback evidence is unavailable"
        )
    else:
        for row in sparse_rows:
            reasons.extend(_cost_proof_errors(row, coefficients))
    conversions = [row for row in rows if row["converted_to_dense"] is True]
    if conversions:
        reasons.append(
            f"expected zero conversions, observed {len(conversions)}"
        )
    if any(
        row["dense_before"] is not False
        or row["dense_after"] is not False
        or row["fallback_epoch"] is not None
        or row["fallback_generation"] is not None
        for row in rows
    ):
        reasons.append("sustained-sparse control entered the dense lifecycle")
    return {
        "task_id": cell["task_id"],
        "seed": cell["seed"],
        "virtual_ranks": cell["virtual_ranks"],
        "topology": cell["topology"],
        "controller_horizon": cell["controller_horizon"],
        "conversion_count": len(conversions),
        "audit_complete": auditable,
        "pass": not reasons,
        "reasons": sorted(set(reasons)),
    }


def audit_sparse_false_positives(
    cells: Sequence[Mapping[str, Any]],
    sustained_sparse_families: Sequence[str],
    coefficients: Mapping[str, Any],
) -> dict[str, Any]:
    cells_by_workload: dict[str, list[Mapping[str, Any]]] = {}
    for cell in cells:
        cells_by_workload.setdefault(cell["workload"], []).append(cell)
    result: dict[str, Any] = {}
    for workload in sustained_sparse_families:
        matching = cells_by_workload.get(workload, [])
        audits = [
            _audit_sparse_false_positive_cell(cell, coefficients)
            for cell in matching
        ]
        result[workload] = {
            "cell_count": len(matching),
            "passing_cells": sum(1 for audit in audits if audit["pass"]),
            "audit_complete": bool(audits)
            and all(audit["audit_complete"] for audit in audits),
            "pass": bool(audits) and all(audit["pass"] for audit in audits),
            "cells": audits,
        }
    return result


def _calibration_case_coverage(
    cases: Sequence[Mapping[str, Any]],
    expected_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    expected_by_id: dict[str, Mapping[str, Any]] = {}
    for expected in expected_cases:
        case_id = expected.get("case_id")
        require(
            isinstance(case_id, str)
            and case_id
            and case_id not in expected_by_id,
            "expected calibration case ID is invalid/duplicated",
        )
        expected_by_id[case_id] = expected

    observed_by_id: dict[str, Mapping[str, Any]] = {}
    for case in cases:
        require(isinstance(case, dict), "calibration case is invalid")
        case_id = case.get("case_id")
        require(
            isinstance(case_id, str)
            and case_id
            and case_id not in observed_by_id,
            "calibration case ID is invalid/duplicated",
        )
        require(
            case_id in expected_by_id,
            f"unexpected calibration case: {case_id}",
        )
        expected = expected_by_id[case_id]
        require(
            case.get("kind") == expected.get("kind")
            and case.get("command") == expected.get("command"),
            f"{case_id}: calibration case identity differs",
        )
        require(
            case.get("status")
            in {
                "pass",
                "failed",
                "timeout",
                "device_unavailable",
                "binary_unavailable",
                "invalid_output",
            },
            f"{case_id}: calibration status is invalid",
        )
        observed_by_id[case_id] = case

    missing_case_ids = sorted(expected_by_id.keys() - observed_by_id.keys())
    failed_case_ids = sorted(
        case_id
        for case_id, case in observed_by_id.items()
        if case.get("status") == "failed"
    )
    unavailable_case_ids = sorted(
        case_id
        for case_id, case in observed_by_id.items()
        if case.get("status")
        not in {
            "pass",
            "failed",
        }
    )
    executed_case_count = sum(
        case.get("status") in {"pass", "failed"}
        for case in observed_by_id.values()
    )
    return {
        "expected_case_count": len(expected_by_id),
        "observed_case_count": len(observed_by_id),
        "executed_case_count": executed_case_count,
        "passing_cases": sum(
            case.get("status") == "pass"
            for case in observed_by_id.values()
        ),
        "failed_cases": len(failed_case_ids),
        "failed_case_ids": failed_case_ids,
        "missing_case_ids": missing_case_ids,
        "unavailable_case_ids": unavailable_case_ids,
        "evidence_complete": (
            not missing_case_ids
            and not unavailable_case_ids
            and executed_case_count == len(expected_by_id)
        ),
    }


def _validate_calibration(
    bundle: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    root = bundle["root"]
    metadata = bundle["manifest"].get("local_calibration")
    require(isinstance(metadata, dict), "local calibration metadata is missing")
    raw_metadata = campaign.load_json(root / "raw/calibration/calibration.json")
    require(raw_metadata == metadata, "calibration raw metadata/manifest differs")
    cases = metadata.get("cases")
    require(isinstance(cases, list) and cases, "calibration cases are missing")
    binary_path = bundle["manifest"].get("build", {}).get("binary_path")
    require(
        isinstance(binary_path, str) and binary_path,
        "calibration build path is missing",
    )
    expected_cases = campaign.calibration_commands(
        config,
        bundle["profile"],
        Path(binary_path).parent,
    )
    case_coverage = _calibration_case_coverage(cases, expected_cases)
    merged: dict[str, list[int | float]] = {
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
    for case in cases:
        case_id = case.get("case_id")
        require(
            isinstance(case.get("elapsed_ns"), int)
            and not isinstance(case.get("elapsed_ns"), bool)
            and case["elapsed_ns"] >= 0
            and isinstance(case.get("timed_out"), bool),
            f"{case_id}: calibration process result is invalid",
        )
        status = case["status"]
        returncode = case.get("returncode")
        if status == "pass":
            require(
                returncode == 0 and not case["timed_out"],
                f"{case_id}: passing calibration process result differs",
            )
        elif status == "failed":
            require(
                isinstance(returncode, int)
                and not isinstance(returncode, bool)
                and returncode not in {0, 77}
                and not case["timed_out"],
                f"{case_id}: failed calibration process result differs",
            )
        elif status == "timeout":
            require(
                case["timed_out"],
                f"{case_id}: timeout calibration process result differs",
            )
        elif status == "device_unavailable":
            require(
                returncode == 77 and not case["timed_out"],
                f"{case_id}: device-unavailable process result differs",
            )
        elif status == "binary_unavailable":
            require(
                returncode is None and not case["timed_out"],
                f"{case_id}: binary-unavailable process result differs",
            )
        else:
            require(
                status == "invalid_output"
                and returncode == 0
                and not case["timed_out"],
                f"{case_id}: invalid-output process result differs",
            )
        evidence_path = _safe_relative(
            root, case.get("evidence", {}).get("path"), f"{case_id} evidence"
        )
        campaign._validate_existing_record(root, case["evidence"])
        campaign._validate_existing_record(root, case["stderr"])
        if status == "pass":
            observations = campaign.inspect_calibration_rows(
                evidence_path,
                case.get("kind"),
                metadata.get("power_profile"),
            )
            require(
                observations == case.get("observations"),
                f"{case_id}: calibration observations differ",
            )
            for field in merged:
                merged[field].extend(observations[field])
        else:
            require(
                case.get("observations") is None,
                f"{case_id}: failed calibration has observations",
            )

    recalculated_availability = {
        field: bool(values) for field, values in merged.items()
    }
    recalculated_availability["power_profile"] = (
        metadata.get("power_profile_explicit") is True
    )
    require(
        metadata.get("availability") == recalculated_availability,
        "calibration availability does not match raw rows",
    )
    recalculated_summary = {
        field: {
            "count": len(values),
            "sum": sum(values),
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
        }
        for field, values in merged.items()
    }
    require(
        metadata.get("summary") == recalculated_summary,
        "calibration summary does not match raw rows",
    )
    required = config["runner"]["local_calibration"]["required_separated_fields"]
    all_components_available = (
        all(recalculated_availability.get(field) for field in required)
        and recalculated_availability["power_profile"]
    )
    recalculated_status = (
        "complete"
        if all(recalculated_availability.values())
        and all(case.get("status") == "pass" for case in cases)
        else "incomplete"
    )
    require(
        metadata.get("status") == recalculated_status,
        "calibration status does not match raw cases",
    )
    evidence_complete = (
        case_coverage["evidence_complete"] and all_components_available
    )
    gate_pass = (
        evidence_complete
        and case_coverage["failed_cases"] == 0
    )
    return {
        **case_coverage,
        "complete": gate_pass,
        "gate_pass": gate_pass,
        "case_execution_complete": case_coverage["evidence_complete"],
        "evidence_complete": evidence_complete,
        "status": metadata.get("status"),
        "power_profile": metadata.get("power_profile"),
        "power_profile_explicit": metadata.get("power_profile_explicit"),
        "availability": recalculated_availability,
        "measured": recalculated_summary,
        "scope": metadata.get("scope"),
        "case_count": len(cases),
    }


def _global_policy_totals(
    family_summaries: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, int | float]]:
    result = {policy: _blank_policy_totals() for policy in POLICIES}
    for family in family_summaries:
        for policy in POLICIES:
            _add_policy_totals(result[policy], family["policy_totals"][policy])
    for value in result.values():
        _finish_policy_totals(value)
    return result


def evaluate_decision(
    family_summaries: Sequence[Mapping[str, Any]],
    fallback_audit: Mapping[str, Mapping[str, Any]],
    correctness: Mapping[str, Any],
    *,
    fallback_false_positive_audit: Mapping[str, Mapping[str, Any]],
    calibration_evidence_complete: bool,
    calibration_gate_pass: bool,
    sensitivity_complete: bool = False,
    profile: str,
    ctest_complete: bool = True,
    maximum_traffic_ratio: float = 0.5,
    minimum_passing_families: int = 2,
    sustained_sparse_families: Sequence[str] =
        campaign.SUSTAINED_SPARSE_FAMILIES,
) -> dict[str, Any]:
    completeness_reasons: list[str] = []
    if profile != "evidence-primary":
        completeness_reasons.append(
            "only evidence-primary is eligible for a Jetson go/no-go verdict"
        )
    require(
        not calibration_gate_pass or calibration_evidence_complete,
        "a passing calibration gate requires complete calibration evidence",
    )
    if not calibration_evidence_complete:
        completeness_reasons.append(
            "one or more expected local calibration cases or required "
            "separated components are missing or unavailable"
        )
    if not ctest_complete:
        completeness_reasons.append("the focused correctness CTest gate is incomplete")

    by_name = {family["workload"]: family for family in family_summaries}
    passing_sparse = [
        name
        for name in sustained_sparse_families
        if name in by_name
        and by_name[name].get("traffic_gate_pass") is True
    ]
    fallback_pass = bool(fallback_audit) and all(
        audit.get("pass") is True for audit in fallback_audit.values()
    )
    fallback_auditable = bool(fallback_audit) and all(
        audit.get("audit_complete") is True
        for audit in fallback_audit.values()
    )
    if not fallback_auditable:
        completeness_reasons.append(
            "typed footprint and six-term fallback evidence is unavailable"
        )
    false_positive_pass = bool(fallback_false_positive_audit) and all(
        audit.get("pass") is True
        for audit in fallback_false_positive_audit.values()
    )
    false_positive_auditable = bool(
        fallback_false_positive_audit
    ) and all(
        audit.get("audit_complete") is True
        for audit in fallback_false_positive_audit.values()
    )
    if not false_positive_auditable:
        completeness_reasons.append(
            "sustained-sparse fallback false-positive evidence is unavailable"
        )
    gate_failures: list[str] = []
    if correctness.get("pass") is not True:
        gate_failures.append("semantic exactness or a correctness counter failed")
    if len(passing_sparse) < minimum_passing_families:
        gate_failures.append(
            "fewer than the required sustained-sparse families pass both "
            "traffic thresholds"
        )
    if not fallback_pass:
        gate_failures.append(
            "one or more sparse-to-dense/adversarial families lack a "
            "single explicit one-way fallback"
        )
    if not false_positive_pass:
        gate_failures.append(
            "one or more sustained-sparse families contain a false-positive "
            "dense fallback"
        )
    if calibration_evidence_complete and not calibration_gate_pass:
        gate_failures.append(
            "one or more fully executed local calibration cases failed the "
            "separated local-cost gate"
        )

    if completeness_reasons:
        verdict = "INCOMPLETE"
    elif gate_failures:
        verdict = "NO-GO"
    else:
        verdict = "PASS"
    return {
        "verdict": verdict,
        "completeness_reasons": completeness_reasons,
        "gate_failures": gate_failures,
        "maximum_traffic_ratio": maximum_traffic_ratio,
        "minimum_passing_sustained_sparse_families":
            minimum_passing_families,
        "passing_sustained_sparse_families": passing_sparse,
        "passing_sustained_sparse_family_count": len(passing_sparse),
        "fallback_gate_pass": fallback_pass,
        "fallback_audit_complete": fallback_auditable,
        "fallback_false_positive_gate_pass": false_positive_pass,
        "fallback_false_positive_audit_complete":
            false_positive_auditable,
        "correctness_gate_pass": correctness.get("pass") is True,
        "calibration_evidence_complete": calibration_evidence_complete,
        "local_cost_gate_pass": calibration_gate_pass,
        "sensitivity_robustness_qualifier":
            "COMPLETE" if sensitivity_complete else "NOT_RUN",
    }


def _table_rows(
    families: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family in sorted(families, key=lambda value: value["workload"]):
        paired = family["paired_cell_ratio_statistics"]
        replica = paired["ratio_to_full_replica"]
        dense = paired["ratio_to_dense_static"]
        replica_interval = replica["bootstrap_95_percent_ci"]
        dense_interval = dense["bootstrap_95_percent_ci"]
        intervals = [
            interval
            for interval in (replica_interval, dense_interval)
            if interval is not None
        ]
        if intervals:
            bootstrap_metadata = intervals[0]
            for interval in intervals[1:]:
                for field in (
                    "confidence_level",
                    "method",
                    "random_generator",
                    "random_seed",
                    "resamples",
                ):
                    require(
                        bootstrap_metadata[field] == interval[field],
                        f"{family['workload']}: paired bootstrap metadata "
                        "differs",
                    )
        else:
            bootstrap_metadata = None

        def statistic_value(
            statistic: Mapping[str, Any], field: str
        ) -> Any:
            value = statistic[field]
            return "" if value is None else value

        def interval_value(
            interval: Mapping[str, Any] | None, field: str
        ) -> Any:
            if interval is None:
                return ""
            return interval[field]

        paired_fields = {
            "paired_cell_count": paired["pair_count"],
            "paired_cell_bootstrap_confidence_level":
                interval_value(bootstrap_metadata, "confidence_level"),
            "paired_cell_bootstrap_method":
                interval_value(bootstrap_metadata, "method"),
            "paired_cell_bootstrap_random_generator":
                interval_value(bootstrap_metadata, "random_generator"),
            "paired_cell_bootstrap_random_seed":
                interval_value(bootstrap_metadata, "random_seed"),
            "paired_cell_bootstrap_resamples":
                interval_value(bootstrap_metadata, "resamples"),
            "paired_cell_ratio_to_full_replica_status": replica["status"],
            "paired_cell_ratio_to_full_replica_total_count":
                replica["total_cell_count"],
            "paired_cell_ratio_to_full_replica_defined_count":
                replica["defined_cell_count"],
            "paired_cell_ratio_to_full_replica_undefined_count":
                replica["undefined_cell_count"],
            "paired_cell_ratio_to_full_replica_undefined_cells":
                json.dumps(
                    replica["undefined_cells"],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            "paired_cell_ratio_to_full_replica_median":
                statistic_value(replica, "median"),
            "paired_cell_ratio_to_full_replica_minimum":
                statistic_value(replica, "minimum"),
            "paired_cell_ratio_to_full_replica_maximum":
                statistic_value(replica, "maximum"),
            "paired_cell_ratio_to_full_replica_ci_lower":
                interval_value(replica_interval, "lower"),
            "paired_cell_ratio_to_full_replica_ci_upper":
                interval_value(replica_interval, "upper"),
            "paired_cell_ratio_to_dense_static_status": dense["status"],
            "paired_cell_ratio_to_dense_static_total_count":
                dense["total_cell_count"],
            "paired_cell_ratio_to_dense_static_defined_count":
                dense["defined_cell_count"],
            "paired_cell_ratio_to_dense_static_undefined_count":
                dense["undefined_cell_count"],
            "paired_cell_ratio_to_dense_static_undefined_cells":
                json.dumps(
                    dense["undefined_cells"],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            "paired_cell_ratio_to_dense_static_median":
                statistic_value(dense, "median"),
            "paired_cell_ratio_to_dense_static_minimum":
                statistic_value(dense, "minimum"),
            "paired_cell_ratio_to_dense_static_maximum":
                statistic_value(dense, "maximum"),
            "paired_cell_ratio_to_dense_static_ci_lower":
                interval_value(dense_interval, "lower"),
            "paired_cell_ratio_to_dense_static_ci_upper":
                interval_value(dense_interval, "upper"),
        }
        blank_paired_fields = {
            field: "" for field in PAIRED_STATISTIC_CSV_FIELDS
        }
        for seed in family["per_seed"]:
            rows.append(
                {
                    "scope": "family_seed_traffic",
                    "workload": family["workload"],
                    "role": family["role"],
                    "seed": seed["seed"],
                    "policy": CERTIFIED_POLICY,
                    "generator_geometries": json.dumps(
                        family["generator_geometries"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "cell_count": seed["cell_count"],
                    "row_count": "",
                    "active_orbit_state_traffic_bytes":
                        seed["certified_active_orbit_state_traffic_bytes"],
                    "policy_state_traffic_bytes":
                        seed["certified_policy_state_traffic_bytes"],
                    "full_replica_sparse_state_traffic_bytes":
                        seed["full_replica_sparse_state_traffic_bytes"],
                    "dense_static_exchange_equivalent_bytes":
                        seed["dense_static_exchange_equivalent_bytes"],
                    "ratio_to_full_replica": seed["ratio_to_full_replica"],
                    "ratio_to_dense_static": seed["ratio_to_dense_static"],
                    "worst_cell_ratio_to_full_replica":
                        seed["worst_cell_ratio_to_full_replica"],
                    "worst_cell_ratio_to_dense_static":
                        seed["worst_cell_ratio_to_dense_static"],
                    "all_preregistered_cells_pass":
                        seed["all_cells_pass"],
                    **blank_paired_fields,
                    "metadata_bytes": "",
                    "local_kernel_time_ns": "",
                    "modeled_controller_time_ns": "",
                    "communication_bytes": "",
                }
            )
        for policy in POLICIES:
            totals = family["policy_totals"][policy]
            rows.append(
                {
                    "scope": "family_policy_total",
                    "workload": family["workload"],
                    "role": family["role"],
                    "seed": "",
                    "policy": policy,
                    "generator_geometries": json.dumps(
                        family["generator_geometries"],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "cell_count": family["cell_count"],
                    "row_count": totals["row_count"],
                    "active_orbit_state_traffic_bytes":
                        totals["active_orbit_state_traffic_bytes"],
                    "policy_state_traffic_bytes":
                        totals["policy_state_traffic_bytes"],
                    "full_replica_sparse_state_traffic_bytes":
                        family["full_replica_sparse_state_traffic_bytes"],
                    "dense_static_exchange_equivalent_bytes":
                        family["dense_static_exchange_equivalent_bytes"],
                    "ratio_to_full_replica":
                        family["ratio_to_full_replica"]
                        if policy == CERTIFIED_POLICY
                        else "",
                    "ratio_to_dense_static":
                        family["ratio_to_dense_static"]
                        if policy == CERTIFIED_POLICY
                        else "",
                    "worst_cell_ratio_to_full_replica":
                        family["worst_cell_ratio_to_full_replica"]
                        if policy == CERTIFIED_POLICY
                        else "",
                    "worst_cell_ratio_to_dense_static":
                        family["worst_cell_ratio_to_dense_static"]
                        if policy == CERTIFIED_POLICY
                        else "",
                    "all_preregistered_cells_pass":
                        family["traffic_gate_pass"]
                        if policy == CERTIFIED_POLICY
                        else "",
                    **(
                        paired_fields
                        if policy == CERTIFIED_POLICY
                        else blank_paired_fields
                    ),
                    "metadata_bytes": totals["metadata_bytes"],
                    "local_kernel_time_ns": totals["local_kernel_time_ns"],
                    "modeled_controller_time_ns": totals["controller_time_ns"],
                    "communication_bytes": totals["communication_bytes"],
                }
            )
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = (
        list(rows[0])
        if rows
        else [
            "scope",
            "workload",
            "role",
            "seed",
            "policy",
            "generator_geometries",
            "cell_count",
            "row_count",
            "active_orbit_state_traffic_bytes",
            "policy_state_traffic_bytes",
            "full_replica_sparse_state_traffic_bytes",
            "dense_static_exchange_equivalent_bytes",
            "ratio_to_full_replica",
            "ratio_to_dense_static",
            "worst_cell_ratio_to_full_replica",
            "worst_cell_ratio_to_dense_static",
            "all_preregistered_cells_pass",
            *PAIRED_STATISTIC_CSV_FIELDS,
            "metadata_bytes",
            "local_kernel_time_ns",
            "modeled_controller_time_ns",
            "communication_bytes",
        ]
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    campaign.atomic_bytes(
        path, buffer.getvalue().encode("utf-8"), replace=True
    )


def _traffic_svg(
    families: Sequence[Mapping[str, Any]], threshold: float
) -> bytes:
    width = 1000
    row_height = 54
    margin_left = 260
    plot_width = 650
    height = 110 + row_height * max(1, len(families))
    scale_max = max(
        1.0,
        *[
            float(ratio)
            for family in families
            for ratio in (
                family["worst_cell_ratio_to_full_replica"],
                family["worst_cell_ratio_to_dense_static"],
            )
            if ratio is not None
        ],
    )
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:monospace;font-size:13px}'
        '.title{font-size:17px;font-weight:bold}</style>',
        '<text class="title" x="20" y="28">OrbitScale worst-cell semantic '
        "traffic ratios (lower is better)</text>",
        '<text x="20" y="50">blue: full-replica sparse; orange: dense static'
        f'; every cell threshold={threshold:.3g}; network time not measured'
        "</text>",
    ]
    threshold_x = margin_left + plot_width * threshold / scale_max
    lines.append(
        f'<line x1="{threshold_x:.3f}" y1="66" x2="{threshold_x:.3f}" '
        f'y2="{height - 22}" stroke="#b00020" stroke-width="2"/>'
    )
    for index, family in enumerate(
        sorted(families, key=lambda value: value["workload"])
    ):
        y = 82 + index * row_height
        label = html.escape(family["workload"])
        lines.append(f'<text x="20" y="{y + 18}">{label}</text>')
        for offset, field, color in (
            (0, "worst_cell_ratio_to_full_replica", "#2864dc"),
            (19, "worst_cell_ratio_to_dense_static", "#dc761f"),
        ):
            ratio = family[field]
            bar = 0.0 if ratio is None else plot_width * ratio / scale_max
            lines.append(
                f'<rect x="{margin_left}" y="{y + offset}" '
                f'width="{bar:.3f}" height="14" fill="{color}"/>'
            )
            text_value = "undefined" if ratio is None else f"{ratio:.6g}"
            lines.append(
                f'<text x="{margin_left + bar + 6:.3f}" '
                f'y="{y + offset + 12}">{text_value}</text>'
            )
    lines.append("</svg>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _cost_svg(
    calibration: Mapping[str, Any],
    policy_totals: Mapping[str, Mapping[str, Any]],
) -> bytes:
    measured = calibration["measured"]
    certified = policy_totals[CERTIFIED_POLICY]
    values = [
        (
            "CUDA kernel (measured)",
            measured["local_cuda_kernel_time_ns"]["sum"],
        ),
        ("metadata (measured)", measured["metadata_time_ns"]["sum"]),
        (
            "directory snapshot (measured)",
            measured["directory_time_ns"]["sum"],
        ),
        (
            "ownership/directory/protocol residual",
            measured[
                "ownership_directory_protocol_residual_time_ns"
            ]["sum"],
        ),
        ("controller (measured)", measured["controller_time_ns"]["sum"]),
        (
            "six-policy replay (measured CPU)",
            measured["policy_replay_time_ns"]["sum"],
        ),
        ("conversion (measured)", measured["conversion_time_ns"]["sum"]),
        (
            "adaptive conversion (measured CPU)",
            measured["adaptive_conversion_time_ns"]["sum"],
        ),
        (
            "orbit kernel (virtual CPU)",
            certified["local_kernel_time_ns"],
        ),
        (
            "controller (modeled virtual CPU)",
            certified["controller_time_ns"],
        ),
    ]
    numeric = [float(value or 0) for _, value in values]
    scale = max(1.0, *numeric)
    width = 1000
    margin_left = 310
    plot_width = 600
    row_height = 36
    height = 92 + row_height * len(values)
    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:monospace;font-size:13px}'
        '.title{font-size:17px;font-weight:bold}</style>',
        '<text class="title" x="20" y="28">Separated local cost evidence</text>',
        '<text x="20" y="50">Nanosecond sums; measured and modeled scopes '
        "must not be combined; network time not measured</text>",
    ]
    for index, ((label, value), number) in enumerate(zip(values, numeric)):
        y = 70 + index * row_height
        bar = plot_width * number / scale
        available = value is not None
        color = "#277a3f" if available else "#aaaaaa"
        lines.append(
            f'<text x="20" y="{y + 14}">{html.escape(label)}</text>'
        )
        lines.append(
            f'<rect x="{margin_left}" y="{y}" width="{bar:.3f}" '
            f'height="17" fill="{color}"/>'
        )
        rendered = "unavailable" if value is None else f"{number:.6g}"
        lines.append(
            f'<text x="{margin_left + bar + 6:.3f}" '
            f'y="{y + 14}">{rendered}</text>'
        )
    lines.append("</svg>")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _processed_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": campaign.sha256_file(path),
    }


def _render_optional_number(value: Any) -> str:
    return "undefined" if value is None else f"{value:.6g}"


def _paired_statistics_markdown(
    families: Sequence[Mapping[str, Any]],
) -> list[str]:
    if not families:
        return []
    intervals = [
        statistic["bootstrap_95_percent_ci"]
        for family in families
        for statistic in (
            family["paired_cell_ratio_statistics"][
                "ratio_to_full_replica"
            ],
            family["paired_cell_ratio_statistics"][
                "ratio_to_dense_static"
            ],
        )
        if statistic["bootstrap_95_percent_ci"] is not None
    ]
    lines = [
        "",
        "## Paired-cell traffic statistics",
        "",
        "Each effect is formed within the same preregistered "
        "seed/rank/topology/horizon replay cell before family-level "
        "summarization. Descriptive statistics use only cells whose "
        "denominator is strictly positive. Undefined cells remain in the "
        "90-cell family inventory and fail the strict every-cell gate. "
        "These statistics do not replace aggregate ratios or decision "
        "gates.",
        "",
    ]
    if intervals:
        interval = intervals[0]
        lines.extend(
            [
                f"Bootstrap method: `{interval['method']}`; "
                f"{interval['resamples']} deterministic resamples; "
                f"generator `{interval['random_generator']}`; seed "
                f"`{interval['random_seed']}`.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "Bootstrap: not computed because every paired comparison "
                "is all-undefined.",
                "",
            ]
        )
    lines.extend(
        [
            "| Workload | Denominator | status | defined / total | "
            "undefined | median | range | median 95% CI |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    comparison_names = (
        ("ratio_to_full_replica", "full-replica sparse"),
        ("ratio_to_dense_static", "dense static exchange"),
    )
    undefined_rows: list[tuple[str, str, Sequence[Mapping[str, Any]]]] = []
    for family in families:
        paired = family["paired_cell_ratio_statistics"]
        for comparison, label in comparison_names:
            statistic = paired[comparison]
            interval = statistic["bootstrap_95_percent_ci"]
            rendered_interval = (
                "undefined"
                if interval is None
                else
                f"[{interval['lower']:.6g}, {interval['upper']:.6g}]"
            )
            lines.append(
                f"| {family['workload']} | {label} | "
                f"{statistic['status']} | "
                f"{statistic['defined_cell_count']} / "
                f"{statistic['total_cell_count']} | "
                f"{statistic['undefined_cell_count']} | "
                f"{_render_optional_number(statistic['median'])} | "
                f"[{_render_optional_number(statistic['minimum'])}, "
                f"{_render_optional_number(statistic['maximum'])}] | "
                f"{rendered_interval} |"
            )
            if statistic["undefined_cells"]:
                undefined_rows.append(
                    (
                        str(family["workload"]),
                        label,
                        statistic["undefined_cells"],
                    )
                )
    if undefined_rows:
        lines.extend(
            [
                "",
                "### Undefined paired-cell identities",
                "",
                "Each identity below has a non-positive comparison "
                "denominator and is excluded only from descriptive "
                "statistics, not from coverage or the strict gate.",
                "",
            ]
        )
        for workload, label, identities in undefined_rows:
            rendered_identities = ", ".join(
                f"`{identity['identity']}`" for identity in identities
            )
            lines.append(
                f"- {workload} / {label}: {rendered_identities}"
            )
    return lines


def _report_markdown(
    summary: Mapping[str, Any],
    processed_manifest: Mapping[str, Any],
    processed_manifest_sha256: str,
    raw_manifest_sha256: str,
) -> bytes:
    decision = summary["decision"]
    fault_suites = summary["coverage"]["fault_gate"]["suites"]
    fault_coverage = "; ".join(
        f"{suite['name']}: ranks "
        f"{'/'.join(str(rank) for rank in suite['virtual_ranks'])} × "
        f"{len(suite['faults'])} fault classes"
        for suite in fault_suites
    )
    lines = [
        "# OrbitScale Jetson Evidence Report",
        "",
        f"**Verdict: {summary['verdict']}**",
        "",
        "This report covers local Jetson mechanism evidence and deterministic "
        "virtual-rank semantic traffic. It makes no network-time, MPI-scaling, "
        "or multi-node speedup claim.",
        "",
        "## Evidence seals",
        "",
        f"- Raw campaign manifest: [{summary['manifest_digest']}]"
        f"({summary['campaign']}/manifest.json)",
        f"- Raw manifest file SHA-256: `{raw_manifest_sha256}`",
        "- Processed manifest: "
        f"[{processed_manifest['manifest_digest']}](manifest.json)",
        f"- Processed manifest file SHA-256: `{processed_manifest_sha256}`",
        "- Config SHA-256: "
        f"`{processed_manifest['config']['sha256']}`",
        "- Summarizer SHA-256: "
        f"`{processed_manifest['generator']['sha256']}`",
        "- Statistics helper SHA-256: "
        f"`{processed_manifest['generator']['statistics_helper']['sha256']}`",
        "- Temperature/clock/throttle telemetry: observed before/after "
        "endpoints only; not continuous monitoring.",
        "",
        "## Coverage and decision",
        "",
        f"- Semantic CLI invocations: {summary['coverage']['semantic_tasks']}",
        f"- Topology/horizon replay cells: "
        f"{summary['coverage']['replay_cells']}",
        f"- Six-policy epoch rows: {summary['coverage']['policy_rows']}",
        f"- Fault-template gates: deterministic {fault_coverage}. These are "
        "not workload-by-seed campaign fault cells and are kept separate "
        "from no-fault traffic ratios.",
        "- Traffic gate scope: every preregistered "
        "seed/rank/topology/horizon cell.",
        "- Sealed v4 predecessor: development-only and mechanically "
        "excluded from every v2 aggregate and verdict.",
        "- Certified numerator: routed bytes + migration bytes + any "
        "replica/conversion bytes charged to that policy.",
        "- Static sparse mapping: sealed "
        "`stable_fnv1a64_logical_block_mapping`.",
        "- Full-replica denominator: "
        "`replicate_complete_active_support`, a canonical-executor traffic "
        "upper bound; it is not an independently executing zero-sync "
        "replica.",
        "- Certified action model: canonical-owner selection and "
        "authoritative migration. Explicit keep, route-without-migration, "
        "co-location, and short-lived read-replica candidates remain OPEN.",
        f"- Passing sustained-sparse families: "
        f"{decision['passing_sustained_sparse_family_count']} "
        f"(required {decision['minimum_passing_sustained_sparse_families']}).",
        f"- Correctness/fault gate: "
        f"{'PASS' if decision['correctness_gate_pass'] else 'FAIL'}",
        f"- Fallback audit: "
        f"{'PASS' if decision['fallback_gate_pass'] else 'FAIL'}",
        f"- Sustained-sparse false-positive fallback audit: "
        f"{'PASS' if decision['fallback_false_positive_gate_pass'] else 'FAIL'}",
        "- Local calibration evidence: "
        f"{'COMPLETE' if decision['calibration_evidence_complete'] else 'INCOMPLETE'} "
        f"({summary['local_cost_evidence']['executed_case_count']}/"
        f"{summary['local_cost_evidence']['expected_case_count']} expected "
        "cases executed)",
        f"- Separated local-cost gate: "
        f"{'PASS' if decision['local_cost_gate_pass'] else 'FAIL'}",
        f"- Sensitivity robustness qualifier: "
        f"{decision['sensitivity_robustness_qualifier']}",
        "",
        "## Traffic results",
        "",
        "| Workload | Role | aggregate / replica | aggregate / dense | "
        "worst cell / replica | worst cell / dense | all cells pass |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for family in summary["family_summaries"]:
        def render(value: Any) -> str:
            return "undefined" if value is None else f"{value:.6g}"

        lines.append(
            f"| {family['workload']} | {family['role']} | "
            f"{render(family['ratio_to_full_replica'])} | "
            f"{render(family['ratio_to_dense_static'])} | "
            f"{render(family['worst_cell_ratio_to_full_replica'])} | "
            f"{render(family['worst_cell_ratio_to_dense_static'])} | "
            f"{'yes' if family['traffic_gate_pass'] else 'no'} |"
        )
    lines.extend(_paired_statistics_markdown(summary["family_summaries"]))
    lines.extend(
        [
            "",
            "## Fallback results",
            "",
            "| Workload | cells | audited | passing | result |",
            "|---|---:|:---:|---:|:---:|",
        ]
    )
    for workload, audit in sorted(summary["fallback_audit"].items()):
        lines.append(
            f"| {workload} | {audit['cell_count']} | "
            f"{'yes' if audit['audit_complete'] else 'no'} | "
            f"{audit['passing_cells']} | "
            f"{'PASS' if audit['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "### Sustained-sparse false-positive audit",
            "",
            "| Workload | cells | audited | zero-conversion cells | result |",
            "|---|---:|:---:|---:|:---:|",
        ]
    )
    for workload, audit in sorted(
        summary["fallback_false_positive_audit"].items()
    ):
        lines.append(
            f"| {workload} | {audit['cell_count']} | "
            f"{'yes' if audit['audit_complete'] else 'no'} | "
            f"{audit['passing_cells']} | "
            f"{'PASS' if audit['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Separated local cost evidence",
            "",
            "| Component | Available | Count | Sum |",
            "|---|:---:|---:|---:|",
        ]
    )
    local = summary["local_cost_evidence"]
    for field in (
        "local_cuda_kernel_time_ns",
        "metadata_time_ns",
        "directory_time_ns",
        "ownership_directory_protocol_residual_time_ns",
        "committed_view_validation_time_ns",
        "controller_time_ns",
        "conversion_time_ns",
        "conversion_bytes",
        "conversion_accounted_simultaneous_allocation_bytes",
        "mechanism_virtual_total_time_ns",
        "mechanism_exact_orbit_kernel_time_ns",
        "policy_replay_time_ns",
        "adaptive_conversion_time_ns",
        "adaptive_conversion_bytes",
        "adaptive_accounted_simultaneous_sparse_dense_resident_bytes",
        "adaptive_accounted_conversion_process_allocation_bytes",
        "adaptive_residual_gate_execution_time_ns",
    ):
        measured = local["measured"][field]
        lines.append(
            f"| {field} | "
            f"{'yes' if local['availability'][field] else 'no'} | "
            f"{measured['count']} | "
            f"{measured['sum'] if measured['sum'] is not None else 'n/a'} |"
        )
    lines.extend(
        [
            "",
            "Policy replay `local_kernel_time_ns` is virtual-CPU timing, and "
            "`controller_time_ns` is modeled virtual-CPU cost. Neither is "
            "reported as CUDA time or network time.",
            "The ownership/directory/protocol residual includes runtime "
            "bookkeeping and is not isolated directory time. Fields named "
            "`accounted_*_allocation_bytes` are requested/accounted "
            "allocation sums, not measured RSS or HWM.",
            "",
            "## Processed artifacts",
            "",
        ]
    )
    for record in processed_manifest["artifacts"]:
        lines.append(
            f"- [{record['path']}]({record['path']}): "
            f"`sha256:{record['sha256']}` ({record['bytes']} bytes)"
        )
    if decision["completeness_reasons"]:
        lines.extend(["", "## Incomplete evidence", ""])
        lines.extend(
            f"- {reason}" for reason in decision["completeness_reasons"]
        )
    if decision["gate_failures"]:
        lines.extend(["", "## Failed decision gates", ""])
        lines.extend(f"- {reason}" for reason in decision["gate_failures"])
    lines.append("")
    return ("\n".join(lines)).encode("utf-8")


def summarize(
    *,
    campaign_dir: Path,
    config_path: Path,
    output_dir: Path,
    sensitivity_campaign: Path | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = campaign.load_config(config_path)
    primary_bundle = _load_campaign(campaign_dir, config, config_path)
    primary_analysis = analyze_campaign(primary_bundle, config, config_path)
    threshold = config["decision_rule"]["maximum_traffic_ratio"]
    family_summaries = _aggregate_families(
        primary_analysis["cells"], threshold
    )
    fallback_audit = audit_fallbacks(
        primary_analysis["cells"],
        config["decision_rule"]["fallback_required_families"],
        config["runner"]["policy_coefficients"],
    )
    fallback_false_positive_audit = audit_sparse_false_positives(
        primary_analysis["cells"],
        config["decision_rule"]["sustained_sparse_families"],
        config["runner"]["policy_coefficients"],
    )
    calibration = _validate_calibration(primary_bundle, config)
    ctest_complete = (
        primary_bundle["manifest"].get("ctest_gate", {}).get("status")
        == "pass"
    )

    sensitivity_summary: dict[str, Any]
    sensitivity_complete = False
    if sensitivity_campaign is not None:
        sensitivity_bundle = _load_campaign(
            sensitivity_campaign,
            config,
            config_path,
            expected_profile="sensitivity",
        )
        sensitivity_analysis = analyze_campaign(
            sensitivity_bundle, config, config_path
        )
        sensitivity_families = _aggregate_families(
            sensitivity_analysis["cells"], threshold
        )
        sensitivity_complete = True
        sensitivity_summary = {
            "status": "complete",
            "campaign": str(sensitivity_bundle["root"]),
            "manifest_digest":
                sensitivity_bundle["manifest"]["manifest_digest"],
            "semantic_tasks": len(sensitivity_bundle["schedule"]),
            "replay_cells": len(sensitivity_analysis["cells"]),
            "correctness": sensitivity_analysis["correctness"],
            "family_summaries": sensitivity_families,
        }
    else:
        sensitivity_summary = {
            "status": "NOT_RUN",
            "campaign": None,
            "role": "additive_robustness_qualifier",
            "required_for_primary_verdict": False,
        }

    correctness = primary_analysis["correctness"]
    decision_rule = config["decision_rule"]
    decision = evaluate_decision(
        family_summaries,
        fallback_audit,
        correctness,
        fallback_false_positive_audit=fallback_false_positive_audit,
        calibration_evidence_complete=calibration["evidence_complete"],
        calibration_gate_pass=calibration["gate_pass"],
        sensitivity_complete=sensitivity_complete,
        profile=primary_bundle["profile"],
        ctest_complete=ctest_complete,
        maximum_traffic_ratio=threshold,
        minimum_passing_families=decision_rule[
            "minimum_passing_sustained_sparse_families"
        ],
        sustained_sparse_families=decision_rule[
            "sustained_sparse_families"
        ],
    )
    policy_totals = _global_policy_totals(family_summaries)

    public_cells: list[dict[str, Any]] = []
    for cell in primary_analysis["cells"]:
        public = dict(cell)
        public.pop("fallback_rows")
        public_cells.append(public)
    summary: dict[str, Any] = {
        "schema_version": campaign.SCHEMA_VERSION,
        "experiment": campaign.EXPERIMENT,
        "analysis": "orbitscale-jetson-summary-v2",
        "verdict": decision["verdict"],
        "profile": primary_bundle["profile"],
        "campaign": str(primary_bundle["root"]),
        "manifest_digest":
            primary_bundle["manifest"]["manifest_digest"],
        "predecessor_evidence": {
            **campaign.PREDECESSOR_EVIDENCE,
            "included_in_v2_aggregates": False,
        },
        "decision": decision,
        "coverage": {
            "semantic_tasks": len(primary_bundle["schedule"]),
            "replay_cells": len(primary_analysis["cells"]),
            "policy_rows": primary_analysis["correctness"]["rows"],
            "workloads": len(family_summaries),
            "policies": list(POLICIES),
            "fault_gate": dict(campaign.FAULT_GATE),
            "negative_workloads_retained": [
                family["workload"]
                for family in family_summaries
                if family["role"]
                in {"sparse_to_dense", "adversarial_dense"}
            ],
        },
        "traffic_accounting": {
            "scope": "emulated_semantic_state_bytes_and_messages",
            "network_time_scope": "not_measured",
            "active_orbit_state_traffic_formula":
                "policy_routed_bytes + policy_migration_bytes",
            "policy_state_traffic_formula":
                "active_orbit_state_traffic_bytes + "
                "policy_replica_bytes + sparse_to_dense_conversion_bytes",
            "ratio_numerator":
                "certified_orbit_ownership.policy_state_traffic_bytes",
            "full_replica_denominator":
                "full_replica_sparse.policy_state_traffic_bytes",
            "dense_static_denominator":
                "dense_static_range_partition."
                "dense_static_equivalent_bytes",
            "note":
                "A zero routed-byte component never erases migration, "
                "replica, or conversion traffic.",
        },
        "policy_definitions": dict(campaign.POLICY_DEFINITIONS),
        "correctness": correctness,
        "family_summaries": family_summaries,
        "policy_totals": policy_totals,
        "fallback_audit": fallback_audit,
        "fallback_false_positive_audit":
            fallback_false_positive_audit,
        "local_cost_evidence": {
            **calibration,
            "policy_replay": {
                "virtual_cpu_orbit_kernel_time_ns": policy_totals[
                    CERTIFIED_POLICY
                ]["local_kernel_time_ns"],
                "modeled_virtual_cpu_controller_time_ns": policy_totals[
                    CERTIFIED_POLICY
                ]["controller_time_ns"],
                "scope":
                    "virtual CPU policy replay; never CUDA or network time",
            },
            "network_time_scope": "not_measured",
        },
        "sensitivity": sensitivity_summary,
        "cells": public_cells,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    campaign.atomic_json(output_dir / "summary.json", summary, replace=True)
    _write_csv(output_dir / "tables.csv", _table_rows(family_summaries))
    campaign.atomic_bytes(
        output_dir / "traffic-ratios.svg",
        _traffic_svg(family_summaries, threshold),
        replace=True,
    )
    campaign.atomic_bytes(
        output_dir / "cost-breakdown.svg",
        _cost_svg(calibration, policy_totals),
        replace=True,
    )
    artifact_paths = [
        output_dir / "summary.json",
        output_dir / "tables.csv",
        output_dir / "traffic-ratios.svg",
        output_dir / "cost-breakdown.svg",
    ]
    processed_manifest: dict[str, Any] = {
        "schema_version": campaign.SCHEMA_VERSION,
        "experiment": campaign.EXPERIMENT,
        "manifest_kind": "orbitscale-jetson-processed-v2",
        "verdict": summary["verdict"],
        "predecessor_evidence": {
            **campaign.PREDECESSOR_EVIDENCE,
            "included_in_v2_aggregates": False,
        },
        "raw_campaign": {
            "path": str(primary_bundle["root"] / "manifest.json"),
            "manifest_digest":
                primary_bundle["manifest"]["manifest_digest"],
            "sha256": campaign.sha256_file(
                primary_bundle["root"] / "manifest.json"
            ),
            "raw_inventory": {
                "path": str(
                    primary_bundle["root"]
                    / primary_bundle["manifest"]["raw_inventory"]["path"]
                ),
                "sha256":
                    primary_bundle["manifest"]["raw_inventory"]["sha256"],
                "inventory_digest":
                    primary_bundle["manifest"]["raw_inventory"][
                        "inventory_digest"
                    ],
            },
        },
        "config": {
            "path": str(config_path),
            "bytes": config_path.stat().st_size,
            "sha256": campaign.sha256_file(config_path),
            "canonical_digest": campaign.canonical_digest(config),
        },
        "generator": {
            "path": str(Path(__file__).resolve()),
            "bytes": Path(__file__).resolve().stat().st_size,
            "sha256": campaign.sha256_file(Path(__file__).resolve()),
            "runner_sha256": campaign.sha256_file(
                Path(campaign.__file__).resolve()
            ),
            "runner_helper": {
                "path": str(Path(campaign.__file__).resolve()),
                "bytes": Path(campaign.__file__).resolve().stat().st_size,
                "sha256": campaign.sha256_file(
                    Path(campaign.__file__).resolve()
                ),
            },
            "statistics_helper": {
                "path": str(Path(statistics.__file__).resolve()),
                "bytes": Path(statistics.__file__).resolve().stat().st_size,
                "sha256": campaign.sha256_file(
                    Path(statistics.__file__).resolve()
                ),
            },
        },
        "artifacts": [
            _processed_record(path, output_dir) for path in artifact_paths
        ],
        "report": {
            "path": "JETSON_EVIDENCE_REPORT.md",
            "included_in_artifact_inventory": False,
            "derived_from": ["manifest.json", "summary.json"],
            "exclusion_reason":
                "the report embeds the processed manifest seal",
            "binding":
                "report references this processed seal; excluded from its "
                "own manifest to avoid a self-hash cycle",
        },
        "network_time_scope": "not_measured",
    }
    processed_manifest["manifest_digest"] = campaign.canonical_digest(
        processed_manifest
    )
    processed_manifest_path = output_dir / "manifest.json"
    campaign.atomic_json(
        processed_manifest_path, processed_manifest, replace=True
    )
    report = _report_markdown(
        summary,
        processed_manifest,
        campaign.sha256_file(processed_manifest_path),
        campaign.sha256_file(primary_bundle["root"] / "manifest.json"),
    )
    campaign.atomic_bytes(
        output_dir / "JETSON_EVIDENCE_REPORT.md",
        report,
        replace=True,
    )
    return summary


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=campaign.DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sensitivity-campaign", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    output = arguments.output_dir or arguments.campaign_dir / "derived"
    try:
        summary = summarize(
            campaign_dir=arguments.campaign_dir,
            config_path=arguments.config,
            output_dir=output,
            sensitivity_campaign=arguments.sensitivity_campaign,
        )
        print(
            f"OrbitScale Jetson verdict: {summary['verdict']}; "
            "network_time=not_measured"
        )
        return 0
    except (campaign.CampaignError, OSError, ValueError) as error:
        print(
            f"summarize_orbitscale_jetson: error: {error}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
