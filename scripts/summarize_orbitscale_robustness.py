#!/usr/bin/env python3
"""Verify and summarize OrbitScale robustness evidence.

The primary horizon and local virtual-ownership summaries are derived only
after verifying the canonical processed/raw manifests, raw inventory, and
selected calibration evidence hashes.  An optional sealed targeted campaign
adds block-size and coefficient sensitivity.  No physical network quantity is
created by this script.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable, Mapping, Sequence

import run_orbitscale_jetson as primary_campaign
import run_orbitscale_robustness as robustness


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPOSITORY_ROOT / "configs/experiments/orbitscale-robustness.json"
)
DEFAULT_TEX_OUTPUT = (
    REPOSITORY_ROOT / "paper/generated/orbitscale-robustness.tex"
)
SCHEMA_VERSION = 1
ANALYSIS_NAME = "orbitscale-robustness-summary-v1"
RAW_RESIDUAL_DEFINITION = (
    "epoch_wall_minus_exact_orbit_kernel_sum;"
    "includes_local_ownership_directory_protocol_and_runtime_bookkeeping"
)


class SummaryError(RuntimeError):
    """A fail-closed robustness summary error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SummaryError(message)


def load_json(path: Path) -> Any:
    try:
        return primary_campaign.load_json(path)
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def canonical_digest(value: Any) -> str:
    return primary_campaign.canonical_digest(value)


def sha256_file(path: Path) -> str:
    return primary_campaign.sha256_file(path)


def _verify_manifest_digest(
    manifest: Mapping[str, Any], *, label: str
) -> None:
    unsigned = dict(manifest)
    observed = unsigned.pop("manifest_digest", None)
    require(
        observed == canonical_digest(unsigned),
        f"{label} manifest digest differs",
    )


def _safe_path(root: Path, relative_value: Any, label: str) -> Path:
    require(
        isinstance(relative_value, str) and relative_value,
        f"{label} path is invalid",
    )
    relative = Path(relative_value)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"{label} path is unsafe",
    )
    path = root / relative
    require(path.is_file(), f"{label} file is missing: {relative}")
    return path


def _verify_record(
    root: Path, record_value: Any, label: str
) -> Path:
    require(isinstance(record_value, dict), f"{label} record is invalid")
    record = record_value
    path = _safe_path(root, record.get("path"), label)
    require(
        record.get("bytes", path.stat().st_size) == path.stat().st_size
        and record.get("sha256") == sha256_file(path),
        f"{label} hash/size differs",
    )
    return path


def _resolve_config_path(value: Any, label: str) -> Path:
    require(isinstance(value, str) and value, f"{label} is invalid")
    path = Path(value)
    if not path.is_absolute():
        path = REPOSITORY_ROOT / path
    return path.resolve()


def verify_primary_evidence(
    config: Mapping[str, Any],
    *,
    raw_root: Path,
    processed_root: Path,
) -> dict[str, Any]:
    anchor = config["primary_anchor"]
    raw_root = raw_root.resolve()
    processed_root = processed_root.resolve()
    raw_manifest_path = raw_root / "manifest.json"
    processed_manifest_path = processed_root / "manifest.json"
    summary_path = processed_root / "summary.json"
    inventory_path = raw_root / "raw-inventory.json"
    calibration_path = raw_root / "raw/calibration/calibration.json"

    for path, expected, label in (
        (
            raw_manifest_path,
            anchor["raw_manifest_sha256"],
            "raw primary manifest",
        ),
        (
            inventory_path,
            anchor["raw_inventory_sha256"],
            "raw primary inventory",
        ),
        (
            calibration_path,
            anchor["calibration_manifest_sha256"],
            "primary calibration manifest",
        ),
        (
            processed_manifest_path,
            anchor["processed_manifest_sha256"],
            "processed primary manifest",
        ),
        (
            summary_path,
            anchor["summary_sha256"],
            "processed primary summary",
        ),
    ):
        require(path.is_file(), f"{label} is missing: {path}")
        require(
            sha256_file(path) == expected,
            f"{label} file hash differs",
        )

    raw_manifest = load_json(raw_manifest_path)
    processed_manifest = load_json(processed_manifest_path)
    summary = load_json(summary_path)
    inventory = load_json(inventory_path)
    calibration = load_json(calibration_path)
    require(
        all(
            isinstance(value, dict)
            for value in (
                raw_manifest,
                processed_manifest,
                summary,
                inventory,
                calibration,
            )
        ),
        "canonical primary JSON root is invalid",
    )
    _verify_manifest_digest(raw_manifest, label="raw primary")
    _verify_manifest_digest(processed_manifest, label="processed primary")
    require(
        raw_manifest["manifest_digest"] == anchor["raw_manifest_digest"]
        and processed_manifest["manifest_digest"]
        == anchor["processed_manifest_digest"],
        "canonical primary logical digest differs",
    )
    require(
        raw_manifest.get("experiment") == anchor["experiment"]
        and raw_manifest.get("status") == "sealed"
        and raw_manifest.get("profile") == "evidence-primary",
        "canonical raw primary identity differs",
    )
    require(
        processed_manifest.get("experiment") == anchor["experiment"]
        and processed_manifest.get("raw_campaign", {}).get(
            "manifest_digest"
        )
        == raw_manifest["manifest_digest"]
        and processed_manifest.get("raw_campaign", {}).get("sha256")
        == anchor["raw_manifest_sha256"],
        "processed/raw primary binding differs",
    )
    artifacts = {
        record["path"]: record
        for record in processed_manifest.get("artifacts", [])
        if isinstance(record, dict) and isinstance(record.get("path"), str)
    }
    require(
        "summary.json" in artifacts,
        "processed primary summary artifact seal is missing",
    )
    _verify_record(
        processed_root,
        artifacts["summary.json"],
        "processed primary summary artifact",
    )
    require(
        artifacts["summary.json"]["sha256"] == anchor["summary_sha256"],
        "processed primary summary anchor differs",
    )

    require(
        raw_manifest.get("raw_inventory", {}).get("sha256")
        == anchor["raw_inventory_sha256"]
        and raw_manifest.get("raw_inventory", {}).get(
            "inventory_digest"
        )
        == anchor["raw_inventory_digest"],
        "raw primary inventory seal differs",
    )
    try:
        primary_campaign.verify_inventory(raw_root, inventory)
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error
    require(
        calibration == raw_manifest.get("local_calibration"),
        "calibration manifest is not identical to raw manifest metadata",
    )
    require(
        calibration.get("status") == "complete"
        and calibration.get("power_profile_explicit") is True
        and calibration.get("scope", {}).get(
            "ownership_directory_protocol_residual_time_ns"
        )
        == (
            "combined local ownership/directory/protocol/runtime "
            "bookkeeping residual after exact orbit kernel sum; "
            "not isolated directory time"
        ),
        "canonical calibration scope differs",
    )
    require(
        summary.get("manifest_digest") == raw_manifest["manifest_digest"]
        and summary.get("verdict") == "PASS"
        and summary.get("correctness", {}).get("pass") is True,
        "canonical primary summary identity/verdict differs",
    )
    correctness = summary["correctness"]
    require(
        correctness.get("exactness_failures") == 0
        and correctness.get("support_mismatch_total") == 0
        and correctness.get("zero_counter_failures") == 0
        and all(
            value == 0
            for value in correctness.get(
                "zero_counter_totals", {}
            ).values()
        ),
        "canonical primary summary contains a semantic violation",
    )
    return {
        "raw_root": raw_root,
        "processed_root": processed_root,
        "raw_manifest": raw_manifest,
        "processed_manifest": processed_manifest,
        "summary": summary,
        "calibration": calibration,
        "provenance": {
            "raw_manifest": {
                "path": str(raw_manifest_path),
                "sha256": sha256_file(raw_manifest_path),
                "manifest_digest": raw_manifest["manifest_digest"],
            },
            "raw_inventory": {
                "path": str(inventory_path),
                "sha256": sha256_file(inventory_path),
                "inventory_digest": inventory["inventory_digest"],
                "file_count": len(inventory["files"]),
            },
            "calibration_manifest": {
                "path": str(calibration_path),
                "sha256": sha256_file(calibration_path),
            },
            "processed_manifest": {
                "path": str(processed_manifest_path),
                "sha256": sha256_file(processed_manifest_path),
                "manifest_digest": processed_manifest["manifest_digest"],
            },
            "summary": {
                "path": str(summary_path),
                "sha256": sha256_file(summary_path),
            },
        },
    }


def summarize_primary_horizons(
    primary: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    summary = primary["summary"]
    fallback = summary.get("fallback_audit")
    false_positive = summary.get("fallback_false_positive_audit")
    require(
        isinstance(fallback, dict) and isinstance(false_positive, dict),
        "primary horizon audits are missing",
    )
    expected_fallback = {
        "hadamard-prefix",
        "qaoa-ring",
        "qft-seeded",
        "random",
    }
    expected_sustained = {
        "affine-reversible",
        "monomial-local-mixing-hybrid",
        "phase-heavy",
    }
    require(
        set(fallback) == expected_fallback
        and set(false_positive) == expected_sustained,
        "primary role audit workload sets differ",
    )
    cells: list[dict[str, Any]] = []
    for workload, audit in sorted(fallback.items()):
        require(
            audit.get("audit_complete") is True
            and audit.get("cell_count") == len(audit.get("cells", [])),
            f"{workload}: primary fallback audit is incomplete",
        )
        for value in audit["cells"]:
            require(
                isinstance(value, dict)
                and value.get("pass") is True
                and isinstance(value.get("conversion_epoch"), int),
                f"{workload}: invalid primary fallback cell",
            )
            cells.append(
                {
                    "workload": workload,
                    "expected_conversion": True,
                    "observed_conversion": True,
                    "role_mismatch": False,
                    "controller_horizon": value["controller_horizon"],
                    "conversion_epoch": value["conversion_epoch"],
                    "seed": value["seed"],
                    "virtual_ranks": value["virtual_ranks"],
                    "topology": value["topology"],
                }
            )
    for workload, audit in sorted(false_positive.items()):
        require(
            audit.get("audit_complete") is True
            and audit.get("cell_count") == len(audit.get("cells", [])),
            f"{workload}: primary sustained audit is incomplete",
        )
        for value in audit["cells"]:
            require(
                isinstance(value, dict)
                and value.get("pass") is True
                and value.get("conversion_count") == 0,
                f"{workload}: invalid primary sustained cell",
            )
            cells.append(
                {
                    "workload": workload,
                    "expected_conversion": False,
                    "observed_conversion": False,
                    "role_mismatch": False,
                    "controller_horizon": value["controller_horizon"],
                    "conversion_epoch": None,
                    "seed": value["seed"],
                    "virtual_ranks": value["virtual_ranks"],
                    "topology": value["topology"],
                }
            )
    require(
        {cell["controller_horizon"] for cell in cells} == {1, 4, 8},
        "primary horizon set differs",
    )
    by_horizon: list[dict[str, Any]] = []
    for horizon in (1, 4, 8):
        selected = [
            cell for cell in cells
            if cell["controller_horizon"] == horizon
        ]
        adverse = [
            cell for cell in selected if cell["expected_conversion"]
        ]
        sustained = [
            cell for cell in selected
            if not cell["expected_conversion"]
        ]
        by_horizon.append(
            {
                "controller_horizon": horizon,
                "cell_count": len(selected),
                "adverse_cell_count": len(adverse),
                "sustained_cell_count": len(sustained),
                "role_mismatch_count": sum(
                    cell["role_mismatch"] for cell in selected
                ),
                "conversion_count": sum(
                    cell["observed_conversion"] for cell in selected
                ),
                "conversion_epochs": sorted(
                    {
                        cell["conversion_epoch"]
                        for cell in adverse
                        if cell["conversion_epoch"] is not None
                    }
                ),
            }
        )
    per_workload: list[dict[str, Any]] = []
    for workload in sorted(expected_fallback | expected_sustained):
        selected = [
            cell for cell in cells if cell["workload"] == workload
        ]
        epochs_by_horizon = {
            str(horizon): sorted(
                {
                    cell["conversion_epoch"]
                    for cell in selected
                    if cell["controller_horizon"] == horizon
                    and cell["conversion_epoch"] is not None
                }
            )
            for horizon in (1, 4, 8)
        }
        per_workload.append(
            {
                "workload": workload,
                "expected_conversion": selected[0][
                    "expected_conversion"
                ],
                "cell_count": len(selected),
                "role_mismatch_count": sum(
                    cell["role_mismatch"] for cell in selected
                ),
                "conversion_epochs_by_horizon": epochs_by_horizon,
                "conversion_epoch_invariant": len(
                    {
                        tuple(epochs)
                        for epochs in epochs_by_horizon.values()
                    }
                )
                == 1,
            }
        )
    require(
        all(row["role_mismatch_count"] == 0 for row in by_horizon)
        and all(
            row["conversion_epoch_invariant"] for row in per_workload
        ),
        "primary horizon role/epoch invariance failed",
    )
    random_cells = [
        cell for cell in cells if cell["workload"] == "random"
    ]
    random_anchor = {
        "status": "EXISTING_PRIMARY_B8_ONLY",
        "excluded_new_run_reason": config["excluded_random_reason"],
        "block_bits": 8,
        "cell_count": len(random_cells),
        "role_mismatch_count": sum(
            cell["role_mismatch"] for cell in random_cells
        ),
        "conversion_epochs": sorted(
            {cell["conversion_epoch"] for cell in random_cells}
        ),
        "source_manifest_digest":
            primary["raw_manifest"]["manifest_digest"],
    }
    return {
        "status": "PASS",
        "scope": config["interpretation_contract"][
            "primary_horizon_scope"
        ],
        "role_mismatch_definition": config[
            "interpretation_contract"
        ]["role_mismatch_definition"],
        "cell_count": len(cells),
        "role_mismatch_count": sum(
            cell["role_mismatch"] for cell in cells
        ),
        "conversion_epoch_invariant": True,
        "by_horizon": by_horizon,
        "by_workload": per_workload,
        "random_anchor": random_anchor,
    }


def _median(values: Sequence[int]) -> float | int:
    require(bool(values), "cannot compute a median of an empty sequence")
    result = statistics.median(values)
    require(
        isinstance(result, (int, float)) and math.isfinite(float(result)),
        "median is non-finite",
    )
    return result


def summarize_ownership_scaling(
    primary: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    raw_root: Path = primary["raw_root"]
    calibration = primary["calibration"]
    cases = [
        case
        for case in calibration.get("cases", [])
        if isinstance(case, dict)
        and str(case.get("case_id", "")).startswith(
            "mechanism-adaptive-fallback-q18-b8-fp64-"
        )
    ]
    require(len(cases) == 9, "expected nine ownership scaling cases")
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    case_seals: list[dict[str, Any]] = []
    for case in sorted(cases, key=lambda value: value["case_id"]):
        evidence_path = _verify_record(
            raw_root,
            case.get("evidence"),
            f"{case['case_id']} evidence",
        )
        _verify_record(
            raw_root,
            case.get("stderr"),
            f"{case['case_id']} stderr",
        )
        case_seals.append(
            {
                "case_id": case["case_id"],
                "evidence_path": case["evidence"]["path"],
                "evidence_sha256": case["evidence"]["sha256"],
                "evidence_bytes": case["evidence"]["bytes"],
            }
        )
        for row in primary_campaign.stream_jsonl(evidence_path):
            if row.get("record_type") != "virtual_rank_epoch":
                continue
            require(
                row.get("schema_name")
                == "sparseq.orbitscale.mechanism_bench.v1"
                and row.get("schema_version") == 1
                and row.get("workload") == "hadamard-rich"
                and row.get("num_qubits") == 18
                and row.get("block_bits") == 8
                and row.get("precision") == "fp64"
                and row.get("timing_scope") == "local_cpu_only"
                and row.get("network_timing_scope") == "not_measured"
                and row.get("traffic_scope")
                == "virtual_semantic_state_bytes_and_messages"
                and row.get("residual_definition")
                == RAW_RESIDUAL_DEFINITION,
                f"{case['case_id']}: mechanism scope/schema differs",
            )
            require(
                row.get("exactness_pass") is True
                and row.get("support_mismatch_count") == 0
                and row.get("semantic_violation_count") == 0
                and row.get("timing_decomposition_pass") is True
                and row.get("committed_view_valid") is True,
                f"{case['case_id']}: mechanism correctness differs",
            )
            active = row.get("output_active_blocks")
            require(
                isinstance(active, int)
                and active > 0
                and row.get("logical_block_count") == 1024
                and row.get("committed_directory_entry_count")
                == active,
                f"{case['case_id']}: active/directory geometry differs",
            )
            if active in {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}:
                grouped[active].append(row)
    expected_active = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    require(
        tuple(sorted(grouped)) == expected_active,
        "ownership scaling active-block set differs",
    )
    fields = (
        "epoch_wall_time_ns",
        "exact_orbit_kernel_sum_ns",
        "residual_local_ownership_directory_protocol_time_ns",
        "committed_directory_snapshot_time_ns",
        "committed_view_validation_time_ns",
        "routed_state_bytes",
        "message_count",
        "complete_orbit_count",
    )
    rows: list[dict[str, Any]] = []
    for active in expected_active:
        values = grouped[active]
        medians = {
            f"median_{field}": _median(
                [int(row[field]) for row in values]
            )
            for field in fields
        }
        ranks = sorted({int(row["virtual_rank_count"]) for row in values})
        horizons = sorted(
            {int(row["controller_horizon"]) for row in values}
        )
        require(
            ranks == [2, 4, 8] and horizons == [1, 4, 8],
            f"A={active}: rank/horizon coverage differs",
        )
        rows.append(
            {
                "active_blocks": active,
                "rho_o_numerator": active,
                "rho_o_denominator": 1024,
                "rho_o": active / 1024.0,
                "sample_count": len(values),
                "virtual_ranks": ranks,
                "controller_horizons": horizons,
                **medians,
            }
        )
    return {
        "status": "PASS",
        "scope": config["interpretation_contract"][
            "ownership_scaling_scope"
        ],
        "residual_scope": config["interpretation_contract"][
            "ownership_residual_scope"
        ],
        "density_relation": config["interpretation_contract"][
            "ownership_density_relation"
        ],
        "network_time_scope": "not_measured",
        "logical_block_count": 1024,
        "active_block_values": list(expected_active),
        "case_count": len(cases),
        "case_seals": case_seals,
        "rows": rows,
    }


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    yield from primary_campaign.stream_jsonl(path)


def verify_targeted_campaign(
    config: Mapping[str, Any],
    root: Path,
    *,
    config_path: Path,
) -> dict[str, Any]:
    root = root.resolve()
    manifest_path = root / "manifest.json"
    require(
        manifest_path.is_file(),
        f"targeted robustness manifest is missing: {manifest_path}",
    )
    manifest = load_json(manifest_path)
    require(isinstance(manifest, dict), "targeted manifest is invalid")
    robustness._verify_manifest_digest(manifest)
    config_path = config_path.resolve()
    require(
        sha256_file(config_path) == manifest.get("config", {}).get("sha256")
        and manifest.get("experiment") == robustness.EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("primary_anchor") == config["primary_anchor"]
        and manifest.get("excluded_random_reason")
        == config["excluded_random_reason"]
        and manifest.get("interpretation_contract")
        == config["interpretation_contract"],
        "targeted robustness manifest/config binding differs",
    )
    require(
        manifest.get("runner", {}).get("sha256")
        == sha256_file(Path(robustness.__file__).resolve()),
        "targeted robustness runner hash differs from the verifier",
    )
    inventory_record = manifest.get("raw_inventory")
    require(
        isinstance(inventory_record, dict),
        "targeted raw inventory seal is missing",
    )
    inventory_path = _verify_record(
        root, inventory_record, "targeted raw inventory"
    )
    inventory = load_json(inventory_path)
    require(
        isinstance(inventory, dict),
        "targeted raw inventory is invalid",
    )
    robustness.verify_inventory(root, inventory)

    schedule = robustness.expand_schedule(config)
    schedule_by_id = {task.task_id: task for task in schedule}
    schedule_path = _verify_record(
        root, manifest.get("schedule"), "targeted schedule"
    )
    schedule_rows = list(_read_jsonl(schedule_path))
    require(
        schedule_rows == [task.identity() for task in schedule]
        and manifest["schedule"].get("task_count") == len(schedule)
        and manifest["schedule"].get("schedule_digest")
        == canonical_digest(schedule_rows),
        "targeted schedule content/digest differs",
    )
    metadata_values = manifest.get("tasks")
    require(
        isinstance(metadata_values, list)
        and len(metadata_values) == len(schedule),
        "targeted task manifest cardinality differs",
    )
    profiles = robustness.coefficient_profiles(config)
    source_digest = manifest["source"]["source_tree_digest"]
    build_digest = manifest["build"]["build_digest"]
    binary_digest = manifest["build"]["binary_digest"]
    binary = Path(manifest["build"]["binary_path"])
    config_sha256 = manifest["config"]["sha256"]
    cells: list[dict[str, Any]] = []
    observed_task_ids: set[str] = set()
    for metadata_value in metadata_values:
        require(
            isinstance(metadata_value, dict),
            "targeted task metadata is invalid",
        )
        metadata = metadata_value
        task_value = metadata.get("task")
        require(
            isinstance(task_value, dict)
            and isinstance(task_value.get("task_id"), str),
            "targeted task identity is invalid",
        )
        task_id = task_value["task_id"]
        require(
            task_id in schedule_by_id and task_id not in observed_task_ids,
            f"targeted task is unexpected/duplicated: {task_id}",
        )
        observed_task_ids.add(task_id)
        task = schedule_by_id[task_id]
        require(
            task_value == task.identity()
            and metadata.get("task_digest")
            == canonical_digest(task.identity())
            and metadata.get("status") == "pass"
            and metadata.get("returncode") == 0
            and metadata.get("timed_out") is False
            and metadata.get("network_time_scope") == "not_measured",
            f"{task_id}: targeted task metadata differs",
        )
        task_metadata_path = root / "raw/cells" / task_id / "task.json"
        require(
            task_metadata_path.is_file()
            and load_json(task_metadata_path) == metadata,
            f"{task_id}: task.json differs from completion manifest",
        )
        evidence_path = _verify_record(
            root, metadata.get("evidence"), f"{task_id} evidence"
        )
        _verify_record(
            root, metadata.get("stderr"), f"{task_id} stderr"
        )
        coefficients = profiles[task.coefficient_profile]
        config_digest = robustness.task_config_digest(
            config_sha256, task
        )
        expected_command = robustness.task_command(
            task,
            binary=binary,
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            controller_version=config["runner"]["controller_version"],
            policy_coefficients=coefficients,
        )
        require(
            metadata.get("command") == expected_command
            and metadata.get("command_digest")
            == canonical_digest(expected_command),
            f"{task_id}: command/config/coefficient seal differs",
        )
        validation = robustness.validate_task_output(
            evidence_path,
            task,
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            policy_coefficients=coefficients,
            controller_version=config["runner"]["controller_version"],
        )
        for key, value in validation.items():
            require(
                metadata["evidence"].get(key) == value,
                f"{task_id}: sealed validation field differs: {key}",
            )
        for metric in validation["cell_metrics"]:
            cells.append(
                {
                    "task_id": task.task_id,
                    "phase": task.phase,
                    "coefficient_profile": task.coefficient_profile,
                    "workload": task.workload,
                    "role": task.role,
                    "expected_conversion": task.expected_conversion,
                    "seed": task.seed,
                    "qubits": task.qubits,
                    "depth": task.depth,
                    "generator_depth_argument":
                        task.generator_depth_argument,
                    "block_bits": task.block_bits,
                    "virtual_ranks": task.ranks,
                    **metric,
                }
            )
    require(
        observed_task_ids == set(schedule_by_id),
        "targeted completion manifest does not exhaust the schedule",
    )
    expected_cells = sum(
        len(task.topologies) * len(task.controller_horizons)
        for task in schedule
    )
    require(
        len(cells) == expected_cells
        and manifest.get("execution", {}).get("semantic_tasks")
        == len(schedule)
        and manifest.get("execution", {}).get(
            "expected_policy_cells"
        )
        == expected_cells
        and manifest.get("execution", {}).get(
            "semantic_execution_count"
        )
        == len(schedule),
        "targeted completion coverage differs",
    )
    return {
        "root": root,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "cells": cells,
    }


def _traffic_sums(cells: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    fields = (
        "certified_policy_state_traffic_bytes",
        "certified_policy_messages",
        "fallback_policy_state_traffic_bytes",
        "fallback_policy_messages",
        "full_replica_state_traffic_bytes",
        "dense_static_exchange_equivalent_bytes",
    )
    return {
        field: sum(int(cell[field]) for cell in cells)
        for field in fields
    }


def _conversion_epochs(
    cells: Sequence[Mapping[str, Any]]
) -> list[int]:
    return sorted(
        {
            int(cell["first_conversion_epoch"])
            for cell in cells
            if cell.get("first_conversion_epoch") is not None
        }
    )


def summarize_block_sensitivity(
    cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    block_cells = [
        dict(cell)
        for cell in cells
        if cell["phase"] == "block_sensitivity"
    ]
    require(len(block_cells) == 240, "block cell count differs")
    by_workload: list[dict[str, Any]] = []
    by_block: list[dict[str, Any]] = []
    for block_bits in (4, 8, 12):
        selected_block = [
            cell for cell in block_cells
            if cell["block_bits"] == block_bits
        ]
        require(
            len(selected_block) == 80,
            f"b={block_bits}: block cell count differs",
        )
        by_block.append(
            {
                "block_bits": block_bits,
                "cell_count": len(selected_block),
                "role_mismatch_count": sum(
                    bool(cell["role_mismatch"])
                    for cell in selected_block
                ),
                "conversion_count": sum(
                    bool(cell["observed_conversion"])
                    for cell in selected_block
                ),
                "first_conversion_epochs":
                    _conversion_epochs(selected_block),
                **_traffic_sums(selected_block),
            }
        )
        for workload in robustness.BLOCK_WORKLOADS:
            selected = [
                cell for cell in selected_block
                if cell["workload"] == workload
            ]
            require(
                len(selected) == 16,
                f"b={block_bits}/{workload}: cell count differs",
            )
            by_workload.append(
                {
                    "block_bits": block_bits,
                    "workload": workload,
                    "role": selected[0]["role"],
                    "expected_conversion": selected[0][
                        "expected_conversion"
                    ],
                    "cell_count": len(selected),
                    "role_mismatch_count": sum(
                        bool(cell["role_mismatch"])
                        for cell in selected
                    ),
                    "conversion_count": sum(
                        bool(cell["observed_conversion"])
                        for cell in selected
                    ),
                    "first_conversion_epochs":
                        _conversion_epochs(selected),
                    **_traffic_sums(selected),
                }
            )
    return {
        "status": "PASS",
        "cell_count": len(block_cells),
        "role_mismatch_count": sum(
            bool(cell["role_mismatch"]) for cell in block_cells
        ),
        "by_block": by_block,
        "by_block_workload": by_workload,
        "cells": block_cells,
    }


def _coefficient_key(cell: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        cell["workload"],
        cell["seed"],
        cell["block_bits"],
        cell["virtual_ranks"],
        cell["topology"],
        cell["controller_horizon"],
    )


def summarize_coefficient_sensitivity(
    cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    coefficient_cells = [
        dict(cell)
        for cell in cells
        if cell["phase"] == "coefficient_sensitivity"
    ]
    require(
        len(coefficient_cells) == 100,
        "coefficient cell count differs",
    )
    indexed: dict[
        tuple[Any, ...], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for cell in coefficient_cells:
        key = _coefficient_key(cell)
        profile = cell["coefficient_profile"]
        require(
            profile not in indexed[key],
            "coefficient cell/profile is duplicated",
        )
        indexed[key][profile] = cell
    require(
        len(indexed) == 20
        and all(
            tuple(profiles) == robustness.COEFFICIENT_PROFILES
            for profiles in indexed.values()
        ),
        "coefficient coordinate/profile coverage differs",
    )
    changes: list[dict[str, Any]] = []
    for key in sorted(indexed):
        profiles = indexed[key]
        default = profiles["default"]
        for profile in robustness.COEFFICIENT_PROFILES:
            cell = profiles[profile]
            changes.append(
                {
                    "workload": cell["workload"],
                    "seed": cell["seed"],
                    "block_bits": cell["block_bits"],
                    "virtual_ranks": cell["virtual_ranks"],
                    "topology": cell["topology"],
                    "controller_horizon":
                        cell["controller_horizon"],
                    "coefficient_profile": profile,
                    "observed_conversion":
                        cell["observed_conversion"],
                    "first_conversion_epoch":
                        cell["first_conversion_epoch"],
                    "default_observed_conversion":
                        default["observed_conversion"],
                    "default_first_conversion_epoch":
                        default["first_conversion_epoch"],
                    "decision_changed":
                        cell["observed_conversion"]
                        != default["observed_conversion"],
                    "conversion_epoch_changed":
                        cell["first_conversion_epoch"]
                        != default["first_conversion_epoch"],
                    "fallback_traffic_changed":
                        cell[
                            "fallback_policy_state_traffic_bytes"
                        ]
                        != default[
                            "fallback_policy_state_traffic_bytes"
                        ],
                    "role_mismatch": cell["role_mismatch"],
                    "fallback_policy_state_traffic_bytes":
                        cell[
                            "fallback_policy_state_traffic_bytes"
                        ],
                    "default_fallback_policy_state_traffic_bytes":
                        default[
                            "fallback_policy_state_traffic_bytes"
                        ],
                }
            )
    by_profile_workload: list[dict[str, Any]] = []
    by_profile: list[dict[str, Any]] = []
    for profile in robustness.COEFFICIENT_PROFILES:
        profile_cells = [
            cell for cell in coefficient_cells
            if cell["coefficient_profile"] == profile
        ]
        profile_changes = [
            change for change in changes
            if change["coefficient_profile"] == profile
        ]
        require(
            len(profile_cells) == 20
            and len(profile_changes) == 20,
            f"{profile}: coefficient cell count differs",
        )
        by_profile.append(
            {
                "coefficient_profile": profile,
                "cell_count": len(profile_cells),
                "role_mismatch_count": sum(
                    bool(cell["role_mismatch"])
                    for cell in profile_cells
                ),
                "conversion_count": sum(
                    bool(cell["observed_conversion"])
                    for cell in profile_cells
                ),
                "decision_change_count": sum(
                    bool(change["decision_changed"])
                    for change in profile_changes
                ),
                "conversion_epoch_change_count": sum(
                    bool(change["conversion_epoch_changed"])
                    for change in profile_changes
                ),
                "fallback_traffic_change_count": sum(
                    bool(change["fallback_traffic_changed"])
                    for change in profile_changes
                ),
                "first_conversion_epochs":
                    _conversion_epochs(profile_cells),
                **_traffic_sums(profile_cells),
            }
        )
        for workload in robustness.COEFFICIENT_WORKLOADS:
            selected = [
                cell for cell in profile_cells
                if cell["workload"] == workload
            ]
            selected_changes = [
                change for change in profile_changes
                if change["workload"] == workload
            ]
            require(
                len(selected) == 4
                and len(selected_changes) == 4,
                f"{profile}/{workload}: cell count differs",
            )
            by_profile_workload.append(
                {
                    "coefficient_profile": profile,
                    "workload": workload,
                    "role": selected[0]["role"],
                    "expected_conversion": selected[0][
                        "expected_conversion"
                    ],
                    "cell_count": len(selected),
                    "role_mismatch_count": sum(
                        bool(cell["role_mismatch"])
                        for cell in selected
                    ),
                    "conversion_count": sum(
                        bool(cell["observed_conversion"])
                        for cell in selected
                    ),
                    "decision_change_count": sum(
                        bool(change["decision_changed"])
                        for change in selected_changes
                    ),
                    "conversion_epoch_change_count": sum(
                        bool(change["conversion_epoch_changed"])
                        for change in selected_changes
                    ),
                    "fallback_traffic_change_count": sum(
                        bool(change["fallback_traffic_changed"])
                        for change in selected_changes
                    ),
                    "first_conversion_epochs":
                        _conversion_epochs(selected),
                    **_traffic_sums(selected),
                }
            )
    return {
        "status": "PASS",
        "cell_count": len(coefficient_cells),
        "coordinate_count": len(indexed),
        "role_mismatch_count": sum(
            bool(cell["role_mismatch"])
            for cell in coefficient_cells
        ),
        "by_profile": by_profile,
        "by_profile_workload": by_profile_workload,
        "changes_against_default": changes,
        "cells": coefficient_cells,
    }


def summarize_targeted(
    config: Mapping[str, Any],
    campaign_bundle: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if campaign_bundle is None:
        return {
            "status": "NOT_RUN",
            "excluded_random_reason": config[
                "excluded_random_reason"
            ],
            "block_sensitivity": {
                "status": "NOT_RUN",
                "cell_count": 0,
                "role_mismatch_count": 0,
                "by_block": [],
                "by_block_workload": [],
                "cells": [],
            },
            "coefficient_sensitivity": {
                "status": "NOT_RUN",
                "cell_count": 0,
                "coordinate_count": 0,
                "role_mismatch_count": 0,
                "by_profile": [],
                "by_profile_workload": [],
                "changes_against_default": [],
                "cells": [],
            },
            "correctness": {
                "pass": None,
                "semantic_violation_total": None,
            },
        }
    cells = campaign_bundle["cells"]
    block = summarize_block_sensitivity(cells)
    coefficient = summarize_coefficient_sensitivity(cells)
    require(
        all(
            not cell.get("role_mismatch")
            or isinstance(cell.get("role_mismatch"), bool)
            for cell in cells
        ),
        "targeted role mismatch shape is invalid",
    )
    manifest = campaign_bundle["manifest"]
    require(
        all(
            sum(
                metadata["evidence"]["zero_violation_totals"].values()
            )
            == 0
            and metadata["evidence"]["exactness_failures"] == 0
            and metadata["evidence"]["support_mismatch_total"] == 0
            for metadata in manifest["tasks"]
        ),
        "targeted robustness semantic violation found",
    )
    return {
        "status": "PASS",
        "manifest": {
            "path": str(campaign_bundle["manifest_path"]),
            "sha256": sha256_file(campaign_bundle["manifest_path"]),
            "manifest_digest": manifest["manifest_digest"],
        },
        "excluded_random_reason": config["excluded_random_reason"],
        "block_sensitivity": block,
        "coefficient_sensitivity": coefficient,
        "correctness": {
            "pass": True,
            "semantic_violation_total": 0,
            "exactness_failure_total": 0,
            "support_mismatch_total": 0,
        },
    }


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return value


def csv_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for value in summary["primary_horizon"]["by_horizon"]:
        rows.append(
            {"record_type": "primary_horizon", **value}
        )
    for value in summary["primary_horizon"]["by_workload"]:
        rows.append(
            {"record_type": "primary_horizon_workload", **value}
        )
    for value in summary["ownership_scaling"]["rows"]:
        rows.append(
            {"record_type": "ownership_scaling", **value}
        )
    block = summary["targeted"]["block_sensitivity"]
    for value in block["by_block"]:
        rows.append(
            {"record_type": "block_sensitivity", **value}
        )
    for value in block["by_block_workload"]:
        rows.append(
            {"record_type": "block_sensitivity_workload", **value}
        )
    coefficient = summary["targeted"]["coefficient_sensitivity"]
    for value in coefficient["by_profile"]:
        rows.append(
            {"record_type": "coefficient_sensitivity", **value}
        )
    for value in coefficient["by_profile_workload"]:
        rows.append(
            {
                "record_type": "coefficient_sensitivity_workload",
                **value,
            }
        )
    return rows


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    replace: bool,
) -> None:
    require(bool(rows), "robustness CSV rows are empty")
    fieldnames = ["record_type"] + sorted(
        {
            key
            for row in rows
            for key in row
            if key != "record_type"
        }
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fieldnames, lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {key: _csv_value(row.get(key)) for key in fieldnames}
        )
    try:
        primary_campaign.atomic_bytes(
            path, buffer.getvalue().encode("utf-8"), replace=replace
        )
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def _tex_number(value: Any) -> str:
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        require(math.isfinite(value), "TeX numeric value is non-finite")
        return f"{value:.12g}"
    raise SummaryError(f"cannot render TeX number: {value!r}")


def _tex_data_rows(
    rows: Sequence[Mapping[str, Any]], fields: Sequence[str]
) -> str:
    return "%\n".join(
        " & ".join(_tex_number(row[field]) for field in fields) + r"\\"
        for row in rows
    )


def render_tex(summary: Mapping[str, Any]) -> str:
    horizon = summary["primary_horizon"]
    ownership = summary["ownership_scaling"]
    targeted = summary["targeted"]
    block = targeted["block_sensitivity"]
    coefficient = targeted["coefficient_sensitivity"]
    ownership_data = _tex_data_rows(
        ownership["rows"],
        (
            "active_blocks",
            "rho_o",
            "sample_count",
            "median_epoch_wall_time_ns",
            "median_exact_orbit_kernel_sum_ns",
            "median_residual_local_ownership_directory_protocol_time_ns",
            "median_committed_directory_snapshot_time_ns",
            "median_committed_view_validation_time_ns",
        ),
    )
    block_rows = block["by_block"]
    block_data = (
        _tex_data_rows(
            block_rows,
            (
                "block_bits",
                "cell_count",
                "role_mismatch_count",
                "conversion_count",
                "certified_policy_state_traffic_bytes",
                "fallback_policy_state_traffic_bytes",
            ),
        )
        if block_rows
        else ""
    )
    coefficient_rows = coefficient["by_profile"]
    coefficient_data = (
        _tex_data_rows(
            coefficient_rows,
            (
                "cell_count",
                "role_mismatch_count",
                "decision_change_count",
                "conversion_epoch_change_count",
                "fallback_traffic_change_count",
                "fallback_policy_state_traffic_bytes",
            ),
        )
        if coefficient_rows
        else ""
    )
    lines = [
        "% Generated by scripts/summarize_orbitscale_robustness.py.",
        "% Do not edit by hand.",
        r"\providecommand{\OrbitScaleRobustnessAnalysis}{"
        + ANALYSIS_NAME
        + "}",
        r"\providecommand{\OrbitScaleRobustnessHorizonStatus}{"
        + horizon["status"]
        + "}",
        r"\providecommand{\OrbitScaleRobustnessHorizonCells}{"
        + str(horizon["cell_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessHorizonRoleMismatches}{"
        + str(horizon["role_mismatch_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessHorizonEpochInvariant}{true}",
        r"\providecommand{\OrbitScaleRobustnessOwnershipStatus}{"
        + ownership["status"]
        + "}",
        r"\providecommand{\OrbitScaleRobustnessOwnershipMinA}{2}",
        r"\providecommand{\OrbitScaleRobustnessOwnershipMaxA}{1024}",
        r"\providecommand{\OrbitScaleRobustnessOwnershipResidualScope}{%",
        r"\detokenize{"
        + ownership["residual_scope"]
        + "}}",
        r"\providecommand{\OrbitScaleRobustnessRandomExclusion}{%",
        r"\detokenize{"
        + summary["excluded_random_reason"]
        + "}}",
        r"\providecommand{\OrbitScaleRobustnessTargetedStatus}{"
        + targeted["status"]
        + "}",
        r"\providecommand{\OrbitScaleRobustnessBlockCells}{"
        + str(block["cell_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessBlockRoleMismatches}{"
        + str(block["role_mismatch_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessCoefficientCells}{"
        + str(coefficient["cell_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessCoefficientRoleMismatches}{"
        + str(coefficient["role_mismatch_count"])
        + "}",
        r"\providecommand{\OrbitScaleRobustnessOwnershipScalingData}{%",
        ownership_data,
        "}",
        r"\providecommand{\OrbitScaleRobustnessBlockData}{%",
        block_data,
        "}",
        r"\providecommand{\OrbitScaleRobustnessCoefficientData}{%",
        coefficient_data,
        "}",
        "% Ownership data columns: A, rho_o, samples, epoch wall ns,",
        "% exact kernel ns, residual ns, directory snapshot ns, validation ns.",
        "% The residual includes ownership/directory/protocol/runtime",
        "% bookkeeping and is not an ownership-only measurement.",
        "% Block data columns: b, cells, role mismatches, conversions,",
        "% certified state-traffic bytes, fallback state-traffic bytes.",
        "% Coefficient data rows follow the frozen profile order:",
        "% default, communication-heavy, metadata-heavy,",
        "% conversion-averse, imbalance-heavy.",
        "",
    ]
    return "\n".join(lines)


def _write_bytes(
    path: Path, content: bytes, *, replace: bool
) -> None:
    try:
        primary_campaign.atomic_bytes(path, content, replace=replace)
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def summarize(
    *,
    config_path: Path,
    raw_root: Path,
    processed_root: Path,
    robustness_root: Path | None,
    output_dir: Path,
    tex_output: Path,
    replace: bool,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = robustness.load_config(config_path)
    primary = verify_primary_evidence(
        config, raw_root=raw_root, processed_root=processed_root
    )
    horizon = summarize_primary_horizons(primary, config)
    ownership = summarize_ownership_scaling(primary, config)
    targeted_bundle = (
        verify_targeted_campaign(
            config,
            robustness_root,
            config_path=config_path,
        )
        if robustness_root is not None
        else None
    )
    targeted = summarize_targeted(config, targeted_bundle)
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "network_time_scope": "not_measured",
        "traffic_scope":
            "emulated_semantic_state_bytes_and_messages",
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "canonical_digest": canonical_digest(config),
        },
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "runner_path": str(Path(robustness.__file__).resolve()),
            "runner_sha256": sha256_file(
                Path(robustness.__file__).resolve()
            ),
            "primary_helper_path": str(
                Path(primary_campaign.__file__).resolve()
            ),
            "primary_helper_sha256": sha256_file(
                Path(primary_campaign.__file__).resolve()
            ),
        },
        "primary_evidence": primary["provenance"],
        "excluded_random_reason": config["excluded_random_reason"],
        "primary_horizon": horizon,
        "ownership_scaling": ownership,
        "targeted": targeted,
    }
    summary["summary_digest"] = canonical_digest(summary)

    output_dir = output_dir.resolve()
    tex_output = tex_output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "robustness.csv"
    manifest_path = output_dir / "manifest.json"
    try:
        primary_campaign.atomic_json(
            summary_path, summary, replace=replace
        )
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error
    write_csv(csv_path, csv_rows(summary), replace=replace)
    tex_content = render_tex(summary).encode("utf-8")
    _write_bytes(tex_output, tex_content, replace=replace)

    artifacts = [
        {
            "path": str(summary_path),
            "bytes": summary_path.stat().st_size,
            "sha256": sha256_file(summary_path),
        },
        {
            "path": str(csv_path),
            "bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        },
        {
            "path": str(tex_output),
            "bytes": tex_output.stat().st_size,
            "sha256": sha256_file(tex_output),
        },
    ]
    processed_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_kind": "orbitscale-robustness-processed-v1",
        "analysis": ANALYSIS_NAME,
        "network_time_scope": "not_measured",
        "config": summary["config"],
        "generator": summary["generator"],
        "primary_raw_manifest": primary["provenance"][
            "raw_manifest"
        ],
        "primary_processed_manifest": primary["provenance"][
            "processed_manifest"
        ],
        "targeted_manifest": targeted.get("manifest"),
        "artifacts": artifacts,
    }
    processed_manifest["manifest_digest"] = canonical_digest(
        processed_manifest
    )
    try:
        primary_campaign.atomic_json(
            manifest_path, processed_manifest, replace=replace
        )
    except primary_campaign.CampaignError as error:
        raise SummaryError(str(error)) from error
    return summary


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hash-verify and summarize primary/targeted OrbitScale "
            "robustness evidence. Physical network time is not measured."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--primary-raw-dir", type=Path)
    parser.add_argument("--primary-processed-dir", type=Path)
    parser.add_argument("--robustness-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tex-output", type=Path, default=DEFAULT_TEX_OUTPUT
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="replace existing derived outputs after full re-verification",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        config = robustness.load_config(arguments.config.resolve())
        raw_root = (
            arguments.primary_raw_dir
            if arguments.primary_raw_dir is not None
            else _resolve_config_path(
                config["primary_anchor"]["raw_root"],
                "primary raw root",
            )
        )
        processed_root = (
            arguments.primary_processed_dir
            if arguments.primary_processed_dir is not None
            else _resolve_config_path(
                config["primary_anchor"]["processed_root"],
                "primary processed root",
            )
        )
        summary = summarize(
            config_path=arguments.config,
            raw_root=raw_root,
            processed_root=processed_root,
            robustness_root=arguments.robustness_dir,
            output_dir=arguments.output_dir,
            tex_output=arguments.tex_output,
            replace=arguments.replace,
        )
        print(
            "OrbitScale robustness summary: "
            f"horizon={summary['primary_horizon']['status']}; "
            f"ownership={summary['ownership_scaling']['status']}; "
            f"targeted={summary['targeted']['status']}; "
            "network_time=not_measured",
            file=__import__("sys").stderr,
        )
        return 0
    except (
        SummaryError,
        robustness.RobustnessError,
        OSError,
        ValueError,
    ) as error:
        print(
            f"summarize_orbitscale_robustness: error: {error}",
            file=__import__("sys").stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
