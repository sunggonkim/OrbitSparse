#!/usr/bin/env python3
"""Verify and summarize the OrbitScale coefficient-boundary supplement."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import run_orbitscale_coefficient_boundary as boundary
import run_orbitscale_jetson as campaign


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = boundary.DEFAULT_CONFIG
DEFAULT_TEX_OUTPUT = (
    REPOSITORY_ROOT
    / "paper/generated/orbitscale-coefficient-boundary.tex"
)
SCHEMA_VERSION = 1
ANALYSIS_NAME = "orbitscale-coefficient-boundary-summary-v1"


class SummaryError(RuntimeError):
    """A fail-closed boundary summary error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SummaryError(message)


def canonical_digest(value: Any) -> str:
    return boundary.canonical_digest(value)


def sha256_file(path: Path) -> str:
    return boundary.sha256_file(path)


def load_json(path: Path) -> Any:
    try:
        return campaign.load_json(path)
    except campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def _record_path(
    root: Path, value: Any, label: str
) -> Path:
    require(isinstance(value, dict), f"{label} record is invalid")
    relative = value.get("path")
    require(
        isinstance(relative, str)
        and relative
        and not Path(relative).is_absolute()
        and ".." not in Path(relative).parts,
        f"{label} path is unsafe",
    )
    path = root / relative
    require(path.is_file(), f"{label} is missing: {relative}")
    require(
        value.get("bytes") == path.stat().st_size
        and value.get("sha256") == sha256_file(path),
        f"{label} hash/size differs: {relative}",
    )
    return path


def _read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    yield from campaign.stream_jsonl(path)


def _conversion_details(
    evidence_path: Path,
    task: boundary.robustness.RobustnessTask,
) -> dict[tuple[str, int], dict[str, Any]]:
    expected = {
        (topology, horizon)
        for topology in task.topologies
        for horizon in task.controller_horizons
    }
    conversions: dict[
        tuple[str, int], list[dict[str, Any]]
    ] = defaultdict(list)
    fallback_rows = 0
    for row in _read_jsonl(evidence_path):
        if row.get("policy") != "sparse_to_dense_fallback":
            continue
        fallback_rows += 1
        key = (
            str(row.get("topology_digest")),
            int(row.get("controller_horizon")),
        )
        require(
            key in expected,
            f"{task.task_id}: unexpected fallback replay {key}",
        )
        if row.get("converted_to_dense") is True:
            conversions[key].append(row)
    require(fallback_rows > 0, f"{task.task_id}: no fallback rows")
    result: dict[tuple[str, int], dict[str, Any]] = {}
    for key in sorted(expected):
        values = conversions.get(key, [])
        require(
            len(values) <= 1,
            f"{task.task_id}: multiple conversions in {key}",
        )
        if not values:
            result[key] = {
                "observed_conversion": False,
                "first_conversion_epoch": None,
                "fallback_reason": None,
                "input_active_blocks_at_conversion": None,
                "fallback_sparse_representation_bytes": None,
                "fallback_dense_representation_bytes": None,
                "predicted_sparse_total_cost": None,
                "predicted_dense_total_cost": None,
                "predicted_fallback_savings": None,
            }
            continue
        row = values[0]
        result[key] = {
            "observed_conversion": True,
            "first_conversion_epoch": int(row["epoch_index"]),
            "fallback_reason": str(row["fallback_reason"]),
            "input_active_blocks_at_conversion": int(
                row["input_active_blocks"]
            ),
            "fallback_sparse_representation_bytes": int(
                row["fallback_sparse_representation_bytes"]
            ),
            "fallback_dense_representation_bytes": int(
                row["fallback_dense_representation_bytes"]
            ),
            "predicted_sparse_total_cost": int(
                row["predicted_sparse_current_cost_total_cost"]
            ),
            "predicted_dense_total_cost": int(
                row["predicted_dense_suffix_cost_total_cost"]
            ),
            "predicted_fallback_savings": int(
                row["predicted_fallback_savings"]
            ),
        }
    return result


def verify_campaign(
    *,
    config: Mapping[str, Any],
    config_path: Path,
    raw_root: Path,
) -> dict[str, Any]:
    """Hash-verify every raw artifact and recompute every task validation."""
    raw_root = raw_root.resolve()
    manifest_path = raw_root / "manifest.json"
    require(
        manifest_path.is_file(),
        f"boundary manifest is missing: {manifest_path}",
    )
    manifest = load_json(manifest_path)
    require(isinstance(manifest, dict), "boundary manifest is invalid")
    try:
        boundary._verify_manifest_digest(manifest)
    except boundary.BoundaryError as error:
        raise SummaryError(str(error)) from error
    config_path = config_path.resolve()
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == boundary.EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("config", {}).get("sha256")
        == sha256_file(config_path)
        and manifest.get("config", {}).get("canonical_digest")
        == canonical_digest(config)
        and manifest.get("robustness_anchor")
        == config["robustness_anchor"]
        and manifest.get("boundary_comparisons")
        == config["boundary_comparisons"],
        "boundary manifest/config binding differs",
    )
    require(
        manifest.get("runner", {}).get("sha256")
        == sha256_file(Path(boundary.__file__).resolve()),
        "boundary runner hash differs from verifier",
    )
    inventory_path = _record_path(
        raw_root, manifest.get("raw_inventory"), "raw inventory"
    )
    inventory = load_json(inventory_path)
    require(isinstance(inventory, dict), "raw inventory is invalid")
    try:
        boundary.verify_inventory(raw_root, inventory)
    except boundary.BoundaryError as error:
        raise SummaryError(str(error)) from error

    schedule = boundary.expand_schedule(config)
    schedule_by_id = {task.task_id: task for task in schedule}
    schedule_path = _record_path(
        raw_root, manifest.get("schedule"), "boundary schedule"
    )
    schedule_rows = list(_read_jsonl(schedule_path))
    require(
        schedule_rows == [task.identity() for task in schedule]
        and manifest["schedule"].get("task_count") == 10
        and manifest["schedule"].get("schedule_digest")
        == canonical_digest(schedule_rows),
        "boundary schedule content/digest differs",
    )
    metadata_values = manifest.get("tasks")
    require(
        isinstance(metadata_values, list)
        and len(metadata_values) == 10,
        "boundary task manifest cardinality differs",
    )
    source_digest = manifest["source"]["source_tree_digest"]
    build_digest = manifest["build"]["build_digest"]
    binary_digest = manifest["build"]["binary_digest"]
    binary = Path(manifest["build"]["binary_path"])
    config_sha256 = manifest["config"]["sha256"]
    observed_ids: set[str] = set()
    cells: list[dict[str, Any]] = []
    for metadata_value in metadata_values:
        require(
            isinstance(metadata_value, dict),
            "boundary task metadata is invalid",
        )
        metadata = metadata_value
        task_value = metadata.get("task")
        require(
            isinstance(task_value, dict)
            and isinstance(task_value.get("task_id"), str),
            "boundary task identity is invalid",
        )
        task_id = task_value["task_id"]
        require(
            task_id in schedule_by_id and task_id not in observed_ids,
            f"unexpected/duplicated boundary task: {task_id}",
        )
        observed_ids.add(task_id)
        task = schedule_by_id[task_id]
        weight = boundary.task_metadata_weight(task)
        require(
            metadata.get("experiment") == boundary.EXPERIMENT
            and metadata.get("status") == "pass"
            and metadata.get("task") == task.identity()
            and metadata.get("task_digest")
            == canonical_digest(task.identity())
            and metadata.get("metadata_weight") == weight
            and metadata.get("returncode") == 0
            and metadata.get("timed_out") is False
            and metadata.get("semantic_execution_count") == 1
            and metadata.get("network_time_scope") == "not_measured",
            f"{task_id}: boundary task metadata differs",
        )
        task_path = raw_root / "raw/cells" / task_id / "task.json"
        require(
            task_path.is_file() and load_json(task_path) == metadata,
            f"{task_id}: task.json differs from manifest",
        )
        evidence_path = _record_path(
            raw_root, metadata.get("evidence"), f"{task_id} evidence"
        )
        _record_path(
            raw_root, metadata.get("stderr"), f"{task_id} stderr"
        )
        policy_coefficients = boundary.coefficients(config, weight)
        config_digest = boundary.task_config_digest(
            config_sha256, task
        )
        expected_command = boundary.task_command(
            task,
            binary=binary,
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            controller_version=boundary.CONTROLLER_VERSION,
            policy_coefficients=policy_coefficients,
        )
        require(
            metadata.get("command") == expected_command
            and metadata.get("command_digest")
            == canonical_digest(expected_command),
            f"{task_id}: command/coefficient seal differs",
        )
        validation = boundary.validate_task_output(
            evidence_path,
            task,
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            policy_coefficients=policy_coefficients,
            controller_version=boundary.CONTROLLER_VERSION,
        )
        for key, value in validation.items():
            require(
                metadata["evidence"].get(key) == value,
                f"{task_id}: sealed validation differs: {key}",
            )
        details = _conversion_details(evidence_path, task)
        for metric in validation["cell_metrics"]:
            key = (
                str(metric["topology"]),
                int(metric["controller_horizon"]),
            )
            detail = details[key]
            require(
                metric["observed_conversion"]
                == detail["observed_conversion"]
                and metric["first_conversion_epoch"]
                == detail["first_conversion_epoch"],
                f"{task_id}: conversion detail/metric differs in {key}",
            )
            cells.append(
                {
                    "task_id": task_id,
                    "seed": task.seed,
                    "metadata_weight": weight,
                    "topology": key[0],
                    "controller_horizon": key[1],
                    "expected_conversion": task.expected_conversion,
                    "role_mismatch": metric["role_mismatch"],
                    "fallback_policy_state_traffic_bytes": metric[
                        "fallback_policy_state_traffic_bytes"
                    ],
                    "fallback_policy_messages": metric[
                        "fallback_policy_messages"
                    ],
                    **detail,
                }
            )
    require(
        observed_ids == set(schedule_by_id)
        and len(cells) == 20
        and manifest.get("execution", {}).get("semantic_tasks") == 10
        and manifest.get("execution", {}).get("expected_policy_cells")
        == 20
        and manifest.get("execution", {}).get(
            "semantic_execution_count"
        )
        == 10,
        "boundary completion coverage differs",
    )
    return {
        "root": raw_root,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "cells": cells,
    }


def summarize_cells(
    config: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize observed boundaries without assuming an expected epoch."""
    require(len(cells) == 20, "boundary summary requires 20 cells")
    indexed: dict[tuple[int, int, str], dict[str, Any]] = {}
    for value in cells:
        cell = dict(value)
        key = (
            int(cell["seed"]),
            int(cell["metadata_weight"]),
            str(cell["topology"]),
        )
        require(
            key not in indexed
            and key[0] in boundary.SEEDS
            and key[1] in boundary.METADATA_WEIGHTS
            and key[2] in boundary.TOPOLOGIES
            and cell["controller_horizon"] == 4,
            f"invalid/duplicated boundary cell: {key}",
        )
        indexed[key] = cell
    expected = {
        (seed, weight, topology)
        for seed in boundary.SEEDS
        for weight in boundary.METADATA_WEIGHTS
        for topology in boundary.TOPOLOGIES
    }
    require(set(indexed) == expected, "boundary cells do not exhaust matrix")

    per_seed_weight: list[dict[str, Any]] = []
    for seed in boundary.SEEDS:
        for weight in boundary.METADATA_WEIGHTS:
            selected = [
                indexed[(seed, weight, topology)]
                for topology in boundary.TOPOLOGIES
            ]
            epochs = [
                cell["first_conversion_epoch"] for cell in selected
            ]
            traffic = [
                cell["fallback_policy_state_traffic_bytes"]
                for cell in selected
            ]
            per_seed_weight.append(
                {
                    "seed": seed,
                    "metadata_weight": weight,
                    "topology_cell_count": len(selected),
                    "conversion_count": sum(
                        bool(cell["observed_conversion"])
                        for cell in selected
                    ),
                    "role_mismatch_count": sum(
                        bool(cell["role_mismatch"]) for cell in selected
                    ),
                    "conversion_epoch_consistent_across_topologies":
                        len(set(epochs)) == 1,
                    "conversion_epochs": sorted(
                        {
                            int(epoch)
                            for epoch in epochs
                            if epoch is not None
                        }
                    ),
                    "fallback_traffic_consistent_across_topologies":
                        len(set(traffic)) == 1,
                    "fallback_policy_state_traffic_bytes": sorted(
                        {int(value) for value in traffic}
                    ),
                }
            )

    comparisons: list[dict[str, Any]] = []
    for comparison in config["boundary_comparisons"]:
        seed = comparison["seed"]
        lower_weight = comparison["lower_weight"]
        upper_weight = comparison["upper_weight"]
        for topology in boundary.TOPOLOGIES:
            lower = indexed[(seed, lower_weight, topology)]
            upper = indexed[(seed, upper_weight, topology)]
            decision_changed = (
                lower["observed_conversion"]
                != upper["observed_conversion"]
                or lower["first_conversion_epoch"]
                != upper["first_conversion_epoch"]
            )
            reason_changed = (
                lower["fallback_reason"] != upper["fallback_reason"]
            )
            traffic_changed = (
                lower["fallback_policy_state_traffic_bytes"]
                != upper["fallback_policy_state_traffic_bytes"]
            )
            comparisons.append(
                {
                    "seed": seed,
                    "topology": topology,
                    "lower_weight": lower_weight,
                    "upper_weight": upper_weight,
                    "lower_observed_conversion":
                        lower["observed_conversion"],
                    "upper_observed_conversion":
                        upper["observed_conversion"],
                    "lower_conversion_epoch":
                        lower["first_conversion_epoch"],
                    "upper_conversion_epoch":
                        upper["first_conversion_epoch"],
                    "lower_fallback_reason":
                        lower["fallback_reason"],
                    "upper_fallback_reason":
                        upper["fallback_reason"],
                    "lower_fallback_policy_state_traffic_bytes":
                        lower[
                            "fallback_policy_state_traffic_bytes"
                        ],
                    "upper_fallback_policy_state_traffic_bytes":
                        upper[
                            "fallback_policy_state_traffic_bytes"
                        ],
                    "decision_boundary_observed": decision_changed,
                    "fallback_reason_changed": reason_changed,
                    "traffic_boundary_observed": traffic_changed,
                }
            )
    observed_count = sum(
        bool(value["decision_boundary_observed"])
        for value in comparisons
    )
    status = (
        "OBSERVED"
        if observed_count == len(comparisons)
        else "PARTIAL"
        if observed_count
        else "NOT_OBSERVED"
    )
    return {
        "status": status,
        "cell_count": len(cells),
        "task_count": 10,
        "role_mismatch_count": sum(
            bool(cell["role_mismatch"]) for cell in cells
        ),
        "per_seed_weight": per_seed_weight,
        "comparisons": comparisons,
        "decision_boundary_observed_count": observed_count,
        "decision_boundary_comparison_count": len(comparisons),
        "cells": [dict(cell) for cell in sorted(
            cells,
            key=lambda value: (
                value["seed"],
                value["metadata_weight"],
                value["topology"],
            ),
        )],
    }


def _csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(
            value, sort_keys=True, separators=(",", ":")
        )
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return value


def csv_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {"record_type": "boundary_cell", **value}
        for value in summary["boundary"]["cells"]
    ]
    rows.extend(
        {"record_type": "boundary_comparison", **value}
        for value in summary["boundary"]["comparisons"]
    )
    rows.extend(
        {"record_type": "boundary_seed_weight", **value}
        for value in summary["boundary"]["per_seed_weight"]
    )
    return rows


def write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    replace: bool,
) -> None:
    require(bool(rows), "boundary CSV rows are empty")
    fields = ["record_type"] + sorted(
        {
            key
            for row in rows
            for key in row
            if key != "record_type"
        }
    )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=fields, lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {key: _csv_value(row.get(key)) for key in fields}
        )
    try:
        campaign.atomic_bytes(
            path, buffer.getvalue().encode("utf-8"), replace=replace
        )
    except campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def _tex_number(value: Any) -> str:
    if value is None:
        return "-1"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        require(math.isfinite(value), "TeX value is non-finite")
        return f"{value:.12g}"
    raise SummaryError(f"cannot render TeX number: {value!r}")


def render_tex(summary: Mapping[str, Any]) -> str:
    value = summary["boundary"]
    correctness = summary["correctness"]
    cell_rows = []
    for cell in value["cells"]:
        cell_rows.append(
            " & ".join(
                (
                    str(cell["seed"]),
                    str(cell["metadata_weight"]),
                    r"\detokenize{" + cell["topology"] + "}",
                    _tex_number(cell["observed_conversion"]),
                    _tex_number(cell["first_conversion_epoch"]),
                    str(cell["fallback_policy_state_traffic_bytes"]),
                    str(cell["fallback_policy_messages"]),
                    r"\detokenize{"
                    + str(cell["fallback_reason"] or "none")
                    + "}",
                )
            )
            + r"\\"
        )
    comparison_rows = []
    for comparison in value["comparisons"]:
        comparison_rows.append(
            " & ".join(
                (
                    str(comparison["seed"]),
                    r"\detokenize{" + comparison["topology"] + "}",
                    str(comparison["lower_weight"]),
                    str(comparison["upper_weight"]),
                    _tex_number(comparison["lower_conversion_epoch"]),
                    _tex_number(comparison["upper_conversion_epoch"]),
                    _tex_number(
                        comparison["decision_boundary_observed"]
                    ),
                    _tex_number(
                        comparison["traffic_boundary_observed"]
                    ),
                )
            )
            + r"\\"
        )
    lines = [
        "% Generated by scripts/summarize_orbitscale_coefficient_boundary.py.",
        "% Do not edit by hand.",
        r"\providecommand{\OrbitScaleCoefficientBoundaryStatus}{"
        + value["status"]
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryTasks}{10}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryCells}{20}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryObserved}{"
        + str(value["decision_boundary_observed_count"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryComparisons}{"
        + str(value["decision_boundary_comparison_count"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryRoleMismatches}{"
        + str(value["role_mismatch_count"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryExactnessFailures}{"
        + str(correctness["exactness_failure_total"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundarySupportMismatches}{"
        + str(correctness["support_mismatch_total"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundarySemanticViolations}{"
        + str(correctness["semantic_violation_total"])
        + "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryData}{%",
        "% seed & metadata weight & topology & converted & epoch &",
        "% fallback state-traffic bytes & messages & reason",
        "%\n".join(cell_rows),
        "}",
        r"\providecommand{\OrbitScaleCoefficientBoundaryComparisonData}{%",
        "% seed & topology & lower weight & upper weight & lower epoch &",
        "% upper epoch & decision changed & traffic changed",
        "%\n".join(comparison_rows),
        "}",
        "% Epoch -1 denotes no observed conversion.",
        "% Physical network time was not measured.",
        "",
    ]
    return "\n".join(lines)


def _write_bytes(
    path: Path, content: bytes, *, replace: bool
) -> None:
    try:
        campaign.atomic_bytes(path, content, replace=replace)
    except campaign.CampaignError as error:
        raise SummaryError(str(error)) from error


def summarize(
    *,
    config_path: Path,
    raw_root: Path,
    output_dir: Path,
    tex_output: Path,
    replace: bool,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = boundary.load_config(config_path)
    verified = verify_campaign(
        config=config,
        config_path=config_path,
        raw_root=raw_root,
    )
    boundary_summary = summarize_cells(config, verified["cells"])
    task_values = verified["manifest"]["tasks"]
    correctness = {
        "pass": True,
        "exactness_failure_total": sum(
            value["evidence"]["exactness_failures"]
            for value in task_values
        ),
        "support_mismatch_total": sum(
            value["evidence"]["support_mismatch_total"]
            for value in task_values
        ),
        "semantic_violation_total": sum(
            sum(value["evidence"]["zero_violation_totals"].values())
            for value in task_values
        ),
    }
    require(
        correctness["exactness_failure_total"] == 0
        and correctness["support_mismatch_total"] == 0
        and correctness["semantic_violation_total"] == 0,
        "boundary correctness gate failed",
    )
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "network_time_scope": "not_measured",
        "traffic_scope": "emulated_semantic_state_bytes_and_messages",
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "canonical_digest": canonical_digest(config),
        },
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "runner_path": str(Path(boundary.__file__).resolve()),
            "runner_sha256": sha256_file(
                Path(boundary.__file__).resolve()
            ),
        },
        "raw_campaign": {
            "path": str(verified["manifest_path"]),
            "sha256": sha256_file(verified["manifest_path"]),
            "manifest_digest": verified["manifest"]["manifest_digest"],
        },
        "correctness": correctness,
        "boundary": boundary_summary,
    }
    summary["summary_digest"] = canonical_digest(summary)

    output_dir = output_dir.resolve()
    tex_output = tex_output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "coefficient-boundary.csv"
    manifest_path = output_dir / "manifest.json"
    try:
        campaign.atomic_json(
            summary_path, summary, replace=replace
        )
    except campaign.CampaignError as error:
        raise SummaryError(str(error)) from error
    write_csv(csv_path, csv_rows(summary), replace=replace)
    _write_bytes(
        tex_output, render_tex(summary).encode("utf-8"), replace=replace
    )
    artifacts = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in (summary_path, csv_path, tex_output)
    ]
    processed: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_kind":
            "orbitscale-coefficient-boundary-processed-v1",
        "analysis": ANALYSIS_NAME,
        "config": summary["config"],
        "generator": summary["generator"],
        "raw_campaign": summary["raw_campaign"],
        "artifacts": artifacts,
    }
    processed["manifest_digest"] = canonical_digest(processed)
    try:
        campaign.atomic_json(
            manifest_path, processed, replace=replace
        )
    except campaign.CampaignError as error:
        raise SummaryError(str(error)) from error
    return summary


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hash-verify and summarize the OrbitScale adjacent-integer "
            "coefficient-boundary supplement."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tex-output", type=Path, default=DEFAULT_TEX_OUTPUT
    )
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        summary = summarize(
            config_path=arguments.config,
            raw_root=arguments.raw_dir,
            output_dir=arguments.output_dir,
            tex_output=arguments.tex_output,
            replace=arguments.replace,
        )
        print(
            "OrbitScale coefficient boundary: "
            f"status={summary['boundary']['status']}; "
            f"observed={summary['boundary']['decision_boundary_observed_count']}"
            f"/{summary['boundary']['decision_boundary_comparison_count']}; "
            "violations=0; network_time=not_measured",
            file=__import__("sys").stderr,
        )
        return 0
    except (
        SummaryError,
        boundary.BoundaryError,
        OSError,
        ValueError,
    ) as error:
        print(
            "summarize_orbitscale_coefficient_boundary: "
            f"error: {error}",
            file=__import__("sys").stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
