#!/usr/bin/env python3
"""Validate and summarize a sealed exact-qubit scaling campaign."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import run_exact_qubit_scaling as campaign


SCHEMA_VERSION = campaign.SCHEMA_VERSION


def _median(values: list[float], label: str) -> float:
    campaign.require(bool(values), f"{label} has no observations")
    campaign.require(
        all(math.isfinite(value) for value in values),
        f"{label} contains a non-finite observation",
    )
    return float(statistics.median(values))


def _geometric_mean(values: list[float], label: str) -> float:
    campaign.require(bool(values), f"{label} has no observations")
    campaign.require(
        all(math.isfinite(value) and value > 0.0 for value in values),
        f"{label} must contain finite positive observations",
    )
    return math.exp(math.fsum(math.log(value) for value in values)
                    / len(values))


def _linear_fit(xs: list[float], ys: list[float],
                label: str) -> dict[str, float]:
    campaign.require(
        len(xs) == len(ys) and len(xs) >= 2,
        f"{label} requires at least two aligned points",
    )
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    denominator = math.fsum((value - x_mean) ** 2 for value in xs)
    campaign.require(denominator > 0.0, f"{label} has no x variation")
    slope = (
        math.fsum(
            (x_value - x_mean) * (y_value - y_mean)
            for x_value, y_value in zip(xs, ys, strict=True)
        )
        / denominator
    )
    intercept = y_mean - slope * x_mean
    residual = math.fsum(
        (
            y_value - (intercept + slope * x_value)
        ) ** 2
        for x_value, y_value in zip(xs, ys, strict=True)
    )
    total = math.fsum((value - y_mean) ** 2 for value in ys)
    r_squared = 1.0 if total == 0.0 else 1.0 - residual / total
    return {
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def _variant_map(
    envelopes: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    label: str,
) -> dict[tuple[Any, ...], dict[str, dict[str, Any]]]:
    result: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for envelope in envelopes:
        task = envelope["task"]
        key = tuple(task[field] for field in key_fields)
        variant = str(task["variant"])
        variants = result.setdefault(key, {})
        campaign.require(
            variant not in variants,
            f"{label} duplicates {key}/{variant}",
        )
        variants[variant] = envelope
    return result


def _replay_evidence(envelope: dict[str, Any]) -> dict[str, Any]:
    record = envelope["record"]
    return {
        "task_id": envelope["task_id"],
        "record_sha256": envelope["record_sha256"],
        "relative_l2": float(record["relative_l2"]),
        "fidelity": float(record["fidelity"]),
        "norm_drift": float(record["norm_drift"]),
        "norm_drift_tolerance": float(record["norm_drift_tolerance"]),
        "final_state_amplitudes": int(record["final_state_amplitudes"]),
        "exact_support_amplitudes":
            int(record["exact_support_amplitudes"]),
        "final_state_export_elapsed_ns":
            float(record["final_state_export_elapsed_ns"]),
        "final_state_digest_elapsed_ns":
            float(record["final_state_digest_elapsed_ns"]),
        "final_state_layout_restore_elapsed_ns":
            float(record["final_state_layout_restore_elapsed_ns"]),
        "final_state_digest": record["final_state_digest"],
        "final_state_semantic_digest":
            record["final_state_semantic_digest"],
        "exact_support_digest": record["exact_support_digest"],
        "verification_backend": record["verification_backend"],
        "accuracy_scope": record["accuracy_scope"],
        "final_state_evidence_scope":
            record["final_state_evidence_scope"],
        "execution_policy_digest": record["execution_policy_digest"],
        "execution_policy_digest_algorithm":
            record["execution_policy_digest_algorithm"],
        "execution_policy_digest_scope":
            record["execution_policy_digest_scope"],
    }


def _repeat_row(
    dense: dict[str, Any],
    sparse: dict[str, Any],
    replays: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    dense_task = dense["task"]
    sparse_task = sparse["task"]
    for field in (
        "cell_id",
        "family",
        "builtin",
        "qubits",
        "pair_index",
        "thermal_block",
        "seed",
    ):
        campaign.require(
            dense_task[field] == sparse_task[field],
            f"paired repeat differs in {field}",
        )
    dense_metrics = dense["metrics"]
    sparse_metrics = sparse["metrics"]
    dense_elapsed = float(dense_metrics["elapsed_ns"])
    sparse_elapsed = float(sparse_metrics["elapsed_ns"])
    dense_peak = int(dense_metrics["peak_allocated_bytes"])
    dense_persistent = int(
        dense_metrics["persistent_allocated_bytes"]
    )
    sparse_peak = int(sparse_metrics["peak_allocated_bytes"])
    sparse_persistent = int(
        sparse_metrics["persistent_allocated_bytes"]
    )
    campaign.require(
        dense_elapsed > 0.0 and sparse_elapsed > 0.0,
        "paired elapsed time must be positive",
    )
    campaign.require(
        dense_peak > 0 and dense_persistent > 0,
        "dense memory denominators must be positive",
    )
    replay_key = (dense_task["cell_id"],)
    replay_pair = replays.get(replay_key)
    campaign.require(
        replay_pair is not None
        and set(replay_pair) == set(campaign.VARIANT_IDS),
        f"replay evidence is incomplete for {dense_task['cell_id']}",
    )
    return {
        "cell_id": dense_task["cell_id"],
        "family": dense_task["family"],
        "builtin": dense_task["builtin"],
        "qubits": int(dense_task["qubits"]),
        "repeat": int(dense_task["pair_index"]),
        "execution_order": [
            (
                "vendor_dense"
                if dense_task["pair_position"] == position
                else "exact_sparse"
            )
            for position in (0, 1)
        ],
        "thermal_block": int(dense_task["thermal_block"]),
        "seed": int(dense_task["seed"]),
        "dense_task_id": dense["task_id"],
        "sparse_task_id": sparse["task_id"],
        "dense_record_sha256": dense["record_sha256"],
        "sparse_record_sha256": sparse["record_sha256"],
        "dense_execution_policy_digest":
            dense["joins"]["execution_policy_digest"],
        "sparse_execution_policy_digest":
            sparse["joins"]["execution_policy_digest"],
        "dense_elapsed_ns": dense_elapsed,
        "sparse_elapsed_ns": sparse_elapsed,
        "paired_speedup_dense_over_sparse":
            dense_elapsed / sparse_elapsed,
        "exact_final_active_blocks":
            int(sparse_metrics["final_active_blocks"]),
        "exact_peak_active_blocks":
            int(sparse_metrics["peak_active_blocks"]),
        "logical_blocks": int(sparse_metrics["logical_blocks"]),
        "exact_final_block_density":
            float(sparse_metrics["final_block_density"]),
        "exact_peak_block_density":
            float(sparse_metrics["peak_block_density"]),
        "dense_peak_allocated_bytes": dense_peak,
        "sparse_peak_allocated_bytes": sparse_peak,
        "peak_memory_dense_over_sparse":
            dense_peak / sparse_peak if sparse_peak > 0 else None,
        "peak_memory_reduction_fraction":
            1.0 - sparse_peak / dense_peak,
        "dense_persistent_allocated_bytes": dense_persistent,
        "sparse_persistent_allocated_bytes": sparse_persistent,
        "persistent_memory_dense_over_sparse": (
            dense_persistent / sparse_persistent
            if sparse_persistent > 0 else None
        ),
        "persistent_memory_reduction_fraction":
            1.0 - sparse_persistent / dense_persistent,
        "candidate_blocks_total":
            int(sparse_metrics["candidate_blocks_total"]),
        "finalization_actions":
            int(sparse_metrics["finalization_actions"]),
        "finalization_sparse_inverse_builds":
            int(sparse_metrics["finalization_sparse_inverse_builds"]),
        "structural_zero_decisions":
            int(sparse_metrics["structural_zero_decisions"]),
        "structural_false_zero_events":
            int(sparse_metrics["structural_false_zero_events"]),
        "external_all_active_direct_commits":
            int(sparse_metrics["external_all_active_direct_commits"]),
        "external_diagonal_support_fast_path_commits": int(
            sparse_metrics[
                "external_diagonal_support_fast_path_commits"
            ]
        ),
        "sparse_inverse_radix_sort_builds":
            int(sparse_metrics["sparse_inverse_radix_sort_builds"]),
        "sparse_inverse_sorted_validation_builds": int(
            sparse_metrics[
                "sparse_inverse_sorted_validation_builds"
            ]
        ),
        "correctness_replay": {
            variant: _replay_evidence(replay_pair[variant])
            for variant in campaign.VARIANT_IDS
        },
    }


def _cell_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    campaign.require(len(rows) == 10, "cell must contain ten repeats")
    rows = sorted(rows, key=lambda row: int(row["repeat"]))
    campaign.require(
        [row["repeat"] for row in rows] == list(range(10)),
        "cell repeat identities differ",
    )
    speedups = [
        float(row["paired_speedup_dense_over_sparse"])
        for row in rows
    ]
    dense_times = [float(row["dense_elapsed_ns"]) for row in rows]
    sparse_times = [float(row["sparse_elapsed_ns"]) for row in rows]
    peak_reductions = [
        float(row["peak_memory_reduction_fraction"]) for row in rows
    ]
    persistent_reductions = [
        float(row["persistent_memory_reduction_fraction"])
        for row in rows
    ]
    final_densities = [
        float(row["exact_final_block_density"]) for row in rows
    ]
    peak_densities = [
        float(row["exact_peak_block_density"]) for row in rows
    ]
    negative_repeat_ids = [
        int(row["repeat"])
        for row in rows
        if float(row["paired_speedup_dense_over_sparse"]) < 1.0
    ]
    return {
        "cell_id": rows[0]["cell_id"],
        "family": rows[0]["family"],
        "builtin": rows[0]["builtin"],
        "qubits": rows[0]["qubits"],
        "repeat_count": len(rows),
        "paired_speedup_median": _median(speedups, "cell speedup"),
        "paired_speedup_geomean":
            _geometric_mean(speedups, "cell speedup"),
        "paired_speedup_min": min(speedups),
        "paired_speedup_max": max(speedups),
        "negative_repeat_count": len(negative_repeat_ids),
        "negative_repeat_ids": negative_repeat_ids,
        "dense_elapsed_ns_median": _median(
            dense_times, "dense elapsed time"
        ),
        "sparse_elapsed_ns_median": _median(
            sparse_times, "sparse elapsed time"
        ),
        "exact_final_block_density_median": _median(
            final_densities, "final block density"
        ),
        "exact_final_block_density_min": min(final_densities),
        "exact_final_block_density_max": max(final_densities),
        "exact_peak_block_density_median": _median(
            peak_densities, "peak block density"
        ),
        "exact_peak_block_density_min": min(peak_densities),
        "exact_peak_block_density_max": max(peak_densities),
        "peak_memory_reduction_fraction_median": _median(
            peak_reductions, "peak memory reduction"
        ),
        "persistent_memory_reduction_fraction_median": _median(
            persistent_reductions, "persistent memory reduction"
        ),
        "candidate_blocks_total": sum(
            int(row["candidate_blocks_total"]) for row in rows
        ),
        "finalization_actions_total": sum(
            int(row["finalization_actions"]) for row in rows
        ),
        "finalization_sparse_inverse_builds_total": sum(
            int(row["finalization_sparse_inverse_builds"])
            for row in rows
        ),
        "structural_zero_decisions_total": sum(
            int(row["structural_zero_decisions"]) for row in rows
        ),
        "structural_false_zero_events_total": sum(
            int(row["structural_false_zero_events"]) for row in rows
        ),
        "external_all_active_direct_commits_total": sum(
            int(row["external_all_active_direct_commits"])
            for row in rows
        ),
        "external_diagonal_support_fast_path_commits_total": sum(
            int(row["external_diagonal_support_fast_path_commits"])
            for row in rows
        ),
        "sparse_inverse_radix_sort_builds_total": sum(
            int(row["sparse_inverse_radix_sort_builds"])
            for row in rows
        ),
        "sparse_inverse_sorted_validation_builds_total": sum(
            int(row["sparse_inverse_sorted_validation_builds"])
            for row in rows
        ),
        "correctness_replay": rows[0]["correctness_replay"],
    }


def _family_scaling(cells: list[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(cells, key=lambda cell: int(cell["qubits"]))
    campaign.require(
        [int(cell["qubits"]) for cell in ordered] == [18, 20, 22, 24, 26],
        "family qubit scaling points differ",
    )
    qubits = [float(cell["qubits"]) for cell in ordered]
    dense_log2 = [
        math.log2(float(cell["dense_elapsed_ns_median"]))
        for cell in ordered
    ]
    sparse_log2 = [
        math.log2(float(cell["sparse_elapsed_ns_median"]))
        for cell in ordered
    ]
    speedup_log2 = [
        math.log2(float(cell["paired_speedup_median"]))
        for cell in ordered
    ]
    dense_fit = _linear_fit(qubits, dense_log2, "dense q scaling")
    sparse_fit = _linear_fit(qubits, sparse_log2, "sparse q scaling")
    speedup_fit = _linear_fit(
        qubits, speedup_log2, "speedup q scaling"
    )
    observed = next(
        (
            int(cell["qubits"])
            for cell in ordered
            if float(cell["paired_speedup_median"]) >= 1.0
        ),
        None,
    )
    denominator = dense_fit["slope"] - sparse_fit["slope"]
    modeled = (
        (sparse_fit["intercept"] - dense_fit["intercept"])
        / denominator
        if abs(denominator) > 1.0e-15
        else None
    )
    return {
        "family": ordered[0]["family"],
        "qubit_points": [int(value) for value in qubits],
        "dense_log2_elapsed_ns_per_qubit": dense_fit,
        "sparse_log2_elapsed_ns_per_qubit": sparse_fit,
        "log2_paired_median_speedup_per_qubit": speedup_fit,
        "first_observed_q_with_median_speedup_ge_1": observed,
        "modeled_equal_time_crossover_q": modeled,
        "modeled_crossover_is_extrapolation": (
            modeled is not None
            and not (min(qubits) <= modeled <= max(qubits))
        ),
        "observed_cells": [
            {
                "qubits": int(cell["qubits"]),
                "paired_speedup_median":
                    float(cell["paired_speedup_median"]),
                "exact_final_block_density_median":
                    float(cell["exact_final_block_density_median"]),
                "exact_peak_block_density_median":
                    float(cell["exact_peak_block_density_median"]),
            }
            for cell in ordered
        ],
    }


def summarize_records(
    measured: list[dict[str, Any]],
    replays: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    measured_pairs = _variant_map(
        measured,
        key_fields=("cell_id", "pair_index"),
        label="measured pair",
    )
    replay_pairs = _variant_map(
        replays,
        key_fields=("cell_id",),
        label="correctness replay",
    )
    campaign.require(
        len(measured_pairs) == 150,
        "summary requires 150 paired measured repeats",
    )
    campaign.require(
        len(replay_pairs) == 15,
        "summary requires 15 replay cells",
    )
    sealed_variant_policy: dict[str, dict[str, Any]] = {}
    for envelope in measured:
        variant = str(envelope["task"]["variant"])
        record = envelope["record"]
        policy = {
            "backend": record["backend"],
            "execution_policy_digest":
                record["execution_policy_digest"],
            "execution_policy_digest_algorithm":
                record["execution_policy_digest_algorithm"],
            "execution_policy_digest_scope":
                record["execution_policy_digest_scope"],
            **{
                field: record[record_field]
                for field, record_field
                in campaign.POLICY_RECORD_FIELDS.items()
            },
        }
        previous = sealed_variant_policy.setdefault(variant, policy)
        campaign.require(
            previous == policy,
            f"summary observed policy drift for {variant}",
        )
    campaign.require(
        set(sealed_variant_policy) == set(campaign.VARIANT_IDS),
        "summary variant policy evidence is incomplete",
    )
    campaign.require(
        sealed_variant_policy["vendor_dense"]["gate_scratch_reuse"]
        is False
        and sealed_variant_policy["exact_sparse"]["gate_scratch_reuse"]
        is True,
        "summary gate-scratch-reuse policy differs from sealed campaign",
    )
    repeat_rows: list[dict[str, Any]] = []
    for key in sorted(measured_pairs):
        pair = measured_pairs[key]
        campaign.require(
            set(pair) == set(campaign.VARIANT_IDS),
            f"measured pair is incomplete: {key}",
        )
        repeat_rows.append(
            _repeat_row(
                pair["vendor_dense"],
                pair["exact_sparse"],
                replay_pairs,
            )
        )
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in repeat_rows:
        by_cell.setdefault(str(row["cell_id"]), []).append(row)
    campaign.require(len(by_cell) == 15, "summary cell count differs")
    cell_rows = [
        _cell_row(by_cell[cell_id]) for cell_id in sorted(by_cell)
    ]
    by_family: dict[str, list[dict[str, Any]]] = {}
    for cell in cell_rows:
        by_family.setdefault(str(cell["family"]), []).append(cell)
    campaign.require(len(by_family) == 3, "summary family count differs")
    family_rows = [
        _family_scaling(by_family[family])
        for family in sorted(by_family)
    ]
    speedups = [
        float(row["paired_speedup_dense_over_sparse"])
        for row in repeat_rows
    ]
    negative_repeats = [
        {
            "cell_id": row["cell_id"],
            "family": row["family"],
            "qubits": row["qubits"],
            "repeat": row["repeat"],
            "paired_speedup_dense_over_sparse":
                row["paired_speedup_dense_over_sparse"],
        }
        for row in repeat_rows
        if float(row["paired_speedup_dense_over_sparse"]) < 1.0
    ]
    reasons = manifest.get("qualification_reasons")
    campaign.require(
        isinstance(reasons, list)
        and all(isinstance(reason, str) for reason in reasons),
        "manifest qualification reasons are malformed",
    )
    campaign.require(
        manifest.get("exploratory_only") is True
        and manifest.get("promotion_eligible") is False,
        "summary input is not exploratory-only",
    )
    campaign.require(
        manifest.get("negative_results_preserved") is True,
        "manifest does not preserve negative results",
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": campaign.EXPERIMENT,
        "status": "PASS",
        "qualification": "exploratory_only",
        "exploratory_only": True,
        "promotion_eligible": False,
        "qualification_reasons": list(reasons),
        "negative_results_preserved": True,
        "execution_policy_digest_required":
            manifest["execution_policy_digest_required"],
        "execution_policy_digest_scope":
            manifest["execution_policy_digest_scope"],
        "seed_count": int(manifest["seed_count"]),
        "thermal_block_count": int(
            manifest["thermal_block_count"]
        ),
        "paired_repeat_count": len(repeat_rows),
        "cell_count": len(cell_rows),
        "family_count": len(family_rows),
        "paired_speedup_overall_median": _median(
            speedups, "overall paired speedup"
        ),
        "paired_speedup_overall_geomean": _geometric_mean(
            speedups, "overall paired speedup"
        ),
        "negative_repeat_count": len(negative_repeats),
        "negative_repeats": negative_repeats,
        "false_zero_events_total": sum(
            int(row["structural_false_zero_events"])
            for row in repeat_rows
        ),
        "finalization_sparse_inverse_builds_total": sum(
            int(row["finalization_sparse_inverse_builds"])
            for row in repeat_rows
        ),
        "external_diagonal_support_fast_path_commits_total": sum(
            int(
                row[
                    "external_diagonal_support_fast_path_commits"
                ]
            )
            for row in repeat_rows
        ),
        "sealed_variant_policy": sealed_variant_policy,
        "family_q_scaling": family_rows,
        "cells": cell_rows,
        "paired_repeats": repeat_rows,
        "source_evidence": {
            "config_sha256": manifest["config_sha256"],
            "runner_sha256": manifest["runner_sha256"],
            "orchestrator_sha256":
                manifest["orchestrator_sha256"],
            "platform_sha256": manifest["platform_sha256"],
            "schedule_sha256": manifest["schedule_sha256"],
            "provenance_sha256": manifest["provenance_sha256"],
            "records_sha256": manifest["records_sha256"],
            "raw_inventory_sha256":
                manifest["raw_inventory_sha256"],
            "raw_inventory_digest":
                manifest["raw_inventory_digest"],
        },
    }


def load_and_validate(
    input_dir: Path, config_path: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]],
           dict[str, Any]]:
    config_path = config_path.resolve()
    input_dir = input_dir.resolve()
    config = campaign.load_config(config_path)
    platform = campaign.platform_path(config)
    manifest = campaign.verify_sealed_artifact(
        input_dir,
        config_sha256=campaign.file_sha256(config_path),
        platform_sha256=campaign.file_sha256(platform),
    )
    schedule = campaign.build_schedule(config)
    campaign.require(
        campaign.read_jsonl(input_dir / "schedule.jsonl") == schedule,
        "artifact schedule differs from sealed config",
    )
    schedule_by_id = {
        str(task["task_id"]): task for task in schedule
    }
    variants = {
        str(variant["id"]): variant for variant in config["variants"]
    }

    def validate_role(
        relative: str, role: str
    ) -> list[dict[str, Any]]:
        envelopes = campaign.read_jsonl(input_dir / relative)
        seen: set[str] = set()
        for envelope in envelopes:
            task_id = envelope.get("task_id")
            campaign.require(
                isinstance(task_id, str)
                and task_id not in seen
                and task_id in schedule_by_id,
                f"{role} evidence is unknown, duplicated, or replayed",
            )
            task = schedule_by_id[task_id]
            campaign.require(
                task["role"] == role,
                f"{role} evidence contains another role",
            )
            campaign.validate_envelope(
                envelope,
                config,
                task,
                variants[str(task["variant"])],
            )
            seen.add(task_id)
        return envelopes

    measured = validate_role("raw/measured.jsonl", "measured")
    replays = validate_role(
        "raw/replays.jsonl", "correctness_replay"
    )
    campaign.validate_campaign_joins(measured, replays, schedule)
    return measured, replays, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-exact-qubit-scaling.json"
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (
        args.output.resolve()
        if args.output is not None
        else args.input_dir.resolve() / "summary.json"
    )
    measured, replays, manifest = load_and_validate(
        args.input_dir, args.config
    )
    summary = summarize_records(measured, replays, manifest)
    campaign.write_json(output, summary)
    print(
        json.dumps(
            {
                "status": "PASS",
                "qualification": "exploratory_only",
                "promotion_eligible": False,
                "paired_repeats": summary["paired_repeat_count"],
                "negative_repeats": summary["negative_repeat_count"],
                "output": str(output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError,
            json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
