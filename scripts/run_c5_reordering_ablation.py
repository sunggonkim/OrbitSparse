#!/usr/bin/env python3
"""Run the executable subset of the C5 exact-reordering ablation.

This is deliberately an exploratory Jetson harness, not a publication runner.
It refuses to disguise the active-ID orbit planner as R3 physical-slot
reordering and refuses to execute R5 until a basis/conjugation/restore path
exists.  Timed records charge proof/layout preprocessing and the measured
canonical wire inverse.  Correctness replays remain separate and enable the
full gate/density trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
from pathlib import Path
from statistics import median
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VARIANTS: dict[str, tuple[bool, str | None, str | None]] = {
    "R0": (True, "identity", "identity"),
    "R1": (True, "planned", "identity"),
    "R2": (True, "identity", "greedy-locality"),
    "R3": (False, None, None),
    "R4": (True, "planned", "greedy-locality"),
    "R5": (False, None, None),
}
EXECUTABLE_VARIANTS = frozenset(
    key for key, (implemented, _, _) in EXPECTED_VARIANTS.items()
    if implemented
)
FIXED_POLICY_FLAGS = {
    "certified_support": (
        "--certified-support", "--no-certified-support"
    ),
    "deferred_monomial_epoch": (
        "--deferred-monomial-epoch", "--no-deferred-monomial-epoch"
    ),
    "affine_phase_compiler": (
        "--affine-phase-compiler", "--no-affine-phase-compiler"
    ),
    "block_phase_frame": (
        "--block-phase-frame", "--no-block-phase-frame"
    ),
    "active_id_orbit_planner": (
        "--active-id-orbit-planner", "--no-active-id-orbit-planner"
    ),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def short_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()[:24]


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(
    path: Path, values: Iterable[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        for value in values:
            stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def positive_integer(value: Any, label: str, minimum: int = 1) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} must be an integer >= {minimum}",
    )
    return int(value)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict), "C5 config must be an object")
    require(config.get("schema_version") == 1, "unsupported C5 schema")
    require(
        config.get("experiment")
        == "jetson-c5-exact-reordering-ablation",
        "wrong C5 experiment identifier",
    )
    require(
        config.get("qualification")
        == "exploratory_uncontrolled_clock_smoke",
        "this harness must remain explicitly exploratory",
    )
    require(
        config.get("precision") in {"fp32", "fp64"},
        "invalid precision",
    )
    require(
        config.get("numerical_contract")
        in {"strict", "accumulated-v1"},
        "invalid numerical contract",
    )
    require(
        config.get("backend") == "block_sparse_cuda",
        "C5 smoke backend must remain block_sparse_cuda",
    )
    positive_integer(
        config.get("warmup_iterations"), "warmup_iterations", minimum=0
    )
    positive_integer(
        config.get("measured_repetitions"), "measured_repetitions"
    )
    seeds = config.get("instance_seeds")
    require(
        isinstance(seeds, list)
        and seeds
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
            for value in seeds
        )
        and len(set(seeds)) == len(seeds),
        "instance_seeds must be unique non-negative integers",
    )
    production = config.get("production_counts")
    require(isinstance(production, dict), "production_counts is missing")
    positive_integer(
        production.get("warmup_iterations"),
        "production warmup_iterations",
        minimum=10,
    )
    positive_integer(
        production.get("measured_repetitions"),
        "production measured_repetitions",
        minimum=100,
    )
    production_seeds = production.get("instance_seeds")
    require(
        isinstance(production_seeds, list)
        and len(production_seeds) >= 5
        and len(set(production_seeds)) == len(production_seeds)
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0
            for value in production_seeds
        ),
        "production instance_seeds must contain >=5 unique seeds",
    )

    policy = config.get("fixed_backend_policy")
    require(isinstance(policy, dict), "fixed_backend_policy is missing")
    require(
        set(policy) == set(FIXED_POLICY_FLAGS)
        and all(type(value) is bool for value in policy.values()),
        "fixed_backend_policy differs from the audited policy surface",
    )

    families = config.get("families")
    require(isinstance(families, list) and families, "families are empty")
    family_ids: set[str] = set()
    for family in families:
        require(isinstance(family, dict), "family must be an object")
        identifier = family.get("id")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in family_ids,
            "family IDs must be unique non-empty strings",
        )
        family_ids.add(identifier)
        require(
            isinstance(family.get("builtin"), str)
            and bool(family["builtin"]),
            f"{identifier}: builtin is missing",
        )
        qubits = positive_integer(family.get("qubits"), f"{identifier}.qubits")
        require(qubits <= 20, f"{identifier}: correctness smoke exceeds q20")
        positive_integer(
            family.get("depth"), f"{identifier}.depth", minimum=0
        )
        positive_integer(
            family.get("active_qubits"),
            f"{identifier}.active_qubits",
            minimum=0,
        )
        positive_integer(
            family.get("epochs"), f"{identifier}.epochs", minimum=0
        )
        block_bits = positive_integer(
            family.get("block_bits"), f"{identifier}.block_bits", minimum=0
        )
        require(block_bits <= qubits, f"{identifier}: block_bits exceeds q")

    variants = config.get("variants")
    require(
        isinstance(variants, list)
        and len(variants) == len(EXPECTED_VARIANTS),
        "C5 variants must enumerate R0 through R5",
    )
    by_id = {
        str(variant.get("id")): variant
        for variant in variants
        if isinstance(variant, dict)
    }
    require(
        set(by_id) == set(EXPECTED_VARIANTS),
        "C5 variants must be exactly R0 through R5",
    )
    for identifier, (
        implemented,
        wire_layout,
        gate_schedule,
    ) in EXPECTED_VARIANTS.items():
        variant = by_id[identifier]
        require(
            variant.get("implemented") is implemented
            and variant.get("wire_layout") == wire_layout
            and variant.get("gate_schedule") == gate_schedule,
            f"{identifier}: executable transformation contract changed",
        )
        if implemented:
            require(
                isinstance(variant.get("semantic_authority"), str)
                and bool(variant["semantic_authority"]),
                f"{identifier}: semantic authority is missing",
            )
        else:
            require(
                isinstance(variant.get("blocked_by"), str)
                and bool(variant["blocked_by"]),
                f"{identifier}: blocked boundary is missing",
            )

    matrix = config.get("kill_matrix")
    require(
        isinstance(matrix, list)
        and [item.get("criterion") for item in matrix]
        == [
            "exact_semantics",
            "realized_opportunity",
            "net_data_motion",
            "end_to_end_pareto",
            "held_out_safety",
        ],
        "C5 kill matrix is incomplete or reordered",
    )
    return config


def effective_axes(
    config: dict[str, Any], *, production: bool
) -> tuple[int, int, list[int]]:
    source = config["production_counts"] if production else config
    return (
        int(source["warmup_iterations"]),
        int(source["measured_repetitions"]),
        [int(value) for value in source["instance_seeds"]],
    )


def build_schedule(
    config: dict[str, Any], *, production: bool = False
) -> list[dict[str, Any]]:
    warmups, measurements, seeds = effective_axes(
        config, production=production
    )
    executable = [
        variant for variant in config["variants"]
        if variant["id"] in EXECUTABLE_VARIANTS
    ]
    schedule: list[dict[str, Any]] = []
    global_order = 0
    phase_counts = (
        ("warmup", warmups),
        ("measured", measurements),
        ("correctness", 1),
    )
    for phase, repetitions in phase_counts:
        tasks: list[dict[str, Any]] = []
        for family in config["families"]:
            for seed in seeds:
                for repetition in range(repetitions):
                    pair = {
                        "phase": phase,
                        "family": family["id"],
                        "instance_seed": seed,
                        "repetition": repetition,
                    }
                    pair_id = short_digest(pair)
                    for variant in executable:
                        identity = {**pair, "variant": variant["id"]}
                        tasks.append(
                            {
                                **identity,
                                "pair_id": pair_id,
                                "task_id": short_digest(identity),
                            }
                        )
        phase_salt = {
            "warmup": 0xA17E,
            "measured": 0x5EA1,
            "correctness": 0xC011,
        }[phase]
        random.Random(
            int(config["campaign_seed"]) ^ phase_salt
        ).shuffle(tasks)
        for phase_order, task in enumerate(tasks):
            schedule.append(
                {
                    **task,
                    "phase_randomized_order": phase_order,
                    "global_randomized_order": global_order,
                }
            )
            global_order += 1
    require(
        len({item["task_id"] for item in schedule}) == len(schedule),
        "C5 schedule task IDs collide",
    )
    return schedule


def _index_by_id(
    values: list[dict[str, Any]], label: str
) -> dict[str, dict[str, Any]]:
    result = {str(value["id"]): value for value in values}
    require(len(result) == len(values), f"{label} IDs collide")
    return result


def command_for(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    family: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
) -> list[str]:
    require(
        variant["id"] in EXECUTABLE_VARIANTS,
        "refusing to execute an unimplemented C5 row",
    )
    correctness = task["phase"] == "correctness"
    command = [
        str(runner),
        "--builtin", str(family["builtin"]),
        "--qubits", str(family["qubits"]),
        "--depth", str(family["depth"]),
        "--active-qubits", str(family["active_qubits"]),
        "--epochs", str(family["epochs"]),
        "--seed", str(task["instance_seed"]),
        "--backend", str(config["backend"]),
        "--precision", str(config["precision"]),
        "--block-bits", str(family["block_bits"]),
        "--wire-layout", str(variant["wire_layout"]),
        "--gate-schedule", str(variant["gate_schedule"]),
        "--platform", str(platform),
        "--numerical-contract", str(config["numerical_contract"]),
        "--verify-each-gate" if correctness else "--no-verify-each-gate",
        "--trace-orbit-activity"
        if correctness else "--no-trace-orbit-activity",
        "--trace-nonzero-amplitudes"
        if correctness else "--no-trace-nonzero-amplitudes",
        "--final-state-evidence",
        "--output", "-",
    ]
    for key, (enabled, disabled) in FIXED_POLICY_FLAGS.items():
        command.append(enabled if config["fixed_backend_policy"][key]
                       else disabled)
    return command


def finite_number(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0,
        f"{label} must be a finite non-negative number",
    )
    return float(value)


def validate_result(
    result: dict[str, Any],
    family: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
) -> dict[str, Any]:
    context = f"{task['task_id']}:{variant['id']}"
    require(result.get("status") == "PASS", f"{context}: run failed")
    require(
        result.get("backend") == "block_sparse_cuda"
        and result.get("accuracy_contract_id") == "exact",
        f"{context}: backend/exact contract changed",
    )
    require(
        result.get("wire_layout") == variant["wire_layout"],
        f"{context}: wire policy differs",
    )
    expected_schedule = (
        "identity"
        if variant["gate_schedule"] == "identity"
        else "greedy_payload_locality"
    )
    require(
        result.get("gate_schedule") == expected_schedule,
        f"{context}: schedule policy differs",
    )
    require(
        result.get("qubits") == family["qubits"]
        and result.get("block_bits") == family["block_bits"]
        and result.get("seed") == task["instance_seed"],
        f"{context}: semantic cell differs",
    )
    require(
        result.get("final_state_evidence_requested") is True
        and result.get("final_state_finite") is True
        and isinstance(result.get("final_state_digest"), str),
        f"{context}: canonical final-state evidence is missing",
    )
    require(
        result.get("structural_false_zero_events") == 0,
        f"{context}: structural false-zero event",
    )
    charged = finite_number(
        result.get("elapsed_ns_including_transformation_preprocessing"),
        f"{context}: transformation time",
    ) + finite_number(
        result.get("final_state_layout_restore_elapsed_ns"),
        f"{context}: inverse restore",
    )
    full_output = charged + finite_number(
        result.get("final_state_export_elapsed_ns"),
        f"{context}: final-state export",
    )
    if task["phase"] == "correctness":
        expected_accuracy_scope = (
            "per_gate_cpu_dense_differential"
            if variant["gate_schedule"] == "identity"
            else (
                "per_gate_scheduled_cpu_dense_and_original_order_"
                "final_differential"
            )
        )
        require(
            result.get("accuracy_validated") is True
            and result.get("verification_requested") is True
            and result.get("accuracy_scope") == expected_accuracy_scope,
            f"{context}: every-gate correctness authority is missing",
        )
        finite_number(result.get("relative_l2"), f"{context}: relative-L2")
        finite_number(result.get("norm_drift"), f"{context}: norm drift")
        fidelity = finite_number(
            result.get("fidelity"), f"{context}: fidelity"
        )
        require(fidelity <= 1.0 + 1.0e-9, f"{context}: invalid fidelity")
        traces = result.get("gate_traces")
        require(
            isinstance(traces, list)
            and len(traces) == result.get("gates_applied")
            and all(
                trace.get("orbit_activity_traced") is True
                for trace in traces
            ),
            f"{context}: correctness density trace is incomplete",
        )
    return {
        "charged_transform_end_to_end_ns": charged,
        "charged_full_state_output_ns": full_output,
    }


def summarize(
    config: dict[str, Any],
    schedule: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    by_task = {record["task_id"]: record for record in records}
    require(
        len(by_task) == len(records),
        "result task IDs collide",
    )
    measured_tasks = [
        task for task in schedule if task["phase"] == "measured"
    ]
    correctness_tasks = [
        task for task in schedule if task["phase"] == "correctness"
    ]
    require(
        all(task["task_id"] in by_task for task in measured_tasks)
        and all(task["task_id"] in by_task for task in correctness_tasks),
        "result set is incomplete",
    )
    cells: list[dict[str, Any]] = []
    scheduled_seeds = sorted({
        int(task["instance_seed"]) for task in measured_tasks
    })
    for family in config["families"]:
        for seed in scheduled_seeds:
            baseline_tasks = [
                task for task in measured_tasks
                if task["family"] == family["id"]
                and task["instance_seed"] == seed
                and task["variant"] == "R0"
            ]
            require(baseline_tasks, "R0 denominator is missing")
            baseline_charged = median([
                by_task[task["task_id"]][
                    "charged_transform_end_to_end_ns"
                ]
                for task in baseline_tasks
            ])
            baseline_execution = median([
                float(by_task[task["task_id"]]["result"]["elapsed_ns"])
                for task in baseline_tasks
            ])
            baseline_schedule_preprocessing = median([
                float(
                    by_task[task["task_id"]]["result"][
                        "gate_schedule_preprocessing_elapsed_ns"
                    ]
                )
                for task in baseline_tasks
            ])
            baseline_layout_preprocessing = median([
                float(
                    by_task[task["task_id"]]["result"][
                        "wire_layout_preprocessing_elapsed_ns"
                    ]
                )
                for task in baseline_tasks
            ])
            baseline_inverse_restore = median([
                float(
                    by_task[task["task_id"]]["result"][
                        "final_state_layout_restore_elapsed_ns"
                    ]
                )
                for task in baseline_tasks
            ])
            baseline_peak = median([
                float(
                    by_task[task["task_id"]]["result"][
                        "peak_allocated_bytes"
                    ]
                )
                for task in baseline_tasks
            ])
            baseline_correctness_tasks = [
                task for task in correctness_tasks
                if task["family"] == family["id"]
                and task["instance_seed"] == seed
                and task["variant"] == "R0"
            ]
            require(
                len(baseline_correctness_tasks) == 1,
                "R0 correctness denominator differs",
            )
            baseline_correctness = by_task[
                baseline_correctness_tasks[0]["task_id"]
            ]["result"]
            baseline_trace_signature = [
                (
                    trace["target_signature"],
                    trace["data_motion"],
                    trace["active_block_ratio"],
                )
                for trace in baseline_correctness["gate_traces"]
            ]
            for variant in (
                value for value in config["variants"]
                if value["id"] in EXECUTABLE_VARIANTS
            ):
                variant_tasks = [
                    task for task in measured_tasks
                    if task["family"] == family["id"]
                    and task["instance_seed"] == seed
                    and task["variant"] == variant["id"]
                ]
                require(variant_tasks, "variant timing cell is missing")
                charged_values = [
                    by_task[task["task_id"]][
                        "charged_transform_end_to_end_ns"
                    ]
                    for task in variant_tasks
                ]
                execution_values = [
                    float(by_task[task["task_id"]]["result"]["elapsed_ns"])
                    for task in variant_tasks
                ]
                schedule_preprocessing = [
                    float(
                        by_task[task["task_id"]]["result"][
                            "gate_schedule_preprocessing_elapsed_ns"
                        ]
                    )
                    for task in variant_tasks
                ]
                layout_preprocessing = [
                    float(
                        by_task[task["task_id"]]["result"][
                            "wire_layout_preprocessing_elapsed_ns"
                        ]
                    )
                    for task in variant_tasks
                ]
                inverse_restore = [
                    float(
                        by_task[task["task_id"]]["result"][
                            "final_state_layout_restore_elapsed_ns"
                        ]
                    )
                    for task in variant_tasks
                ]
                peak_values = [
                    float(
                        by_task[task["task_id"]]["result"][
                            "peak_allocated_bytes"
                        ]
                    )
                    for task in variant_tasks
                ]
                correctness = [
                    by_task[task["task_id"]]["result"]
                    for task in correctness_tasks
                    if task["family"] == family["id"]
                    and task["instance_seed"] == seed
                    and task["variant"] == variant["id"]
                ]
                require(
                    len(correctness) == 1,
                    "correctness replay multiplicity differs",
                )
                result = correctness[0]
                wire_map = result["wire_layout_logical_to_physical"]
                schedule_order = result[
                    "gate_schedule_scheduled_to_original"
                ]
                identity_wire = list(range(int(result["qubits"])))
                identity_schedule = list(range(len(schedule_order)))
                traces = result["gate_traces"]
                payload_traffic_exact = all(
                    trace.get("payload_traffic_exact") is True
                    for trace in traces
                )
                trace_signature = [
                    (
                        trace["target_signature"],
                        trace["data_motion"],
                        trace["active_block_ratio"],
                    )
                    for trace in traces
                ]
                charged_median = median(charged_values)
                execution_median = median(execution_values)
                peak_median = median(peak_values)
                schedule_preprocessing_median = median(
                    schedule_preprocessing
                )
                layout_preprocessing_median = median(layout_preprocessing)
                inverse_restore_median = median(inverse_restore)
                repeat_savings = (
                    baseline_execution + baseline_inverse_restore
                    - execution_median - inverse_restore_median
                )
                preprocessing_delta = (
                    schedule_preprocessing_median
                    + layout_preprocessing_median
                    - baseline_schedule_preprocessing
                    - baseline_layout_preprocessing
                )
                cached_break_even = None
                if repeat_savings > 0.0:
                    cached_break_even = max(
                        1,
                        math.floor(
                            max(0.0, preprocessing_delta)
                            / repeat_savings
                        ) + 1,
                    )
                cells.append(
                    {
                        "family": family["id"],
                        "instance_seed": seed,
                        "variant": variant["id"],
                        "median_execution_ns": execution_median,
                        "median_schedule_preprocessing_ns":
                            schedule_preprocessing_median,
                        "median_layout_preprocessing_ns":
                            layout_preprocessing_median,
                        "median_canonical_inverse_restore_ns":
                            inverse_restore_median,
                        "median_charged_transform_end_to_end_ns":
                            charged_median,
                        "execution_only_speedup_over_R0":
                            baseline_execution / execution_median,
                        "charged_speedup_over_R0":
                            baseline_charged / charged_median,
                        "median_backend_peak_allocated_bytes": peak_median,
                        "backend_peak_reduction_over_R0":
                            1.0 - peak_median / baseline_peak,
                        "backend_peak_scope_complete_for_transform": False,
                        "modeled_cached_plan_break_even_repetitions":
                            cached_break_even,
                        "relative_l2": result["relative_l2"],
                        "fidelity": result["fidelity"],
                        "structural_false_zero_events": result[
                            "structural_false_zero_events"
                        ],
                        "wire_map_changed": wire_map != identity_wire,
                        "schedule_changed": schedule_order
                        != identity_schedule,
                        "execution_trace_changed_vs_R0":
                            trace_signature != baseline_trace_signature,
                        "reordered_pair_proof_count": result[
                            "gate_schedule_reordered_pair_proof_count"
                        ],
                        "schedule_recommended_by_current_net_model": result[
                            "gate_schedule_recommended_by_net_cost"
                        ],
                        "peak_active_block_ratio": max(
                            float(trace["active_block_ratio"])
                            for trace in traces
                        ),
                        "final_active_block_ratio": float(
                            traces[-1]["active_block_ratio"]
                        ) if traces else 0.0,
                        "payload_traffic_exact_for_all_gates":
                            payload_traffic_exact,
                    }
                )
    blocked = [
        {
            "variant": variant["id"],
            "status": "blocked_not_executed",
            "blocked_by": variant["blocked_by"],
        }
        for variant in config["variants"]
        if variant["id"] not in EXECUTABLE_VARIANTS
    ]
    decisions: list[dict[str, Any]] = []
    for variant in (
        value for value in config["variants"]
        if value["id"] in EXECUTABLE_VARIANTS
    ):
        identifier = str(variant["id"])
        variant_cells = [
            cell for cell in cells if cell["variant"] == identifier
        ]
        exact = all(
            cell["structural_false_zero_events"] == 0
            and float(cell["fidelity"]) >= 1.0 - 1.0e-5
            for cell in variant_cells
        )
        opportunity_cells = sum(
            bool(
                (
                    cell["wire_map_changed"]
                    or cell["schedule_changed"]
                )
                and cell["execution_trace_changed_vs_R0"]
            )
            for cell in variant_cells
        )
        charged_wins = sum(
            float(cell["charged_speedup_over_R0"]) > 1.0
            for cell in variant_cells
        )
        charged_losses = sum(
            float(cell["charged_speedup_over_R0"]) < 1.0
            for cell in variant_cells
        )
        net_recommended = sum(
            bool(cell["schedule_recommended_by_current_net_model"])
            for cell in variant_cells
        )
        if identifier == "R0":
            disposition = "denominator"
        elif not exact:
            disposition = "kill_exactness_failure"
        elif opportunity_cells == 0:
            disposition = "preliminary_kill_no_realized_opportunity"
        elif charged_wins == 0:
            disposition = (
                "preliminary_prune_current_one_shot_policy_"
                "but_promotion_still_blocked"
            )
        else:
            disposition = (
                "retain_for_fixed_clock_confirmation_"
                "but_promotion_still_blocked"
            )
        decisions.append(
            {
                "variant": identifier,
                "exact_semantics_passed": exact,
                "realized_opportunity_cells": opportunity_cells,
                "one_shot_charged_wall_time_win_cells": charged_wins,
                "one_shot_charged_wall_time_loss_cells": charged_losses,
                "current_net_model_recommended_cells": net_recommended,
                "net_data_motion_evidence": "unavailable",
                "transform_complete_peak_evidence": "unavailable",
                "held_out_dense_fallback_evidence": "unavailable",
                "current_disposition": disposition,
            }
        )
    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "qualification": "exploratory_only",
        "performance_claim_qualified": False,
        "primary_timing_scope": (
            "backend execution plus proof/layout preprocessing plus measured "
            "host canonical wire inverse; final-state export reported "
            "separately; digest excluded"
        ),
        "cells": cells,
        "variant_decisions": decisions,
        "blocked_variants": blocked,
        "promotion_gate": {
            "status": "OPEN",
            "unavailable_required_evidence": [
                "exact profiler DRAM bytes and transform bytes",
                "transform-workspace-inclusive peak memory",
                "fixed-clock thermal qualification",
                "held-out dense-fallback regression bound",
            ],
            "rule": (
                "any failed kill criterion removes the variant; unavailable "
                "required evidence prevents promotion"
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-c5-reordering-smoke.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build-cuquantum")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    platform = Path(str(config["platform_profile"]))
    if not platform.is_absolute():
        platform = (REPOSITORY_ROOT / platform).resolve()
    require(platform.is_file(), "Jetson platform profile is missing")
    runner = args.build_dir.resolve() / "sparseq-run"
    if not args.dry_run:
        require(
            runner.is_file() and os.access(runner, os.X_OK),
            "sparseq-run is not executable",
        )
    require(
        not args.output_dir.exists(),
        "refusing to overwrite an existing C5 output directory",
    )
    args.output_dir.mkdir(parents=True)
    schedule = build_schedule(config, production=args.production)
    atomic_write_jsonl(args.output_dir / "schedule.jsonl", schedule)
    atomic_write_json(
        args.output_dir / "effective-config.json",
        {
            "schema_version": 1,
            "source_config_sha256": sha256(config_path),
            "production": args.production,
            "schedule_records": len(schedule),
            "executable_variants": sorted(EXECUTABLE_VARIANTS),
            "blocked_variants": sorted(
                set(EXPECTED_VARIANTS) - EXECUTABLE_VARIANTS
            ),
        },
    )
    if args.dry_run:
        atomic_write_json(
            args.output_dir / "manifest.json",
            {
                "schema_version": 1,
                "status": "dry_run",
                "qualification": "exploratory_only",
                "performance_claim_qualified": False,
                "schedule_sha256": sha256(
                    args.output_dir / "schedule.jsonl"
                ),
            },
        )
        print(json.dumps({
            "status": "PASS",
            "mode": "dry_run",
            "schedule_records": len(schedule),
        }))
        return 0

    families = _index_by_id(config["families"], "family")
    variants = _index_by_id(config["variants"], "variant")
    records: list[dict[str, Any]] = []
    for task in schedule:
        family = families[task["family"]]
        variant = variants[task["variant"]]
        command = command_for(
            runner, platform, config, family, variant, task
        )
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        require(
            completed.returncode == 0,
            f"{task['task_id']}: sparseq-run failed: "
            f"{completed.stderr.strip()}",
        )
        result = json.loads(completed.stdout)
        require(
            isinstance(result, dict),
            f"{task['task_id']}: result is not an object",
        )
        derived = validate_result(result, family, variant, task)
        if task["phase"] != "warmup":
            records.append({**task, **derived, "result": result})
    atomic_write_jsonl(args.output_dir / "records.jsonl", records)
    summary = summarize(config, schedule, records)
    atomic_write_json(args.output_dir / "summary.json", summary)
    atomic_write_json(
        args.output_dir / "manifest.json",
        {
            "schema_version": 1,
            "status": "PASS",
            "qualification": "exploratory_only",
            "performance_claim_qualified": False,
            "schedule_sha256": sha256(
                args.output_dir / "schedule.jsonl"
            ),
            "records_sha256": sha256(
                args.output_dir / "records.jsonl"
            ),
            "summary_sha256": sha256(
                args.output_dir / "summary.json"
            ),
        },
    )
    print(json.dumps({
        "status": "PASS",
        "mode": "executed",
        "records": len(records),
        "output_dir": str(args.output_dir),
    }))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"run_c5_reordering_ablation: {error}", file=os.sys.stderr)
        raise SystemExit(2)
