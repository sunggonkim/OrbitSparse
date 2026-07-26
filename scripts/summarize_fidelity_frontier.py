#!/usr/bin/env python3
"""Validate and summarize a sealed fidelity-frontier campaign.

Every reported speedup is paired with the dense-cuQuantum observation from the
same circuit instance, repetition, thermal block, precision, and block
geometry.  The summary retains slow, memory-regressing, and Pareto-dominated
points; a frontier is an annotation over the complete result set, never a
filter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import run_fidelity_frontier as runner  # noqa: E402


SUMMARY_SCHEMA_VERSION = 4
SUMMARY_POLICY = "sparseq-fidelity-frontier-summary-v4-charged-time"
MEMORY_SCOPE = (
    "backend_owned_requested_capacity_excluding_cuda_allocator_pool_"
    "reservation"
)
HARDENED_PRODUCTION_CONTRACTS = {
    "c9_q22_heavy_tail": {
        "workload_ids": ("heavy_tail_monomial",),
        "paired_cells": 2_500,
        "timed_records": 15_000,
        "correctness_records": 30,
    },
    "c9_natural_frontier": {
        "workload_ids": ("fixed_hamming", "qaoa_ring", "qft"),
        "paired_cells": 7_500,
        "timed_records": 45_000,
        "correctness_records": 90,
    },
}
HARDENED_PRODUCTION_INSTANCE_SEEDS = (41, 73, 107, 149, 193)
HARDENED_PRODUCTION_THERMAL_BLOCKS = (0, 1, 2, 3, 4)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    """Publish one deterministic summary without replacing any path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output: {path}")
    require(not path.exists(), f"refusing to overwrite output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o644)
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ValueError(
                f"refusing to overwrite output: {path}"
            ) from error
        temporary.unlink()
        directory = os.open(
            path.parent, os.O_RDONLY | os.O_DIRECTORY
        )
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def finite(
    value: Any, label: str, *, minimum: float | None = 0.0
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and (minimum is None or float(value) >= minimum),
        f"{label} is invalid",
    )
    return float(value)


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    require(ordered, "percentile input is empty")
    require(0.0 <= fraction <= 1.0, "percentile fraction is invalid")
    require(
        all(math.isfinite(value) for value in ordered),
        "percentile input is non-finite",
    )
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def distribution(values: Iterable[float]) -> dict[str, float | int]:
    checked = [float(value) for value in values]
    require(checked, "distribution input is empty")
    require(
        all(math.isfinite(value) for value in checked),
        "distribution input is non-finite",
    )
    return {
        "samples": len(checked),
        "minimum": min(checked),
        "mean": math.fsum(checked) / len(checked),
        "p50": percentile(checked, 0.50),
        "p99": percentile(checked, 0.99),
        "p99_9": percentile(checked, 0.999),
        "maximum": max(checked),
    }


def geometric_mean(values: Iterable[float]) -> float:
    checked = [float(value) for value in values]
    require(
        checked
        and all(math.isfinite(value) and value > 0.0 for value in checked),
        "geometric mean needs positive finite values",
    )
    return math.exp(math.fsum(math.log(value) for value in checked) / len(checked))


def verify_raw_hash_manifest(input_dir: Path) -> dict[str, Any]:
    path = input_dir / "raw-hash-manifest.json"
    envelope = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(envelope, dict)
        and envelope.get("schema_version") == 1
        and envelope.get("algorithm") == "sha256",
        "raw hash manifest schema is invalid",
    )
    entries = envelope.get("files")
    require(isinstance(entries, list), "raw hash manifest files are missing")
    scope = envelope.get("scope")
    require(
        scope
        in {
            runner.RAW_INVENTORY_SCOPE_LEGACY,
            runner.RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST,
        },
        "raw hash manifest scope is invalid",
    )
    expected = {
        path.relative_to(input_dir).as_posix()
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.name != "raw-hash-manifest.json"
        and not (
            scope == runner.RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
            and path.name == "manifest.json"
            and path.parent == input_dir
        )
        and not path.name.endswith(".tmp")
    }
    observed: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        require(isinstance(entry, dict), "raw hash entry is invalid")
        relative = entry.get("path")
        require(
            isinstance(relative, str)
            and relative
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
            and relative not in observed,
            "raw hash path is unsafe or duplicated",
        )
        target = input_dir / relative
        require(target.is_file(), f"raw file is missing: {relative}")
        size = entry.get("bytes")
        digest = entry.get("sha256")
        require(
            isinstance(size, int)
            and not isinstance(size, bool)
            and size >= 0
            and size == target.stat().st_size
            and isinstance(digest, str)
            and digest == sha256(target),
            f"raw hash mismatch: {relative}",
        )
        observed.add(relative)
        normalized.append(
            {"path": relative, "bytes": size, "sha256": digest}
        )
    require(observed == expected, "raw hash manifest file set differs")
    aggregate = hashlib.sha256(canonical_bytes(normalized)).hexdigest()
    require(
        envelope.get("aggregate_sha256") == aggregate,
        "raw hash aggregate differs",
    )
    return envelope


def crossed_geomean_bootstrap(
    observations: list[dict[str, Any]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap seed and thermal block independently.

    Timed repetitions within a selected crossed cell remain a cluster.  This
    prevents the 100 repeated invocations from masquerading as 100 independent
    circuit or thermal observations.
    """

    require(resamples >= 1, "bootstrap resamples must be positive")
    require(0.0 < confidence < 1.0, "bootstrap confidence is invalid")
    seeds = sorted({int(item["instance_seed"]) for item in observations})
    blocks = sorted({int(item["thermal_block"]) for item in observations})
    require(seeds and blocks, "bootstrap crossed axes are empty")
    by_cell: dict[tuple[int, int], list[float]] = defaultdict(list)
    for item in sorted(
        observations,
        key=lambda value: (
            int(value["instance_seed"]),
            int(value["thermal_block"]),
            int(value.get("repetition", 0)),
            str(value.get("pair_id", "")),
        ),
    ):
        value = finite(item.get("value"), "bootstrap value", minimum=0.0)
        require(value > 0.0, "bootstrap value must be positive")
        by_cell[
            (int(item["instance_seed"]), int(item["thermal_block"]))
        ].append(value)
    require(
        all((seed_id, block) in by_cell for seed_id in seeds for block in blocks),
        "bootstrap design is not fully crossed",
    )
    cell_log_sums = {
        cell: math.fsum(math.log(value) for value in values)
        for cell, values in by_cell.items()
    }
    cell_counts = {
        cell: len(values) for cell, values in by_cell.items()
    }
    generator = random.Random(seed)
    estimates: list[float] = []
    for _ in range(resamples):
        sampled_seeds = [generator.choice(seeds) for _ in seeds]
        sampled_blocks = [generator.choice(blocks) for _ in blocks]
        log_sum = 0.0
        count = 0
        for seed_id in sampled_seeds:
            for block in sampled_blocks:
                cell = (seed_id, block)
                log_sum += cell_log_sums[cell]
                count += cell_counts[cell]
        require(count > 0, "bootstrap sample is empty")
        estimates.append(math.exp(log_sum / count))
    tail = (1.0 - confidence) / 2.0
    return {
        "method": "crossed_seed_thermal_block_cluster_bootstrap",
        "confidence_level": confidence,
        "resamples": resamples,
        "point_estimate": geometric_mean(
            item["value"] for item in observations
        ),
        "lower": percentile(estimates, tail),
        "upper": percentile(estimates, 1.0 - tail),
        "instance_seeds": seeds,
        "thermal_blocks": blocks,
    }


def dominates(first: dict[str, Any], second: dict[str, Any]) -> bool:
    objectives = (
        "vendor_speedup_geomean",
        "peak_memory_reduction_geomean",
        "persistent_memory_reduction_geomean",
        "minimum_achieved_squared_fidelity",
    )
    first_values = [finite(first[key], key) for key in objectives]
    second_values = [finite(second[key], key) for key in objectives]
    return all(
        left >= right for left, right in zip(first_values, second_values)
    ) and any(
        left > right for left, right in zip(first_values, second_values)
    )


def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier: list[dict[str, Any]] = []
    for point in points:
        dominators = [
            candidate["variant"]
            for candidate in points
            if candidate is not point and dominates(candidate, point)
        ]
        annotated = {
            **point,
            "pareto_optimal": not dominators,
            "dominated_by": sorted(dominators),
        }
        frontier.append(annotated)
    return frontier


def _same_metrics(
    serialized: dict[str, Any], validated: dict[str, Any], context: str
) -> None:
    require(
        isinstance(serialized, dict), f"{context}: serialized metrics missing"
    )
    require(
        set(serialized) == set(validated),
        f"{context}: serialized metric fields differ",
    )
    for key, expected in validated.items():
        observed = serialized[key]
        if isinstance(expected, float):
            require(
                isinstance(observed, (int, float))
                and not isinstance(observed, bool)
                and math.isclose(
                    float(observed),
                    expected,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-12,
                ),
                f"{context}: serialized metric {key} differs",
            )
        else:
            require(
                observed == expected,
                f"{context}: serialized metric {key} differs",
            )


def _validate_item(
    item: dict[str, Any],
    config: dict[str, Any],
    workloads: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    *,
    role: str,
    campaign_policy_digest_value: str,
) -> dict[str, Any]:
    require(isinstance(item, dict), f"{role}: item is invalid")
    identifier = "task_id" if role == runner.TIMED_ROLE else "replay_id"
    require(
        isinstance(item.get(identifier), str) and item[identifier],
        f"{role}: identifier is invalid",
    )
    require(
        item.get("schema_version") == runner.ARTIFACT_SCHEMA_VERSION
        and item.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and item.get("campaign_policy_digest")
        == campaign_policy_digest_value,
        f"{role}: item campaign policy differs",
    )
    workload = workloads.get(str(item.get("workload")))
    variant = variants.get(str(item.get("variant")))
    require(
        workload is not None and variant is not None,
        f"{role}: workload or variant is unknown",
    )
    record = item.get("record")
    require(isinstance(record, dict), f"{role}: execution record is missing")
    metrics = runner.validate_execution_record(
        record,
        config,
        workload,
        variant,
        item,
        role=role,
    )
    _same_metrics(item.get("metrics"), metrics, f"{identifier} metrics")
    return metrics


def _validate_compact_item(
    item: dict[str, Any],
    config: dict[str, Any],
    workloads: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    *,
    role: str,
    campaign_policy_digest_value: str,
) -> dict[str, Any]:
    """Validate the verifier-bound, bounded summary projection."""

    require(isinstance(item, dict), f"{role}: compact item is invalid")
    identifier = "task_id" if role == runner.TIMED_ROLE else "replay_id"
    require(
        isinstance(item.get(identifier), str)
        and item[identifier]
        and item.get("schema_version") == runner.ARTIFACT_SCHEMA_VERSION
        and item.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and item.get("campaign_policy_digest")
        == campaign_policy_digest_value
        and str(item.get("workload")) in workloads
        and str(item.get("variant")) in variants,
        f"{role}: compact item identity or policy differs",
    )
    runner.validate_checkpoint_projection(item)
    variant = variants[str(item["variant"])]
    record = item["record"]
    budgeted = variant["backend"] == runner.BUDGETED_SPARSE_BACKEND
    expected_scope = (
        runner.EXECUTION_POLICY_DIGEST_SCOPE_V2
        if budgeted
        else runner.EXECUTION_POLICY_DIGEST_SCOPE_V1
    )
    require(
        record.get("execution_policy_digest_scope") == expected_scope,
        f"{role}: compact execution policy scope differs",
    )
    if budgeted:
        require(
            record.get("approximation_publication_mode")
            == variant["approximation_publication"]
            == runner.APPROXIMATION_PUBLICATION_COMMIT
            and record.get("approximation_deletion_authority")
            == runner.APPROXIMATION_DELETION_AUTHORITY_COMMIT,
            f"{role}: compact approximation publication authority differs",
        )
    else:
        require(
            record.get("approximation_publication_mode") is None
            and record.get("approximation_deletion_authority") is None,
            f"{role}: compact nonbudgeted publication evidence differs",
        )
    metrics = item.get("metrics")
    require(
        isinstance(metrics, dict),
        f"{role}: compact metrics are absent",
    )
    execution_elapsed = finite(
        metrics.get(runner.EXECUTION_TIME_FIELD),
        f"{role}: compact execution elapsed",
    )
    preprocessing_elapsed = finite(
        metrics.get(runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD),
        f"{role}: compact preprocessing elapsed",
    )
    charged_elapsed = finite(
        metrics.get(runner.PRIMARY_CHARGED_TIME_FIELD),
        f"{role}: compact charged elapsed",
    )
    expected_timing_scope = (
        runner.CORRECTNESS_EXECUTION_TIMING_SCOPE
        if role == runner.CORRECTNESS_ROLE
        else runner.TIMED_EXECUTION_TIMING_SCOPE
    )
    finalization_actions = runner.integer(
        metrics.get("finalization_actions"),
        f"{role}: compact finalization actions",
    )
    finalization_elapsed = finite(
        metrics.get("finalization_elapsed_ns"),
        f"{role}: compact finalization elapsed",
    )
    backend_timed_region = finite(
        metrics.get("backend_timed_region_ns"),
        f"{role}: compact backend elapsed",
    )
    require(
        math.isclose(
            charged_elapsed,
            execution_elapsed + preprocessing_elapsed,
            rel_tol=1.0e-12,
            abs_tol=1.0,
        )
        and metrics.get("timing_scope") == expected_timing_scope
        and metrics.get("backend_timed_region_scope")
        == runner.BACKEND_TIMED_REGION_SCOPE
        and (
            not budgeted
            or (
                finalization_actions == 1
                and finalization_elapsed >= 0.0
                and finalization_elapsed <= backend_timed_region + 1.0
                and backend_timed_region <= execution_elapsed + 1.0
            )
        ),
        f"{role}: compact charged timing or finalization authority differs",
    )
    return metrics


def _paired_records(
    timed: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for item in timed:
        pair_id = item.get("pair_id")
        variant = item.get("variant")
        require(
            isinstance(pair_id, str)
            and pair_id
            and isinstance(variant, str)
            and variant not in pairs[pair_id],
            "timed pair identity is invalid or duplicated",
        )
        pairs[pair_id][variant] = item
    for pair_id, members in pairs.items():
        require(
            set(members) == set(runner.VARIANT_CONTRACT),
            f"{pair_id}: timed pair omits a mandatory variant",
        )
        dense = members["vendor_dense"]
        for item in members.values():
            for field in (
                "workload",
                "instance_seed",
                "effective_seed",
                "repetition",
                "thermal_block",
                "block_bits",
            ):
                require(
                    item.get(field) == dense.get(field),
                    f"{pair_id}: paired context differs in {field}",
                )
            require(
                item["record"].get("circuit_semantic_digest")
                == dense["record"].get("circuit_semantic_digest"),
                f"{pair_id}: backend changed the logical circuit digest",
            )
    return pairs


def _failure_records(
    input_dir: Path, *, campaign_policy_digest_value: str
) -> list[dict[str, Any]]:
    path = input_dir / "failure-checkpoint.json"
    if not path.is_file():
        return []
    envelope = json.loads(path.read_text(encoding="utf-8"))
    require(
        envelope.get("schema_version") == runner.ARTIFACT_SCHEMA_VERSION
        and envelope.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and envelope.get("campaign_policy_digest")
        == campaign_policy_digest_value,
        "failure checkpoint campaign policy differs",
    )
    records = envelope.get("records")
    require(isinstance(records, list), "failure checkpoint is invalid")
    return records


def _expected_pair_count(
    *,
    workload_count: int,
    seed_count: int,
    thermal_block_count: int,
    measured_repetitions: int,
    repetition_scope: str,
) -> int:
    require(
        all(
            type(value) is int and value > 0
            for value in (
                workload_count,
                seed_count,
                thermal_block_count,
                measured_repetitions,
            )
        ),
        "campaign cardinality axis is invalid",
    )
    require(
        repetition_scope
        in {
            "distributed_across_thermal_blocks",
            "per_seed_thermal_block",
        },
        "campaign repetition scope is invalid",
    )
    thermal_factor = (
        thermal_block_count
        if repetition_scope == "per_seed_thermal_block"
        else 1
    )
    return (
        workload_count
        * seed_count
        * thermal_factor
        * measured_repetitions
    )


def _validate_hardened_production_cardinality(
    *,
    suite: str,
    workload_ids: set[str],
    variant_ids: set[str],
    instance_seeds: list[int],
    thermal_blocks: list[int],
    warmup_iterations: int,
    measured_repetitions: int,
    repetition_scope: str,
    paired_cells: int,
    timed_records: int,
    correctness_records: int,
) -> None:
    contract = HARDENED_PRODUCTION_CONTRACTS.get(suite)
    require(
        contract is not None,
        f"{suite}: summary lacks a hardened production contract",
    )
    require(
        workload_ids == set(contract["workload_ids"])
        and variant_ids == set(runner.VARIANT_CONTRACT)
        and len(variant_ids) == 6
        and tuple(instance_seeds)
        == HARDENED_PRODUCTION_INSTANCE_SEEDS
        and tuple(thermal_blocks)
        == HARDENED_PRODUCTION_THERMAL_BLOCKS
        and warmup_iterations == 10
        and measured_repetitions == 100
        and repetition_scope == "per_seed_thermal_block"
        and paired_cells == contract["paired_cells"]
        and timed_records == contract["timed_records"]
        and correctness_records == contract["correctness_records"],
        f"{suite}: hardened production cardinality differs",
    )


def _sealed_evidence_bindings(
    *,
    input_dir: Path,
    external_config_path: Path,
    raw_hash: dict[str, Any],
    manifest: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    entries = raw_hash.get("files")
    require(isinstance(entries, list), "raw inventory entries are absent")
    by_path = {
        str(item.get("path")): item
        for item in entries
        if isinstance(item, dict)
    }
    require(
        len(by_path) == len(entries),
        "raw inventory path is duplicated",
    )

    def entry(path: str) -> dict[str, Any]:
        value = by_path.get(path)
        require(
            isinstance(value, dict)
            and set(value) == {"path", "bytes", "sha256"},
            f"raw inventory binding is absent: {path}",
        )
        return dict(value)

    artifacts = provenance.get("artifacts")
    require(isinstance(artifacts, dict), "provenance artifacts are absent")
    sources = artifacts.get("sources")
    require(isinstance(sources, list), "source artifact inventory is absent")
    source_by_path = {
        str(item.get("path")): item
        for item in sources
        if isinstance(item, dict)
    }
    runner_source = source_by_path.get(
        "artifacts/scripts/run_fidelity_frontier.py"
    )
    require(
        isinstance(runner_source, dict),
        "sealed runner source identity is absent",
    )
    thermal = [
        dict(item)
        for item in entries
        if isinstance(item, dict)
        and str(item.get("path", "")).startswith("thermal/")
    ]
    thermal.sort(key=lambda item: str(item["path"]))
    require(thermal, "telemetry artifact inventory is empty")
    external_config_sha256 = sha256(external_config_path)
    require(
        artifacts["config"].get("sha256")
        == external_config_sha256
        == manifest.get("source_config_sha256"),
        "external/sealed campaign config binding differs",
    )
    campaign_file_names = [
        "provenance.json",
        "effective-config.json",
        "records.json",
        "schedule.jsonl",
        "correctness-schedule.jsonl",
        "warmup-checkpoint.json",
        "timed-checkpoint.json",
        "correctness-checkpoint.json",
        "source-cleanliness.json",
        "promotion-decision.json",
    ]
    if (
        raw_hash.get("scope")
        == runner.RAW_INVENTORY_SCOPE_LEGACY
    ):
        campaign_file_names.insert(0, "manifest.json")
    campaign_file_names.extend(
        name
        for name in (
            "warmup-checkpoint.records.jsonl",
            "timed-checkpoint.records.jsonl",
            "correctness-checkpoint.records.jsonl",
        )
        if (input_dir / name).is_file()
    )
    return {
        "binding_policy": (
            "raw_inventory_plus_runner_fail_closed_verifier_v1"
        ),
        "raw_inventory": {
            "aggregate_sha256": raw_hash["aggregate_sha256"],
            "files": len(entries),
            "manifest_excludes_itself": True,
        },
        "campaign_files": {
            name: entry(name) for name in campaign_file_names
        },
        "final_manifest": {
            "path": "manifest.json",
            "bytes": (input_dir / "manifest.json").stat().st_size,
            "sha256": sha256(input_dir / "manifest.json"),
            "published_after_inventory": (
                raw_hash.get("scope")
                == runner.RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
            ),
        },
        "external_config": {
            "path": str(external_config_path.resolve()),
            "sha256": external_config_sha256,
        },
        "sealed_config": dict(artifacts["config"]),
        "sealed_platform": dict(artifacts["platform"]),
        "sealed_runner_source": dict(runner_source),
        "sealed_binary": dict(artifacts["binary"]),
        "sealed_runtime_dependencies": dict(
            artifacts["runtime_dependencies"]
        ),
        "sealed_binary_capabilities": dict(
            artifacts["binary_capabilities"]
        ),
        "sealed_python": dict(artifacts["python"]),
        "sealed_tegrastats": dict(artifacts["tegrastats"]),
        "telemetry_files": thermal,
        "manifest_provenance_sha256": manifest[
            "provenance_sha256"
        ],
    }


def _seed_block_summaries(
    observations: list[dict[str, Any]],
    *,
    achieved_by_seed: dict[int, dict[str, Any]],
    target_squared_fidelity: float,
    expected_repetitions: int,
) -> list[dict[str, Any]]:
    by_cell: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        by_cell[
            (int(item["instance_seed"]), int(item["thermal_block"]))
        ].append(item)
    result: list[dict[str, Any]] = []
    for (seed, block), values in sorted(by_cell.items()):
        ordered = sorted(
            values,
            key=lambda item: (
                int(item["repetition"]),
                str(item["pair_id"]),
            ),
        )
        require(
            len(ordered) == expected_repetitions,
            f"seed {seed}/block {block}: repetition count differs",
        )
        achieved = achieved_by_seed.get(seed)
        require(
            isinstance(achieved, dict),
            f"seed {seed}: correctness replay is absent",
        )
        achieved_fidelity = finite(
            achieved.get("achieved_squared_fidelity"),
            f"seed {seed}: achieved squared fidelity",
        )
        require(
            achieved_fidelity + 1.0e-12
            >= target_squared_fidelity,
            f"seed {seed}: fidelity target is violated",
        )
        current_values = [
            finite(item["current_requested_capacity_bytes"], "current bytes")
            for item in ordered
        ]
        peak_values = [
            finite(item["peak_requested_capacity_bytes"], "peak bytes")
            for item in ordered
        ]
        require(
            all(
                current <= peak
                for current, peak in zip(current_values, peak_values)
            ),
            f"seed {seed}/block {block}: current memory exceeds peak",
        )
        result.append(
            {
                "instance_seed": seed,
                "thermal_block": block,
                "timed_repetitions": len(ordered),
                runner.PRIMARY_CHARGED_TIME_FIELD: distribution(
                    item[runner.PRIMARY_CHARGED_TIME_FIELD]
                    for item in ordered
                ),
                runner.EXECUTION_TIME_FIELD: distribution(
                    item[runner.EXECUTION_TIME_FIELD]
                    for item in ordered
                ),
                runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD: distribution(
                    item[runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD]
                    for item in ordered
                ),
                "paired_vendor_speedup": distribution(
                    item["speedup"] for item in ordered
                ),
                "backend_owned_requested_capacity_bytes": {
                    "scope": MEMORY_SCOPE,
                    "current": distribution(current_values),
                    "peak": distribution(peak_values),
                },
                "achieved_squared_fidelity": achieved_fidelity,
                "target_squared_fidelity": target_squared_fidelity,
                "target_compliant": True,
                "structural_false_zero_events": 0,
            }
        )
    return result


def _mass_concentration_semantics(
    trace: dict[str, Any],
) -> dict[str, Any]:
    require(
        isinstance(trace, dict),
        "reference block-mass concentration metric is absent",
    )
    return {
        key: value
        for key, value in trace.items()
        if key != "evidence_elapsed_ns"
    }


def _summarize_reference_block_mass_concentration(
    correctness: list[dict[str, Any]],
    *,
    workloads: dict[str, dict[str, Any]],
    instance_seeds: list[int],
) -> dict[str, Any]:
    expected_variants = tuple(runner.VARIANT_CONTRACT)
    expected_seed_set = set(instance_seeds)
    by_workload_seed: dict[
        tuple[str, int], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for item in correctness:
        workload_id = str(item.get("workload"))
        require(
            workload_id in workloads,
            "reference mass trace names an unknown workload",
        )
        seed = runner.integer(
            item.get("instance_seed"),
            f"{workload_id}: reference mass instance seed",
        )
        variant_id = str(item.get("variant"))
        require(
            variant_id in expected_variants
            and variant_id not in by_workload_seed[(workload_id, seed)],
            f"{workload_id}/seed {seed}: reference mass variant is "
            "unknown or duplicated",
        )
        metrics = item.get("metrics")
        require(
            isinstance(metrics, dict),
            f"{workload_id}/seed {seed}: correctness metrics are absent",
        )
        trace = metrics.get("reference_block_mass_concentration")
        require(
            isinstance(trace, dict),
            f"{workload_id}/seed {seed}/{variant_id}: reference mass "
            "metric is absent",
        )
        by_workload_seed[(workload_id, seed)][variant_id] = trace

    result: dict[str, Any] = {}
    for workload_id in workloads:
        observed_seeds = {
            seed
            for candidate_workload, seed in by_workload_seed
            if candidate_workload == workload_id
        }
        require(
            observed_seeds == expected_seed_set,
            f"{workload_id}: reference mass seed coverage differs",
        )
        per_seed: list[dict[str, Any]] = []
        canonical_by_seed: list[dict[str, Any]] = []
        for seed in sorted(observed_seeds):
            variants = by_workload_seed[(workload_id, seed)]
            require(
                tuple(
                    variant
                    for variant in expected_variants
                    if variant in variants
                )
                == expected_variants
                and len(variants) == len(expected_variants),
                f"{workload_id}/seed {seed}: reference mass variant "
                "coverage differs",
            )
            canonical = variants["vendor_dense"]
            canonical_semantics = _mass_concentration_semantics(canonical)
            for variant_id in expected_variants:
                require(
                    _mass_concentration_semantics(variants[variant_id])
                    == canonical_semantics,
                    f"{workload_id}/seed {seed}: CPU-reference mass "
                    f"trace differs for {variant_id}",
                )
            canonical_by_seed.append(canonical)
            per_seed.append(
                {
                    "instance_seed": seed,
                    "cross_variant_reference_agreement": "PASS",
                    "evidence_elapsed_ns_by_variant": {
                        variant_id: finite(
                            variants[variant_id].get(
                                "evidence_elapsed_ns"
                            ),
                            (
                                f"{workload_id}/seed {seed}/"
                                f"{variant_id}: reference mass elapsed"
                            ),
                        )
                        for variant_id in expected_variants
                    },
                    "reference_norm2_by_gate": canonical[
                        "reference_norm2_by_gate"
                    ],
                    "reference_norm2_decimal_by_gate": canonical[
                        "reference_norm2_decimal_by_gate"
                    ],
                    "sorted_nonzero_block_payload_digest_by_gate":
                        canonical[
                            "sorted_nonzero_block_payload_digest_by_gate"
                        ],
                    "exact_nonzero_blocks_by_gate": canonical[
                        "exact_nonzero_blocks_by_gate"
                    ],
                    "exact_nonzero_block_ratio_by_gate": canonical[
                        "exact_nonzero_block_ratio_by_gate"
                    ],
                    "tiers": canonical["tiers"],
                }
            )

        first = canonical_by_seed[0]
        gate_count = runner.integer(
            first.get("gate_count"),
            f"{workload_id}: reference mass gate count",
            minimum=1,
        )
        logical_blocks = runner.integer(
            first.get("logical_blocks"),
            f"{workload_id}: reference mass logical blocks",
            minimum=1,
        )
        for trace in canonical_by_seed:
            require(
                trace.get("schema_version") == 1
                and trace.get("scope") == first.get("scope")
                and trace.get("role") == first.get("role")
                and trace.get("deletion_authority") == "none"
                and trace.get("realized_performance") is False
                and trace.get("block_coordinate_system")
                == first.get("block_coordinate_system")
                and trace.get("mass_definition")
                == first.get("mass_definition")
                and trace.get("rho_definition")
                == first.get("rho_definition")
                and trace.get("ranking_and_tie_break")
                == first.get("ranking_and_tie_break")
                and trace.get("exact_zero_definition")
                == first.get("exact_zero_definition")
                and trace.get("nonfinite_policy")
                == first.get("nonfinite_policy")
                and trace.get("auc_definition")
                == first.get("auc_definition")
                and trace.get("mass_boundary_certificate_semantics")
                == first.get("mass_boundary_certificate_semantics")
                and trace.get("sorted_payload_digest_semantics")
                == first.get("sorted_payload_digest_semantics")
                and trace.get("long_double_max_digits10")
                == first.get("long_double_max_digits10")
                and trace.get("block_bits") == first.get("block_bits")
                and trace.get("block_amplitudes")
                == first.get("block_amplitudes")
                and trace.get("logical_blocks") == logical_blocks
                and trace.get("gate_count") == gate_count,
                f"{workload_id}: reference mass geometry or authority "
                "differs across seeds",
            )
        aggregate_curves: list[dict[str, Any]] = []
        for gate_index in range(gate_count):
            tier_curves: list[dict[str, Any]] = []
            for tier_index, (
                contract_id,
                target_numerator,
                target_denominator,
            ) in enumerate(runner.REFERENCE_MASS_CONCENTRATION_TIERS):
                tier_curves.append(
                    {
                        "contract_id": contract_id,
                        "target_squared_fidelity_numerator":
                            target_numerator,
                        "target_squared_fidelity_denominator":
                            target_denominator,
                        "k_f": distribution(
                            trace["tiers"][tier_index][
                                "k_f_by_gate"
                            ][gate_index]
                            for trace in canonical_by_seed
                        ),
                        "rho_f": distribution(
                            trace["tiers"][tier_index][
                                "rho_f_by_gate"
                            ][gate_index]
                            for trace in canonical_by_seed
                        ),
                    }
                )
            aggregate_curves.append(
                {
                    "gate_index": gate_index,
                    "reference_norm2": distribution(
                        trace["reference_norm2_by_gate"][gate_index]
                        for trace in canonical_by_seed
                    ),
                    "exact_nonzero_blocks": distribution(
                        trace["exact_nonzero_blocks_by_gate"][
                            gate_index
                        ]
                        for trace in canonical_by_seed
                    ),
                    "exact_nonzero_block_ratio": distribution(
                        trace["exact_nonzero_block_ratio_by_gate"][
                            gate_index
                        ]
                        for trace in canonical_by_seed
                    ),
                    "tiers": tier_curves,
                }
            )
        lifetime_summaries: list[dict[str, Any]] = []
        for tier_index, (
            contract_id,
            target_numerator,
            target_denominator,
        ) in enumerate(runner.REFERENCE_MASS_CONCENTRATION_TIERS):
            lifetime_summaries.append(
                {
                    "contract_id": contract_id,
                    "target_squared_fidelity_numerator":
                        target_numerator,
                    "target_squared_fidelity_denominator":
                        target_denominator,
                    **{
                        metric: distribution(
                            trace["tiers"][tier_index][metric]
                            for trace in canonical_by_seed
                        )
                        for metric in (
                            "gate_lifetime_k_f_auc_block_gate_steps",
                            "gate_lifetime_rho_f_auc_gate_steps",
                            "mean_k_f",
                            "mean_rho_f",
                            "minimum_k_f",
                            "maximum_k_f",
                        )
                    },
                }
            )
        result[workload_id] = {
            "schema_version": 1,
            "scope": first["scope"],
            "role": first["role"],
            "deletion_authority": "none",
            "realized_performance": False,
            "block_coordinate_system": first[
                "block_coordinate_system"
            ],
            "mass_definition": first["mass_definition"],
            "rho_definition": first["rho_definition"],
            "ranking_and_tie_break": first[
                "ranking_and_tie_break"
            ],
            "exact_zero_definition": first[
                "exact_zero_definition"
            ],
            "nonfinite_policy": first["nonfinite_policy"],
            "auc_definition": first["auc_definition"],
            "mass_boundary_certificate_semantics": first[
                "mass_boundary_certificate_semantics"
            ],
            "sorted_payload_digest_semantics": first[
                "sorted_payload_digest_semantics"
            ],
            "long_double_max_digits10": first[
                "long_double_max_digits10"
            ],
            "block_bits": first["block_bits"],
            "block_amplitudes": first["block_amplitudes"],
            "logical_blocks": logical_blocks,
            "gate_count": gate_count,
            "independent_instance_seeds": len(canonical_by_seed),
            "variant_replays_per_seed": len(expected_variants),
            "cross_variant_reference_agreement": "PASS",
            "per_seed_curves": per_seed,
            "aggregate_gate_curves": aggregate_curves,
            "tier_gate_lifetime_distributions": lifetime_summaries,
        }
    return result


def summarize(
    input_dir: Path,
    config_path: Path,
    *,
    allow_legacy_unsealed: bool = True,
) -> dict[str, Any]:
    sealed_verification: dict[str, Any] | None = None
    sealed_error: BaseException | None = None
    try:
        sealed_verification = runner.verify_sealed_campaign(input_dir)
    except (OSError, ValueError, RuntimeError) as error:
        sealed_error = error
    if sealed_verification is None and not allow_legacy_unsealed:
        raise ValueError(
            f"sealed run verifier rejected campaign: {sealed_error}"
        ) from sealed_error
    strict_v4 = sealed_verification is not None
    config = runner.load_config(config_path)
    if not strict_v4:
        require(
            allow_legacy_unsealed
            and config.get("workload_suite")
            not in runner.HARDENED_WORKLOAD_SUITES,
            "C9 schema-v4 artifacts require the sealed run verifier",
        )
    raw_hash = (
        runner.verify_raw_hash_manifest_local(input_dir)
        if strict_v4
        else verify_raw_hash_manifest(input_dir)
    )
    effective_path = input_dir / "effective-config.json"
    require(
        effective_path.is_file(),
        "versioned effective frontier config is missing",
    )
    effective = runner.read_json(effective_path)
    require(
        isinstance(effective, dict)
        and effective.get("schema_version")
        == runner.ARTIFACT_SCHEMA_VERSION
        and effective.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and effective.get("source_config_sha256")
        == sha256(config_path),
        "effective frontier config differs",
    )
    if strict_v4:
        require(
            effective.get("budgeted_projection_mode")
            == config["budgeted_projection_mode"]
            and effective.get("minimum_avoided_block_gate_uses")
            == config["minimum_avoided_block_gate_uses"],
            "sealed controller config differs from source config",
        )
    else:
        config["budgeted_projection_mode"] = effective.get(
            "budgeted_projection_mode",
            config["budgeted_projection_mode"],
        )
        config["minimum_avoided_block_gate_uses"] = effective.get(
            "minimum_avoided_block_gate_uses",
            config["minimum_avoided_block_gate_uses"],
        )
    runner.validate_projection_controller(config)
    production = effective.get("production")
    require(type(production) is bool, "effective production axis is invalid")
    expected_effective_axes = runner.effective_axes(
        config, production=production
    )
    if strict_v4:
        require(
            all(
                effective.get(name) == value
                for name, value in expected_effective_axes.items()
            ),
            "effective campaign axes differ from source policy",
        )
    campaign_digest = runner.campaign_policy_digest(
        config, production=production
    )
    require(
        effective.get("campaign_policy_digest") == campaign_digest,
        "effective campaign policy digest differs",
    )
    manifest = runner.read_json(input_dir / "manifest.json")
    require(
        isinstance(manifest, dict)
        and manifest.get("schema_version")
        == runner.ARTIFACT_SCHEMA_VERSION
        and manifest.get("experiment") == config["experiment"]
        and manifest.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and manifest.get("campaign_policy_digest") == campaign_digest,
        "campaign manifest schema differs",
    )
    require(
        manifest.get("status") == "complete",
        "campaign is not complete",
    )
    if strict_v4:
        require(
            manifest.get("sealed") is True
            and manifest.get("inventory_complete") is True,
            "schema-v4 campaign is not sealed with a complete inventory",
        )
    require(
        manifest.get("source_config_sha256") == sha256(config_path),
        "campaign source config differs",
    )
    require(
        (
            not effective_path.is_file()
            or manifest.get("effective_config_sha256")
            == sha256(effective_path)
        )
        and manifest.get(
            "budgeted_projection_mode",
            config["budgeted_projection_mode"],
        )
        == config["budgeted_projection_mode"]
        and manifest.get(
            "minimum_avoided_block_gate_uses",
            config["minimum_avoided_block_gate_uses"],
        )
        == config["minimum_avoided_block_gate_uses"]
        and manifest.get("minimum_retained_mass")
        == config["minimum_retained_mass"]
        and manifest.get("approximation_interval")
        == config["approximation_interval"]
        and manifest.get("budgeted_approximation_publication")
        == effective["budgeted_approximation_publication"]
        and manifest.get("primary_charged_time_field")
        == runner.PRIMARY_CHARGED_TIME_FIELD,
        "campaign controller, publication, or charged-time evidence differs",
    )
    records = runner.read_json(input_dir / "records.json")
    require(
        isinstance(records, dict)
        and records.get("schema_version")
        == runner.ARTIFACT_SCHEMA_VERSION
        and records.get("campaign_policy_history")
        == runner.CAMPAIGN_POLICY_HISTORY
        and records.get("campaign_policy_digest") == campaign_digest,
        "combined records schema differs",
    )
    timed = records.get("timed")
    correctness = records.get("correctness_replay")
    require(
        isinstance(timed, list)
        and timed
        and isinstance(correctness, list)
        and correctness,
        "timed or correctness records are missing",
    )
    compact_evidence = bool(
        strict_v4
        and all(
            isinstance(item, dict)
            and isinstance(item.get("checkpoint_projection"), dict)
            for item in [*timed, *correctness]
        )
    )
    require(
        compact_evidence
        or not any(
            isinstance(item, dict)
            and "checkpoint_projection" in item
            for item in [*timed, *correctness]
        ),
        "combined records mix full and compact checkpoint evidence",
    )
    effective_workload_values = (
        effective.get("effective_workloads")
        if strict_v4
        else config["workloads"]
    )
    require(
        isinstance(effective_workload_values, list)
        and effective_workload_values,
        "effective workload inventory is absent",
    )
    if strict_v4:
        require(
            effective_workload_values
            == runner.effective_workloads(
                config, production=production
            ),
            "effective workload overrides differ from campaign policy",
        )
    workloads = {
        str(value["id"]): value
        for value in effective_workload_values
        if isinstance(value, dict)
    }
    require(
        len(workloads) == len(effective_workload_values),
        "effective workload identifiers are duplicated or invalid",
    )
    variants = {str(value["id"]): value for value in config["variants"]}
    require(
        len(variants) == len(config["variants"]),
        "variant identifiers are duplicated or invalid",
    )
    for item in timed:
        require(
            item.get("phase") == "measured"
            and item.get("role") == runner.TIMED_ROLE,
            "non-measured record entered timed evidence",
        )
        validator = (
            _validate_compact_item if compact_evidence else _validate_item
        )
        validator(
            item,
            config,
            workloads,
            variants,
            role=runner.TIMED_ROLE,
            campaign_policy_digest_value=campaign_digest,
        )
    correctness_by_cell: dict[str, dict[str, Any]] = {}
    for item in correctness:
        require(
            item.get("role") == runner.CORRECTNESS_ROLE,
            "correctness role differs",
        )
        validator(
            item,
            config,
            workloads,
            variants,
            role=runner.CORRECTNESS_ROLE,
            campaign_policy_digest_value=campaign_digest,
        )
        cell = item.get("accuracy_cell_id")
        require(
            isinstance(cell, str)
            and cell
            and cell not in correctness_by_cell,
            "correctness cell is invalid or duplicated",
        )
        correctness_by_cell[cell] = item
    for item in timed:
        replay = correctness_by_cell.get(str(item["accuracy_cell_id"]))
        require(replay is not None, "timed observation lacks correctness replay")
        if compact_evidence:
            runner.validate_compact_timed_correctness_join(
                item["record"],
                replay["record"],
                context=str(item["task_id"]),
            )
        else:
            runner.validate_timed_correctness_join(
                item["record"],
                replay["record"],
                context=str(item["task_id"]),
            )
    inventory = runner.execution_policy_inventory([*timed, *correctness])
    require(
        manifest.get("execution_policy_digest_inventory") == inventory
        and manifest.get("execution_policy_digest_inventory_sha256")
        == hashlib.sha256(canonical_bytes(inventory)).hexdigest(),
        "campaign execution policy inventory differs",
    )
    require(
        manifest.get("campaign_execution_policy_binding_digest")
        == runner.execution_policy_binding_digest(
            campaign_digest, inventory
        ),
        "campaign/execution policy binding differs",
    )
    pairs = _paired_records(timed)

    repetition_scope = str(
        effective.get(
            "repetition_scope",
            "distributed_across_thermal_blocks",
        )
    )
    axis_instance_seeds = (
        list(effective["instance_seeds"])
        if strict_v4
        else list(manifest["instance_seeds"])
    )
    axis_thermal_blocks = (
        list(effective["thermal_blocks"])
        if strict_v4
        else list(manifest["thermal_blocks"])
    )
    axis_measured_repetitions = int(
        effective["measured_repetitions"]
        if strict_v4
        else manifest["measured_repetitions"]
    )
    expected_pairs = _expected_pair_count(
        workload_count=len(workloads),
        seed_count=len(axis_instance_seeds),
        thermal_block_count=len(axis_thermal_blocks),
        measured_repetitions=axis_measured_repetitions,
        repetition_scope=repetition_scope,
    )
    expected_correctness = (
        len(workloads) * len(variants) * len(axis_instance_seeds)
    )
    require(
        len(pairs) == expected_pairs,
        "paired observation count differs from campaign axes",
    )
    require(
        len(correctness_by_cell) == expected_correctness,
        "correctness replay cardinality differs",
    )
    if strict_v4:
        expected_timed = expected_pairs * len(variants)
        require(
            manifest.get("repetition_scope") == repetition_scope
            and manifest.get("instance_seeds")
            == axis_instance_seeds
            and manifest.get("thermal_blocks")
            == axis_thermal_blocks
            and manifest.get("warmup_iterations")
            == effective["warmup_iterations"]
            and manifest.get("measured_repetitions")
            == axis_measured_repetitions
            and manifest.get("timed_records") == expected_timed
            and manifest.get("expected_timed_records") == expected_timed
            and manifest.get("correctness_records")
            == expected_correctness
            and manifest.get("expected_correctness_records")
            == expected_correctness
            and len(timed) == expected_timed,
            "crossed timed cardinality differs",
        )
        suite = str(config.get("workload_suite"))
        if production and suite in runner.HARDENED_WORKLOAD_SUITES:
            _validate_hardened_production_cardinality(
                suite=suite,
                workload_ids=set(workloads),
                variant_ids=set(variants),
                instance_seeds=axis_instance_seeds,
                thermal_blocks=axis_thermal_blocks,
                warmup_iterations=int(effective["warmup_iterations"]),
                measured_repetitions=axis_measured_repetitions,
                repetition_scope=repetition_scope,
                paired_cells=expected_pairs,
                timed_records=expected_timed,
                correctness_records=expected_correctness,
            )

    reference_mass_concentration = (
        _summarize_reference_block_mass_concentration(
            correctness,
            workloads=workloads,
            instance_seeds=axis_instance_seeds,
        )
    )
    ratios: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    timed_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for members in pairs.values():
        dense = members["vendor_dense"]
        dense_metrics = dense["metrics"]
        for variant_id, item in members.items():
            metrics = item["metrics"]
            speedup = finite(
                dense_metrics[runner.PRIMARY_CHARGED_TIME_FIELD],
                "dense charged elapsed",
            ) / finite(
                metrics[runner.PRIMARY_CHARGED_TIME_FIELD],
                "variant charged elapsed",
            )
            peak_reduction = finite(
                dense_metrics["peak_allocated_bytes"], "dense peak bytes"
            ) / max(
                finite(metrics["peak_allocated_bytes"], "variant peak bytes"),
                1.0,
            )
            persistent_reduction = finite(
                dense_metrics["persistent_allocated_bytes"],
                "dense persistent bytes",
            ) / max(
                finite(
                    metrics["persistent_allocated_bytes"],
                    "variant persistent bytes",
                ),
                1.0,
            )
            current_bytes = runner.integer(
                metrics["persistent_allocated_bytes"],
                "backend-owned current requested capacity",
            )
            peak_bytes = runner.integer(
                metrics["peak_allocated_bytes"],
                "backend-owned peak requested capacity",
            )
            require(
                current_bytes <= peak_bytes,
                "backend-owned current requested capacity exceeds peak",
            )
            false_zeros = runner.integer(
                item["record"].get("structural_false_zero_events"),
                "timed structural false-zero events",
            )
            require(
                false_zeros == 0,
                "structural false-zero event entered summary",
            )
            context = {
                "instance_seed": item["instance_seed"],
                "thermal_block": item["thermal_block"],
                "repetition": item["repetition"],
                "pair_id": item["pair_id"],
            }
            ratios[(str(item["workload"]), variant_id)].append(
                {
                    **context,
                    "speedup": speedup,
                    "peak_reduction": peak_reduction,
                    "persistent_reduction": persistent_reduction,
                    runner.PRIMARY_CHARGED_TIME_FIELD: finite(
                        metrics[runner.PRIMARY_CHARGED_TIME_FIELD],
                        "charged elapsed ns",
                    ),
                    runner.EXECUTION_TIME_FIELD: finite(
                        metrics[runner.EXECUTION_TIME_FIELD],
                        "execution elapsed ns",
                    ),
                    runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD: finite(
                        metrics[
                            runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD
                        ],
                        "transformation preprocessing elapsed ns",
                    ),
                    "finalization_elapsed_ns": finite(
                        metrics["finalization_elapsed_ns"],
                        "finalization elapsed ns",
                    ),
                    "finalization_actions": runner.integer(
                        metrics["finalization_actions"],
                        "finalization actions",
                    ),
                    "current_requested_capacity_bytes": current_bytes,
                    "peak_requested_capacity_bytes": peak_bytes,
                    "structural_false_zero_events": false_zeros,
                }
            )
            timed_groups[(str(item["workload"]), variant_id)].append(item)

    bootstrap_config = config["bootstrap"]
    confidence = float(bootstrap_config["confidence_level"])
    resamples = int(bootstrap_config["resamples"])
    if strict_v4:
        require(
            math.isclose(
                confidence, 0.95, rel_tol=0.0, abs_tol=1.0e-15
            )
            and resamples >= 1_000,
            "schema-v4 summary requires deterministic 95% bootstrap",
        )
    group_summaries: list[dict[str, Any]] = []
    pareto_by_workload: dict[str, list[dict[str, Any]]] = {}
    negative_results: dict[str, list[dict[str, Any]]] = {
        "slowdowns": [],
        "peak_memory_regressions": [],
        "persistent_memory_regressions": [],
        "no_approximate_deletion": [],
        "dominated_points": [],
    }
    for workload_id in workloads:
        workload_points: list[dict[str, Any]] = []
        for variant_id in runner.VARIANT_CONTRACT:
            key = (workload_id, variant_id)
            group = sorted(
                timed_groups[key],
                key=lambda item: (
                    int(item["instance_seed"]),
                    int(item["thermal_block"]),
                    int(item["repetition"]),
                    str(item["pair_id"]),
                ),
            )
            ratio_group = sorted(
                ratios[key],
                key=lambda item: (
                    int(item["instance_seed"]),
                    int(item["thermal_block"]),
                    int(item["repetition"]),
                    str(item["pair_id"]),
                ),
            )
            require(group and ratio_group, f"{key}: result group is empty")
            # The same replay is joined to repeated timed records; accuracy
            # statistics must use independent instance cells only.
            unique_replays = {
                int(item["instance_seed"]): correctness_by_cell[
                    str(item["accuracy_cell_id"])
                ]
                for item in group
            }
            require(
                len(unique_replays)
                == len(set(manifest["instance_seeds"])),
                f"{key}: independent replay seed coverage differs",
            )
            unique_accuracy = {
                seed: replay["metrics"]
                for seed, replay in sorted(unique_replays.items())
            }
            replay_false_zeros = sum(
                runner.integer(
                    replay["record"].get(
                        "structural_false_zero_events"
                    ),
                    f"{key}: replay structural false-zero events",
                )
                for replay in unique_replays.values()
            )
            require(
                replay_false_zeros == 0,
                f"{key}: replay contains a structural false zero",
            )
            accuracy_values = [
                finite(
                    value["achieved_squared_fidelity"],
                    "achieved squared fidelity",
                )
                for value in unique_accuracy.values()
            ]
            rel_l2_values = [
                finite(value["relative_l2"], "relative L2")
                for value in unique_accuracy.values()
            ]
            norm_values = [
                finite(value["norm_drift"], "norm drift")
                for value in unique_accuracy.values()
            ]
            probability_tv_values = [
                finite(
                    value[
                        "computational_basis_probability_"
                        "total_variation_distance"
                    ],
                    "computational-basis probability TV",
                )
                for value in unique_accuracy.values()
            ]
            max_z_error_values = [
                finite(
                    value["max_single_qubit_z_expectation_error"],
                    "maximum single-qubit Z expectation error",
                )
                for value in unique_accuracy.values()
            ]
            hamming_weight_error_values = [
                finite(
                    value["hamming_weight_expectation_error"],
                    "Hamming-weight expectation error",
                )
                for value in unique_accuracy.values()
            ]
            target = finite(
                variants[variant_id]["target_squared_fidelity"],
                f"{key}: target squared fidelity",
            )
            require(
                all(value + 1.0e-12 >= target for value in accuracy_values),
                f"{key}: achieved fidelity violates target",
            )
            speed_values = [float(item["speedup"]) for item in ratio_group]
            peak_values = [
                float(item["peak_reduction"]) for item in ratio_group
            ]
            persistent_values = [
                float(item["persistent_reduction"]) for item in ratio_group
            ]
            bootstrap_seed = int(
                hashlib.sha256(
                    canonical_bytes(
                        {
                            "campaign_seed": config["campaign_seed"],
                            "workload": workload_id,
                            "variant": variant_id,
                        }
                    )
                ).hexdigest()[:16],
                16,
            )

            def bootstrap(field: str, salt: int) -> dict[str, Any]:
                return crossed_geomean_bootstrap(
                    [
                        {
                            "instance_seed": item["instance_seed"],
                            "thermal_block": item["thermal_block"],
                            "repetition": item["repetition"],
                            "pair_id": item["pair_id"],
                            "value": item[field],
                        }
                        for item in ratio_group
                    ],
                    resamples=resamples,
                    confidence=confidence,
                    seed=bootstrap_seed ^ salt,
                )

            point = {
                "workload": workload_id,
                "variant": variant_id,
                "accuracy_contract": variants[variant_id][
                    "accuracy_contract"
                ],
                "target_squared_fidelity": variants[variant_id][
                    "target_squared_fidelity"
                ],
                "vendor_speedup_geomean": geometric_mean(speed_values),
                "peak_memory_reduction_geomean": geometric_mean(peak_values),
                "persistent_memory_reduction_geomean": geometric_mean(
                    persistent_values
                ),
                "minimum_achieved_squared_fidelity": min(accuracy_values),
            }
            workload_points.append(point)
            metrics = {
                key_name: distribution(
                    finite(item["metrics"][key_name], key_name)
                    for item in group
                )
                for key_name in (
                    runner.PRIMARY_CHARGED_TIME_FIELD,
                    runner.EXECUTION_TIME_FIELD,
                    runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD,
                    "finalization_elapsed_ns",
                    "finalization_actions",
                    "backend_timed_region_ns",
                    "pruning_elapsed_ns",
                    "post_prune_block_density",
                    "peak_block_density",
                    "peak_allocated_bytes",
                    "persistent_allocated_bytes",
                    "cumulative_debit",
                    "receipt_count",
                    "approximately_deleted_blocks",
                    "exact_zero_blocks_deleted",
                    "sparse_inverse_radix_sort_builds",
                    "sparse_inverse_sorted_validation_builds",
                    "external_all_active_direct_commits",
                    "external_diagonal_support_fast_path_commits",
                    "finalization_sparse_inverse_builds",
                )
            }
            seed_block_summaries = _seed_block_summaries(
                ratio_group,
                achieved_by_seed=unique_accuracy,
                target_squared_fidelity=target,
                expected_repetitions=int(
                    manifest["measured_repetitions"]
                ),
            )
            if repetition_scope == "per_seed_thermal_block":
                require(
                    {
                        (
                            item["instance_seed"],
                            item["thermal_block"],
                        )
                        for item in seed_block_summaries
                    }
                    == {
                        (seed, block)
                        for seed in manifest["instance_seeds"]
                        for block in manifest["thermal_blocks"]
                    },
                    f"{key}: seed/thermal-block cells are not fully crossed",
                )
            group_summary = {
                **point,
                "workload_origin": workloads[workload_id][
                    "workload_origin"
                ],
                "sparsity_regime": workloads[workload_id][
                    "sparsity_regime"
                ],
                "timed_observations": len(group),
                "independent_accuracy_replays": len(unique_accuracy),
                "target_compliance": {
                    "target_squared_fidelity": target,
                    "minimum_achieved_squared_fidelity":
                        min(accuracy_values),
                    "all_replays_compliant": True,
                    "replays": len(unique_accuracy),
                },
                "structural_false_zero_audit": {
                    "timed_events": sum(
                        int(item["structural_false_zero_events"])
                        for item in ratio_group
                    ),
                    "correctness_replay_events":
                        replay_false_zeros,
                    "total_events": 0,
                    "status": "PASS",
                },
                "backend_owned_requested_capacity_bytes": {
                    "scope": MEMORY_SCOPE,
                    "current": distribution(
                        item["current_requested_capacity_bytes"]
                        for item in ratio_group
                    ),
                    "peak": distribution(
                        item["peak_requested_capacity_bytes"]
                        for item in ratio_group
                    ),
                },
                "per_seed_thermal_block": seed_block_summaries,
                "speedup_vs_dense_cuquantum": distribution(speed_values),
                "peak_memory_reduction_vs_dense": distribution(peak_values),
                "persistent_memory_reduction_vs_dense": distribution(
                    persistent_values
                ),
                "speedup_crossed_bootstrap": bootstrap("speedup", 0x51),
                "peak_memory_crossed_bootstrap": bootstrap(
                    "peak_reduction", 0xA7
                ),
                "persistent_memory_crossed_bootstrap": bootstrap(
                    "persistent_reduction", 0xF3
                ),
                "achieved_squared_fidelity": distribution(accuracy_values),
                "relative_l2": distribution(rel_l2_values),
                "norm_drift": distribution(norm_values),
                "computational_basis_probability_total_variation_distance":
                    distribution(probability_tv_values),
                "max_single_qubit_z_expectation_error": distribution(
                    max_z_error_values
                ),
                "hamming_weight_expectation_error": distribution(
                    hamming_weight_error_values
                ),
                "timed_metrics": metrics,
            }
            group_summaries.append(group_summary)
            if point["vendor_speedup_geomean"] < 1.0:
                negative_results["slowdowns"].append(point)
            if point["peak_memory_reduction_geomean"] < 1.0:
                negative_results["peak_memory_regressions"].append(point)
            if point["persistent_memory_reduction_geomean"] < 1.0:
                negative_results["persistent_memory_regressions"].append(
                    point
                )
            if (
                variants[variant_id]["accuracy_contract"] != "exact"
                and sum(
                    int(item["metrics"]["approximately_deleted_blocks"])
                    for item in group
                )
                == 0
            ):
                negative_results["no_approximate_deletion"].append(point)
        annotated = pareto_frontier(workload_points)
        pareto_by_workload[workload_id] = annotated
        negative_results["dominated_points"].extend(
            point for point in annotated if not point["pareto_optimal"]
        )

    failures = _failure_records(
        input_dir, campaign_policy_digest_value=campaign_digest
    )
    qualification = runner.read_json(
        input_dir / "thermal" / "qualification.json"
    )
    total_false_zeros = sum(
        runner.integer(
            item["record"].get("structural_false_zero_events"),
            "campaign structural false-zero events",
        )
        for item in [*timed, *correctness]
    )
    require(
        total_false_zeros == 0
        and not any(
            item["record"].get("structural_false_zero_events") != 0
            for item in [*timed, *correctness]
        ),
        "campaign contains a structural false-zero event",
    )
    source_cleanliness: dict[str, Any] | None = None
    promotion_decision: dict[str, Any] | None = None
    evidence_bindings: dict[str, Any] | None = None
    if strict_v4:
        source_cleanliness = runner.read_json(
            input_dir / "source-cleanliness.json"
        )
        promotion_decision = runner.read_json(
            input_dir / "promotion-decision.json"
        )
        provenance = runner.read_json(input_dir / "provenance.json")
        require(
            isinstance(qualification, dict)
            and qualification == manifest.get(
                "hardware_qualification"
            )
            and source_cleanliness
            == manifest.get("source_cleanliness")
            and promotion_decision
            == manifest.get("promotion_decision"),
            "hardware/source/promotion evidence is not verbatim",
        )
        promotion_reasons = list(
            promotion_decision.get("reasons", [])
        )
        require(
            all(isinstance(value, str) for value in promotion_reasons),
            "promotion reasons are invalid",
        )
        evidence_bindings = _sealed_evidence_bindings(
            input_dir=input_dir,
            external_config_path=config_path,
            raw_hash=raw_hash,
            manifest=manifest,
            provenance=provenance,
        )
    else:
        promotion_reasons = []
        if manifest.get("production") is not True:
            promotion_reasons.append("smoke_or_debug_counts")
        if (
            manifest.get("warmup_iterations", 0) < 10
            or manifest.get("measured_repetitions", 0) < 100
        ):
            promotion_reasons.append(
                "production_10_warmup_100_measurement_missing"
            )
        if (
            len(set(manifest.get("instance_seeds", []))) < 5
            or len(set(manifest.get("thermal_blocks", []))) < 5
        ):
            promotion_reasons.append(
                "five_seed_thermal_block_crossing_missing"
            )
        if qualification.get("qualification") != "claim_qualified":
            promotion_reasons.append(
                "fixed_clock_thermal_qualification_missing"
            )
        if failures:
            promotion_reasons.append("failed_invocations_present")
    budgeted_items = [
        item
        for item in [*timed, *correctness]
        if item["record"].get("backend")
        == runner.BUDGETED_SPARSE_BACKEND
    ]

    def sum_budgeted_counter(
        name: str, *, optional: bool = False
    ) -> int:
        total = 0
        for item in budgeted_items:
            counters = item["record"].get(
                "cuda_budgeted_pruning_counters"
            )
            require(
                isinstance(counters, dict),
                "budgeted witness counters are missing",
            )
            value = counters.get(name)
            if optional and value is None:
                value = 0
            total += runner.integer(
                value, f"budgeted {name}", minimum=0
            )
        return total

    budgeted_witness_totals = {
        "records": len(budgeted_items),
        "timed_records": sum(
            item["record"].get("backend")
            == runner.BUDGETED_SPARSE_BACKEND
            for item in timed
        ),
        "correctness_records": sum(
            item["record"].get("backend")
            == runner.BUDGETED_SPARSE_BACKEND
            for item in correctness
        ),
        "structural_zero_witnessed_decisions": sum_budgeted_counter(
            "structural_zero_witnessed_decisions"
        ),
        "structural_zero_witness_payload_bytes_read": sum_budgeted_counter(
            "structural_zero_witness_payload_bytes_read"
        ),
        "support_only_scans": sum_budgeted_counter("support_only_scans"),
        "mass_measurements": sum_budgeted_counter("mass_measurements"),
        "structural_false_zero_events": sum(
            runner.integer(
                item["record"].get("structural_false_zero_events"),
                "budgeted structural false-zero events",
                minimum=0,
            )
            for item in budgeted_items
        ),
        "structural_false_zero_vetoes": sum_budgeted_counter(
            "structural_false_zero_vetoes"
        ),
    }
    projection_controller_totals = {
        "mass_epoch_opportunities": sum_budgeted_counter(
            "mass_epoch_opportunities", optional=True
        ),
        "mass_epoch_schedule_ood_fallbacks": sum_budgeted_counter(
            "mass_epoch_schedule_ood_fallbacks", optional=True
        ),
        "roi_preflight_vetoes": sum_budgeted_counter(
            "roi_preflight_vetoes", optional=True
        ),
        "roi_evaluations": sum_budgeted_counter(
            "roi_evaluations", optional=True
        ),
        "roi_admissions": sum_budgeted_counter(
            "roi_admissions", optional=True
        ),
        "roi_vetoes": sum_budgeted_counter(
            "roi_vetoes", optional=True
        ),
        "logical_publication_spare_bytes_retired":
            sum_budgeted_counter(
                "logical_publication_spare_bytes_retired",
                optional=True,
            ),
    }
    require(
        budgeted_witness_totals["structural_false_zero_events"] == 0,
        "budgeted summary contains a structural false-zero event",
    )
    claim_qualification = (
        str(manifest["qualification"])
        if strict_v4
        else (
            "claim_qualified"
            if not promotion_reasons
            else "exploratory_only"
        )
    )
    result = {
        "schema_version": (
            SUMMARY_SCHEMA_VERSION if strict_v4 else 1
        ),
        "record_type": (
            "sparseq_fidelity_frontier_summary_v4"
            if strict_v4
            else "sparseq_fidelity_frontier_summary_v1"
        ),
        "experiment": config["experiment"],
        "status": "PASS",
        "campaign_policy_history": runner.CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": campaign_digest,
        "execution_policy_digest_inventory_sha256": manifest[
            "execution_policy_digest_inventory_sha256"
        ],
        "campaign_execution_policy_binding_digest": manifest[
            "campaign_execution_policy_binding_digest"
        ],
        "budgeted_projection_mode": config[
            "budgeted_projection_mode"
        ],
        "minimum_avoided_block_gate_uses": config[
            "minimum_avoided_block_gate_uses"
        ],
        "minimum_retained_mass": config["minimum_retained_mass"],
        "approximation_interval": config["approximation_interval"],
        "budgeted_approximation_publication": {
            str(variant["id"]): str(
                variant["approximation_publication"]
            )
            for variant in config["variants"]
            if variant["backend"] == runner.BUDGETED_SPARSE_BACKEND
        },
        "timing_charge_authority": {
            "primary_time_field": runner.PRIMARY_CHARGED_TIME_FIELD,
            "execution_time_field": runner.EXECUTION_TIME_FIELD,
            "preprocessing_time_field":
                runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD,
            "charged_time_equation": (
                "execution_elapsed_ns_plus_gate_schedule_wire_layout_"
                "circuit_transformation_and_mass_epoch_projection_plan_"
                "preprocessing_elapsed_ns"
            ),
            "primary_charged_time_boundary":
                runner.PRIMARY_CHARGED_TIME_BOUNDARY,
            "primary_charged_time_excludes":
                list(runner.PRIMARY_CHARGED_TIME_EXCLUSIONS),
            "timed_execution_scope":
                runner.TIMED_EXECUTION_TIMING_SCOPE,
            "correctness_execution_scope":
                runner.CORRECTNESS_EXECUTION_TIMING_SCOPE,
            "backend_timed_region_scope":
                runner.BACKEND_TIMED_REGION_SCOPE,
            "budgeted_finalization_requirement":
                "one_explicit_queued_tail_completion_fence_per_nonempty_"
                "invocation",
            "speedup_uses_primary_charged_time": True,
            "preprocessing_is_never_amortized_or_excluded": True,
        },
        "claim_qualification": claim_qualification,
        "promotion_reasons": promotion_reasons,
        "raw_hash_aggregate_sha256": raw_hash["aggregate_sha256"],
        "timed_records": len(timed),
        "correctness_records": len(correctness),
        "paired_cells": len(pairs),
        "timer_accuracy_separation": manifest[
            "timer_accuracy_separation"
        ],
        "denominator": (
            "dense_cuquantum_same_digest_seed_block_geometry_repetition_"
            "and_thermal_block"
        ),
        "statistics": {
            "latency_percentiles": ["p50", "p99", "p99_9"],
            "speedup_estimator": (
                "paired_geometric_mean_of_dense_over_variant_"
                "elapsed_ns_including_transformation_preprocessing"
            ),
            "confidence_interval": (
                "crossed_instance_seed_and_thermal_block_cluster_bootstrap"
            ),
            "confidence_level": confidence,
            "bootstrap_resamples": resamples,
        },
        "budgeted_witness_totals": budgeted_witness_totals,
        "projection_controller_totals":
            projection_controller_totals,
        "reference_block_mass_concentration":
            reference_mass_concentration,
        "groups": group_summaries,
        "pareto_by_workload": pareto_by_workload,
        "negative_results_preserved": negative_results,
        "failure_records_preserved": failures,
    }
    if strict_v4:
        require(
            sealed_verification is not None
            and source_cleanliness is not None
            and promotion_decision is not None
            and evidence_bindings is not None,
            "sealed schema-v4 evidence context is incomplete",
        )
        result.update(
            {
                "summary_policy": SUMMARY_POLICY,
                "sealed_run_verification": sealed_verification,
                "sealed_evidence_bindings": evidence_bindings,
                "production": production,
                "repetition_scope": repetition_scope,
                "instance_seeds": list(
                    effective["instance_seeds"]
                ),
                "thermal_blocks": list(
                    effective["thermal_blocks"]
                ),
                "warmup_iterations": int(
                    effective["warmup_iterations"]
                ),
                "measured_repetitions": int(
                    effective["measured_repetitions"]
                ),
                "effective_workloads": list(
                    effective_workload_values
                ),
                "hardware_qualification": qualification,
                "source_cleanliness": source_cleanliness,
                "promotion_decision": promotion_decision,
                "paper_promotion_eligible": promotion_decision[
                    "paper_promotion_eligible"
                ],
                "structural_false_zero_audit": {
                    "timed_and_replay_events": total_false_zeros,
                    "required": 0,
                    "status": "PASS",
                },
                "memory_measurement": {
                    "scope": MEMORY_SCOPE,
                    "current_field": "persistent_allocated_bytes",
                    "peak_field": "peak_allocated_bytes",
                    "excludes": [
                        "process_rss",
                        "cuda_allocator_pool_reservation",
                        "free_device_memory",
                    ],
                },
                "determinism": {
                    "canonical_json": (
                        "utf8_sorted_keys_compact_no_nan_newline"
                    ),
                    "output_policy": "atomic_no_clobber",
                    "bootstrap_seed": (
                        "sha256_campaign_seed_workload_variant_xor_salt"
                    ),
                    "confidence_level": 0.95,
                    "bootstrap_resamples": resamples,
                },
            }
        )
        require(
            runner.verify_raw_hash_manifest_local(input_dir)
            == raw_hash,
            "raw campaign changed while it was summarized",
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-fidelity-frontier.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = summarize(
        arguments.input_dir.resolve(),
        arguments.config.resolve(),
        allow_legacy_unsealed=False,
    )
    atomic_write_json(arguments.output.resolve(), result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "claim_qualification": result["claim_qualification"],
                "groups": len(result["groups"]),
                "output": str(arguments.output.resolve()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"summarize_fidelity_frontier: {error}", file=sys.stderr)
        raise SystemExit(1)
