#!/usr/bin/env python3
"""Validate and summarize a sealed block-geometry campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from evidence_contract import validate_final_state_evidence  # noqa: E402


VARIANTS = {
    "vendor_dense": ("dense_cuquantum", "identity"),
    "custom_dense": ("dense_cuda", "identity"),
    "sparse_identity": ("block_sparse_cuda", "identity"),
    "sparse_planned": ("block_sparse_cuda", "planned"),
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


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def finite_number(
    value: Any, label: str, *, minimum: float = 0.0
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label} is invalid",
    )
    return float(value)


def nonnegative_integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0,
        f"{label} is invalid",
    )
    return int(value)


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    require(ordered, "percentile of empty values")
    require(0.0 <= fraction <= 1.0, "percentile fraction is invalid")
    require(
        all(math.isfinite(value) for value in ordered),
        "percentile input contains a non-finite value",
    )
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def distribution(values: Iterable[float]) -> dict[str, float | int]:
    checked = [float(value) for value in values]
    require(checked, "distribution of empty values")
    return {
        "samples": len(checked),
        "minimum": min(checked),
        "mean": math.fsum(checked) / len(checked),
        "p50": percentile(checked, 0.50),
        "p99": percentile(checked, 0.99),
        "p99_9": percentile(checked, 0.999),
        "maximum": max(checked),
    }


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
    expected_paths = {
        path.relative_to(input_dir).as_posix()
        for path in input_dir.rglob("*")
        if path.is_file()
        and path.name != "raw-hash-manifest.json"
        and not path.name.endswith(".tmp")
    }
    observed_paths: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        require(isinstance(entry, dict), "raw hash entry is invalid")
        relative = entry.get("path")
        require(
            isinstance(relative, str)
            and relative
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
            and relative not in observed_paths,
            "raw hash entry path is unsafe or duplicated",
        )
        target = input_dir / relative
        require(target.is_file(), f"raw hash target is missing: {relative}")
        size = nonnegative_integer(entry.get("bytes"), f"{relative} bytes")
        digest = entry.get("sha256")
        require(
            size == target.stat().st_size
            and isinstance(digest, str)
            and digest == sha256(target),
            f"raw hash mismatch: {relative}",
        )
        observed_paths.add(relative)
        normalized.append(
            {"path": relative, "bytes": size, "sha256": digest}
        )
    require(
        observed_paths == expected_paths,
        "raw hash manifest file set differs from input directory",
    )
    require(
        envelope.get("aggregate_sha256")
        == hashlib.sha256(canonical_bytes(normalized)).hexdigest(),
        "raw hash aggregate differs",
    )
    return envelope


def _check_false_zeros(record: dict[str, Any], context: str) -> None:
    require(
        record.get("structural_false_zero_events") == 0,
        f"{context}: structural false-zero count is nonzero",
    )
    decisions = nonnegative_integer(
        record.get("structural_zero_decisions"),
        f"{context}: structural_zero_decisions",
    )
    authority = record.get("structural_zero_authority")
    require(
        authority in {"exact_candidate_payload_witness", "not_applicable"},
        f"{context}: structural-zero authority is missing",
    )
    if authority == "not_applicable":
        require(
            decisions == 0,
            f"{context}: dense backend reports structural deletion",
        )
    traces = record.get("gate_traces")
    require(isinstance(traces, list), f"{context}: gate traces are missing")
    require(
        sum(
            nonnegative_integer(
                trace.get("structural_zero_decisions"),
                f"{context}: trace structural decisions",
            )
            for trace in traces
        )
        == decisions,
        f"{context}: structural decision totals differ",
    )
    require(
        all(
            isinstance(trace, dict)
            and trace.get("structural_false_zero_events") == 0
            for trace in traces
        ),
        f"{context}: a gate recorded a structural false zero",
    )


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    for key in (
        "task_id",
        "pair_id",
        "semantic_cell_id",
        "family",
        "variant",
    ):
        require(
            isinstance(record.get(key), str) and record[key],
            f"record {key} is invalid",
        )
    variant_id = str(record["variant"])
    require(variant_id in VARIANTS, "unknown geometry variant")
    expected_backend, expected_layout = VARIANTS[variant_id]
    qubits = nonnegative_integer(
        record["timed"].get("qubits"), "timed qubits"
    )
    block_bits = nonnegative_integer(record.get("block_bits"), "block_bits")
    require(block_bits <= qubits < 64, "state geometry is invalid")
    timed = record.get("timed")
    correctness = record.get("correctness_replay")
    support = record.get("support_trace_replay")
    require(
        isinstance(timed, dict)
        and isinstance(correctness, dict)
        and isinstance(support, dict),
        "execution roles are incomplete",
    )
    for role, execution, traced, verified in (
        ("timed", timed, False, False),
        ("correctness", correctness, False, True),
        ("support", support, True, True),
    ):
        require(
            execution.get("status") == "PASS"
            and execution.get("backend") == expected_backend
            and execution.get("wire_layout") == expected_layout
            and execution.get("block_bits") == block_bits
            and execution.get("qubits") == qubits,
            f"{record['task_id']} {role}: identity/geometry differs",
        )
        require(
            execution.get("trace_orbit_activity") is traced
            and execution.get("trace_nonzero_amplitudes") is traced,
            f"{record['task_id']} {role}: trace role differs",
        )
        require(
            execution.get("verification_requested") is verified
            and execution.get("final_state_evidence_requested") is verified,
            f"{record['task_id']} {role}: verification role differs",
        )
        _check_false_zeros(execution, f"{record['task_id']} {role}")
    require(
        timed.get("final_state_digest") is None
        and timed.get("exact_support_digest") is None,
        "timed role contains post-timer final-state work",
    )
    circuit_digest = timed.get("circuit_semantic_digest")
    require(
        circuit_digest
        == correctness.get("circuit_semantic_digest")
        == support.get("circuit_semantic_digest"),
        "timed/correctness/support circuit semantic digest differs",
    )
    correctness_evidence = validate_final_state_evidence(
        correctness, role=f"{record['task_id']} correctness"
    )
    support_evidence = validate_final_state_evidence(
        support, role=f"{record['task_id']} support"
    )
    require(
        correctness_evidence.get("final_state_amplitudes") == (1 << qubits),
        "correctness replay did not cover the full state vector",
    )
    for field in (
        "circuit_semantic_digest",
        "final_state_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
        "exact_support_amplitudes",
        "final_state_amplitudes",
    ):
        require(
            correctness_evidence.get(field) == support_evidence.get(field),
            f"correctness/support canonical join differs in {field}",
        )
    require(
        record.get("canonical_final_state_digest")
        == correctness_evidence["final_state_semantic_digest"],
        "stored canonical final-state digest differs",
    )
    return correctness_evidence


def timing_metrics(record: dict[str, Any]) -> dict[str, float]:
    timed = record["timed"]
    end_to_end = finite_number(
        timed.get("elapsed_ns_including_layout_preprocessing"),
        "end-to-end time",
    )
    execution = finite_number(timed.get("elapsed_ns"), "execution time")
    preprocessing = finite_number(
        timed.get("wire_layout_preprocessing_elapsed_ns"),
        "layout preprocessing time",
    )
    require(
        math.isclose(
            end_to_end,
            execution + preprocessing,
            rel_tol=1.0e-12,
            abs_tol=1.0,
        ),
        "net time does not include layout preprocessing",
    )
    return {
        "end_to_end_ns": end_to_end,
        "execution_and_finalization_ns": execution,
        "layout_preprocessing_ns": preprocessing,
        "backend_region_ns": finite_number(
            timed.get("backend_timed_region_ns"), "backend region"
        ),
        "finalization_ns": finite_number(
            timed.get("finalization_elapsed_ns"), "finalization"
        ),
    }


def memory_metrics(record: dict[str, Any]) -> dict[str, int]:
    traces = record["timed"].get("gate_traces")
    require(isinstance(traces, list) and traces, "timed gate traces are empty")
    return {
        "peak_bytes": nonnegative_integer(
            record["timed"].get("peak_allocated_bytes"), "peak bytes"
        ),
        "persistent_bytes": nonnegative_integer(
            traces[-1].get("allocated_bytes"), "persistent bytes"
        ),
    }


def support_metrics(record: dict[str, Any]) -> dict[str, float | None]:
    execution = record["support_trace_replay"]
    traces = execution.get("gate_traces")
    require(isinstance(traces, list) and traces, "support traces are empty")
    qubits = int(execution["qubits"])
    block_bits = int(execution["block_bits"])
    total_amplitudes = 1 << qubits
    logical_blocks = 1 << (qubits - block_bits)
    block_size = 1 << block_bits
    amplitude_density: list[float] = []
    block_density: list[float] = []
    intra_block_density: list[float] = []
    candidates = 0
    input_active = 0
    eligible = 0
    skipped = 0
    for trace in traces:
        active_blocks = nonnegative_integer(
            trace.get("active_blocks"), "active blocks"
        )
        nonzero = nonnegative_integer(
            trace.get("nonzero_amplitudes"), "nonzero amplitudes"
        )
        require(
            active_blocks <= logical_blocks
            and nonzero <= total_amplitudes
            and nonzero <= active_blocks * block_size,
            "support trace exceeds block geometry",
        )
        block_density.append(active_blocks / logical_blocks)
        amplitude_density.append(nonzero / total_amplitudes)
        intra_block_density.append(
            0.0 if active_blocks == 0 else nonzero / (active_blocks * block_size)
        )
        candidate = nonnegative_integer(
            trace.get("candidate_blocks"), "candidate blocks"
        )
        active_input = nonnegative_integer(
            trace.get("input_active_blocks"), "input active blocks"
        )
        candidates += candidate
        input_active += active_input
        eligible += nonnegative_integer(
            trace.get("eligible_orbits"), "eligible orbits"
        )
        skipped += nonnegative_integer(
            trace.get("skipped_zero_orbits"), "skipped zero orbits"
        )
    return {
        "mean_amplitude_density": math.fsum(amplitude_density)
        / len(amplitude_density),
        "mean_block_density": math.fsum(block_density) / len(block_density),
        "mean_intra_block_density": math.fsum(intra_block_density)
        / len(intra_block_density),
        "candidate_expansion_over_input_active": (
            None if input_active == 0 else candidates / input_active
        ),
        "orbit_skip_over_eligible": (
            None if eligible == 0 else skipped / eligible
        ),
        "candidate_blocks": float(candidates),
        "input_active_blocks": float(input_active),
        "eligible_orbits": float(eligible),
        "skipped_zero_orbits": float(skipped),
    }


def pareto_frontier(
    points: Iterable[dict[str, Any]],
    *,
    objectives: tuple[str, ...] = (
        "end_to_end_p50_ns",
        "peak_p50_bytes",
        "persistent_p50_bytes",
    ),
) -> list[dict[str, Any]]:
    checked = list(points)
    for point in checked:
        for objective in objectives:
            finite_number(point.get(objective), objective)
    frontier: list[dict[str, Any]] = []
    for candidate in checked:
        dominated = False
        for challenger in checked:
            if challenger is candidate:
                continue
            no_worse = all(
                float(challenger[objective])
                <= float(candidate[objective])
                for objective in objectives
            )
            strictly_better = any(
                float(challenger[objective])
                < float(candidate[objective])
                for objective in objectives
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return sorted(
        frontier,
        key=lambda point: (
            float(point[objectives[0]]),
            float(point[objectives[1]]),
            str(point.get("variant")),
            int(point.get("block_bits", 0)),
        ),
    )


def summarize(input_dir: Path) -> dict[str, Any]:
    raw_hash = verify_raw_hash_manifest(input_dir)
    manifest = json.loads(
        (input_dir / "manifest.json").read_text(encoding="utf-8")
    )
    records = json.loads(
        (input_dir / "records.json").read_text(encoding="utf-8")
    )
    require(
        isinstance(manifest, dict)
        and manifest.get("schema_version") == 1
        and manifest.get("experiment") == "jetson-block-geometry"
        and manifest.get("status") == "PASS",
        "campaign manifest is invalid or incomplete",
    )
    require(
        isinstance(records, list)
        and records
        and manifest.get("records") == len(records)
        and manifest.get("records_sha256") == sha256(input_dir / "records.json"),
        "records do not match campaign manifest",
    )
    require(
        manifest.get("structural_false_zero_events") == 0,
        "campaign manifest contains a structural false zero",
    )
    evidence_by_task: dict[str, dict[str, Any]] = {}
    by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    semantic_digests: dict[str, str] = {}
    semantic_support: dict[str, tuple[str, int]] = {}
    for record in records:
        require(isinstance(record, dict), "record is not an object")
        evidence = validate_record(record)
        task_id = str(record["task_id"])
        require(task_id not in evidence_by_task, "duplicate task ID")
        evidence_by_task[task_id] = evidence
        pair = by_pair[str(record["pair_id"])]
        variant = str(record["variant"])
        require(variant not in pair, "duplicate variant within pair")
        pair[variant] = record
        semantic_cell = str(record["semantic_cell_id"])
        digest = str(record["timed"]["circuit_semantic_digest"])
        require(
            semantic_digests.setdefault(semantic_cell, digest) == digest,
            "block geometry changed logical circuit semantics",
        )
        support_key = (
            str(evidence["exact_support_digest"]),
            int(evidence["exact_support_amplitudes"]),
        )
        require(
            semantic_support.setdefault(semantic_cell, support_key)
            == support_key,
            "exact support differs across geometry/backend",
        )
    for pair_id, pair in by_pair.items():
        require(
            set(pair) == set(VARIANTS),
            f"pair {pair_id} lacks a vendor/custom/sparse variant",
        )
        logical_digests = {
            value["timed"]["circuit_semantic_digest"] for value in pair.values()
        }
        require(
            len(logical_digests) == 1,
            f"pair {pair_id} does not run the same circuit",
        )
        require(
            pair["vendor_dense"]["timed"]["backend"] == "dense_cuquantum",
            f"pair {pair_id} vendor denominator is not cuStateVec",
        )

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[
            (
                str(record["family"]),
                int(record["block_bits"]),
                str(record["variant"]),
            )
        ].append(record)
    groups: list[dict[str, Any]] = []
    for (family, block_bits, variant), selected in sorted(grouped.items()):
        timings = [timing_metrics(record) for record in selected]
        memories = [memory_metrics(record) for record in selected]
        supports = [support_metrics(record) for record in selected]
        vendor_ratios_end_to_end: list[float] = []
        custom_ratios_end_to_end: list[float] = []
        vendor_ratios_backend: list[float] = []
        custom_ratios_backend: list[float] = []
        for record, timing in zip(selected, timings, strict=True):
            pair = by_pair[str(record["pair_id"])]
            vendor_timing = timing_metrics(pair["vendor_dense"])
            custom_timing = timing_metrics(pair["custom_dense"])
            require(
                timing["end_to_end_ns"] > 0.0
                and timing["backend_region_ns"] > 0.0,
                "measured denominator is zero",
            )
            vendor_ratios_end_to_end.append(
                vendor_timing["end_to_end_ns"] / timing["end_to_end_ns"]
            )
            custom_ratios_end_to_end.append(
                custom_timing["end_to_end_ns"] / timing["end_to_end_ns"]
            )
            vendor_ratios_backend.append(
                vendor_timing["backend_region_ns"]
                / timing["backend_region_ns"]
            )
            custom_ratios_backend.append(
                custom_timing["backend_region_ns"]
                / timing["backend_region_ns"]
            )

        support_distributions: dict[str, Any] = {}
        for key in (
            "mean_amplitude_density",
            "mean_block_density",
            "mean_intra_block_density",
            "candidate_expansion_over_input_active",
            "orbit_skip_over_eligible",
        ):
            values = [value[key] for value in supports if value[key] is not None]
            support_distributions[key] = (
                distribution(float(value) for value in values)
                if values
                else {
                    "availability": "unavailable",
                    "reason": "zero denominator",
                }
            )
        total_candidates = math.fsum(
            float(value["candidate_blocks"]) for value in supports
        )
        total_input_active = math.fsum(
            float(value["input_active_blocks"]) for value in supports
        )
        total_eligible = math.fsum(
            float(value["eligible_orbits"]) for value in supports
        )
        total_skipped = math.fsum(
            float(value["skipped_zero_orbits"]) for value in supports
        )
        backend, layout = VARIANTS[variant]
        groups.append(
            {
                "family": family,
                "block_bits": block_bits,
                "variant": variant,
                "backend": backend,
                "wire_layout": layout,
                "samples": len(selected),
                "timing_scope": (
                    "trace-off; end_to_end includes wire-layout "
                    "preprocessing, gate loop, and explicit finalization"
                ),
                "timing_ns": {
                    key: distribution(value[key] for value in timings)
                    for key in (
                        "end_to_end_ns",
                        "execution_and_finalization_ns",
                        "layout_preprocessing_ns",
                        "backend_region_ns",
                        "finalization_ns",
                    )
                },
                "memory_bytes": {
                    "peak": distribution(
                        value["peak_bytes"] for value in memories
                    ),
                    "persistent": distribution(
                        value["persistent_bytes"] for value in memories
                    ),
                    "persistent_scope": (
                        "last timed gate trace, before any explicit "
                        "post-gate export"
                    ),
                },
                "support": {
                    **support_distributions,
                    "pooled_candidate_expansion_over_input_active": (
                        None
                        if total_input_active == 0.0
                        else total_candidates / total_input_active
                    ),
                    "pooled_orbit_skip_over_eligible": (
                        None
                        if total_eligible == 0.0
                        else total_skipped / total_eligible
                    ),
                    "measurement_scope": (
                        "separate instrumented replay; never timing eligible"
                    ),
                },
                "speedup_vs_vendor_custatevec": {
                    "end_to_end": distribution(vendor_ratios_end_to_end),
                    "backend_region": distribution(vendor_ratios_backend),
                },
                "speedup_vs_custom_dense_cuda": {
                    "end_to_end": distribution(custom_ratios_end_to_end),
                    "backend_region": distribution(custom_ratios_backend),
                },
                "logical_circuit_semantic_digests": sorted(
                    {
                        str(record["timed"]["circuit_semantic_digest"])
                        for record in selected
                    }
                ),
                "structural_false_zero_events": 0,
            }
        )

    b0_families = {
        str(group["family"]) for group in groups if group["block_bits"] == 0
    }
    all_families = {str(group["family"]) for group in groups}
    require(
        b0_families == all_families,
        "b=0 geometry is absent for one or more families",
    )
    family_summaries: list[dict[str, Any]] = []
    for family in sorted(all_families):
        points = [
            {
                "family": family,
                "block_bits": int(group["block_bits"]),
                "variant": str(group["variant"]),
                "backend": str(group["backend"]),
                "wire_layout": str(group["wire_layout"]),
                "end_to_end_p50_ns": float(
                    group["timing_ns"]["end_to_end_ns"]["p50"]
                ),
                "peak_p50_bytes": float(
                    group["memory_bytes"]["peak"]["p50"]
                ),
                "persistent_p50_bytes": float(
                    group["memory_bytes"]["persistent"]["p50"]
                ),
                "vendor_speedup_p50": float(
                    group["speedup_vs_vendor_custatevec"]["end_to_end"][
                        "p50"
                    ]
                ),
                "custom_dense_speedup_p50": float(
                    group["speedup_vs_custom_dense_cuda"]["end_to_end"][
                        "p50"
                    ]
                ),
            }
            for group in groups
            if group["family"] == family
        ]
        family_summaries.append(
            {
                "family": family,
                "pareto_objectives": (
                    "minimize trace-off end-to-end P50, peak P50 bytes, "
                    "and last-gate persistent P50 bytes"
                ),
                "pareto_frontier": pareto_frontier(points),
            }
        )

    platform_qualification = manifest.get("qualification")
    require(
        platform_qualification in {"claim_eligible", "exploratory_only"},
        "platform qualification is invalid",
    )
    reasons = list(manifest.get("qualification_reasons", []))
    statistical_counts_ok = (
        manifest.get("production") is True
        and isinstance(manifest.get("warmup_iterations"), int)
        and manifest["warmup_iterations"] >= 10
        and isinstance(manifest.get("measured_repetitions"), int)
        and manifest["measured_repetitions"] >= 100
    )
    if not statistical_counts_ok:
        reasons.append("production_10_warmup_100_measurement_contract_missing")
    qualification = (
        "claim_eligible"
        if platform_qualification == "claim_eligible"
        and statistical_counts_ok
        else "exploratory_only"
    )
    return {
        "schema_version": 1,
        "experiment": "jetson-block-geometry-summary",
        "status": "PASS",
        "qualification": qualification,
        "platform_qualification": platform_qualification,
        "qualification_reasons": list(dict.fromkeys(reasons)),
        "production": manifest.get("production"),
        "warmup_iterations": manifest.get("warmup_iterations"),
        "measured_repetitions": manifest.get("measured_repetitions"),
        "records": len(records),
        "pairs": len(by_pair),
        "semantic_cells": len(semantic_digests),
        "percentile_method": "linear_interpolation_on_order_statistics",
        "vendor_denominator": {
            "variant": "vendor_dense",
            "backend": "dense_cuquantum",
            "validated_for_every_pair": True,
        },
        "full_state_correctness": {
            "verification_backend": "dense_cuda",
            "all_amplitudes_covered": True,
            "correctness_and_support_replay_digests_joined": True,
            "exact_support_joined_across_geometry_and_backend": True,
        },
        "b0_acceptance": {
            "status": "PASS",
            "families": sorted(b0_families),
        },
        "structural_false_zero_events": 0,
        "raw_hash_aggregate_sha256": raw_hash["aggregate_sha256"],
        "input_manifest_sha256": sha256(input_dir / "manifest.json"),
        "groups": groups,
        "families": family_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.input_dir.resolve())
    atomic_write_json(args.output.resolve(), summary)
    print(
        json.dumps(
            {
                "status": "PASS",
                "groups": len(summary["groups"]),
                "qualification": summary["qualification"],
                "output": str(args.output.resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
