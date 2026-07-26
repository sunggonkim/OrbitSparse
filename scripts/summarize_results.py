#!/usr/bin/env python3
"""Summarize sparseQ JSONL measurements without changing raw evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


ALLOWED_RECORD_TYPES = frozenset(
    {"measurement", "cuda_gate_raw", "cuda_gate_finalize"}
)
# These fields describe what a backend did, not the workload or environment
# that sparse and dense implementations must share. They remain grouping axes
# so each implementation path is reported independently, but they must never
# participate in sparse/dense pairing.
BACKEND_RESULT_FIELDS = frozenset(
    {
        "implementation_variant",
        "support_proof",
        "orbit_activity_traced",
        "data_motion",
        "payload_stationary",
        "payload_traffic_exact",
        "directory_materialized",
        "phase_frame_materialized",
        "finiteness_certificate_scanned",
        "metadata_program_flushed",
        "metadata_epoch_depth",
        "metadata_program_actions_pending",
        "metadata_program_actions_flushed",
        "finalization_actions",
        "finalization_metadata_bytes_read",
        "finalization_metadata_bytes_written",
        "final_state_amplitudes",
        "final_state_digest",
    }
)
GROUP_FIELDS = (
    "record_type",
    "benchmark",
    "case_id",
    "backend",
    "implementation_variant",
    "certified_support_fast_path",
    "external_diagonal_support_fast_path",
    "trace_orbit_activity",
    "deferred_monomial_epoch",
    "affine_phase_compiler",
    "block_phase_frame",
    "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path",
    "max_deferred_monomial_actions",
    "support_proof",
    "orbit_activity_traced",
    "data_motion",
    "payload_stationary",
    "payload_traffic_exact",
    "directory_materialized",
    "phase_frame_materialized",
    "finiteness_certificate_scanned",
    "metadata_program_flushed",
    "metadata_epoch_depth",
    "metadata_program_actions_pending",
    "metadata_program_actions_flushed",
    "finalization_actions",
    "finalization_metadata_bytes_read",
    "finalization_metadata_bytes_written",
    "final_state_amplitudes",
    "final_state_digest",
    "final_export_enabled",
    "precision",
    "qubits",
    "block_bits",
    "density",
    "active_block_ratio",
    "gate",
    "algebra_class",
    "gate_semantic_digest",
    "arity",
    "target_signature",
    "target_class",
    "target_locality",
    "target",
    "target2",
    "target_stride",
    "control_count",
    "control_signature",
    "control_locality",
    "seed",
    "pre_state_policy",
    "pre_state_digest",
    "warmup_iterations",
    "measured_iterations",
    "gate_trace_reserve",
    "device",
    "hostname",
    "git_sha",
    "version",
    "build_type",
    "build_flags",
    "compiler",
    "cuda_runtime_version",
    "cuda_driver_version",
    "compute_capability",
    "compiled_cuda_architectures",
    "power_profile",
    "timing_scope",
)
PAIRING_FIELDS = tuple(
    field
    for field in GROUP_FIELDS
    if field != "backend" and field not in BACKEND_RESULT_FIELDS
)


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


def _finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def validate_record(record: object, location: str) -> dict[str, Any]:
    """Validate one microbenchmark record before evidence aggregation."""

    if not isinstance(record, dict):
        raise ValueError(f"{location}: each JSONL record must be an object")
    if type(record.get("schema_version")) is not int:
        raise ValueError(f"{location}: schema_version must be an integer")
    if record["schema_version"] != 1:
        raise ValueError(f"{location}: unsupported schema_version")
    record_type = record.get("record_type")
    if record_type not in ALLOWED_RECORD_TYPES:
        allowed = ", ".join(sorted(ALLOWED_RECORD_TYPES))
        raise ValueError(
            f"{location}: record_type must be a microbenchmark type "
            f"({allowed}); got {record_type!r}"
        )
    elapsed = record.get("elapsed_ns")
    converted_elapsed = _finite_float(elapsed)
    if converted_elapsed is None or converted_elapsed < 0.0:
        raise ValueError(f"{location}: invalid elapsed_ns")
    certified_support = record.get("certified_support_fast_path")
    if certified_support is not None and type(certified_support) is not bool:
        raise ValueError(
            f"{location}: certified_support_fast_path must be a boolean"
        )
    for field in ("pre_state_policy", "pre_state_digest"):
        value = record.get(field)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{location}: {field} must be a non-empty string")
    for field in (
        "external_diagonal_support_fast_path",
        "trace_orbit_activity",
        "deferred_monomial_epoch",
        "affine_phase_compiler",
        "block_phase_frame",
        "active_id_orbit_planner",
        "sorted_inverse_publication_fast_path",
        "orbit_activity_traced",
        "payload_stationary",
        "payload_traffic_exact",
        "directory_materialized",
        "phase_frame_materialized",
        "finiteness_certificate_scanned",
        "metadata_program_flushed",
    ):
        value = record.get(field)
        if value is not None and type(value) is not bool:
            raise ValueError(f"{location}: {field} must be a boolean")
    return record


def portable_source_label(path: Path, source_root: Path | None) -> str:
    """Return a stable source label without leaking a configured root path."""

    if source_root is None:
        return path.as_posix()
    resolved_root = source_root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(
            f"input is outside --source-root: {path.name}"
        ) from error


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_records(
    paths: Iterable[Path], *, source_root: Path | None = None
) -> Iterable[dict[str, Any]]:
    for path in paths:
        source_label = portable_source_label(path, source_root)
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                record = validate_record(record, f"{path}:{line_number}")
                record["source_file"] = source_label
                yield record


def key_for(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(record.get(field) for field in GROUP_FIELDS)


def summarize(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    source_files: set[str] = set()
    for record_index, unvalidated in enumerate(records, 1):
        location = (
            f"{unvalidated.get('source_file', '<memory>')}:"
            f"{unvalidated.get('source_line', record_index)}"
            if isinstance(unvalidated, dict)
            else f"<memory>:{record_index}"
        )
        record = validate_record(unvalidated, location)
        groups[key_for(record)].append(record)
        source_file = record.get("source_file")
        if isinstance(source_file, str):
            source_files.add(source_file)

    summaries: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        elapsed = [float(row["elapsed_ns"]) for row in rows]
        item = {field: value for field, value in zip(GROUP_FIELDS, key)}
        item.update(
            {
                "count": len(elapsed),
                "mean_ns": statistics.fmean(elapsed),
                "p50_ns": percentile(elapsed, 0.50),
                "p99_ns": percentile(elapsed, 0.99),
                "p999_ns": percentile(elapsed, 0.999),
                "min_ns": min(elapsed),
                "max_ns": max(elapsed),
            }
        )
        summaries.append(item)

    dense_index: dict[tuple[Any, ...], float] = {}
    for item in summaries:
        if item["backend"] in {"cpu_reference", "dense_cuda", "dense_cuquantum"}:
            dense_key = tuple(item[field] for field in PAIRING_FIELDS)
            dense_index[dense_key] = float(item["p50_ns"])
    for item in summaries:
        compare_key = tuple(item[field] for field in PAIRING_FIELDS)
        baseline = dense_index.get(compare_key)
        if baseline is not None and item["p50_ns"] > 0:
            speedup_field = (
                "dense_finalize_p50_speedup"
                if item["record_type"] == "cuda_gate_finalize"
                else "dense_p50_speedup"
            )
            item[speedup_field] = baseline / float(item["p50_ns"])

    return {
        "schema_version": 1,
        "source_files": sorted(source_files),
        "record_count": sum(item["count"] for item in summaries),
        "groups": summaries,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="store input paths relative to this root and reject outsiders",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    missing = [path for path in args.inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing input files: {missing}")
    if args.source_root is not None and not args.source_root.is_dir():
        raise NotADirectoryError(f"invalid --source-root: {args.source_root}")
    result = summarize(
        iter_records(args.inputs, source_root=args.source_root)
    )
    result["source_sha256"] = {
        portable_source_label(path, args.source_root): sha256_file(path)
        for path in sorted(args.inputs)
    }
    result["processor_sha256"] = {
        "scripts/summarize_results.py": sha256_file(
            Path(__file__).resolve()
        )
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(
        f"summarized {result['record_count']} records into "
        f"{len(result['groups'])} groups: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
