#!/usr/bin/env python3
"""Validate and summarize the paired diagonal-support fast-path campaign.

The statistical unit is a measurement block, not an individual timed gate.
For every density this processor first takes the P50 of the 100 timed gates in
each of five paired blocks.  It then reports geometric means of the five paired
P50 ratios.  The 95% intervals are exhaustive, deterministic, paired
non-parametric bootstrap percentile intervals (5**5 resamples).

The processor is intentionally specific to the runtime-scan-v2 exploratory
campaign.  It fails closed on protocol, semantic, policy, telemetry, build, or
provenance drift and never writes inside the raw evidence directory.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
BLOCK_COUNT = 5
WARMUP_ITERATIONS = 10
MEASURED_ITERATIONS = 100
DENSITIES = (1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0)
DENSE_BACKEND = "dense_cuquantum"
SPARSE_BACKEND = "block_sparse_cuda"
BACKENDS = (DENSE_BACKEND, SPARSE_BACKEND)

PROVENANCE_FIELDS = (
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
)
COMMON_POLICY = {
    "certified_support_fast_path": False,
    "internal_all_active_direct_commit": True,
    "external_all_active_direct_commit": False,
    "gate_scratch_reuse": True,
    "trace_orbit_activity": False,
    "deferred_monomial_epoch": False,
    "affine_phase_compiler": False,
    "block_phase_frame": True,
    "active_id_orbit_planner": False,
    "sorted_inverse_publication_fast_path": True,
    "zero_estimator_shadow": False,
    "max_deferred_monomial_actions": 1024,
}
MODE_POLICY = {
    "on": {
        "external_diagonal_support_fast_path": True,
        "finiteness_precondition": "runtime_scan_included",
        "pre_state_policy": (
            "fresh_backend_import_then_clear_finiteness_certificate"
        ),
    },
    "off": {
        "external_diagonal_support_fast_path": False,
        "finiteness_precondition": "none",
        "pre_state_policy": "fresh_backend_import_per_iteration",
    },
}
SEMANTIC_FIELDS = (
    "benchmark",
    "case_id",
    "precision",
    "qubits",
    "block_bits",
    "gate",
    "algebra_class",
    "gate_semantic_digest",
    "arity",
    "target_signature",
    "control_count",
    "control_signature",
    "requested_block_density",
    "seed",
    "pre_state_digest",
)
RAW_MATCH_FIELDS = (
    SEMANTIC_FIELDS
    + PROVENANCE_FIELDS
    + tuple(COMMON_POLICY)
    + (
        "record_type",
        "backend",
        "implementation_variant",
        "target_class",
        "target_locality",
        "target",
        "target2",
        "target_stride",
        "control_locality",
        "density",
        "active_block_ratio",
        "input_active_blocks",
        "realized_output_block_density",
        "representation_block_density",
        "warmups",
        "iterations",
        "warmup_iterations",
        "measured_iterations",
        "iteration",
        "pre_state_digest",
        "gate_trace_reserve",
        "timing_scope",
        "trace_input_active_blocks",
        "active_blocks",
    )
)
FINAL_MATCH_FIELDS = (
    SEMANTIC_FIELDS
    + PROVENANCE_FIELDS
    + tuple(COMMON_POLICY)
    + (
        "record_type",
        "backend",
        "implementation_variant",
        "warmup_iterations",
        "measured_iterations",
        "gate_trace_reserve",
        "timing_scope",
        "final_export_enabled",
        "final_state_amplitudes",
        "final_state_digest",
    )
)
HEX_64 = re.compile(r"^[0-9a-f]{64}$")
HEX_40 = re.compile(r"^[0-9a-f]{40}$")
HEX_12 = re.compile(r"^[0-9a-f]{12}$")
PRE_STATE_DIGEST = re.compile(r"^fnv1a64:[0-9a-f]{16}$")
GATE_DIGEST = re.compile(r"^fnv1a64-gate-v1:[0-9a-f]{16}$")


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


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def decode_json(value: bytes, label: str) -> Any:
    try:
        return json.loads(
            value.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{label}: invalid JSON: {error}") from error


def decode_jsonl(value: bytes, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{label}: invalid UTF-8: {error}") from error
    for line_number, line in enumerate(text.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank JSONL row")
        row = decode_json(line.encode("utf-8"), f"{label}:{line_number}")
        require(
            isinstance(row, dict),
            f"{label}:{line_number}: row is not an object",
        )
        rows.append(row)
    require(rows, f"{label}: no JSONL rows")
    return rows


def integer(value: Any, label: str, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label}: expected integer >= {minimum}",
    )
    return int(value)


def finite(value: Any, label: str, minimum: float = 0.0) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label}: expected finite number >= {minimum}",
    )
    return float(value)


def density_key(value: Any) -> str:
    checked = finite(value, "density")
    require(checked in DENSITIES, f"unexpected density {checked}")
    return format(checked, ".12g")


def percentile_type7(values: Sequence[float], probability: float) -> float:
    require(values, "percentile input is empty")
    require(0.0 <= probability <= 1.0, "percentile probability is invalid")
    ordered = sorted(float(value) for value in values)
    require(
        all(math.isfinite(value) for value in ordered),
        "percentile input is non-finite",
    )
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def geometric_mean(values: Iterable[float]) -> float:
    checked = [float(value) for value in values]
    require(
        checked
        and all(math.isfinite(value) and value > 0.0 for value in checked),
        "geometric mean requires positive finite values",
    )
    return math.exp(
        math.fsum(math.log(value) for value in checked) / len(checked)
    )


def paired_bootstrap_geomean_ci(
    ratios: Sequence[float],
) -> dict[str, Any]:
    checked = [float(value) for value in ratios]
    require(
        len(checked) == BLOCK_COUNT,
        f"bootstrap requires exactly {BLOCK_COUNT} paired blocks",
    )
    require(
        all(math.isfinite(value) and value > 0.0 for value in checked),
        "bootstrap ratios must be positive and finite",
    )
    replicates = [
        geometric_mean(checked[index] for index in indices)
        for indices in itertools.product(
            range(BLOCK_COUNT), repeat=BLOCK_COUNT
        )
    ]
    return {
        "confidence_level": 0.95,
        "lower": percentile_type7(replicates, 0.025),
        "upper": percentile_type7(replicates, 0.975),
        "resamples": len(replicates),
        "method": (
            "exhaustive_paired_nonparametric_n_out_of_n_bootstrap_"
            "percentile_type7"
        ),
        "random_seed": None,
    }


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _project(row: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    return {field: row.get(field) for field in fields}


def _validate_environment(
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    require(
        environment.get("schema_version") == 1
        and environment.get("record_type") == "sparseq_local_environment",
        "environment: schema or record type differs",
    )
    host = environment.get("host")
    source = environment.get("source")
    captured_at = environment.get("captured_at_utc")
    require(
        isinstance(captured_at, str)
        and captured_at.endswith("Z")
        and captured_at.strip() == captured_at,
        "environment: captured_at_utc is missing or not UTC",
    )
    try:
        parsed_capture = dt.datetime.fromisoformat(
            captured_at.removesuffix("Z") + "+00:00"
        )
    except ValueError as error:
        raise ValueError(
            "environment: captured_at_utc is malformed"
        ) from error
    require(
        parsed_capture.utcoffset() == dt.timedelta(0),
        "environment: captured_at_utc is not UTC",
    )
    require(
        isinstance(host, dict)
        and isinstance(host.get("hostname"), str)
        and host["hostname"],
        "environment: host identity is missing",
    )
    require(
        isinstance(source, dict)
        and source.get("git_repository") is True
        and isinstance(source.get("git_dirty"), bool)
        and isinstance(source.get("git_sha"), str)
        and HEX_40.fullmatch(source["git_sha"]) is not None
        and isinstance(source.get("tracked_tree_sha256"), str)
        and HEX_64.fullmatch(source["tracked_tree_sha256"]) is not None
        and isinstance(source.get("working_tree_status_sha256"), str)
        and HEX_64.fullmatch(source["working_tree_status_sha256"]) is not None,
        "environment: source provenance is incomplete",
    )
    artifacts = environment.get("artifacts")
    require(
        isinstance(artifacts, dict) and artifacts,
        "environment: dependency artifacts are missing",
    )
    for name, artifact in artifacts.items():
        require(
            isinstance(name, str)
            and isinstance(artifact, dict)
            and artifact.get("present") is True
            and integer(artifact.get("bytes"), f"environment/{name}/bytes", 1)
            > 0
            and isinstance(artifact.get("sha256"), str)
            and HEX_64.fullmatch(artifact["sha256"]) is not None,
            f"environment: artifact provenance is invalid for {name}",
        )
    return {
        "captured_at_utc": captured_at,
        "hostname": host["hostname"],
        "kernel_release": host.get("kernel_release"),
        "machine": host.get("machine"),
        "git_sha": source["git_sha"],
        "git_dirty": source["git_dirty"],
        "tracked_tree_sha256": source["tracked_tree_sha256"],
        "working_tree_status_sha256": source[
            "working_tree_status_sha256"
        ],
        "dependency_artifact_sha256": {
            name: artifact["sha256"]
            for name, artifact in sorted(artifacts.items())
        },
    }


def _validate_benchmark_provenance(
    row: Mapping[str, Any], label: str
) -> None:
    string_fields = (
        "device",
        "hostname",
        "version",
        "build_type",
        "build_flags",
        "compiler",
        "compute_capability",
        "compiled_cuda_architectures",
        "power_profile",
    )
    require(
        all(
            isinstance(row.get(field), str)
            and bool(row[field].strip())
            and row[field] == row[field].strip()
            for field in string_fields
        ),
        f"{label}: benchmark provenance string is missing or malformed",
    )
    require(
        isinstance(row.get("git_sha"), str)
        and HEX_12.fullmatch(row["git_sha"]) is not None,
        f"{label}: benchmark git SHA is malformed",
    )
    integer(
        row.get("cuda_runtime_version"),
        f"{label}/cuda_runtime_version",
        1,
    )
    integer(
        row.get("cuda_driver_version"),
        f"{label}/cuda_driver_version",
        1,
    )


def _validate_common_record(
    row: Mapping[str, Any],
    *,
    mode: str,
    backend: str,
    label: str,
) -> None:
    _validate_benchmark_provenance(row, label)
    require(
        row.get("schema_version") == 1
        and row.get("benchmark") == "cuda_gate"
        and row.get("precision") == "fp32"
        and row.get("qubits") == 22
        and row.get("block_bits") == 12
        and row.get("gate") == "rz"
        and row.get("algebra_class") == "general_diagonal"
        and row.get("arity") == 1
        and row.get("target_signature") == "18"
        and row.get("control_count") == 0
        and row.get("control_signature") == "none"
        and row.get("backend") == backend,
        f"{label}: semantic domain differs",
    )
    for key, expected in COMMON_POLICY.items():
        if (
            key == "gate_scratch_reuse"
            and row.get("record_type") == "cuda_gate_finalize"
        ):
            continue
        require(row.get(key) == expected, f"{label}: policy {key} differs")
    for key, expected in MODE_POLICY[mode].items():
        require(
            row.get(key) == expected,
            f"{label}: mode policy {key} differs",
        )
    expected_variant = (
        "vendor_custatevec"
        if backend == DENSE_BACKEND
        else "sparse_generic"
    )
    require(
        row.get("implementation_variant") == expected_variant,
        f"{label}: implementation variant differs",
    )
    require(
        isinstance(row.get("gate_semantic_digest"), str)
        and GATE_DIGEST.fullmatch(row["gate_semantic_digest"]) is not None
        and isinstance(row.get("pre_state_digest"), str)
        and PRE_STATE_DIGEST.fullmatch(row["pre_state_digest"]) is not None,
        f"{label}: semantic or pre-state digest is malformed",
    )
    seed = integer(row.get("seed"), f"{label}/seed")
    input_blocks = int(
        finite(
            row.get("requested_block_density"),
            f"{label}/requested_block_density",
        )
        * 1024
    )
    require(
        row.get("case_id")
        == (
            f"rz-q22-b12-t18-cnone-a{input_blocks}-s{seed}"
        ),
        f"{label}: case_id does not encode its seed and state shape",
    )


def _validate_raw(
    row: Mapping[str, Any],
    *,
    mode: str,
    backend: str,
    expected_density: float,
    label: str,
) -> dict[str, Any]:
    _validate_common_record(row, mode=mode, backend=backend, label=label)
    input_blocks = int(expected_density * 1024)
    require(
        row.get("record_type") == "cuda_gate_raw"
        and row.get("target_class") == "external"
        and row.get("target_locality") == "external"
        and row.get("target") == 18
        and row.get("target2") is None
        and row.get("target_stride") == 262144
        and row.get("control_locality") == "none"
        and row.get("density") == expected_density
        and row.get("active_block_ratio") == expected_density
        and row.get("requested_block_density") == expected_density
        and row.get("input_active_blocks") == input_blocks
        and row.get("warmups") == WARMUP_ITERATIONS
        and row.get("iterations") == MEASURED_ITERATIONS
        and row.get("warmup_iterations") == WARMUP_ITERATIONS
        and row.get("measured_iterations") == MEASURED_ITERATIONS
        and row.get("gate_trace_reserve") == 1
        and row.get("timing_scope") == "host_wall_Backend::ApplyGate",
        f"{label}: 10/100 timing or state-density protocol differs",
    )
    iteration = integer(row.get("iteration"), f"{label}/iteration")
    require(
        iteration < MEASURED_ITERATIONS,
        f"{label}: iteration is outside [0,99]",
    )
    elapsed_ns = finite(row.get("elapsed_ns"), f"{label}/elapsed_ns", 1.0)
    finite(
        row.get("cuda_event_region_ns"),
        f"{label}/cuda_event_region_ns",
    )
    require(
        row.get("structural_false_zero_events") == 0,
        f"{label}: false-zero event detected",
    )
    active_blocks = integer(
        row.get("active_blocks"), f"{label}/active_blocks"
    )
    if backend == DENSE_BACKEND:
        require(
            row.get("finiteness_certificate_scanned") is False
            and row.get("external_diagonal_support_fast_path_commits") == 0
            and row.get("structural_zero_authority") == "not_applicable"
            and row.get("structural_zero_decisions") == 0
            and row.get("support_proof") == "none"
            and row.get("data_motion") == "dense_payload_kernel"
            and row.get("candidate_blocks") == 0
            and row.get("trace_input_active_blocks") == 1024
            and row.get("realized_output_block_density") == 1.0
            and row.get("representation_block_density") == 1.0
            and active_blocks == 1024,
            f"{label}: cuStateVec control telemetry differs",
        )
    elif mode == "on":
        require(
            row.get("finiteness_certificate_scanned") is True
            and row.get("external_diagonal_support_fast_path_commits") == 1
            and row.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and row.get("structural_zero_decisions") == 0
            and row.get("support_proof") == "diagonal_support_nonexpanding"
            and row.get("data_motion")
            == "sparse_payload_support_nonexpanding"
            and row.get("candidate_blocks") == input_blocks
            and row.get("trace_input_active_blocks") == input_blocks
            and row.get("realized_output_block_density")
            == expected_density
            and row.get("representation_block_density")
            == expected_density
            and active_blocks == input_blocks,
            f"{label}: runtime scan or diagonal fast-path telemetry differs",
        )
    else:
        candidate_blocks = integer(
            row.get("candidate_blocks"), f"{label}/candidate_blocks"
        )
        decisions = integer(
            row.get("structural_zero_decisions"),
            f"{label}/structural_zero_decisions",
        )
        require(
            row.get("finiteness_certificate_scanned") is False
            and row.get("external_diagonal_support_fast_path_commits") == 0
            and row.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and row.get("support_proof") == "post_gate_exact_reduction"
            and row.get("data_motion") == "sparse_payload_kernel"
            and input_blocks <= candidate_blocks <= 2 * input_blocks
            and row.get("trace_input_active_blocks") == input_blocks
            and row.get("realized_output_block_density")
            == expected_density
            and row.get("representation_block_density")
            == expected_density
            and active_blocks == input_blocks
            and candidate_blocks - active_blocks == decisions,
            f"{label}: disabled generic-path telemetry differs",
        )
    return {
        "elapsed_ns": elapsed_ns,
        "iteration": iteration,
        "scan": bool(row.get("finiteness_certificate_scanned")),
        "commits": integer(
            row.get("external_diagonal_support_fast_path_commits"),
            f"{label}/commits",
        ),
        "false_zero_events": 0,
    }


def _validate_finalize(
    row: Mapping[str, Any],
    *,
    mode: str,
    backend: str,
    expected_density: float,
    label: str,
) -> None:
    _validate_common_record(row, mode=mode, backend=backend, label=label)
    require(
        row.get("record_type") == "cuda_gate_finalize"
        and row.get("requested_block_density") == expected_density
        and row.get("warmup_iterations") == WARMUP_ITERATIONS
        and row.get("measured_iterations") == MEASURED_ITERATIONS
        and row.get("gate_trace_reserve") == MEASURED_ITERATIONS
        and row.get("timing_scope")
        == "host_wall_Finalize_plus_optional_ExportState"
        and row.get("final_export_enabled") is False
        and row.get("final_state_amplitudes") == 0
        and row.get("final_state_digest") is None
        and row.get("structural_false_zero_events") == 0,
        f"{label}: finalize protocol or false-zero telemetry differs",
    )
    finite(row.get("elapsed_ns"), f"{label}/elapsed_ns")
    finite(
        row.get("metadata_finalize_elapsed_ns"),
        f"{label}/metadata_finalize_elapsed_ns",
    )
    if backend == DENSE_BACKEND:
        require(
            row.get("structural_zero_authority") == "not_applicable"
            and row.get("structural_zero_decisions") == 0
            and row.get("external_diagonal_support_fast_path_commits") == 0,
            f"{label}: dense finalize telemetry differs",
        )
    elif mode == "on":
        require(
            row.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and row.get("structural_zero_decisions") == 0
            and row.get("external_diagonal_support_fast_path_commits") == 1,
            f"{label}: fast-path finalize telemetry differs",
        )
    else:
        require(
            row.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and integer(
                row.get("structural_zero_decisions"),
                f"{label}/structural_zero_decisions",
            )
            >= 0
            and row.get("external_diagonal_support_fast_path_commits") == 0,
            f"{label}: generic finalize telemetry differs",
        )


def _expected_file_names() -> set[str]:
    return {
        "environment.json",
        *{
            f"block-{block_id}-{mode}.jsonl"
            for block_id in range(BLOCK_COUNT)
            for mode in MODE_POLICY
        },
    }


def _load_sources(
    raw_dir: Path,
) -> tuple[dict[str, bytes], dict[str, dict[str, Any]]]:
    require(raw_dir.is_dir(), f"raw directory is missing: {raw_dir}")
    files = {
        path.name: path
        for path in raw_dir.iterdir()
        if path.is_file() and not path.name.endswith(".tmp")
    }
    require(
        set(files) == _expected_file_names(),
        "raw source file set differs from five paired blocks plus environment",
    )
    payloads = {name: path.read_bytes() for name, path in files.items()}
    entries = {
        name: {
            "bytes": len(payload),
            "sha256": sha256_bytes(payload),
        }
        for name, payload in sorted(payloads.items())
    }
    return payloads, entries


def summarize(raw_dir: Path) -> dict[str, Any]:
    raw_dir = raw_dir.resolve()
    payloads, source_entries = _load_sources(raw_dir)
    environment_value = decode_json(
        payloads["environment.json"], "environment.json"
    )
    require(
        isinstance(environment_value, dict),
        "environment.json: root is not an object",
    )
    environment = _validate_environment(environment_value)

    rows: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for block_id in range(BLOCK_COUNT):
        for mode in MODE_POLICY:
            name = f"block-{block_id}-{mode}.jsonl"
            rows[(block_id, mode)] = decode_jsonl(payloads[name], name)
            require(
                len(rows[(block_id, mode)])
                == len(DENSITIES)
                * len(BACKENDS)
                * (MEASURED_ITERATIONS + 1),
                f"{name}: expected exactly 808 timed/finalize rows",
            )

    global_provenance: dict[str, Any] | None = None
    semantic_contexts: dict[tuple[int, str], dict[str, Any]] = {}
    raw_metrics: dict[
        tuple[int, str, str, str, int], dict[str, Any]
    ] = {}
    raw_records: dict[
        tuple[int, str, str, str, int], dict[str, Any]
    ] = {}
    finalize_records: dict[
        tuple[int, str, str, str], dict[str, Any]
    ] = {}
    telemetry = {
        "fast_on_sparse": {
            "timed_rows": 0,
            "finiteness_scans": 0,
            "fast_path_commits": 0,
            "false_zero_events": 0,
        },
        "fast_off_sparse": {
            "timed_rows": 0,
            "finiteness_scans": 0,
            "fast_path_commits": 0,
            "false_zero_events": 0,
        },
        "custatevec_control": {
            "timed_rows": 0,
            "finiteness_scans": 0,
            "fast_path_commits": 0,
            "false_zero_events": 0,
        },
    }

    for (block_id, mode), block_rows in rows.items():
        seen_iterations: dict[tuple[str, str], set[int]] = {}
        seen_finalize: set[tuple[str, str]] = set()
        for row_number, row in enumerate(block_rows, start=1):
            density = density_key(row.get("requested_block_density"))
            density_value = float(density)
            backend = row.get("backend")
            require(
                backend in BACKENDS,
                f"block-{block_id}-{mode}:{row_number}: backend differs",
            )
            label = f"block-{block_id}-{mode}:{row_number}"
            provenance = _project(row, PROVENANCE_FIELDS)
            if global_provenance is None:
                global_provenance = provenance
            require(
                provenance == global_provenance,
                f"{label}: build or hardware provenance drift",
            )
            semantic_key = (block_id, density)
            semantic_identity = _project(row, SEMANTIC_FIELDS)
            if semantic_key not in semantic_contexts:
                semantic_contexts[semantic_key] = semantic_identity
            require(
                semantic_identity == semantic_contexts[semantic_key],
                f"{label}: semantic or pre-state identity drifts within block",
            )
            record_type = row.get("record_type")
            if record_type == "cuda_gate_raw":
                metric = _validate_raw(
                    row,
                    mode=mode,
                    backend=backend,
                    expected_density=density_value,
                    label=label,
                )
                key = (
                    block_id,
                    mode,
                    density,
                    backend,
                    metric["iteration"],
                )
                require(key not in raw_records, f"{label}: duplicate timed row")
                raw_records[key] = row
                raw_metrics[key] = metric
                seen_iterations.setdefault((density, backend), set()).add(
                    metric["iteration"]
                )
                bucket = (
                    "custatevec_control"
                    if backend == DENSE_BACKEND
                    else f"fast_{mode}_sparse"
                )
                telemetry[bucket]["timed_rows"] += 1
                telemetry[bucket]["finiteness_scans"] += int(metric["scan"])
                telemetry[bucket]["fast_path_commits"] += metric["commits"]
            elif record_type == "cuda_gate_finalize":
                _validate_finalize(
                    row,
                    mode=mode,
                    backend=backend,
                    expected_density=density_value,
                    label=label,
                )
                key = (block_id, mode, density, backend)
                require(
                    key not in finalize_records,
                    f"{label}: duplicate finalize row",
                )
                finalize_records[key] = row
                seen_finalize.add((density, backend))
            else:
                raise ValueError(f"{label}: unexpected record type")
        expected_groups = {
            (format(density, ".12g"), backend)
            for density in DENSITIES
            for backend in BACKENDS
        }
        require(
            set(seen_iterations) == expected_groups
            and all(
                iterations == set(range(MEASURED_ITERATIONS))
                for iterations in seen_iterations.values()
            )
            and seen_finalize == expected_groups,
            f"block-{block_id}-{mode}: 10/100 group coverage differs",
        )

    require(global_provenance is not None, "record provenance is missing")
    require(
        global_provenance["hostname"] == environment["hostname"]
        and environment["git_sha"].startswith(global_provenance["git_sha"]),
        "environment and benchmark provenance do not match",
    )
    for density in DENSITIES:
        density_name = format(density, ".12g")
        contexts = [
            semantic_contexts[(block_id, density_name)]
            for block_id in range(BLOCK_COUNT)
        ]
        require(
            len({context["seed"] for context in contexts}) == BLOCK_COUNT
            and len(
                {context["pre_state_digest"] for context in contexts}
            )
            == BLOCK_COUNT,
            (
                f"density {density_name}: the five blocks do not have "
                "distinct seeds and pre-states"
            ),
        )

    for block_id in range(BLOCK_COUNT):
        for density in DENSITIES:
            density_name = format(density, ".12g")
            for backend in BACKENDS:
                for iteration in range(MEASURED_ITERATIONS):
                    on = raw_records[
                        (block_id, "on", density_name, backend, iteration)
                    ]
                    off = raw_records[
                        (block_id, "off", density_name, backend, iteration)
                    ]
                    require(
                        _project(on, RAW_MATCH_FIELDS)
                        == _project(off, RAW_MATCH_FIELDS),
                        (
                            f"block {block_id}/{density_name}/{backend}/"
                            f"{iteration}: semantic, build, or state pairing differs"
                        ),
                    )
                on_finalize = finalize_records[
                    (block_id, "on", density_name, backend)
                ]
                off_finalize = finalize_records[
                    (block_id, "off", density_name, backend)
                ]
                require(
                    _project(on_finalize, FINAL_MATCH_FIELDS)
                    == _project(off_finalize, FINAL_MATCH_FIELDS),
                    (
                        f"block {block_id}/{density_name}/{backend}: "
                        "finalize semantic or provenance pairing differs"
                    ),
                )

    density_results: list[dict[str, Any]] = []
    for density in DENSITIES:
        density_name = format(density, ".12g")
        block_samples: list[dict[str, Any]] = []
        off_over_on: list[float] = []
        dense_over_on: list[float] = []
        for block_id in range(BLOCK_COUNT):
            def block_p50(mode: str, backend: str) -> float:
                return percentile_type7(
                    [
                        raw_metrics[
                            (
                                block_id,
                                mode,
                                density_name,
                                backend,
                                iteration,
                            )
                        ]["elapsed_ns"]
                        for iteration in range(MEASURED_ITERATIONS)
                    ],
                    0.5,
                )

            on_sparse = block_p50("on", SPARSE_BACKEND)
            off_sparse = block_p50("off", SPARSE_BACKEND)
            on_dense = block_p50("on", DENSE_BACKEND)
            off_dense = block_p50("off", DENSE_BACKEND)
            fast_vs_off = off_sparse / on_sparse
            fast_vs_dense = on_dense / on_sparse
            off_over_on.append(fast_vs_off)
            dense_over_on.append(fast_vs_dense)
            block_samples.append(
                {
                    "block_id": block_id,
                    "fast_on_sparse_p50_ns": on_sparse,
                    "fast_off_sparse_p50_ns": off_sparse,
                    "fast_on_custatevec_p50_ns": on_dense,
                    "fast_off_custatevec_p50_ns": off_dense,
                    "fast_on_vs_off_speedup": fast_vs_off,
                    "fast_on_vs_custatevec_speedup": fast_vs_dense,
                }
            )
        density_results.append(
            {
                "density": density,
                "input_active_blocks": int(density * 1024),
                "paired_block_p50_samples": block_samples,
                "fast_on_vs_off": {
                    "ratio_direction": (
                        "fast_off_sparse_block_p50_ns_over_"
                        "fast_on_sparse_block_p50_ns"
                    ),
                    "paired_blocks": BLOCK_COUNT,
                    "geometric_mean_speedup": geometric_mean(off_over_on),
                    "bootstrap_95_percent_ci": (
                        paired_bootstrap_geomean_ci(off_over_on)
                    ),
                },
                "fast_on_vs_custatevec": {
                    "ratio_direction": (
                        "fast_on_custatevec_block_p50_ns_over_"
                        "fast_on_sparse_block_p50_ns"
                    ),
                    "paired_blocks": BLOCK_COUNT,
                    "geometric_mean_speedup": geometric_mean(dense_over_on),
                    "bootstrap_95_percent_ci": (
                        paired_bootstrap_geomean_ci(dense_over_on)
                    ),
                },
            }
        )

    processor_relative = Path(__file__).resolve().relative_to(ROOT).as_posix()
    processor_hash = sha256_file(Path(__file__).resolve())
    source_directory = (
        raw_dir.relative_to(ROOT).as_posix()
        if raw_dir.is_relative_to(ROOT)
        else raw_dir.name
    )
    source_manifest = [
        {"path": name, **source_entries[name]}
        for name in sorted(source_entries)
    ]
    return {
        "schema_version": 1,
        "kind": "sparseq.diagonal-support-ab.paired-block-summary",
        "status": "PASS",
        "claim_scope": (
            "exploratory_single_external_rz_gate_jetson_thor_"
            "no_final_state_export"
        ),
        "protocol": {
            "paired_blocks": BLOCK_COUNT,
            "densities": list(DENSITIES),
            "warmup_iterations_per_context": WARMUP_ITERATIONS,
            "measured_iterations_per_context": MEASURED_ITERATIONS,
            "timing_scope": "host_wall_Backend::ApplyGate",
            "statistical_unit": "paired_block_p50",
            "point_estimator": (
                "geometric_mean_of_five_paired_block_p50_ratios"
            ),
            "order_crossing_evidence": "unavailable",
            "order_crossing_limitation": (
                "raw records contain neither process-launch timestamps nor "
                "within-pair launch-order metadata; block pairing is "
                "validated, but on/off order crossing cannot be audited"
            ),
        },
        "domain": {
            "device": global_provenance["device"],
            "precision": "fp32",
            "qubits": 22,
            "block_bits": 12,
            "gate": "rz",
            "algebra_class": "general_diagonal",
            "target": 18,
            "target_locality": "external",
            "dense_backend": DENSE_BACKEND,
            "sparse_backend": SPARSE_BACKEND,
        },
        "policies": {
            "common": COMMON_POLICY,
            "fast_on": MODE_POLICY["on"],
            "fast_off": MODE_POLICY["off"],
        },
        "provenance": {
            "benchmark": global_provenance,
            "environment": environment,
        },
        "mechanism_audit": {
            **telemetry,
            "timed_rows_validated": (
                BLOCK_COUNT
                * len(MODE_POLICY)
                * len(DENSITIES)
                * len(BACKENDS)
                * MEASURED_ITERATIONS
            ),
            "finalize_rows_validated": (
                BLOCK_COUNT * len(MODE_POLICY) * len(DENSITIES) * len(BACKENDS)
            ),
            "false_zero_events_total": 0,
            "correctness_evidence_scope": (
                "exact-witness telemetry only; final-state export was disabled"
            ),
        },
        "densities": density_results,
        "source_directory": source_directory,
        "source_manifest": source_manifest,
        "source_aggregate_sha256": sha256_bytes(
            canonical_bytes(source_manifest)
        ),
        "processor_sha256": {processor_relative: processor_hash},
        "processor_aggregate_sha256": sha256_bytes(
            canonical_bytes({processor_relative: processor_hash})
        ),
    }


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_args(
        tuple(argv) if argv is not None else tuple(os.sys.argv[1:])
    )
    raw_dir = arguments.raw_dir.resolve()
    output = arguments.output.resolve()
    require(
        not output.is_relative_to(raw_dir),
        "refusing to write a processed summary inside the raw directory",
    )
    summary = summarize(raw_dir)
    before = {
        entry["path"]: entry["sha256"]
        for entry in summary["source_manifest"]
    }
    after = {
        name: sha256_file(raw_dir / name)
        for name in sorted(_expected_file_names())
    }
    require(before == after, "raw sources changed while being summarized")
    atomic_write_json(output, summary)
    print(output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as error:
        print(f"error: {error}", file=os.sys.stderr)
        raise SystemExit(2) from error
