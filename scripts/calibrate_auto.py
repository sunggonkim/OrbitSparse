#!/usr/bin/env python3
"""Build an auditable sparseQ auto-backend calibration table from JSONL."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

try:
    from .summarize_results import (
        ALLOWED_RECORD_TYPES,
        BACKEND_RESULT_FIELDS,
        percentile,
        portable_source_label,
        sha256_file,
    )
except ImportError:  # Direct execution adds this script's directory to sys.path.
    from summarize_results import (  # type: ignore[no-redef]
        ALLOWED_RECORD_TYPES,
        BACKEND_RESULT_FIELDS,
        percentile,
        portable_source_label,
        sha256_file,
    )


INPUT_SCHEMA_VERSION = 1
CALIBRATION_SCHEMA_VERSION = 3
CALIBRATION_RECORD_TYPES = frozenset({"measurement", "cuda_gate_raw"})
SKIPPED_CALIBRATION_RECORD_TYPES = frozenset({"cuda_gate_finalize"})
BOUNDARY_MEASUREMENT = "apply_gate_then_finalize_v1"
BOUNDARY_TIMING_SCOPE = (
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize"
)
PRODUCTION_WARMUP_ITERATIONS = 10
PRODUCTION_MEASURED_ITERATIONS = 100
BOUNDARY_PROOF_FIELDS = frozenset({
    "measurement_boundary",
    "apply_gate_elapsed_ns",
    "boundary_finalize_elapsed_ns",
    "boundary_finalize_invoked",
    "boundary_finalization_actions",
    "boundary_finalization_metadata_bytes_read",
    "boundary_finalization_metadata_bytes_written",
    "boundary_backend_finalization_elapsed_ns",
    "post_boundary_metadata_program_actions_pending",
})
REQUIRED_CONTEXT_FIELDS = (
    "benchmark",
    "precision",
    "qubits",
    "block_bits",
    "gate",
    "target_class",
)
REQUIRED_GATE_IDENTITY_FIELDS = (
    "algebra_class",
    "arity",
    "target_signature",
    "target",
    "control_count",
    "control_signature",
    "gate_semantic_digest",
)
OPTIONAL_CONTEXT_FIELDS = (
    "target_locality",
    "target2",
    "target_stride",
    "control_locality",
    "pre_state_policy",
    "warmup_iterations",
    "measured_iterations",
    "gate_trace_reserve",
    "certified_support_fast_path",
    "internal_all_active_direct_commit",
    "external_all_active_direct_commit",
    "external_diagonal_support_fast_path",
    "finiteness_precondition",
    "trace_orbit_activity",
    "deferred_monomial_epoch",
    "affine_phase_compiler",
    "block_phase_frame",
    "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path",
    "gate_scratch_reuse",
    "zero_estimator_shadow",
    "max_deferred_monomial_actions",
    "backend_order_protocol",
    "density_order_protocol",
)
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
    "timing_scope",
)
COMMON_PROVENANCE_FIELDS = frozenset(
    {
        "hostname",
        "git_sha",
        "version",
        "build_flags",
        "power_profile",
        "timing_scope",
    }
)
INTEGER_PROVENANCE_FIELDS = frozenset(
    {"cuda_runtime_version", "cuda_driver_version"}
)
DOMAIN_FIELDS = (
    "record_type",
    *REQUIRED_CONTEXT_FIELDS,
    *REQUIRED_GATE_IDENTITY_FIELDS,
    *OPTIONAL_CONTEXT_FIELDS,
    *PROVENANCE_FIELDS,
)
# These fields must match between sparse and dense rows in one density cell,
# but may legitimately differ across density points.  In particular, a
# block-density sweep constructs a different fixed input state at every ratio.
PAIRING_ONLY_FIELDS = (
    "case_id",
    "seed",
    "pre_state_digest",
    "backend_pair_order",
    "density_order_position",
)
FILTERABLE_FIELDS = frozenset(
    {
        *DOMAIN_FIELDS,
        *BACKEND_RESULT_FIELDS,
        *PAIRING_ONLY_FIELDS,
        "active_block_ratio",
        "density",
        "metadata_epoch_depth",
        "metadata_program_actions_pending",
        "metadata_program_actions_flushed",
    }
)
KNOWN_BACKEND_PAIRS = (
    ("block_sparse_cuda", "dense_cuquantum"),
    ("block_sparse_cuda", "dense_cuda"),
    ("block_sparse", "cpu_reference"),
)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value: object) -> float | None:
    if not _is_real_number(value):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def _require_nonempty_string(
    record: Mapping[str, Any], field: str, location: str
) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location}: {field} must be a non-empty string")
    return value


def _validate_boundary_measurement(
    record: Mapping[str, Any],
    location: str,
    backend: str,
    pending_actions: int,
) -> None:
    """Validate one fresh-prestate ApplyGate-to-Finalize timing boundary."""

    if record.get("measurement_boundary") != BOUNDARY_MEASUREMENT:
        raise ValueError(
            f"{location}: boundary-inclusive cuda_gate_raw requires "
            f"measurement_boundary={BOUNDARY_MEASUREMENT}"
        )
    if record.get("timing_scope") != BOUNDARY_TIMING_SCOPE:
        raise ValueError(
            f"{location}: boundary-inclusive cuda_gate_raw requires "
            f"timing_scope={BOUNDARY_TIMING_SCOPE}"
        )
    if record.get("boundary_finalize_invoked") is not True:
        raise ValueError(
            f"{location}: boundary-inclusive cuda_gate_raw must prove "
            "boundary_finalize_invoked=true"
        )
    if record.get("pre_state_policy") not in {
        "fresh_backend_import_per_iteration",
        "fresh_backend_import_then_clear_finiteness_certificate",
    }:
        raise ValueError(
            f"{location}: boundary-inclusive cuda_gate_raw requires a "
            "fresh-backend pre_state_policy"
        )
    data_motion = _require_nonempty_string(
        record, "data_motion", location
    )
    deferred_motion = data_motion in {
        "metadata_program_append",
        "metadata_affine_compose",
    }
    flushed_actions = record.get("metadata_program_actions_flushed")
    metadata_epoch_depth = record.get("metadata_epoch_depth")
    if type(flushed_actions) is not int or flushed_actions < 0:
        raise ValueError(
            f"{location}: metadata_program_actions_flushed must be a "
            "non-negative integer"
        )
    if type(metadata_epoch_depth) is not int or metadata_epoch_depth < 0:
        raise ValueError(
            f"{location}: metadata_epoch_depth must be a non-negative "
            "integer"
        )
    if backend != "block_sparse_cuda" and (
        pending_actions != 0 or deferred_motion
    ):
        raise ValueError(
            f"{location}: a non-sparse backend fabricated deferred "
            "metadata work"
        )
    if pending_actions > 0:
        if (
            backend != "block_sparse_cuda"
            or not deferred_motion
            or record.get("metadata_program_flushed") is not False
            or flushed_actions != 0
            or metadata_epoch_depth != pending_actions
        ):
            raise ValueError(
                f"{location}: pending metadata work is inconsistent with "
                "the fresh single-gate trace"
            )
    elif deferred_motion and (
        record.get("metadata_program_flushed") is not True
        or flushed_actions == 0
    ):
        raise ValueError(
            f"{location}: a deferred data-motion label without pending "
            "work requires an in-gate flush"
        )

    elapsed = _finite_float(record.get("elapsed_ns"))
    apply_elapsed = _finite_float(record.get("apply_gate_elapsed_ns"))
    finalize_elapsed = _finite_float(
        record.get("boundary_finalize_elapsed_ns")
    )
    for field, value in (
        ("elapsed_ns", elapsed),
        ("apply_gate_elapsed_ns", apply_elapsed),
        ("boundary_finalize_elapsed_ns", finalize_elapsed),
    ):
        if value is None or value < 0.0:
            raise ValueError(
                f"{location}: {field} must be finite and non-negative"
            )
    assert elapsed is not None
    assert apply_elapsed is not None
    assert finalize_elapsed is not None
    if not math.isclose(
        elapsed,
        apply_elapsed + finalize_elapsed,
        rel_tol=1.0e-12,
        abs_tol=1.0e-6,
    ):
        raise ValueError(
            f"{location}: boundary-inclusive elapsed_ns must equal "
            "apply_gate_elapsed_ns plus boundary_finalize_elapsed_ns"
        )

    finalization_actions = record.get("boundary_finalization_actions")
    post_boundary_pending = record.get(
        "post_boundary_metadata_program_actions_pending"
    )
    metadata_read = record.get(
        "boundary_finalization_metadata_bytes_read"
    )
    metadata_written = record.get(
        "boundary_finalization_metadata_bytes_written"
    )
    backend_finalize_elapsed = _finite_float(
        record.get("boundary_backend_finalization_elapsed_ns")
    )
    for field, value in (
        ("boundary_finalization_actions", finalization_actions),
        (
            "post_boundary_metadata_program_actions_pending",
            post_boundary_pending,
        ),
        ("boundary_finalization_metadata_bytes_read", metadata_read),
        ("boundary_finalization_metadata_bytes_written", metadata_written),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(
                f"{location}: {field} must be a non-negative integer"
            )
    if (
        backend_finalize_elapsed is None
        or backend_finalize_elapsed < 0.0
    ):
        raise ValueError(
            f"{location}: boundary_backend_finalization_elapsed_ns must "
            "be finite and non-negative"
        )
    if finalization_actions != pending_actions:
        raise ValueError(
            f"{location}: boundary_finalization_actions must exactly flush "
            "the immediate metadata_program_actions_pending count"
        )
    if post_boundary_pending != 0:
        raise ValueError(
            f"{location}: boundary-inclusive measurement retained deferred "
            "metadata actions after Finalize"
        )
    if finalization_actions == 0:
        if (
            metadata_read != 0
            or metadata_written != 0
            or backend_finalize_elapsed != 0.0
        ):
            raise ValueError(
                f"{location}: no-op Finalize must not report backend "
                "metadata work"
            )
    else:
        if (
            metadata_read == 0
            or metadata_written == 0
            or finalize_elapsed <= 0.0
            or backend_finalize_elapsed <= 0.0
        ):
            raise ValueError(
                f"{location}: materializing Finalize must report positive "
                "host/backend time and metadata traffic"
            )
        tolerance = max(1.0, abs(finalize_elapsed) * 1.0e-12)
        if backend_finalize_elapsed > finalize_elapsed + tolerance:
            raise ValueError(
                f"{location}: backend Finalize time exceeds its enclosing "
                "host boundary"
            )


def _validate_base_record(
    record: object, location: str
) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        raise ValueError(f"{location}: each JSONL record must be an object")
    if type(record.get("schema_version")) is not int:
        raise ValueError(f"{location}: schema_version must be an integer")
    if record["schema_version"] != INPUT_SCHEMA_VERSION:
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
        raise ValueError(
            f"{location}: elapsed_ns must be finite and non-negative"
        )
    _require_nonempty_string(record, "backend", location)
    if record_type in SKIPPED_CALIBRATION_RECORD_TYPES:
        return None
    if record_type not in CALIBRATION_RECORD_TYPES:
        allowed = ", ".join(sorted(CALIBRATION_RECORD_TYPES))
        raise ValueError(
            f"{location}: record_type is not calibration eligible "
            f"({allowed}); got {record_type!r}"
        )
    return record


def parse_where(expressions: Iterable[str]) -> dict[str, Any]:
    """Parse repeated FIELD=VALUE selectors using JSON scalar coercion."""

    filters: dict[str, Any] = {}
    for expression in expressions:
        field, separator, text = expression.partition("=")
        if not separator or not field or not text:
            raise ValueError("--where expects FIELD=VALUE")
        if field not in FILTERABLE_FIELDS:
            raise ValueError(f"unsupported --where field: {field}")
        if field in filters:
            raise ValueError(f"duplicate --where field: {field}")
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            value = text
        if isinstance(value, (dict, list)):
            raise ValueError("--where values must be JSON scalars")
        filters[field] = value
    return filters


def filter_records(
    records: Iterable[Mapping[str, Any]], filters: Mapping[str, Any]
) -> list[Mapping[str, Any]]:
    """Apply exact-match selectors before backend inference and calibration."""

    selected = [
        record
        for record in records
        if all(record.get(field) == value for field, value in filters.items())
    ]
    if not selected:
        rendered = ", ".join(
            f"{field}={value!r}" for field, value in sorted(filters.items())
        )
        raise ValueError(f"no records matched --where filters: {rendered}")
    return selected


def load_records(
    paths: Iterable[Path], *, source_root: Path | None = None
) -> list[dict[str, Any]]:
    """Load schema-v1 JSONL records, retaining source locations for provenance."""

    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing input file: {path}")
        source_label = portable_source_label(path, source_root)
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                location = f"{path}:{line_number}"
                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{location}: {error}") from error
                record = _validate_base_record(decoded, location)
                if record is None:
                    continue
                record = dict(record)
                record["source_file"] = source_label
                record["source_line"] = line_number
                records.append(record)
    if not records:
        raise ValueError("no measurement records were found")
    return records


def infer_backend_pair(records: Iterable[Mapping[str, Any]]) -> tuple[str, str]:
    """Infer one known sparse/dense pair, rejecting ambiguous input."""

    backends = {record.get("backend") for record in records}
    candidates = [
        pair
        for pair in KNOWN_BACKEND_PAIRS
        if pair[0] in backends and pair[1] in backends
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(
            "cannot infer a complete backend pair; pass --sparse-backend and "
            "--dense-backend"
        )
    raise ValueError(
        "multiple backend pairs are present; pass --sparse-backend and "
        "--dense-backend"
    )


def _validate_measurement(
    record: Mapping[str, Any], backend: str
) -> tuple[tuple[Any, ...], float, float]:
    location = (
        f"{record.get('source_file', '<memory>')}:"
        f"{record.get('source_line', '?')}"
    )
    if type(record.get("schema_version")) is not int:
        raise ValueError(f"{location}: schema_version must be an integer")
    if record["schema_version"] != INPUT_SCHEMA_VERSION:
        raise ValueError(f"{location}: unsupported schema_version")
    record_type = record.get("record_type")
    if record_type not in CALIBRATION_RECORD_TYPES:
        allowed = ", ".join(sorted(CALIBRATION_RECORD_TYPES))
        raise ValueError(
            f"{location}: record_type must be a microbenchmark type "
            f"({allowed}); got {record_type!r}"
        )
    if record_type == "cuda_gate_raw":
        _require_nonempty_string(record, "case_id", location)
        max_deferred_actions = record.get(
            "max_deferred_monomial_actions"
        )
        if (
            type(max_deferred_actions) is not int
            or max_deferred_actions <= 0
        ):
            raise ValueError(
                f"{location}: max_deferred_monomial_actions must be a "
                "positive integer"
            )
        data_motion = _require_nonempty_string(
            record, "data_motion", location
        )
        pending_actions = record.get("metadata_program_actions_pending")
        flushed_actions = record.get("metadata_program_actions_flushed")
        for field, value in (
            ("metadata_program_actions_pending", pending_actions),
            ("metadata_program_actions_flushed", flushed_actions),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{location}: {field} must be a non-negative integer"
                )
        append_elapsed = _finite_float(
            record.get("metadata_program_append_ns")
        )
        if append_elapsed is None or append_elapsed < 0.0:
            raise ValueError(
                f"{location}: metadata_program_append_ns must be finite "
                "and non-negative"
            )
        enqueue_only = (
            data_motion
            in {"metadata_program_append", "metadata_affine_compose"}
            or pending_actions != 0
            or append_elapsed != 0.0
        )
        boundary_evidence_present = (
            record.get("timing_scope") == BOUNDARY_TIMING_SCOPE
            or any(field in record for field in BOUNDARY_PROOF_FIELDS)
        )
        if boundary_evidence_present:
            assert isinstance(pending_actions, int)
            _validate_boundary_measurement(
                record, location, backend, pending_actions
            )
        elif enqueue_only:
            raise ValueError(
                f"{location}: enqueue-only cuda_gate_raw cannot calibrate "
                "auto fallback; provide a boundary-inclusive materialized "
                "measurement"
            )

    for field in REQUIRED_CONTEXT_FIELDS:
        value = record.get(field)
        if field in {"qubits", "block_bits"}:
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"{location}: {field} must be a non-negative integer"
                )
        else:
            _require_nonempty_string(record, field, location)

    qubits = int(record["qubits"])
    block_bits = int(record["block_bits"])
    if qubits == 0 or block_bits > qubits:
        raise ValueError(
            f"{location}: require qubits > 0 and block_bits <= qubits"
        )

    algebra_class = _require_nonempty_string(
        record, "algebra_class", location
    )
    if algebra_class not in {
        "signed_monomial",
        "general_monomial",
        "general_diagonal",
        "mixing",
    }:
        raise ValueError(f"{location}: unsupported algebra_class")

    arity = record.get("arity")
    if type(arity) is not int or arity not in (1, 2):
        raise ValueError(f"{location}: arity must be one or two")

    target = record.get("target")
    target2 = record.get("target2")
    target_stride = record.get("target_stride")
    if type(target) is not int or not 0 <= target < qubits:
        raise ValueError(
            f"{location}: target must be an integer in [0, qubits)"
        )
    if target2 is not None:
        if type(target2) is not int or not 0 <= target2 < qubits:
            raise ValueError(
                f"{location}: target2 must be an integer in [0, qubits)"
            )
        if target2 == target:
            raise ValueError(f"{location}: target2 must differ from target")
    if arity == 1 and target2 is not None:
        raise ValueError(f"{location}: one-target gate must not set target2")
    if arity == 2 and target2 is None:
        raise ValueError(f"{location}: two-target gate requires target2")

    target_signature = _require_nonempty_string(
        record, "target_signature", location
    )
    expected_targets = [target] if target2 is None else [target, target2]
    canonical_target_signature = ",".join(
        str(qubit) for qubit in expected_targets
    )
    if (
        len(expected_targets) != arity
        or target_signature != canonical_target_signature
    ):
        raise ValueError(
            f"{location}: target_signature must canonically encode ordered "
            "target/target2"
        )

    control_count = record.get("control_count")
    if (
        type(control_count) is not int
        or control_count < 0
        or control_count > qubits - arity
    ):
        raise ValueError(
            f"{location}: control_count is outside the state geometry"
        )
    control_signature = _require_nonempty_string(
        record, "control_signature", location
    )
    controls: list[tuple[int, bool]] = []
    if control_count == 0:
        if control_signature != "none":
            raise ValueError(
                f"{location}: zero controls require control_signature=none"
            )
    else:
        for encoded_control in control_signature.split(","):
            qubit_text, separator, value_text = encoded_control.partition("=")
            if (
                separator != "="
                or not qubit_text.isdecimal()
                or value_text not in {"0", "1"}
            ):
                raise ValueError(
                    f"{location}: control_signature must use ordered q=0|1 "
                    "entries"
                )
            control_qubit = int(qubit_text)
            if not 0 <= control_qubit < qubits:
                raise ValueError(
                    f"{location}: control_signature qubit is outside state"
                )
            controls.append((control_qubit, value_text == "1"))
        if len(controls) != control_count:
            raise ValueError(
                f"{location}: control_signature count does not match "
                "control_count"
            )
        control_qubits = [qubit for qubit, _ in controls]
        if (
            len(set(control_qubits)) != len(control_qubits)
            or set(control_qubits).intersection(expected_targets)
        ):
            raise ValueError(
                f"{location}: controls must be unique and disjoint from "
                "targets"
            )

    gate_semantic_digest = _require_nonempty_string(
        record, "gate_semantic_digest", location
    )
    digest_prefix = "fnv1a64-gate-v1:"
    digest_hex = gate_semantic_digest.removeprefix(digest_prefix)
    if (
        not gate_semantic_digest.startswith(digest_prefix)
        or len(digest_hex) != 16
        or any(character not in "0123456789abcdef" for character in digest_hex)
    ):
        raise ValueError(
            f"{location}: gate_semantic_digest must be a canonical "
            "fnv1a64-gate-v1 digest"
        )
    if target_stride is not None:
        if target is None:
            raise ValueError(
                f"{location}: target_stride requires an explicit target"
            )
        if type(target_stride) is not int or target_stride <= 0:
            raise ValueError(
                f"{location}: target_stride must be a positive integer"
            )
        if target_stride != 1 << target:
            raise ValueError(
                f"{location}: target_stride must equal 2**target"
            )
    for field in ("warmup_iterations", "measured_iterations"):
        value = record.get(field)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(
                f"{location}: {field} must be a non-negative integer"
            )
    if record.get("measured_iterations") == 0:
        raise ValueError(
            f"{location}: measured_iterations must be greater than zero"
        )
    gate_trace_reserve = record.get("gate_trace_reserve")
    if (
        type(gate_trace_reserve) is not int
        or gate_trace_reserve <= 0
    ):
        raise ValueError(
            f"{location}: gate_trace_reserve must be a positive integer"
        )
    for field in (
        "certified_support_fast_path",
        "internal_all_active_direct_commit",
        "external_all_active_direct_commit",
        "external_diagonal_support_fast_path",
        "trace_orbit_activity",
        "deferred_monomial_epoch",
        "affine_phase_compiler",
        "block_phase_frame",
        "active_id_orbit_planner",
        "sorted_inverse_publication_fast_path",
        "gate_scratch_reuse",
        "zero_estimator_shadow",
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
    finiteness_precondition = record.get("finiteness_precondition")
    if finiteness_precondition is not None and (
        finiteness_precondition
        not in {
            "none",
            "known_finite_certificate",
            "runtime_scan_included",
        }
    ):
        raise ValueError(
            f"{location}: finiteness_precondition must be none, "
            "known_finite_certificate, or runtime_scan_included"
        )
    if (
        record_type == "cuda_gate_raw"
        and finiteness_precondition == "runtime_scan_included"
    ):
        expected_pre_state_policy = (
            "fresh_backend_import_then_clear_finiteness_certificate"
        )
        if record.get("pre_state_policy") != expected_pre_state_policy:
            raise ValueError(
                f"{location}: runtime_scan_included requires "
                f"pre_state_policy={expected_pre_state_policy}"
            )
        scan_observed = record.get("finiteness_certificate_scanned")
        if backend == "block_sparse_cuda" and scan_observed is not True:
            raise ValueError(
                f"{location}: runtime_scan_included sparse timing must "
                "observe finiteness_certificate_scanned=true"
            )
        if backend != "block_sparse_cuda" and scan_observed is not False:
            raise ValueError(
                f"{location}: runtime_scan_included dense timing must "
                "observe finiteness_certificate_scanned=false"
            )

    required_provenance = set(COMMON_PROVENANCE_FIELDS)
    if record_type == "cuda_gate_raw":
        required_provenance.update(PROVENANCE_FIELDS)
    for field in required_provenance:
        value = record.get(field)
        if field in INTEGER_PROVENANCE_FIELDS:
            valid = type(value) is int and value >= 0
        else:
            valid = isinstance(value, str) and bool(value)
        if not valid:
            raise ValueError(
                f"{location}: missing or invalid provenance field {field}"
            )

    domain: list[Any] = []
    for field in DOMAIN_FIELDS:
        value = record.get(field)
        if value is not None and not isinstance(
            value, (str, int, float, bool)
        ):
            raise ValueError(
                f"{location}: domain field {field} must be a JSON scalar"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                f"{location}: domain field {field} must be finite"
            )
        domain.append(value)

    ratio = record.get("active_block_ratio")
    ratio_value = _finite_float(ratio)
    if ratio_value is None or not 0.0 <= ratio_value <= 1.0:
        raise ValueError(
            f"{location}: active_block_ratio must be finite and in [0, 1]"
        )
    if ratio_value == 0.0:
        ratio_value = 0.0  # Canonicalize negative zero for stable JSON output.

    density = record.get("density")
    if density is not None:
        density_value = _finite_float(density)
        if density_value is None or not math.isclose(
            density_value, ratio_value, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"{location}: density must match active_block_ratio"
            )

    elapsed_value = record.get("elapsed_ns")
    elapsed = _finite_float(elapsed_value)
    if elapsed is None or elapsed < 0.0:
        raise ValueError(
            f"{location}: elapsed_ns must be finite and non-negative"
        )
    pairing = [record.get(field) for field in PAIRING_ONLY_FIELDS]
    return (backend, *domain, *pairing, ratio_value), ratio_value, elapsed


def build_calibration(
    records: Iterable[Mapping[str, Any]],
    sparse_backend: str,
    dense_backend: str,
    *,
    require_balanced_order: bool = False,
) -> dict[str, Any]:
    """Aggregate matched microbenchmark cells into per-density P50 points.

    A cell is defined by one complete context/provenance domain, replicate
    seed, and active-block ratio. Each cell must exist for both backends with
    equal sample counts. Multiple context or provenance domains are rejected;
    callers must select one with ``--where`` before fitting a model.
    """

    if not sparse_backend or not dense_backend:
        raise ValueError("backend names must be non-empty")
    if sparse_backend == dense_backend:
        raise ValueError("sparse and dense backends must be different")

    selected = {sparse_backend, dense_backend}
    measurements: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    sources: set[str] = set()
    selected_record_count = 0
    domain_values: dict[str, set[Any]] = {
        field: set() for field in DOMAIN_FIELDS
    }
    order_cases: dict[
        float, dict[str, set[str]]
    ] = defaultdict(lambda: {
        "dense_then_sparse": set(),
        "sparse_then_dense": set(),
    })
    density_positions: dict[float, set[int]] = defaultdict(set)
    production_iterations: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    production_expected_iterations: dict[tuple[Any, ...], int] = {}

    for record in records:
        if record.get("record_type") in SKIPPED_CALIBRATION_RECORD_TYPES:
            location = (
                f"{record.get('source_file', '<memory>')}:"
                f"{record.get('source_line', '?')}"
            )
            skipped = _validate_base_record(dict(record), location)
            if skipped is not None:
                raise AssertionError("finalize record was not skipped")
            continue
        backend = record.get("backend")
        if backend not in selected:
            continue
        key, ratio, elapsed = _validate_measurement(record, str(backend))
        if require_balanced_order:
            if record.get("record_type") != "cuda_gate_raw":
                raise ValueError(
                    "balanced-order calibration requires cuda_gate_raw"
                )
            if record.get("timing_scope") != BOUNDARY_TIMING_SCOPE:
                raise ValueError(
                    "production balanced-order calibration requires the "
                    "boundary-inclusive ApplyGate-plus-Finalize timing scope"
                )
            if (
                record.get("backend_order_protocol")
                != "paired_mirrored_dense_sparse_v1"
                or record.get("density_order_protocol")
                != "seeded_density_permutation_v1"
            ):
                raise ValueError(
                    "production calibration requires mirrored backend and "
                    "seeded density order protocols"
                )
            pair_order = record.get("backend_pair_order")
            position = record.get("density_order_position")
            case_id = record.get("case_id")
            if (
                pair_order not in order_cases[ratio]
                or type(position) is not int
                or position < 0
                or not isinstance(case_id, str)
                or not case_id
            ):
                raise ValueError(
                    "calibration order evidence is malformed"
                )
            order_cases[ratio][str(pair_order)].add(case_id)
            density_positions[ratio].add(position)
            iteration = record.get("iteration")
            measured_iterations = record.get("measured_iterations")
            warmup_iterations = record.get("warmup_iterations")
            if (
                warmup_iterations != PRODUCTION_WARMUP_ITERATIONS
                or measured_iterations != PRODUCTION_MEASURED_ITERATIONS
            ):
                raise ValueError(
                    "production calibration requires exactly "
                    f"{PRODUCTION_WARMUP_ITERATIONS} warmups and "
                    f"{PRODUCTION_MEASURED_ITERATIONS} measured iterations "
                    "per backend/case cell"
                )
            if (
                type(iteration) is not int
                or type(measured_iterations) is not int
                or measured_iterations <= 0
                or not 0 <= iteration < measured_iterations
            ):
                raise ValueError(
                    "production calibration iteration evidence is malformed"
                )
            if iteration in production_iterations[key]:
                raise ValueError(
                    "production calibration contains a duplicate iteration "
                    "within one backend/case cell"
                )
            expected = production_expected_iterations.setdefault(
                key, measured_iterations
            )
            if expected != measured_iterations:
                raise ValueError(
                    "production calibration changed measured_iterations "
                    "within one backend/case cell"
                )
            production_iterations[key].add(iteration)
        measurements[key].append(elapsed)
        selected_record_count += 1
        source_file = record.get("source_file")
        if isinstance(source_file, str):
            sources.add(source_file)
        for field in DOMAIN_FIELDS:
            domain_values[field].add(record.get(field))

    if selected_record_count == 0:
        raise ValueError("no records matched the requested backend pair")
    if sparse_backend == "block_sparse_cuda":
        diagonal_policy_values = domain_values[
            "external_diagonal_support_fast_path"
        ]
        if None in diagonal_policy_values:
            raise ValueError(
                "CUDA calibration records must explicitly bind "
                "external_diagonal_support_fast_path; regenerate legacy "
                "measurements with the current benchmark"
            )
        finiteness_values = domain_values["finiteness_precondition"]
        if None in finiteness_values:
            raise ValueError(
                "CUDA calibration records must explicitly bind "
                "finiteness_precondition; regenerate legacy measurements "
                "with the current benchmark"
            )
    mixed_domain = {
        field: values
        for field, values in domain_values.items()
        if len(values) > 1
    }
    if mixed_domain:
        details = ", ".join(
            f"{field}={sorted(values, key=repr)!r}"
            for field, values in sorted(mixed_domain.items())
        )
        raise ValueError(
            "multiple calibration domains remain after filtering; use "
            f"--where to select one domain ({details})"
        )
    order_evidence: dict[str, Any] | None = None
    if require_balanced_order:
        for key, expected_count in production_expected_iterations.items():
            observed = production_iterations[key]
            expected = set(range(expected_count))
            if observed != expected:
                missing_iterations = sorted(expected.difference(observed))
                extra_iterations = sorted(observed.difference(expected))
                raise ValueError(
                    "production calibration iteration coverage is "
                    f"incomplete for cell {key!r}: "
                    f"missing={missing_iterations!r}, "
                    f"extra={extra_iterations!r}"
                )
        positions: set[int] = set()
        for ratio in sorted(order_cases):
            dense_first = order_cases[ratio]["dense_then_sparse"]
            sparse_first = order_cases[ratio]["sparse_then_dense"]
            if (
                not dense_first
                or len(dense_first) != 1
                or len(sparse_first) != 1
                or len(density_positions[ratio]) != 1
            ):
                raise ValueError(
                    "each density requires exactly one case in each mirrored "
                    "backend order at one sealed density-order position"
                )
            positions.update(density_positions[ratio])
        if positions != set(range(len(order_cases))):
            raise ValueError(
                "density-order positions must form one complete permutation"
            )
        order_evidence = {
            "schema": "balanced-gate-calibration-order-v1",
            "backend_order_protocol":
                "paired_mirrored_dense_sparse_v1",
            "density_order_protocol": "seeded_density_permutation_v1",
            "density_count": len(order_cases),
            "mirrored_case_count_per_density": {
                str(ratio): len(
                    order_cases[ratio]["dense_then_sparse"]
                )
                for ratio in sorted(order_cases)
            },
        }

    by_cell: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(dict)
    for key, elapsed in measurements.items():
        backend = str(key[0])
        cell = key[1:]
        by_cell[cell][backend] = elapsed

    missing: list[str] = []
    unbalanced: list[str] = []
    ratio_cell_medians: dict[float, dict[str, list[float]]] = defaultdict(
        lambda: {sparse_backend: [], dense_backend: []}
    )
    ratio_sample_counts: dict[float, int] = defaultdict(int)

    for cell, backend_rows in by_cell.items():
        absent = selected.difference(backend_rows)
        if absent:
            missing.append(f"cell={cell!r}, missing={sorted(absent)!r}")
            continue
        sparse_values = backend_rows[sparse_backend]
        dense_values = backend_rows[dense_backend]
        if len(sparse_values) != len(dense_values):
            unbalanced.append(
                f"cell={cell!r}, {sparse_backend}={len(sparse_values)}, "
                f"{dense_backend}={len(dense_values)}"
            )
            continue
        ratio = float(cell[-1])
        ratio_cell_medians[ratio][sparse_backend].append(
            percentile(sparse_values, 0.50)
        )
        ratio_cell_medians[ratio][dense_backend].append(
            percentile(dense_values, 0.50)
        )
        ratio_sample_counts[ratio] += len(sparse_values)

    if missing:
        raise ValueError("unpaired calibration measurements: " + "; ".join(missing))
    if unbalanced:
        raise ValueError("unbalanced calibration samples: " + "; ".join(unbalanced))
    if not ratio_cell_medians:
        raise ValueError("no matched calibration cells were found")

    points: list[dict[str, Any]] = []
    for ratio in sorted(ratio_cell_medians):
        cell_values = ratio_cell_medians[ratio]
        context_count = len(cell_values[sparse_backend])
        points.append(
            {
                "active_block_ratio": ratio,
                "sparse_gate_ns": percentile(
                    cell_values[sparse_backend], 0.50
                ),
                "dense_gate_ns": percentile(cell_values[dense_backend], 0.50),
                "matched_context_count": context_count,
                "samples_per_backend": ratio_sample_counts[ratio],
            }
        )

    domain = {
        field: next(iter(values))
        for field, values in domain_values.items()
        if values != {None}
    }
    result = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "kind": "sparseq.auto-calibration",
        "aggregation": "p50_of_matched_context_p50_ns",
        "sparse_backend": sparse_backend,
        "dense_backend": dense_backend,
        "source_files": sorted(sources),
        "selected_record_count": selected_record_count,
        "domain": domain,
        "points": points,
    }
    if order_evidence is not None:
        result["order_evidence"] = order_evidence
    return result


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Durably replace *path* with JSON using a temporary sibling file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create an AutoCalibrationModel-compatible JSON table from "
            "matched sparse/dense JSONL measurements."
        )
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="store input paths relative to this root and reject outsiders",
    )
    parser.add_argument("--sparse-backend")
    parser.add_argument("--dense-backend")
    parser.add_argument(
        "--where",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help=(
            "select one calibration domain; repeat for fields such as "
            "qubits, block_bits, gate, target, and precision"
        ),
    )
    parser.add_argument(
        "--require-balanced-order",
        action="store_true",
        help=(
            "require mirrored backend pairs and one seeded density "
            "permutation"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.sparse_backend is None) != (args.dense_backend is None):
        raise ValueError(
            "--sparse-backend and --dense-backend must be supplied together"
        )

    if args.source_root is not None and not args.source_root.is_dir():
        raise NotADirectoryError(f"invalid --source-root: {args.source_root}")
    filters = parse_where(args.where)
    records = filter_records(
        load_records(args.inputs, source_root=args.source_root), filters
    )
    if args.sparse_backend is None:
        sparse_backend, dense_backend = infer_backend_pair(records)
    else:
        sparse_backend = args.sparse_backend
        dense_backend = args.dense_backend

    result = build_calibration(
        records,
        sparse_backend,
        dense_backend,
        require_balanced_order=args.require_balanced_order,
    )
    result["filters"] = filters
    result["source_sha256"] = {
        portable_source_label(path, args.source_root): sha256_file(path)
        for path in sorted(args.inputs)
    }
    result["processor_sha256"] = {
        "scripts/calibrate_auto.py": sha256_file(Path(__file__).resolve()),
        "scripts/summarize_results.py": sha256_file(
            Path(__file__).with_name("summarize_results.py").resolve()
        ),
    }
    atomic_write_json(args.output, result)
    print(
        f"calibrated {sparse_backend} against {dense_backend}: "
        f"{len(result['points'])} points from "
        f"{result['selected_record_count']} records -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
