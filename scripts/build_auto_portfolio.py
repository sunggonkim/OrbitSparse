#!/usr/bin/env python3
"""Seal gate curves, conversion measurements, and a planned horizon.

The output is the schema-v1 ``sparseq.auto-calibration-portfolio`` consumed by
``auto_cuda_cuquantum_portfolio``.  This processor deliberately does not fit
or synthesize missing observations: every gate signature must have a complete
schema-v3 calibration curve, and the host-staged conversion scalar is the
median of measured case medians.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from .calibrate_auto import atomic_write_json
    from .summarize_results import (
        percentile,
        portable_source_label,
        sha256_file,
    )
except ImportError:  # Direct execution adds this script's directory to sys.path.
    from calibrate_auto import atomic_write_json  # type: ignore[no-redef]
    from summarize_results import (  # type: ignore[no-redef]
        percentile,
        portable_source_label,
        sha256_file,
    )


PORTFOLIO_SCHEMA_VERSION = 2
CALIBRATION_SCHEMA_VERSION = 3
CONVERSION_INPUT_SCHEMA_VERSION = 1
CONVERSION_RECORD_TYPE = "cuda_custatevec_conversion_raw"
CONVERSION_BENCHMARK = "cuda_custatevec_conversion"
PORTFOLIO_KIND = "sparseq.auto-calibration-portfolio"
CALIBRATION_KIND = "sparseq.auto-calibration"
SPARSE_BACKEND = "block_sparse_cuda"
DENSE_BACKEND = "dense_cuquantum"
GATE_TIMING_SCOPE = (
    "host_wall_Backend::ApplyGate_plus_Backend::Finalize"
)
CONVERSION_TIMING_SCOPE = (
    "host_wall_CudaBackend::ExportState_plus_"
    "CuStateVecBackend::Initialize_plus_ImportState"
)
PRODUCTION_WARMUPS = 10
PRODUCTION_SAMPLES = 100
CONVERSION_AGGREGATIONS = frozenset({
    "p50_of_complete_case_p50_ns",
    "conservative_max_case_p99_ns",
})

GATE_DIGEST_PATTERN = re.compile(r"^fnv1a64-gate-v1:[0-9a-f]{16}$")
STATE_DIGEST_PATTERN = re.compile(r"^fnv1a64:[0-9a-f]{16}$")
QUBIT_PATTERN = re.compile(r"^(0|[1-9][0-9]*)$")
ALGEBRA_CLASSES = {
    "signed_monomial",
    "general_diagonal",
    "general_monomial",
    "mixing",
}

STRING_COMMON_FIELDS = (
    "precision",
    "device",
    "hostname",
    "git_sha",
    "version",
    "build_type",
    "build_flags",
    "compiler",
    "compute_capability",
    "compiled_cuda_architectures",
    "power_profile",
)
INTEGER_COMMON_FIELDS = (
    "qubits",
    "block_bits",
    "cuda_runtime_version",
    "cuda_driver_version",
    "gate_trace_reserve",
    "warmup_iterations",
    "measured_iterations",
    "max_deferred_monomial_actions",
)
POLICY_FIELDS = (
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
)
COMMON_CURVE_FIELDS = (
    *STRING_COMMON_FIELDS,
    *INTEGER_COMMON_FIELDS,
    *POLICY_FIELDS,
    "backend_order_protocol",
    "density_order_protocol",
    "timing_scope",
)
CONVERSION_MATCH_FIELDS = (
    *STRING_COMMON_FIELDS,
    *INTEGER_COMMON_FIELDS,
    *POLICY_FIELDS,
)
EVIDENCE_POLICY_FIELDS = POLICY_FIELDS + (
    "max_deferred_monomial_actions",
)
PLAN_PROHIBITED_FIELDS = frozenset({
    "gate_traces",
    "elapsed_ns",
    "timing_scope",
    "active_blocks",
    "nonzero_amplitudes",
    "exact_support_digest",
    "exact_support_amplitudes",
    "final_state_amplitudes",
    "final_state_digest",
    "portfolio_selector_telemetry",
})


def _reject_duplicate_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result


def _decode_json(text: str, location: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise ValueError(f"{location}: {error}") from error


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_number(value: object, field: str, location: str) -> float:
    if not _is_number(value):
        raise ValueError(f"{location}: {field} must be a number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{location}: {field} must be finite")
    return converted


def _nonempty_string(
    record: Mapping[str, Any], field: str, location: str
) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{location}: {field} must be a non-empty string")
    return value


def _positive_integer(
    record: Mapping[str, Any], field: str, location: str
) -> int:
    value = record.get(field)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{location}: {field} must be a positive integer")
    return value


def _nonnegative_integer(
    record: Mapping[str, Any], field: str, location: str
) -> int:
    value = record.get(field)
    if type(value) is not int or value < 0:
        raise ValueError(
            f"{location}: {field} must be a non-negative integer"
        )
    return value


def _boolean(
    record: Mapping[str, Any], field: str, location: str
) -> bool:
    value = record.get(field)
    if type(value) is not bool:
        raise ValueError(f"{location}: {field} must be a boolean")
    return value


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def fnv1a64_file(path: Path) -> str:
    value = 14695981039346656037
    for byte in path.read_bytes():
        value ^= byte
        value = (value * 1099511628211) & ((1 << 64) - 1)
    return f"fnv1a64:{value:016x}"


def _load_object(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {description}: {path}")
    decoded = _decode_json(path.read_text(encoding="utf-8"), str(path))
    if not isinstance(decoded, dict):
        raise ValueError(f"{path}: {description} must be a JSON object")
    return decoded


def _require_production_protocol(
    record: Mapping[str, Any], location: str
) -> None:
    warmups = _positive_integer(record, "warmup_iterations", location)
    samples = _positive_integer(record, "measured_iterations", location)
    if warmups != PRODUCTION_WARMUPS or samples != PRODUCTION_SAMPLES:
        raise ValueError(
            f"{location}: production calibration requires exactly "
            f"{PRODUCTION_WARMUPS} warm-ups and "
            f"{PRODUCTION_SAMPLES} measured iterations"
        )


def _target_qubits(
    signature: str, qubits: int, arity: int, location: str
) -> list[int]:
    if arity not in {1, 2}:
        raise ValueError(f"{location}: arity must be 1 or 2")
    tokens = signature.split(",")
    if len(tokens) != arity or any(
        QUBIT_PATTERN.fullmatch(token) is None for token in tokens
    ):
        raise ValueError(
            f"{location}: target_signature is not canonical"
        )
    targets = [int(token) for token in tokens]
    if (
        any(target >= qubits for target in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError(
            f"{location}: target_signature has an out-of-range or "
            "duplicate target"
        )
    return targets


def _control_qubits(
    signature: str,
    qubits: int,
    control_count: int,
    targets: Sequence[int],
    location: str,
) -> list[int]:
    if control_count == 0:
        if signature != "none":
            raise ValueError(
                f"{location}: zero controls require signature none"
            )
        return []
    entries = signature.split(",")
    if len(entries) != control_count:
        raise ValueError(
            f"{location}: control_signature does not match control_count"
        )
    controls: list[int] = []
    for entry in entries:
        pieces = entry.split("=")
        if (
            len(pieces) != 2
            or QUBIT_PATTERN.fullmatch(pieces[0]) is None
            or pieces[1] not in {"0", "1"}
        ):
            raise ValueError(
                f"{location}: control_signature is not canonical"
            )
        controls.append(int(pieces[0]))
    if (
        any(control >= qubits for control in controls)
        or len(set(controls)) != len(controls)
        or set(controls).intersection(targets)
    ):
        raise ValueError(
            f"{location}: control_signature has an out-of-range, "
            "duplicate, or target-overlapping control"
        )
    return controls


def cost_class_key(
    block_bits: int,
    algebra_class: str,
    targets: Sequence[int],
    controls: Sequence[int],
) -> str:
    """Return the runtime-compatible deterministic coarse cost-class key."""

    if algebra_class not in ALGEBRA_CLASSES:
        raise ValueError(f"unsupported algebra_class: {algebra_class}")
    target_pattern = "".join(
        "I" if target < block_bits else "E" for target in targets
    )
    control_pattern = "".join(
        "I" if control < block_bits else "E" for control in controls
    )
    return (
        f"sparseq-cost-class-v1:b={block_bits}"
        f"|a={algebra_class}|r={len(targets)}|t={target_pattern}"
        f"|c={len(controls)}|u={control_pattern or 'none'}"
    )


def validate_curve(
    curve: object, location: str
) -> tuple[str, str, dict[str, Any]]:
    """Validate one executable schema-v3 gate calibration."""

    if not isinstance(curve, dict):
        raise ValueError(f"{location}: calibration must be an object")
    if type(curve.get("schema_version")) is not int or (
        curve["schema_version"] != CALIBRATION_SCHEMA_VERSION
    ):
        raise ValueError(f"{location}: calibration must use schema_version 3")
    if curve.get("kind") != CALIBRATION_KIND:
        raise ValueError(f"{location}: unsupported calibration kind")
    if curve.get("sparse_backend") != SPARSE_BACKEND or (
        curve.get("dense_backend") != DENSE_BACKEND
    ):
        raise ValueError(
            f"{location}: calibration backend pair must be "
            f"{SPARSE_BACKEND}->{DENSE_BACKEND}"
        )
    _nonempty_string(curve, "aggregation", location)
    domain = curve.get("domain")
    if not isinstance(domain, dict):
        raise ValueError(f"{location}: domain must be an object")
    domain_location = f"{location}.domain"

    precision = _nonempty_string(domain, "precision", domain_location)
    if precision not in {"fp32", "fp64"}:
        raise ValueError(f"{domain_location}: unsupported precision")
    qubits = _positive_integer(domain, "qubits", domain_location)
    block_bits = _nonnegative_integer(
        domain, "block_bits", domain_location
    )
    if qubits >= 63 or block_bits > qubits:
        raise ValueError(f"{domain_location}: invalid state geometry")
    if domain.get("record_type") != "cuda_gate_raw" or (
        domain.get("benchmark") != "cuda_gate"
    ):
        raise ValueError(
            f"{domain_location}: production curve must come from "
            "cuda_gate_raw records"
        )
    if domain.get("timing_scope") != GATE_TIMING_SCOPE:
        raise ValueError(
            f"{domain_location}: gate timing_scope must be "
            f"{GATE_TIMING_SCOPE}"
        )

    for field in STRING_COMMON_FIELDS:
        value = _nonempty_string(domain, field, domain_location)
        if field in {
            "device",
            "git_sha",
            "version",
            "build_type",
            "build_flags",
            "compiler",
            "compute_capability",
            "compiled_cuda_architectures",
            "power_profile",
        } and value == "unknown":
            raise ValueError(
                f"{domain_location}: {field}=unknown is not executable "
                "production provenance"
            )
    for field in INTEGER_COMMON_FIELDS:
        if field == "block_bits":
            _nonnegative_integer(domain, field, domain_location)
        else:
            _positive_integer(domain, field, domain_location)
    for field in POLICY_FIELDS:
        _boolean(domain, field, domain_location)
    finiteness_precondition = _nonempty_string(
        domain, "finiteness_precondition", domain_location
    )
    if finiteness_precondition not in {
        "none",
        "known_finite_certificate",
        "runtime_scan_included",
    }:
        raise ValueError(
            f"{domain_location}: unsupported finiteness_precondition"
        )
    _require_production_protocol(domain, domain_location)

    gate = _nonempty_string(domain, "gate", domain_location)
    arity = _positive_integer(domain, "arity", domain_location)
    if arity not in {1, 2} or arity > qubits:
        raise ValueError(f"{domain_location}: arity must be 1 or 2")
    target = _nonnegative_integer(domain, "target", domain_location)
    if target >= qubits:
        raise ValueError(f"{domain_location}: target is outside the state")
    target_signature = _nonempty_string(
        domain, "target_signature", domain_location
    )
    targets = _target_qubits(
        target_signature, qubits, arity, domain_location
    )
    if targets[0] != target:
        raise ValueError(
            f"{domain_location}: target_signature does not match target"
        )
    control_count = _nonnegative_integer(
        domain, "control_count", domain_location
    )
    control_signature = _nonempty_string(
        domain, "control_signature", domain_location
    )
    controls = _control_qubits(
        control_signature,
        qubits,
        control_count,
        targets,
        domain_location,
    )
    algebra_class = _nonempty_string(
        domain, "algebra_class", domain_location
    )
    key = cost_class_key(
        block_bits, algebra_class, targets, controls
    )
    digest = _nonempty_string(
        domain, "gate_semantic_digest", domain_location
    )
    if GATE_DIGEST_PATTERN.fullmatch(digest) is None:
        raise ValueError(
            f"{domain_location}: non-canonical gate_semantic_digest"
        )
    if not gate:
        raise AssertionError("validated gate name became empty")

    points = curve.get("points")
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError(
            f"{location}: production curve needs at least two density points"
        )
    previous_ratio = -1.0
    for index, point in enumerate(points):
        point_location = f"{location}.points[{index}]"
        if not isinstance(point, dict):
            raise ValueError(f"{point_location}: point must be an object")
        ratio = _finite_number(
            point.get("active_block_ratio"),
            "active_block_ratio",
            point_location,
        )
        sparse_ns = _finite_number(
            point.get("sparse_gate_ns"), "sparse_gate_ns", point_location
        )
        dense_ns = _finite_number(
            point.get("dense_gate_ns"), "dense_gate_ns", point_location
        )
        if not 0.0 <= ratio <= 1.0 or ratio <= previous_ratio:
            raise ValueError(
                f"{point_location}: density ratios must be strictly "
                "increasing in [0, 1]"
            )
        if sparse_ns <= 0.0 or dense_ns <= 0.0:
            raise ValueError(
                f"{point_location}: measured latencies must be positive"
            )
        samples = _positive_integer(
            point, "samples_per_backend", point_location
        )
        if samples < PRODUCTION_SAMPLES:
            raise ValueError(
                f"{point_location}: fewer than {PRODUCTION_SAMPLES} "
                "samples per backend"
            )
        _positive_integer(point, "matched_context_count", point_location)
        previous_ratio = ratio
    return digest, key, domain


def load_curves(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not paths:
        raise ValueError("at least one --curve is required")
    curves_by_cost_class: dict[str, dict[str, Any]] = {}
    reference_domain: dict[str, Any] | None = None
    for path in paths:
        curve = _load_object(path, "gate calibration")
        _digest, key, domain = validate_curve(curve, str(path))
        if key in curves_by_cost_class:
            raise ValueError(f"duplicate gate cost class: {key}")
        if reference_domain is None:
            reference_domain = domain
        else:
            for field in COMMON_CURVE_FIELDS:
                if reference_domain.get(field) != domain.get(field):
                    raise ValueError(
                        "gate curves do not share one common "
                        f"platform/build/geometry/policy domain: {field}"
                    )
        sealed_curve = copy.deepcopy(curve)
        sealed_curve["cost_class_key"] = key
        curves_by_cost_class[key] = sealed_curve
    if reference_domain is None:
        raise AssertionError("non-empty curve paths produced no domain")
    ordered = [
        curves_by_cost_class[key]
        for key in sorted(curves_by_cost_class)
    ]
    return ordered, reference_domain


def validate_balanced_curve_evidence(
    curves: Sequence[Mapping[str, Any]],
) -> None:
    for index, curve in enumerate(curves):
        location = f"curve[{index}]"
        domain = curve.get("domain")
        evidence = curve.get("order_evidence")
        if (
            not isinstance(domain, dict)
            or domain.get("backend_order_protocol")
            != "paired_mirrored_dense_sparse_v1"
            or domain.get("density_order_protocol")
            != "seeded_density_permutation_v1"
            or not isinstance(evidence, dict)
            or evidence.get("schema")
            != "balanced-gate-calibration-order-v1"
            or evidence.get("backend_order_protocol")
            != "paired_mirrored_dense_sparse_v1"
            or evidence.get("density_order_protocol")
            != "seeded_density_permutation_v1"
        ):
            raise ValueError(
                f"{location} lacks sealed balanced order evidence"
            )
        points = curve.get("points")
        if not isinstance(points, list) or not points:
            raise ValueError(f"{location} has no calibration points")
        density_count = evidence.get("density_count")
        if type(density_count) is not int or density_count != len(points):
            raise ValueError(
                f"{location} balanced evidence has the wrong density_count"
            )
        total_samples_per_backend = 0
        point_ratios: set[str] = set()
        for point_index, point in enumerate(points):
            point_location = f"{location}.points[{point_index}]"
            if not isinstance(point, dict):
                raise ValueError(f"{point_location} must be an object")
            samples = _positive_integer(
                point, "samples_per_backend", point_location
            )
            total_samples_per_backend += samples
            ratio = _finite_number(
                point.get("active_block_ratio"),
                "active_block_ratio",
                point_location,
            )
            point_ratios.add(str(ratio))

        mirrored_cases = evidence.get(
            "mirrored_case_count_per_density"
        )
        representative_count = evidence.get("representative_count")
        aggregation = curve.get("aggregation")
        if isinstance(mirrored_cases, dict):
            if representative_count is not None or (
                aggregation != "p50_of_matched_context_p50_ns"
            ):
                raise ValueError(
                    f"{location} mixes exact and conservative order evidence"
                )
            if set(mirrored_cases) != point_ratios or any(
                type(count) is not int or count != 1
                for count in mirrored_cases.values()
            ):
                raise ValueError(
                    f"{location} requires exactly one case per mirrored "
                    "order and density"
                )
            expected_samples = 2 * PRODUCTION_SAMPLES
            expected_contexts = 2
        elif type(representative_count) is int and (
            representative_count >= 2
        ):
            if aggregation != (
                "conservative_min_sparse_p50_max_dense_p50_across_"
                "frozen_exact_contexts"
            ):
                raise ValueError(
                    f"{location} has unknown conservative aggregation"
                )
            digests = evidence.get("exact_gate_semantic_digests")
            if (
                not isinstance(digests, list)
                or len(digests) != representative_count
                or len(set(digests)) != representative_count
                or any(
                    not isinstance(digest, str)
                    or GATE_DIGEST_PATTERN.fullmatch(digest) is None
                    for digest in digests
                )
            ):
                raise ValueError(
                    f"{location} conservative representatives are not "
                    "uniquely sealed"
                )
            expected_samples = (
                2 * PRODUCTION_SAMPLES * representative_count
            )
            expected_contexts = 2 * representative_count
        else:
            raise ValueError(
                f"{location} has an unknown balanced evidence shape"
            )

        for point_index, point in enumerate(points):
            assert isinstance(point, dict)
            if (
                point.get("samples_per_backend") != expected_samples
                or point.get("matched_context_count")
                != expected_contexts
            ):
                raise ValueError(
                    f"{location}.points[{point_index}] has inconsistent "
                    "sample/context counts"
                )
        selected_record_count = curve.get("selected_record_count")
        if (
            type(selected_record_count) is not int
            or selected_record_count != 2 * total_samples_per_backend
        ):
            raise ValueError(
                f"{location} selected_record_count is inconsistent with "
                "its per-backend samples"
            )


def load_conversion_records(
    paths: Sequence[Path],
    source_root: Path | None = None,
) -> list[dict[str, Any]]:
    if not paths:
        raise ValueError("at least one --conversion-jsonl is required")
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing conversion JSONL: {path}")
        source_label = portable_source_label(path, source_root)
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                location = f"{path}:{line_number}"
                decoded = _decode_json(line, location)
                if not isinstance(decoded, dict):
                    raise ValueError(
                        f"{location}: conversion record must be an object"
                    )
                decoded["source_file"] = source_label
                decoded["source_line"] = line_number
                records.append(decoded)
    if not records:
        raise ValueError("conversion JSONL contains no records")
    return records


def _validate_conversion_record(
    record: Mapping[str, Any],
    reference_domain: Mapping[str, Any],
    location: str,
) -> tuple[str, float, float]:
    if type(record.get("schema_version")) is not int or (
        record["schema_version"] != CONVERSION_INPUT_SCHEMA_VERSION
    ):
        raise ValueError(
            f"{location}: unsupported conversion schema_version"
        )
    if record.get("record_type") != CONVERSION_RECORD_TYPE or (
        record.get("benchmark") != CONVERSION_BENCHMARK
    ):
        raise ValueError(f"{location}: not a conversion benchmark record")
    if record.get("source_backend") != SPARSE_BACKEND or (
        record.get("destination_backend") != DENSE_BACKEND
    ):
        raise ValueError(
            f"{location}: conversion backend pair must be "
            f"{SPARSE_BACKEND}->{DENSE_BACKEND}"
        )
    if record.get("implementation_variant") != "host_staged_exact":
        raise ValueError(
            f"{location}: conversion is not the exact host-staged variant"
        )
    if record.get("timing_scope") != CONVERSION_TIMING_SCOPE:
        raise ValueError(
            f"{location}: conversion timing_scope excludes required work"
        )
    if record.get("production_protocol") is not True:
        raise ValueError(
            f"{location}: conversion record is not production protocol"
        )
    _require_production_protocol(record, location)

    for field in CONVERSION_MATCH_FIELDS:
        if field in STRING_COMMON_FIELDS:
            _nonempty_string(record, field, location)
        elif field in INTEGER_COMMON_FIELDS:
            if field == "block_bits":
                _nonnegative_integer(record, field, location)
            else:
                _positive_integer(record, field, location)
        elif field in POLICY_FIELDS:
            _boolean(record, field, location)
        if record.get(field) != reference_domain.get(field):
            raise ValueError(
                f"{location}: conversion and gate curves differ in "
                f"common domain field {field}"
            )

    _nonempty_string(record, "custatevec_version", location)
    benchmark_fingerprint = _nonempty_string(
        record, "benchmark_build_fingerprint", location
    )
    if benchmark_fingerprint == "unknown":
        raise ValueError(
            f"{location}: conversion benchmark fingerprint is unknown"
        )
    case_id = _nonempty_string(record, "case_id", location)
    iteration = _nonnegative_integer(record, "iteration", location)
    if iteration >= PRODUCTION_SAMPLES:
        raise ValueError(f"{location}: iteration is outside production range")
    elapsed_ns = _finite_number(
        record.get("elapsed_ns"), "elapsed_ns", location
    )
    if elapsed_ns <= 0.0:
        raise ValueError(f"{location}: elapsed_ns must be positive")

    logical_blocks = _positive_integer(record, "logical_blocks", location)
    active_blocks = _positive_integer(record, "active_blocks", location)
    if active_blocks > logical_blocks:
        raise ValueError(f"{location}: active_blocks exceeds logical_blocks")
    ratio = _finite_number(
        record.get("active_block_ratio"), "active_block_ratio", location
    )
    expected_ratio = active_blocks / logical_blocks
    if (
        not 0.0 < ratio <= 1.0
        or not math.isclose(ratio, expected_ratio, rel_tol=0.0, abs_tol=1e-15)
    ):
        raise ValueError(
            f"{location}: active_block_ratio does not match block counts"
        )
    requested = _finite_number(
        record.get("requested_block_density"),
        "requested_block_density",
        location,
    )
    if not 0.0 < requested <= 1.0:
        raise ValueError(
            f"{location}: requested_block_density is outside (0, 1]"
        )

    if record.get("state_digest_verified") is not True:
        raise ValueError(f"{location}: conversion state was not verified")
    if record.get("state_digest_method") != (
        "fnv1a64-complex128-components-le-v1"
    ):
        raise ValueError(f"{location}: unsupported state digest method")
    digests = [
        _nonempty_string(record, field, location)
        for field in (
            "source_state_digest",
            "sparse_export_state_digest",
            "dense_import_state_digest",
        )
    ]
    if any(STATE_DIGEST_PATTERN.fullmatch(value) is None for value in digests):
        raise ValueError(f"{location}: non-canonical state digest")
    if len(set(digests)) != 1:
        raise ValueError(f"{location}: conversion changed the state digest")

    for field in (
        "host_staging_bytes",
        "sparse_payload_bytes",
        "sparse_index_bytes",
        "sparse_phase_bytes",
        "dense_payload_bytes",
        "estimated_transfer_bytes",
        "sparse_peak_allocated_bytes",
        "dense_peak_allocated_bytes",
    ):
        _positive_integer(record, field, location)
    return case_id, ratio, elapsed_ns


def aggregate_conversion(
    records: Iterable[Mapping[str, Any]],
    reference_domain: Mapping[str, Any],
    *,
    aggregation: str = "p50_of_complete_case_p50_ns",
) -> dict[str, Any]:
    """Validate and aggregate production conversion measurements."""

    if aggregation not in CONVERSION_AGGREGATIONS:
        raise ValueError(f"unsupported conversion aggregation: {aggregation}")

    by_case: dict[str, list[tuple[int, float, Mapping[str, Any]]]] = (
        defaultdict(list)
    )
    ratios: set[float] = set()
    stable_fields = (
        "custatevec_version",
        "benchmark_build_fingerprint",
        "host_staging_bytes",
        "sparse_payload_bytes",
        "sparse_index_bytes",
        "sparse_phase_bytes",
        "dense_payload_bytes",
        "estimated_transfer_bytes",
        "logical_blocks",
        "active_blocks",
        "state_digest_method",
    )
    stable_values: dict[str, Any] = {}
    source_files: set[str] = set()

    for ordinal, record in enumerate(records, 1):
        location = (
            f"{record.get('source_file', '<memory>')}:"
            f"{record.get('source_line', ordinal)}"
        )
        case_id, ratio, elapsed_ns = _validate_conversion_record(
            record, reference_domain, location
        )
        iteration = int(record["iteration"])
        by_case[case_id].append((iteration, elapsed_ns, record))
        ratios.add(ratio)
        source_file = record.get("source_file")
        if isinstance(source_file, str):
            source_files.add(source_file)
        for field in stable_fields:
            value = record.get(field)
            if field in stable_values and stable_values[field] != value:
                raise ValueError(
                    "conversion records do not share one "
                    f"platform/geometry/build field: {field}"
                )
            stable_values[field] = value

    if len(ratios) != 1:
        raise ValueError(
            "conversion portfolio requires one controlled active-block density"
        )

    all_elapsed: list[float] = []
    case_summaries: list[dict[str, Any]] = []
    case_medians: list[float] = []
    for case_id in sorted(by_case):
        observations = sorted(by_case[case_id], key=lambda item: item[0])
        iterations = [item[0] for item in observations]
        if iterations != list(range(PRODUCTION_SAMPLES)):
            raise ValueError(
                f"conversion case {case_id!r} must contain exactly one "
                f"sample for each iteration 0..{PRODUCTION_SAMPLES - 1}"
            )
        values = [item[1] for item in observations]
        case_median = percentile(values, 0.50)
        case_medians.append(case_median)
        all_elapsed.extend(values)
        state_digests = {
            str(item[2]["source_state_digest"]) for item in observations
        }
        seeds = {item[2].get("seed") for item in observations}
        if len(state_digests) != 1 or len(seeds) != 1:
            raise ValueError(
                f"conversion case {case_id!r} changed seed or source state"
            )
        case_summaries.append(
            {
                "case_id": case_id,
                "seed": next(iter(seeds)),
                "source_state_digest": next(iter(state_digests)),
                "p50_ns": case_median,
                "p99_ns": percentile(values, 0.99),
                "p99_9_ns": percentile(values, 0.999),
                "sample_count": len(values),
            }
        )

    p50_ns = percentile(case_medians, 0.50)
    conservative_ns = max(
        float(summary["p99_ns"]) for summary in case_summaries
    )
    if aggregation == "conservative_max_case_p99_ns":
        ratio = next(iter(ratios))
        seeds = {summary["seed"] for summary in case_summaries}
        state_digests = {
            summary["source_state_digest"] for summary in case_summaries
        }
        if (
            not math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1e-15)
            or len(case_summaries) < 2
            or len(seeds) != len(case_summaries)
            or len(state_digests) != len(case_summaries)
        ):
            raise ValueError(
                "conservative conversion requires full density and at "
                "least two cases with distinct seeds and source states"
            )
    selected_ns = (
        conservative_ns
        if aggregation == "conservative_max_case_p99_ns"
        else p50_ns
    )
    return {
        "elapsed_ns": selected_ns,
        "aggregation": aggregation,
        "active_block_ratio": next(iter(ratios)),
        "case_count": len(case_summaries),
        "sample_count": len(all_elapsed),
        "warmup_iterations_per_case": PRODUCTION_WARMUPS,
        "measured_iterations_per_case": PRODUCTION_SAMPLES,
        "percentiles_ns": {
            "p50_of_case_p50": p50_ns,
            "max_case_p99": conservative_ns,
            "raw_sample_p50": percentile(all_elapsed, 0.50),
            "raw_sample_p99": percentile(all_elapsed, 0.99),
            "raw_sample_p99_9": percentile(all_elapsed, 0.999),
        },
        "cases": case_summaries,
        "measurement_timing_scope": CONVERSION_TIMING_SCOPE,
        "source_files": sorted(source_files),
        **stable_values,
    }


def _extract_build_fingerprints(build_flags: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in build_flags.split(";"):
        key, separator, value = token.partition("=")
        if separator and key and value:
            result[key] = value
    return result


def _select_evidence_record(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing schedule evidence: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        decoded = _decode_json(text, str(path))
        candidates = decoded if isinstance(decoded, list) else [decoded]
    except ValueError:
        candidates = [
            _decode_json(line, f"{path}:{line_number}")
            for line_number, line in enumerate(text.splitlines(), 1)
            if line.strip()
        ]
    records = [
        value
        for value in candidates
        if isinstance(value, dict)
        and value.get("record_type") == "plan"
    ]
    if len(records) != 1:
        raise ValueError(
            f"{path}: expected exactly one sparseq-run --plan-only record"
        )
    return records[0]


def _validate_digest_sequence(value: object, location: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{location}: gate digest sequence must be non-empty")
    sequence: list[str] = []
    for index, digest in enumerate(value):
        if not isinstance(digest, str) or (
            GATE_DIGEST_PATTERN.fullmatch(digest) is None
        ):
            raise ValueError(
                f"{location}[{index}]: non-canonical gate semantic digest"
            )
        sequence.append(digest)
    return sequence


def extract_planned_gate_digests(
    evidence: Mapping[str, Any],
    reference_domain: Mapping[str, Any],
    location: str,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Extract the final scheduled-and-layout-transformed gate order."""

    if type(evidence.get("schema_version")) is not int or (
        evidence["schema_version"] != 1
    ):
        raise ValueError(f"{location}: unsupported evidence schema_version")
    if evidence.get("record_type") != "plan":
        raise ValueError(
            f"{location}: schedule evidence must come from --plan-only"
        )
    if evidence.get("status") != "PASS":
        raise ValueError(f"{location}: plan evidence did not PASS")
    for field in evidence:
        if field in PLAN_PROHIBITED_FIELDS or field.endswith("_elapsed_ns"):
            raise ValueError(
                f"{location}: plan evidence contains prohibited dynamic "
                f"field {field}"
            )
    for field, expected in (
        ("backend_constructed", False),
        ("backend_initialized", False),
        ("gates_executed", 0),
        ("state_observations", 0),
        ("calibration_digest", None),
    ):
        if evidence.get(field) != expected:
            raise ValueError(
                f"{location}: plan-only proof field {field} is invalid"
            )

    for field in ("precision", "qubits", "block_bits"):
        if evidence.get(field) != reference_domain.get(field):
            raise ValueError(
                f"{location}: evidence and calibration differ in {field}"
            )
    for field in EVIDENCE_POLICY_FIELDS:
        if evidence.get(field) != reference_domain.get(field):
            raise ValueError(
                f"{location}: evidence and calibration differ in policy "
                f"field {field}"
            )
    trace_reserve = _positive_integer(
        evidence, "gate_trace_reserve", location
    )

    mapped_provenance = {
        "hostname": "hostname",
        "git_sha": "git_sha",
        "version": "version",
        "compiler": "compiler",
        "build_type": "build_type",
        "power_profile": "power_profile",
        "compiled_cuda_architectures": "compiled_cuda_architectures",
        "cuda_runtime_version": "cuda_runtime_version",
        "cuda_driver_version": "cuda_driver_version",
        "gpu_name": "device",
        "gpu_compute_capability": "compute_capability",
    }
    for evidence_field, domain_field in mapped_provenance.items():
        if evidence.get(evidence_field) != reference_domain.get(domain_field):
            raise ValueError(
                f"{location}: evidence and calibration differ in platform "
                f"field {evidence_field}"
            )
    evidence_flags = _nonempty_string(
        evidence, "build_flags", location
    )
    curve_flags = _nonempty_string(
        reference_domain, "build_flags", f"{location}.curve_domain"
    )
    evidence_fingerprints = _extract_build_fingerprints(evidence_flags)
    curve_fingerprints = _extract_build_fingerprints(curve_flags)
    for evidence_name, curve_name in (
        ("cuda_fingerprint", "fingerprint"),
        ("cuquantum_fingerprint", "cuquantum_fingerprint"),
    ):
        if (
            not evidence_fingerprints.get(evidence_name)
            or evidence_fingerprints[evidence_name]
            != curve_fingerprints.get(curve_name)
        ):
            raise ValueError(
                f"{location}: evidence and calibration build fingerprints "
                "do not match"
            )

    direct: list[str] | None = None
    if "planned_gate_semantic_digests" in evidence:
        direct = _validate_digest_sequence(
            evidence["planned_gate_semantic_digests"],
            f"{location}.planned_gate_semantic_digests",
        )

    traces_value = evidence.get("planned_gates")
    traced: list[str] | None = None
    traced_cost_classes: list[str] | None = None
    if traces_value is not None:
        if not isinstance(traces_value, list) or not traces_value:
            raise ValueError(f"{location}: planned_gates must be non-empty")
        indexed: list[tuple[int, str, str]] = []
        qubits = int(reference_domain["qubits"])
        block_bits = int(reference_domain["block_bits"])
        for trace_index, trace in enumerate(traces_value):
            trace_location = f"{location}.planned_gates[{trace_index}]"
            if not isinstance(trace, dict):
                raise ValueError(f"{trace_location}: trace must be an object")
            index = _nonnegative_integer(trace, "gate_index", trace_location)
            digest = _nonempty_string(
                trace, "gate_semantic_digest", trace_location
            )
            if GATE_DIGEST_PATTERN.fullmatch(digest) is None:
                raise ValueError(
                    f"{trace_location}: non-canonical gate digest"
                )
            target_signature = _nonempty_string(
                trace, "target_signature", trace_location
            )
            target_tokens = target_signature.split(",")
            targets = _target_qubits(
                target_signature,
                qubits,
                len(target_tokens),
                trace_location,
            )
            control_signature = _nonempty_string(
                trace, "control_signature", trace_location
            )
            control_count = (
                0
                if control_signature == "none"
                else len(control_signature.split(","))
            )
            controls = _control_qubits(
                control_signature,
                qubits,
                control_count,
                targets,
                trace_location,
            )
            algebra_class = _nonempty_string(
                trace, "algebra_class", trace_location
            )
            key = cost_class_key(
                block_bits, algebra_class, targets, controls
            )
            indexed.append((index, digest, key))
        indexed.sort()
        if [index for index, _, _ in indexed] != list(
            range(len(indexed))
        ):
            raise ValueError(
                f"{location}: gate trace indices are not contiguous"
            )
        traced = [digest for _, digest, _ in indexed]
        traced_cost_classes = [key for _, _, key in indexed]
        if len(traced) != trace_reserve:
            raise ValueError(
                f"{location}: incomplete post-schedule gate trace horizon"
            )

    if direct is not None and traced is not None and direct != traced:
        raise ValueError(
            f"{location}: direct and traced planned gate orders differ"
        )
    sequence = direct if direct is not None else traced
    if sequence is None:
        raise ValueError(
            f"{location}: no post-schedule gate semantic digest order"
        )
    if len(sequence) != trace_reserve:
        raise ValueError(
            f"{location}: planned horizon differs from gate_trace_reserve"
        )
    if traced_cost_classes is None:
        raise ValueError(
            f"{location}: schema-v2 sealing requires full planned_gates "
            "to derive cost classes"
        )
    direct_cost_classes = evidence.get("planned_gate_cost_class_keys")
    if (
        not isinstance(direct_cost_classes, list)
        or direct_cost_classes != traced_cost_classes
    ):
        raise ValueError(
            f"{location}: planned cost-class horizon is missing or changed"
        )

    execution_digest = _nonempty_string(
        evidence, "execution_circuit_semantic_digest", location
    )
    schedule_metadata = {
        "record_type": evidence["record_type"],
        "backend": evidence.get("backend"),
        "status": evidence.get("status"),
        "execution_circuit_semantic_digest": execution_digest,
        "execution_circuit_digest": evidence.get("execution_circuit_digest"),
        "scheduled_logical_circuit_digest": evidence.get(
            "scheduled_logical_circuit_digest"
        ),
        "gate_schedule": evidence.get("gate_schedule"),
        "wire_layout": evidence.get("wire_layout"),
        "wire_layout_digest": evidence.get("wire_layout_digest"),
        "platform_digest": evidence.get("platform_digest"),
        "gate_count": len(sequence),
    }
    return sequence, traced_cost_classes, schedule_metadata


def build_portfolio(
    curves: Sequence[dict[str, Any]],
    reference_domain: Mapping[str, Any],
    conversion: Mapping[str, Any],
    planned_gate_digests: Sequence[str],
    planned_gate_cost_class_keys: Sequence[str],
    schedule_metadata: Mapping[str, Any],
    *,
    curve_sha256: Mapping[str, str],
    conversion_sha256: Mapping[str, str],
    schedule_sha256: Mapping[str, str],
) -> dict[str, Any]:
    if len(planned_gate_digests) != len(
        planned_gate_cost_class_keys
    ):
        raise ValueError(
            "planned semantic and cost-class horizons differ in length"
        )
    curve_cost_classes = {
        str(curve["cost_class_key"]) for curve in curves
    }
    planned_set = set(planned_gate_cost_class_keys)
    missing = planned_set.difference(curve_cost_classes)
    unused = curve_cost_classes.difference(planned_set)
    if missing:
        raise ValueError(
            "planned horizon contains uncalibrated cost classes: "
            + ", ".join(sorted(missing))
        )
    if unused:
        raise ValueError(
            "portfolio contains cost classes unused by the bound horizon: "
            + ", ".join(sorted(unused))
        )

    conversion_evidence = copy.deepcopy(dict(conversion))
    conversion_digest_payload = {
        "source_sha256": dict(sorted(conversion_sha256.items())),
        "aggregation": conversion_evidence,
    }
    artifact_digest = "sha256:" + _canonical_sha256(
        conversion_digest_payload
    )
    conversion_evidence["artifact_digest"] = artifact_digest
    # The C++ runtime intentionally uses one domain type for curves and
    # conversion.  Preserve the independently reported conversion timing
    # scope above, while binding the executable conversion scalar to the exact
    # same runtime-validated geometry/policy/provenance domain as its curves.
    conversion_evidence["domain"] = copy.deepcopy(dict(reference_domain))

    return {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "kind": PORTFOLIO_KIND,
        "sparse_backend": SPARSE_BACKEND,
        "dense_backend": DENSE_BACKEND,
        "curves": list(curves),
        "conversion": conversion_evidence,
        "planned_gate_semantic_digests": list(planned_gate_digests),
        "planned_gate_cost_class_keys": list(
            planned_gate_cost_class_keys
        ),
        "schedule_evidence": dict(schedule_metadata),
        "input_sha256": {
            "curve_files": dict(sorted(curve_sha256.items())),
            "conversion_jsonl_files": dict(
                sorted(conversion_sha256.items())
            ),
            "schedule_evidence_file": dict(
                sorted(schedule_sha256.items())
            ),
        },
    }


def _hash_inputs(
    paths: Sequence[Path], source_root: Path | None
) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in paths:
        label = portable_source_label(path, source_root)
        if label in result:
            raise ValueError(f"duplicate input label: {label}")
        result[label] = sha256_file(path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an atomic multi-signature sparse CUDA-to-cuStateVec "
            "auto-calibration portfolio from measured evidence."
        )
    )
    parser.add_argument(
        "--curve",
        action="append",
        required=True,
        type=Path,
        help="schema-v3 gate calibration; repeat for every signature",
    )
    parser.add_argument(
        "--conversion-jsonl",
        action="append",
        required=True,
        type=Path,
        help="production conversion benchmark JSONL; may be repeated",
    )
    parser.add_argument(
        "--schedule-evidence",
        required=True,
        type=Path,
        help="one sparseq-run plan/evidence JSON or JSONL record",
    )
    parser.add_argument(
        "--conversion-aggregation",
        choices=sorted(CONVERSION_AGGREGATIONS),
        default="p50_of_complete_case_p50_ns",
        help=(
            "conversion scalar policy; conservative_max_case_p99_ns "
            "delays one-way switching"
        ),
    )
    parser.add_argument(
        "--require-balanced-calibration",
        action="store_true",
        help="require sealed mirrored-backend and density-order evidence",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--source-root",
        type=Path,
        help="store portable relative input labels and reject outsiders",
    )
    parser.add_argument(
        "--platform-profile",
        type=Path,
        help="bind plan evidence to this exact platform profile",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_root is not None and not args.source_root.is_dir():
        raise NotADirectoryError(f"invalid --source-root: {args.source_root}")

    curves, reference_domain = load_curves(args.curve)
    if args.require_balanced_calibration:
        validate_balanced_curve_evidence(curves)
    conversion_records = load_conversion_records(
        args.conversion_jsonl, source_root=args.source_root
    )
    conversion = aggregate_conversion(
        conversion_records,
        reference_domain,
        aggregation=args.conversion_aggregation,
    )
    evidence = _select_evidence_record(args.schedule_evidence)
    if args.platform_profile is not None:
        if not args.platform_profile.is_file():
            raise FileNotFoundError(
                f"missing platform profile: {args.platform_profile}"
            )
        expected_platform_digest = fnv1a64_file(args.platform_profile)
        if evidence.get("platform_digest") != expected_platform_digest:
            raise ValueError(
                "schedule plan platform digest differs from "
                "--platform-profile"
            )
    (
        planned_gate_digests,
        planned_gate_cost_class_keys,
        schedule_metadata,
    ) = extract_planned_gate_digests(
        evidence, reference_domain, str(args.schedule_evidence)
    )
    if args.platform_profile is not None:
        schedule_metadata["platform_profile_sha256"] = sha256_file(
            args.platform_profile
        )

    curve_hashes = _hash_inputs(args.curve, args.source_root)
    conversion_hashes = _hash_inputs(
        args.conversion_jsonl, args.source_root
    )
    schedule_hashes = _hash_inputs(
        [args.schedule_evidence], args.source_root
    )
    result = build_portfolio(
        curves,
        reference_domain,
        conversion,
        planned_gate_digests,
        planned_gate_cost_class_keys,
        schedule_metadata,
        curve_sha256=curve_hashes,
        conversion_sha256=conversion_hashes,
        schedule_sha256=schedule_hashes,
    )
    result["processor_sha256"] = {
        "scripts/build_auto_portfolio.py": sha256_file(
            Path(__file__).resolve()
        ),
        "scripts/calibrate_auto.py": sha256_file(
            Path(__file__).with_name("calibrate_auto.py").resolve()
        ),
        "scripts/summarize_results.py": sha256_file(
            Path(__file__).with_name("summarize_results.py").resolve()
        ),
    }
    atomic_write_json(args.output, result)
    print(
        f"sealed {len(curves)} gate curves and "
        f"{conversion['sample_count']} measured conversions over "
        f"{len(planned_gate_digests)} planned gates: {args.output}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"build_auto_portfolio.py: {error}", file=__import__("sys").stderr)
        raise SystemExit(1)
