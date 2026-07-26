#!/usr/bin/env python3
"""Audit persistent zero-estimator sequences from paired sparseq-run JSONL.

Each input record is one complete circuit execution.  Records are paired by
the circuit digest, seed, and an explicit ablation-invariant configuration.
The zero-estimator shadow flag is the only permitted pairing difference.

Example:
    python3 scripts/summarize_zero_estimator_sequences.py \
        data/raw/jetson/estimator-off.jsonl \
        data/raw/jetson/estimator-on.jsonl \
        --output data/processed/jetson/estimator-sequences.json

The output is an exploratory estimator-quality artifact.  It reports direct
host-side estimator instrumentation and never interprets paired wall-clock
differences as a speedup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


DEFAULT_DENSITY_EDGES = (0.0, 0.01, 0.10, 0.25, 0.50, 0.75, 1.0)
DEFAULT_MATURITY_EDGES = (0.0, 0.25, 0.50, 0.75, 1.0)
SHA256_PREFIXED_LENGTH = len("sha256:") + 64

# These fields define the execution and measurement configuration which must
# be identical on both sides of the estimator ablation.  Result fields,
# timestamps, hostnames, and zero_estimator_shadow are deliberately excluded.
PAIRING_FIELDS = (
    "circuit_digest",
    "seed",
    "benchmark",
    "backend",
    "precision",
    "qubits",
    "block_bits",
    "requested_depth",
    "requested_active_qubits",
    "requested_epochs",
    "gate_trace_reserve",
    "trace_orbit_activity",
    "trace_nonzero_amplitudes",
    "certified_support_fast_path",
    "internal_all_active_direct_commit",
    "external_all_active_direct_commit",
    "external_diagonal_support_fast_path",
    "deferred_monomial_epoch",
    "affine_phase_compiler",
    "block_phase_frame",
    "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path",
    "max_deferred_monomial_actions",
    "platform",
    "platform_digest",
    "calibration_digest",
    "git_sha",
    "version",
    "build_flags",
    "backend_timed_region_scope",
    "numerical_contract",
    "relative_l2_tolerance",
    "norm_drift_tolerance",
    "final_state_verification_requested",
    "verification_requested",
    "verification_backend",
)

# These are deterministic support-trajectory fields.  A cost-only shadow
# estimator is not permitted to alter any of them.
TRACE_INVARIANCE_FIELDS = (
    "gate_index",
    "gate_name",
    "candidate_orbits",
    "candidate_blocks",
    "eligible_orbits",
    "skipped_zero_orbits",
    "input_active_blocks",
    "support_proof",
    "data_motion",
    "active_blocks",
    "active_block_ratio",
    "zero_block_ratio",
    "block_ratio_scope",
    "nonzero_amplitudes",
)

_PREDICTED_RATIO_FIELD = "predicted_candidate_zero_block_ratio"
_OBSERVED_RATIO_FIELD = "observed_candidate_zero_block_ratio"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_number(value: object, *, location: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{location}: expected a finite number",
    )
    converted = float(value)
    _require(math.isfinite(converted), f"{location}: expected a finite number")
    return converted


def _nonnegative_integer(value: object, *, location: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{location}: expected a non-negative integer",
    )
    return value


def _digest(record: dict[str, Any], field: str, *, location: str) -> str:
    value = record.get(field)
    _require(
        isinstance(value, str)
        and len(value) == SHA256_PREFIXED_LENGTH
        and value.startswith("sha256:")
        and all(character in "0123456789abcdef" for character in value[7:]),
        f"{location}: {field} must be a lowercase prefixed SHA-256 digest",
    )
    return value


def _ratio_field(
    trace: dict[str, Any],
    field: str,
    *,
    required: bool,
    location: str,
) -> float | None:
    value = trace.get(field)
    if value is None:
        _require(not required, f"{location}: missing {field}")
        return None
    converted = _finite_number(value, location=f"{location}.{field}")
    _require(
        0.0 <= converted <= 1.0,
        f"{location}.{field}: ratio must be in [0, 1]",
    )
    return converted


def _validate_edges(edges: Sequence[float], *, name: str) -> tuple[float, ...]:
    converted = tuple(float(edge) for edge in edges)
    _require(len(converted) >= 2, f"{name}: at least two edges are required")
    _require(
        converted[0] == 0.0 and converted[-1] == 1.0,
        f"{name}: edges must start at 0 and end at 1",
    )
    _require(
        all(math.isfinite(edge) for edge in converted),
        f"{name}: edges must be finite",
    )
    _require(
        all(left < right for left, right in zip(converted, converted[1:])),
        f"{name}: edges must be strictly increasing",
    )
    return converted


def _parse_edges(value: str) -> tuple[float, ...]:
    try:
        edges = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("bin edges must be numbers") from error
    try:
        return _validate_edges(edges, name="bin edges")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def _bin_index(value: float, edges: Sequence[float]) -> int:
    _require(0.0 <= value <= 1.0, "bin value must be in [0, 1]")
    if value == edges[-1]:
        return len(edges) - 2
    for index, (lower, upper) in enumerate(zip(edges, edges[1:])):
        if lower <= value < upper:
            return index
    raise ValueError(f"value {value} does not fall within configured bins")


def _bin_descriptor(index: int, edges: Sequence[float]) -> dict[str, Any]:
    return {
        "lower_inclusive": edges[index],
        "upper": edges[index + 1],
        "upper_inclusive": index == len(edges) - 2,
    }


def _canonical_configuration(record: dict[str, Any], location: str) -> dict[str, Any]:
    missing = [field for field in PAIRING_FIELDS if field not in record]
    _require(
        not missing,
        f"{location}: missing pairing configuration fields: {missing}",
    )
    return {field: record[field] for field in PAIRING_FIELDS}


def _configuration_key(configuration: dict[str, Any]) -> str:
    encoded = json.dumps(
        configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_record(record: object, *, location: str) -> dict[str, Any]:
    """Validate one complete sparseq-run record without mutating it."""

    _require(isinstance(record, dict), f"{location}: JSONL record must be an object")
    validated = dict(record)
    _require(
        type(validated.get("schema_version")) is int
        and validated["schema_version"] == 1,
        f"{location}: unsupported schema_version",
    )
    _require(
        validated.get("record_type") == "run",
        f"{location}: expected sparseq-run record_type 'run'",
    )
    _require(validated.get("status") == "PASS", f"{location}: run did not pass")
    _require(
        type(validated.get("zero_estimator_shadow")) is bool,
        f"{location}: zero_estimator_shadow must be a boolean",
    )
    _canonical_configuration(validated, location)

    qubits = _nonnegative_integer(
        validated.get("qubits"), location=f"{location}.qubits"
    )
    block_bits = _nonnegative_integer(
        validated.get("block_bits"), location=f"{location}.block_bits"
    )
    _require(
        0 < block_bits <= qubits,
        f"{location}: block_bits must be in [1, qubits]",
    )
    _require(
        validated.get("final_state_evidence_requested") is True
        and validated.get("final_state_evidence_scope")
        == "post_timer_backend_export_and_host_digest",
        f"{location}: paired runs require post-timer final-state evidence",
    )
    _require(
        validated.get("final_state_finite") is True,
        f"{location}: final state is not finite",
    )
    for field in (
        "circuit_semantic_digest",
        "final_state_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
    ):
        _digest(validated, field, location=location)

    traces = validated.get("gate_traces")
    _require(isinstance(traces, list), f"{location}: gate_traces must be an array")
    gates_applied = _nonnegative_integer(
        validated.get("gates_applied"), location=f"{location}.gates_applied"
    )
    _require(
        len(traces) == gates_applied,
        f"{location}: gate trace count does not match gates_applied",
    )
    for index, trace in enumerate(traces):
        trace_location = f"{location}.gate_traces[{index}]"
        _require(isinstance(trace, dict), f"{trace_location}: trace must be an object")
        _require(
            trace.get("gate_index") == index,
            f"{trace_location}: gate_index is not contiguous",
        )
        for field in TRACE_INVARIANCE_FIELDS:
            _require(field in trace, f"{trace_location}: missing {field}")
        logical_blocks = 1 << (qubits - block_bits)
        active_blocks = _nonnegative_integer(
            trace.get("active_blocks"),
            location=f"{trace_location}.active_blocks",
        )
        _require(
            active_blocks <= logical_blocks,
            f"{trace_location}: active blocks exceed state geometry",
        )
        expected_active_ratio = active_blocks / logical_blocks
        active_ratio = _finite_number(
            trace.get("active_block_ratio"),
            location=f"{trace_location}.active_block_ratio",
        )
        zero_ratio = _finite_number(
            trace.get("zero_block_ratio"),
            location=f"{trace_location}.zero_block_ratio",
        )
        _require(
            math.isclose(
                active_ratio,
                expected_active_ratio,
                rel_tol=1.0e-15,
                abs_tol=1.0e-15,
            )
            and math.isclose(
                zero_ratio,
                1.0 - expected_active_ratio,
                rel_tol=1.0e-15,
                abs_tol=1.0e-15,
            )
            and trace.get("block_ratio_scope")
            == "all_logical_blocks_in_representation",
            f"{trace_location}: global block-density evidence is inconsistent",
        )

    return validated


def iter_records(paths: Iterable[Path]) -> Iterable[dict[str, Any]]:
    """Yield validated records while retaining portable source locations."""

    for path in paths:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                location = f"{path.as_posix()}:{line_number}"
                try:
                    decoded = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{location}: {error}") from error
                record = validate_record(decoded, location=location)
                record["_source_file"] = path.as_posix()
                record["_source_line"] = line_number
                yield record


def _trace_metrics(
    record: dict[str, Any], *, pair_id: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    location = (
        f"{record.get('_source_file', '<memory>')}:"
        f"{record.get('_source_line', '?')}"
    )
    logical_blocks = 1 << (int(record["qubits"]) - int(record["block_bits"]))
    samples: list[dict[str, Any]] = []
    expected_observations = 0
    total_overhead_ns = 0.0
    prediction_overhead_ns = 0.0
    prediction_count = 0
    observation_count = 0

    for index, untyped_trace in enumerate(record["gate_traces"]):
        trace = dict(untyped_trace)
        trace_location = f"{location}.gate_traces[{index}]"
        prediction_valid = trace.get("zero_estimator_prediction_valid")
        observation_valid = trace.get("zero_estimator_observation_valid")
        _require(
            type(prediction_valid) is bool and type(observation_valid) is bool,
            f"{trace_location}: estimator validity fields must be booleans",
        )
        _require(
            not observation_valid or prediction_valid,
            f"{trace_location}: observation exists without a prediction",
        )
        overhead_ns = _finite_number(
            trace.get("zero_estimator_elapsed_ns"),
            location=f"{trace_location}.zero_estimator_elapsed_ns",
        )
        _require(overhead_ns >= 0.0, f"{trace_location}: negative estimator time")
        total_overhead_ns += overhead_ns

        observations = _nonnegative_integer(
            trace.get("zero_estimator_observations"),
            location=f"{trace_location}.zero_estimator_observations",
        )
        if prediction_valid:
            _require(
                trace.get("estimator_authority") == "cost_only",
                f"{trace_location}: estimator prediction gained semantic authority",
            )
            _require(
                observations == expected_observations,
                f"{trace_location}: persistent observation counter is discontinuous",
            )
            predicted = _ratio_field(
                trace,
                _PREDICTED_RATIO_FIELD,
                required=True,
                location=trace_location,
            )
            observed = _ratio_field(
                trace,
                _OBSERVED_RATIO_FIELD,
                required=observation_valid,
                location=trace_location,
            )
            maturity = _finite_number(
                trace.get("estimator_model_maturity"),
                location=f"{trace_location}.estimator_model_maturity",
            )
            _require(
                0.0 <= maturity <= 1.0,
                f"{trace_location}: model maturity must be in [0, 1]",
            )
            input_active = _nonnegative_integer(
                trace.get("input_active_blocks"),
                location=f"{trace_location}.input_active_blocks",
            )
            _require(
                input_active <= logical_blocks,
                f"{trace_location}: input active blocks exceed state geometry",
            )
            prediction_count += 1
            prediction_overhead_ns += overhead_ns
            sample = {
                "pair_id": pair_id,
                "gate_index": index,
                "input_global_block_density": input_active / logical_blocks,
                "model_maturity": maturity,
                "observations_before_prediction": observations,
                "predicted_candidate_zero_block_ratio": predicted,
                "observed_candidate_zero_block_ratio": observed,
                "zero_estimator_elapsed_ns": overhead_ns,
            }
            samples.append(sample)
            if observation_valid:
                candidate_blocks = _nonnegative_integer(
                    trace.get("candidate_blocks"),
                    location=f"{trace_location}.candidate_blocks",
                )
                active_blocks = _nonnegative_integer(
                    trace.get("active_blocks"),
                    location=f"{trace_location}.active_blocks",
                )
                _require(
                    trace.get("support_proof")
                    == "post_gate_exact_reduction"
                    and candidate_blocks > 0
                    and active_blocks <= candidate_blocks,
                    f"{trace_location}: observation lacks an exact "
                    "candidate-set reduction",
                )
                expected_observed = (
                    candidate_blocks - active_blocks
                ) / candidate_blocks
                _require(
                    math.isclose(
                        float(observed),
                        expected_observed,
                        rel_tol=1.0e-15,
                        abs_tol=1.0e-15,
                    ),
                    f"{trace_location}: observed candidate-zero ratio "
                    "disagrees with exact candidate counts",
                )
                observation_count += 1
                expected_observations += 1
        else:
            _require(
                not observation_valid,
                f"{trace_location}: invalid prediction has an observation",
            )
            predicted = _ratio_field(
                trace,
                _PREDICTED_RATIO_FIELD,
                required=False,
                location=trace_location,
            )
            observed = _ratio_field(
                trace,
                _OBSERVED_RATIO_FIELD,
                required=False,
                location=trace_location,
            )
            _require(
                predicted is None
                and observed is None
                and trace.get("estimator_authority") == "disabled"
                and trace.get("estimator_model_maturity") is None,
                f"{trace_location}: invalid prediction exposes estimator values",
            )

    root_predictions = _nonnegative_integer(
        record.get("zero_estimator_predictions"),
        location=f"{location}.zero_estimator_predictions",
    )
    root_observations = _nonnegative_integer(
        record.get("zero_estimator_observations"),
        location=f"{location}.zero_estimator_observations",
    )
    root_overhead = _finite_number(
        record.get("zero_estimator_total_elapsed_ns"),
        location=f"{location}.zero_estimator_total_elapsed_ns",
    )
    _require(
        root_predictions == prediction_count
        and root_observations == observation_count,
        f"{location}: root estimator counters disagree with gate traces",
    )
    _require(
        math.isclose(root_overhead, total_overhead_ns, rel_tol=1.0e-12, abs_tol=1.0e-6),
        f"{location}: root estimator time disagrees with gate traces",
    )
    expected_scope = (
        "online_prequential_prediction_before_exact_observation"
        if prediction_count
        else "enabled_but_no_supported_predictions"
    )
    _require(
        record.get("zero_estimator_evaluation_scope") == expected_scope,
        f"{location}: estimator evaluation scope is inconsistent",
    )
    observed_samples = [
        sample
        for sample in samples
        if sample["observed_candidate_zero_block_ratio"] is not None
    ]
    errors = [
        float(sample["predicted_candidate_zero_block_ratio"])
        - float(sample["observed_candidate_zero_block_ratio"])
        for sample in observed_samples
    ]
    expected_mae = (
        statistics.fmean(abs(error) for error in errors) if errors else None
    )
    expected_rmse = (
        math.sqrt(statistics.fmean(error * error for error in errors))
        if errors
        else None
    )
    for field, expected in (
        ("zero_estimator_prequential_mae", expected_mae),
        ("zero_estimator_prequential_rmse", expected_rmse),
    ):
        root_value = record.get(field)
        if expected is None:
            _require(
                root_value is None,
                f"{location}: {field} exists without exact observations",
            )
        else:
            converted = _finite_number(
                root_value, location=f"{location}.{field}"
            )
            _require(
                math.isclose(
                    converted, expected, rel_tol=1.0e-12, abs_tol=1.0e-15
                ),
                f"{location}: {field} disagrees with gate traces",
            )
    return samples, {
        "gate_count": len(record["gate_traces"]),
        "prediction_count": prediction_count,
        "observation_count": observation_count,
        "total_ns": total_overhead_ns,
        "prediction_gate_ns": prediction_overhead_ns,
        "nonprediction_gate_ns": total_overhead_ns - prediction_overhead_ns,
    }


def _validate_disabled_record(record: dict[str, Any]) -> None:
    location = (
        f"{record.get('_source_file', '<memory>')}:"
        f"{record.get('_source_line', '?')}"
    )
    _require(
        record.get("zero_estimator_evaluation_scope") == "disabled",
        f"{location}: estimator-off record does not have disabled scope",
    )
    _require(
        record.get("zero_estimator_predictions") == 0
        and record.get("zero_estimator_observations") == 0,
        f"{location}: estimator-off record contains estimator samples",
    )
    root_overhead = _finite_number(
        record.get("zero_estimator_total_elapsed_ns"),
        location=f"{location}.zero_estimator_total_elapsed_ns",
    )
    _require(root_overhead == 0.0, f"{location}: estimator-off overhead is nonzero")
    for index, trace in enumerate(record["gate_traces"]):
        trace_location = f"{location}.gate_traces[{index}]"
        _require(
            trace.get("zero_estimator_prediction_valid") is False
            and trace.get("zero_estimator_observation_valid") is False
            and trace.get("estimator_authority") == "disabled"
            and trace.get("predicted_candidate_zero_block_ratio") is None
            and trace.get("observed_candidate_zero_block_ratio") is None
            and trace.get("estimator_model_maturity") is None
            and trace.get("zero_estimator_observations") == 0
            and trace.get("zero_estimator_elapsed_ns") == 0.0,
            f"{trace_location}: estimator-off trace contains estimator activity",
        )


def _validate_semantic_invariance(
    disabled: dict[str, Any],
    enabled: dict[str, Any],
    *,
    pair_id: str,
) -> dict[str, Any]:
    for field in (
        "circuit_semantic_digest",
        "final_state_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
        "exact_support_amplitudes",
        "final_state_amplitudes",
    ):
        _require(
            disabled.get(field) == enabled.get(field),
            f"pair {pair_id}: estimator on/off mismatch in {field}",
        )
    _require(
        len(disabled["gate_traces"]) == len(enabled["gate_traces"]),
        f"pair {pair_id}: estimator on/off gate counts differ",
    )
    for index, (off_trace, on_trace) in enumerate(
        zip(disabled["gate_traces"], enabled["gate_traces"])
    ):
        for field in TRACE_INVARIANCE_FIELDS:
            _require(
                off_trace.get(field) == on_trace.get(field),
                f"pair {pair_id} gate {index}: support trajectory mismatch in {field}",
            )
    return {
        "circuit_semantic_digest_match": True,
        "final_state_digest_match": True,
        "final_state_semantic_digest_match": True,
        "exact_support_digest_match": True,
        "gate_support_trajectory_match": True,
        "all_pairs_semantically_invariant": True,
    }


def _error_metrics(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    observed_samples = [
        sample
        for sample in samples
        if sample["observed_candidate_zero_block_ratio"] is not None
    ]
    errors = [
        float(sample["predicted_candidate_zero_block_ratio"])
        - float(sample["observed_candidate_zero_block_ratio"])
        for sample in observed_samples
    ]
    overhead = [
        float(sample["zero_estimator_elapsed_ns"]) for sample in samples
    ]
    observations_before = [
        int(sample["observations_before_prediction"]) for sample in samples
    ]
    maturities = [float(sample["model_maturity"]) for sample in samples]
    return {
        "prediction_count": len(samples),
        "observation_count": len(observed_samples),
        "prequential_candidate_zero_mae": (
            statistics.fmean(abs(error) for error in errors) if errors else None
        ),
        "prequential_candidate_zero_rmse": (
            math.sqrt(statistics.fmean(error * error for error in errors))
            if errors
            else None
        ),
        "mean_predicted_candidate_zero_block_ratio": (
            statistics.fmean(
                float(sample["predicted_candidate_zero_block_ratio"])
                for sample in samples
            )
            if samples
            else None
        ),
        "mean_observed_candidate_zero_block_ratio": (
            statistics.fmean(
                float(sample["observed_candidate_zero_block_ratio"])
                for sample in observed_samples
            )
            if observed_samples
            else None
        ),
        "prediction_gate_estimator_host_overhead_ns": sum(overhead),
        "mean_estimator_host_overhead_ns_per_prediction": (
            statistics.fmean(overhead) if overhead else None
        ),
        "model_maturity_min": min(maturities) if maturities else None,
        "model_maturity_mean": (
            statistics.fmean(maturities) if maturities else None
        ),
        "model_maturity_max": max(maturities) if maturities else None,
        "observations_before_prediction_min": (
            min(observations_before) if observations_before else None
        ),
        "observations_before_prediction_max": (
            max(observations_before) if observations_before else None
        ),
    }


def _one_dimensional_strata(
    samples: Sequence[dict[str, Any]],
    *,
    value_field: str,
    edges: Sequence[float],
) -> list[dict[str, Any]]:
    buckets: list[list[dict[str, Any]]] = [
        [] for _ in range(len(edges) - 1)
    ]
    for sample in samples:
        buckets[_bin_index(float(sample[value_field]), edges)].append(sample)
    result: list[dict[str, Any]] = []
    for index, bucket in enumerate(buckets):
        result.append({**_bin_descriptor(index, edges), **_error_metrics(bucket)})
    return result


def _joint_strata(
    samples: Sequence[dict[str, Any]],
    *,
    density_edges: Sequence[float],
    maturity_edges: Sequence[float],
) -> list[dict[str, Any]]:
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        density_index = _bin_index(
            float(sample["input_global_block_density"]), density_edges
        )
        maturity_index = _bin_index(
            float(sample["model_maturity"]), maturity_edges
        )
        buckets[(density_index, maturity_index)].append(sample)

    result: list[dict[str, Any]] = []
    for density_index in range(len(density_edges) - 1):
        for maturity_index in range(len(maturity_edges) - 1):
            result.append(
                {
                    "density_bin": _bin_descriptor(
                        density_index, density_edges
                    ),
                    "maturity_bin": _bin_descriptor(
                        maturity_index, maturity_edges
                    ),
                    **_error_metrics(
                        buckets.get((density_index, maturity_index), [])
                    ),
                }
            )
    return result


def summarize_records(
    records: Iterable[dict[str, Any]],
    *,
    density_edges: Sequence[float] = DEFAULT_DENSITY_EDGES,
    maturity_edges: Sequence[float] = DEFAULT_MATURITY_EDGES,
) -> dict[str, Any]:
    """Pair estimator ablations and compute prequential sequence metrics."""

    checked_density_edges = _validate_edges(
        density_edges, name="density bins"
    )
    checked_maturity_edges = _validate_edges(
        maturity_edges, name="maturity bins"
    )
    grouped: dict[str, dict[bool, dict[str, Any]]] = defaultdict(dict)
    configurations: dict[str, dict[str, Any]] = {}
    source_files: set[str] = set()

    for index, raw_record in enumerate(records, 1):
        location = (
            f"{raw_record.get('_source_file', '<memory>')}:"
            f"{raw_record.get('_source_line', index)}"
            if isinstance(raw_record, dict)
            else f"<memory>:{index}"
        )
        record = validate_record(raw_record, location=location)
        configuration = _canonical_configuration(record, location)
        key = _configuration_key(configuration)
        enabled = bool(record["zero_estimator_shadow"])
        _require(
            enabled not in grouped[key],
            f"{location}: duplicate estimator-{'on' if enabled else 'off'} "
            f"record for pairing key {key}",
        )
        grouped[key][enabled] = record
        configurations[key] = configuration
        source_file = record.get("_source_file")
        if isinstance(source_file, str):
            source_files.add(source_file)

    _require(grouped, "no sparseq-run records were provided")
    incomplete = [
        key for key, variants in grouped.items() if set(variants) != {False, True}
    ]
    _require(
        not incomplete,
        "unpaired estimator records for pairing keys: " + ", ".join(incomplete),
    )

    all_samples: list[dict[str, Any]] = []
    pair_summaries: list[dict[str, Any]] = []
    total_gate_count = 0
    total_host_overhead_ns = 0.0
    total_prediction_gate_ns = 0.0
    total_nonprediction_gate_ns = 0.0

    for key in sorted(grouped):
        disabled = grouped[key][False]
        enabled = grouped[key][True]
        _validate_disabled_record(disabled)
        semantic_invariance = _validate_semantic_invariance(
            disabled, enabled, pair_id=key
        )
        samples, overhead = _trace_metrics(enabled, pair_id=key)
        all_samples.extend(samples)
        total_gate_count += int(overhead["gate_count"])
        total_host_overhead_ns += float(overhead["total_ns"])
        total_prediction_gate_ns += float(overhead["prediction_gate_ns"])
        total_nonprediction_gate_ns += float(overhead["nonprediction_gate_ns"])
        pair_summaries.append(
            {
                "pair_id": key,
                "configuration": configurations[key],
                "semantic_invariance": semantic_invariance,
                "metrics": _error_metrics(samples),
                "estimator_host_overhead": overhead,
            }
        )

    aggregate = _error_metrics(all_samples)
    prediction_count = int(aggregate["prediction_count"])
    _require(
        int(aggregate["observation_count"]) > 0,
        "estimator study contains no exact candidate-set observations",
    )
    return {
        "schema_version": 1,
        "record_type": "zero_estimator_persistent_sequence_summary",
        "qualification": "exploratory_only",
        "performance_claim_eligible": False,
        "evaluation_scope": (
            "paired persistent-circuit runs; prediction precedes the exact "
            "candidate-set observation; estimator has cost_only authority"
        ),
        "density_basis": (
            "pre-gate global block density = input_active_blocks / "
            "2^(qubits-block_bits); candidate-zero ratios use only the "
            "materialized candidate set"
        ),
        "overhead_scope": (
            "direct host-side estimator classification, prediction, and "
            "online update instrumentation; excluded from backend/CUDA-event "
            "timed regions; no paired elapsed delta is interpreted as speedup"
        ),
        "source_files": sorted(source_files),
        "pair_count": len(pair_summaries),
        "semantic_invariance": {
            "checked_fields": [
                "circuit_semantic_digest",
                "final_state_digest",
                "final_state_semantic_digest",
                "exact_support_digest",
                *TRACE_INVARIANCE_FIELDS,
            ],
            "all_pairs_semantically_invariant": True,
        },
        "aggregate": aggregate,
        "estimator_host_overhead": {
            "gate_count": total_gate_count,
            "prediction_count": prediction_count,
            "total_ns": total_host_overhead_ns,
            "prediction_gate_ns": total_prediction_gate_ns,
            "nonprediction_gate_ns": total_nonprediction_gate_ns,
            "mean_ns_per_gate": (
                total_host_overhead_ns / total_gate_count
                if total_gate_count
                else None
            ),
            "mean_ns_per_prediction": (
                total_prediction_gate_ns / prediction_count
                if prediction_count
                else None
            ),
        },
        "strata": {
            "input_global_block_density": _one_dimensional_strata(
                all_samples,
                value_field="input_global_block_density",
                edges=checked_density_edges,
            ),
            "model_maturity": _one_dimensional_strata(
                all_samples,
                value_field="model_maturity",
                edges=checked_maturity_edges,
            ),
            "density_and_maturity": _joint_strata(
                all_samples,
                density_edges=checked_density_edges,
                maturity_edges=checked_maturity_edges,
            ),
        },
        "pairs": pair_summaries,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pair estimator-on/off persistent sparseq-run JSONL records and "
            "summarize prequential candidate-zero prediction quality."
        )
    )
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--density-bins",
        type=_parse_edges,
        default=DEFAULT_DENSITY_EDGES,
        help="comma-separated input global-density edges (default: %(default)s)",
    )
    parser.add_argument(
        "--maturity-bins",
        type=_parse_edges,
        default=DEFAULT_MATURITY_EDGES,
        help="comma-separated model-maturity edges (default: %(default)s)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    missing = [path for path in args.inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing input files: {missing}")
    result = summarize_records(
        iter_records(args.inputs),
        density_edges=args.density_bins,
        maturity_edges=args.maturity_bins,
    )
    result["source_sha256"] = {
        path.as_posix(): _sha256_file(path) for path in sorted(args.inputs)
    }
    result["processor_sha256"] = _sha256_file(Path(__file__).resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        f"summarized {result['pair_count']} persistent estimator pairs and "
        f"{result['aggregate']['prediction_count']} predictions: {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
