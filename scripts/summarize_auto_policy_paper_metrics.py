#!/usr/bin/env python3
"""Derive fail-closed paper metrics from a verified v2 auto-policy summary.

The source confirmation summary retains its preregistered paired-regret gate.
This derived artifact does not replace or reinterpret that diagnostic.  It
independently derives the simpler paper-facing Accuracy, Runtime, and
Throughput distributions from the sealed samples and compares Automatic with
the fixed child selected by the preregistered pre-run rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from generate_auto_policy_confirmation_tex import validate_summary
except ModuleNotFoundError:  # pragma: no cover - package-style import fallback
    from scripts.generate_auto_policy_confirmation_tex import (  # type: ignore
        validate_summary,
    )


SCHEMA_NAME = "jetson_auto_policy_paper_metrics_distribution_v1"
SCHEMA_VERSION = 1
SOURCE_SCHEMA_NAME = (
    "jetson_auto_policy_confirmation_"
    "actual_measured_oracle_timed_including_transformation_v2"
)
SOURCE_SCHEMA_VERSION = 2
EXPECTED_RECORD_COUNT = 300
EXPECTED_PAIR_COUNT = 100
EXPECTED_FAMILY_SAMPLE_COUNT = 25
MEDIAN_RUNTIME_RATIO_LIMIT = 1.05
P95_RUNTIME_RATIO_LIMIT = 1.10
PAIRED_MEDIAN_REGRET_LIMIT = 0.05
PAIRED_P95_REGRET_LIMIT = 0.10
RAW_SHA256 = re.compile(r"^[0-9a-f]{64}$")

FAMILY_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "reversible",
        "Reversible",
        "block_sparse_cuda",
        "certificate",
        "planned",
    ),
    (
        "hybrid",
        "Mixed",
        "block_sparse_cuda",
        "certificate",
        "planned",
    ),
    (
        "qft",
        "QFT",
        "dense_cuquantum",
        "dense",
        "identity",
    ),
    (
        "adverse",
        "Random",
        "dense_cuquantum",
        "dense",
        "identity",
    ),
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _mapping(value: object, label: str) -> dict[str, Any]:
    _require(isinstance(value, dict), f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> list[Any]:
    _require(isinstance(value, list), f"{label} must be an array")
    return value


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    _require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} must be an integer >= {minimum}",
    )
    return int(value)


def _finite(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} must be finite",
    )
    checked = float(value)
    if minimum is not None:
        _require(checked >= minimum, f"{label} must be >= {minimum}")
    return checked


def _median(values: Iterable[float]) -> float:
    ordered = sorted(float(value) for value in values)
    _require(bool(ordered), "median input is empty")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return math.fsum((ordered[middle - 1], ordered[middle])) / 2.0


def _nearest_rank(values: Iterable[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    _require(bool(ordered), "percentile input is empty")
    _require(
        0.0 < probability <= 1.0,
        "nearest-rank probability must be in (0, 1]",
    )
    return ordered[max(0, math.ceil(probability * len(ordered)) - 1)]


def _distribution(values: Sequence[float]) -> dict[str, float]:
    _require(bool(values), "distribution input is empty")
    checked = [
        _finite(value, f"distribution[{index}]", minimum=0.0)
        for index, value in enumerate(values)
    ]
    return {
        "p5": _nearest_rank(checked, 0.05),
        "median": _median(checked),
        "p95": _nearest_rank(checked, 0.95),
    }


def _variant_metrics(
    samples: Sequence[Mapping[str, Any]],
    variant: str,
) -> dict[str, dict[str, float]]:
    runtime_ms: list[float] = []
    throughput_million_gates_per_second: list[float] = []
    for index, sample in enumerate(samples):
        gate_count = _integer(
            sample.get("gate_count"),
            f"samples[{index}].gate_count",
            minimum=1,
        )
        runtimes = _mapping(
            sample.get("runtime_ns"),
            f"samples[{index}].runtime_ns",
        )
        runtime_ns = _finite(
            runtimes.get(variant),
            f"samples[{index}].runtime_ns.{variant}",
            minimum=0.0,
        )
        _require(
            runtime_ns > 0.0,
            f"samples[{index}].runtime_ns.{variant} must be positive",
        )
        runtime_ms.append(runtime_ns / 1.0e6)
        throughput_million_gates_per_second.append(
            gate_count * 1.0e3 / runtime_ns
        )
    return {
        "runtime_ms": _distribution(runtime_ms),
        "throughput_million_gates_per_second": _distribution(
            throughput_million_gates_per_second
        ),
    }


def _paired_regret_diagnostic(
    samples: Sequence[Mapping[str, Any]],
    source: Mapping[str, Any],
) -> dict[str, Any]:
    by_family: dict[str, list[float]] = defaultdict(list)
    all_regrets: list[float] = []
    for index, sample in enumerate(samples):
        family = sample.get("family")
        _require(
            isinstance(family, str),
            f"samples[{index}].family must be a string",
        )
        runtimes = _mapping(
            sample.get("runtime_ns"),
            f"samples[{index}].runtime_ns",
        )
        automatic = _finite(
            runtimes.get("auto"),
            f"samples[{index}].runtime_ns.auto",
            minimum=0.0,
        )
        dense = _finite(
            runtimes.get("dense"),
            f"samples[{index}].runtime_ns.dense",
            minimum=0.0,
        )
        certificate = _finite(
            runtimes.get("certificate"),
            f"samples[{index}].runtime_ns.certificate",
            minimum=0.0,
        )
        fixed_oracle = min(dense, certificate)
        _require(
            automatic > 0.0 and fixed_oracle > 0.0,
            f"samples[{index}] diagnostic runtimes must be positive",
        )
        regret = automatic / fixed_oracle - 1.0
        by_family[family].append(regret)
        all_regrets.append(regret)

    source_families = {
        str(family["family"]): family
        for family in (
            _mapping(raw, f"families[{index}]")
            for index, raw in enumerate(
                _sequence(source.get("families"), "families")
            )
        )
    }
    family_results: list[dict[str, Any]] = []
    for source_name, public_name, _, _, _ in FAMILY_SPECS:
        values = by_family[source_name]
        median_regret = _median(values)
        p95_regret = _nearest_rank(values, 0.95)
        expected_pass = (
            median_regret <= PAIRED_MEDIAN_REGRET_LIMIT
            and p95_regret <= PAIRED_P95_REGRET_LIMIT
        )
        source_family = _mapping(
            source_families.get(source_name),
            f"source family {source_name}",
        )
        _require(
            source_family.get("performance_threshold_pass") is expected_pass,
            f"{source_name} paired-regret diagnostic differs from source",
        )
        family_results.append(
            {
                "name": public_name,
                "source_family": source_name,
                "median_signed_regret": median_regret,
                "p95_signed_regret": p95_regret,
                "source_threshold_pass": expected_pass,
            }
        )

    overall_median = _median(all_regrets)
    overall_p95 = _nearest_rank(all_regrets, 0.95)
    source_gate = _mapping(source.get("performance_gate"), "performance_gate")
    failed_families = [
        str(value)
        for value in _sequence(
            source_gate.get("failed_families"),
            "performance_gate.failed_families",
        )
    ]
    return {
        "affects_paper_claim_eligibility": False,
        "source_performance_gate_pass": bool(
            source["performance_gate_pass"]
        ),
        "source_failed_families": failed_families,
        "overall": {
            "median_signed_regret": overall_median,
            "p95_signed_regret": overall_p95,
        },
        "families": family_results,
    }


def summarize(
    summary: object,
    source_summary_sha256: str,
) -> dict[str, Any]:
    """Validate a v2 confirmation summary and derive paper-facing metrics."""

    # This validator authenticates the source schema, artifacts, sample-level
    # arithmetic, aggregates, correctness evidence, and paired diagnostic.
    # It must run before this derived view performs any independent reduction.
    checked = validate_summary(summary)

    _require(
        checked.get("_validated_version") == SOURCE_SCHEMA_VERSION
        and checked.get("schema_name") == SOURCE_SCHEMA_NAME,
        "paper metrics require the verified v2 auto-policy summary",
    )
    _require(
        isinstance(source_summary_sha256, str)
        and RAW_SHA256.fullmatch(source_summary_sha256) is not None,
        "source summary SHA-256 is invalid",
    )
    _require(
        checked.get("source_artifacts_verified") is True,
        "source artifacts are not verified",
    )
    _require(
        checked.get("manifest_claim_eligible") is True,
        "source manifest is not claim eligible",
    )
    _require(
        _integer(checked.get("record_count"), "record_count", minimum=1)
        == EXPECTED_RECORD_COUNT,
        "source must contain exactly 300 records",
    )
    _require(
        _integer(checked.get("pair_count"), "pair_count", minimum=1)
        == EXPECTED_PAIR_COUNT,
        "source must contain exactly 100 paired samples",
    )

    raw_samples = _sequence(checked.get("samples"), "samples")
    _require(
        len(raw_samples) == EXPECTED_PAIR_COUNT,
        "source must contain exactly 100 samples",
    )
    samples = [
        _mapping(raw, f"samples[{index}]")
        for index, raw in enumerate(raw_samples)
    ]
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, sample in enumerate(samples):
        family = sample.get("family")
        _require(
            isinstance(family, str),
            f"samples[{index}].family must be a string",
        )
        by_family[family].append(sample)
    expected_family_names = {spec[0] for spec in FAMILY_SPECS}
    _require(
        set(by_family) == expected_family_names
        and all(
            len(by_family[family]) == EXPECTED_FAMILY_SAMPLE_COUNT
            for family in expected_family_names
        ),
        "source must contain exactly four families with 25 samples each",
    )

    correctness = _mapping(checked.get("correctness"), "correctness")
    relative_l2_limit = _finite(
        correctness.get("declared_relative_l2_limit"),
        "correctness.declared_relative_l2_limit",
        minimum=0.0,
    )
    replay_error = _finite(
        correctness.get("maximum_correctness_replay_relative_l2"),
        "correctness.maximum_correctness_replay_relative_l2",
        minimum=0.0,
    )
    trace_error = _finite(
        correctness.get("maximum_support_trace_replay_relative_l2"),
        "correctness.maximum_support_trace_replay_relative_l2",
        minimum=0.0,
    )
    false_zeros = _integer(
        correctness.get("structural_false_zero_events"),
        "correctness.structural_false_zero_events",
    )
    correctness_replays = _integer(
        correctness.get("correctness_replay_records"),
        "correctness.correctness_replay_records",
    )
    support_replays = _integer(
        correctness.get("support_trace_replay_records"),
        "correctness.support_trace_replay_records",
    )
    support_matches = _integer(
        correctness.get("triad_exact_support_digest_matches"),
        "correctness.triad_exact_support_digest_matches",
    )
    maximum_relative_l2_error = max(replay_error, trace_error)
    accuracy_pass = (
        correctness.get("pass") is True
        and relative_l2_limit > 0.0
        and maximum_relative_l2_error <= relative_l2_limit
        and false_zeros == 0
        and correctness_replays == EXPECTED_RECORD_COUNT
        and support_replays == EXPECTED_RECORD_COUNT
        and support_matches == EXPECTED_PAIR_COUNT
    )
    _require(accuracy_pass, "accuracy evidence is incomplete or failed")

    aggregate_conversion_attempts = 0
    aggregate_representation_conversions = 0
    aggregate_runtime_selector_evaluations = 0
    aggregate_backend_counts: Counter[str] = Counter()
    family_results: list[dict[str, Any]] = []
    paper_reasons: list[str] = []

    for (
        source_family,
        public_name,
        expected_backend,
        fixed_variant,
        expected_layout,
    ) in FAMILY_SPECS:
        family_samples = by_family[source_family]
        observed_backends: Counter[str] = Counter()
        family_consistent = True
        for index, sample in enumerate(family_samples):
            telemetry = _mapping(
                sample.get("auto_telemetry"),
                f"{source_family}.samples[{index}].auto_telemetry",
            )
            attempts = _integer(
                telemetry.get("conversion_attempts"),
                f"{source_family}.samples[{index}].conversion_attempts",
            )
            conversions = _integer(
                telemetry.get("representation_conversions"),
                f"{source_family}.samples[{index}].representation_conversions",
            )
            successful = _integer(
                telemetry.get("successful_conversions"),
                f"{source_family}.samples[{index}].successful_conversions",
            )
            failures = _integer(
                telemetry.get("conversion_failures"),
                f"{source_family}.samples[{index}].conversion_failures",
            )
            selector = _mapping(
                telemetry.get("selector"),
                f"{source_family}.samples[{index}].selector",
            )
            backend = selector.get("selected_backend")
            layout = selector.get("selected_wire_layout")
            runtime_evaluations = _integer(
                selector.get("runtime_gate_selector_evaluations"),
                (
                    f"{source_family}.samples[{index}]."
                    "runtime_gate_selector_evaluations"
                ),
            )
            _require(
                isinstance(backend, str),
                f"{source_family}.samples[{index}] selected child is invalid",
            )
            observed_backends[backend] += 1
            aggregate_backend_counts[backend] += 1
            aggregate_conversion_attempts += attempts
            aggregate_representation_conversions += conversions
            aggregate_runtime_selector_evaluations += runtime_evaluations
            family_consistent = family_consistent and (
                backend == expected_backend
                and layout == expected_layout
                and attempts == conversions == successful == failures == 0
                and runtime_evaluations == 0
            )
        _require(
            family_consistent
            and observed_backends
            == Counter({expected_backend: EXPECTED_FAMILY_SAMPLE_COUNT}),
            (
                f"{source_family} selector did not deterministically choose "
                f"{expected_backend}"
            ),
        )

        automatic = _variant_metrics(family_samples, "auto")
        cu_state_vec = _variant_metrics(family_samples, "dense")
        selected_fixed = _variant_metrics(family_samples, fixed_variant)
        automatic_runtime = automatic["runtime_ms"]
        fixed_runtime = selected_fixed["runtime_ms"]
        median_ratio = (
            automatic_runtime["median"] / fixed_runtime["median"]
        )
        p95_ratio = automatic_runtime["p95"] / fixed_runtime["p95"]
        median_pass = median_ratio <= MEDIAN_RUNTIME_RATIO_LIMIT
        p95_pass = p95_ratio <= P95_RUNTIME_RATIO_LIMIT
        family_pass = median_pass and p95_pass
        if not median_pass:
            paper_reasons.append(
                (
                    f"{public_name} automatic/selected-child median runtime "
                    f"ratio {median_ratio:.9f} exceeds "
                    f"{MEDIAN_RUNTIME_RATIO_LIMIT:.9f}"
                )
            )
        if not p95_pass:
            paper_reasons.append(
                (
                    f"{public_name} automatic/selected-child P95 runtime "
                    f"ratio {p95_ratio:.9f} exceeds "
                    f"{P95_RUNTIME_RATIO_LIMIT:.9f}"
                )
            )
        family_results.append(
            {
                "name": public_name,
                "source_family": source_family,
                "sample_count": len(family_samples),
                "selected_fixed_child": {
                    "backend": expected_backend,
                    "source_variant": fixed_variant,
                    "observed_backend_counts": dict(
                        sorted(observed_backends.items())
                    ),
                    "consistent": family_consistent,
                },
                "automatic": automatic,
                "cuStateVec": cu_state_vec,
                "selected_fixed_child_metrics": selected_fixed,
                "paper_claim_gate": {
                    "median_runtime_ratio": median_ratio,
                    "p95_runtime_ratio": p95_ratio,
                    "median_pass": median_pass,
                    "p95_pass": p95_pass,
                    "pass": family_pass,
                },
            }
        )

    _require(
        aggregate_conversion_attempts == 0
        and aggregate_representation_conversions == 0,
        "automatic path contains representation conversions",
    )
    _require(
        aggregate_runtime_selector_evaluations == 0,
        "automatic path contains runtime selector evaluations",
    )
    all_families_pass = all(
        bool(family["paper_claim_gate"]["pass"])
        for family in family_results
    )
    paper_claim_eligible = accuracy_pass and all_families_pass
    _require(
        paper_claim_eligible or bool(paper_reasons),
        "ineligible paper metrics must state a reason",
    )

    return {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "paper_claim_eligible": paper_claim_eligible,
        "reasons": paper_reasons,
        "provenance": {
            "source_summary_sha256": source_summary_sha256,
            "source_summary_schema_name": checked["schema_name"],
            "source_summary_schema_version": checked["schema_version"],
        },
        "coverage": {
            "family_count": len(family_results),
            "samples_per_family": EXPECTED_FAMILY_SAMPLE_COUNT,
            "pair_count": EXPECTED_PAIR_COUNT,
            "record_count": EXPECTED_RECORD_COUNT,
        },
        "accuracy": {
            "maximum_relative_l2_error": maximum_relative_l2_error,
            "relative_l2_error_limit": relative_l2_limit,
            "structural_false_zero_events": false_zeros,
            "correctness_replay_records": correctness_replays,
            "support_trace_replay_records": support_replays,
            "exact_support_digest_matches": support_matches,
            "pass": accuracy_pass,
        },
        "selector": {
            "conversion_attempts": aggregate_conversion_attempts,
            "representation_conversions":
                aggregate_representation_conversions,
            "runtime_gate_selector_evaluations":
                aggregate_runtime_selector_evaluations,
            "selected_backend_counts": dict(
                sorted(aggregate_backend_counts.items())
            ),
            "deterministic_child_consistency": True,
        },
        "paper_claim_gate": {
            "comparison":
                "automatic_to_selected_fixed_child_distribution_ratio",
            "median_runtime_ratio_limit": MEDIAN_RUNTIME_RATIO_LIMIT,
            "p95_runtime_ratio_limit": P95_RUNTIME_RATIO_LIMIT,
            "all_families_pass": all_families_pass,
        },
        "families": family_results,
        "nonblocking_paired_regret_diagnostic":
            _paired_regret_diagnostic(samples, checked),
    }


def render(metrics: Mapping[str, Any]) -> str:
    return (
        json.dumps(
            metrics,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def _reject_constant(token: str) -> None:
    raise ValueError(f"summary JSON contains non-finite constant {token}")


def load_summary(path: Path) -> tuple[dict[str, Any], str]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    decoded = payload.decode("utf-8")
    value = json.loads(decoded, parse_constant=_reject_constant)
    _require(isinstance(value, dict), "summary root must be an object")
    return value, digest


def write_atomic(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(contents.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory_descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    summary, digest = load_summary(arguments.summary)
    metrics = summarize(summary, digest)
    write_atomic(arguments.output, render(metrics))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
