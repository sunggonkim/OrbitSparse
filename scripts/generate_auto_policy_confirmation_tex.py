#!/usr/bin/env python3
"""Generate fail-closed TeX macros from a verified auto-policy summary."""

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


SUMMARY_SCHEMA_NAME = (
    "jetson_auto_policy_confirmation_"
    "actual_measured_oracle_timed_elapsed_ns_v1"
)
SUMMARY_SCHEMA_NAME_V2 = (
    "jetson_auto_policy_confirmation_"
    "actual_measured_oracle_timed_including_transformation_v2"
)
MEASUREMENT_SCHEMA_NAME = (
    "actual_measured_oracle_from_forced_dense_and_"
    "forced_certificate_timed_elapsed_ns_v1"
)
MEASUREMENT_SCHEMA_NAME_V2 = (
    "actual_measured_oracle_from_forced_dense_and_forced_certificate_"
    "timed_elapsed_ns_including_transformation_preprocessing_v2"
)
SUMMARY_EXPERIMENT = "jetson-auto-policy-confirmation-summary"
SOURCE_EXPERIMENT = "jetson-paper-a-confirmation"
AUTO_POLICY_PROFILE_V2 = "jetson-q18-auto-policy-heldout-v2"
AUTO_PLAN_CONTROLLER_KIND = "pre_run_registered_gate_mix_v1"
AUTO_PLAN_SELECTOR_POLICY = {
    "schema_version": 1,
    "controller_kind": AUTO_PLAN_CONTROLLER_KIND,
    "decision_scope": "scheduled_logical_circuit_before_wire_layout",
    "decision_input": "gate_algebra_class_counts",
    "sparse_threshold_numerator": 1,
    "sparse_threshold_denominator": 2,
    "threshold_comparison": "strictly_greater",
    "sparse_backend": "block_sparse_cuda",
    "sparse_wire_layout": "planned",
    "dense_backend": "dense_cuquantum",
    "dense_wire_layout": "identity",
    "tie_break": "dense_cuquantum",
    "required_sparse_execution_flags": {
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": True,
    },
    "runtime_gate_selector_evaluations": 0,
    "calibration_required": False,
}
EXPECTED_FAMILIES = ("adverse", "hybrid", "qft", "reversible")
EXPECTED_INSTANCE_SEEDS = (3079, 6151, 12289, 24593, 49157)
EXPECTED_BATCHES = (0, 1, 2, 3, 4)
EXPECTED_PAIR_COUNT = 100
EXPECTED_RECORD_COUNT = 300
EXPECTED_FAMILY_SAMPLE_COUNT = 25
EXPECTED_VARIANTS = (
    "auto",
    "dense",
    "certificate",
    "actual_measured_oracle",
)
FAMILY_MACRO_NAMES = {
    "adverse": "Adverse",
    "hybrid": "Hybrid",
    "qft": "Qft",
    "reversible": "Reversible",
}
VARIANT_MACRO_NAMES = {
    "auto": "Auto",
    "dense": "Dense",
    "certificate": "Certificate",
    "actual_measured_oracle": "FasterForcedPath",
}
RAW_SHA256 = re.compile(r"^[0-9a-f]{64}$")
TAGGED_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
SAFE_NUMBER = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")
EMPTY_CALIBRATION_INVENTORY_SHA256 = hashlib.sha256(b"[]").hexdigest()
AUTO_PLAN_SELECTOR_POLICY_DIGEST = (
    "sha256:"
    + hashlib.sha256(
        json.dumps(
            AUTO_PLAN_SELECTOR_POLICY,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def mapping(value: object, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    return value


def sequence(value: object, label: str) -> list[Any]:
    require(isinstance(value, list), f"{label} must be an array")
    return value


def boolean(value: object, label: str) -> bool:
    require(type(value) is bool, f"{label} must be boolean")
    return bool(value)


def integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} must be an integer >= {minimum}",
    )
    return int(value)


def finite(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} must be finite",
    )
    checked = float(value)
    if minimum is not None:
        require(checked >= minimum, f"{label} must be >= {minimum}")
    return checked


def _summary_version(summary: Mapping[str, Any]) -> int:
    schema_name = summary.get("schema_name")
    schema_version = summary.get("schema_version")
    if schema_version == 1 and schema_name == SUMMARY_SCHEMA_NAME:
        return 1
    if schema_version == 2 and schema_name == SUMMARY_SCHEMA_NAME_V2:
        return 2
    raise ValueError("summary schema is not a supported final auto-policy schema")


def _integer_axis(
    value: object,
    label: str,
    *,
    expected_count: int,
) -> tuple[int, ...]:
    raw = sequence(value, label)
    checked = tuple(
        integer(member, f"{label}[{index}]")
        for index, member in enumerate(raw)
    )
    require(
        len(checked) == expected_count and len(set(checked)) == len(checked),
        f"{label} must contain exactly {expected_count} unique values",
    )
    return checked


def _campaign_contract(
    summary: Mapping[str, Any],
    *,
    version: int,
) -> dict[str, Any]:
    if version == 1:
        return {
            "families": EXPECTED_FAMILIES,
            "instance_seeds": EXPECTED_INSTANCE_SEEDS,
            "measurement_batches": EXPECTED_BATCHES,
            "layout_seeds": None,
            "system_replicates": None,
            "pair_count": EXPECTED_PAIR_COUNT,
            "record_count": EXPECTED_RECORD_COUNT,
            "family_sample_count": EXPECTED_FAMILY_SAMPLE_COUNT,
        }

    design = mapping(summary.get("campaign_design"), "campaign_design")
    require(
        design.get("profile") == AUTO_POLICY_PROFILE_V2,
        "campaign_design.profile is not the calibration-free held-out profile",
    )
    raw_families = sequence(
        design.get("families"),
        "campaign_design.families",
    )
    require(
        len(raw_families) == len(EXPECTED_FAMILIES)
        and all(isinstance(family, str) and bool(family) for family in raw_families)
        and len(set(raw_families)) == len(raw_families)
        and set(raw_families) == set(EXPECTED_FAMILIES),
        "campaign_design.families must contain the exact four families",
    )
    instance_seeds = _integer_axis(
        design.get("instance_seeds"),
        "campaign_design.instance_seeds",
        expected_count=5,
    )
    measurement_batches = _integer_axis(
        design.get("measurement_batches"),
        "campaign_design.measurement_batches",
        expected_count=5,
    )
    layout_seeds = _integer_axis(
        design.get("layout_seeds"),
        "campaign_design.layout_seeds",
        expected_count=1,
    )
    system_replicates = _integer_axis(
        design.get("system_replicates"),
        "campaign_design.system_replicates",
        expected_count=1,
    )
    pair_count = integer(
        design.get("pair_count"),
        "campaign_design.pair_count",
        minimum=1,
    )
    record_count = integer(
        design.get("record_count"),
        "campaign_design.record_count",
        minimum=1,
    )
    require(
        integer(
            design.get("measurement_batch_count"),
            "campaign_design.measurement_batch_count",
            minimum=1,
        )
        == len(measurement_batches),
        "campaign_design.measurement_batch_count differs from its axis",
    )
    expected_pairs = (
        len(raw_families)
        * len(instance_seeds)
        * len(measurement_batches)
        * len(layout_seeds)
        * len(system_replicates)
    )
    require(
        expected_pairs == EXPECTED_PAIR_COUNT
        and pair_count == expected_pairs
        and record_count == pair_count * 3 == EXPECTED_RECORD_COUNT,
        "campaign_design does not define the exact 4x5x5/100-pair/300-record design",
    )
    return {
        "families": tuple(str(family) for family in raw_families),
        "instance_seeds": instance_seeds,
        "measurement_batches": measurement_batches,
        "layout_seeds": layout_seeds,
        "system_replicates": system_replicates,
        "pair_count": pair_count,
        "record_count": record_count,
        "family_sample_count": len(instance_seeds) * len(measurement_batches),
    }


def _reject_nonfinite_tree(value: object, label: str = "summary") -> None:
    if isinstance(value, float):
        require(math.isfinite(value), f"{label} contains a non-finite number")
    elif isinstance(value, dict):
        for key, member in value.items():
            _reject_nonfinite_tree(member, f"{label}.{key}")
    elif isinstance(value, list):
        for index, member in enumerate(value):
            _reject_nonfinite_tree(member, f"{label}[{index}]")


def _same(left: float, right: float, label: str) -> None:
    require(
        math.isclose(left, right, rel_tol=1.0e-12, abs_tol=1.0e-12),
        f"{label} differs from the sample-derived value",
    )


def _median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    require(bool(ordered), "median input is empty")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _p95(values: Iterable[float]) -> float:
    ordered = sorted(values)
    require(bool(ordered), "P95 input is empty")
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _validate_distribution(
    raw: object,
    values: Sequence[float],
    label: str,
    *,
    has_total: bool,
) -> dict[str, Any]:
    distribution = mapping(raw, label)
    require(bool(values), f"{label} has no source samples")
    require(
        integer(distribution.get("count"), f"{label}.count", minimum=1)
        == len(values),
        f"{label}.count differs from samples",
    )
    require(
        distribution.get("p95_method") == "nearest_rank",
        f"{label}.p95_method differs",
    )
    expected = {
        "minimum": min(values),
        "median": _median(values),
        "p95": _p95(values),
        "maximum": max(values),
        "mean": math.fsum(values) / len(values),
    }
    for key, expected_value in expected.items():
        observed = finite(distribution.get(key), f"{label}.{key}")
        _same(observed, expected_value, f"{label}.{key}")
    if has_total:
        observed_total = finite(
            distribution.get("total"),
            f"{label}.total",
            minimum=0.0,
        )
        _same(observed_total, math.fsum(values), f"{label}.total")
    return distribution


def _validate_source(
    summary: Mapping[str, Any],
    *,
    version: int,
    contract: Mapping[str, Any],
) -> None:
    require(
        summary.get("schema_version") == version
        and summary.get("schema_name")
        == (SUMMARY_SCHEMA_NAME_V2 if version == 2 else SUMMARY_SCHEMA_NAME),
        "summary schema is not the final auto-policy schema",
    )
    require(
        summary.get("experiment") == SUMMARY_EXPERIMENT
        and summary.get("source_experiment") == SOURCE_EXPERIMENT,
        "summary experiment/source experiment differs",
    )
    measurement = mapping(
        summary.get("measurement_schema"),
        "measurement_schema",
    )
    expected_measurement_name = (
        MEASUREMENT_SCHEMA_NAME_V2
        if version == 2
        else MEASUREMENT_SCHEMA_NAME
    )
    expected_timing_source = (
        "timed.elapsed_ns_including_transformation_preprocessing"
        if version == 2
        else "timed.elapsed_ns"
    )
    require(
        measurement.get("name") == expected_measurement_name
        and measurement.get("timing_source_field") == expected_timing_source,
        "measurement schema or complete-circuit timing source differs",
    )
    if version == 2:
        excluded = sequence(
            measurement.get("excluded_timing_fields"),
            "measurement_schema.excluded_timing_fields",
        )
        require(
            "elapsed_ns" in excluded
            and "elapsed_ns_including_layout_preprocessing" in excluded
            and "elapsed_ns_including_transformation_preprocessing"
            not in excluded,
            "v2 timing exclusions do not isolate the inclusive runtime field",
        )
    oracle = mapping(
        measurement.get("actual_measured_oracle"),
        "measurement_schema.actual_measured_oracle",
    )
    regret = mapping(
        measurement.get("regret"),
        "measurement_schema.regret",
    )
    require(
        oracle.get("name") == "actual_measured_oracle"
        and oracle.get("prediction_based") is False
        and regret.get("name") == "signed_actual_measured_regret"
        and regret.get("clamped") is False
        and measurement.get("p95_method") == "nearest_rank",
        "measured-oracle or signed-gap contract differs",
    )
    require(
        boolean(
            summary.get("source_artifacts_verified"),
            "source_artifacts_verified",
        ),
        "source artifacts were not independently verified",
    )
    source = mapping(summary.get("source"), "source")
    require(
        boolean(
            source.get("source_artifacts_verified"),
            "source.source_artifacts_verified",
        ),
        "source sidecar verification is false",
    )
    require(
        integer(
            source.get("manifest_records"),
            "source.manifest_records",
            minimum=1,
        )
        == contract["record_count"],
        "source manifest does not bind exactly 300 records",
    )
    for field in (
        "records_sha256",
        "manifest_sha256",
        "config_sha256",
        "platform_sha256",
        "runner_sha256",
        "runner_source_sha256",
        "schedule_sha256",
        "provenance_sha256",
        "calibration_artifact_inventory_sha256",
    ):
        value = source.get(field)
        require(
            isinstance(value, str) and RAW_SHA256.fullmatch(value) is not None,
            f"source.{field} is missing or invalid",
        )
    if version == 2:
        require(
            source.get("calibration_artifact_inventory_sha256")
            == EMPTY_CALIBRATION_INVENTORY_SHA256,
            "source calibration inventory is not the sealed empty inventory",
        )
        policy_digest = source.get("auto_plan_selector_policy_digest")
        require(
            isinstance(policy_digest, str)
            and TAGGED_SHA256.fullmatch(policy_digest) is not None
            and policy_digest == AUTO_PLAN_SELECTOR_POLICY_DIGEST,
            "source auto-plan selector policy digest differs",
        )
        selector_source_digest = source.get(
            "auto_plan_selector_source_sha256"
        )
        require(
            isinstance(selector_source_digest, str)
            and RAW_SHA256.fullmatch(selector_source_digest) is not None,
            "source auto-plan selector source SHA-256 is missing or invalid",
        )


def _validate_v2_headline_and_selector_contract(
    summary: Mapping[str, Any],
    *,
    overall: Mapping[str, Any],
    correctness: Mapping[str, Any],
) -> None:
    selector_contract = mapping(
        summary.get("selector_contract"),
        "selector_contract",
    )
    require(
        selector_contract.get("policy") == AUTO_PLAN_CONTROLLER_KIND
        and boolean(
            selector_contract.get("calibration_required"),
            "selector_contract.calibration_required",
        )
        is False
        and integer(
            selector_contract.get("calibration_artifact_inventory_count"),
            "selector_contract.calibration_artifact_inventory_count",
        )
        == 0
        and selector_contract.get(
            "calibration_artifact_inventory_sha256"
        )
        == EMPTY_CALIBRATION_INVENTORY_SHA256
        and integer(
            selector_contract.get("runtime_gate_selector_evaluations"),
            "selector_contract.runtime_gate_selector_evaluations",
        )
        == 0,
        "selector_contract is not the sealed calibration-free pre-run rule",
    )

    headline = mapping(summary.get("headline_metrics"), "headline_metrics")
    accuracy = mapping(headline.get("accuracy"), "headline_metrics.accuracy")
    replay_max = finite(
        correctness.get("maximum_correctness_replay_relative_l2"),
        "correctness.maximum_correctness_replay_relative_l2",
        minimum=0.0,
    )
    trace_max = finite(
        correctness.get("maximum_support_trace_replay_relative_l2"),
        "correctness.maximum_support_trace_replay_relative_l2",
        minimum=0.0,
    )
    require(
        boolean(accuracy.get("pass"), "headline_metrics.accuracy.pass")
        == boolean(correctness.get("pass"), "correctness.pass")
        and integer(
            accuracy.get("structural_false_zero_events"),
            "headline_metrics.accuracy.structural_false_zero_events",
        )
        == integer(
            correctness.get("structural_false_zero_events"),
            "correctness.structural_false_zero_events",
        ),
        "headline accuracy status/count differs from correctness evidence",
    )
    _same(
        finite(
            accuracy.get("maximum_relative_l2_error"),
            "headline_metrics.accuracy.maximum_relative_l2_error",
            minimum=0.0,
        ),
        max(replay_max, trace_max),
        "headline maximum relative-L2",
    )
    _same(
        finite(
            accuracy.get("relative_l2_error_limit"),
            "headline_metrics.accuracy.relative_l2_error_limit",
            minimum=0.0,
        ),
        finite(
            correctness.get("declared_relative_l2_limit"),
            "correctness.declared_relative_l2_limit",
            minimum=0.0,
        ),
        "headline relative-L2 limit",
    )

    runtime = mapping(
        headline.get("runtime_ms"),
        "headline_metrics.runtime_ms",
    )
    throughput = mapping(
        headline.get("throughput_million_gates_per_second"),
        "headline_metrics.throughput_million_gates_per_second",
    )
    require(
        runtime.get("statistic") == "median"
        and throughput.get("statistic") == "median",
        "headline runtime/throughput statistic differs",
    )
    variants = {
        "automatic": "auto",
        "cuStateVec": "dense",
        "block_sparse": "certificate",
        "measured_best_fixed": "actual_measured_oracle",
    }
    aggregate_runtime = mapping(
        overall.get("absolute_runtime_ns"),
        "overall.absolute_runtime_ns",
    )
    aggregate_throughput = mapping(
        overall.get("throughput_gates_per_second"),
        "overall.throughput_gates_per_second",
    )
    for headline_name, variant in variants.items():
        expected_runtime = finite(
            mapping(
                aggregate_runtime.get(variant),
                f"overall.absolute_runtime_ns.{variant}",
            ).get("median"),
            f"overall.absolute_runtime_ns.{variant}.median",
            minimum=0.0,
        ) / 1.0e6
        expected_throughput = finite(
            mapping(
                aggregate_throughput.get(variant),
                f"overall.throughput_gates_per_second.{variant}",
            ).get("median"),
            f"overall.throughput_gates_per_second.{variant}.median",
            minimum=0.0,
        ) / 1.0e6
        _same(
            finite(
                runtime.get(headline_name),
                f"headline_metrics.runtime_ms.{headline_name}",
                minimum=0.0,
            ),
            expected_runtime,
            f"headline runtime {headline_name}",
        )
        _same(
            finite(
                throughput.get(headline_name),
                (
                    "headline_metrics.throughput_million_gates_per_second."
                    f"{headline_name}"
                ),
                minimum=0.0,
            ),
            expected_throughput,
            f"headline throughput {headline_name}",
        )


def _validate_sample(
    raw: object,
    index: int,
    *,
    version: int,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    sample = mapping(raw, f"samples[{index}]")
    family = sample.get("family")
    require(
        isinstance(family, str) and family in contract["families"],
        f"samples[{index}].family is invalid",
    )
    pair_id = sample.get("pair_id")
    require(
        isinstance(pair_id, str) and bool(pair_id),
        f"samples[{index}].pair_id is invalid",
    )
    instance = integer(
        sample.get("instance_seed"),
        f"samples[{index}].instance_seed",
    )
    batch = integer(
        sample.get("measurement_batch"),
        f"samples[{index}].measurement_batch",
    )
    require(
        sample.get("thermal_block") == batch,
        f"samples[{index}] measurement batch differs from thermal block",
    )
    require(
        instance in contract["instance_seeds"]
        and batch in contract["measurement_batches"],
        f"samples[{index}] is outside the preregistered instance/batch axes",
    )
    if version == 2:
        layout_seed = integer(
            sample.get("layout_seed"),
            f"samples[{index}].layout_seed",
        )
        system_replicate = integer(
            sample.get("system_replicate"),
            f"samples[{index}].system_replicate",
        )
        require(
            layout_seed in contract["layout_seeds"]
            and system_replicate in contract["system_replicates"],
            f"samples[{index}] is outside the campaign layout/replicate axes",
        )
    gate_count = integer(
        sample.get("gate_count"),
        f"samples[{index}].gate_count",
        minimum=1,
    )
    runtime = mapping(sample.get("runtime_ns"), f"samples[{index}].runtime_ns")
    throughput = mapping(
        sample.get("throughput_gates_per_second"),
        f"samples[{index}].throughput_gates_per_second",
    )
    runtime_values: dict[str, float] = {}
    for variant in EXPECTED_VARIANTS:
        runtime_value = finite(
            runtime.get(variant),
            f"samples[{index}].runtime_ns.{variant}",
            minimum=0.0,
        )
        require(
            runtime_value > 0.0,
            f"samples[{index}].runtime_ns.{variant} must be positive",
        )
        throughput_value = finite(
            throughput.get(variant),
            f"samples[{index}].throughput_gates_per_second.{variant}",
            minimum=0.0,
        )
        _same(
            throughput_value,
            gate_count * 1.0e9 / runtime_value,
            f"samples[{index}].throughput_gates_per_second.{variant}",
        )
        runtime_values[variant] = runtime_value
    forced = min(runtime_values["dense"], runtime_values["certificate"])
    _same(
        runtime_values["actual_measured_oracle"],
        forced,
        f"samples[{index}].runtime_ns.actual_measured_oracle",
    )
    oracle = mapping(
        sample.get("actual_measured_oracle"),
        f"samples[{index}].actual_measured_oracle",
    )
    expected_variant = (
        "dense"
        if runtime_values["dense"] < runtime_values["certificate"]
        else (
            "certificate"
            if runtime_values["certificate"] < runtime_values["dense"]
            else "tie"
        )
    )
    require(
        oracle.get("variant") == expected_variant,
        f"samples[{index}] faster forced path is inconsistent",
    )
    _same(
        finite(
            oracle.get("timed_elapsed_ns"),
            f"samples[{index}].actual_measured_oracle.timed_elapsed_ns",
            minimum=0.0,
        ),
        forced,
        f"samples[{index}].actual_measured_oracle.timed_elapsed_ns",
    )
    regret = finite(
        sample.get("signed_regret"),
        f"samples[{index}].signed_regret",
    )
    _same(
        regret,
        runtime_values["auto"] / forced - 1.0,
        f"samples[{index}].signed_regret",
    )
    telemetry = mapping(
        sample.get("auto_telemetry"),
        f"samples[{index}].auto_telemetry",
    )
    attempts = integer(
        telemetry.get("conversion_attempts"),
        f"samples[{index}].auto_telemetry.conversion_attempts",
    )
    failures = integer(
        telemetry.get("conversion_failures"),
        f"samples[{index}].auto_telemetry.conversion_failures",
    )
    successful = integer(
        telemetry.get("successful_conversions"),
        f"samples[{index}].auto_telemetry.successful_conversions",
    )
    require(
        failures <= attempts and successful == attempts - failures,
        f"samples[{index}] conversion accounting is inconsistent",
    )
    if version == 2:
        auto_calibration = mapping(
            sample.get("auto_calibration"),
            f"samples[{index}].auto_calibration",
        )
        require(
            boolean(
                auto_calibration.get("required"),
                f"samples[{index}].auto_calibration.required",
            )
            is False
            and integer(
                auto_calibration.get("artifact_inventory_count"),
                (
                    f"samples[{index}]."
                    "auto_calibration.artifact_inventory_count"
                ),
            )
            == 0,
            f"samples[{index}] is not calibration-free",
        )
        require(
            attempts == failures == successful == 0
            and integer(
                telemetry.get("representation_conversions"),
                f"samples[{index}].auto_telemetry.representation_conversions",
            )
            == 0,
            f"samples[{index}] calibration-free auto path converted state",
        )
        selector = mapping(
            telemetry.get("selector"),
            f"samples[{index}].auto_telemetry.selector",
        )
        selected_backend = selector.get("selected_backend")
        selected_layout = selector.get("selected_wire_layout")
        require(
            selector.get("kind") == "pre_run_registered_gate_mix"
            and selected_backend
            in {"block_sparse_cuda", "dense_cuquantum"}
            and selected_layout in {"planned", "identity"},
            f"samples[{index}] pre-run selector identity/choice is invalid",
        )
        gate_count_from_selector = integer(
            selector.get("gate_count"),
            f"samples[{index}].auto_telemetry.selector.gate_count",
            minimum=1,
        )
        signed_monomial_count = integer(
            selector.get("signed_monomial_gate_count"),
            (
                f"samples[{index}].auto_telemetry.selector."
                "signed_monomial_gate_count"
            ),
        )
        require(
            gate_count_from_selector == gate_count
            and signed_monomial_count <= gate_count_from_selector,
            f"samples[{index}] selector gate counts differ from the circuit",
        )
        sparse_expected = (
            signed_monomial_count * 2 > gate_count_from_selector
        )
        require(
            (
                sparse_expected
                and selected_backend == "block_sparse_cuda"
                and selected_layout == "planned"
            )
            or (
                not sparse_expected
                and selected_backend == "dense_cuquantum"
                and selected_layout == "identity"
            ),
            f"samples[{index}] selector choice differs from the strict-majority rule",
        )
        require(
            integer(
                selector.get("decision_count"),
                f"samples[{index}].auto_telemetry.selector.decision_count",
            )
            == 1
            and integer(
                selector.get("runtime_gate_selector_evaluations"),
                (
                    f"samples[{index}].auto_telemetry.selector."
                    "runtime_gate_selector_evaluations"
                ),
            )
            == 0,
            f"samples[{index}] selector was not a single pre-run decision",
        )
        finite(
            selector.get("selector_elapsed_ns"),
            f"samples[{index}].auto_telemetry.selector.selector_elapsed_ns",
            minimum=0.0,
        )
    return sample


def _validate_aggregate(
    raw: object,
    samples: Sequence[Mapping[str, Any]],
    label: str,
    *,
    expected_sample_count: int,
    version: int,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    aggregate = mapping(raw, label)
    require(
        integer(aggregate.get("sample_count"), f"{label}.sample_count")
        == expected_sample_count
        == len(samples),
        f"{label}.sample_count differs",
    )
    instances = {int(sample["instance_seed"]) for sample in samples}
    batches = {int(sample["measurement_batch"]) for sample in samples}
    require(
        integer(aggregate.get("instance_count"), f"{label}.instance_count")
        == len(instances)
        == len(contract["instance_seeds"]),
        f"{label}.instance_count differs",
    )
    require(
        integer(
            aggregate.get("measurement_batch_count"),
            f"{label}.measurement_batch_count",
        )
        == len(batches)
        == len(contract["measurement_batches"]),
        f"{label}.measurement_batch_count differs",
    )
    regrets = [float(sample["signed_regret"]) for sample in samples]
    _same(
        finite(aggregate.get("median_regret"), f"{label}.median_regret"),
        _median(regrets),
        f"{label}.median_regret",
    )
    _same(
        finite(aggregate.get("p95_regret"), f"{label}.p95_regret"),
        _p95(regrets),
        f"{label}.p95_regret",
    )
    _validate_distribution(
        aggregate.get("regret_distribution"),
        regrets,
        f"{label}.regret_distribution",
        has_total=False,
    )
    runtimes = mapping(
        aggregate.get("absolute_runtime_ns"),
        f"{label}.absolute_runtime_ns",
    )
    throughputs = mapping(
        aggregate.get("throughput_gates_per_second"),
        f"{label}.throughput_gates_per_second",
    )
    for variant in EXPECTED_VARIANTS:
        runtime_values = [
            float(mapping(sample["runtime_ns"], "sample runtime")[variant])
            for sample in samples
        ]
        throughput_values = [
            float(
                mapping(sample["throughput_gates_per_second"], "sample throughput")[
                    variant
                ]
            )
            for sample in samples
        ]
        _validate_distribution(
            runtimes.get(variant),
            runtime_values,
            f"{label}.absolute_runtime_ns.{variant}",
            has_total=True,
        )
        _validate_distribution(
            throughputs.get(variant),
            throughput_values,
            f"{label}.throughput_gates_per_second.{variant}",
            has_total=False,
        )
    telemetry = mapping(
        aggregate.get("auto_telemetry"),
        f"{label}.auto_telemetry",
    )
    conversion_failures = sum(
        int(mapping(sample["auto_telemetry"], "sample auto telemetry")[
            "conversion_failures"
        ])
        for sample in samples
    )
    successful = [
        int(mapping(sample["auto_telemetry"], "sample auto telemetry")[
            "successful_conversions"
        ])
        for sample in samples
    ]
    require(
        integer(
            telemetry.get("conversion_failures"),
            f"{label}.auto_telemetry.conversion_failures",
        )
        == conversion_failures,
        f"{label} conversion failure count differs",
    )
    require(
        integer(
            telemetry.get("converted_run_count"),
            f"{label}.auto_telemetry.converted_run_count",
        )
        == sum(value > 0 for value in successful),
        f"{label} converted run count differs",
    )
    if version == 2:
        require(
            conversion_failures == 0
            and sum(successful) == 0
            and integer(
                telemetry.get("conversion_attempts"),
                f"{label}.auto_telemetry.conversion_attempts",
            )
            == 0
            and integer(
                telemetry.get("representation_conversions"),
                f"{label}.auto_telemetry.representation_conversions",
            )
            == 0,
            f"{label} calibration-free aggregate contains conversions",
        )
        selector = mapping(
            telemetry.get("selector"),
            f"{label}.auto_telemetry.selector",
        )
        require(
            selector.get("availability") == "available"
            and selector.get("selection_scope")
            == "once before wire layout and timed execution",
            f"{label} selector scope differs",
        )
        sample_selectors = [
            mapping(
                mapping(
                    sample["auto_telemetry"],
                    f"{label}.sample.auto_telemetry",
                ).get("selector"),
                f"{label}.sample.auto_telemetry.selector",
            )
            for sample in samples
        ]
        expected_backend_counts = dict(
            sorted(
                Counter(
                    str(item["selected_backend"])
                    for item in sample_selectors
                ).items()
            )
        )
        expected_layout_counts = dict(
            sorted(
                Counter(
                    str(item["selected_wire_layout"])
                    for item in sample_selectors
                ).items()
            )
        )
        backend_counts = mapping(
            selector.get("selected_backend_counts"),
            f"{label}.auto_telemetry.selector.selected_backend_counts",
        )
        layout_counts = mapping(
            selector.get("selected_wire_layout_counts"),
            (
                f"{label}.auto_telemetry.selector."
                "selected_wire_layout_counts"
            ),
        )
        require(
            backend_counts == expected_backend_counts
            and layout_counts == expected_layout_counts
            and set(backend_counts)
            <= {"block_sparse_cuda", "dense_cuquantum"}
            and set(layout_counts) <= {"planned", "identity"}
            and all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
                for value in (*backend_counts.values(), *layout_counts.values())
            ),
            f"{label} selected backend/layout counts differ from samples",
        )
        require(
            integer(
                selector.get("decision_count"),
                f"{label}.auto_telemetry.selector.decision_count",
            )
            == expected_sample_count
            and integer(
                selector.get("runtime_gate_selector_evaluations"),
                (
                    f"{label}.auto_telemetry.selector."
                    "runtime_gate_selector_evaluations"
                ),
            )
            == 0
            and integer(
                selector.get("scheduled_gate_count"),
                f"{label}.auto_telemetry.selector.scheduled_gate_count",
            )
            == sum(int(item["gate_count"]) for item in sample_selectors)
            and integer(
                selector.get("signed_monomial_gate_count"),
                (
                    f"{label}.auto_telemetry.selector."
                    "signed_monomial_gate_count"
                ),
            )
            == sum(
                int(item["signed_monomial_gate_count"])
                for item in sample_selectors
            ),
            f"{label} selector aggregate counts differ from samples",
        )
        selector_elapsed = [
            float(item["selector_elapsed_ns"]) for item in sample_selectors
        ]
        _validate_distribution(
            selector.get("selector_elapsed_ns"),
            selector_elapsed,
            f"{label}.auto_telemetry.selector.selector_elapsed_ns",
            has_total=True,
        )
        expected_ratio = math.fsum(selector_elapsed) / math.fsum(
            float(sample["runtime_ns"]["auto"]) for sample in samples
        )
        _same(
            finite(
                selector.get("selector_elapsed_over_auto_timed_elapsed"),
                (
                    f"{label}.auto_telemetry.selector."
                    "selector_elapsed_over_auto_timed_elapsed"
                ),
                minimum=0.0,
            ),
            expected_ratio,
            f"{label}.selector elapsed/runtime ratio",
        )
    return aggregate


def validate_summary(summary: object) -> dict[str, Any]:
    checked = mapping(summary, "summary")
    _reject_nonfinite_tree(checked)
    version = _summary_version(checked)
    contract = _campaign_contract(checked, version=version)
    _validate_source(checked, version=version, contract=contract)
    require(
        integer(checked.get("pair_count"), "pair_count", minimum=1)
        == contract["pair_count"],
        "summary does not contain exactly 100 pairs",
    )
    require(
        integer(checked.get("record_count"), "record_count", minimum=1)
        == contract["record_count"],
        "summary does not contain exactly 300 records",
    )
    raw_samples = sequence(checked.get("samples"), "samples")
    require(
        len(raw_samples) == contract["pair_count"],
        "summary does not contain exactly 100 samples",
    )
    samples = [
        _validate_sample(
            raw,
            index,
            version=version,
            contract=contract,
        )
        for index, raw in enumerate(raw_samples)
    ]
    pair_ids = {str(sample["pair_id"]) for sample in samples}
    require(
        len(pair_ids) == contract["pair_count"],
        "summary sample pair IDs are not unique",
    )
    if version == 2:
        contexts = {
            (
                str(sample["family"]),
                int(sample["instance_seed"]),
                int(sample["measurement_batch"]),
                int(sample["layout_seed"]),
                int(sample["system_replicate"]),
            )
            for sample in samples
        }
        expected_contexts = {
            (family, instance, batch, layout, replicate)
            for family in contract["families"]
            for instance in contract["instance_seeds"]
            for batch in contract["measurement_batches"]
            for layout in contract["layout_seeds"]
            for replicate in contract["system_replicates"]
        }
    else:
        contexts = {
            (
                str(sample["family"]),
                int(sample["instance_seed"]),
                int(sample["measurement_batch"]),
            )
            for sample in samples
        }
        expected_contexts = {
            (family, instance, batch)
            for family in contract["families"]
            for instance in contract["instance_seeds"]
            for batch in contract["measurement_batches"]
        }
    require(
        contexts == expected_contexts,
        "summary does not contain the complete four-family 5x5 design",
    )
    by_family_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_family_samples[str(sample["family"])].append(sample)

    raw_families = sequence(checked.get("families"), "families")
    require(
        len(raw_families) == len(contract["families"]),
        "summary must contain exactly four family aggregates",
    )
    families: dict[str, dict[str, Any]] = {}
    for index, raw_family in enumerate(raw_families):
        family = mapping(raw_family, f"families[{index}]")
        family_id = family.get("family")
        require(
            isinstance(family_id, str)
            and family_id in contract["families"]
            and family_id not in families,
            f"families[{index}].family is invalid or duplicated",
        )
        families[family_id] = _validate_aggregate(
            family,
            by_family_samples[family_id],
            f"families.{family_id}",
            expected_sample_count=contract["family_sample_count"],
            version=version,
            contract=contract,
        )
    require(
        set(families) == set(contract["families"]),
        "family aggregate coverage differs from preregistration",
    )
    overall = _validate_aggregate(
        checked.get("overall"),
        samples,
        "overall",
        expected_sample_count=contract["pair_count"],
        version=version,
        contract=contract,
    )

    correctness = mapping(checked.get("correctness"), "correctness")
    require(
        boolean(correctness.get("pass"), "correctness.pass"),
        "correctness did not pass",
    )
    limit = finite(
        correctness.get("declared_relative_l2_limit"),
        "correctness.declared_relative_l2_limit",
        minimum=0.0,
    )
    require(limit > 0.0, "correctness relative-L2 limit must be positive")
    replay_max = finite(
        correctness.get("maximum_correctness_replay_relative_l2"),
        "correctness.maximum_correctness_replay_relative_l2",
        minimum=0.0,
    )
    trace_max = finite(
        correctness.get("maximum_support_trace_replay_relative_l2"),
        "correctness.maximum_support_trace_replay_relative_l2",
        minimum=0.0,
    )
    require(
        replay_max <= limit and trace_max <= limit,
        "maximum relative-L2 exceeds the declared limit",
    )
    require(
        integer(
            correctness.get("correctness_replay_records"),
            "correctness.correctness_replay_records",
        )
        == contract["record_count"]
        and integer(
            correctness.get("support_trace_replay_records"),
            "correctness.support_trace_replay_records",
        )
        == contract["record_count"]
        and integer(
            correctness.get("triad_exact_support_digest_matches"),
            "correctness.triad_exact_support_digest_matches",
        )
        == contract["pair_count"]
        and integer(
            correctness.get("structural_false_zero_events"),
            "correctness.structural_false_zero_events",
        )
        == 0,
        "correctness coverage/counts are incomplete",
    )

    gate = mapping(checked.get("performance_gate"), "performance_gate")
    require(
        finite(gate.get("median_regret_limit"), "performance_gate.median_regret_limit")
        == 0.05
        and finite(
            gate.get("p95_regret_limit"),
            "performance_gate.p95_regret_limit",
        )
        == 0.10
        and integer(
            gate.get("minimum_instances"),
            "performance_gate.minimum_instances",
        )
        == 5
        and integer(
            gate.get("minimum_measurement_batches"),
            "performance_gate.minimum_measurement_batches",
        )
        == 5,
        "performance gate thresholds differ from preregistration",
    )
    coverage_pass = contexts == expected_contexts
    family_passes = {
        family: (
            float(families[family]["median_regret"]) <= 0.05
            and float(families[family]["p95_regret"]) <= 0.10
        )
        for family in contract["families"]
    }
    overall_pass = (
        float(overall["median_regret"]) <= 0.05
        and float(overall["p95_regret"]) <= 0.10
    )
    performance_pass = coverage_pass and overall_pass and all(family_passes.values())
    require(
        boolean(gate.get("coverage_pass"), "performance_gate.coverage_pass")
        == coverage_pass
        and boolean(
            gate.get("all_correctness_pass"),
            "performance_gate.all_correctness_pass",
        )
        and boolean(
            gate.get("overall_threshold_pass"),
            "performance_gate.overall_threshold_pass",
        )
        == overall_pass
        and boolean(
            gate.get("all_family_thresholds_pass"),
            "performance_gate.all_family_thresholds_pass",
        )
        == all(family_passes.values())
        and boolean(gate.get("pass"), "performance_gate.pass")
        == performance_pass
        and boolean(
            checked.get("performance_gate_pass"),
            "performance_gate_pass",
        )
        == performance_pass,
        "performance pass fields differ from recomputed metrics",
    )
    for family, expected_pass in family_passes.items():
        require(
            boolean(
                families[family].get("performance_threshold_pass"),
                f"families.{family}.performance_threshold_pass",
            )
            == expected_pass,
            f"{family} performance pass differs from recomputed metrics",
        )
    failed_families = [
        family
        for family in contract["families"]
        if not family_passes[family]
    ]
    require(
        sorted(sequence(gate.get("failed_families"), "performance_gate.failed_families"))
        == sorted(failed_families),
        "failed family list differs from recomputed metrics",
    )

    manifest_claim = boolean(
        checked.get("manifest_claim_eligible"),
        "manifest_claim_eligible",
    )
    qualification = checked.get("source_qualification")
    require(
        qualification in {"claim_eligible", "exploratory_only"}
        and not (manifest_claim and qualification != "claim_eligible"),
        "source qualification is inconsistent",
    )
    require(
        manifest_claim and qualification == "claim_eligible",
        "paper output requires a claim-eligible source",
    )
    promotion = boolean(
        checked.get("promotion_eligible"),
        "promotion_eligible",
    )
    require(
        promotion == (manifest_claim and performance_pass),
        "promotion decision differs from verified source and metrics",
    )
    reasons = sequence(checked.get("promotion_reasons"), "promotion_reasons")
    require(
        all(
            isinstance(reason, str)
            and bool(reason)
            and all(ord(character) >= 32 for character in reason)
            for reason in reasons
        ),
        "promotion reasons are malformed",
    )
    require(
        promotion or bool(reasons),
        "a non-promotion summary must state at least one reason",
    )
    if version == 2:
        _validate_v2_headline_and_selector_contract(
            checked,
            overall=overall,
            correctness=correctness,
        )
    return {
        **checked,
        "_validated_version": version,
        "_validated_contract": contract,
        "_validated_families": families,
        "_validated_overall": overall,
    }


def _format_fixed(value: float, places: int) -> str:
    checked = finite(value, "TeX numeric value")
    if abs(checked) < 0.5 * 10.0 ** (-places):
        checked = 0.0
    rendered = f"{checked:.{places}f}"
    require(SAFE_NUMBER.fullmatch(rendered) is not None, "unsafe TeX number")
    return rendered


def _latex_escape(value: str) -> str:
    escapes = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "#": r"\#",
        "$": r"\$",
        "%": r"\%",
        "&": r"\&",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
    return "".join(escapes.get(character, character) for character in value)


def _command(name: str, value: str) -> str:
    require(name.isalpha(), f"TeX command name is invalid: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def _render_aggregate(
    lines: list[str],
    prefix: str,
    aggregate: Mapping[str, Any],
    *,
    version: int,
) -> None:
    runtimes = mapping(
        aggregate.get("absolute_runtime_ns"),
        f"{prefix}.absolute_runtime_ns",
    )
    throughputs = mapping(
        aggregate.get("throughput_gates_per_second"),
        f"{prefix}.throughput_gates_per_second",
    )
    for variant in EXPECTED_VARIANTS:
        variant_name = VARIANT_MACRO_NAMES[variant]
        runtime = mapping(runtimes.get(variant), f"{prefix}.{variant}.runtime")
        throughput = mapping(
            throughputs.get(variant),
            f"{prefix}.{variant}.throughput",
        )
        lines.append(
            _command(
                f"AutoPolicy{prefix}{variant_name}RuntimeMs",
                _format_fixed(
                    finite(runtime.get("median"), f"{prefix}.{variant}.runtime.median")
                    / 1.0e6,
                    6,
                ),
            )
        )
        lines.append(
            _command(
                f"AutoPolicy{prefix}{variant_name}ThroughputKGatePerSecond",
                _format_fixed(
                    finite(
                        throughput.get("median"),
                        f"{prefix}.{variant}.throughput.median",
                    )
                    / 1.0e3,
                    3,
                ),
            )
        )
        lines.append(
            _command(
                f"AutoPolicy{prefix}{variant_name}ThroughputMGatePerSecond",
                _format_fixed(
                    finite(
                        throughput.get("median"),
                        f"{prefix}.{variant}.throughput.median",
                    )
                    / 1.0e6,
                    6,
                ),
            )
        )
    for public_name, variant in (
        ("Automatic", "auto"),
        ("CuStateVec", "dense"),
    ):
        runtime = mapping(
            runtimes.get(variant),
            f"{prefix}.{variant}.runtime",
        )
        throughput = mapping(
            throughputs.get(variant),
            f"{prefix}.{variant}.throughput",
        )
        lines.extend(
            [
                _command(
                    f"AutoPolicy{prefix}{public_name}RuntimeMs",
                    _format_fixed(
                        finite(
                            runtime.get("median"),
                            f"{prefix}.{variant}.runtime.median",
                        )
                        / 1.0e6,
                        6,
                    ),
                ),
                _command(
                    (
                        f"AutoPolicy{prefix}{public_name}"
                        "ThroughputMGatePerSecond"
                    ),
                    _format_fixed(
                        finite(
                            throughput.get("median"),
                            f"{prefix}.{variant}.throughput.median",
                        )
                        / 1.0e6,
                        6,
                    ),
                ),
            ]
        )
    lines.extend(
        [
            _command(
                f"AutoPolicy{prefix}MedianRuntimeGapPercent",
                _format_fixed(
                    finite(
                        aggregate.get("median_regret"),
                        f"{prefix}.median_regret",
                    )
                    * 100.0,
                    3,
                ),
            ),
            _command(
                f"AutoPolicy{prefix}PninetyfiveRuntimeGapPercent",
                _format_fixed(
                    finite(
                        aggregate.get("p95_regret"),
                        f"{prefix}.p95_regret",
                    )
                    * 100.0,
                    3,
                ),
            ),
            _command(
                f"AutoPolicy{prefix}SampleCount",
                str(integer(aggregate.get("sample_count"), f"{prefix}.sample_count")),
            ),
            _command(
                f"AutoPolicy{prefix}InstanceCount",
                str(integer(aggregate.get("instance_count"), f"{prefix}.instance_count")),
            ),
            _command(
                f"AutoPolicy{prefix}MeasurementBatchCount",
                str(
                    integer(
                        aggregate.get("measurement_batch_count"),
                        f"{prefix}.measurement_batch_count",
                    )
                ),
            ),
        ]
    )
    telemetry = mapping(
        aggregate.get("auto_telemetry"),
        f"{prefix}.auto_telemetry",
    )
    if version == 2:
        selector = mapping(
            telemetry.get("selector"),
            f"{prefix}.auto_telemetry.selector",
        )
        backend_counts = mapping(
            selector.get("selected_backend_counts"),
            f"{prefix}.selector.selected_backend_counts",
        )
        layout_counts = mapping(
            selector.get("selected_wire_layout_counts"),
            f"{prefix}.selector.selected_wire_layout_counts",
        )
        lines.extend(
            [
                _command(
                    f"AutoPolicy{prefix}SelectedSparseBackendCount",
                    str(int(backend_counts.get("block_sparse_cuda", 0))),
                ),
                _command(
                    f"AutoPolicy{prefix}SelectedDenseBackendCount",
                    str(int(backend_counts.get("dense_cuquantum", 0))),
                ),
                _command(
                    f"AutoPolicy{prefix}SelectedPlannedLayoutCount",
                    str(int(layout_counts.get("planned", 0))),
                ),
                _command(
                    f"AutoPolicy{prefix}SelectedIdentityLayoutCount",
                    str(int(layout_counts.get("identity", 0))),
                ),
                _command(
                    f"AutoPolicy{prefix}RuntimeGateSelectorEvaluationCount",
                    str(
                        integer(
                            selector.get(
                                "runtime_gate_selector_evaluations"
                            ),
                            (
                                f"{prefix}.selector."
                                "runtime_gate_selector_evaluations"
                            ),
                        )
                    ),
                ),
            ]
        )
    lines.extend(
        [
            _command(
                f"AutoPolicy{prefix}ConvertedRunCount",
                str(
                    integer(
                        telemetry.get("converted_run_count"),
                        f"{prefix}.auto_telemetry.converted_run_count",
                    )
                ),
            ),
            _command(
                f"AutoPolicy{prefix}ConversionFailureCount",
                str(
                    integer(
                        telemetry.get("conversion_failures"),
                        f"{prefix}.auto_telemetry.conversion_failures",
                    )
                ),
            ),
        ]
    )


def render(summary: object, input_sha256: str) -> str:
    require(
        RAW_SHA256.fullmatch(input_sha256) is not None,
        "input summary SHA-256 is invalid",
    )
    checked = validate_summary(summary)
    version = integer(
        checked["_validated_version"],
        "validated summary version",
        minimum=1,
    )
    contract = mapping(
        checked["_validated_contract"],
        "validated campaign contract",
    )
    families = mapping(checked["_validated_families"], "validated families")
    overall = mapping(checked["_validated_overall"], "validated overall")
    gate = mapping(checked["performance_gate"], "performance_gate")
    correctness = mapping(checked["correctness"], "correctness")
    promotion = bool(checked["promotion_eligible"])
    reasons = [str(reason) for reason in checked["promotion_reasons"]]
    lines = [
        "% Generated by scripts/generate_auto_policy_confirmation_tex.py.",
        "% Verified final Jetson auto-policy evidence; do not edit.",
        f"% Input summary SHA-256: {input_sha256}",
        _command("AutoPolicySummarySha", input_sha256),
        _command("AutoPolicySummarySchemaVersion", str(version)),
        _command(
            "AutoPolicyRuntimeIncludesTransformationPreprocessing",
            "1" if version == 2 else "0",
        ),
        _command("AutoPolicyPromotionEligible", "1" if promotion else "0"),
        _command("AutoPolicyPromotionDecision", "PROMOTE" if promotion else "HOLD"),
        _command(
            "AutoPolicyPerformanceGatePass",
            "1" if checked["performance_gate_pass"] else "0",
        ),
        _command(
            "AutoPolicyCorrectnessPass",
            "1" if correctness["pass"] else "0",
        ),
        _command(
            "AutoPolicyCoveragePass",
            "1" if gate["coverage_pass"] else "0",
        ),
        _command(
            "AutoPolicyAllFamilyThresholdsPass",
            "1" if gate["all_family_thresholds_pass"] else "0",
        ),
        _command("AutoPolicyPromotionReasonCount", str(len(reasons))),
        _command(
            "AutoPolicyPromotionReasons",
            _latex_escape("; ".join(reasons) if reasons else "none"),
        ),
        _command("AutoPolicyPairCount", str(checked["pair_count"])),
        _command("AutoPolicyRecordCount", str(checked["record_count"])),
        _command(
            "AutoPolicyInstanceCount",
            str(len(contract["instance_seeds"])),
        ),
        _command(
            "AutoPolicyMeasurementBatchCount",
            str(len(contract["measurement_batches"])),
        ),
    ]
    if version == 2:
        selector_contract = mapping(
            checked["selector_contract"],
            "selector_contract",
        )
        lines.extend(
            [
                _command("AutoPolicyCalibrationRequired", "0"),
                _command(
                    "AutoPolicyCalibrationArtifactInventoryCount",
                    str(
                        integer(
                            selector_contract[
                                "calibration_artifact_inventory_count"
                            ],
                            (
                                "selector_contract."
                                "calibration_artifact_inventory_count"
                            ),
                        )
                    ),
                ),
                _command(
                    "AutoPolicyCalibrationArtifactInventorySha",
                    str(
                        selector_contract[
                            "calibration_artifact_inventory_sha256"
                        ]
                    ),
                ),
            ]
        )
    _render_aggregate(lines, "Overall", overall, version=version)
    for family in EXPECTED_FAMILIES:
        prefix = FAMILY_MACRO_NAMES[family]
        family_aggregate = mapping(families[family], f"families.{family}")
        lines.append(
            _command(
                f"AutoPolicy{prefix}PerformancePass",
                "1" if family_aggregate["performance_threshold_pass"] else "0",
            )
        )
        _render_aggregate(
            lines,
            prefix,
            family_aggregate,
            version=version,
        )
    replay_max = finite(
        correctness["maximum_correctness_replay_relative_l2"],
        "correctness replay maximum",
    )
    trace_max = finite(
        correctness["maximum_support_trace_replay_relative_l2"],
        "support trace maximum",
    )
    lines.extend(
        [
            _command(
                "AutoPolicyCorrectnessReplayRecordCount",
                str(correctness["correctness_replay_records"]),
            ),
            _command(
                "AutoPolicySupportTraceReplayRecordCount",
                str(correctness["support_trace_replay_records"]),
            ),
            _command(
                "AutoPolicyExactSupportDigestMatchCount",
                str(correctness["triad_exact_support_digest_matches"]),
            ),
            _command(
                "AutoPolicyStructuralFalseZeroCount",
                str(correctness["structural_false_zero_events"]),
            ),
            _command(
                "AutoPolicyMaxCorrectnessReplayRelativeLTwo",
                _format_fixed(replay_max, 12),
            ),
            _command(
                "AutoPolicyMaxSupportTraceReplayRelativeLTwo",
                _format_fixed(trace_max, 12),
            ),
            _command(
                "AutoPolicyMaxRelativeLTwo",
                _format_fixed(max(replay_max, trace_max), 12),
            ),
            _command(
                "AutoPolicyRelativeLTwoLimit",
                _format_fixed(
                    finite(
                        correctness["declared_relative_l2_limit"],
                        "relative-L2 limit",
                    ),
                    12,
                ),
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _reject_constant(token: str) -> None:
    raise ValueError(f"summary JSON contains non-finite constant {token}")


def load_summary(path: Path) -> tuple[dict[str, Any], str]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    decoded = payload.decode("utf-8")
    value = json.loads(decoded, parse_constant=_reject_constant)
    require(isinstance(value, dict), "summary root must be an object")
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
    rendered = render(summary, digest)
    write_atomic(arguments.output, rendered)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
