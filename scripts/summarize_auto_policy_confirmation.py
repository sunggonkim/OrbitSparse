#!/usr/bin/env python3
"""Validate and summarize the final three-way Jetson auto-policy campaign.

This processor is intentionally separate from the two-way Paper-A
confirmation processor.  The calibrated v1 profile observes
``timed.elapsed_ns``.  The calibration-free v2 profile observes
``timed.elapsed_ns_including_transformation_preprocessing`` so the pre-run
selector and schedule/layout transformation are charged.  For each sealed
triad, the measured oracle is the minimum of the forced-dense and
forced-certificate observations, and signed regret is ``auto / oracle - 1``
without truncation.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from confirmation_schedule import build_schedule
    from summarize_paper_a_confirmation import (
        bootstrap_crossed_median,
        median,
    )
except ModuleNotFoundError:  # pragma: no cover - package-style import fallback
    from scripts.confirmation_schedule import build_schedule  # type: ignore
    from scripts.summarize_paper_a_confirmation import (  # type: ignore
        bootstrap_crossed_median,
        median,
    )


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
SOURCE_EXPERIMENT = "jetson-paper-a-confirmation"
EXPECTED_VARIANTS = frozenset({"dense", "certificate", "auto"})
EXPECTED_VARIANT_ORDER = ("dense", "certificate", "auto")
EXPECTED_FAMILIES = ("reversible", "hybrid", "qft", "adverse")
EXPECTED_INSTANCE_SEEDS = (3079, 6151, 12289, 24593, 49157)
EXPECTED_LAYOUT_SEEDS = (31,)
EXPECTED_SYSTEM_REPLICATES = (0,)
EXPECTED_THERMAL_BLOCKS = (0, 1, 2, 3, 4)
EXPECTED_CAMPAIGN_SEED = 20260729
EXPECTED_PAIR_COUNT = 100
EXPECTED_RECORD_COUNT = EXPECTED_PAIR_COUNT * len(EXPECTED_VARIANTS)
AUTO_POLICY_PROFILE_V1 = "jetson-q18-auto-policy-heldout-v1"
AUTO_POLICY_PROFILE_V2 = "jetson-q18-auto-policy-heldout-v2"
AUTO_PLAN_BACKEND = "auto_cuda_cuquantum_plan"
AUTO_PLAN_CONTROLLER_KIND = "pre_run_registered_gate_mix_v1"
AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS = (
    3079,
    6151,
    12289,
    24593,
    49157,
)
AUTO_PLAN_SELECTOR_SOURCE_PATH = "apps/sparseq_run.cpp"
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
CAMPAIGN_POLICY_HISTORY = "jetson-paper-a-confirmation-execution-policy-v2"
EXECUTION_POLICY_DIGEST_SCOPE = (
    "complete_cli_state_evolution_policy_v3_observer_choices_excluded"
)
OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE = (
    "complete_cli_observer_evidence_policy_v1_sync_export_trace_choices"
)
EXPECTED_FAMILY_GEOMETRY = (
    {
        "id": "reversible",
        "builtin": "affine-reversible",
        "qubits": 18,
        "depth": 256,
        "active_qubits": 0,
        "epochs": 0,
        "block_bits": 0,
    },
    {
        "id": "hybrid",
        "builtin": "monomial-local-mixing-hybrid",
        "qubits": 18,
        "depth": 64,
        "active_qubits": 6,
        "epochs": 4,
        "block_bits": 10,
    },
    {
        "id": "qft",
        "builtin": "qft-seeded",
        "qubits": 18,
        "depth": 0,
        "active_qubits": 0,
        "epochs": 0,
        "block_bits": 10,
    },
    {
        "id": "adverse",
        "builtin": "random",
        "qubits": 18,
        "depth": 80,
        "active_qubits": 0,
        "epochs": 0,
        "block_bits": 10,
    },
)
EXPECTED_VARIANT_CONFIGS = (
    {
        "id": "dense",
        "backend": "dense_cuquantum",
        "wire_layout": "identity",
        "certified_support": False,
        "deferred_monomial_epoch": False,
        "affine_phase_compiler": False,
        "block_phase_frame": False,
        "active_id_orbit_planner": False,
        "sorted_inverse_publication_fast_path": False,
        "external_diagonal_support_fast_path": False,
    },
    {
        "id": "certificate",
        "backend": "block_sparse_cuda",
        "wire_layout": "planned",
        "certified_support": True,
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": True,
        "block_phase_frame": True,
        "active_id_orbit_planner": True,
        "sorted_inverse_publication_fast_path": True,
        "external_diagonal_support_fast_path": True,
    },
    {
        "id": "auto",
        "backend": "auto_cuda_cuquantum_portfolio",
        "wire_layout": "planned",
        "certified_support": True,
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": True,
        "block_phase_frame": True,
        "active_id_orbit_planner": True,
        "sorted_inverse_publication_fast_path": True,
        "external_diagonal_support_fast_path": True,
        "calibration_template": (
            "data/processed/jetson/auto-policy-confirmation/calibrations/"
            "{family}/{effective_seed}/{trace_mode}/portfolio.json"
        ),
    },
)

EXPECTED_VARIANT_CONFIGS_V2 = (
    EXPECTED_VARIANT_CONFIGS[0],
    EXPECTED_VARIANT_CONFIGS[1],
    {
        "id": "auto",
        "backend": AUTO_PLAN_BACKEND,
        "wire_layout": "automatic",
        "certified_support": True,
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": True,
        "block_phase_frame": True,
        "active_id_orbit_planner": True,
        "sorted_inverse_publication_fast_path": True,
        "external_diagonal_support_fast_path": True,
    },
)
ARM_PERMUTATIONS = tuple(
    itertools.permutations(("dense", "certificate", "auto"))
)
CORRECTNESS_RELATIVE_L2_LIMIT = 1.0e-5
MEDIAN_REGRET_LIMIT = 0.05
P95_REGRET_LIMIT = 0.10
MINIMUM_INSTANCES = 5
MINIMUM_MEASUREMENT_BATCHES = 5
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0x4155544F

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_RAW_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CALIBRATION_DIGEST = re.compile(r"^fnv1a64:[0-9a-f]{16}$")
_FULL_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_SHORT_GIT_SHA = re.compile(r"^[0-9a-f]{12}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _repository_source_git_head(repository_root: Path) -> str:
    """Independently resolve the exact source commit being verified."""

    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=repository_root,
        text=True,
        capture_output=True,
        check=False,
    )
    head = completed.stdout.strip()
    _require(
        completed.returncode == 0
        and _FULL_GIT_SHA.fullmatch(head) is not None,
        "cannot resolve the frozen campaign source git HEAD",
    )
    return head


def _validate_record_git_shas(
    records: Sequence[Mapping[str, Any]],
    source_git_head: object,
) -> str:
    """Bind every execution role to the manifest's full source commit."""

    _require(
        isinstance(source_git_head, str)
        and _FULL_GIT_SHA.fullmatch(source_git_head) is not None,
        "manifest source_git_head is missing or invalid",
    )
    expected_short = source_git_head[:12]
    for index, item in enumerate(records):
        for role, field in (
            ("timed", "timed"),
            ("correctness_replay", "replay"),
            ("support_trace_replay", "trace_replay"),
        ):
            execution = item.get(field)
            embedded = (
                execution.get("git_sha")
                if isinstance(execution, Mapping)
                else None
            )
            _require(
                isinstance(embedded, str)
                and _SHORT_GIT_SHA.fullmatch(embedded) is not None
                and embedded == expected_short,
                f"record[{index}] {role} git_sha differs from source HEAD",
            )
    return source_git_head


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _same_json_type_and_value(actual: object, expected: object) -> bool:
    """Compare JSON values without Python's bool/int/float coercions."""

    try:
        return _canonical_bytes(actual) == _canonical_bytes(expected)
    except (TypeError, ValueError):
        return False


def _auto_policy_profile(config: Mapping[str, Any]) -> str:
    campaign = config.get("auto_policy_campaign")
    _require(
        isinstance(campaign, dict),
        "config auto_policy_campaign is missing",
    )
    profile = campaign.get("profile")
    _require(
        profile in {AUTO_POLICY_PROFILE_V1, AUTO_POLICY_PROFILE_V2},
        "config auto-policy profile is unsupported",
    )
    return str(profile)


def _uses_auto_plan_selector(config: Mapping[str, Any]) -> bool:
    return _auto_policy_profile(config) == AUTO_POLICY_PROFILE_V2


def _timing_source_field(config: Mapping[str, Any]) -> str:
    return (
        "elapsed_ns_including_transformation_preprocessing"
        if _uses_auto_plan_selector(config)
        else "elapsed_ns"
    )


def _integer_axis(
    config: Mapping[str, Any],
    key: str,
    *,
    minimum_length: int = 1,
) -> tuple[int, ...]:
    value = config.get(key)
    _require(
        isinstance(value, list)
        and len(value) >= minimum_length
        and all(type(item) is int and item >= 0 for item in value),
        f"config.{key} must be an integer sequence with nonnegative values",
    )
    checked = tuple(int(item) for item in value)
    _require(
        len(set(checked)) == len(checked),
        f"config.{key} contains duplicate values",
    )
    return checked


def _campaign_axes(
    config: Mapping[str, Any],
) -> tuple[
    tuple[str, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]:
    families = config.get("families")
    _require(
        isinstance(families, list)
        and all(
            isinstance(family, dict)
            and isinstance(family.get("id"), str)
            and bool(family["id"])
            for family in families
        ),
        "config families are invalid",
    )
    family_ids = tuple(str(family["id"]) for family in families)
    _require(
        len(set(family_ids)) == len(family_ids),
        "config contains duplicate family identifiers",
    )
    return (
        family_ids,
        _integer_axis(config, "instance_seeds"),
        _integer_axis(config, "layout_seeds"),
        _integer_axis(config, "system_replicates"),
        _integer_axis(config, "thermal_blocks"),
    )


def _campaign_counts(config: Mapping[str, Any]) -> tuple[int, int]:
    (
        families,
        instance_seeds,
        layout_seeds,
        system_replicates,
        thermal_blocks,
    ) = _campaign_axes(config)
    pair_count = (
        len(families)
        * len(instance_seeds)
        * len(layout_seeds)
        * len(system_replicates)
        * len(thermal_blocks)
    )
    return pair_count, pair_count * len(EXPECTED_VARIANTS)


def _auto_plan_selector_policy_digest() -> str:
    return "sha256:" + hashlib.sha256(
        _canonical_bytes(AUTO_PLAN_SELECTOR_POLICY)
    ).hexdigest()


def _exact_integer_sequence(
    value: object,
    expected: Sequence[int],
    *,
    label: str,
) -> tuple[int, ...]:
    _require(
        isinstance(value, list) and len(value) == len(expected),
        f"{label} must be the exact preregistered integer sequence",
    )
    checked = tuple(
        _integer(item, f"{label}[{index}]")
        for index, item in enumerate(value)
    )
    _require(
        checked == tuple(expected),
        f"{label} differs from preregistration",
    )
    return checked


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fnv1a64(path: Path) -> str:
    value = 14695981039346656037
    prime = 1099511628211
    mask = (1 << 64) - 1
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            for byte in chunk:
                value ^= byte
                value = (value * prime) & mask
    return f"fnv1a64:{value:016x}"


def _effective_seed(
    *,
    instance_seed: int,
    layout_seed: int,
    family_id: str,
) -> int:
    digest = hashlib.sha256(
        _canonical_bytes(
            {
                "schema": "paper-a-confirmation-seed-v1",
                "instance_seed": instance_seed,
                "layout_seed": layout_seed,
                "family": family_id,
            }
        )
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _campaign_policy_digest(config: Mapping[str, Any]) -> str:
    envelope = {
        "history": CAMPAIGN_POLICY_HISTORY,
        "config": config,
    }
    return "sha256:" + hashlib.sha256(
        _canonical_bytes(envelope)
    ).hexdigest()


def _validate_preregistered_config_v1(
    config: Mapping[str, Any],
) -> None:
    _require(
        type(config.get("schema_version")) is int
        and config.get("schema_version") == 2
        and config.get("experiment") == SOURCE_EXPERIMENT
        and config.get("confirmation_only") is True
        and config.get("screening_only") is not True,
        "config is not the preregistered confirmation schema",
    )
    _require(
        config.get("precision") == "fp32"
        and config.get("numerical_contract") == "accumulated-v1"
        and type(config.get("block_bits")) is int
        and config.get("block_bits") == 10
        and config.get("platform_profile")
        == "configs/platforms/jetson-thor.json"
        and config.get("power_profile_label")
        == "jetson-thor-maxn-locked"
        and _same_json_type_and_value(
            config.get("timer_external_trace_replay"),
            {
                "trace_orbit_activity": True,
                "trace_nonzero_amplitudes": True,
            },
        ),
        "config numerical/platform/trace contract differs from preregistration",
    )
    instance_seeds = _exact_integer_sequence(
        config.get("instance_seeds"),
        EXPECTED_INSTANCE_SEEDS,
        label="config.instance_seeds",
    )
    layout_seeds = _exact_integer_sequence(
        config.get("layout_seeds"),
        EXPECTED_LAYOUT_SEEDS,
        label="config.layout_seeds",
    )
    system_replicates = _exact_integer_sequence(
        config.get("system_replicates"),
        EXPECTED_SYSTEM_REPLICATES,
        label="config.system_replicates",
    )
    thermal_blocks = _exact_integer_sequence(
        config.get("thermal_blocks"),
        EXPECTED_THERMAL_BLOCKS,
        label="config.thermal_blocks",
    )
    _require(
        instance_seeds == EXPECTED_INSTANCE_SEEDS
        and layout_seeds == EXPECTED_LAYOUT_SEEDS
        and system_replicates == EXPECTED_SYSTEM_REPLICATES
        and thermal_blocks == EXPECTED_THERMAL_BLOCKS
        and type(config.get("campaign_seed")) is int
        and config.get("campaign_seed") == EXPECTED_CAMPAIGN_SEED,
        "config axes differ from the preregistered 100-pair design",
    )
    _require(
        _same_json_type_and_value(
            config.get("families"), list(EXPECTED_FAMILY_GEOMETRY)
        ),
        "config families differ from the preregistered four-family design",
    )
    _require(
        _same_json_type_and_value(
            config.get("variants"), list(EXPECTED_VARIANT_CONFIGS)
        ),
        "config variant policies differ from preregistration",
    )
    auto_campaign = config.get("auto_policy_campaign")
    _require(
        isinstance(auto_campaign, dict)
        and auto_campaign.get("profile")
        == AUTO_POLICY_PROFILE_V1
        and type(auto_campaign.get("measurement_batches_per_instance"))
        is int
        and auto_campaign.get("measurement_batches_per_instance") == 5
        and auto_campaign.get("timed_arm_schedule")
        == "balanced-contiguous-triads-v1"
        and auto_campaign.get("reference_confirmation_config")
        == "configs/experiments/jetson-paper-a-confirmation.json"
        and _same_json_type_and_value(
            auto_campaign.get("reference_confirmation_instance_seeds"),
            [41, 97, 193, 389, 769],
        )
        and _same_json_type_and_value(
            auto_campaign.get("calibration_training_seeds"),
            [70001, 70101],
        )
        and auto_campaign.get("calibration_training_suite")
        == "frozen-q18-b0-b10-boundary-contexts-v1"
        and _same_json_type_and_value(
            auto_campaign.get("calibration_sampling_protocol"),
            {
                "warmups_per_case": 10,
                "samples_per_case": 100,
                "backend_order": "mirrored",
                "density_order": "seeded-permutation",
            },
        )
        and _same_json_type_and_value(
            auto_campaign.get("preregistered_family_semantic_updates"),
            {
                "qft": {
                    "reference_builtin": "qft",
                    "heldout_builtin": "qft-seeded",
                    "rationale": (
                        "seeded computational-basis preparation followed by "
                        "canonical QFT; required so each held-out seed denotes "
                        "a distinct circuit"
                    ),
                }
            },
        ),
        "config auto-policy protocol differs from preregistration",
    )


def _validate_preregistered_config_v2(
    config: Mapping[str, Any],
) -> None:
    _require(
        type(config.get("schema_version")) is int
        and config.get("schema_version") == 2
        and config.get("experiment") == SOURCE_EXPERIMENT
        and config.get("confirmation_only") is True
        and config.get("screening_only") is not True,
        "config is not the preregistered confirmation schema",
    )
    _require(
        config.get("precision") == "fp32"
        and config.get("numerical_contract") == "accumulated-v1"
        and type(config.get("block_bits")) is int
        and config.get("block_bits") == 10
        and config.get("platform_profile")
        == "configs/platforms/jetson-thor.json"
        and config.get("power_profile_label")
        == "jetson-thor-maxn-locked"
        and _same_json_type_and_value(
            config.get("timer_external_trace_replay"),
            {
                "trace_orbit_activity": True,
                "trace_nonzero_amplitudes": True,
            },
        ),
        "config numerical/platform/trace contract differs from preregistration",
    )
    (
        families,
        instance_seeds,
        layout_seeds,
        system_replicates,
        thermal_blocks,
    ) = _campaign_axes(config)
    _require(
        families == EXPECTED_FAMILIES
        and len(instance_seeds) == 5
        and layout_seeds == EXPECTED_LAYOUT_SEEDS
        and system_replicates == EXPECTED_SYSTEM_REPLICATES
        and thermal_blocks == EXPECTED_THERMAL_BLOCKS
        and type(config.get("campaign_seed")) is int
        and not isinstance(config.get("campaign_seed"), bool),
        "config axes differ from the frozen 100-pair held-out design",
    )
    _require(
        _same_json_type_and_value(
            config.get("families"), list(EXPECTED_FAMILY_GEOMETRY)
        ),
        "config families differ from the preregistered four-family design",
    )
    _require(
        _same_json_type_and_value(
            config.get("variants"), list(EXPECTED_VARIANT_CONFIGS_V2)
        ),
        "config variant policies differ from the calibration-free "
        "preregistration",
    )
    auto_campaign = config.get("auto_policy_campaign")
    expected_campaign_fields = {
        "profile",
        "reference_confirmation_config",
        "reference_confirmation_instance_seeds",
        "development_instance_seeds",
        "development_frozen_before_heldout",
        "selector_policy",
        "selector_threshold_numerator",
        "selector_threshold_denominator",
        "measurement_batches_per_instance",
        "timed_arm_schedule",
    }
    _require(
        isinstance(auto_campaign, dict)
        and set(auto_campaign) == expected_campaign_fields
        and auto_campaign.get("profile") == AUTO_POLICY_PROFILE_V2
        and type(auto_campaign.get("measurement_batches_per_instance"))
        is int
        and auto_campaign.get("measurement_batches_per_instance") == 5
        and auto_campaign.get("timed_arm_schedule")
        == "balanced-contiguous-triads-v1"
        and isinstance(
            auto_campaign.get("reference_confirmation_config"), str
        )
        and bool(auto_campaign.get("reference_confirmation_config"))
        and _same_json_type_and_value(
            auto_campaign.get("reference_confirmation_instance_seeds"),
            list(AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS),
        )
        and _same_json_type_and_value(
            auto_campaign.get("development_instance_seeds"),
            list(AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS),
        )
        and auto_campaign.get("development_frozen_before_heldout") is True
        and auto_campaign.get("selector_policy")
        == AUTO_PLAN_CONTROLLER_KIND
        and type(auto_campaign.get("selector_threshold_numerator")) is int
        and auto_campaign.get("selector_threshold_numerator") == 1
        and type(auto_campaign.get("selector_threshold_denominator")) is int
        and auto_campaign.get("selector_threshold_denominator") == 2,
        "config calibration-free auto-policy protocol differs from "
        "preregistration",
    )
    reference_seeds = AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS
    development_seeds = set(AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS)
    heldout_effective = {
        _effective_seed(
            instance_seed=instance_seed,
            layout_seed=layout_seed,
            family_id=family,
        )
        for instance_seed in instance_seeds
        for layout_seed in layout_seeds
        for family in families
    }
    development_effective = {
        _effective_seed(
            instance_seed=instance_seed,
            layout_seed=layout_seed,
            family_id=family,
        )
        for instance_seed in AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS
        for layout_seed in layout_seeds
        for family in families
    }
    _require(
        set(instance_seeds).isdisjoint(reference_seeds)
        and set(instance_seeds).isdisjoint(development_seeds)
        and heldout_effective.isdisjoint(development_seeds)
        and set(instance_seeds).isdisjoint(development_effective)
        and heldout_effective.isdisjoint(development_effective),
        "calibration-free held-out seeds overlap development/reference axes",
    )
    pair_count, record_count = _campaign_counts(config)
    _require(
        pair_count == EXPECTED_PAIR_COUNT
        and record_count == EXPECTED_RECORD_COUNT,
        "calibration-free held-out axes do not define 100 triads",
    )


def _validate_preregistered_config(
    config: Mapping[str, Any],
) -> None:
    profile = _auto_policy_profile(config)
    if profile == AUTO_POLICY_PROFILE_V1:
        _validate_preregistered_config_v1(config)
    else:
        _validate_preregistered_config_v2(config)


def _expected_schedule(
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    _validate_preregistered_config(config)
    schedule = build_schedule(
        instance_seeds=config["instance_seeds"],
        layout_seeds=config["layout_seeds"],
        system_replicates=config["system_replicates"],
        thermal_blocks=config["thermal_blocks"],
        cells=config["families"],
        variants=[variant["id"] for variant in config["variants"]],
        campaign_seed=int(config["campaign_seed"]),
        balanced_contiguous_variants=True,
    )
    policy_digest = _campaign_policy_digest(config)
    for task in schedule:
        task["campaign_policy_history"] = CAMPAIGN_POLICY_HISTORY
        task["campaign_policy_digest"] = policy_digest
        task["effective_seed"] = _effective_seed(
            instance_seed=int(task["instance_seed"]),
            layout_seed=int(task["layout_seed"]),
            family_id=str(task["cell_id"]),
        )
    _, expected_record_count = _campaign_counts(config)
    _require(
        len(schedule) == expected_record_count,
        "reconstructed schedule does not contain the preregistered timed arms",
    )
    return schedule


def _schedule_sha256(schedule: Sequence[Mapping[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in schedule:
        digest.update(_canonical_bytes(row))
        digest.update(b"\n")
    return digest.hexdigest()


def _integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
) -> int:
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
        type(value) is float,
        f"{label} must be a finite float",
    )
    result = value
    _require(math.isfinite(result), f"{label} must be a finite float")
    if minimum is not None:
        _require(result >= minimum, f"{label} must be >= {minimum}")
    return result


def _positive(value: object, label: str) -> float:
    result = _finite(value, label)
    _require(result > 0.0, f"{label} must be positive")
    return result


def _identifier(value: object, label: str) -> str:
    _require(
        isinstance(value, str) and bool(value),
        f"{label} must be a non-empty string",
    )
    return value


def _sha256_digest(value: object, label: str) -> str:
    _require(
        isinstance(value, str) and _SHA256.fullmatch(value) is not None,
        f"{label} must be a schema-valid SHA-256 digest",
    )
    return value


def _calibration_digest(value: object, label: str) -> str:
    _require(
        isinstance(value, str)
        and _CALIBRATION_DIGEST.fullmatch(value) is not None,
        f"{label} must be a schema-valid calibration digest",
    )
    return value


def _require_keys(
    value: Mapping[str, Any],
    keys: Iterable[str],
    *,
    context: str,
) -> None:
    missing = sorted(set(keys) - set(value))
    _require(
        not missing,
        f"{context} is missing mandatory fields: {', '.join(missing)}",
    )


def _nearest_rank(values: Iterable[float], probability: float) -> float:
    checked = sorted(values)
    _require(bool(checked), "nearest-rank percentile input is empty")
    _require(
        0.0 < probability <= 1.0,
        "nearest-rank probability must be in (0, 1]",
    )
    rank = max(1, math.ceil(probability * len(checked)))
    return checked[rank - 1]


def _mean(values: Sequence[float]) -> float:
    _require(bool(values), "mean input is empty")
    return math.fsum(values) / len(values)


def _distribution(values: Iterable[float]) -> dict[str, float | int | str]:
    checked = list(values)
    _require(bool(checked), "distribution input is empty")
    _require(
        all(
            type(value) is float and math.isfinite(value)
            for value in checked
        ),
        "distribution input must contain only finite floats",
    )
    return {
        "count": len(checked),
        "minimum": min(checked),
        "median": median(checked),
        "p95": _nearest_rank(checked, 0.95),
        "maximum": max(checked),
        "mean": _mean(checked),
        "p95_method": "nearest_rank",
    }


def _execution_semantics(
    execution: object,
    *,
    context: str,
) -> dict[str, Any]:
    _require(isinstance(execution, dict), f"{context} is missing")
    _require(execution.get("status") == "PASS", f"{context} did not pass")
    qubits = _integer(execution.get("qubits"), f"{context}.qubits", minimum=1)
    gates = _integer(
        execution.get("gates_applied"),
        f"{context}.gates_applied",
        minimum=1,
    )
    _finite(
        execution.get("elapsed_ns"),
        f"{context}.elapsed_ns",
        minimum=0.0,
    )
    circuit_digest = _sha256_digest(
        execution.get("circuit_semantic_digest"),
        f"{context}.circuit_semantic_digest",
    )
    execution_digest = _sha256_digest(
        execution.get("execution_circuit_semantic_digest"),
        f"{context}.execution_circuit_semantic_digest",
    )
    traces = execution.get("gate_traces")
    _require(
        isinstance(traces, list) and len(traces) == gates,
        f"{context}.gate_traces does not match gates_applied",
    )
    gate_digests: list[str] = []
    for index, trace in enumerate(traces):
        _require(
            isinstance(trace, dict)
            and type(trace.get("gate_index")) is int
            and trace.get("gate_index") == index,
            f"{context}.gate_traces[{index}] has an invalid index",
        )
        gate_digests.append(
            _identifier(
                trace.get("gate_semantic_digest"),
                f"{context}.gate_traces[{index}].gate_semantic_digest",
            )
        )
    return {
        "qubits": qubits,
        "gates_applied": gates,
        "circuit_semantic_digest": circuit_digest,
        "execution_circuit_semantic_digest": execution_digest,
        "gate_semantic_digests": tuple(gate_digests),
    }


def _correctness_evidence(
    execution: Mapping[str, Any],
    evidence: object,
    *,
    context: str,
) -> dict[str, Any]:
    _require(isinstance(evidence, dict), f"{context} evidence is missing")
    _require(
        execution.get("accuracy_validated") is True
        and execution.get("verified_final_state") is True
        and execution.get("final_state_finite") is True,
        f"{context} did not validate a finite final state",
    )
    tolerance = _positive(
        execution.get("relative_l2_tolerance"),
        f"{context}.relative_l2_tolerance",
    )
    _require(
        tolerance <= CORRECTNESS_RELATIVE_L2_LIMIT,
        f"{context} declares relative-L2 tolerance above 1e-5",
    )
    relative_l2 = _finite(
        execution.get("relative_l2"),
        f"{context}.relative_l2",
        minimum=0.0,
    )
    _require(
        relative_l2 <= tolerance
        and relative_l2 <= CORRECTNESS_RELATIVE_L2_LIMIT,
        f"{context} relative-L2 exceeds the declared 1e-5 contract",
    )
    evidence_relative_l2 = _finite(
        evidence.get("relative_l2"),
        f"{context} evidence.relative_l2",
        minimum=0.0,
    )
    _require(
        evidence_relative_l2 == relative_l2,
        f"{context} replay and extracted relative-L2 differ",
    )

    exact_fields = (
        "circuit_semantic_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
    )
    for field in exact_fields:
        _require(
            execution.get(field) == evidence.get(field),
            f"{context} replay and extracted evidence differ in {field}",
        )
    circuit_digest = _sha256_digest(
        execution.get("circuit_semantic_digest"),
        f"{context}.circuit_semantic_digest",
    )
    final_state_digest = _sha256_digest(
        execution.get("final_state_semantic_digest"),
        f"{context}.final_state_semantic_digest",
    )
    support_digest = _sha256_digest(
        execution.get("exact_support_digest"),
        f"{context}.exact_support_digest",
    )
    amplitudes = _integer(
        execution.get("final_state_amplitudes"),
        f"{context}.final_state_amplitudes",
        minimum=1,
    )
    evidence_amplitudes = _integer(
        evidence.get("final_state_amplitudes"),
        f"{context} evidence.final_state_amplitudes",
        minimum=1,
    )
    support = _integer(
        execution.get("exact_support_amplitudes"),
        f"{context}.exact_support_amplitudes",
    )
    evidence_support = _integer(
        evidence.get("exact_support_amplitudes"),
        f"{context} evidence.exact_support_amplitudes",
    )
    _require(
        evidence_amplitudes == amplitudes
        and evidence_support == support,
        f"{context} replay and extracted evidence differ in support counts",
    )
    _require(
        support <= amplitudes,
        f"{context} exact support exceeds final-state size",
    )
    _require(
        _integer(
            execution.get("structural_false_zero_events"),
            f"{context}.structural_false_zero_events",
        )
        == 0
        and _integer(
            evidence.get("structural_false_zero_events"),
            f"{context} evidence.structural_false_zero_events",
        )
        == 0,
        f"{context} recorded a structural false-zero event",
    )
    return {
        "relative_l2": relative_l2,
        "relative_l2_tolerance": tolerance,
        "circuit_semantic_digest": circuit_digest,
        "final_state_semantic_digest": final_state_digest,
        "exact_support_digest": support_digest,
        "exact_support_amplitudes": support,
        "final_state_amplitudes": amplitudes,
    }


def _validate_manifest(
    records: Sequence[dict[str, Any]],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    expected_schedule: Sequence[Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    _, expected_record_count = _campaign_counts(config)
    auto_plan = _uses_auto_plan_selector(config)
    _require(
        manifest.get("experiment") == SOURCE_EXPERIMENT,
        "unexpected auto-policy confirmation manifest",
    )
    _validate_record_git_shas(records, manifest.get("source_git_head"))
    _require(
        _integer(
            manifest.get("schema_version"),
            "manifest schema_version",
            minimum=1,
        )
        == 3,
        "auto-policy confirmation requires source schema_version 3",
    )
    declared_records = _integer(
        manifest.get("records"), "manifest records"
    )
    correctness_records = _integer(
        manifest.get("correctness_replay_records"),
        "manifest correctness_replay_records",
    )
    support_records = _integer(
        manifest.get("support_trace_replay_records"),
        "manifest support_trace_replay_records",
    )
    _require(
        len(records) == expected_record_count
        and declared_records == expected_record_count,
        (
            "auto-policy confirmation requires exactly 300 records"
            if not auto_plan
            else "auto-policy confirmation record count differs from its "
            "sealed axes"
        ),
    )
    _require(
        correctness_records == expected_record_count,
        "manifest correctness replay coverage is incomplete",
    )
    _require(
        support_records == expected_record_count,
        "manifest support-trace replay coverage is incomplete",
    )
    _require(
        manifest.get("schedule_sha256")
        == _schedule_sha256(expected_schedule),
        "manifest schedule SHA-256 differs from the reconstructed schedule",
    )
    _require(
        manifest.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and manifest.get("campaign_policy_digest")
        == _campaign_policy_digest(config),
        "manifest campaign policy differs from the config-bound policy",
    )
    _require(
        isinstance(manifest.get("triad_schedule_balance"), dict),
        "manifest triad_schedule_balance is missing",
    )
    _require(
        _same_json_type_and_value(
            manifest.get("timed_trace_policy"),
            {
                "trace_orbit_activity": False,
                "trace_nonzero_amplitudes": False,
            },
        )
        and _same_json_type_and_value(
            manifest.get("correctness_replay_trace_policy"),
            {
                "trace_orbit_activity": False,
                "trace_nonzero_amplitudes": False,
            },
        )
        and _same_json_type_and_value(
            manifest.get("timer_external_trace_replay_policy"),
            config.get("timer_external_trace_replay"),
        )
        and manifest.get("support_trace_execution_path_equivalent_to_timed")
        is False
        and manifest.get("support_trace_timing_claim_eligible") is False,
        "manifest role trace policies are invalid",
    )
    required_raw_hashes = [
        "config_sha256",
        "platform_sha256",
        "runner_sha256",
        "runner_source_sha256",
        "records_sha256",
        "task_telemetry_join_sha256",
        "qualification_sha256",
        "clock_preflight_sha256",
        "provenance_sha256",
        "raw_thermal_telemetry_inventory_sha256",
        "parsed_thermal_telemetry_inventory_sha256",
        "execution_policy_digest_inventory_sha256",
        "observer_evidence_policy_digest_inventory_sha256",
        "role_command_inventory_sha256",
        "auto_selector_decision_path_inventory_sha256",
    ]
    if auto_plan:
        required_raw_hashes.append("auto_plan_selector_source_sha256")
    else:
        required_raw_hashes.extend(
            (
                "calibration_artifact_inventory_sha256",
                "calibration_preparation_manifest_sha256",
                "calibration_preparation_manifest_portfolio_inventory_sha256",
                "calibration_preparation_manifest_artifact_inventory_sha256",
                "calibration_preparation_manifest_training_members_sha256",
                "calibration_preparation_manifest_periodic_attestations_sha256",
                "calibration_preparation_manifest_qualification_sha256",
            )
        )
    for field in required_raw_hashes:
        _require(
            isinstance(manifest.get(field), str)
            and _RAW_SHA256.fullmatch(str(manifest[field])) is not None,
            f"manifest {field} is missing or invalid",
        )
    if auto_plan:
        _require(
            _same_json_type_and_value(
                manifest.get("auto_plan_selector_policy"),
                AUTO_PLAN_SELECTOR_POLICY,
            )
            and manifest.get("auto_plan_selector_policy_digest")
            == _auto_plan_selector_policy_digest()
            and manifest.get("auto_plan_selector_source_path")
            == AUTO_PLAN_SELECTOR_SOURCE_PATH,
            "manifest calibration-free selector policy/source identity "
            "differs",
        )
        has_inventory = "calibration_artifact_inventory" in manifest
        has_inventory_hash = (
            "calibration_artifact_inventory_sha256" in manifest
        )
        _require(
            has_inventory == has_inventory_hash,
            "manifest exposes a partially sealed calibration inventory",
        )
        if has_inventory:
            _require(
                manifest.get("calibration_artifact_inventory") == []
                and manifest.get("calibration_artifact_inventory_sha256")
                == _canonical_sha256([]),
                "calibration-free selector inventory must be sealed empty",
            )
        prohibited_calibration_fields = {
            key
            for key in manifest
            if key.startswith("calibration_")
            and key
            not in {
                "calibration_artifact_inventory",
                "calibration_artifact_inventory_sha256",
            }
        }
        _require(
            not prohibited_calibration_fields,
            "calibration-free manifest contains calibration-preparation "
            "bindings",
        )
    _require(
        _sha256_digest(
            manifest.get("campaign_execution_policy_binding_digest"),
            "manifest campaign_execution_policy_binding_digest",
        ),
        "manifest execution-policy binding is invalid",
    )
    qualification = manifest.get("qualification")
    _require(
        qualification in {"claim_eligible", "exploratory_only"},
        "manifest qualification is invalid",
    )
    claim_flag = manifest.get("claim_eligible")
    if claim_flag is not None:
        _require(
            isinstance(claim_flag, bool),
            "manifest claim_eligible must be boolean",
        )
        _require(
            not claim_flag or qualification == "claim_eligible",
            "manifest claim_eligible conflicts with qualification",
        )
    declared = manifest.get("promotion_eligible")
    if declared is None:
        manifest_claim_eligible = (
            qualification == "claim_eligible"
            and claim_flag is not False
        )
    else:
        _require(
            isinstance(declared, bool),
            "manifest promotion_eligible must be boolean",
        )
        _require(
            not declared or qualification == "claim_eligible",
            "manifest promotes an artifact that is not claim_eligible",
        )
        _require(
            not declared or claim_flag is not False,
            "manifest promotion_eligible conflicts with claim_eligible",
        )
        manifest_claim_eligible = (
            declared
            and qualification == "claim_eligible"
            and claim_flag is not False
        )
    raw_reasons = manifest.get(
        "promotion_reasons",
        manifest.get("qualification_reasons", []),
    )
    _require(
        isinstance(raw_reasons, list)
        and all(isinstance(reason, str) for reason in raw_reasons),
        "manifest promotion reasons are invalid",
    )
    return manifest_claim_eligible, list(raw_reasons)


def _calibration_inventory(
    manifest: Mapping[str, Any],
    *,
    calibration_required: bool = True,
) -> dict[tuple[str, int], dict[str, str]]:
    inventory = manifest.get("calibration_artifact_inventory")
    if not calibration_required:
        if inventory is None:
            _require(
                "calibration_artifact_inventory_sha256" not in manifest,
                "calibration-free manifest has a detached inventory seal",
            )
            return {}
        _require(
            inventory == []
            and manifest.get("calibration_artifact_inventory_sha256")
            == _canonical_sha256([]),
            "calibration-free manifest inventory must be sealed empty",
        )
        return {}
    _require(
        isinstance(inventory, list) and bool(inventory),
        "manifest calibration_artifact_inventory is missing",
    )
    expected_hash = hashlib.sha256(_canonical_bytes(inventory)).hexdigest()
    _require(
        manifest.get("calibration_artifact_inventory_sha256") == expected_hash,
        "manifest calibration artifact inventory SHA-256 differs",
    )
    result: dict[tuple[str, int], dict[str, str]] = defaultdict(dict)
    required_fields = {
        "variant",
        "family",
        "effective_seed",
        "path",
        "sha256",
        "calibration_digest",
        "trace_mode",
    }
    seen_entries: set[bytes] = set()
    for index, entry in enumerate(inventory):
        context = f"calibration_artifact_inventory[{index}]"
        _require(isinstance(entry, dict), f"{context} is not an object")
        _require(
            set(entry) == required_fields,
            f"{context} does not match the trace-aware inventory schema",
        )
        encoded = _canonical_bytes(entry)
        _require(encoded not in seen_entries, f"{context} is duplicated")
        seen_entries.add(encoded)
        _require(
            entry.get("variant") == "auto",
            f"{context} is not an auto calibration",
        )
        family = _identifier(entry.get("family"), f"{context}.family")
        effective_seed = _integer(
            entry.get("effective_seed"),
            f"{context}.effective_seed",
        )
        _identifier(entry.get("path"), f"{context}.path")
        _require(
            isinstance(entry.get("sha256"), str)
            and _RAW_SHA256.fullmatch(entry["sha256"]) is not None,
            f"{context}.sha256 is invalid",
        )
        digest = _calibration_digest(
            entry.get("calibration_digest"),
            f"{context}.calibration_digest",
        )
        trace_mode = entry.get("trace_mode")
        _require(
            trace_mode in {"trace-off", "trace-on"},
            f"{context}.trace_mode is invalid",
        )
        key = (family, effective_seed)
        _require(
            trace_mode not in result[key],
            f"{context} duplicates a trace mode for one calibration case",
        )
        result[key][str(trace_mode)] = digest
    checked = dict(result)
    for key, by_mode in checked.items():
        _require(
            set(by_mode) == {"trace-off", "trace-on"}
            and by_mode["trace-off"] != by_mode["trace-on"],
            f"calibration case {key} lacks distinct trace-off/trace-on "
            "artifacts",
        )
    return checked


def _permutation_counts(
    observed: Iterable[tuple[str, str, str]],
    *,
    context: str,
) -> tuple[dict[str, int], int]:
    counts = Counter(observed)
    _require(
        set(counts).issubset(set(ARM_PERMUTATIONS)),
        f"{context} contains an invalid arm permutation",
    )
    complete = {
        ">".join(permutation): counts[permutation]
        for permutation in ARM_PERMUTATIONS
    }
    values = list(complete.values())
    imbalance = max(values) - min(values)
    _require(
        imbalance <= 1,
        f"{context} arm permutations are imbalanced by more than one",
    )
    return complete, imbalance


def _validate_paired_schedule(
    pairs: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    block_orders: dict[int, set[int]] = defaultdict(set)
    global_orders: set[int] = set()
    permutations: list[tuple[str, str, str]] = []
    family_permutations: dict[
        str, list[tuple[str, str, str]]
    ] = defaultdict(list)

    for pair_id, members in pairs.items():
        _require(
            isinstance(pair_id, str)
            and bool(pair_id)
            and len(members) == len(EXPECTED_VARIANTS),
            f"{pair_id}: triad must contain exactly three members",
        )
        ordered_by_block: list[tuple[int, str]] = []
        ordered_globally: list[tuple[int, str]] = []
        declared_permutations: set[tuple[str, str, str]] = set()
        declared_positions: set[int] = set()
        family: str | None = None
        batch: int | None = None
        seen_variants: set[str] = set()
        for member in members:
            variant = _identifier(
                member.get("variant"),
                f"{pair_id}.variant",
            )
            _require(
                variant in EXPECTED_VARIANTS
                and variant not in seen_variants,
                f"{pair_id} contains a duplicate or invalid arm",
            )
            seen_variants.add(variant)
            member_family = _identifier(
                member.get("family"),
                f"{pair_id}.{variant}.family",
            )
            member_batch = _integer(
                member.get("thermal_block"),
                f"{pair_id}.{variant}.thermal_block",
            )
            block_order = _integer(
                member.get("thermal_block_randomized_order"),
                (
                    f"{pair_id}.{variant}."
                    "thermal_block_randomized_order"
                ),
            )
            global_order = _integer(
                member.get("global_randomized_order"),
                f"{pair_id}.{variant}.global_randomized_order",
            )
            declared = member.get("pair_variant_permutation")
            _require(
                isinstance(declared, list)
                and len(declared) == 3
                and all(
                    isinstance(value, str) for value in declared
                )
                and set(declared) == EXPECTED_VARIANTS,
                f"{pair_id}.{variant} declared arm permutation is invalid",
            )
            declared_tuple = (
                str(declared[0]),
                str(declared[1]),
                str(declared[2]),
            )
            pair_position = _integer(
                member.get("pair_variant_position"),
                f"{pair_id}.{variant}.pair_variant_position",
            )
            _require(
                pair_position < 3
                and declared_tuple[pair_position] == variant,
                f"{pair_id}.{variant} declared arm position is invalid",
            )
            declared_permutations.add(declared_tuple)
            _require(
                pair_position not in declared_positions,
                f"{pair_id} duplicates a declared arm position",
            )
            declared_positions.add(pair_position)
            family = member_family if family is None else family
            batch = member_batch if batch is None else batch
            _require(
                member_family == family and member_batch == batch,
                f"{pair_id} schedule context differs across arms",
            )
            _require(
                block_order not in block_orders[member_batch],
                f"thermal block {member_batch} reuses randomized order "
                f"{block_order}",
            )
            _require(
                global_order not in global_orders,
                f"global randomized order {global_order} is duplicated",
            )
            block_orders[member_batch].add(block_order)
            global_orders.add(global_order)
            ordered_by_block.append((block_order, variant))
            ordered_globally.append((global_order, variant))

        _require(
            seen_variants == EXPECTED_VARIANTS,
            f"{pair_id} does not contain exactly one of each arm",
        )
        ordered_by_block.sort()
        ordered_globally.sort()
        block_positions = [position for position, _ in ordered_by_block]
        global_positions = [position for position, _ in ordered_globally]
        _require(
            block_positions
            == list(range(block_positions[0], block_positions[0] + 3)),
            f"{pair_id} arms are not contiguous within the thermal block",
        )
        _require(
            global_positions
            == list(range(global_positions[0], global_positions[0] + 3)),
            f"{pair_id} arms are not contiguous in global schedule order",
        )
        block_permutation = tuple(
            variant for _, variant in ordered_by_block
        )
        global_permutation = tuple(
            variant for _, variant in ordered_globally
        )
        _require(
            block_permutation == global_permutation,
            f"{pair_id} block and global arm orders disagree",
        )
        _require(
            declared_permutations == {block_permutation}
            and declared_positions == {0, 1, 2},
            f"{pair_id} declared permutation differs from schedule order",
        )
        _require(
            len(block_permutation) == 3,
            f"{pair_id} does not contain three timed arms",
        )
        checked_permutation = (
            block_permutation[0],
            block_permutation[1],
            block_permutation[2],
        )
        permutations.append(checked_permutation)
        _require(family is not None, f"{pair_id} family is missing")
        family_permutations[family].append(checked_permutation)

    _require(
        global_orders == set(range(len(global_orders))),
        "global randomized schedule order is not contiguous",
    )
    for batch, orders in block_orders.items():
        _require(
            orders == set(range(len(orders))),
            f"thermal block {batch} randomized order is not contiguous",
        )
    overall_counts, overall_imbalance = _permutation_counts(
        permutations,
        context="overall schedule",
    )
    family_audits: list[dict[str, Any]] = []
    for family in sorted(family_permutations):
        counts, imbalance = _permutation_counts(
            family_permutations[family],
            context=f"family {family} schedule",
        )
        family_audits.append(
            {
                "family": family,
                "pair_count": len(family_permutations[family]),
                "permutation_counts": counts,
                "maximum_minus_minimum_count": imbalance,
                "balanced_within_one": True,
            }
        )
    return {
        "schema_name":
            "sealed_contiguous_balanced_triad_schedule_v1",
        "pair_count": len(pairs),
        "timed_arm_count": len(global_orders),
        "contiguous_within_thermal_block": True,
        "contiguous_in_global_order": True,
        "permutation_counts": overall_counts,
        "maximum_minus_minimum_count": overall_imbalance,
        "balanced_within_one": True,
        "families": family_audits,
    }


def _manifest_schedule_balance(
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    family_counts = {
        str(family["family"]): {
            key.replace(">", "/"): value
            for key, value in family["permutation_counts"].items()
        }
        for family in audit["families"]
    }
    return {
        "schema": "balanced-contiguous-triad-schedule-v1",
        "pair_count": audit["pair_count"],
        "timed_arms_per_pair": 3,
        "all_timed_arms_contiguous": True,
        "permutation_counts": {
            key.replace(">", "/"): value
            for key, value in audit["permutation_counts"].items()
        },
        "per_family_permutation_counts": family_counts,
        "maximum_permutation_imbalance": 1,
        "untimed_roles_after_all_timed_triads": True,
    }


def _optional_integer(
    record: Mapping[str, Any],
    key: str,
    context: str,
) -> int | None:
    if key not in record:
        return None
    return _integer(record[key], f"{context}.{key}")


def _optional_number(
    record: Mapping[str, Any],
    key: str,
    context: str,
) -> float | None:
    if key not in record:
        return None
    return _finite(record[key], f"{context}.{key}", minimum=0.0)


def _optional_boolean(
    record: Mapping[str, Any],
    key: str,
    context: str,
) -> bool | None:
    if key not in record:
        return None
    _require(
        isinstance(record[key], bool),
        f"{context}.{key} must be boolean",
    )
    return bool(record[key])


def _optional_string(
    record: Mapping[str, Any],
    key: str,
    context: str,
) -> str | None:
    if key not in record or record[key] is None:
        return None
    return _identifier(record[key], f"{context}.{key}")


def _selector_decision_path_digest(
    execution: Mapping[str, Any],
    *,
    context: str,
    expected_gate_semantic_digests: Sequence[str] | None = None,
    expected_cost_class_keys: Sequence[str] | None = None,
) -> str:
    telemetry = execution.get("portfolio_selector_telemetry")
    _require(
        isinstance(telemetry, dict),
        f"{context} auto selector telemetry is missing",
    )
    decisions = telemetry.get("decisions")
    selector_counter_fields = (
        "sparse_decision_gates",
        "matched_signature_gates",
        "signature_ood_gates",
        "schedule_ood_gates",
        "density_ood_gates",
        "horizon_ood_evaluations",
        "predicted_dense_win_gates",
        "break_even_evaluations",
        "amortized_conversion_decisions",
        "nonamortized_conversion_decisions",
    )
    selector_counters = {
        field: _integer(
            telemetry.get(field),
            f"{context}.portfolio_selector_telemetry.{field}",
        )
        for field in selector_counter_fields
    }
    selector_float_fields = (
        "predicted_fixed_sparse_prefix_ns",
        "predicted_fixed_vendor_prefix_ns",
        "predicted_offline_oracle_prefix_ns",
        "predicted_online_prefix_ns",
        "selector_elapsed_ns",
        "decision_domain_coverage",
    )
    selector_floats = {
        field: _finite(
            telemetry.get(field),
            f"{context}.portfolio_selector_telemetry.{field}",
            minimum=0.0,
        )
        for field in selector_float_fields
    }
    sparse_decisions = selector_counters["sparse_decision_gates"]
    gates_applied = _integer(
        execution.get("gates_applied"),
        f"{context}.gates_applied",
        minimum=1,
    )
    gate_traces = execution.get("gate_traces")
    _require(
        isinstance(decisions, list)
        and len(decisions) == gates_applied
        and 0 < sparse_decisions <= gates_applied
        and isinstance(gate_traces, list)
        and len(gate_traces) == gates_applied
        and (
            expected_gate_semantic_digests is None
            or len(expected_gate_semantic_digests) == gates_applied
        )
        and (
            expected_cost_class_keys is None
            or len(expected_cost_class_keys) == gates_applied
        )
        and selector_counters["matched_signature_gates"]
        == sparse_decisions
        and selector_counters["signature_ood_gates"] == 0
        and selector_counters["schedule_ood_gates"] == 0
        and selector_counters["density_ood_gates"] == 0
        and selector_counters["horizon_ood_evaluations"] == 0
        and selector_floats["decision_domain_coverage"] == 1.0,
        f"{context} auto selector left its sealed calibration domain",
    )
    conversion_counter_fields = (
        "conversion_attempts",
        "conversion_failures",
        "representation_conversions",
        "conversion_disable_events",
        "conversion_host_staging_bytes",
        "conversion_transfer_bytes",
    )
    conversion_counters = {
        field: _integer(
            execution.get(field), f"{context}.{field}"
        )
        for field in conversion_counter_fields
    }
    attempts = conversion_counters["conversion_attempts"]
    _require(
        attempts in {0, 1}
        and conversion_counters["conversion_failures"] == 0
        and conversion_counters["representation_conversions"] == attempts
        and conversion_counters["conversion_disable_events"] == 0
        and execution.get("conversion_disabled_due_to_export_cap") is False
        and execution.get("conversion_disabled_due_to_failure") is False
        and execution.get("conversion_disabled_reason") is None
        and execution.get("auto_using_dense_backend") is (attempts == 1)
        and execution.get("auto_dense_backend") == "dense_cuquantum"
        and execution.get("auto_controller_kind")
        == "multi_signature_remaining_horizon_portfolio",
        f"{context} auto conversion state is invalid",
    )
    conversion_elapsed = _finite(
        execution.get("conversion_elapsed_ns"),
        f"{context}.conversion_elapsed_ns",
        minimum=0.0,
    )
    elapsed = _finite(
        execution.get("elapsed_ns"),
        f"{context}.elapsed_ns",
        minimum=0.0,
    )
    qubits = _integer(execution.get("qubits"), f"{context}.qubits")
    host_bytes = conversion_counters["conversion_host_staging_bytes"]
    transfer_bytes = conversion_counters["conversion_transfer_bytes"]
    _require(
        0 <= qubits < 64
        and (
            (
                attempts == 0
                and conversion_elapsed == 0.0
                and host_bytes == 0
                and transfer_bytes == 0
            )
            or (
                attempts == 1
                and 0.0 < conversion_elapsed <= elapsed
                and host_bytes == (1 << qubits) * 16
                and transfer_bytes > 0
            )
        ),
        f"{context} auto conversion accounting is invalid",
    )
    path_decisions: list[dict[str, Any]] = []
    conversion_triggers = 0
    observed_sparse_decisions = 0
    dense_resident_seen = False
    predicted_dense_wins = 0
    nonamortized_decisions = 0
    amortized_decisions = 0
    allowed_sparse_reasons = {
        "sparse_predicted_winner",
        "building_dense_win_streak",
        "conversion_not_amortized",
        "converted",
    }
    for index, decision in enumerate(decisions):
        decision_context = f"{context}.decisions[{index}]"
        _require(
            isinstance(decision, dict),
            f"{decision_context} is invalid",
        )
        gate_index = decision.get("gate_index")
        reason = decision.get("reason")
        decision_counter_fields = (
            "gate_index",
            "consecutive_dense_wins",
            "remaining_gates",
            "horizon_covered_gates",
        )
        decision_counters = {
            field: _integer(
                decision.get(field), f"{decision_context}.{field}"
            )
            for field in decision_counter_fields
        }
        decision_float_fields = (
            "active_block_ratio",
            "predicted_sparse_gate_ns",
            "predicted_vendor_gate_ns",
            "predicted_offline_oracle_gate_ns",
            "predicted_remaining_fixed_sparse_ns",
            "predicted_remaining_fixed_vendor_ns",
            "predicted_remaining_offline_oracle_ns",
            "predicted_online_counterfactual_ns",
            "predicted_regret_input_ns",
            "calibrated_conversion_ns",
            "selector_elapsed_ns",
        )
        decision_floats = {
            field: _finite(
                decision.get(field),
                f"{decision_context}.{field}",
                minimum=0.0,
            )
            for field in decision_float_fields
        }
        decision_boolean_fields = (
            "curve_matched",
            "schedule_matched",
            "active_block_ratio_valid",
            "density_in_domain",
            "predicted_dense_win",
            "horizon_in_domain",
            "offline_oracle_prefers_vendor",
            "conversion_triggered",
        )
        _require(
            all(
                type(decision.get(field)) is bool
                for field in decision_boolean_fields
            ),
            f"{decision_context} decision booleans are invalid",
        )
        _require(
            decision_counters["gate_index"] == index
            and decision_floats["active_block_ratio"] <= 1.0
            and isinstance(decision.get("gate_semantic_digest"), str)
            and bool(decision["gate_semantic_digest"])
            and isinstance(gate_traces[index], dict)
            and decision.get("gate_semantic_digest")
            == gate_traces[index].get("gate_semantic_digest")
            and (
                expected_gate_semantic_digests is None
                or decision.get("gate_semantic_digest")
                == expected_gate_semantic_digests[index]
            )
            and isinstance(decision.get("cost_class_key"), str)
            and bool(decision["cost_class_key"])
            and (
                expected_cost_class_keys is None
                or decision.get("cost_class_key")
                == expected_cost_class_keys[index]
            )
            and decision.get("online_choice")
            in {"block_sparse_cuda", "dense_cuquantum"}
            and isinstance(reason, str)
            and bool(reason)
            and decision.get("schedule_matched") is True
            and type(decision.get("conversion_triggered")) is bool,
            f"{decision_context} is unmatched or invalid",
        )
        conversion_triggered = decision["conversion_triggered"]
        if reason == "dense_resident":
            dense_resident_seen = True
            _require(
                attempts == 1
                and decision.get("online_choice") == "dense_cuquantum"
                and conversion_triggered is False,
                f"{decision_context} dense-resident suffix is invalid",
            )
        else:
            _require(
                not dense_resident_seen
                and reason in allowed_sparse_reasons
                and decision.get("curve_matched") is True
                and decision.get("active_block_ratio_valid") is True
                and decision.get("density_in_domain") is True
                and decision.get("horizon_in_domain") is True
                and (
                    (
                        conversion_triggered is True
                        and reason == "converted"
                        and decision.get("online_choice")
                        == "dense_cuquantum"
                    )
                    or (
                        conversion_triggered is False
                        and decision.get("online_choice")
                        == "block_sparse_cuda"
                    )
                ),
                f"{decision_context} sparse decision prefix is invalid",
            )
            observed_sparse_decisions += 1
            predicted_dense = decision.get("predicted_dense_win")
            offline_oracle = decision.get(
                "offline_oracle_prefers_vendor"
            )
            _require(
                type(predicted_dense) is bool
                and type(offline_oracle) is bool
                and predicted_dense
                is (reason != "sparse_predicted_winner")
                and (
                    reason != "conversion_not_amortized"
                    or offline_oracle is False
                )
                and (
                    reason != "converted"
                    or offline_oracle is True
                ),
                f"{decision_context} selector reason/model flags are invalid",
            )
            predicted_dense_wins += int(predicted_dense)
            nonamortized_decisions += int(
                reason == "conversion_not_amortized"
            )
            amortized_decisions += int(reason == "converted")
        _require(
            type(decision.get("predicted_dense_win")) is bool,
            f"{decision_context} predicted-dense flag is invalid",
        )
        conversion_triggers += int(conversion_triggered)
        path_decisions.append(
            {
                field: decision.get(field)
                for field in (
                    "gate_index",
                    "gate_semantic_digest",
                    "cost_class_key",
                    "online_choice",
                    "reason",
                    "curve_matched",
                    "schedule_matched",
                    "active_block_ratio_valid",
                    "density_in_domain",
                    "predicted_dense_win",
                    "horizon_in_domain",
                    "offline_oracle_prefers_vendor",
                    "conversion_triggered",
                    "consecutive_dense_wins",
                    "remaining_gates",
                    "horizon_covered_gates",
                )
            }
        )
    _require(
        observed_sparse_decisions == sparse_decisions
        and conversion_triggers == attempts
        and selector_counters["predicted_dense_win_gates"]
        == predicted_dense_wins
        and selector_counters["nonamortized_conversion_decisions"]
        == nonamortized_decisions
        and selector_counters["amortized_conversion_decisions"]
        == amortized_decisions
        and selector_counters["break_even_evaluations"]
        == nonamortized_decisions + amortized_decisions
        and (
            (
                attempts == 0
                and sparse_decisions == gates_applied
                and dense_resident_seen is False
            )
            or (
                attempts == 1
                and decisions[sparse_decisions - 1].get(
                    "conversion_triggered"
                )
                is True
                and all(
                    decision.get("reason") == "dense_resident"
                    for decision in decisions[sparse_decisions:]
                )
            )
        ),
        f"{context} auto sparse-prefix/conversion path is invalid",
    )
    envelope = {
        "scope": "auto_selector_decision_path_v1_timings_excluded",
        "controller_kind": execution.get("auto_controller_kind"),
        "final_representation": (
            "dense_cuquantum"
            if execution.get("auto_using_dense_backend")
            else "block_sparse_cuda"
        ),
        "conversion_attempts": attempts,
        "conversion_failures": execution.get("conversion_failures"),
        "representation_conversions":
            execution.get("representation_conversions"),
        "decisions": path_decisions,
    }
    return "sha256:" + hashlib.sha256(
        _canonical_bytes(envelope)
    ).hexdigest()


def _auto_plan_decision_path_payload(
    execution: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    telemetry = execution.get("auto_plan_selector_telemetry")
    _require(
        isinstance(telemetry, dict),
        f"{context} pre-run selector telemetry is missing",
    )
    required_fields = {
        "schema_version",
        "policy",
        "decision_scope",
        "selected_backend",
        "selected_wire_layout",
        "requested_wire_layout",
        "decision_reason",
        "gate_count",
        "signed_monomial_gate_count",
        "signed_monomial_gate_fraction",
        "sparse_threshold_numerator",
        "sparse_threshold_denominator",
        "threshold_comparison",
        "tie_break",
        "deferred_monomial_epoch_required",
        "affine_phase_compiler_required",
        "deferred_monomial_epoch_enabled",
        "affine_phase_compiler_enabled",
        "runtime_gate_selector_evaluations",
        "scheduled_logical_circuit_semantic_digest",
        "selector_elapsed_ns",
    }
    _require(
        set(telemetry) == required_fields,
        f"{context} pre-run selector telemetry schema differs",
    )
    gate_count = _integer(
        telemetry.get("gate_count"),
        f"{context}.auto_plan_selector_telemetry.gate_count",
        minimum=1,
    )
    signed_count = _integer(
        telemetry.get("signed_monomial_gate_count"),
        (
            f"{context}.auto_plan_selector_telemetry."
            "signed_monomial_gate_count"
        ),
    )
    _require(
        signed_count <= gate_count,
        f"{context} signed-monomial count exceeds gate count",
    )
    expected_sparse = signed_count * 2 > gate_count
    expected_backend = (
        "block_sparse_cuda" if expected_sparse else "dense_cuquantum"
    )
    expected_layout = "planned" if expected_sparse else "identity"
    expected_reason = (
        "strict_majority_with_sparse_batching_enabled"
        if expected_sparse
        else "dense_fail_closed"
    )
    schedule_digest = _sha256_digest(
        telemetry.get("scheduled_logical_circuit_semantic_digest"),
        (
            f"{context}.auto_plan_selector_telemetry."
            "scheduled_logical_circuit_semantic_digest"
        ),
    )
    traces = execution.get("gate_traces")
    _require(
        isinstance(traces, list) and len(traces) == gate_count,
        f"{context} pre-run selector gate horizon differs from execution",
    )
    observed_signed_count = 0
    for index, trace in enumerate(traces):
        _require(
            isinstance(trace, dict)
            and trace.get("gate_index") == index
            and isinstance(trace.get("algebra_class"), str),
            f"{context}.gate_traces[{index}] lacks algebra-class evidence",
        )
        observed_signed_count += int(
            trace.get("algebra_class") == "signed_monomial"
        )
    fraction = _finite(
        telemetry.get("signed_monomial_gate_fraction"),
        (
            f"{context}.auto_plan_selector_telemetry."
            "signed_monomial_gate_fraction"
        ),
        minimum=0.0,
    )
    selector_elapsed = _finite(
        telemetry.get("selector_elapsed_ns"),
        (
            f"{context}.auto_plan_selector_telemetry."
            "selector_elapsed_ns"
        ),
        minimum=0.0,
    )
    _require(
        telemetry.get("schema_version") == 1
        and telemetry.get("policy") == AUTO_PLAN_CONTROLLER_KIND
        and telemetry.get("decision_scope")
        == "scheduled_logical_circuit_before_wire_layout"
        and telemetry.get("selected_backend") == expected_backend
        and telemetry.get("selected_wire_layout") == expected_layout
        and telemetry.get("requested_wire_layout") == "automatic"
        and telemetry.get("decision_reason") == expected_reason
        and observed_signed_count == signed_count
        and fraction <= 1.0
        and math.isclose(
            fraction,
            signed_count / gate_count,
            rel_tol=0.0,
            abs_tol=1.0e-15,
        )
        and telemetry.get("sparse_threshold_numerator") == 1
        and telemetry.get("sparse_threshold_denominator") == 2
        and telemetry.get("threshold_comparison") == "strictly_greater"
        and telemetry.get("tie_break") == "dense_cuquantum"
        and telemetry.get("deferred_monomial_epoch_required") is True
        and telemetry.get("affine_phase_compiler_required") is True
        and telemetry.get("deferred_monomial_epoch_enabled") is True
        and telemetry.get("affine_phase_compiler_enabled") is True
        and execution.get("deferred_monomial_epoch") is True
        and execution.get("affine_phase_compiler") is True
        and telemetry.get("runtime_gate_selector_evaluations") == 0
        and execution.get("backend") == AUTO_PLAN_BACKEND
        and execution.get("auto_controller_kind")
        == AUTO_PLAN_CONTROLLER_KIND
        and execution.get("requested_wire_layout") == "automatic"
        and execution.get("wire_layout") == expected_layout
        and execution.get("auto_using_dense_backend") is (not expected_sparse)
        and execution.get("auto_dense_backend") == "dense_cuquantum"
        and execution.get("calibration_digest") is None
        and execution.get("scheduled_logical_circuit_semantic_digest")
        == schedule_digest,
        f"{context} pre-run selector decision is not the registered "
        "strict-majority rule",
    )
    conversion_integer_fields = (
        "conversion_attempts",
        "conversion_failures",
        "representation_conversions",
        "conversion_host_staging_bytes",
        "conversion_transfer_bytes",
        "conversion_disable_events",
    )
    _require(
        all(
            _integer(
                execution.get(field),
                f"{context}.{field}",
            )
            == 0
            for field in conversion_integer_fields
        )
        and _finite(
            execution.get("conversion_elapsed_ns"),
            f"{context}.conversion_elapsed_ns",
            minimum=0.0,
        )
        == 0.0
        and execution.get("conversion_disabled_due_to_export_cap") is False
        and execution.get("conversion_disabled_due_to_failure") is False
        and execution.get("conversion_disabled_reason") is None,
        f"{context} calibration-free selector performed a conversion",
    )
    return {
        "schema": "pre-run-auto-plan-decision-path-v1",
        "policy": telemetry["policy"],
        "decision_scope": telemetry["decision_scope"],
        "selected_backend": expected_backend,
        "selected_wire_layout": expected_layout,
        "requested_wire_layout": "automatic",
        "decision_reason": expected_reason,
        "gate_count": gate_count,
        "signed_monomial_gate_count": signed_count,
        "sparse_threshold_numerator": 1,
        "sparse_threshold_denominator": 2,
        "threshold_comparison": "strictly_greater",
        "tie_break": "dense_cuquantum",
        "deferred_monomial_epoch_enabled": True,
        "affine_phase_compiler_enabled": True,
        "runtime_gate_selector_evaluations": 0,
        "scheduled_logical_circuit_semantic_digest": schedule_digest,
        "conversion_attempts": 0,
        "representation_conversions": 0,
        "selector_elapsed_ns_excluded": selector_elapsed >= 0.0,
    }


def _auto_plan_decision_path_digest(
    execution: Mapping[str, Any],
    *,
    context: str,
) -> str:
    _auto_plan_decision_path_payload(
        execution,
        context=context,
    )
    telemetry = execution["auto_plan_selector_telemetry"]
    timing_excluded_telemetry = {
        key: value
        for key, value in telemetry.items()
        if key != "selector_elapsed_ns"
    }
    envelope = {
        "scope":
            "auto_plan_selector_decision_path_v1_timings_excluded",
        "controller_kind": execution["auto_controller_kind"],
        "telemetry": timing_excluded_telemetry,
        "conversion_attempts": 0,
        "conversion_failures": 0,
        "representation_conversions": 0,
        "auto_using_dense_backend":
            execution["auto_using_dense_backend"],
    }
    return "sha256:" + hashlib.sha256(
        _canonical_bytes(envelope)
    ).hexdigest()


def _auto_plan_telemetry(
    execution: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    payload = _auto_plan_decision_path_payload(
        execution,
        context=context,
    )
    telemetry = execution["auto_plan_selector_telemetry"]
    selected_backend = str(payload["selected_backend"])
    selector_elapsed = _finite(
        telemetry.get("selector_elapsed_ns"),
        f"{context}.auto_plan_selector_telemetry.selector_elapsed_ns",
        minimum=0.0,
    )
    return {
        "conversion_attempts": 0,
        "conversion_failures": 0,
        "successful_conversions": 0,
        "representation_conversions": 0,
        "conversion_elapsed_ns": 0.0,
        "conversion_host_staging_bytes": 0,
        "conversion_transfer_bytes": 0,
        "conversion_total_bytes": 0,
        "auto_using_dense_backend":
            selected_backend == "dense_cuquantum",
        "conversion_disable_events": 0,
        "conversion_disabled_due_to_export_cap": False,
        "conversion_disabled_due_to_failure": False,
        "conversion_disabled_reason": None,
        "auto_controller_kind": AUTO_PLAN_CONTROLLER_KIND,
        "auto_dense_backend": "dense_cuquantum",
        "selector": {
            "kind": "pre_run_registered_gate_mix",
            "decision_path_digest":
                _auto_plan_decision_path_digest(
                    execution, context=context
                ),
            "decision_count": 1,
            "sparse_decision_count":
                int(selected_backend == "block_sparse_cuda"),
            "online_choice_counts": {selected_backend: 1},
            "reason_counts": {str(payload["decision_reason"]): 1},
            "conversion_triggered_decisions": 0,
            "conversion_declined_decisions": 0,
            "model_labeled_wrong_attempts": 0,
            "model_labeled_wrong_declines": 0,
            "predicted_dense_win_gates": 0,
            "amortized_conversion_decisions": 0,
            "nonamortized_conversion_decisions": 0,
            "selector_elapsed_ns": selector_elapsed,
            "decision_domain_coverage": 1.0,
            "matched_signature_gates": None,
            "signature_ood_gates": None,
            "schedule_ood_gates": None,
            "density_ood_gates": None,
            "horizon_ood_evaluations": None,
            "break_even_evaluations": None,
            "gate_count": payload["gate_count"],
            "signed_monomial_gate_count":
                payload["signed_monomial_gate_count"],
            "selected_backend": selected_backend,
            "selected_wire_layout": payload["selected_wire_layout"],
            "scheduled_logical_circuit_semantic_digest":
                payload["scheduled_logical_circuit_semantic_digest"],
            "runtime_gate_selector_evaluations": 0,
        },
    }


def _timed_measurement_ns(
    execution: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    context: str,
) -> float:
    if not _uses_auto_plan_selector(config):
        return _positive(
            execution.get("elapsed_ns"),
            f"{context}.elapsed_ns",
        )
    elapsed = _positive(
        execution.get("elapsed_ns"),
        f"{context}.elapsed_ns",
    )
    transformation = _finite(
        execution.get("transformation_preprocessing_elapsed_ns"),
        f"{context}.transformation_preprocessing_elapsed_ns",
        minimum=0.0,
    )
    inclusive = _positive(
        execution.get(
            "elapsed_ns_including_transformation_preprocessing"
        ),
        (
            f"{context}."
            "elapsed_ns_including_transformation_preprocessing"
        ),
    )
    _require(
        math.isclose(
            inclusive,
            elapsed + transformation,
            rel_tol=1.0e-12,
            abs_tol=1.0e-6,
        ),
        f"{context} inclusive runtime is not elapsed plus transformation "
        "preprocessing",
    )
    if execution.get("backend") == AUTO_PLAN_BACKEND:
        telemetry = execution.get("auto_plan_selector_telemetry")
        _require(
            isinstance(telemetry, dict),
            f"{context} pre-run selector telemetry is missing",
        )
        selector_elapsed = _finite(
            telemetry.get("selector_elapsed_ns"),
            (
                f"{context}.auto_plan_selector_telemetry."
                "selector_elapsed_ns"
            ),
            minimum=0.0,
        )
        _require(
            selector_elapsed <= transformation
            or math.isclose(
                selector_elapsed,
                transformation,
                rel_tol=1.0e-12,
                abs_tol=1.0e-6,
            ),
            f"{context} selector time exceeds charged transformation "
            "preprocessing",
        )
    return inclusive


def _auto_telemetry(
    timed: Mapping[str, Any],
    *,
    context: str,
    expected_gate_semantic_digests: Sequence[str] | None = None,
    expected_cost_class_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    _require_keys(
        timed,
        (
            "conversion_attempts",
            "conversion_failures",
            "representation_conversions",
            "conversion_elapsed_ns",
            "conversion_host_staging_bytes",
            "conversion_transfer_bytes",
            "auto_using_dense_backend",
            "conversion_disable_events",
            "conversion_disabled_due_to_export_cap",
            "conversion_disabled_due_to_failure",
            "conversion_disabled_reason",
            "auto_controller_kind",
            "auto_dense_backend",
            "portfolio_selector_telemetry",
        ),
        context=context,
    )
    attempts = _optional_integer(timed, "conversion_attempts", context)
    failures = _optional_integer(timed, "conversion_failures", context)
    conversions = _optional_integer(
        timed, "representation_conversions", context
    )
    _require(
        (attempts is None) == (failures is None),
        f"{context} only partially exposes conversion attempts/failures",
    )
    successful: int | None = None
    if attempts is not None and failures is not None:
        _require(
            failures <= attempts,
            f"{context} conversion failures exceed attempts",
        )
        successful = attempts - failures
        if conversions is not None:
            _require(
                conversions == successful,
                f"{context} representation conversion count disagrees "
                "with attempts minus failures",
            )

    host_bytes = _optional_integer(
        timed, "conversion_host_staging_bytes", context
    )
    transfer_bytes = _optional_integer(
        timed, "conversion_transfer_bytes", context
    )
    _require(
        (host_bytes is None) == (transfer_bytes is None),
        f"{context} only partially exposes conversion bytes",
    )
    total_bytes = (
        None
        if host_bytes is None or transfer_bytes is None
        else host_bytes + transfer_bytes
    )
    conversion_elapsed = _optional_number(
        timed, "conversion_elapsed_ns", context
    )
    qubits = _integer(timed.get("qubits"), f"{context}.qubits")
    elapsed_ns = _finite(
        timed.get("elapsed_ns"),
        f"{context}.elapsed_ns",
        minimum=0.0,
    )
    _require(
        0 <= qubits < 64,
        f"{context}.qubits is outside the conversion-accounting domain",
    )
    using_dense = _optional_boolean(
        timed, "auto_using_dense_backend", context
    )
    disable_events = _optional_integer(
        timed, "conversion_disable_events", context
    )
    disabled_export_cap = _optional_boolean(
        timed, "conversion_disabled_due_to_export_cap", context
    )
    disabled_failure = _optional_boolean(
        timed, "conversion_disabled_due_to_failure", context
    )
    disabled_reason = _optional_string(
        timed, "conversion_disabled_reason", context
    )
    controller_kind = _optional_string(
        timed, "auto_controller_kind", context
    )
    dense_backend = _optional_string(timed, "auto_dense_backend", context)
    _require(
        attempts in {0, 1}
        and failures == 0
        and conversions == attempts
        and conversion_elapsed is not None
        and host_bytes is not None
        and transfer_bytes is not None
        and using_dense is (attempts == 1)
        and disable_events == 0
        and disabled_export_cap is False
        and disabled_failure is False
        and disabled_reason is None
        and controller_kind
        == "multi_signature_remaining_horizon_portfolio"
        and dense_backend == "dense_cuquantum",
        f"{context} auto controller/conversion telemetry is invalid",
    )
    _require(
        conversion_elapsed is not None
        and host_bytes is not None
        and transfer_bytes is not None
        and (
            (
                attempts == 0
                and conversion_elapsed == 0.0
                and host_bytes == 0
                and transfer_bytes == 0
            )
            or (
                attempts == 1
                and 0.0 < conversion_elapsed <= elapsed_ns
                and host_bytes == (1 << qubits) * 16
                and transfer_bytes > 0
            )
        ),
        f"{context} auto conversion accounting is invalid",
    )

    selector = timed.get("portfolio_selector_telemetry")
    _require(
        isinstance(selector, dict),
        f"{context}.portfolio_selector_telemetry is missing or invalid",
    )
    if isinstance(selector, dict):
        _require_keys(
            selector,
            (
                "decisions",
                "sparse_decision_gates",
                "matched_signature_gates",
                "signature_ood_gates",
                "schedule_ood_gates",
                "density_ood_gates",
                "horizon_ood_evaluations",
                "predicted_dense_win_gates",
                "break_even_evaluations",
                "amortized_conversion_decisions",
                "nonamortized_conversion_decisions",
                "selector_elapsed_ns",
                "decision_domain_coverage",
            ),
            context=f"{context}.portfolio_selector_telemetry",
        )
        decisions = selector.get("decisions")
        _require(
            isinstance(decisions, list),
            f"{context} selector decisions are missing",
        )
        choices: Counter[str] = Counter()
        reasons: Counter[str] = Counter()
        triggered = 0
        declines = 0
        model_wrong_attempts = 0
        model_wrong_declines = 0
        sparse_boundaries = 0
        for index, decision in enumerate(decisions):
            decision_context = f"{context}.decisions[{index}]"
            _require(
                isinstance(decision, dict),
                f"{decision_context} is not an object",
            )
            choice = _identifier(
                decision.get("online_choice"),
                f"{decision_context}.online_choice",
            )
            reason = _identifier(
                decision.get("reason"),
                f"{decision_context}.reason",
            )
            conversion_triggered = decision.get("conversion_triggered")
            model_dense = decision.get("offline_oracle_prefers_vendor")
            _require(
                isinstance(conversion_triggered, bool)
                and isinstance(model_dense, bool),
                f"{decision_context} decision booleans are invalid",
            )
            choices[choice] += 1
            reasons[reason] += 1
            if reason != "dense_resident":
                sparse_boundaries += 1
                if conversion_triggered:
                    triggered += 1
                    if not model_dense:
                        model_wrong_attempts += 1
                else:
                    declines += 1
                    if model_dense:
                        model_wrong_declines += 1
        selector_sparse = _integer(
            selector.get("sparse_decision_gates"),
            f"{context}.selector.sparse_decision_gates",
        )
        _require(
            selector_sparse == sparse_boundaries,
            f"{context} sparse decision count disagrees with decision trace",
        )
        if attempts is not None:
            _require(
                triggered == attempts,
                f"{context} conversion attempts disagree with decision trace",
            )
        selector_elapsed = _finite(
            selector.get("selector_elapsed_ns"),
            f"{context}.selector.selector_elapsed_ns",
            minimum=0.0,
        )
        predicted_dense_wins = _integer(
            selector.get("predicted_dense_win_gates"),
            f"{context}.selector.predicted_dense_win_gates",
        )
        nonamortized = _integer(
            selector.get("nonamortized_conversion_decisions"),
            f"{context}.selector.nonamortized_conversion_decisions",
        )
        amortized = _integer(
            selector.get("amortized_conversion_decisions"),
            f"{context}.selector.amortized_conversion_decisions",
        )
        optional_counters = {
            key: _optional_integer(
                selector,
                key,
                f"{context}.selector",
            )
            for key in (
                "matched_signature_gates",
                "signature_ood_gates",
                "schedule_ood_gates",
                "density_ood_gates",
                "horizon_ood_evaluations",
                "break_even_evaluations",
            )
        }
        decision_domain_coverage = _optional_number(
            selector,
            "decision_domain_coverage",
            f"{context}.selector",
        )
        _require(
            optional_counters["matched_signature_gates"]
            == selector_sparse
            and optional_counters["signature_ood_gates"] == 0
            and optional_counters["schedule_ood_gates"] == 0
            and optional_counters["density_ood_gates"] == 0
            and optional_counters["horizon_ood_evaluations"] == 0
            and decision_domain_coverage == 1.0,
            f"{context} selector left its sealed calibration domain",
        )
        selector_result = {
            "decision_path_digest": _selector_decision_path_digest(
                timed,
                context=context,
                expected_gate_semantic_digests=
                    expected_gate_semantic_digests,
                expected_cost_class_keys=expected_cost_class_keys,
            ),
            "decision_count": len(decisions),
            "sparse_decision_count": sparse_boundaries,
            "online_choice_counts": dict(sorted(choices.items())),
            "reason_counts": dict(sorted(reasons.items())),
            "conversion_triggered_decisions": triggered,
            "conversion_declined_decisions": declines,
            "model_labeled_wrong_attempts": model_wrong_attempts,
            "model_labeled_wrong_declines": model_wrong_declines,
            "predicted_dense_win_gates": predicted_dense_wins,
            "amortized_conversion_decisions": amortized,
            "nonamortized_conversion_decisions": nonamortized,
            "selector_elapsed_ns": selector_elapsed,
            "decision_domain_coverage": decision_domain_coverage,
            **optional_counters,
        }
    else:  # pragma: no cover - narrowed by the fail-closed check above
        raise AssertionError("unreachable selector type")

    return {
        "conversion_attempts": attempts,
        "conversion_failures": failures,
        "successful_conversions": successful,
        "representation_conversions": conversions,
        "conversion_elapsed_ns": conversion_elapsed,
        "conversion_host_staging_bytes": host_bytes,
        "conversion_transfer_bytes": transfer_bytes,
        "conversion_total_bytes": total_bytes,
        "auto_using_dense_backend": using_dense,
        "conversion_disable_events": disable_events,
        "conversion_disabled_due_to_export_cap": disabled_export_cap,
        "conversion_disabled_due_to_failure": disabled_failure,
        "conversion_disabled_reason": disabled_reason,
        "auto_controller_kind": controller_kind,
        "auto_dense_backend": dense_backend,
        "selector": selector_result,
    }


def _sum_optional(
    telemetry: Sequence[Mapping[str, Any]],
    key: str,
) -> int | float | None:
    values = [item.get(key) for item in telemetry]
    if all(value is None for value in values):
        return None
    _require(
        all(value is not None for value in values),
        f"auto telemetry field {key} is only partially available",
    )
    return sum(value for value in values if value is not None)


def _merge_counts(
    values: Iterable[Mapping[str, int]],
) -> dict[str, int]:
    combined: Counter[str] = Counter()
    for value in values:
        combined.update(value)
    return dict(sorted(combined.items()))


def _optional_boolean_counts(
    telemetry: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, int] | None:
    values = [item.get(key) for item in telemetry]
    if all(value is None for value in values):
        return None
    _require(
        all(isinstance(value, bool) for value in values),
        f"auto telemetry field {key} is only partially available",
    )
    return {
        "false": sum(value is False for value in values),
        "true": sum(value is True for value in values),
    }


def _optional_string_counts(
    telemetry: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, int] | None:
    values = [item.get(key) for item in telemetry]
    if all(value is None for value in values):
        return None
    _require(
        all(isinstance(value, str) for value in values),
        f"auto telemetry field {key} is only partially available",
    )
    return dict(sorted(Counter(str(value) for value in values).items()))


def _optional_distribution(
    telemetry: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, float | int | str] | None:
    values = [item.get(key) for item in telemetry]
    if all(value is None for value in values):
        return None
    _require(
        all(value is not None for value in values),
        f"auto telemetry field {key} is only partially available",
    )
    return _distribution(float(value) for value in values)


def _aggregate_telemetry(
    samples: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    telemetry = [sample["auto_telemetry"] for sample in samples]
    selectors = [item.get("selector") for item in telemetry]
    if all(selector is None for selector in selectors):
        selector_summary: dict[str, Any] = {
            "availability": "unavailable",
            "reason": "timed auto records expose no portfolio selector telemetry",
        }
    else:
        _require(
            all(isinstance(selector, dict) for selector in selectors),
            "portfolio selector telemetry is only partially available",
        )
        checked = [
            selector for selector in selectors if isinstance(selector, dict)
        ]
        selector_elapsed = [
            float(selector["selector_elapsed_ns"]) for selector in checked
        ]
        auto_runtime = [
            float(sample["runtime_ns"]["auto"]) for sample in samples
        ]
        selector_summary = {
            "availability": "available",
            "decision_count": sum(
                int(selector["decision_count"]) for selector in checked
            ),
            "sparse_decision_count": sum(
                int(selector["sparse_decision_count"]) for selector in checked
            ),
            "online_choice_counts": _merge_counts(
                selector["online_choice_counts"] for selector in checked
            ),
            "decision_reason_counts": _merge_counts(
                selector["reason_counts"] for selector in checked
            ),
            "conversion_triggered_decisions": sum(
                int(selector["conversion_triggered_decisions"])
                for selector in checked
            ),
            "conversion_declined_decisions": sum(
                int(selector["conversion_declined_decisions"])
                for selector in checked
            ),
            "model_labeled_wrong_attempts": sum(
                int(selector["model_labeled_wrong_attempts"])
                for selector in checked
            ),
            "model_labeled_wrong_declines": sum(
                int(selector["model_labeled_wrong_declines"])
                for selector in checked
            ),
            "predicted_dense_win_gates": sum(
                int(selector["predicted_dense_win_gates"])
                for selector in checked
            ),
            "amortized_conversion_decisions": sum(
                int(selector["amortized_conversion_decisions"])
                for selector in checked
            ),
            "nonamortized_conversion_decisions": sum(
                int(selector["nonamortized_conversion_decisions"])
                for selector in checked
            ),
            "matched_signature_gates": _sum_optional(
                checked, "matched_signature_gates"
            ),
            "signature_ood_gates": _sum_optional(
                checked, "signature_ood_gates"
            ),
            "schedule_ood_gates": _sum_optional(
                checked, "schedule_ood_gates"
            ),
            "density_ood_gates": _sum_optional(
                checked, "density_ood_gates"
            ),
            "horizon_ood_evaluations": _sum_optional(
                checked, "horizon_ood_evaluations"
            ),
            "break_even_evaluations": _sum_optional(
                checked, "break_even_evaluations"
            ),
            "decision_domain_coverage": _optional_distribution(
                checked, "decision_domain_coverage"
            ),
            "selector_elapsed_ns": {
                **_distribution(selector_elapsed),
                "total": math.fsum(selector_elapsed),
            },
            "selector_elapsed_over_auto_timed_elapsed": (
                math.fsum(selector_elapsed) / math.fsum(auto_runtime)
            ),
            "model_scope_note": (
                "offline_oracle_prefers_vendor and predicted regret are "
                "calibration-model labels, not measured counterfactuals"
            ),
        }
        selector_kinds = {
            selector.get("kind") for selector in checked
        }
        if selector_kinds == {"pre_run_registered_gate_mix"}:
            selector_summary.update(
                {
                    "selection_scope":
                        "once before wire layout and timed execution",
                    "selected_backend_counts": _merge_counts(
                        {
                            str(selector["selected_backend"]): 1
                        }
                        for selector in checked
                    ),
                    "selected_wire_layout_counts": _merge_counts(
                        {
                            str(selector["selected_wire_layout"]): 1
                        }
                        for selector in checked
                    ),
                    "scheduled_gate_count": _sum_optional(
                        checked, "gate_count"
                    ),
                    "signed_monomial_gate_count": _sum_optional(
                        checked, "signed_monomial_gate_count"
                    ),
                    "runtime_gate_selector_evaluations":
                        _sum_optional(
                            checked,
                            "runtime_gate_selector_evaluations",
                        ),
                    "model_scope_note": (
                        "The fixed registered rule inspects scheduled gate "
                        "algebra classes once before layout; it uses no "
                        "calibration model or runtime gate decisions."
                    ),
                }
            )

    successful_values = [
        item.get("successful_conversions") for item in telemetry
    ]
    conversion_available = all(
        value is not None for value in successful_values
    )
    if not conversion_available:
        _require(
            all(value is None for value in successful_values),
            "successful conversion telemetry is only partially available",
        )
        converted_runs: int | None = None
        wrong_attempt_proxy: int | None = None
        wrong_decline_proxy: int | None = None
    else:
        converted_runs = sum(
            int(value) > 0 for value in successful_values if value is not None
        )
        wrong_attempt_proxy = sum(
            int(sample["auto_telemetry"]["successful_conversions"]) > 0
            and float(sample["runtime_ns"]["auto"])
            > float(sample["runtime_ns"]["actual_measured_oracle"])
            for sample in samples
        )
        wrong_decline_proxy = sum(
            int(sample["auto_telemetry"]["conversion_attempts"]) == 0
            and sample["actual_measured_oracle"]["variant"] == "dense"
            and float(sample["runtime_ns"]["auto"])
            > float(sample["runtime_ns"]["dense"])
            for sample in samples
        )

    dense_states = [
        item.get("auto_using_dense_backend") for item in telemetry
    ]
    if all(value is None for value in dense_states):
        final_paths: dict[str, Any] = {
            "availability": "unavailable",
            "reason": "auto_using_dense_backend was not exposed",
        }
    else:
        _require(
            all(isinstance(value, bool) for value in dense_states),
            "auto final path telemetry is only partially available",
        )
        final_paths = {
            "availability": "available",
            "dense": sum(value is True for value in dense_states),
            "certificate": sum(value is False for value in dense_states),
        }

    return {
        "timing_role": "timed",
        "final_path_runs": final_paths,
        "conversion_attempts": _sum_optional(
            telemetry, "conversion_attempts"
        ),
        "conversion_failures": _sum_optional(
            telemetry, "conversion_failures"
        ),
        "successful_conversions": _sum_optional(
            telemetry, "successful_conversions"
        ),
        "representation_conversions": _sum_optional(
            telemetry, "representation_conversions"
        ),
        "converted_run_count": converted_runs,
        "conversion_elapsed_ns": _sum_optional(
            telemetry, "conversion_elapsed_ns"
        ),
        "conversion_host_staging_bytes": _sum_optional(
            telemetry, "conversion_host_staging_bytes"
        ),
        "conversion_transfer_bytes": _sum_optional(
            telemetry, "conversion_transfer_bytes"
        ),
        "conversion_total_bytes": _sum_optional(
            telemetry, "conversion_total_bytes"
        ),
        "conversion_disable_events": _sum_optional(
            telemetry, "conversion_disable_events"
        ),
        "conversion_disabled_due_to_export_cap_runs":
            _optional_boolean_counts(
                telemetry,
                "conversion_disabled_due_to_export_cap",
            ),
        "conversion_disabled_due_to_failure_runs":
            _optional_boolean_counts(
                telemetry,
                "conversion_disabled_due_to_failure",
            ),
        "controller_kind_counts": _optional_string_counts(
            telemetry, "auto_controller_kind"
        ),
        "dense_backend_counts": _optional_string_counts(
            telemetry, "auto_dense_backend"
        ),
        "measured_whole_run_wrong_attempt_proxy_count":
            wrong_attempt_proxy,
        "measured_whole_run_wrong_decline_proxy_count":
            wrong_decline_proxy,
        "whole_run_proxy_scope": (
            "wrong attempt: a successfully converted run is slower than its "
            "paired measured fixed-policy oracle; wrong decline: a run with "
            "no conversion attempt is slower while forced dense is the "
            "paired measured oracle. Neither proxy identifies a gate/suffix "
            "counterfactual."
        ),
        "selector": selector_summary,
    }


def _crossed_bootstrap(
    samples: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> dict[str, Any] | None:
    cells: dict[tuple[int, int], list[float]] = defaultdict(list)
    instances: set[int] = set()
    batches: set[int] = set()
    for sample in samples:
        instance = int(sample["instance_seed"])
        batch = int(sample["thermal_block"])
        instances.add(instance)
        batches.add(batch)
        cells[(batch, instance)].append(float(sample["signed_regret"]))
    expected = {
        (batch, instance)
        for batch in batches
        for instance in instances
    }
    _require(
        set(cells) == expected,
        "auto-policy samples are not fully crossed by instance and batch",
    )
    result = bootstrap_crossed_median(
        dict(cells),
        seed=seed,
        draws=BOOTSTRAP_DRAWS,
    )
    if result is None:
        return None
    return {
        **result,
        "statistic": "median_signed_actual_measured_regret",
        "resample_axes": ["instance_seed", "thermal_block"],
        "measurement_batch_source_field": "thermal_block",
        "within_cell_observations_preserved": True,
    }


def _aggregate_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    bootstrap_seed: int,
) -> dict[str, Any]:
    _require(bool(samples), "cannot aggregate an empty sample set")
    regrets = [float(sample["signed_regret"]) for sample in samples]
    runtimes = {
        name: [
            float(sample["runtime_ns"][name]) for sample in samples
        ]
        for name in (
            "dense",
            "certificate",
            "auto",
            "actual_measured_oracle",
        )
    }
    throughputs = {
        name: [
            float(sample["throughput_gates_per_second"][name])
            for sample in samples
        ]
        for name in runtimes
    }
    instances = {int(sample["instance_seed"]) for sample in samples}
    batches = {int(sample["thermal_block"]) for sample in samples}
    return {
        "sample_count": len(samples),
        "instance_count": len(instances),
        "measurement_batch_count": len(batches),
        "layout_seed_count": len(
            {int(sample["layout_seed"]) for sample in samples}
        ),
        "system_replicate_count": len(
            {int(sample["system_replicate"]) for sample in samples}
        ),
        "median_regret": median(regrets),
        "p95_regret": _nearest_rank(regrets, 0.95),
        "regret_distribution": _distribution(regrets),
        "crossed_instance_measurement_batch_bootstrap_95ci":
            _crossed_bootstrap(samples, seed=bootstrap_seed),
        "absolute_runtime_ns": {
            name: {
                **_distribution(values),
                "total": math.fsum(values),
            }
            for name, values in runtimes.items()
        },
        "throughput_gates_per_second": {
            name: _distribution(values)
            for name, values in throughputs.items()
        },
        "actual_measured_oracle_variant_counts": dict(
            sorted(
                Counter(
                    str(sample["actual_measured_oracle"]["variant"])
                    for sample in samples
                ).items()
            )
        ),
        "auto_telemetry": _aggregate_telemetry(samples),
    }


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _validate_record_and_manifest_seals(
    records: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    calibration_selector_plans: Mapping[
        tuple[str, int, str],
        tuple[Sequence[str], Sequence[str]],
    ] | None = None,
) -> None:
    family_ids, instance_seeds, _, _, _ = _campaign_axes(config)
    auto_plan = _uses_auto_plan_selector(config)
    execution_inventory: set[tuple[str, str, int, str]] = set()
    observer_inventory: set[tuple[str, str, int, str]] = set()
    selector_inventory: list[dict[str, Any]] = []
    circuit_digests: dict[str, dict[int, set[str]]] = {
        family: defaultdict(set) for family in family_ids
    }

    for index, item in enumerate(records):
        variant = _identifier(
            item.get("variant"), f"record {index}.variant"
        )
        role_executions: dict[str, Mapping[str, Any]] = {}
        execution_digests: set[str] = set()
        observer_digests: set[str] = set()
        for role, key in (
            ("timed", "timed"),
            ("correctness_replay", "replay"),
            ("support_trace_replay", "trace_replay"),
        ):
            execution = item.get(key)
            _require(
                isinstance(execution, dict),
                f"record {index}.{key} is missing",
            )
            role_executions[role] = execution
            block_bits = _integer(
                execution.get("block_bits"),
                f"record {index}.{key}.block_bits",
            )
            execution_digest = _sha256_digest(
                execution.get("execution_policy_digest"),
                f"record {index}.{key}.execution_policy_digest",
            )
            observer_digest = _sha256_digest(
                execution.get("observer_evidence_policy_digest"),
                f"record {index}.{key}.observer_evidence_policy_digest",
            )
            _require(
                execution.get("execution_policy_digest_algorithm")
                == "sha256"
                and execution.get("execution_policy_digest_scope")
                == EXECUTION_POLICY_DIGEST_SCOPE
                and execution.get(
                    "observer_evidence_policy_digest_algorithm"
                )
                == "sha256"
                and execution.get(
                    "observer_evidence_policy_digest_scope"
                )
                == OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE,
                f"record {index}.{key} policy digest metadata is invalid",
            )
            execution_digests.add(execution_digest)
            observer_digests.add(observer_digest)
            execution_inventory.add(
                (variant, role, block_bits, execution_digest)
            )
            observer_inventory.add(
                (variant, role, block_bits, observer_digest)
            )
        _require(
            len(execution_digests) == 1,
            f"record {index} state-evolution policy differs across roles",
        )
        _require(
            len(observer_digests) == 3,
            f"record {index} observer policies are not role-distinct",
        )

        family = _identifier(
            item.get("family"), f"record {index}.family"
        )
        _require(
            family in circuit_digests,
            f"record {index}.family is not preregistered",
        )
        instance = _integer(
            item.get("instance_seed"),
            f"record {index}.instance_seed",
        )
        timed_circuit = _sha256_digest(
            role_executions["timed"].get("circuit_semantic_digest"),
            f"record {index}.timed.circuit_semantic_digest",
        )
        circuit_digests[family][instance].add(timed_circuit)

        if variant == "auto":
            effective_seed = _integer(
                item.get("effective_seed"),
                f"record {index}.effective_seed",
            )
            role_digests: dict[str, str] = {}
            for role, execution in role_executions.items():
                if auto_plan:
                    telemetry = _auto_plan_telemetry(
                        execution,
                        context=f"record {index}.{role}",
                    )
                    selector = telemetry["selector"]
                    _require(
                        isinstance(selector, dict),
                        f"record {index}.{role} selector summary is missing",
                    )
                    role_digests[role] = str(
                        selector["decision_path_digest"]
                    )
                    continue
                expected_gate_semantic_digests = None
                expected_cost_class_keys = None
                if calibration_selector_plans is not None:
                    trace_mode = (
                        "trace-on"
                        if role == "support_trace_replay"
                        else "trace-off"
                    )
                    expected_plan = calibration_selector_plans.get(
                        (family, effective_seed, trace_mode)
                    )
                    _require(
                        expected_plan is not None,
                        f"record {index}.{role} calibration selector plan "
                        "is missing",
                    )
                    if expected_plan is not None:
                        (
                            expected_gate_semantic_digests,
                            expected_cost_class_keys,
                        ) = expected_plan
                telemetry = _auto_telemetry(
                    execution,
                    context=f"record {index}.{role}",
                    expected_gate_semantic_digests=
                        expected_gate_semantic_digests,
                    expected_cost_class_keys=expected_cost_class_keys,
                )
                selector = telemetry["selector"]
                _require(
                    isinstance(selector, dict),
                    f"record {index}.{role} selector summary is missing",
                )
                role_digests[role] = str(
                    selector["decision_path_digest"]
                )
            _require(
                item.get("selector_decision_path_digest")
                == role_digests["timed"]
                and item.get("replay_selector_decision_path_digest")
                == role_digests["correctness_replay"]
                == role_digests["timed"]
                and item.get("trace_selector_decision_path_digest")
                == role_digests["support_trace_replay"],
                f"record {index} selector decision-path seals differ",
            )
            if auto_plan:
                _require(
                    len(set(role_digests.values())) == 1,
                    f"record {index} pre-run schedule/decision changed "
                    "across execution roles",
                )
            selector_inventory.append(
                {
                    "task_id": str(item["task_id"]),
                    "pair_id": str(item["pair_id"]),
                    "family": family,
                    "effective_seed": int(item["effective_seed"]),
                    "timed_correctness_decision_path_digest":
                        role_digests["timed"],
                    "support_trace_decision_path_digest":
                        role_digests["support_trace_replay"],
                    "support_trace_selector_performance_claim_eligible":
                        False,
                }
            )
        else:
            for role, execution in role_executions.items():
                _require(
                    execution.get("portfolio_selector_telemetry") is None
                    and execution.get("auto_plan_selector_telemetry") is None
                    and execution.get("auto_controller_kind") is None,
                    f"record {index}.{role} forced arm emitted auto telemetry",
                )

    execution_values = [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "execution_policy_digest": digest,
        }
        for variant, role, block_bits, digest
        in sorted(execution_inventory)
    ]
    observer_values = [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "observer_evidence_policy_digest": digest,
        }
        for variant, role, block_bits, digest
        in sorted(observer_inventory)
    ]
    selector_values = sorted(
        selector_inventory, key=lambda entry: entry["task_id"]
    )
    for field, values in (
        ("execution_policy_digest_inventory", execution_values),
        ("observer_evidence_policy_digest_inventory", observer_values),
        ("auto_selector_decision_path_inventory", selector_values),
    ):
        _require(
            _same_json_type_and_value(manifest.get(field), values)
            and manifest.get(f"{field}_sha256")
            == _canonical_sha256(values),
            f"manifest {field} differs from sealed records",
        )

    unique_counts: dict[str, int] = {}
    for family in family_ids:
        by_instance = circuit_digests[family]
        _require(
            set(by_instance) == set(instance_seeds)
            and all(len(values) == 1 for values in by_instance.values()),
            f"family {family} does not bind one circuit per instance",
        )
        unique = {
            next(iter(values)) for values in by_instance.values()
        }
        _require(
            len(unique) == len(instance_seeds),
            f"family {family} ignores held-out instance seeds",
        )
        unique_counts[family] = len(unique)
    _require(
        _same_json_type_and_value(
            manifest.get(
                "seeded_family_unique_circuit_semantic_digest_counts"
            ),
            unique_counts,
        ),
        "manifest seeded-family independence counts differ",
    )

    commands = manifest.get("role_command_inventory")
    _require(
        isinstance(commands, list)
        and manifest.get("role_command_inventory_sha256")
        == _canonical_sha256(commands),
        "manifest role-command inventory seal is invalid",
    )
    binding_envelope = {
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": _campaign_policy_digest(config),
        "execution_policy_digest_inventory": execution_values,
        "observer_evidence_policy_digest_inventory": observer_values,
        "role_command_inventory": commands,
    }
    _require(
        manifest.get("campaign_execution_policy_binding_digest")
        == "sha256:" + _canonical_sha256(binding_envelope),
        "manifest campaign execution-policy binding digest differs",
    )


def _family_seed(family: str) -> int:
    digest = hashlib.sha256(
        _canonical_bytes(
            {
                "schema": SUMMARY_SCHEMA_NAME,
                "family": family,
                "bootstrap_seed": BOOTSTRAP_SEED,
            }
        )
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def summarize(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    config: dict[str, Any] | None = None,
    *,
    artifact_backed: bool = False,
    calibration_selector_plans: Mapping[
        tuple[str, int, str],
        tuple[Sequence[str], Sequence[str]],
    ] | None = None,
) -> dict[str, Any]:
    """Return a checked summary of exact dense/certificate/auto triads."""

    _require(
        isinstance(records, list)
        and all(isinstance(record, dict) for record in records),
        "records must be a list of objects",
    )
    _require(
        type(artifact_backed) is bool,
        "artifact_backed must be boolean",
    )
    if config is None:
        default_config = (
            Path(__file__).resolve().parents[1]
            / "configs/experiments/jetson-auto-policy-confirmation.json"
        )
        loaded = json.loads(default_config.read_text(encoding="utf-8"))
        _require(isinstance(loaded, dict), "default config is invalid")
        config = loaded
    auto_plan = _uses_auto_plan_selector(config)
    _require(
        not artifact_backed
        or auto_plan
        or calibration_selector_plans is not None,
        "artifact-backed portfolio summary requires independently verified "
        "calibration selector plans",
    )
    expected_pair_count, expected_record_count = _campaign_counts(config)
    (
        expected_families,
        expected_instance_seeds,
        expected_layout_seeds,
        expected_system_replicates,
        expected_thermal_blocks,
    ) = _campaign_axes(config)
    expected_schedule = _expected_schedule(config)
    manifest_claim_eligible, manifest_reasons = _validate_manifest(
        records, manifest, config, expected_schedule
    )
    calibration_by_case = _calibration_inventory(
        manifest,
        calibration_required=not auto_plan,
    )
    qualification = str(manifest["qualification"])

    schedule_fields = tuple(expected_schedule[0])
    schedule_by_task = {
        str(task["task_id"]): task for task in expected_schedule
    }
    expected_pair_task_ids: dict[str, set[str]] = defaultdict(set)
    expected_contexts: set[tuple[str, int, int, int, int]] = set()
    for task in expected_schedule:
        expected_pair_task_ids[str(task["pair_id"])].add(
            str(task["task_id"])
        )
        expected_contexts.add(
            (
                str(task["cell_id"]),
                int(task["instance_seed"]),
                int(task["layout_seed"]),
                int(task["system_replicate"]),
                int(task["thermal_block"]),
            )
        )
    _require(
        len(schedule_by_task) == expected_record_count
        and len(expected_pair_task_ids) == expected_pair_count
        and len(expected_contexts) == expected_pair_count
        and all(
            len(task_ids) == len(EXPECTED_VARIANTS)
            for task_ids in expected_pair_task_ids.values()
        ),
        "reconstructed schedule does not define the sealed unique triads",
    )
    pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_pair_task_ids: dict[str, set[str]] = defaultdict(set)
    observed_task_ids: set[str] = set()
    for index, record in enumerate(records):
        _require(
            record.get("qualification") == qualification,
            f"record {index} qualification differs from manifest",
        )
        task_id = _identifier(
            record.get("task_id"), f"record {index}.task_id"
        )
        expected_task = schedule_by_task.get(task_id)
        _require(
            expected_task is not None
            and task_id not in observed_task_ids
            and _same_json_type_and_value(
                {
                    field: record.get(field)
                    for field in schedule_fields
                },
                (
                    expected_task
                    if expected_task is not None
                    else {}
                ),
            )
            and type(record.get("family")) is str
            and record.get("family") == expected_task["cell_id"],
            f"record {index} differs from the exact config-bound schedule",
        )
        observed_task_ids.add(task_id)
        pair_id = _identifier(record.get("pair_id"), f"record {index}.pair_id")
        pairs[pair_id].append(record)
        _require(
            task_id not in observed_pair_task_ids[pair_id],
            f"record {index} duplicates a task within {pair_id}",
        )
        observed_pair_task_ids[pair_id].add(task_id)
    _require(
        observed_task_ids == set(schedule_by_task)
        and len(pairs) == expected_pair_count
        and {
            pair_id: frozenset(task_ids)
            for pair_id, task_ids in observed_pair_task_ids.items()
        }
        == {
            pair_id: frozenset(task_ids)
            for pair_id, task_ids in expected_pair_task_ids.items()
        },
        "auto-policy confirmation is not the complete sealed schedule",
    )
    _validate_record_and_manifest_seals(
        records,
        manifest,
        config,
        calibration_selector_plans,
    )

    samples: list[dict[str, Any]] = []
    seen_contexts: set[tuple[Any, ...]] = set()
    used_calibrations: dict[tuple[str, int], dict[str, str]] = {}
    replay_relative_l2: list[float] = []
    trace_relative_l2: list[float] = []

    for pair_id in sorted(pairs):
        members = pairs[pair_id]
        _require(
            len(members) == 3,
            f"{pair_id}: triad does not have exactly three members",
        )
        by_variant: dict[str, dict[str, Any]] = {}
        for member in members:
            variant = member.get("variant")
            _require(
                isinstance(variant, str) and variant in EXPECTED_VARIANTS,
                f"{pair_id}: triad variant is invalid",
            )
            _require(
                variant not in by_variant,
                f"{pair_id}: duplicate {variant} member",
            )
            by_variant[variant] = member
        _require(
            set(by_variant) == EXPECTED_VARIANTS,
            f"{pair_id}: expected exactly dense/certificate/auto",
        )

        dense = by_variant["dense"]
        context_fields = (
            "family",
            "instance_seed",
            "layout_seed",
            "system_replicate",
            "thermal_block",
            "effective_seed",
        )
        for field in context_fields:
            for variant, member in by_variant.items():
                _require(
                    member.get(field) == dense.get(field),
                    f"{pair_id}: {variant} differs in {field}",
                )
        family = _identifier(dense.get("family"), f"{pair_id}.family")
        instance = _integer(
            dense.get("instance_seed"), f"{pair_id}.instance_seed"
        )
        layout = _integer(
            dense.get("layout_seed"), f"{pair_id}.layout_seed"
        )
        replicate = _integer(
            dense.get("system_replicate"),
            f"{pair_id}.system_replicate",
        )
        batch = _integer(
            dense.get("thermal_block"), f"{pair_id}.thermal_block"
        )
        effective_seed = _integer(
            dense.get("effective_seed"), f"{pair_id}.effective_seed"
        )
        context_identity = (
            family,
            instance,
            layout,
            replicate,
            batch,
        )
        _require(
            context_identity not in seen_contexts,
            f"{pair_id}: duplicate experimental context",
        )
        seen_contexts.add(context_identity)

        semantics: dict[tuple[str, str], dict[str, Any]] = {}
        correctness: dict[tuple[str, str], dict[str, Any]] = {}
        for variant, member in by_variant.items():
            for role, execution_key in (
                ("timed", "timed"),
                ("correctness_replay", "replay"),
                ("support_trace_replay", "trace_replay"),
            ):
                execution = member.get(execution_key)
                semantics[(variant, role)] = _execution_semantics(
                    execution,
                    context=f"{pair_id}.{variant}.{execution_key}",
                )
            for role, execution_key, evidence_key in (
                ("correctness_replay", "replay", "replay_evidence"),
                (
                    "support_trace_replay",
                    "trace_replay",
                    "trace_replay_evidence",
                ),
            ):
                execution = member[execution_key]
                correctness[(variant, role)] = _correctness_evidence(
                    execution,
                    member.get(evidence_key),
                    context=f"{pair_id}.{variant}.{execution_key}",
                )

        circuit_digests = {
            value["circuit_semantic_digest"] for value in semantics.values()
        }
        gate_counts = {
            int(value["gates_applied"]) for value in semantics.values()
        }
        qubit_counts = {int(value["qubits"]) for value in semantics.values()}
        _require(
            len(circuit_digests) == 1,
            f"{pair_id}: circuit semantic digests differ",
        )
        _require(
            len(gate_counts) == 1,
            f"{pair_id}: gate counts differ",
        )
        _require(
            len(qubit_counts) == 1,
            f"{pair_id}: qubit counts differ",
        )
        for variant in EXPECTED_VARIANTS:
            variant_semantics = [
                semantics[(variant, role)]
                for role in (
                    "timed",
                    "correctness_replay",
                    "support_trace_replay",
                )
            ]
            _require(
                len(
                    {
                        value["execution_circuit_semantic_digest"]
                        for value in variant_semantics
                    }
                )
                == 1,
                f"{pair_id}: {variant} execution semantic digests differ "
                "across roles",
            )
            _require(
                len(
                    {
                        value["gate_semantic_digests"]
                        for value in variant_semantics
                    }
                )
                == 1,
                f"{pair_id}: {variant} gate semantic digests differ "
                "across roles",
            )
        if auto_plan:
            selected_backend = by_variant["auto"]["timed"][
                "auto_plan_selector_telemetry"
            ]["selected_backend"]
            selected_variant = (
                "certificate"
                if selected_backend == "block_sparse_cuda"
                else "dense"
            )
            for role in (
                "timed",
                "correctness_replay",
                "support_trace_replay",
            ):
                _require(
                    semantics[("auto", role)][
                        "execution_circuit_semantic_digest"
                    ]
                    == semantics[(selected_variant, role)][
                        "execution_circuit_semantic_digest"
                    ]
                    and semantics[("auto", role)][
                        "gate_semantic_digests"
                    ]
                    == semantics[(selected_variant, role)][
                        "gate_semantic_digests"
                    ],
                    f"{pair_id}: automatic execution circuit differs from "
                    f"its selected {selected_variant} child",
                )

        support_digests = {
            value["exact_support_digest"] for value in correctness.values()
        }
        support_counts = {
            int(value["exact_support_amplitudes"])
            for value in correctness.values()
        }
        state_counts = {
            int(value["final_state_amplitudes"])
            for value in correctness.values()
        }
        _require(
            len(support_digests) == 1,
            f"{pair_id}: exact support digests differ across the triad",
        )
        _require(
            len(support_counts) == 1 and len(state_counts) == 1,
            f"{pair_id}: exact support cardinalities differ across the triad",
        )
        for variant in EXPECTED_VARIANTS:
            _require(
                correctness[(variant, "correctness_replay")][
                    "final_state_semantic_digest"
                ]
                == correctness[(variant, "support_trace_replay")][
                    "final_state_semantic_digest"
                ],
                f"{pair_id}: {variant} observer mode changed final-state "
                "semantics",
            )
            replay_relative_l2.append(
                float(
                    correctness[(variant, "correctness_replay")][
                        "relative_l2"
                    ]
                )
            )
            trace_relative_l2.append(
                float(
                    correctness[(variant, "support_trace_replay")][
                        "relative_l2"
                    ]
                )
            )

        calibration_digests: dict[tuple[str, str], str | None] = {}
        for variant, member in by_variant.items():
            for role, execution_key in (
                ("timed", "timed"),
                ("correctness_replay", "replay"),
                ("support_trace_replay", "trace_replay"),
            ):
                value = member[execution_key].get("calibration_digest")
                if variant == "auto":
                    if auto_plan:
                        _require(
                            value is None,
                            f"{pair_id}: calibration-free auto arm "
                            "unexpectedly uses a calibration artifact",
                        )
                        calibration_digests[(variant, role)] = None
                    else:
                        calibration_digests[(variant, role)] = (
                            _calibration_digest(
                                value,
                                f"{pair_id}.{variant}.{execution_key}."
                                "calibration_digest",
                            )
                        )
                else:
                    _require(
                        value is None,
                        f"{pair_id}: forced {variant} unexpectedly uses "
                        "a calibration artifact",
                    )
                    calibration_digests[(variant, role)] = None
        timed_calibration = calibration_digests[("auto", "timed")]
        replay_calibration = calibration_digests[
            ("auto", "correctness_replay")
        ]
        trace_calibration = calibration_digests[
            ("auto", "support_trace_replay")
        ]
        if auto_plan:
            _require(
                timed_calibration is None
                and replay_calibration is None
                and trace_calibration is None,
                f"{pair_id}: calibration-free selector emitted a "
                "calibration digest",
            )
        else:
            _require(
                timed_calibration == replay_calibration,
                f"{pair_id}: timed and correctness replay calibration "
                "differ",
            )
            _require(
                trace_calibration != timed_calibration,
                f"{pair_id}: support trace did not use its distinct "
                "calibration",
            )
            calibration_key = (family, effective_seed)
            expected_calibrations = calibration_by_case.get(calibration_key)
            _require(
                expected_calibrations is not None
                and expected_calibrations["trace-off"]
                == timed_calibration
                and expected_calibrations["trace-on"]
                == trace_calibration,
                f"{pair_id}: auto calibration digests are not exactly "
                "manifest-bound",
            )
            observed_calibrations = {
                "trace-off": str(timed_calibration),
                "trace-on": str(trace_calibration),
            }
            prior_calibrations = used_calibrations.get(calibration_key)
            _require(
                prior_calibrations is None
                or prior_calibrations == observed_calibrations,
                f"{pair_id}: repeated calibration case changed artifacts",
            )
            used_calibrations[calibration_key] = observed_calibrations

        timed_records = {
            variant: by_variant[variant]["timed"]
            for variant in EXPECTED_VARIANTS
        }
        timing_source_field = _timing_source_field(config)
        elapsed = {
            variant: _timed_measurement_ns(
                timed_records[variant],
                config,
                context=f"{pair_id}.{variant}.timed",
            )
            for variant in EXPECTED_VARIANTS
        }
        oracle_ns = min(elapsed["dense"], elapsed["certificate"])
        if elapsed["dense"] < elapsed["certificate"]:
            oracle_variant = "dense"
        elif elapsed["certificate"] < elapsed["dense"]:
            oracle_variant = "certificate"
        else:
            oracle_variant = "tie"
        signed_regret = elapsed["auto"] / oracle_ns - 1.0
        gate_count = next(iter(gate_counts))
        runtime_ns = {
            "dense": elapsed["dense"],
            "certificate": elapsed["certificate"],
            "auto": elapsed["auto"],
            "actual_measured_oracle": oracle_ns,
        }
        throughput = {
            name: gate_count * 1.0e9 / value
            for name, value in runtime_ns.items()
        }
        _require(
            math.isfinite(signed_regret)
            and all(
                math.isfinite(value) and value > 0.0
                for value in throughput.values()
            ),
            f"{pair_id}: finite positive timings overflowed derived "
            "regret or throughput",
        )
        if auto_plan:
            auto_telemetry = _auto_plan_telemetry(
                timed_records["auto"],
                context=f"{pair_id}.auto.timed",
            )
        else:
            auto_telemetry = _auto_telemetry(
                timed_records["auto"],
                context=f"{pair_id}.auto.timed",
                expected_gate_semantic_digests=(
                    None
                    if calibration_selector_plans is None
                    else calibration_selector_plans.get(
                        (family, effective_seed, "trace-off"),
                        ((), ()),
                    )[0]
                ),
                expected_cost_class_keys=(
                    None
                    if calibration_selector_plans is None
                    else calibration_selector_plans.get(
                        (family, effective_seed, "trace-off"),
                        ((), ()),
                    )[1]
                ),
            )
        samples.append(
            {
                "pair_id": pair_id,
                "family": family,
                "instance_seed": instance,
                "layout_seed": layout,
                "system_replicate": replicate,
                "thermal_block": batch,
                "measurement_batch": batch,
                "effective_seed": effective_seed,
                "qubits": next(iter(qubit_counts)),
                "gate_count": gate_count,
                "circuit_semantic_digest": next(iter(circuit_digests)),
                "exact_support_digest": next(iter(support_digests)),
                "actual_measured_oracle": {
                    "name": "actual_measured_oracle",
                    "variant": oracle_variant,
                    "timed_elapsed_ns": oracle_ns,
                },
                "runtime_ns": runtime_ns,
                "throughput_gates_per_second": throughput,
                "signed_regret": signed_regret,
                "regret_formula": (
                    f"auto.timed.{timing_source_field} / "
                    "actual_measured_oracle.timed_elapsed_ns - 1"
                ),
                "auto_calibration": (
                    {
                        "required": False,
                        "artifact_inventory_count": 0,
                    }
                    if auto_plan
                    else {
                        "required": True,
                        "timed_and_correctness_replay":
                            timed_calibration,
                        "support_trace_replay": trace_calibration,
                    }
                ),
                "auto_telemetry": auto_telemetry,
            }
        )

    _require(
        seen_contexts == expected_contexts,
        "auto-policy confirmation context set differs from the exact "
        "preregistered 100-context design",
    )
    schedule_audit = _validate_paired_schedule(pairs)
    expected_schedule_balance = _manifest_schedule_balance(schedule_audit)
    _require(
        _same_json_type_and_value(
            manifest.get("triad_schedule_balance"),
            expected_schedule_balance,
        ),
        "manifest triad_schedule_balance differs from sealed records",
    )
    _require(
        used_calibrations == calibration_by_case,
        "manifest calibration inventory contains unused or missing cases",
    )
    samples.sort(
        key=lambda sample: (
            str(sample["family"]),
            int(sample["thermal_block"]),
            int(sample["instance_seed"]),
            int(sample["layout_seed"]),
            int(sample["system_replicate"]),
            str(sample["pair_id"]),
        )
    )

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_family[str(sample["family"])].append(sample)
    family_summaries: list[dict[str, Any]] = []
    for family in sorted(by_family):
        aggregate = _aggregate_samples(
            by_family[family],
            bootstrap_seed=_family_seed(family),
        )
        family_threshold_pass = (
            aggregate["median_regret"] <= MEDIAN_REGRET_LIMIT
            and aggregate["p95_regret"] <= P95_REGRET_LIMIT
        )
        family_summaries.append(
            {
                "family": family,
                "performance_threshold_pass": family_threshold_pass,
                **aggregate,
            }
        )
    overall = _aggregate_samples(samples, bootstrap_seed=BOOTSTRAP_SEED)

    coverage_pass = all(
        family["instance_count"] >= MINIMUM_INSTANCES
        and family["measurement_batch_count"]
        >= MINIMUM_MEASUREMENT_BATCHES
        for family in family_summaries
    )
    correctness_pass = True
    overall_threshold_pass = (
        overall["median_regret"] <= MEDIAN_REGRET_LIMIT
        and overall["p95_regret"] <= P95_REGRET_LIMIT
    )
    all_family_thresholds_pass = all(
        family["performance_threshold_pass"]
        for family in family_summaries
    )
    performance_gate_pass = (
        overall_threshold_pass
        and all_family_thresholds_pass
        and coverage_pass
        and correctness_pass
    )
    promotion_eligible = (
        artifact_backed
        and manifest_claim_eligible
        and performance_gate_pass
    )
    promotion_reasons = list(manifest_reasons)
    if not manifest_claim_eligible:
        promotion_reasons.append(
            "source manifest is not claim/promotion eligible"
        )
    if not artifact_backed:
        promotion_reasons.append(
            "source sidecars were not independently opened and re-hashed"
        )
    if not coverage_pass:
        promotion_reasons.append(
            "fewer than five independent instances or five measurement "
            "batches in at least one family"
        )
    if overall["median_regret"] > MEDIAN_REGRET_LIMIT:
        promotion_reasons.append("overall median regret exceeds 5%")
    if overall["p95_regret"] > P95_REGRET_LIMIT:
        promotion_reasons.append("overall P95 regret exceeds 10%")
    failed_families = [
        str(family["family"])
        for family in family_summaries
        if not family["performance_threshold_pass"]
    ]
    if failed_families:
        promotion_reasons.append(
            "family regret threshold failed: "
            + ", ".join(failed_families)
        )

    runtime_medians = overall["absolute_runtime_ns"]
    throughput_medians = overall["throughput_gates_per_second"]
    headline_metrics = {
        "accuracy": {
            "pass": correctness_pass,
            "maximum_relative_l2_error": max(
                replay_relative_l2 + trace_relative_l2
            ),
            "relative_l2_error_limit": CORRECTNESS_RELATIVE_L2_LIMIT,
            "structural_false_zero_events": 0,
        },
        "runtime_ms": {
            "automatic": runtime_medians["auto"]["median"] / 1.0e6,
            "cuStateVec": runtime_medians["dense"]["median"] / 1.0e6,
            "block_sparse": (
                runtime_medians["certificate"]["median"] / 1.0e6
            ),
            "measured_best_fixed": (
                runtime_medians["actual_measured_oracle"]["median"]
                / 1.0e6
            ),
            "statistic": "median",
        },
        "throughput_million_gates_per_second": {
            "automatic": (
                throughput_medians["auto"]["median"] / 1.0e6
            ),
            "cuStateVec": (
                throughput_medians["dense"]["median"] / 1.0e6
            ),
            "block_sparse": (
                throughput_medians["certificate"]["median"] / 1.0e6
            ),
            "measured_best_fixed": (
                throughput_medians["actual_measured_oracle"]["median"]
                / 1.0e6
            ),
            "statistic": "median",
        },
        "eligibility": {
            "performance_gate_pass": performance_gate_pass,
            "source_artifacts_verified": artifact_backed,
            "manifest_claim_eligible": manifest_claim_eligible,
            "promotion_eligible": promotion_eligible,
        },
    }

    return {
        "schema_version": 2 if auto_plan else 1,
        "schema_name": (
            SUMMARY_SCHEMA_NAME_V2 if auto_plan else SUMMARY_SCHEMA_NAME
        ),
        "experiment": "jetson-auto-policy-confirmation-summary",
        "source_experiment": SOURCE_EXPERIMENT,
        "measurement_schema": {
            "name": (
                MEASUREMENT_SCHEMA_NAME_V2
                if auto_plan
                else MEASUREMENT_SCHEMA_NAME
            ),
            "timing_source_field": (
                "timed." + _timing_source_field(config)
            ),
            "excluded_timing_fields": (
                [
                    "elapsed_ns",
                    "backend_timed_region_ns",
                    "elapsed_ns_including_layout_preprocessing",
                    "predicted_online_prefix_ns",
                    "predicted_offline_oracle_prefix_ns",
                    "predicted_regret_input_ns",
                ]
                if auto_plan
                else [
                    "backend_timed_region_ns",
                    "elapsed_ns_including_layout_preprocessing",
                    "elapsed_ns_including_transformation_preprocessing",
                    "predicted_online_prefix_ns",
                    "predicted_offline_oracle_prefix_ns",
                    "predicted_regret_input_ns",
                ]
            ),
            "actual_measured_oracle": {
                "name": "actual_measured_oracle",
                "definition": (
                    "min(forced_dense.timed."
                    + _timing_source_field(config)
                    + ", forced_certificate.timed."
                    + _timing_source_field(config)
                    + ")"
                ),
                "prediction_based": False,
            },
            "regret": {
                "name": "signed_actual_measured_regret",
                "definition": (
                    "auto.timed."
                    + _timing_source_field(config)
                    + " / actual_measured_oracle.timed_elapsed_ns - 1"
                ),
                "clamped": False,
            },
            "p95_method": "nearest_rank",
            "measurement_batch_source_field": "thermal_block",
        },
        "source_qualification": qualification,
        "manifest_claim_eligible": manifest_claim_eligible,
        "source_artifacts_verified": artifact_backed,
        "campaign_design": {
            "profile": _auto_policy_profile(config),
            "families": list(expected_families),
            "instance_seeds": list(expected_instance_seeds),
            "layout_seeds": list(expected_layout_seeds),
            "system_replicates": list(expected_system_replicates),
            "measurement_batches": list(expected_thermal_blocks),
            "measurement_batch_count": len(expected_thermal_blocks),
            "pair_count": expected_pair_count,
            "record_count": expected_record_count,
        },
        "headline_metrics": headline_metrics,
        "selector_contract": {
            "policy": (
                AUTO_PLAN_CONTROLLER_KIND
                if auto_plan
                else "multi_signature_remaining_horizon_portfolio"
            ),
            "calibration_required": not auto_plan,
            "calibration_artifact_inventory_count":
                len(manifest.get("calibration_artifact_inventory", [])),
            "calibration_artifact_inventory_sha256": (
                manifest.get("calibration_artifact_inventory_sha256")
                if not auto_plan
                else _canonical_sha256([])
            ),
            "runtime_gate_selector_evaluations": (
                0 if auto_plan else None
            ),
        },
        "performance_gate_pass": performance_gate_pass,
        "promotion_eligible": promotion_eligible,
        "promotion_reasons": promotion_reasons,
        "performance_gate": {
            "pass": performance_gate_pass,
            "median_regret_limit": MEDIAN_REGRET_LIMIT,
            "p95_regret_limit": P95_REGRET_LIMIT,
            "minimum_instances": MINIMUM_INSTANCES,
            "minimum_measurement_batches":
                MINIMUM_MEASUREMENT_BATCHES,
            "coverage_pass": coverage_pass,
            "all_correctness_pass": correctness_pass,
            "overall_threshold_pass": overall_threshold_pass,
            "all_family_thresholds_pass": all_family_thresholds_pass,
            "failed_families": failed_families,
            "evaluated_scope": (
                "overall and every preregistered family, using signed "
                "per-pair measured regret without family weighting"
            ),
        },
        "correctness": {
            "pass": correctness_pass,
            "declared_relative_l2_limit":
                CORRECTNESS_RELATIVE_L2_LIMIT,
            "correctness_replay_records": len(records),
            "support_trace_replay_records": len(records),
            "maximum_correctness_replay_relative_l2":
                max(replay_relative_l2),
            "maximum_support_trace_replay_relative_l2":
                max(trace_relative_l2),
            "triad_exact_support_digest_matches": len(pairs),
            "structural_false_zero_events": 0,
        },
        "pair_count": len(pairs),
        "record_count": len(records),
        "paired_schedule": {
            "manifest_schedule_sha256": manifest["schedule_sha256"],
            "manifest_balance_claim": expected_schedule_balance,
            **schedule_audit,
        },
        "families": family_summaries,
        "overall": overall,
        "samples": samples,
    }


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = (
        json.dumps(
            value,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _strict_json_loads(payload: str, *, context: str) -> Any:
    def reject_constant(token: str) -> None:
        raise ValueError(f"non-finite JSON constant {token}")

    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    def require_finite_tree(value: Any, path: str) -> None:
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError(f"non-finite JSON number at {path}")
            return
        if isinstance(value, list):
            for index, item in enumerate(value):
                require_finite_tree(item, f"{path}[{index}]")
            return
        if isinstance(value, dict):
            for key, item in value.items():
                require_finite_tree(item, f"{path}.{key}")

    try:
        value = json.loads(
            payload,
            parse_constant=reject_constant,
            object_pairs_hook=reject_duplicate_keys,
        )
        require_finite_tree(value, "$")
        return value
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{context} is not strict JSON: {error}") from error


def _load_json_object(path: Path, *, context: str) -> dict[str, Any]:
    value = _strict_json_loads(
        path.read_text(encoding="utf-8"),
        context=context,
    )
    _require(isinstance(value, dict), f"{context} is not a JSON object")
    return value


def _load_jsonl_objects(path: Path, *, context: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line:
            continue
        value = _strict_json_loads(
            line,
            context=f"{context}:{line_number}",
        )
        _require(
            isinstance(value, dict),
            f"{context}:{line_number} is not a JSON object",
        )
        result.append(value)
    return result


def _verify_file_inventory(
    root: Path,
    inventory: object,
    *,
    context: str,
) -> None:
    _require(
        isinstance(inventory, list) and bool(inventory),
        f"{context} is missing",
    )
    seen: set[str] = set()
    for index, entry in enumerate(inventory):
        _require(
            isinstance(entry, dict)
            and set(entry) == {"path", "sha256", "size_bytes"},
            f"{context}[{index}] has an invalid schema",
        )
        relative = _identifier(
            entry.get("path"), f"{context}[{index}].path"
        )
        declared_size = _integer(
            entry.get("size_bytes"),
            f"{context}[{index}].size_bytes",
        )
        _require(
            relative not in seen,
            f"{context} contains a duplicate path",
        )
        seen.add(relative)
        candidate = (root / relative).resolve()
        _require(
            candidate.is_relative_to(root)
            and candidate.is_file()
            and sha256(candidate) == entry.get("sha256")
            and candidate.stat().st_size == declared_size,
            f"{context}[{index}] file identity differs",
        )


def _verify_auto_plan_source_artifacts(
    *,
    records_path: Path,
    manifest_path: Path,
    config_path: Path,
    runner_path: Path,
    records: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    source_root: Path | None,
) -> dict[
    tuple[str, int, str],
    tuple[tuple[str, ...], tuple[str, ...]],
]:
    """Verify a calibration-free campaign directly against frozen sources."""

    root = manifest_path.resolve().parent
    repository_root = (
        source_root
        if source_root is not None
        else Path(__file__).resolve().parents[1]
    ).resolve()
    _require(
        repository_root.is_dir(),
        "campaign source root is missing",
    )
    _require(
        _repository_source_git_head(repository_root)
        == manifest.get("source_git_head"),
        "manifest source_git_head differs from frozen source HEAD",
    )
    _require(
        records_path.resolve() == (root / "records.json").resolve()
        and manifest_path.resolve() == (root / "manifest.json").resolve(),
        "records and manifest must be canonical artifact siblings",
    )
    _require(
        manifest.get("records_sha256") == sha256(records_path)
        and manifest.get("config_sha256") == sha256(config_path),
        "manifest records/config file binding differs",
    )

    expected_schedule = _expected_schedule(config)
    _, expected_record_count = _campaign_counts(config)
    schedule_path = root / "schedule.jsonl"
    _require(
        schedule_path.is_file()
        and sha256(schedule_path) == manifest.get("schedule_sha256")
        and _load_jsonl_objects(
            schedule_path, context="campaign schedule"
        )
        == expected_schedule,
        "campaign schedule sidecar differs from reconstruction",
    )

    platform_value = _identifier(
        config.get("platform_profile"), "config.platform_profile"
    )
    platform_path = Path(platform_value)
    if not platform_path.is_absolute():
        platform_path = (repository_root / platform_path).resolve()
    runner_source = repository_root / "scripts/run_paper_a_confirmation.py"
    selector_source_value = _identifier(
        manifest.get("auto_plan_selector_source_path"),
        "manifest.auto_plan_selector_source_path",
    )
    selector_source = (repository_root / selector_source_value).resolve()
    runner_path = runner_path.resolve()
    _require(
        platform_path.is_file()
        and sha256(platform_path) == manifest.get("platform_sha256")
        and runner_source.is_file()
        and sha256(runner_source) == manifest.get("runner_source_sha256")
        and runner_path.is_file()
        and os.access(runner_path, os.X_OK)
        and sha256(runner_path) == manifest.get("runner_sha256"),
        "runner/config/platform differs from the frozen campaign",
    )
    _require(
        selector_source_value == AUTO_PLAN_SELECTOR_SOURCE_PATH
        and selector_source.is_relative_to(repository_root)
        and selector_source.is_file()
        and sha256(selector_source)
        == manifest.get("auto_plan_selector_source_sha256")
        and _same_json_type_and_value(
            manifest.get("auto_plan_selector_policy"),
            AUTO_PLAN_SELECTOR_POLICY,
        )
        and manifest.get("auto_plan_selector_policy_digest")
        == _auto_plan_selector_policy_digest(),
        "calibration-free selector source/policy seal differs",
    )

    sidecars = {
        "provenance_sha256": root / "provenance.json",
        "task_telemetry_join_sha256":
            root / "thermal/task-telemetry-join.jsonl",
        "qualification_sha256": root / "thermal/qualification.json",
        "clock_preflight_sha256": root / "thermal/clock-preflight.json",
    }
    for field, path in sidecars.items():
        _require(
            path.is_file() and sha256(path) == manifest.get(field),
            f"{path.name} differs from manifest {field}",
        )
    joins = _load_jsonl_objects(
        sidecars["task_telemetry_join_sha256"],
        context="task telemetry join",
    )
    _require(
        len(joins) == expected_record_count,
        "task telemetry join does not cover every timed arm",
    )
    qualification = _load_json_object(
        sidecars["qualification_sha256"],
        context="campaign qualification",
    )
    _require(
        qualification.get("qualification") == "claim_eligible"
        and qualification.get("reasons") == [],
        "campaign thermal/clock qualification is not claim eligible",
    )
    _load_json_object(
        sidecars["clock_preflight_sha256"],
        context="campaign clock preflight",
    )
    for inventory_field in (
        "raw_thermal_telemetry_inventory",
        "parsed_thermal_telemetry_inventory",
    ):
        inventory = manifest.get(inventory_field)
        _require(
            manifest.get(f"{inventory_field}_sha256")
            == _canonical_sha256(inventory),
            f"manifest {inventory_field} hash differs",
        )
        _verify_file_inventory(root, inventory, context=inventory_field)

    provenance = _load_json_object(
        sidecars["provenance_sha256"], context="campaign provenance"
    )
    provenance_fields = (
        "config_sha256",
        "platform_sha256",
        "runner_sha256",
        "runner_source_sha256",
        "source_git_head",
        "schedule_sha256",
        "campaign_policy_history",
        "campaign_policy_digest",
        "triad_schedule_balance",
        "role_command_inventory",
        "role_command_inventory_sha256",
        "execution_policy_digest_inventory",
        "execution_policy_digest_inventory_sha256",
        "observer_evidence_policy_digest_inventory",
        "observer_evidence_policy_digest_inventory_sha256",
        "auto_selector_decision_path_inventory",
        "auto_selector_decision_path_inventory_sha256",
        "calibration_artifact_inventory",
        "calibration_artifact_inventory_sha256",
        "auto_plan_selector_policy",
        "auto_plan_selector_policy_digest",
        "auto_plan_selector_source_path",
        "auto_plan_selector_source_sha256",
    )
    _require(
        provenance.get("schema_version") == 2
        and all(
            provenance.get(field) == manifest.get(field)
            for field in provenance_fields
        )
        and provenance.get("operator_clock_lock_asserted") is True,
        "campaign provenance differs from final manifest",
    )

    try:
        from run_paper_a_confirmation import role_command_inventory
    except ModuleNotFoundError:  # pragma: no cover
        from scripts.run_paper_a_confirmation import (  # type: ignore
            role_command_inventory,
        )
    families = {
        str(family["id"]): family for family in config["families"]
    }
    variants = {
        str(variant["id"]): variant for variant in config["variants"]
    }
    expected_commands = role_command_inventory(
        expected_schedule,
        families,
        variants,
        runner_path,
        platform_path,
        dict(config),
    )
    _require(
        _same_json_type_and_value(
            manifest.get("role_command_inventory"), expected_commands
        )
        and manifest.get("role_command_inventory_sha256")
        == _canonical_sha256(expected_commands),
        "manifest role-command inventory differs from reconstruction",
    )
    _validate_manifest(records, manifest, config, expected_schedule)
    _validate_record_and_manifest_seals(
        records,
        manifest,
        config,
        {},
    )
    return {}


def _verify_source_artifacts(
    *,
    records_path: Path,
    manifest_path: Path,
    config_path: Path,
    runner_path: Path,
    records: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
    source_root: Path | None = None,
) -> dict[
    tuple[str, int, str],
    tuple[tuple[str, ...], tuple[str, ...]],
]:
    """Open every claim-bearing sidecar and independently re-check its seal."""

    _validate_preregistered_config(config)
    if _uses_auto_plan_selector(config):
        return _verify_auto_plan_source_artifacts(
            records_path=records_path,
            manifest_path=manifest_path,
            config_path=config_path,
            runner_path=runner_path,
            records=records,
            manifest=manifest,
            config=config,
            source_root=source_root,
        )

    root = manifest_path.resolve().parent
    repository_root = (
        source_root
        if source_root is not None
        else Path(__file__).resolve().parents[1]
    ).resolve()
    _require(
        repository_root.is_dir(),
        "campaign source root is missing",
    )
    _require(
        _repository_source_git_head(repository_root)
        == manifest.get("source_git_head"),
        "manifest source_git_head differs from frozen source HEAD",
    )
    _require(
        records_path.resolve() == (root / "records.json").resolve()
        and manifest_path.resolve() == (root / "manifest.json").resolve(),
        "records and manifest must be canonical artifact siblings",
    )
    _require(
        manifest.get("records_sha256") == sha256(records_path)
        and manifest.get("config_sha256") == sha256(config_path),
        "manifest records/config file binding differs",
    )

    expected_schedule = _expected_schedule(config)
    schedule_path = root / "schedule.jsonl"
    _require(
        schedule_path.is_file()
        and sha256(schedule_path) == manifest.get("schedule_sha256")
        and _load_jsonl_objects(
            schedule_path, context="campaign schedule"
        )
        == expected_schedule,
        "campaign schedule sidecar differs from reconstruction",
    )

    platform_value = _identifier(
        config.get("platform_profile"), "config.platform_profile"
    )
    platform_path = Path(platform_value)
    if not platform_path.is_absolute():
        platform_path = (repository_root / platform_path).resolve()
    _require(
        platform_path.is_file()
        and sha256(platform_path) == manifest.get("platform_sha256"),
        "platform profile differs from manifest",
    )
    runner_source = repository_root / "scripts/run_paper_a_confirmation.py"
    _require(
        runner_source.is_file()
        and sha256(runner_source)
        == manifest.get("runner_source_sha256"),
        "campaign runner source differs from manifest",
    )

    preparation_path = Path(
        _identifier(
            manifest.get("calibration_preparation_manifest"),
            "manifest.calibration_preparation_manifest",
        )
    ).resolve()
    _require(
        preparation_path.is_file()
        and sha256(preparation_path)
        == manifest.get("calibration_preparation_manifest_sha256"),
        "calibration preparation manifest differs",
    )
    preparation_script = (
        repository_root
        / "scripts/prepare_jetson_auto_policy_calibrations.py"
    )
    verified = subprocess.run(
        [
            sys.executable,
            str(preparation_script),
            "--verify-manifest",
            str(preparation_path),
        ],
        cwd=repository_root,
        text=True,
        capture_output=True,
        check=False,
    )
    _require(
        verified.returncode == 0,
        "calibration preparation verification failed: "
        + verified.stderr[-4096:],
    )
    preparation = _load_json_object(
        preparation_path, context="calibration preparation manifest"
    )
    preparation_runner_path = Path(
        _identifier(preparation.get("runner"), "preparation.runner")
    ).resolve()
    runner_path = runner_path.resolve()
    _require(
        preparation_runner_path.is_file()
        and sha256(preparation_runner_path)
        == preparation.get("runner_sha256")
        and runner_path.is_file()
        and os.access(runner_path, os.X_OK)
        and sha256(runner_path) == manifest.get("runner_sha256")
        == preparation.get("runner_sha256")
        and preparation.get("config_sha256")
        == manifest.get("config_sha256")
        and preparation.get("platform_sha256")
        == manifest.get("platform_sha256"),
        "runner/config/platform differs from qualified preparation",
    )
    preparation_bindings = {
        "calibration_preparation_manifest_portfolio_inventory_sha256":
            "portfolio_inventory_sha256",
        "calibration_preparation_manifest_artifact_inventory_sha256":
            "artifact_inventory_sha256",
        "calibration_preparation_manifest_training_members_sha256":
            "training_members_sha256",
        "calibration_preparation_manifest_periodic_attestations_sha256":
            "periodic_clock_attestations_sha256",
        "calibration_preparation_manifest_qualification_sha256":
            "calibration_qualification_sha256",
        "calibration_preparation_manifest_git_sha": "git_sha",
    }
    _require(
        all(
            manifest.get(manifest_field)
            == preparation.get(preparation_field)
            for manifest_field, preparation_field
            in preparation_bindings.items()
        ),
        "campaign preparation bindings differ from preparation manifest",
    )

    calibration_inventory = manifest.get("calibration_artifact_inventory")
    _require(
        isinstance(calibration_inventory, list)
        and len(calibration_inventory)
        == len(EXPECTED_FAMILIES) * len(EXPECTED_INSTANCE_SEEDS) * 2,
        "campaign must bind exactly 40 calibration portfolios",
    )
    prepared_portfolios = preparation.get("portfolio_inventory")
    _require(
        isinstance(prepared_portfolios, list),
        "preparation portfolio inventory is missing",
    )
    normalized_entries: list[dict[str, Any]] = []
    for index, entry in enumerate(prepared_portfolios):
        _require(
            isinstance(entry, dict),
            f"preparation portfolio_inventory[{index}] is invalid",
        )
        family = _identifier(
            entry.get("family"),
            f"preparation portfolio_inventory[{index}].family",
        )
        effective_seed = _integer(
            entry.get("effective_seed"),
            f"preparation portfolio_inventory[{index}].effective_seed",
        )
        path = Path(
            _identifier(
                entry.get("path"),
                f"preparation portfolio_inventory[{index}].path",
            )
        ).resolve()
        portfolio_sha = entry.get("sha256")
        _require(
            isinstance(portfolio_sha, str)
            and _RAW_SHA256.fullmatch(portfolio_sha) is not None,
            f"preparation portfolio_inventory[{index}].sha256 is invalid",
        )
        calibration_digest = _calibration_digest(
            entry.get("calibration_digest"),
            (
                f"preparation portfolio_inventory[{index}]."
                "calibration_digest"
            ),
        )
        trace_mode = _identifier(
            entry.get("trace_mode"),
            f"preparation portfolio_inventory[{index}].trace_mode",
        )
        _require(
            trace_mode in {"trace-off", "trace-on"},
            f"preparation portfolio_inventory[{index}].trace_mode is invalid",
        )
        normalized_entries.append(
            {
                "variant": "auto",
                "family": family,
                "effective_seed": effective_seed,
                "path": str(path),
                "sha256": portfolio_sha,
                "calibration_digest": calibration_digest,
                "trace_mode": trace_mode,
            }
        )
    normalized_prepared = sorted(
        normalized_entries,
        key=lambda entry: (
            entry["variant"],
            entry["family"],
            entry["effective_seed"],
            entry["trace_mode"],
        ),
    )
    _require(
        len(normalized_prepared) == len(prepared_portfolios)
        and _same_json_type_and_value(
            normalized_prepared, calibration_inventory
        ),
        "campaign calibration inventory differs from qualified preparation",
    )
    calibration_selector_plans: dict[
        tuple[str, int, str],
        tuple[tuple[str, ...], tuple[str, ...]],
    ] = {}
    for index, entry in enumerate(calibration_inventory):
        _require(
            isinstance(entry, dict),
            f"calibration inventory[{index}] is invalid",
        )
        path = Path(
            _identifier(
                entry.get("path"),
                f"calibration inventory[{index}].path",
            )
        ).resolve()
        _require(
            path.is_file()
            and sha256(path) == entry.get("sha256")
            and _fnv1a64(path) == entry.get("calibration_digest"),
            f"calibration inventory[{index}] file differs",
        )
        calibration = _load_json_object(
            path, context=f"calibration inventory[{index}]"
        )
        planned_semantics = calibration.get(
            "planned_gate_semantic_digests"
        )
        planned_cost_classes = calibration.get(
            "planned_gate_cost_class_keys"
        )
        _require(
            isinstance(planned_semantics, list)
            and bool(planned_semantics)
            and isinstance(planned_cost_classes, list)
            and len(planned_cost_classes) == len(planned_semantics)
            and all(
                isinstance(value, str) and bool(value)
                for value in planned_semantics
            )
            and all(
                isinstance(value, str) and bool(value)
                for value in planned_cost_classes
            ),
            f"calibration inventory[{index}] selector plan is invalid",
        )
        calibration_key = (
            _identifier(
                entry.get("family"),
                f"calibration inventory[{index}].family",
            ),
            _integer(
                entry.get("effective_seed"),
                f"calibration inventory[{index}].effective_seed",
            ),
            _identifier(
                entry.get("trace_mode"),
                f"calibration inventory[{index}].trace_mode",
            ),
        )
        _require(
            calibration_key not in calibration_selector_plans,
            f"calibration inventory[{index}] duplicates a selector plan",
        )
        calibration_selector_plans[calibration_key] = (
            tuple(planned_semantics),
            tuple(planned_cost_classes),
        )

    sidecars = {
        "provenance_sha256": root / "provenance.json",
        "task_telemetry_join_sha256":
            root / "thermal/task-telemetry-join.jsonl",
        "qualification_sha256": root / "thermal/qualification.json",
        "clock_preflight_sha256": root / "thermal/clock-preflight.json",
    }
    for field, path in sidecars.items():
        _require(
            path.is_file() and sha256(path) == manifest.get(field),
            f"{path.name} differs from manifest {field}",
        )
    joins = _load_jsonl_objects(
        sidecars["task_telemetry_join_sha256"],
        context="task telemetry join",
    )
    _require(
        len(joins) == EXPECTED_RECORD_COUNT,
        "task telemetry join does not cover all 300 timed arms",
    )
    qualification = _load_json_object(
        sidecars["qualification_sha256"],
        context="campaign qualification",
    )
    _require(
        qualification.get("qualification") == "claim_eligible"
        and qualification.get("reasons") == [],
        "campaign thermal/clock qualification is not claim eligible",
    )
    _load_json_object(
        sidecars["clock_preflight_sha256"],
        context="campaign clock preflight",
    )

    for inventory_field in (
        "raw_thermal_telemetry_inventory",
        "parsed_thermal_telemetry_inventory",
    ):
        inventory = manifest.get(inventory_field)
        _require(
            manifest.get(f"{inventory_field}_sha256")
            == _canonical_sha256(inventory),
            f"manifest {inventory_field} hash differs",
        )
        _verify_file_inventory(root, inventory, context=inventory_field)

    provenance = _load_json_object(
        sidecars["provenance_sha256"], context="campaign provenance"
    )
    provenance_fields = (
        "config_sha256",
        "platform_sha256",
        "runner_sha256",
        "runner_source_sha256",
        "source_git_head",
        "schedule_sha256",
        "campaign_policy_history",
        "campaign_policy_digest",
        "triad_schedule_balance",
        "role_command_inventory",
        "role_command_inventory_sha256",
        "calibration_artifact_inventory",
        "calibration_artifact_inventory_sha256",
        "execution_policy_digest_inventory",
        "execution_policy_digest_inventory_sha256",
        "observer_evidence_policy_digest_inventory",
        "observer_evidence_policy_digest_inventory_sha256",
        "auto_selector_decision_path_inventory",
        "auto_selector_decision_path_inventory_sha256",
        "calibration_preparation_manifest",
        "calibration_preparation_manifest_sha256",
        "calibration_preparation_manifest_portfolio_inventory_sha256",
        "calibration_preparation_manifest_artifact_inventory_sha256",
        "calibration_preparation_manifest_training_members_sha256",
        "calibration_preparation_manifest_periodic_attestations_sha256",
        "calibration_preparation_manifest_qualification_sha256",
        "calibration_preparation_manifest_git_sha",
    )
    _require(
        all(
            provenance.get(field) == manifest.get(field)
            for field in provenance_fields
        )
        and provenance.get("operator_clock_lock_asserted") is True,
        "campaign provenance differs from final manifest",
    )

    try:
        from run_paper_a_confirmation import role_command_inventory
    except ModuleNotFoundError:  # pragma: no cover
        from scripts.run_paper_a_confirmation import (  # type: ignore
            role_command_inventory,
        )
    families = {
        str(family["id"]): family for family in config["families"]
    }
    variants = {
        str(variant["id"]): variant for variant in config["variants"]
    }
    expected_commands = role_command_inventory(
        expected_schedule,
        families,
        variants,
        runner_path,
        platform_path,
        dict(config),
    )
    _require(
        _same_json_type_and_value(
            manifest.get("role_command_inventory"), expected_commands
        )
        and manifest.get("role_command_inventory_sha256")
        == _canonical_sha256(expected_commands),
        "manifest role-command inventory differs from reconstruction",
    )

    _validate_record_and_manifest_seals(
        records,
        manifest,
        config,
        calibration_selector_plans,
    )
    return calibration_selector_plans


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and summarize the final dense/certificate/auto "
            "Jetson confirmation"
        )
    )
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        help=(
            "frozen campaign source root; defaults to the summarizer "
            "repository"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    records = _strict_json_loads(
        arguments.records.read_text(encoding="utf-8"),
        context="records",
    )
    manifest = _strict_json_loads(
        arguments.manifest.read_text(encoding="utf-8"),
        context="manifest",
    )
    config = _strict_json_loads(
        arguments.config.read_text(encoding="utf-8"),
        context="config",
    )
    _require(
        isinstance(records, list)
        and all(isinstance(record, dict) for record in records),
        "records must be an array of objects",
    )
    _require(isinstance(manifest, dict), "manifest must be an object")
    _require(isinstance(config, dict), "config must be an object")
    _require(
        manifest.get("records_sha256") == sha256(arguments.records),
        "manifest does not bind records SHA-256",
    )
    calibration_selector_plans = _verify_source_artifacts(
        records_path=arguments.records,
        manifest_path=arguments.manifest,
        config_path=arguments.config,
        runner_path=arguments.runner,
        records=records,
        manifest=manifest,
        config=config,
        source_root=arguments.source_root,
    )
    result = summarize(
        records,
        manifest,
        config,
        artifact_backed=True,
        calibration_selector_plans=calibration_selector_plans,
    )
    result["source"] = {
        "records_sha256": manifest["records_sha256"],
        "manifest_sha256": sha256(arguments.manifest),
        "manifest_records": manifest["records"],
        "config_sha256": manifest["config_sha256"],
        "platform_sha256": manifest["platform_sha256"],
        "runner_sha256": manifest["runner_sha256"],
        "runner_source_sha256": manifest["runner_source_sha256"],
        "source_git_head": manifest["source_git_head"],
        "schedule_sha256": manifest["schedule_sha256"],
        "provenance_sha256": manifest["provenance_sha256"],
        "source_artifacts_verified": True,
        "calibration_artifact_inventory_sha256": (
            manifest.get("calibration_artifact_inventory_sha256")
            if not _uses_auto_plan_selector(config)
            else _canonical_sha256([])
        ),
        "auto_plan_selector_policy_digest": manifest.get(
            "auto_plan_selector_policy_digest"
        ),
        "auto_plan_selector_source_sha256": manifest.get(
            "auto_plan_selector_source_sha256"
        ),
    }
    write_json(arguments.output, result)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
