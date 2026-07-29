#!/usr/bin/env python3
"""Run a fully-crossed, telemetry-sealed Jetson Paper-A confirmation campaign.

This script intentionally has a separate configuration schema from the small
exploratory screening runner.  It records actual circuit seeds derived from
independent instance/layout axes, randomizes backend order within every
thermal block, and downgrades the completed artifact unless the platform clock
contract is evidenced by timestamped telemetry.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import re
import string
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from confirmation_schedule import build_schedule  # noqa: E402
from evidence_contract import validate_final_state_evidence  # noqa: E402
from jetson_telemetry import (  # noqa: E402
    TegrastatsCapture,
    capture_clock_preflight,
    evaluate_claim_qualification,
    join_tasks_to_samples,
    validate_clock_preflight,
)

TIMED_ROLE = "timed"
CORRECTNESS_REPLAY_ROLE = "correctness_replay"
SUPPORT_TRACE_REPLAY_ROLE = "support_trace_replay"
INVOCATION_ROLES = frozenset(
    {TIMED_ROLE, CORRECTNESS_REPLAY_ROLE, SUPPORT_TRACE_REPLAY_ROLE}
)
CONFIG_SCHEMA_VERSION = 2
ARTIFACT_SCHEMA_VERSION = 3
CAMPAIGN_POLICY_HISTORY = (
    "jetson-paper-a-confirmation-execution-policy-v2"
)
EXECUTION_POLICY_DIGEST_SCOPE = (
    "complete_cli_state_evolution_policy_v3_observer_choices_excluded"
)
OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE = (
    "complete_cli_observer_evidence_policy_v1_sync_export_trace_choices"
)
SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
FULL_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHORT_GIT_SHA_RE = re.compile(r"^[0-9a-f]{12}$")
CALIBRATION_REQUIRED_BACKENDS = frozenset({
    "auto",
    "auto_cuda",
    "auto_cuda_cuquantum",
    "auto_cuda_cuquantum_portfolio",
})
AUTO_PLAN_BACKEND = "auto_cuda_cuquantum_plan"
AUTO_PLAN_CONTROLLER_KIND = "pre_run_registered_gate_mix_v1"
AUTO_POLICY_PROFILE_V1 = "jetson-q18-auto-policy-heldout-v1"
AUTO_POLICY_PROFILE_V2 = "jetson-q18-auto-policy-heldout-v2"
AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS = [
    3079,
    6151,
    12289,
    24593,
    49157,
]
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
CALIBRATION_TEMPLATE_REQUIRED_FIELDS = frozenset(
    {"family", "effective_seed"}
)
CALIBRATION_TEMPLATE_OPTIONAL_FIELDS = frozenset({"trace_mode"})
TRACE_OFF_CALIBRATION = "trace-off"
TRACE_ON_CALIBRATION = "trace-on"
SHARED_CALIBRATION = "shared"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_bytes(value) + b"\n")
    os.replace(temporary, path)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        for record in records:
            stream.write(canonical_bytes(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    result: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected JSON object")
        result.append(value)
    return result


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def _is_nonnegative_integer(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_finite_nonnegative_float(value: Any) -> bool:
    return (
        type(value) is float
        and math.isfinite(value)
        and value >= 0.0
    )


def campaign_policy_digest(config: dict[str, Any]) -> str:
    """Bind every checked-in campaign choice to one versioned digest."""

    envelope = {
        "history": CAMPAIGN_POLICY_HISTORY,
        "config": config,
    }
    return "sha256:" + hashlib.sha256(canonical_bytes(envelope)).hexdigest()


def auto_plan_selector_policy_digest() -> str:
    """Return the source-level digest of the calibration-free selector rule."""

    return (
        "sha256:"
        + hashlib.sha256(canonical_bytes(AUTO_PLAN_SELECTOR_POLICY)).hexdigest()
    )


def uses_auto_plan_selector(config: dict[str, Any]) -> bool:
    variants = config.get("variants")
    return (
        isinstance(variants, list)
        and any(
            isinstance(variant, dict)
            and variant.get("id") == "auto"
            and variant.get("backend") == AUTO_PLAN_BACKEND
            for variant in variants
        )
    )


def validate_balanced_triad_schedule(
    schedule: list[dict[str, Any]],
    family_ids: set[str],
) -> dict[str, Any]:
    """Validate contiguous triads and six-way arm-order balance."""

    permutations = {
        tuple(permutation)
        for permutation in itertools.permutations(
            ("dense", "certificate", "auto")
        )
    }
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in schedule:
        by_pair[str(task["pair_id"])].append(task)
    require(len(by_pair) == 100, "auto-policy schedule must have 100 pairs")
    overall: Counter[tuple[str, ...]] = Counter()
    per_family: dict[str, Counter[tuple[str, ...]]] = {
        family_id: Counter() for family_id in family_ids
    }
    for pair_id, tasks in by_pair.items():
        ordered = sorted(
            tasks, key=lambda task: int(task["global_randomized_order"])
        )
        positions = [int(task["global_randomized_order"]) for task in ordered]
        require(
            len(ordered) == 3
            and positions == list(range(positions[0], positions[0] + 3))
            and len({int(task["thermal_block"]) for task in ordered}) == 1,
            f"pair {pair_id} is not a contiguous timed triad",
        )
        permutation = tuple(str(task["variant"]) for task in ordered)
        require(
            permutation in permutations
            and all(
                task.get("pair_variant_permutation") == list(permutation)
                and task.get("pair_variant_position") == index
                for index, task in enumerate(ordered)
            ),
            f"pair {pair_id} arm permutation is invalid",
        )
        family_id = str(ordered[0]["cell_id"])
        require(
            family_id in per_family
            and all(str(task["cell_id"]) == family_id for task in ordered),
            f"pair {pair_id} family identity is invalid",
        )
        overall[permutation] += 1
        per_family[family_id][permutation] += 1

    def counts(counter: Counter[tuple[str, ...]]) -> list[int]:
        values = [counter[permutation] for permutation in sorted(permutations)]
        require(
            max(values) - min(values) <= 1,
            "triad arm permutations are not balanced",
        )
        return values

    counts(overall)
    for counter in per_family.values():
        counts(counter)
    return {
        "schema": "balanced-contiguous-triad-schedule-v1",
        "pair_count": len(by_pair),
        "timed_arms_per_pair": 3,
        "all_timed_arms_contiguous": True,
        "permutation_counts": {
            "/".join(permutation): overall[permutation]
            for permutation in sorted(permutations)
        },
        "per_family_permutation_counts": {
            family: {
                "/".join(permutation): counter[permutation]
                for permutation in sorted(permutations)
            }
            for family, counter in sorted(per_family.items())
        },
        "maximum_permutation_imbalance": 1,
        "untimed_roles_after_all_timed_triads": True,
    }


def validate_checkpoint_schedule_binding(
    item: dict[str, Any],
    expected_task: dict[str, Any],
    *,
    checkpoint: str,
) -> None:
    require(
        all(item.get(key) == value for key, value in expected_task.items())
        and item.get("family") == expected_task["cell_id"],
        f"{checkpoint} record differs from the exact sealed schedule row",
    )


def validate_calibration_template(template: str, variant_id: str) -> None:
    require(bool(template), f"variant {variant_id}.calibration_template is empty")
    try:
        parsed = list(string.Formatter().parse(template))
    except ValueError as error:
        raise ValueError(
            f"variant {variant_id}.calibration_template is malformed: {error}"
        ) from error
    fields: list[str] = []
    for _, field, format_spec, conversion in parsed:
        if field is None:
            continue
        require(
            field
            in (
                CALIBRATION_TEMPLATE_REQUIRED_FIELDS
                | CALIBRATION_TEMPLATE_OPTIONAL_FIELDS
            )
            and not format_spec
            and conversion is None,
            f"variant {variant_id}.calibration_template has an invalid "
            "placeholder",
        )
        fields.append(field)
    require(
        len(fields) == len(set(fields)),
        f"variant {variant_id}.calibration_template repeats a placeholder",
    )
    require(
        CALIBRATION_TEMPLATE_REQUIRED_FIELDS.issubset(fields),
        f"variant {variant_id}.calibration_template must contain "
        "{family} and {effective_seed}",
    )


def calibration_trace_mode(role: str) -> str:
    require(role in INVOCATION_ROLES, f"invalid invocation role: {role}")
    return (
        TRACE_ON_CALIBRATION
        if role == SUPPORT_TRACE_REPLAY_ROLE
        else TRACE_OFF_CALIBRATION
    )


def calibration_template_uses_trace_mode(variant: dict[str, Any]) -> bool:
    template = variant.get("calibration_template")
    if not isinstance(template, str):
        return False
    return any(
        field == "trace_mode"
        for _, field, _, _ in string.Formatter().parse(template)
    )


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict), "confirmation config must be an object")
    require(
        config.get("schema_version") == CONFIG_SCHEMA_VERSION,
        "unsupported confirmation schema",
    )
    require(config.get("experiment") == "jetson-paper-a-confirmation",
            "wrong confirmation experiment")
    require(config.get("confirmation_only") is True,
            "confirmation_only must be explicitly true")
    require(config.get("screening_only") is not True,
            "confirmation config must not be a screening config")
    for key in ("families", "variants", "instance_seeds", "layout_seeds",
                "system_replicates", "thermal_blocks"):
        require(isinstance(config.get(key), list) and config[key],
                f"{key} must be a non-empty list")
    require(config.get("precision") in {"fp32", "fp64"}, "invalid precision")
    require(config.get("numerical_contract") in {"strict", "accumulated-v1"},
            "invalid numerical contract")
    require(
        isinstance(config.get("block_bits"), int)
        and not isinstance(config.get("block_bits"), bool)
        and 0 <= config["block_bits"] < 64,
        "block_bits must be an integer in [0, 63]",
    )
    thermal = config.get("thermal")
    require(isinstance(thermal, dict), "thermal configuration is missing")
    interval = thermal.get("tegrastats_interval_ms")
    require(isinstance(interval, int) and 100 <= interval <= 200,
            "tegrastats_interval_ms must be in [100, 200]")
    for key in ("pre_task_settle_samples", "post_task_settle_samples"):
        value = thermal.get(key)
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 1 <= value <= 10,
            f"{key} must be in [1, 10]",
        )
    trace_replay = config.get("timer_external_trace_replay")
    require(
        isinstance(trace_replay, dict),
        "timer_external_trace_replay configuration is missing",
    )
    for key in ("trace_orbit_activity", "trace_nonzero_amplitudes"):
        require(
            type(trace_replay.get(key)) is bool,
            f"timer_external_trace_replay.{key} must be bool",
        )
        require(
            trace_replay[key] is True,
            f"timer_external_trace_replay.{key} must be explicitly true",
        )
    require(isinstance(config.get("campaign_seed"), int),
            "campaign_seed must be an integer")
    for family in config["families"]:
        require(isinstance(family, dict) and all(
            isinstance(family.get(key), (str, int))
            for key in ("id", "builtin", "qubits", "depth", "active_qubits", "epochs")
        ), "malformed family")
        qubits = family.get("qubits")
        require(
            isinstance(qubits, int)
            and not isinstance(qubits, bool)
            and 0 <= qubits < 64,
            f"family {family.get('id', '<unknown>')}.qubits is invalid",
        )
        family_block_bits = family.get("block_bits", config["block_bits"])
        require(
            isinstance(family_block_bits, int)
            and not isinstance(family_block_bits, bool)
            and 0 <= family_block_bits <= qubits,
            f"family {family.get('id', '<unknown>')}.block_bits is invalid",
        )
    for variant in config["variants"]:
        require(isinstance(variant, dict)
                and isinstance(variant.get("id"), str)
                and isinstance(variant.get("backend"), str)
                and variant.get("wire_layout")
                in {"identity", "planned", "automatic"},
                "malformed variant")
        for key in (
            "certified_support",
            "deferred_monomial_epoch",
            "affine_phase_compiler",
            "block_phase_frame",
            "active_id_orbit_planner",
            "sorted_inverse_publication_fast_path",
            "external_diagonal_support_fast_path",
        ):
            require(
                type(variant.get(key)) is bool,
                f"variant {variant.get('id', '<unknown>')}.{key} must be bool",
            )
        variant_id = str(variant["id"])
        backend = str(variant["backend"])
        if backend == AUTO_PLAN_BACKEND:
            require(
                variant["wire_layout"] == "automatic",
                f"variant {variant_id} plan selector requires automatic "
                "wire layout",
            )
        else:
            require(
                variant["wire_layout"] != "automatic",
                f"variant {variant_id} automatic wire layout is reserved for "
                f"{AUTO_PLAN_BACKEND}",
            )
        has_calibration_template = "calibration_template" in variant
        if backend in CALIBRATION_REQUIRED_BACKENDS:
            require(
                has_calibration_template
                and isinstance(variant.get("calibration_template"), str),
                f"variant {variant_id}.calibration_template is required for "
                f"backend {backend}",
            )
            validate_calibration_template(
                str(variant["calibration_template"]), variant_id
            )
        else:
            require(
                not has_calibration_template,
                f"variant {variant_id}.calibration_template is not valid for "
                f"backend {backend}",
            )
    power_profile = config.get("power_profile_label")
    if power_profile is not None:
        require(
            isinstance(power_profile, str) and bool(power_profile),
            "power_profile_label must be a non-empty string",
        )
    auto_campaign = config.get("auto_policy_campaign")
    if auto_campaign is not None:
        require(
            isinstance(auto_campaign, dict)
            and auto_campaign.get("profile")
            in {AUTO_POLICY_PROFILE_V1, AUTO_POLICY_PROFILE_V2},
            "auto_policy_campaign profile is invalid",
        )
        profile = str(auto_campaign["profile"])
        reference_seeds = auto_campaign.get(
            "reference_confirmation_instance_seeds"
        )
        require(
            isinstance(reference_seeds, list)
            and reference_seeds
            and all(type(seed) is int for seed in reference_seeds),
            "auto_policy_campaign reference seeds are invalid",
        )
        require(
            all(type(seed) is int for seed in config["instance_seeds"])
            and len(set(config["instance_seeds"]))
            == len(config["instance_seeds"])
            and len(set(reference_seeds)) == len(reference_seeds),
            "auto-policy instance/reference seeds must be unique integers",
        )
        held_out = set(config["instance_seeds"])
        held_out_effective = {
            effective_seed(
                instance_seed=int(instance_seed),
                layout_seed=int(layout_seed),
                family_id=str(family["id"]),
            )
            for instance_seed in config["instance_seeds"]
            for layout_seed in config["layout_seeds"]
            for family in config["families"]
        }
        require(
            len(config["instance_seeds"]) == 5
            and len(config["thermal_blocks"]) == 5,
            "auto-policy campaign requires 5 instances and 5 batches",
        )
        require(
            [variant["id"] for variant in config["variants"]]
            == ["dense", "certificate", "auto"],
            "auto-policy variants must be exactly dense/certificate/auto",
        )
        require(
            all(family["qubits"] == 18 for family in config["families"]),
            "auto-policy production families must all be q18",
        )
        require(
            len(config["families"]) == 4
            and len(config["layout_seeds"]) == 1
            and len(config["system_replicates"]) == 1
            and auto_campaign.get("measurement_batches_per_instance") == 5
            and auto_campaign.get("timed_arm_schedule")
            == "balanced-contiguous-triads-v1",
            "auto-policy campaign axes are not the sealed 100-pair design",
        )
        reference_path = Path(
            str(auto_campaign.get("reference_confirmation_config", ""))
        )
        if not reference_path.is_absolute():
            reference_path = (REPOSITORY_ROOT / reference_path).resolve()
        require(
            reference_path.is_file(),
            "auto-policy reference confirmation config is missing",
        )
        reference_config = json.loads(
            reference_path.read_text(encoding="utf-8")
        )
        require(
            isinstance(reference_config, dict),
            "auto-policy reference confirmation config is invalid",
        )
        reference_families = reference_config.get("families")
        normalized_fields = (
            "id",
            "qubits",
            "depth",
            "active_qubits",
            "epochs",
        )
        normalized_reference = [
            {
                **{field: family[field] for field in normalized_fields},
                "builtin": family["builtin"],
                "block_bits": family.get(
                    "block_bits", reference_config.get("block_bits")
                ),
            }
            for family in reference_families
        ] if isinstance(reference_families, list) else None
        normalized_current = [
            {
                **{field: family[field] for field in normalized_fields},
                "builtin": family["builtin"],
                "block_bits": family.get(
                    "block_bits", config.get("block_bits")
                ),
            }
            for family in config["families"]
        ]
        auto_variant = config["variants"][2]
        if profile == AUTO_POLICY_PROFILE_V1:
            training_seeds = auto_campaign.get(
                "calibration_training_seeds"
            )
            require(
                isinstance(training_seeds, list)
                and training_seeds
                and all(type(seed) is int for seed in training_seeds),
                "auto_policy_campaign calibration training seeds are invalid",
            )
            require(
                held_out.isdisjoint(reference_seeds)
                and held_out.isdisjoint(training_seeds)
                and held_out_effective.isdisjoint(training_seeds)
                and set(reference_seeds).isdisjoint(training_seeds),
                "auto-policy seed partitions must be pairwise disjoint",
            )
            normalized_reference_without_builtin = [
                {
                    key: value
                    for key, value in family.items()
                    if key != "builtin"
                }
                for family in normalized_reference
            ] if normalized_reference is not None else None
            normalized_current_without_builtin = [
                {
                    key: value
                    for key, value in family.items()
                    if key != "builtin"
                }
                for family in normalized_current
            ]
            require(
                reference_config.get("instance_seeds") == reference_seeds
                and normalized_reference_without_builtin
                == normalized_current_without_builtin,
                "auto-policy held-out campaign changed reference family "
                "geometry or seed declaration",
            )
            reference_builtins = {
                str(family["id"]): str(family["builtin"])
                for family in reference_families
            }
            current_builtins = {
                str(family["id"]): str(family["builtin"])
                for family in config["families"]
            }
            require(
                auto_campaign.get("preregistered_family_semantic_updates")
                == {
                    "qft": {
                        "reference_builtin": "qft",
                        "heldout_builtin": "qft-seeded",
                        "rationale": (
                            "seeded computational-basis preparation followed "
                            "by canonical QFT; required so each held-out seed "
                            "denotes a distinct circuit"
                        ),
                    }
                }
                and reference_builtins.get("qft") == "qft"
                and current_builtins.get("qft") == "qft-seeded"
                and all(
                    current_builtins[family_id]
                    == reference_builtins[family_id]
                    for family_id in current_builtins
                    if family_id != "qft"
                ),
                "auto-policy family semantic update is not the preregistered "
                "qft-to-qft-seeded independence repair",
            )
            require(
                auto_variant["backend"]
                == "auto_cuda_cuquantum_portfolio"
                and calibration_template_uses_trace_mode(auto_variant),
                "auto-policy backend requires a trace-mode portfolio template",
            )
        else:
            development_seeds = auto_campaign.get(
                "development_instance_seeds"
            )
            require(
                development_seeds
                == AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS
                and auto_campaign.get(
                    "development_frozen_before_heldout"
                )
                is True,
                "heldout-v2 development split is not the frozen v1 split",
            )
            require(
                reference_seeds == development_seeds
                and reference_config.get("instance_seeds")
                == development_seeds
                and reference_path.resolve() != path.resolve()
                and isinstance(
                    reference_config.get("auto_policy_campaign"), dict
                )
                and reference_config["auto_policy_campaign"].get("profile")
                == AUTO_POLICY_PROFILE_V1
                and normalized_reference == normalized_current,
                "heldout-v2 reference must be the unchanged heldout-v1 "
                "workload suite",
            )
            development_effective = {
                effective_seed(
                    instance_seed=int(instance_seed),
                    layout_seed=int(layout_seed),
                    family_id=str(family["id"]),
                )
                for instance_seed in development_seeds
                for layout_seed in config["layout_seeds"]
                for family in config["families"]
            }
            seed_partitions = (
                held_out,
                held_out_effective,
                set(development_seeds),
                development_effective,
            )
            require(
                all(
                    left.isdisjoint(right)
                    for index, left in enumerate(seed_partitions)
                    for right in seed_partitions[index + 1:]
                ),
                "heldout-v2 development and fresh held-out seed partitions "
                "must be pairwise disjoint",
            )
            require(
                auto_campaign.get("selector_policy")
                == AUTO_PLAN_CONTROLLER_KIND
                and type(
                    auto_campaign.get("selector_threshold_numerator")
                )
                is int
                and auto_campaign.get("selector_threshold_numerator") == 1
                and type(
                    auto_campaign.get("selector_threshold_denominator")
                )
                is int
                and auto_campaign.get("selector_threshold_denominator") == 2,
                "heldout-v2 selector policy or strict-majority threshold "
                "differs",
            )
            require(
                all(
                    field not in auto_campaign
                    for field in (
                        "calibration_training_seeds",
                        "calibration_training_suite",
                        "calibration_sampling_protocol",
                    )
                ),
                "heldout-v2 is calibration-free and cannot declare "
                "calibration training inputs",
            )
            require(
                auto_variant["backend"] == AUTO_PLAN_BACKEND
                and auto_variant["wire_layout"] == "automatic"
                and auto_variant["deferred_monomial_epoch"] is True
                and auto_variant["affine_phase_compiler"] is True
                and "calibration_template" not in auto_variant,
                "heldout-v2 auto arm must use the calibration-free "
                "pre-run plan selector",
            )
    return config


def effective_seed(*, instance_seed: int, layout_seed: int, family_id: str) -> int:
    """Derive the actual builtin seed that enters serialized circuit semantics."""

    digest = hashlib.sha256(canonical_bytes({
        "schema": "paper-a-confirmation-seed-v1",
        "instance_seed": instance_seed,
        "layout_seed": layout_seed,
        "family": family_id,
    })).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def calibration_path_for(
    variant: dict[str, Any],
    family: dict[str, Any],
    effective_seed_value: int,
    *,
    role: str = TIMED_ROLE,
) -> Path | None:
    backend = str(variant["backend"])
    if backend not in CALIBRATION_REQUIRED_BACKENDS:
        return None
    template = variant.get("calibration_template")
    require(
        isinstance(template, str),
        f"variant {variant.get('id', '<unknown>')}.calibration_template is "
        "missing",
    )
    rendered = template.format(
        family=str(family["id"]),
        effective_seed=effective_seed_value,
        trace_mode=calibration_trace_mode(role),
    )
    candidate = Path(rendered)
    if candidate.is_absolute():
        return candidate.resolve()
    resolved = (REPOSITORY_ROOT / candidate).resolve()
    require(
        resolved.is_relative_to(REPOSITORY_ROOT),
        "relative calibration path escapes the repository",
    )
    return resolved


def fnv1a64(path: Path) -> str:
    value = 14695981039346656037
    prime = 1099511628211
    mask = (1 << 64) - 1
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            for byte in chunk:
                value ^= byte
                value = (value * prime) & mask
    return f"fnv1a64:{value:016x}"


def file_inventory(
    paths: Iterable[Path],
    *,
    root: Path,
) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for path in sorted(path.resolve() for path in paths):
        require(path.is_file(), f"sealed artifact is missing: {path}")
        inventory.append({
            "path": str(path.relative_to(root.resolve())),
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
        })
    return inventory


def auto_plan_selector_policy_binding(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Seal the calibration-free selector's source and registered rule."""

    if not uses_auto_plan_selector(config):
        return {}
    selector_source = (REPOSITORY_ROOT / "apps/sparseq_run.cpp").resolve()
    require(
        selector_source.is_file(),
        "pre-run automatic selector source is missing",
    )
    return {
        "auto_plan_selector_policy": AUTO_PLAN_SELECTOR_POLICY,
        "auto_plan_selector_policy_digest":
            auto_plan_selector_policy_digest(),
        "auto_plan_selector_source_path": str(
            selector_source.relative_to(REPOSITORY_ROOT)
        ),
        "auto_plan_selector_source_sha256": sha256(selector_source),
    }


def build_calibration_artifact_inventory(
    schedule: list[dict[str, Any]],
    families: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    inventory: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for task in schedule:
        variant = variants[str(task["variant"])]
        family = families[str(task["cell_id"])]
        seed = int(task["effective_seed"])
        roles = (
            (TIMED_ROLE, SUPPORT_TRACE_REPLAY_ROLE)
            if calibration_template_uses_trace_mode(variant)
            else (TIMED_ROLE,)
        )
        for role in roles:
            path = calibration_path_for(
                variant, family, seed, role=role
            )
            if path is None:
                continue
            require(
                path.is_file(),
                f"calibration artifact is missing: {path}",
            )
            trace_mode = (
                calibration_trace_mode(role)
                if calibration_template_uses_trace_mode(variant)
                else SHARED_CALIBRATION
            )
            key = (
                str(variant["id"]),
                str(family["id"]),
                seed,
                trace_mode,
            )
            prior = inventory.get(key)
            if prior is not None:
                require(
                    prior.get("path") == str(path),
                    "one calibration execution resolves to inconsistent "
                    "artifacts",
                )
                continue
            entry = {
                "variant": str(variant["id"]),
                "family": str(family["id"]),
                "effective_seed": seed,
                "path": str(path),
                "sha256": sha256(path),
                "calibration_digest": fnv1a64(path),
            }
            if trace_mode != SHARED_CALIBRATION:
                entry["trace_mode"] = trace_mode
            inventory[key] = entry
    return [inventory[key] for key in sorted(inventory)]


def calibration_inventory_index(
    inventory: list[dict[str, Any]],
) -> dict[tuple[str, str, int, str], dict[str, Any]]:
    result: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for entry in inventory:
        key = (
            str(entry["variant"]),
            str(entry["family"]),
            int(entry["effective_seed"]),
            str(entry.get("trace_mode", SHARED_CALIBRATION)),
        )
        require(key not in result, "calibration inventory contains duplicates")
        result[key] = entry
    return result


def calibration_identity_for(
    inventory: dict[tuple[str, str, int, str], dict[str, Any]],
    variant: dict[str, Any],
    family: dict[str, Any],
    effective_seed_value: int,
    *,
    role: str = TIMED_ROLE,
) -> dict[str, Any] | None:
    path = calibration_path_for(
        variant, family, effective_seed_value, role=role
    )
    if path is None:
        return None
    trace_mode = (
        calibration_trace_mode(role)
        if calibration_template_uses_trace_mode(variant)
        else SHARED_CALIBRATION
    )
    key = (
        str(variant["id"]),
        str(family["id"]),
        effective_seed_value,
        trace_mode,
    )
    identity = inventory.get(key)
    require(identity is not None, "calibration artifact is absent from inventory")
    require(
        identity.get("path") == str(path),
        "calibration artifact path differs from inventory",
    )
    require(
        identity.get("trace_mode", SHARED_CALIBRATION) == trace_mode,
        "calibration artifact trace mode differs from inventory",
    )
    return identity


def calibration_inventory_binding(
    inventory: list[dict[str, Any]],
    *,
    seal_empty: bool = False,
) -> dict[str, Any]:
    if not inventory and not seal_empty:
        return {}
    return {
        "calibration_artifact_inventory": inventory,
        "calibration_artifact_inventory_sha256": hashlib.sha256(
            canonical_bytes(inventory)
        ).hexdigest(),
    }


def validate_calibration_preparation_manifest(
    path: Path,
    *,
    config_file: Path,
    platform: Path,
    runner: Path,
    calibration_inventory: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and bind the qualified frozen-pool preparation artifact."""

    path = path.resolve()
    require(path.is_file(), "calibration preparation manifest is missing")
    verifier = (
        REPOSITORY_ROOT
        / "scripts/prepare_jetson_auto_policy_calibrations.py"
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(verifier),
            "--verify-manifest",
            str(path),
        ],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    require(
        completed.returncode == 0,
        "calibration preparation manifest verification failed: "
        f"{completed.stderr[-4096:]}",
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(manifest, dict)
        and manifest.get("schema_version") == 1
        and manifest.get("record_type")
        == "jetson_auto_policy_calibration_preparation"
        and manifest.get("status") == "PASS"
        and manifest.get("qualification") == "claim_eligible"
        and manifest.get("claim_eligible") is True
        and manifest.get("config_sha256") == sha256(config_file)
        and manifest.get("platform_sha256") == sha256(platform)
        and manifest.get("runner_sha256") == sha256(runner)
        and manifest.get("clean_worktree") is True
        and manifest.get("dirty_worktree_override") is False
        and manifest.get("operator_lock_asserted") is True
        and manifest.get("training_pool_frozen_before_heldout_plans") is True,
        "calibration preparation manifest identity/qualification differs",
    )
    prepared = manifest.get("portfolio_inventory")
    require(
        isinstance(prepared, list)
        and manifest.get("portfolio_inventory_sha256")
        == canonical_sha256(prepared),
        "calibration preparation portfolio inventory is invalid",
    )
    normalized_prepared = sorted(
        (
            {
                "variant": "auto",
                "family": str(entry["family"]),
                "effective_seed": int(entry["effective_seed"]),
                "path": str(Path(str(entry["path"])).resolve()),
                "sha256": str(entry["sha256"]),
                "calibration_digest": str(entry["calibration_digest"]),
                "trace_mode": str(entry["trace_mode"]),
            }
            for entry in prepared
        ),
        key=lambda entry: (
            entry["variant"],
            entry["family"],
            entry["effective_seed"],
            entry["trace_mode"],
        ),
    )
    require(
        normalized_prepared == calibration_inventory,
        "campaign calibration inventory is not exactly the qualified "
        "preparation portfolio inventory",
    )
    return {
        "calibration_preparation_manifest": str(path),
        "calibration_preparation_manifest_sha256": sha256(path),
        "calibration_preparation_manifest_portfolio_inventory_sha256":
            str(manifest["portfolio_inventory_sha256"]),
        "calibration_preparation_manifest_artifact_inventory_sha256":
            str(manifest["artifact_inventory_sha256"]),
        "calibration_preparation_manifest_training_members_sha256":
            str(manifest["training_members_sha256"]),
        "calibration_preparation_manifest_execution_identity_sha256":
            str(manifest["execution_identity_sha256"]),
        "calibration_preparation_manifest_periodic_attestations_sha256":
            str(manifest["periodic_clock_attestations_sha256"]),
        "calibration_preparation_manifest_qualification_sha256":
            str(manifest["calibration_qualification_sha256"]),
        "calibration_preparation_manifest_git_sha":
            str(manifest["git_sha"]),
    }


def production_worktree_status() -> str:
    return subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout


def production_source_git_head() -> str:
    """Return the complete source commit used to build campaign binaries."""

    completed = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    head = completed.stdout.strip()
    require(
        completed.returncode == 0
        and FULL_GIT_SHA_RE.fullmatch(head) is not None,
        "cannot resolve a complete source git HEAD",
    )
    return head


def validate_record_git_sha(
    record: dict[str, Any],
    expected_full_git_sha: str,
    *,
    context: str,
) -> None:
    """Reject records emitted by a binary compiled from another commit."""

    embedded = record.get("git_sha")
    require(
        FULL_GIT_SHA_RE.fullmatch(expected_full_git_sha) is not None
        and isinstance(embedded, str)
        and SHORT_GIT_SHA_RE.fullmatch(embedded) is not None
        and embedded == expected_full_git_sha[:12],
        f"{context} was emitted by a stale or different binary",
    )


def validate_campaign_record_git_shas(
    records: Iterable[dict[str, Any]],
    expected_full_git_sha: str,
) -> None:
    """Validate every claim-bearing execution in finalized records."""

    for index, item in enumerate(records):
        require(
            isinstance(item, dict),
            f"final record[{index}] is invalid",
        )
        for role, field in (
            (TIMED_ROLE, "timed"),
            (CORRECTNESS_REPLAY_ROLE, "replay"),
            (SUPPORT_TRACE_REPLAY_ROLE, "trace_replay"),
        ):
            execution = item.get(field)
            require(
                isinstance(execution, dict),
                f"final record[{index}] {role} execution is missing",
            )
            validate_record_git_sha(
                execution,
                expected_full_git_sha,
                context=f"final record[{index}] {role}",
            )


def validate_calibration_identity(
    variant: dict[str, Any],
    family: dict[str, Any] | None,
    effective_seed_value: int | None,
    identity: dict[str, Any] | None,
    *,
    role_label: str,
) -> str | None:
    role = role_label.replace(" ", "_")
    require(role in INVOCATION_ROLES, f"invalid invocation role: {role_label}")
    backend = str(variant["backend"])
    if backend not in CALIBRATION_REQUIRED_BACKENDS:
        require(
            identity is None,
            f"{role_label} unexpectedly bound a calibration artifact",
        )
        return None
    require(
        family is not None
        and effective_seed_value is not None
        and identity is not None,
        f"{role_label} calibration identity is missing",
    )
    path = calibration_path_for(
        variant, family, effective_seed_value, role=role
    )
    expected_trace_mode = (
        calibration_trace_mode(role)
        if calibration_template_uses_trace_mode(variant)
        else SHARED_CALIBRATION
    )
    require(
        path is not None
        and path.is_file()
        and identity.get("path") == str(path),
        f"{role_label} calibration artifact is missing or mismatched",
    )
    require(
        identity.get("trace_mode", SHARED_CALIBRATION)
        == expected_trace_mode,
        f"{role_label} calibration trace mode is mismatched",
    )
    require(
        identity.get("sha256") == sha256(path)
        and identity.get("calibration_digest") == fnv1a64(path),
        f"{role_label} calibration artifact changed after inventory",
    )
    digest = identity.get("calibration_digest")
    require(
        isinstance(digest, str),
        f"{role_label} calibration inventory digest is invalid",
    )
    return digest


def validate_calibration_binding(
    record: dict[str, Any],
    variant: dict[str, Any],
    family: dict[str, Any] | None,
    effective_seed_value: int | None,
    identity: dict[str, Any] | None,
    *,
    role_label: str,
) -> None:
    expected = validate_calibration_identity(
        variant,
        family,
        effective_seed_value,
        identity,
        role_label=role_label,
    )
    require(
        record.get("calibration_digest") == expected,
        (
            f"{role_label} calibration digest mismatch"
            if expected is not None
            else f"{role_label} unexpectedly used a calibration artifact"
        ),
    )


def calibration_selector_plan(
    identity: dict[str, Any] | None,
    *,
    field: str,
    role_label: str,
) -> list[str] | None:
    if identity is None:
        return None
    path = Path(str(identity.get("path", ""))).resolve()
    require(
        path.is_file()
        and identity.get("sha256") == sha256(path)
        and identity.get("calibration_digest") == fnv1a64(path),
        f"{role_label} selector calibration identity is invalid",
    )
    calibration = json.loads(path.read_text(encoding="utf-8"))
    planned = calibration.get(field) if isinstance(calibration, dict) else None
    require(
        isinstance(planned, list)
        and bool(planned)
        and all(isinstance(value, str) and bool(value) for value in planned),
        f"{role_label} calibration {field} plan is invalid",
    )
    return [str(value) for value in planned]


def calibration_selector_cost_class_plan(
    identity: dict[str, Any] | None,
    *,
    role_label: str,
) -> list[str] | None:
    return calibration_selector_plan(
        identity,
        field="planned_gate_cost_class_keys",
        role_label=role_label,
    )


def calibration_selector_semantic_plan(
    identity: dict[str, Any] | None,
    *,
    role_label: str,
) -> list[str] | None:
    return calibration_selector_plan(
        identity,
        field="planned_gate_semantic_digests",
        role_label=role_label,
    )


def command_for(
    runner: Path, platform: Path, config: dict[str, Any], family: dict[str, Any],
    variant: dict[str, Any], seed: int, *, role: str, output: Path,
) -> list[str]:
    require(role in INVOCATION_ROLES, f"invalid invocation role: {role}")
    trace_replay = config["timer_external_trace_replay"]
    trace_evidence = role == SUPPORT_TRACE_REPLAY_ROLE
    trace_orbit_activity = bool(
        trace_evidence and trace_replay["trace_orbit_activity"]
    )
    trace_nonzero_amplitudes = bool(
        trace_evidence and trace_replay["trace_nonzero_amplitudes"]
    )
    command = [
        str(runner), "--builtin", str(family["builtin"]),
        "--qubits", str(family["qubits"]), "--depth", str(family["depth"]),
        "--active-qubits", str(family["active_qubits"]),
        "--epochs", str(family["epochs"]), "--seed", str(seed),
        "--backend", str(variant["backend"]), "--precision", config["precision"],
        "--block-bits", str(family.get("block_bits", config["block_bits"])),
        "--wire-layout", str(variant["wire_layout"]),
        "--gate-schedule", "identity",
        "--platform", str(platform),
        "--numerical-contract", config["numerical_contract"],
        "--internal-all-active-direct-commit",
        "--external-all-active-direct-commit",
        "--gate-scratch-reuse",
        "--no-zero-estimator-shadow",
        "--max-deferred-actions", "1024",
        "--no-per-gate-state-digest-trace",
        (
            "--trace-orbit-activity"
            if trace_orbit_activity
            else "--no-trace-orbit-activity"
        ),
        (
            "--trace-nonzero-amplitudes"
            if trace_nonzero_amplitudes
            else "--no-trace-nonzero-amplitudes"
        ),
    ]
    if variant["backend"] == "block_sparse_budgeted_cuda":
        command.append("--no-approximation-selection-witness")
    for key, enabled, disabled in (
        ("certified_support", "--certified-support", "--no-certified-support"),
        ("deferred_monomial_epoch", "--deferred-monomial-epoch",
         "--no-deferred-monomial-epoch"),
        ("affine_phase_compiler", "--affine-phase-compiler",
         "--no-affine-phase-compiler"),
        ("block_phase_frame", "--block-phase-frame", "--no-block-phase-frame"),
        ("active_id_orbit_planner", "--active-id-orbit-planner",
         "--no-active-id-orbit-planner"),
        (
            "sorted_inverse_publication_fast_path",
            "--sorted-inverse-publication-fast-path",
            "--no-sorted-inverse-publication-fast-path",
        ),
        (
            "external_diagonal_support_fast_path",
            "--external-diagonal-support-fast-path",
            "--no-external-diagonal-support-fast-path",
        ),
    ):
        command.append(enabled if variant.get(key) is True else disabled)
    calibration = calibration_path_for(
        variant, family, seed, role=role
    )
    if calibration is not None:
        command += ["--calibration", str(calibration)]
    if role != TIMED_ROLE:
        command += ["--no-verify-each-gate", "--verify-final-state",
                    "--verification-backend", "dense_cuda", "--final-state-evidence"]
    else:
        command += ["--no-verify-each-gate", "--no-verify-final-state",
                    "--no-final-state-evidence"]
    return [*command, "--output", str(output)]


def validate_execution_policy_identity(
    record: dict[str, Any], *, role_label: str
) -> str:
    digest = record.get("execution_policy_digest")
    require(
        isinstance(digest, str)
        and SHA256_DIGEST_RE.fullmatch(digest) is not None
        and record.get("execution_policy_digest_algorithm") == "sha256"
        and record.get("execution_policy_digest_scope")
        == EXECUTION_POLICY_DIGEST_SCOPE,
        f"{role_label} execution policy digest is invalid",
    )
    return digest


def validate_observer_evidence_policy_identity(
    record: dict[str, Any], *, role_label: str
) -> str:
    digest = record.get("observer_evidence_policy_digest")
    require(
        isinstance(digest, str)
        and SHA256_DIGEST_RE.fullmatch(digest) is not None
        and record.get("observer_evidence_policy_digest_algorithm")
        == "sha256"
        and record.get("observer_evidence_policy_digest_scope")
        == OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE,
        f"{role_label} observer evidence policy digest is invalid",
    )
    return digest


def validate_role_policy_relationships(
    timed: dict[str, Any],
    correctness: dict[str, Any],
    support: dict[str, Any],
) -> None:
    """Bind state evolution equally while keeping observer roles distinct."""

    execution = [
        validate_execution_policy_identity(
            record, role_label=role.replace("_", " ")
        )
        for role, record in (
            (TIMED_ROLE, timed),
            (CORRECTNESS_REPLAY_ROLE, correctness),
            (SUPPORT_TRACE_REPLAY_ROLE, support),
        )
    ]
    require(
        len(set(execution)) == 1,
        "timed/correctness/support state-evolution policy digests differ",
    )
    observers = [
        validate_observer_evidence_policy_identity(
            record, role_label=role.replace("_", " ")
        )
        for role, record in (
            (TIMED_ROLE, timed),
            (CORRECTNESS_REPLAY_ROLE, correctness),
            (SUPPORT_TRACE_REPLAY_ROLE, support),
        )
    ]
    require(
        len(set(observers)) == 3,
        "timed/correctness/support observer evidence policies are not "
        "role-distinct",
    )


def _auto_plan_selector_decision_path_digest(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    role_label: str,
) -> str:
    """Validate and seal one calibration-free pre-run selector decision."""

    telemetry = record.get("auto_plan_selector_telemetry")
    expected_telemetry_fields = {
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
    require(
        isinstance(telemetry, dict)
        and set(telemetry) == expected_telemetry_fields
        and record.get("portfolio_selector_telemetry") is None,
        f"{role_label} pre-run auto selector telemetry schema is invalid",
    )
    gates_applied = record.get("gates_applied")
    gate_traces = record.get("gate_traces")
    require(
        _is_nonnegative_integer(gates_applied)
        and gates_applied > 0
        and isinstance(gate_traces, list)
        and len(gate_traces) == gates_applied
        and all(
            isinstance(trace, dict)
            and _is_nonnegative_integer(trace.get("gate_index"))
            and trace.get("gate_index") == gate_index
            and isinstance(trace.get("algebra_class"), str)
            and bool(trace["algebra_class"])
            for gate_index, trace in enumerate(gate_traces)
        ),
        f"{role_label} pre-run auto gate-algebra trace is invalid",
    )
    signed_monomial_gate_count = sum(
        trace["algebra_class"] == "signed_monomial"
        for trace in gate_traces
    )
    expected_fraction = signed_monomial_gate_count / gates_applied
    fraction = telemetry.get("signed_monomial_gate_fraction")
    selector_elapsed_ns = telemetry.get("selector_elapsed_ns")
    schedule_digest = telemetry.get(
        "scheduled_logical_circuit_semantic_digest"
    )
    require(
        type(telemetry.get("schema_version")) is int
        and telemetry.get("schema_version") == 1
        and telemetry.get("policy") == AUTO_PLAN_CONTROLLER_KIND
        and record.get("auto_controller_kind")
        == AUTO_PLAN_CONTROLLER_KIND
        and telemetry.get("decision_scope")
        == "scheduled_logical_circuit_before_wire_layout"
        and telemetry.get("requested_wire_layout") == "automatic"
        and record.get("requested_wire_layout") == "automatic"
        and telemetry.get("gate_count") == gates_applied
        and type(telemetry.get("gate_count")) is int
        and telemetry.get("signed_monomial_gate_count")
        == signed_monomial_gate_count
        and type(telemetry.get("signed_monomial_gate_count")) is int
        and _is_finite_nonnegative_float(fraction)
        and fraction <= 1.0
        and math.isclose(
            fraction,
            expected_fraction,
            rel_tol=0.0,
            abs_tol=1.0e-15,
        )
        and telemetry.get("sparse_threshold_numerator") == 1
        and type(telemetry.get("sparse_threshold_numerator")) is int
        and telemetry.get("sparse_threshold_denominator") == 2
        and type(telemetry.get("sparse_threshold_denominator")) is int
        and telemetry.get("threshold_comparison") == "strictly_greater"
        and telemetry.get("tie_break") == "dense_cuquantum"
        and isinstance(schedule_digest, str)
        and SHA256_DIGEST_RE.fullmatch(schedule_digest) is not None
        and schedule_digest
        == record.get("scheduled_logical_circuit_semantic_digest")
        and _is_finite_nonnegative_float(selector_elapsed_ns)
        and telemetry.get("runtime_gate_selector_evaluations") == 0
        and type(telemetry.get("runtime_gate_selector_evaluations")) is int,
        f"{role_label} pre-run auto selector identity/counts are invalid",
    )
    require(
        telemetry.get("deferred_monomial_epoch_required") is True
        and telemetry.get("affine_phase_compiler_required") is True
        and telemetry.get("deferred_monomial_epoch_enabled")
        is variant.get("deferred_monomial_epoch")
        is record.get("deferred_monomial_epoch")
        is True
        and telemetry.get("affine_phase_compiler_enabled")
        is variant.get("affine_phase_compiler")
        is record.get("affine_phase_compiler")
        is True,
        f"{role_label} pre-run auto selector sparse-policy flags differ",
    )
    selected_sparse = (
        signed_monomial_gate_count
        > gates_applied - signed_monomial_gate_count
    )
    selected_backend = (
        "block_sparse_cuda" if selected_sparse else "dense_cuquantum"
    )
    selected_layout = "planned" if selected_sparse else "identity"
    decision_reason = (
        "strict_majority_with_sparse_batching_enabled"
        if selected_sparse
        else "dense_fail_closed"
    )
    require(
        telemetry.get("selected_backend") == selected_backend
        and telemetry.get("selected_wire_layout") == selected_layout
        and telemetry.get("decision_reason") == decision_reason
        and record.get("wire_layout") == selected_layout
        and record.get("auto_using_dense_backend") is (not selected_sparse)
        and record.get("auto_dense_backend") == "dense_cuquantum",
        f"{role_label} pre-run auto strict-majority choice/layout differs",
    )
    zero_integer_fields = (
        "conversion_attempts",
        "conversion_failures",
        "representation_conversions",
        "conversion_host_staging_bytes",
        "conversion_transfer_bytes",
        "conversion_disable_events",
    )
    require(
        all(
            type(record.get(field)) is int and record[field] == 0
            for field in zero_integer_fields
        )
        and type(record.get("conversion_elapsed_ns")) is float
        and record.get("conversion_elapsed_ns") == 0.0
        and record.get("conversion_disabled_due_to_export_cap") is False
        and record.get("conversion_disabled_due_to_failure") is False
        and record.get("conversion_disabled_reason") is None
        and record.get("calibration_digest") is None,
        f"{role_label} pre-run auto conversion/representation accounting "
        "is not zero",
    )
    sealed_telemetry = {
        key: value
        for key, value in telemetry.items()
        if key != "selector_elapsed_ns"
    }
    envelope = {
        "scope": "auto_plan_selector_decision_path_v1_timings_excluded",
        "controller_kind": record["auto_controller_kind"],
        "telemetry": sealed_telemetry,
        "conversion_attempts": 0,
        "conversion_failures": 0,
        "representation_conversions": 0,
        "auto_using_dense_backend": record["auto_using_dense_backend"],
    }
    return "sha256:" + hashlib.sha256(canonical_bytes(envelope)).hexdigest()


def selector_decision_path_digest(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    role_label: str,
    expected_gate_semantic_digests: list[str] | None = None,
    expected_cost_class_keys: list[str] | None = None,
) -> str | None:
    """Seal deterministic auto choices while excluding measured timings."""

    if variant["backend"] == AUTO_PLAN_BACKEND:
        return _auto_plan_selector_decision_path_digest(
            record,
            variant,
            role_label=role_label,
        )
    if variant["backend"] != "auto_cuda_cuquantum_portfolio":
        require(
            record.get("portfolio_selector_telemetry") is None
            and record.get("auto_plan_selector_telemetry") is None
            and record.get("auto_controller_kind") is None,
            f"{role_label} non-auto record emitted auto selector telemetry",
        )
        return None
    require(
        record.get("auto_plan_selector_telemetry") is None,
        f"{role_label} portfolio record emitted plan selector telemetry",
    )
    telemetry = record.get("portfolio_selector_telemetry")
    require(
        isinstance(telemetry, dict),
        f"{role_label} auto selector telemetry is missing",
    )
    decisions = telemetry.get("decisions")
    sparse_decisions = telemetry.get("sparse_decision_gates")
    gates_applied = record.get("gates_applied")
    gate_traces = record.get("gate_traces")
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
    require(
        all(
            _is_nonnegative_integer(telemetry.get(field))
            for field in selector_counter_fields
        ),
        f"{role_label} auto selector counters are invalid",
    )
    selector_float_fields = (
        "predicted_fixed_sparse_prefix_ns",
        "predicted_fixed_vendor_prefix_ns",
        "predicted_offline_oracle_prefix_ns",
        "predicted_online_prefix_ns",
        "selector_elapsed_ns",
        "decision_domain_coverage",
    )
    require(
        all(
            _is_finite_nonnegative_float(telemetry.get(field))
            for field in selector_float_fields
        ),
        f"{role_label} auto selector floating-point telemetry is invalid",
    )
    require(
        isinstance(decisions, list)
        and _is_nonnegative_integer(gates_applied)
        and gates_applied > 0
        and len(decisions) == gates_applied
        and 0 < sparse_decisions <= gates_applied
        and isinstance(gate_traces, list)
        and len(gate_traces) == gates_applied
        and isinstance(expected_gate_semantic_digests, list)
        and len(expected_gate_semantic_digests) == gates_applied
        and isinstance(expected_cost_class_keys, list)
        and len(expected_cost_class_keys) == gates_applied
        and telemetry.get("matched_signature_gates") == sparse_decisions
        and telemetry.get("signature_ood_gates") == 0
        and telemetry.get("schedule_ood_gates") == 0
        and telemetry.get("density_ood_gates") == 0
        and telemetry.get("horizon_ood_evaluations") == 0
        and telemetry.get("decision_domain_coverage") == 1.0,
        f"{role_label} auto selector left its sealed calibration domain",
    )
    conversion_attempts = record.get("conversion_attempts")
    conversion_failures = record.get("conversion_failures")
    representation_conversions = record.get("representation_conversions")
    conversion_counter_fields = (
        "conversion_attempts",
        "conversion_failures",
        "representation_conversions",
        "conversion_disable_events",
        "conversion_host_staging_bytes",
        "conversion_transfer_bytes",
    )
    require(
        all(
            _is_nonnegative_integer(record.get(field))
            for field in conversion_counter_fields
        ),
        f"{role_label} auto conversion counters are invalid",
    )
    require(
        conversion_attempts in {0, 1}
        and conversion_failures == 0
        and representation_conversions == conversion_attempts
        and record.get("conversion_disabled_due_to_export_cap") is False
        and record.get("conversion_disabled_due_to_failure") is False
        and record.get("conversion_disable_events") == 0
        and record.get("conversion_disabled_reason") is None
        and record.get("auto_using_dense_backend")
        is (conversion_attempts == 1)
        and record.get("auto_dense_backend") == "dense_cuquantum"
        and record.get("auto_controller_kind")
        == "multi_signature_remaining_horizon_portfolio",
        f"{role_label} auto conversion state is invalid or failed",
    )
    conversion_elapsed_ns = record.get("conversion_elapsed_ns")
    conversion_host_staging_bytes = record.get(
        "conversion_host_staging_bytes"
    )
    conversion_transfer_bytes = record.get("conversion_transfer_bytes")
    qubits = record.get("qubits")
    elapsed_ns = record.get("elapsed_ns")
    require(
        _is_finite_nonnegative_float(conversion_elapsed_ns)
        and _is_nonnegative_integer(conversion_host_staging_bytes)
        and _is_nonnegative_integer(conversion_transfer_bytes)
        and _is_nonnegative_integer(qubits)
        and 0 <= qubits < 64
        and _is_finite_nonnegative_float(elapsed_ns)
        and (
            (
                conversion_attempts == 0
                and conversion_elapsed_ns == 0.0
                and conversion_host_staging_bytes == 0
                and conversion_transfer_bytes == 0
            )
            or (
                conversion_attempts == 1
                and 0.0 < conversion_elapsed_ns <= elapsed_ns
                and conversion_host_staging_bytes
                == (1 << qubits) * 16
                and conversion_transfer_bytes > 0
            )
        ),
        f"{role_label} auto conversion accounting is invalid",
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
    for expected_gate_index, decision in enumerate(decisions):
        require(
            isinstance(decision, dict),
            f"{role_label} auto selector decision is invalid",
        )
        gate_index = decision.get("gate_index")
        reason = decision.get("reason")
        decision_counter_fields = (
            "gate_index",
            "consecutive_dense_wins",
            "remaining_gates",
            "horizon_covered_gates",
        )
        require(
            all(
                _is_nonnegative_integer(decision.get(field))
                for field in decision_counter_fields
            ),
            f"{role_label} auto selector decision counters are invalid",
        )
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
        require(
            all(
                _is_finite_nonnegative_float(decision.get(field))
                for field in decision_float_fields
            )
            and decision["active_block_ratio"] <= 1.0,
            f"{role_label} auto selector decision floating-point "
            "telemetry is invalid",
        )
        require(
            gate_index == expected_gate_index
            and isinstance(decision.get("gate_semantic_digest"), str)
            and isinstance(gate_traces[expected_gate_index], dict)
            and decision.get("gate_semantic_digest")
            == gate_traces[expected_gate_index].get(
                "gate_semantic_digest"
            )
            == expected_gate_semantic_digests[expected_gate_index]
            and isinstance(decision.get("cost_class_key"), str)
            and bool(decision["cost_class_key"])
            and decision.get("cost_class_key")
            == expected_cost_class_keys[expected_gate_index]
            and decision.get("online_choice")
            in {"block_sparse_cuda", "dense_cuquantum"}
            and isinstance(reason, str)
            and bool(reason)
            and decision.get("schedule_matched") is True
            and type(decision.get("conversion_triggered")) is bool,
            f"{role_label} auto selector decision is unmatched or invalid",
        )
        conversion_triggered = decision.get("conversion_triggered")
        if reason == "dense_resident":
            dense_resident_seen = True
            require(
                conversion_attempts == 1
                and decision.get("online_choice") == "dense_cuquantum"
                and conversion_triggered is False,
                f"{role_label} auto dense-resident suffix is invalid",
            )
        else:
            require(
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
                f"{role_label} auto sparse decision prefix is invalid",
            )
            observed_sparse_decisions += 1
            predicted_dense = decision.get("predicted_dense_win")
            offline_oracle = decision.get(
                "offline_oracle_prefers_vendor"
            )
            require(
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
                f"{role_label} auto selector reason/model flags are invalid",
            )
            predicted_dense_wins += int(predicted_dense)
            nonamortized_decisions += int(
                reason == "conversion_not_amortized"
            )
            amortized_decisions += int(reason == "converted")
        conversion_triggers += int(conversion_triggered)
        path_decisions.append({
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
        })
    require(
        observed_sparse_decisions == sparse_decisions
        and conversion_triggers == conversion_attempts
        and telemetry.get("predicted_dense_win_gates")
        == predicted_dense_wins
        and telemetry.get("nonamortized_conversion_decisions")
        == nonamortized_decisions
        and telemetry.get("amortized_conversion_decisions")
        == amortized_decisions
        and telemetry.get("break_even_evaluations")
        == nonamortized_decisions + amortized_decisions
        and (
            (
                conversion_attempts == 0
                and sparse_decisions == gates_applied
                and dense_resident_seen is False
            )
            or (
                conversion_attempts == 1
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
        f"{role_label} auto sparse-prefix/conversion path is invalid",
    )
    envelope = {
        "scope": "auto_selector_decision_path_v1_timings_excluded",
        "controller_kind": record["auto_controller_kind"],
        "final_representation": (
            "dense_cuquantum"
            if record["auto_using_dense_backend"]
            else "block_sparse_cuda"
        ),
        "conversion_attempts": conversion_attempts,
        "conversion_failures": conversion_failures,
        "representation_conversions": representation_conversions,
        "decisions": path_decisions,
    }
    return "sha256:" + hashlib.sha256(canonical_bytes(envelope)).hexdigest()


def validate_v2_timed_transformation_accounting(
    record: dict[str, Any],
    config: dict[str, Any],
    variant: dict[str, Any],
    *,
    role: str,
    role_label: str,
) -> None:
    """Charge selector/layout planning exactly once in heldout-v2 timing."""

    auto_campaign = config.get("auto_policy_campaign")
    if (
        role != TIMED_ROLE
        or not isinstance(auto_campaign, dict)
        or auto_campaign.get("profile") != AUTO_POLICY_PROFILE_V2
    ):
        return
    elapsed_ns = record.get("elapsed_ns")
    transformation_ns = record.get(
        "transformation_preprocessing_elapsed_ns"
    )
    inclusive_ns = record.get(
        "elapsed_ns_including_transformation_preprocessing"
    )
    require(
        _is_finite_nonnegative_float(elapsed_ns)
        and _is_finite_nonnegative_float(transformation_ns)
        and _is_finite_nonnegative_float(inclusive_ns)
        and inclusive_ns > 0.0,
        f"{role_label} heldout-v2 transformation-inclusive timing fields "
        "are invalid",
    )
    expected_inclusive_ns = elapsed_ns + transformation_ns
    require(
        math.isclose(
            inclusive_ns,
            expected_inclusive_ns,
            rel_tol=1.0e-12,
            abs_tol=1.0e-6,
        ),
        f"{role_label} heldout-v2 transformation preprocessing was not "
        "charged exactly once",
    )
    if variant.get("backend") == AUTO_PLAN_BACKEND:
        telemetry = record.get("auto_plan_selector_telemetry")
        selector_elapsed_ns = (
            telemetry.get("selector_elapsed_ns")
            if isinstance(telemetry, dict)
            else None
        )
        require(
            _is_finite_nonnegative_float(selector_elapsed_ns)
            and (
                selector_elapsed_ns <= transformation_ns
                or math.isclose(
                    selector_elapsed_ns,
                    transformation_ns,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-6,
                )
            ),
            f"{role_label} heldout-v2 selector elapsed time is not contained "
            "in transformation preprocessing",
        )


def validate_phase_record(
    record: dict[str, Any], config: dict[str, Any],
    variant: dict[str, Any], *, role: str,
    family: dict[str, Any] | None = None,
    effective_seed_value: int | None = None,
    calibration_identity: dict[str, Any] | None = None,
    expected_source_git_head: str | None = None,
) -> None:
    """Prove that timed/correctness/trace records obey disjoint policies."""

    require(role in INVOCATION_ROLES, f"invalid invocation role: {role}")
    trace_replay = config["timer_external_trace_replay"]
    trace_evidence = role == SUPPORT_TRACE_REPLAY_ROLE
    expected_orbit_trace = bool(
        trace_evidence and trace_replay["trace_orbit_activity"]
    )
    expected_nonzero_trace = bool(
        trace_evidence and trace_replay["trace_nonzero_amplitudes"]
    )
    verification = role != TIMED_ROLE
    role_label = role.replace("_", " ")
    if expected_source_git_head is not None:
        validate_record_git_sha(
            record,
            expected_source_git_head,
            context=role_label,
        )
    require(
        record.get("status") == "PASS"
        and record.get("backend") == variant["backend"]
        and record.get("precision") == config["precision"],
        f"{role_label} backend/status/precision identity mismatch",
    )
    if family is not None and effective_seed_value is not None:
        expected_block_bits = int(
            family.get("block_bits", config["block_bits"])
        )
        require(
            record.get("benchmark") == family["builtin"]
            and record.get("qubits") == family["qubits"]
            and record.get("block_bits") == expected_block_bits
            and record.get("requested_depth") == family["depth"]
            and record.get("requested_active_qubits")
            == family["active_qubits"]
            and record.get("requested_epochs") == family["epochs"]
            and record.get("seed") == effective_seed_value,
            f"{role_label} workload identity mismatch",
        )
    expected_platform_path = platform_path(config)
    expected_platform = json.loads(
        expected_platform_path.read_text(encoding="utf-8")
    )
    require(
        record.get("platform") == expected_platform.get("platform")
        and record.get("platform_digest")
        == fnv1a64(expected_platform_path)
        and record.get("numerical_contract") == config["numerical_contract"],
        f"{role_label} platform/numerical contract mismatch",
    )
    validate_calibration_binding(
        record,
        variant,
        family,
        effective_seed_value,
        calibration_identity,
        role_label=role_label,
    )
    for config_field, record_field in (
        ("certified_support", "certified_support_fast_path"),
        ("deferred_monomial_epoch", "deferred_monomial_epoch"),
        ("affine_phase_compiler", "affine_phase_compiler"),
        ("block_phase_frame", "block_phase_frame"),
    ):
        require(
            record.get(record_field) is variant[config_field],
            f"{role_label} {record_field} policy mismatch",
        )
    require(
        record.get("active_id_orbit_planner")
        is variant["active_id_orbit_planner"],
        f"{role_label} active_id_orbit_planner policy mismatch",
    )
    require(
        record.get("sorted_inverse_publication_fast_path")
        is variant["sorted_inverse_publication_fast_path"],
        f"{role_label} sorted inverse publication policy mismatch",
    )
    require(
        record.get("external_diagonal_support_fast_path")
        is variant["external_diagonal_support_fast_path"],
        f"{role_label} external diagonal support policy mismatch",
    )
    validate_execution_policy_identity(record, role_label=role_label)
    validate_observer_evidence_policy_identity(
        record, role_label=role_label
    )
    if variant["backend"] == AUTO_PLAN_BACKEND:
        require(
            variant["wire_layout"] == "automatic"
            and record.get("requested_wire_layout") == "automatic"
            and record.get("wire_layout") in {"identity", "planned"},
            f"{role_label} automatic wire-layout policy mismatch",
        )
    else:
        require(
            record.get("wire_layout") == variant["wire_layout"],
            f"{role_label} wire-layout policy mismatch",
        )
    require(
        record.get("gate_schedule") == "identity"
        and record.get("internal_all_active_direct_commit") is True
        and record.get("external_all_active_direct_commit") is True
        and record.get("gate_scratch_reuse") is True
        and record.get("zero_estimator_shadow") is False
        and record.get("max_deferred_monomial_actions") == 1024
        and record.get("per_gate_state_digest_trace_requested") is False
        and record.get("approximation_selection_witness_requested") is False,
        f"{role_label} hidden execution/evidence policy flags differ",
    )
    require(
        record.get("trace_orbit_activity") is expected_orbit_trace,
        f"{role_label} orbit-trace policy mismatch",
    )
    require(
        record.get("trace_nonzero_amplitudes") is expected_nonzero_trace,
        f"{role_label} nonzero-amplitude-trace policy mismatch",
    )
    require(
        record.get("verification_requested") is verification,
        f"{role_label} verification policy mismatch",
    )
    require(
        record.get("verified_each_gate") is False
        and record.get("final_state_verification_requested") is verification
        and record.get("verification_backend")
        == ("dense_cuda" if verification else None),
        f"{role_label} verifier identity mismatch",
    )
    require(
        record.get("final_state_evidence_requested") is verification,
        f"{role_label} final-state-evidence policy mismatch",
    )
    require(
        record.get("primary_timing_comparable") is True
        and record.get("timing_scope")
        == (
            "backend gate application loop plus explicit backend "
            "finalization; final validation excluded"
            if role == TIMED_ROLE
            else (
                "backend and verification-backend gate application loops "
                "plus explicit finalization; final exports, digest, and "
                "comparison excluded; distribution and observable metrics "
                "are also performed after and excluded"
            )
        )
        and isinstance(record.get("elapsed_ns"), (int, float))
        and not isinstance(record.get("elapsed_ns"), bool)
        and math.isfinite(float(record["elapsed_ns"]))
        and float(record["elapsed_ns"]) >= 0.0,
        f"{role_label} timing contract is invalid",
    )
    validate_v2_timed_transformation_accounting(
        record,
        config,
        variant,
        role=role,
        role_label=role_label,
    )
    if config.get("power_profile_label") is not None:
        require(
            record.get("power_profile") == config["power_profile_label"],
            f"{role_label} power-profile identity mismatch",
        )
    gates_applied = record.get("gates_applied")
    gate_traces = record.get("gate_traces")
    require(
        isinstance(gates_applied, int)
        and not isinstance(gates_applied, bool)
        and gates_applied >= 0,
        f"{role_label} gates_applied is invalid",
    )
    require(
        isinstance(gate_traces, list) and len(gate_traces) == gates_applied,
        f"{role_label} gate trace cardinality mismatch",
    )
    diagonal_commits = record.get(
        "external_diagonal_support_fast_path_commits"
    )
    external_direct_commits = record.get(
        "external_all_active_direct_commits"
    )
    require(
        isinstance(diagonal_commits, int)
        and not isinstance(diagonal_commits, bool)
        and 0 <= diagonal_commits <= gates_applied,
        f"{role_label} external diagonal commit counter is invalid",
    )
    require(
        isinstance(external_direct_commits, int)
        and not isinstance(external_direct_commits, bool)
        and 0 <= external_direct_commits <= gates_applied,
        f"{role_label} external direct commit counter is invalid",
    )
    traced_diagonal_commits = 0
    traced_external_direct_commits = 0
    for gate_index, trace in enumerate(gate_traces):
        require(
            isinstance(trace, dict) and trace.get("gate_index") == gate_index,
            f"{role_label} gate trace index mismatch",
        )
        for key in (
            "candidate_orbits",
            "eligible_orbits",
            "skipped_zero_orbits",
            "active_blocks",
            "nonzero_amplitudes",
        ):
            require(
                isinstance(trace.get(key), int)
                and not isinstance(trace.get(key), bool)
                and trace[key] >= 0,
                f"{role_label} gate trace {key} is invalid",
            )
        require(
            trace["eligible_orbits"] <= trace["candidate_orbits"]
            and trace["skipped_zero_orbits"] <= trace["candidate_orbits"],
            f"{role_label} gate orbit counts are inconsistent",
        )
        trace_diagonal_commits = trace.get(
            "external_diagonal_support_fast_path_commits"
        )
        require(
            isinstance(trace_diagonal_commits, int)
            and not isinstance(trace_diagonal_commits, bool)
            and trace_diagonal_commits in {0, 1},
            f"{role_label} gate diagonal commit counter is invalid",
        )
        traced_diagonal_commits += trace_diagonal_commits
        trace_external_direct_commits = trace.get(
            "external_all_active_direct_commits"
        )
        require(
            isinstance(trace_external_direct_commits, int)
            and not isinstance(trace_external_direct_commits, bool)
            and trace_external_direct_commits in {0, 1}
            and trace_external_direct_commits + trace_diagonal_commits <= 1,
            f"{role_label} mutually exclusive external fast paths overlap",
        )
        traced_external_direct_commits += trace_external_direct_commits
        if trace_evidence:
            if str(variant["backend"]).startswith("block_sparse"):
                require(
                    trace.get("orbit_activity_traced") is True
                    or (
                        trace.get("support_proof")
                        == "diagonal_support_nonexpanding"
                        and trace_diagonal_commits == 1
                    ),
                    f"{role_label} gate orbit evidence is missing",
                )
            else:
                require(
                    type(trace.get("orbit_activity_traced")) is bool,
                    f"{role_label} gate orbit trace status is missing",
                )
            qubits = record.get("qubits")
            block_bits = record.get("block_bits")
            require(
                isinstance(qubits, int)
                and not isinstance(qubits, bool)
                and isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and 0 <= block_bits <= qubits < 64,
                f"{role_label} state geometry is invalid",
            )
            require(
                trace["active_blocks"] <= (1 << (qubits - block_bits))
                and trace["nonzero_amplitudes"] <= (1 << qubits),
                f"{role_label} support counts exceed state geometry",
            )
    require(
        traced_diagonal_commits == diagonal_commits
        and traced_external_direct_commits == external_direct_commits
        and diagonal_commits + external_direct_commits <= gates_applied
        and (
            variant["external_diagonal_support_fast_path"]
            or diagonal_commits == 0
        ),
        f"{role_label} external diagonal trace/root counters differ",
    )
    selector_decision_path_digest(
        record,
        variant,
        role_label=role_label,
        expected_gate_semantic_digests=calibration_selector_semantic_plan(
            calibration_identity,
            role_label=role_label,
        ),
        expected_cost_class_keys=calibration_selector_cost_class_plan(
            calibration_identity,
            role_label=role_label,
        ),
    )


def invoke(
    runner: Path, platform: Path, config: dict[str, Any], family: dict[str, Any],
    variant: dict[str, Any], seed: int, *, role: str,
    calibration_identity: dict[str, Any] | None = None,
    expected_source_git_head: str | None = None,
) -> dict[str, Any]:
    validate_calibration_identity(
        variant,
        family,
        seed,
        calibration_identity,
        role_label=role.replace("_", " "),
    )
    with tempfile.TemporaryDirectory(prefix="sparseq-confirmation-") as temporary:
        output = Path(temporary) / "result.jsonl"
        command = command_for(runner, platform, config, family, variant, seed,
                              role=role, output=output)
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"runner failed ({completed.returncode}): "
                               f"{completed.stderr[-2048:]}")
        records = load_jsonl(output)
        if len(records) != 1 or records[0].get("status") != "PASS":
            raise RuntimeError("runner did not emit exactly one PASS record")
        validate_phase_record(
            records[0],
            config,
            variant,
            role=role,
            family=family,
            effective_seed_value=seed,
            calibration_identity=calibration_identity,
            expected_source_git_head=expected_source_git_head,
        )
        return records[0]


def platform_path(config: dict[str, Any]) -> Path:
    candidate = Path(str(config["platform_profile"]))
    return (candidate if candidate.is_absolute()
            else (REPOSITORY_ROOT / candidate)).resolve()


def execution_policy_inventory(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the canonical role/variant/geometry policy-digest inventory."""

    inventory: set[tuple[str, str, int, str]] = set()
    for item in records:
        variant = item.get("variant")
        require(isinstance(variant, str), "policy inventory variant is invalid")
        for role, key in (
            (TIMED_ROLE, "timed"),
            (CORRECTNESS_REPLAY_ROLE, "replay"),
            (SUPPORT_TRACE_REPLAY_ROLE, "trace_replay"),
        ):
            execution = item.get(key)
            require(
                isinstance(execution, dict),
                f"policy inventory {role} execution is missing",
            )
            block_bits = execution.get("block_bits")
            digest = execution.get("execution_policy_digest")
            require(
                isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and block_bits >= 0
                and isinstance(digest, str)
                and SHA256_DIGEST_RE.fullmatch(digest) is not None,
                f"policy inventory {role} entry is invalid",
            )
            inventory.add((variant, role, block_bits, digest))
    return [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "execution_policy_digest": digest,
        }
        for variant, role, block_bits, digest in sorted(inventory)
    ]


def observer_evidence_policy_inventory(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the canonical role/variant observer-policy inventory."""

    inventory: set[tuple[str, str, int, str]] = set()
    for item in records:
        variant = item.get("variant")
        require(
            isinstance(variant, str),
            "observer inventory variant is invalid",
        )
        for role, key in (
            (TIMED_ROLE, "timed"),
            (CORRECTNESS_REPLAY_ROLE, "replay"),
            (SUPPORT_TRACE_REPLAY_ROLE, "trace_replay"),
        ):
            execution = item.get(key)
            require(
                isinstance(execution, dict),
                f"observer inventory {role} execution is missing",
            )
            block_bits = execution.get("block_bits")
            digest = validate_observer_evidence_policy_identity(
                execution, role_label=role.replace("_", " ")
            )
            require(
                isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and block_bits >= 0,
                f"observer inventory {role} geometry is invalid",
            )
            inventory.add((variant, role, block_bits, digest))
    return [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "observer_evidence_policy_digest": digest,
        }
        for variant, role, block_bits, digest in sorted(inventory)
    ]


def validate_seeded_family_independence(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, int]:
    """Require one circuit per instance and five distinct seeded circuits."""

    result: dict[str, int] = {}
    for family in config["families"]:
        family_id = str(family["id"])
        by_instance: dict[int, set[str]] = defaultdict(set)
        for item in records:
            if item.get("family") != family_id:
                continue
            timed = item.get("timed")
            require(
                isinstance(timed, dict)
                and isinstance(timed.get("circuit_semantic_digest"), str),
                f"family {family_id} circuit semantic digest is missing",
            )
            by_instance[int(item["instance_seed"])].add(
                str(timed["circuit_semantic_digest"])
            )
        require(
            set(by_instance) == set(config["instance_seeds"])
            and all(len(digests) == 1 for digests in by_instance.values()),
            f"family {family_id} does not bind one circuit per instance",
        )
        unique = {
            next(iter(digests)) for digests in by_instance.values()
        }
        require(
            len(unique) == len(config["instance_seeds"]),
            f"family {family_id} ignores held-out instance seeds",
        )
        result[family_id] = len(unique)
    return result


def auto_selector_decision_path_inventory(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for item in records:
        if item.get("variant") != "auto":
            continue
        timed = item.get("selector_decision_path_digest")
        correctness = item.get("replay_selector_decision_path_digest")
        support = item.get("trace_selector_decision_path_digest")
        require(
            isinstance(timed, str)
            and SHA256_DIGEST_RE.fullmatch(timed) is not None
            and correctness == timed
            and isinstance(support, str)
            and SHA256_DIGEST_RE.fullmatch(support) is not None,
            "auto selector decision-path inventory is invalid",
        )
        timed_record = item.get("timed")
        require(
            isinstance(timed_record, dict),
            "auto selector timed record is missing",
        )
        if (
            timed_record.get("auto_controller_kind")
            == AUTO_PLAN_CONTROLLER_KIND
        ):
            require(
                support == timed,
                "pre-run auto timed/correctness/support selector decision "
                "paths differ",
            )
        inventory.append({
            "task_id": str(item["task_id"]),
            "pair_id": str(item["pair_id"]),
            "family": str(item["family"]),
            "effective_seed": int(item["effective_seed"]),
            "timed_correctness_decision_path_digest": timed,
            "support_trace_decision_path_digest": support,
            "support_trace_selector_performance_claim_eligible": False,
        })
    return sorted(inventory, key=lambda entry: entry["task_id"])


def role_command_inventory(
    schedule: list[dict[str, Any]],
    families: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    runner: Path,
    platform: Path,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Seal every distinct role command before campaign execution."""

    inventory: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    placeholder = Path("{output}")
    for task in schedule:
        family = families[str(task["cell_id"])]
        variant = variants[str(task["variant"])]
        seed = int(task["effective_seed"])
        for role in sorted(INVOCATION_ROLES):
            key = (
                str(variant["id"]),
                str(family["id"]),
                seed,
                role,
            )
            if key in inventory:
                continue
            inventory[key] = {
                "variant": key[0],
                "family": key[1],
                "effective_seed": seed,
                "role": role,
                "command": command_for(
                    runner,
                    platform,
                    config,
                    family,
                    variant,
                    seed,
                    role=role,
                    output=placeholder,
                ),
            }
    return [inventory[key] for key in sorted(inventory)]


def boot_id_sha256(proc_root: Path = Path("/proc")) -> str:
    value = (
        proc_root / "sys/kernel/random/boot_id"
    ).read_text(encoding="utf-8").strip()
    require(bool(value), "current boot ID is unavailable")
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_clock_preflight_envelope(
    envelope: Any,
    profile: dict[str, Any],
    *,
    first_sample_monotonic_ns: int,
    proc_root: Path = Path("/proc"),
) -> tuple[list[dict[str, Any]], str]:
    """Validate either a legacy root or hardened read-only envelope."""

    require(
        isinstance(envelope, dict)
        and envelope.get("schema_version") == 1
        and envelope.get("status") == "PASS",
        "external clock preflight envelope is invalid",
    )
    record_type = envelope.get("record_type")
    records = envelope.get("records")
    require(
        isinstance(records, list)
        and all(isinstance(record, dict) for record in records),
        "external preflight records are invalid",
    )
    if record_type == "jetson_root_clock_preflight":
        require(
            envelope.get("captured_by_euid") == 0,
            "root clock preflight was not captured by root",
        )
        reasons = validate_clock_preflight(records)
        require(not reasons, f"external clock preflight failed: {reasons}")
        return records, "external_root_fixed_commands"

    require(
        record_type == "jetson_readonly_clock_preflight"
        and envelope.get("validation_reasons") == [],
        "read-only clock preflight envelope is invalid",
    )
    require(
        envelope.get("platform") == profile.get("platform")
        and envelope.get("platform_profile_sha256")
        == canonical_sha256(profile),
        "read-only preflight platform identity differs",
    )
    capture_path = (
        REPOSITORY_ROOT / "scripts/capture_jetson_readonly_preflight.py"
    ).resolve()
    telemetry_path = (
        REPOSITORY_ROOT / "scripts/jetson_telemetry.py"
    ).resolve()
    writer_path = (
        REPOSITORY_ROOT / "scripts/capture_jetson_preflight.py"
    ).resolve()
    require(
        envelope.get("capture_script_sha256") == sha256(capture_path)
        and envelope.get("evidence_module_sha256")
        == {
            "jetson_telemetry": sha256(telemetry_path),
            "capture_jetson_preflight": sha256(writer_path),
        },
        "read-only preflight capture toolchain identity differs",
    )
    python_path = Path(sys.executable).resolve(strict=True)
    python_identity = envelope.get("python_runtime")
    require(
        isinstance(python_identity, dict)
        and python_identity.get("executable") == str(python_path)
        and python_identity.get("executable_sha256") == sha256(python_path),
        "read-only preflight Python runtime identity differs",
    )
    require(
        envelope.get("boot_id_sha256") == boot_id_sha256(proc_root),
        "read-only preflight belongs to a different boot",
    )
    contract = profile.get("evidence_clock_contract")
    require(
        isinstance(contract, dict),
        "platform evidence_clock_contract is missing",
    )
    reasons = validate_clock_preflight(
        records,
        contract=contract,
        first_sample_monotonic_ns=first_sample_monotonic_ns,
        proc_root=proc_root,
    )
    require(not reasons, f"read-only clock preflight failed: {reasons}")
    return records, "external_readonly_contract_v1"


def execution_policy_binding_digest(
    policy_digest: str,
    inventory: list[dict[str, Any]],
    observer_inventory: list[dict[str, Any]] | None = None,
    commands: list[dict[str, Any]] | None = None,
) -> str:
    return "sha256:" + hashlib.sha256(
        canonical_bytes(
            {
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "execution_policy_digest_inventory": inventory,
                "observer_evidence_policy_digest_inventory":
                    observer_inventory or [],
                "role_command_inventory": commands or [],
            }
        )
    ).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/jetson-paper-a-confirmation.json"))
    parser.add_argument("--build-dir", type=Path,
                        default=Path("build/jetson-sm110"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phase", choices=("all", "timed", "replay"),
                        default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--clock-preflight",
        type=Path,
        help=(
            "fresh root or read-only contract-checked preflight JSON; the "
            "benchmark remains unprivileged"
        ),
    )
    parser.add_argument(
        "--calibration-preparation-manifest",
        type=Path,
        help=(
            "claim-eligible manifest emitted by "
            "prepare_jetson_auto_policy_calibrations.py; mandatory for the "
            "auto-policy production campaign"
        ),
    )
    args = parser.parse_args()
    config_file = args.config.resolve()
    config = load_config(config_file)
    source_git_head = production_source_git_head()
    policy_digest = campaign_policy_digest(config)
    runner = args.build_dir.resolve() / "sparseq-run"
    runner_source = Path(__file__).resolve()
    platform = platform_path(config)
    require(platform.is_file(), "platform profile is missing")
    if not args.dry_run:
        require(runner.is_file() and os.access(runner, os.X_OK),
                "runner is not executable")
    if args.output_dir.exists() and not args.resume:
        raise ValueError("refusing to overwrite output directory")
    if args.resume and args.dry_run:
        raise ValueError("--resume cannot be combined with --dry-run")
    if args.resume and args.clock_preflight is not None:
        raise ValueError(
            "--clock-preflight cannot replace the sealed preflight on resume"
        )

    schedule = build_schedule(
        instance_seeds=config["instance_seeds"], layout_seeds=config["layout_seeds"],
        system_replicates=config["system_replicates"], thermal_blocks=config["thermal_blocks"],
        cells=config["families"], variants=[variant["id"] for variant in config["variants"]],
        campaign_seed=config["campaign_seed"],
        balanced_contiguous_variants=(
            config.get("auto_policy_campaign") is not None
        ),
    )
    for task in schedule:
        task["campaign_policy_history"] = CAMPAIGN_POLICY_HISTORY
        task["campaign_policy_digest"] = policy_digest
    schedule_task_ids = {str(task["task_id"]) for task in schedule}
    require(
        len(schedule_task_ids) == len(schedule),
        "schedule contains duplicate task IDs",
    )
    families = {str(family["id"]): family for family in config["families"]}
    variants = {str(variant["id"]): variant for variant in config["variants"]}
    schedule_balance = (
        validate_balanced_triad_schedule(schedule, set(families))
        if config.get("auto_policy_campaign") is not None
        else None
    )
    for task in schedule:
        family = families[str(task["cell_id"])]
        task["effective_seed"] = effective_seed(
            instance_seed=int(task["instance_seed"]),
            layout_seed=int(task["layout_seed"]), family_id=str(family["id"]),
        )
    schedule_by_task = {
        str(task["task_id"]): task for task in schedule
    }
    if args.dry_run:
        calibration_inventory: list[dict[str, Any]] = []
    else:
        calibration_inventory = build_calibration_artifact_inventory(
            schedule, families, variants
        )
    calibration_index = calibration_inventory_index(calibration_inventory)
    calibration_binding = calibration_inventory_binding(
        calibration_inventory,
        seal_empty=uses_auto_plan_selector(config),
    )
    selector_policy_binding = auto_plan_selector_policy_binding(config)
    auto_campaign = config.get("auto_policy_campaign")
    requires_calibration_preparation = (
        isinstance(auto_campaign, dict)
        and auto_campaign.get("profile") == AUTO_POLICY_PROFILE_V1
    )
    preparation_binding: dict[str, Any] = {}
    if auto_campaign is not None and not args.dry_run:
        require(
            not production_worktree_status(),
            "auto-policy production campaign refuses a dirty git worktree",
        )
    if requires_calibration_preparation and not args.dry_run:
        require(
            args.calibration_preparation_manifest is not None,
            "--calibration-preparation-manifest is required for the "
            "heldout-v1 auto-policy production campaign",
        )
        preparation_binding = validate_calibration_preparation_manifest(
            args.calibration_preparation_manifest,
            config_file=config_file,
            platform=platform,
            runner=runner,
            calibration_inventory=calibration_inventory,
        )
    elif args.calibration_preparation_manifest is not None:
        require(
            False,
            "--calibration-preparation-manifest is only valid for the "
            "heldout-v1 calibrated auto-policy campaign",
        )
    role_commands = role_command_inventory(
        schedule, families, variants, runner, platform, config
    )
    role_commands_sha256 = canonical_sha256(role_commands)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)
    schedule_path = args.output_dir / "schedule.jsonl"
    if args.resume:
        existing_schedule = load_jsonl(schedule_path)
        require(existing_schedule == schedule,
                "resume schedule differs from current config")
    else:
        write_jsonl(schedule_path, schedule)
    if args.dry_run:
        write_json(args.output_dir / "manifest.json", {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment": config["experiment"],
            "status": "dry_run", "qualification": "exploratory_only",
            "schedule_records": len(schedule), "config_sha256": sha256(config_file),
            "runner_source_sha256": sha256(runner_source),
            "source_git_head": source_git_head,
            "schedule_sha256": sha256(schedule_path),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "triad_schedule_balance": schedule_balance,
            "role_command_inventory": role_commands,
            "role_command_inventory_sha256": role_commands_sha256,
            "campaign_execution_policy_binding_digest":
                execution_policy_binding_digest(
                    policy_digest, [], [], role_commands
                ),
            "calibration_preparation_manifest_required_for_production":
                requires_calibration_preparation,
            **calibration_binding,
            **selector_policy_binding,
        })
        print(json.dumps({"status": "PASS", "mode": "dry_run",
                          "schedule_records": len(schedule)}))
        return 0

    profile = json.loads(platform.read_text(encoding="utf-8"))
    require(isinstance(profile, dict), "platform profile must be an object")
    required_power_profile = config.get("power_profile_label")
    if required_power_profile is not None:
        require(
            os.environ.get("SPARSEQ_POWER_PROFILE")
            == required_power_profile,
            "SPARSEQ_POWER_PROFILE does not match power_profile_label",
        )
    operator_lock_asserted = os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    if config.get("auto_policy_campaign") is not None:
        require(
            operator_lock_asserted,
            "auto-policy production campaign requires "
            "SPARSEQ_CLOCKS_VERIFIED=1",
        )
        if not args.resume:
            require(
                args.clock_preflight is not None,
                "auto-policy production campaign requires an explicit fresh "
                "read-only clock preflight",
            )
    provenance_path = args.output_dir / "provenance.json"
    preflight_path = args.output_dir / "thermal" / "clock-preflight.json"
    if args.resume:
        provenance = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        require(
            isinstance(provenance, dict)
            and provenance.get("schema_version") == 2
            and provenance.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and provenance.get("campaign_policy_digest") == policy_digest
            and provenance.get("config_sha256") == sha256(config_file)
            and provenance.get("platform_sha256") == sha256(platform)
            and provenance.get("runner_sha256") == sha256(runner)
            and provenance.get("runner_source_sha256")
            == sha256(runner_source)
            and provenance.get("source_git_head") == source_git_head
            and provenance.get("role_command_inventory") == role_commands
            and provenance.get("role_command_inventory_sha256")
            == role_commands_sha256
            and provenance.get("triad_schedule_balance")
            == schedule_balance
            and provenance.get("operator_clock_lock_asserted")
            is operator_lock_asserted
            and provenance.get("schedule_sha256") == sha256(schedule_path)
            and all(
                provenance.get(key) == value
                for key, value in {
                    **calibration_binding,
                    **preparation_binding,
                    **selector_policy_binding,
                }.items()
            ),
            "resume provenance belongs to an older or different policy",
        )
    # Do not attempt privilege escalation.  A fixed-command root capture can
    # be supplied explicitly; otherwise a permission failure is sealed and
    # keeps the campaign exploratory rather than being silently ignored.
    if args.resume:
        prior = json.loads(preflight_path.read_text(encoding="utf-8"))
        if prior.get("record_type") in {
            "jetson_root_clock_preflight",
            "jetson_readonly_clock_preflight",
        }:
            clock_preflight, sealed_mode = (
                validate_clock_preflight_envelope(
                    prior,
                    profile,
                    first_sample_monotonic_ns=time.monotonic_ns(),
                )
            )
            preflight_capture_mode = f"sealed_resume:{sealed_mode}"
        else:
            clock_preflight = prior.get("records")
            require(
                isinstance(clock_preflight, list),
                "resume preflight is missing",
            )
            reasons = validate_clock_preflight(clock_preflight)
            require(
                not reasons,
                f"sealed legacy clock preflight failed: {reasons}",
            )
            preflight_capture_mode = "sealed_resume:legacy"
        external_preflight_sha256 = None
        require(
            provenance.get("clock_preflight_sha256")
            == sha256(preflight_path)
            and (
                provenance.get("clock_preflight_capture_mode")
                == sealed_mode
                if prior.get("record_type") in {
                    "jetson_root_clock_preflight",
                    "jetson_readonly_clock_preflight",
                }
                else provenance.get("clock_preflight_capture_mode")
                == "inline_unprivileged_fixed_commands"
            ),
            "resume clock preflight differs from sealed provenance",
        )
    elif args.clock_preflight is not None:
        external_path = args.clock_preflight.resolve()
        require(external_path.is_file(), "external clock preflight is missing")
        external = json.loads(external_path.read_text(encoding="utf-8"))
        clock_preflight, preflight_capture_mode = (
            validate_clock_preflight_envelope(
                external,
                profile,
                first_sample_monotonic_ns=time.monotonic_ns(),
            )
        )
        external_preflight_sha256 = sha256(external_path)
        write_json(preflight_path, external)
    else:
        clock_preflight = [
            capture_clock_preflight(["/usr/bin/jetson_clocks", "--show"]),
            capture_clock_preflight(["/usr/sbin/nvpmodel", "-q"]),
        ]
        preflight_capture_mode = "inline_unprivileged_fixed_commands"
        external_preflight_sha256 = None
        write_json(preflight_path, {"schema_version": 1, "records": clock_preflight})
    if not args.resume:
        write_json(provenance_path, {
            "schema_version": 2, "experiment": config["experiment"],
            "started_at": utc_now(), "config_sha256": sha256(config_file),
            "platform_sha256": sha256(platform), "runner_sha256": sha256(runner),
            "runner_source_sha256": sha256(runner_source),
            "source_git_head": source_git_head,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "operator_clock_lock_asserted": operator_lock_asserted,
            "clock_preflight_sha256": sha256(preflight_path),
            "clock_preflight_capture_mode": preflight_capture_mode,
            "external_clock_preflight_sha256": external_preflight_sha256,
            "schedule_sha256": sha256(schedule_path),
            "environment_capture_policy":
                "SPARSEQ_CLOCKS_VERIFIED and SPARSEQ_POWER_PROFILE only",
            "power_profile_label": required_power_profile,
            "triad_schedule_balance": schedule_balance,
            "role_command_inventory": role_commands,
            "role_command_inventory_sha256": role_commands_sha256,
            **calibration_binding,
            **preparation_binding,
            **selector_policy_binding,
        })

    timed_path = args.output_dir / "timed.json"
    timed: list[dict[str, Any]] = (
        json.loads(timed_path.read_text(encoding="utf-8"))
        if args.resume and timed_path.is_file() else []
    )
    require(isinstance(timed, list), "timed checkpoint must be an array")
    timed_task_ids: set[str] = set()
    for item in timed:
        require(isinstance(item, dict), "timed checkpoint record is invalid")
        task_id = item.get("task_id")
        variant_id = item.get("variant")
        require(
            isinstance(task_id, str)
            and task_id in schedule_task_ids
            and task_id not in timed_task_ids,
            "timed checkpoint task ID is invalid or duplicated",
        )
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "timed checkpoint variant is invalid",
        )
        require(
            item.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest") == policy_digest,
            "timed checkpoint campaign policy differs",
        )
        validate_checkpoint_schedule_binding(
            item,
            schedule_by_task[task_id],
            checkpoint="timed checkpoint",
        )
        timed_record = item.get("timed")
        require(isinstance(timed_record, dict),
                "timed checkpoint measurement is invalid")
        timed_family = families[str(item["family"])]
        timed_variant = variants[variant_id]
        timed_seed = int(item["effective_seed"])
        timed_calibration_identity = calibration_identity_for(
            calibration_index,
            timed_variant,
            timed_family,
            timed_seed,
            role=TIMED_ROLE,
        )
        validate_phase_record(
            timed_record,
            config,
            timed_variant,
            role=TIMED_ROLE,
            family=timed_family,
            effective_seed_value=timed_seed,
            calibration_identity=timed_calibration_identity,
            expected_source_git_head=source_git_head,
        )
        require(
            item.get("selector_decision_path_digest")
            == selector_decision_path_digest(
                timed_record,
                timed_variant,
                role_label="timed checkpoint",
                expected_gate_semantic_digests=
                    calibration_selector_semantic_plan(
                        timed_calibration_identity,
                        role_label="timed checkpoint",
                    ),
                expected_cost_class_keys=calibration_selector_cost_class_plan(
                    timed_calibration_identity,
                    role_label="timed checkpoint",
                ),
            ),
            "timed checkpoint selector decision-path seal differs",
        )
        started_ns = item.get("task_started_at_monotonic_ns")
        completed_ns = item.get("task_completed_at_monotonic_ns")
        require(
            isinstance(started_ns, int)
            and not isinstance(started_ns, bool)
            and isinstance(completed_ns, int)
            and not isinstance(completed_ns, bool)
            and 0 <= started_ns <= completed_ns
            and item.get("task_monotonic_duration_ns")
            == completed_ns - started_ns
            and isinstance(item.get("task_started_at_utc"), str)
            and isinstance(item.get("task_completed_at_utc"), str),
            "timed checkpoint task interval is invalid",
        )
        timed_task_ids.add(task_id)
    timed_by_task = {
        str(item["task_id"]): item for item in timed
    }
    completed_timed = set(timed_task_ids)
    if args.phase == "replay":
        require(args.resume and completed_timed == schedule_task_ids,
                "replay phase requires a complete timed checkpoint")
    intervals: list[dict[str, Any]] = []
    for item in timed:
        require(isinstance(item, dict), "timed checkpoint record is invalid")
        intervals.append({
            "task_id": item.get("task_id"), "thermal_epoch": item.get("thermal_block"),
            "started_at_utc": item.get("task_started_at_utc"),
            "completed_at_utc": item.get("task_completed_at_utc"),
            "started_at_monotonic_ns": item.get("task_started_at_monotonic_ns"),
            "completed_at_monotonic_ns": item.get("task_completed_at_monotonic_ns"),
        })
    telemetry_paths: list[Path] = []
    interval_ms = int(config["thermal"]["tegrastats_interval_ms"])
    for thermal_block in config["thermal_blocks"]:
        block = int(thermal_block)
        raw_path = args.output_dir / "thermal" / f"block-{block:02d}-tegrastats.log"
        parsed_path = args.output_dir / "thermal" / f"block-{block:02d}-telemetry.jsonl"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry_paths.append(parsed_path)
        pending = [item for item in schedule if item["thermal_block"] == block
                   and item["task_id"] not in completed_timed]
        if not pending:
            continue
        capture = TegrastatsCapture.start(raw_path=raw_path, parsed_path=parsed_path,
                                          interval_ms=interval_ms, thermal_epoch=block)
        try:
            time.sleep(
                int(config["thermal"]["pre_task_settle_samples"])
                * interval_ms
                / 1_000.0
            )
            for task in pending:
                family = families[str(task["cell_id"])]
                variant = variants[str(task["variant"])]
                seed = int(task["effective_seed"])
                calibration_identity = calibration_identity_for(
                    calibration_index,
                    variant,
                    family,
                    seed,
                    role=TIMED_ROLE,
                )
                started_utc, started_ns = utc_now(), time.monotonic_ns()
                record = invoke(
                    runner,
                    platform,
                    config,
                    family,
                    variant,
                    seed,
                    role=TIMED_ROLE,
                    calibration_identity=calibration_identity,
                    expected_source_git_head=source_git_head,
                )
                completed_ns, completed_utc = time.monotonic_ns(), utc_now()
                interval = {
                    "task_id": task["task_id"], "thermal_epoch": block,
                    "started_at_utc": started_utc, "completed_at_utc": completed_utc,
                    "started_at_monotonic_ns": started_ns,
                    "completed_at_monotonic_ns": completed_ns,
                }
                intervals.append(interval)
                timed.append({
                    **task, "family": family["id"], "timed": record,
                    "selector_decision_path_digest":
                        selector_decision_path_digest(
                            record,
                            variant,
                            role_label="timed",
                            expected_gate_semantic_digests=
                                calibration_selector_semantic_plan(
                                    calibration_identity,
                                    role_label="timed",
                                ),
                            expected_cost_class_keys=
                                calibration_selector_cost_class_plan(
                                    calibration_identity,
                                    role_label="timed",
                                ),
                        ),
                    "task_started_at_utc": started_utc,
                    "task_completed_at_utc": completed_utc,
                    "task_started_at_monotonic_ns": started_ns,
                    "task_completed_at_monotonic_ns": completed_ns,
                    "task_monotonic_duration_ns": completed_ns - started_ns,
                })
                completed_timed.add(task["task_id"])
        finally:
            time.sleep(
                int(config["thermal"]["post_task_settle_samples"])
                * interval_ms
                / 1_000.0
            )
            capture.stop()
        write_json(timed_path, timed)

    if args.phase == "timed":
        write_json(timed_path, timed)
        print(json.dumps({"status": "PASS", "phase": "timed",
                          "timed_records": len(timed),
                          "output_dir": str(args.output_dir)}))
        return 0

    samples = [sample for path in telemetry_paths for sample in load_jsonl(path)]
    joins = join_tasks_to_samples(intervals, samples, sampling_interval_ms=interval_ms)
    write_jsonl(args.output_dir / "thermal" / "task-telemetry-join.jsonl", joins)
    qualification = evaluate_claim_qualification(
        profile, operator_lock_asserted=operator_lock_asserted,
        samples=samples, task_joins=joins,
        clock_preflight_records=clock_preflight,
    )
    if config.get("auto_policy_campaign") is not None:
        require(
            qualification.get("qualification") == "claim_eligible"
            and qualification.get("reasons") == [],
            "auto-policy campaign thermal/clock qualification failed",
        )
    write_json(args.output_dir / "thermal" / "qualification.json", qualification)

    # This first replay intentionally preserves the timed invocation's trace
    # policy.  Enabling trace changes the deferred-monomial CUDA fast path, so
    # correctness for the performance path and support-evolution
    # instrumentation must be separate executions.
    replay_path = args.output_dir / "replay-progress.json"
    completed: list[dict[str, Any]] = (
        json.loads(replay_path.read_text(encoding="utf-8"))
        if args.resume and replay_path.is_file() else []
    )
    require(isinstance(completed, list), "replay checkpoint must be an array")
    replayed: set[str] = set()
    for item in completed:
        require(isinstance(item, dict), "replay checkpoint record is invalid")
        task_id = item.get("task_id")
        variant_id = item.get("variant")
        require(
            isinstance(task_id, str)
            and task_id in timed_by_task
            and task_id not in replayed,
            "replay checkpoint task ID is invalid or duplicated",
        )
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "replay checkpoint variant is invalid",
        )
        authoritative_timed = timed_by_task.get(str(task_id))
        replay_extension_fields = {
            "replay",
            "replay_evidence",
            "replay_selector_decision_path_digest",
            "replay_execution_role",
            "replay_trace_policy_matches_timed",
            "replay_timing_claim_eligible",
            "qualification",
        }
        require(
            isinstance(authoritative_timed, dict)
            and all(
                item.get(key) == value
                for key, value in authoritative_timed.items()
            )
            and set(item)
            == set(authoritative_timed) | replay_extension_fields,
            "replay checkpoint substituted or altered its authoritative "
            "timed row",
        )
        require(
            item.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest") == policy_digest,
            "replay checkpoint campaign policy differs",
        )
        validate_checkpoint_schedule_binding(
            item,
            schedule_by_task[task_id],
            checkpoint="correctness replay checkpoint",
        )
        replay_record = item.get("replay")
        require(
            isinstance(replay_record, dict),
            "replay checkpoint measurement is invalid",
        )
        replay_family = families[str(item["family"])]
        replay_variant = variants[variant_id]
        replay_seed = int(item["effective_seed"])
        replay_calibration_identity = calibration_identity_for(
            calibration_index,
            replay_variant,
            replay_family,
            replay_seed,
            role=CORRECTNESS_REPLAY_ROLE,
        )
        validate_phase_record(
            replay_record,
            config,
            replay_variant,
            role=CORRECTNESS_REPLAY_ROLE,
            family=replay_family,
            effective_seed_value=replay_seed,
            calibration_identity=replay_calibration_identity,
            expected_source_git_head=source_git_head,
        )
        replay_evidence = validate_final_state_evidence(
            replay_record, role="sealed confirmation correctness replay"
        )
        require(
            isinstance(item.get("timed"), dict)
            and item["timed"].get("circuit_semantic_digest")
            == replay_record.get("circuit_semantic_digest"),
            "timed/correctness replay circuit semantic digest mismatch",
        )
        require(
            item["timed"].get("execution_policy_digest")
            == replay_record.get("execution_policy_digest"),
            "timed/correctness replay execution policy digest mismatch",
        )
        replay_selector_digest = selector_decision_path_digest(
            replay_record,
            replay_variant,
            role_label="correctness replay checkpoint",
            expected_gate_semantic_digests=
                calibration_selector_semantic_plan(
                    replay_calibration_identity,
                    role_label="correctness replay checkpoint",
                ),
            expected_cost_class_keys=calibration_selector_cost_class_plan(
                replay_calibration_identity,
                role_label="correctness replay checkpoint",
            ),
        )
        require(
            item.get("replay_selector_decision_path_digest")
            == replay_selector_digest
            == item.get("selector_decision_path_digest"),
            "timed/correctness selector decision paths differ",
        )
        require(
            item.get("replay_evidence") == replay_evidence,
            "sealed correctness replay evidence differs from its record",
        )
        replayed.add(task_id)
    for item in timed:
        if item.get("task_id") in replayed:
            continue
        family = families[str(item["family"])]
        variant = variants[str(item["variant"])]
        seed = int(item["effective_seed"])
        replay_calibration_identity = calibration_identity_for(
            calibration_index,
            variant,
            family,
            seed,
            role=CORRECTNESS_REPLAY_ROLE,
        )
        replay_record = invoke(
            runner, platform, config, family, variant,
            seed, role=CORRECTNESS_REPLAY_ROLE,
            calibration_identity=replay_calibration_identity,
            expected_source_git_head=source_git_head,
        )
        if (
            item["timed"].get("circuit_semantic_digest")
            != replay_record.get("circuit_semantic_digest")
        ):
            raise RuntimeError(
                "timed/correctness replay circuit semantic digest mismatch"
            )
        if (
            item["timed"].get("execution_policy_digest")
            != replay_record.get("execution_policy_digest")
        ):
            raise RuntimeError(
                "timed/correctness replay execution policy digest mismatch"
            )
        evidence = validate_final_state_evidence(
            replay_record, role="confirmation correctness replay"
        )
        replay_selector_digest = selector_decision_path_digest(
            replay_record,
            variant,
            role_label="correctness replay",
            expected_gate_semantic_digests=
                calibration_selector_semantic_plan(
                    replay_calibration_identity,
                    role_label="correctness replay",
                ),
            expected_cost_class_keys=calibration_selector_cost_class_plan(
                replay_calibration_identity,
                role_label="correctness replay",
            ),
        )
        require(
            replay_selector_digest
            == item.get("selector_decision_path_digest"),
            "timed/correctness selector decision paths differ",
        )
        # Dense runs validate against their same-precision dense backend; sparse
        # runs do so through the runner's dense_cuda verifier.  Pairing and
        # cross-variant comparison are deferred to the checked processor.
        completed.append({
            **item, "replay": replay_record, "replay_evidence": evidence,
            "replay_selector_decision_path_digest":
                replay_selector_digest,
            "replay_execution_role":
                "timer_external_correctness_and_final_state_evidence",
            "replay_trace_policy_matches_timed": True,
            "replay_timing_claim_eligible": False,
            "qualification": qualification["qualification"],
        })
        replayed.add(item["task_id"])
        write_json(replay_path, completed)

    correctness_by_task = {
        str(item["task_id"]): item for item in completed
    }
    require(
        set(correctness_by_task) == completed_timed,
        "correctness replay checkpoint is incomplete",
    )

    trace_path = args.output_dir / "support-trace-progress.json"
    trace_completed: list[dict[str, Any]] = (
        json.loads(trace_path.read_text(encoding="utf-8"))
        if args.resume and trace_path.is_file() else []
    )
    require(
        isinstance(trace_completed, list),
        "support-trace checkpoint must be an array",
    )
    trace_by_task: dict[str, dict[str, Any]] = {}
    for entry in trace_completed:
        require(
            isinstance(entry, dict),
            "support-trace checkpoint record is invalid",
        )
        task_id = entry.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id in correctness_by_task
            and task_id not in trace_by_task,
            "support-trace checkpoint task ID is invalid or duplicated",
        )
        require(
            set(entry)
            == (
                set(schedule_by_task[task_id])
                | {
                    "family",
                    "trace_replay",
                    "trace_replay_evidence",
                    "trace_selector_decision_path_digest",
                }
            ),
            "support-trace checkpoint contains an incomplete or unknown "
            "wrapper",
        )
        require(
            entry.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and entry.get("campaign_policy_digest") == policy_digest,
            "support-trace checkpoint campaign policy differs",
        )
        validate_checkpoint_schedule_binding(
            entry,
            schedule_by_task[task_id],
            checkpoint="support-trace checkpoint",
        )
        source = correctness_by_task[task_id]
        variant_id = source.get("variant")
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "support-trace checkpoint variant is invalid",
        )
        trace_record = entry.get("trace_replay")
        require(
            isinstance(trace_record, dict),
            "support-trace checkpoint measurement is invalid",
        )
        trace_family = families[str(source["family"])]
        trace_variant = variants[variant_id]
        trace_seed = int(source["effective_seed"])
        trace_calibration_identity = calibration_identity_for(
            calibration_index,
            trace_variant,
            trace_family,
            trace_seed,
            role=SUPPORT_TRACE_REPLAY_ROLE,
        )
        validate_phase_record(
            trace_record,
            config,
            trace_variant,
            role=SUPPORT_TRACE_REPLAY_ROLE,
            family=trace_family,
            effective_seed_value=trace_seed,
            calibration_identity=trace_calibration_identity,
            expected_source_git_head=source_git_head,
        )
        trace_evidence = validate_final_state_evidence(
            trace_record, role="sealed confirmation support-trace replay"
        )
        require(
            source["timed"].get("circuit_semantic_digest")
            == trace_record.get("circuit_semantic_digest"),
            "timed/support-trace circuit semantic digest mismatch",
        )
        require(
            source["timed"].get("execution_policy_digest")
            == trace_record.get("execution_policy_digest"),
            "timed/support-trace state-evolution policy digest mismatch",
        )
        validate_role_policy_relationships(
            source["timed"], source["replay"], trace_record
        )
        require(
            entry.get("trace_replay_evidence") == trace_evidence,
            "sealed support-trace evidence differs from its record",
        )
        trace_selector_digest = selector_decision_path_digest(
            trace_record,
            trace_variant,
            role_label="support-trace checkpoint",
            expected_gate_semantic_digests=
                calibration_selector_semantic_plan(
                    trace_calibration_identity,
                    role_label="support-trace checkpoint",
                ),
            expected_cost_class_keys=calibration_selector_cost_class_plan(
                trace_calibration_identity,
                role_label="support-trace checkpoint",
            ),
        )
        require(
            entry.get("trace_selector_decision_path_digest")
            == trace_selector_digest,
            "support-trace selector decision-path seal differs",
        )
        if trace_variant["backend"] == AUTO_PLAN_BACKEND:
            require(
                trace_selector_digest
                == source.get("selector_decision_path_digest")
                == source.get("replay_selector_decision_path_digest"),
                "pre-run auto timed/correctness/support selector decision "
                "paths differ",
            )
        correctness_evidence = source["replay_evidence"]
        for field in (
            "circuit_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
            "final_state_amplitudes",
        ):
            require(
                trace_evidence.get(field) == correctness_evidence.get(field),
                f"correctness/support-trace replay differs in {field}",
            )
        trace_by_task[task_id] = entry

    for item in timed:
        task_id = str(item["task_id"])
        if task_id in trace_by_task:
            continue
        family = families[str(item["family"])]
        variant = variants[str(item["variant"])]
        seed = int(item["effective_seed"])
        trace_calibration_identity = calibration_identity_for(
            calibration_index,
            variant,
            family,
            seed,
            role=SUPPORT_TRACE_REPLAY_ROLE,
        )
        trace_record = invoke(
            runner, platform, config, family, variant,
            seed, role=SUPPORT_TRACE_REPLAY_ROLE,
            calibration_identity=trace_calibration_identity,
            expected_source_git_head=source_git_head,
        )
        if (
            item["timed"].get("circuit_semantic_digest")
            != trace_record.get("circuit_semantic_digest")
        ):
            raise RuntimeError(
                "timed/support-trace circuit semantic digest mismatch"
            )
        if (
            item["timed"].get("execution_policy_digest")
            != trace_record.get("execution_policy_digest")
        ):
            raise RuntimeError(
                "timed/support-trace state-evolution policy digest mismatch"
            )
        validate_role_policy_relationships(
            item["timed"],
            correctness_by_task[task_id]["replay"],
            trace_record,
        )
        trace_evidence = validate_final_state_evidence(
            trace_record, role="confirmation support-trace replay"
        )
        correctness_evidence = correctness_by_task[task_id]["replay_evidence"]
        for field in (
            "circuit_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
            "final_state_amplitudes",
        ):
            require(
                trace_evidence.get(field) == correctness_evidence.get(field),
                f"correctness/support-trace replay differs in {field}",
            )
        trace_selector_digest = selector_decision_path_digest(
            trace_record,
            variant,
            role_label="support-trace replay",
            expected_gate_semantic_digests=
                calibration_selector_semantic_plan(
                    trace_calibration_identity,
                    role_label="support-trace replay",
                ),
            expected_cost_class_keys=calibration_selector_cost_class_plan(
                trace_calibration_identity,
                role_label="support-trace replay",
            ),
        )
        if variant["backend"] == AUTO_PLAN_BACKEND:
            require(
                trace_selector_digest
                == item.get("selector_decision_path_digest")
                == correctness_by_task[task_id].get(
                    "replay_selector_decision_path_digest"
                ),
                "pre-run auto timed/correctness/support selector decision "
                "paths differ",
            )
        entry = {
            **schedule_by_task[task_id],
            "family": family["id"],
            "trace_replay": trace_record,
            "trace_replay_evidence": trace_evidence,
            "trace_selector_decision_path_digest":
                trace_selector_digest,
        }
        trace_completed.append(entry)
        trace_by_task[task_id] = entry
        write_json(trace_path, trace_completed)

    require(
        set(trace_by_task) == completed_timed,
        "support-trace replay checkpoint is incomplete",
    )
    records: list[dict[str, Any]] = []
    for item in completed:
        trace_entry = trace_by_task[str(item["task_id"])]
        records.append({
            **item,
            "trace_replay": trace_entry["trace_replay"],
            "trace_replay_evidence": trace_entry["trace_replay_evidence"],
            "trace_selector_decision_path_digest":
                trace_entry["trace_selector_decision_path_digest"],
            "trace_replay_execution_role":
                "instrumented_support_evolution_only",
            "trace_replay_execution_path_equivalent_to_timed": False,
            "trace_replay_timing_claim_eligible": False,
            "trace_replay_selector_performance_claim_eligible": False,
            "trace_replay_selector_performance_exclusion_reason":
                "trace_nonzero_amplitudes adds observer synchronization and "
                "host-export work not represented by gate calibration",
        })
    validate_campaign_record_git_shas(records, source_git_head)
    seeded_family_circuit_counts = validate_seeded_family_independence(
        records,
        config,
    )
    selector_path_inventory = auto_selector_decision_path_inventory(records)
    require(
        build_calibration_artifact_inventory(schedule, families, variants)
        == calibration_inventory,
        "calibration artifact inventory changed during the campaign",
    )
    require(
        load_jsonl(schedule_path) == schedule
        and role_command_inventory(
            schedule, families, variants, runner, platform, config
        ) == role_commands
        and sha256(config_file)
        == json.loads(
            provenance_path.read_text(encoding="utf-8")
        ).get("config_sha256")
        and sha256(platform)
        == json.loads(
            provenance_path.read_text(encoding="utf-8")
        ).get("platform_sha256")
        and sha256(runner)
        == json.loads(
            provenance_path.read_text(encoding="utf-8")
        ).get("runner_sha256")
        and sha256(runner_source)
        == json.loads(
            provenance_path.read_text(encoding="utf-8")
        ).get("runner_source_sha256")
        and source_git_head
        == json.loads(
            provenance_path.read_text(encoding="utf-8")
        ).get("source_git_head")
        and production_source_git_head() == source_git_head
        and auto_plan_selector_policy_binding(config)
        == selector_policy_binding,
        "campaign config/platform/runner/schedule changed during execution",
    )
    if requires_calibration_preparation:
        require(
            args.calibration_preparation_manifest is not None,
            "calibration preparation manifest disappeared",
        )
        require(
            validate_calibration_preparation_manifest(
                args.calibration_preparation_manifest,
                config_file=config_file,
                platform=platform,
                runner=runner,
                calibration_inventory=calibration_inventory,
            )
            == preparation_binding,
            "calibration preparation provenance changed during the campaign",
        )
    if config.get("auto_policy_campaign") is not None:
        require(
            not production_worktree_status(),
            "git worktree changed during the auto-policy campaign",
        )
    write_json(args.output_dir / "records.json", records)
    raw_telemetry_inventory = file_inventory(
        [
            args.output_dir
            / "thermal"
            / f"block-{int(block):02d}-tegrastats.log"
            for block in config["thermal_blocks"]
        ],
        root=args.output_dir,
    )
    parsed_telemetry_inventory = file_inventory(
        telemetry_paths, root=args.output_dir
    )
    policy_inventory = execution_policy_inventory(records)
    observer_inventory = observer_evidence_policy_inventory(records)
    final_provenance = json.loads(
        provenance_path.read_text(encoding="utf-8")
    )
    require(
        isinstance(final_provenance, dict),
        "campaign provenance is invalid",
    )
    final_provenance.update({
        "execution_policy_digest_inventory": policy_inventory,
        "execution_policy_digest_inventory_sha256":
            canonical_sha256(policy_inventory),
        "observer_evidence_policy_digest_inventory": observer_inventory,
        "observer_evidence_policy_digest_inventory_sha256":
            canonical_sha256(observer_inventory),
        "seeded_family_unique_circuit_semantic_digest_counts":
            seeded_family_circuit_counts,
        "auto_selector_decision_path_inventory":
            selector_path_inventory,
        "auto_selector_decision_path_inventory_sha256":
            canonical_sha256(selector_path_inventory),
        "completed_at": utc_now(),
    })
    write_json(provenance_path, final_provenance)
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": config["experiment"],
        "created_at": utc_now(), "qualification": qualification["qualification"],
        "qualification_reasons": qualification["reasons"],
        "config_sha256": sha256(config_file), "platform_sha256": sha256(platform),
        "runner_sha256": sha256(runner), "schedule_sha256": sha256(args.output_dir / "schedule.jsonl"),
        "runner_source_sha256": sha256(runner_source),
        "source_git_head": source_git_head,
        "records_sha256": sha256(args.output_dir / "records.json"),
        "task_telemetry_join_sha256": sha256(args.output_dir / "thermal" / "task-telemetry-join.jsonl"),
        "qualification_sha256": sha256(args.output_dir / "thermal" / "qualification.json"),
        "clock_preflight_sha256": sha256(preflight_path),
        "provenance_sha256": sha256(provenance_path),
        "records": len(records), "telemetry_samples": len(samples),
        "correctness_replay_records": len(completed),
        "support_trace_replay_records": len(trace_completed),
        "raw_thermal_telemetry_inventory": raw_telemetry_inventory,
        "raw_thermal_telemetry_inventory_sha256":
            canonical_sha256(raw_telemetry_inventory),
        "parsed_thermal_telemetry_inventory": parsed_telemetry_inventory,
        "parsed_thermal_telemetry_inventory_sha256":
            canonical_sha256(parsed_telemetry_inventory),
        "checkpoint_supersession": {
            "authoritative_final_artifact": "records.json",
            "transient_checkpoints": [
                "timed.json",
                "replay-progress.json",
                "support-trace-progress.json",
            ],
            "transient_checkpoints_are_not_manifest_claim_inputs": True,
        },
        "timed_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "correctness_replay_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "timer_external_trace_replay_policy":
            config["timer_external_trace_replay"],
        "support_trace_execution_path_equivalent_to_timed": False,
        "support_trace_timing_claim_eligible": False,
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": policy_digest,
        "triad_schedule_balance": schedule_balance,
        "seeded_family_unique_circuit_semantic_digest_counts":
            seeded_family_circuit_counts,
        "auto_selector_decision_path_inventory":
            selector_path_inventory,
        "auto_selector_decision_path_inventory_sha256":
            canonical_sha256(selector_path_inventory),
        "execution_policy_digest_inventory": policy_inventory,
        "execution_policy_digest_inventory_sha256": hashlib.sha256(
            canonical_bytes(policy_inventory)
        ).hexdigest(),
        "observer_evidence_policy_digest_inventory": observer_inventory,
        "observer_evidence_policy_digest_inventory_sha256":
            canonical_sha256(observer_inventory),
        "role_command_inventory": role_commands,
        "role_command_inventory_sha256": role_commands_sha256,
        "campaign_execution_policy_binding_digest":
            execution_policy_binding_digest(
                policy_digest,
                policy_inventory,
                observer_inventory,
                role_commands,
        ),
        **calibration_binding,
        **preparation_binding,
        **selector_policy_binding,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"status": "PASS", "records": len(records),
                      "qualification": qualification["qualification"],
                      "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
