#!/usr/bin/env python3
"""Focused tests for the three-way Jetson auto-policy summarizer."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPOSITORY_ROOT / "scripts"
CONFIG_PATH = (
    REPOSITORY_ROOT
    / "configs/experiments/jetson-auto-policy-confirmation.json"
)
sys.path.insert(0, str(SCRIPTS))

import summarize_auto_policy_confirmation as summary_module  # noqa: E402


TEST_SOURCE_GIT_HEAD = "a" * 40


def sha(label: str) -> str:
    return "sha256:" + hashlib.sha256(label.encode("utf-8")).hexdigest()


def raw_sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def preregistered_config() -> dict[str, Any]:
    value = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AssertionError("test config must be an object")
    return value


def preregistered_config_v2() -> dict[str, Any]:
    value = copy.deepcopy(preregistered_config())
    value["instance_seeds"] = [
        98317,
        196613,
        393241,
        786433,
        1572869,
    ]
    value["campaign_seed"] = 20260730
    development_seeds = list(
        summary_module.AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS
    )
    value["auto_policy_campaign"] = {
        "profile": summary_module.AUTO_POLICY_PROFILE_V2,
        "reference_confirmation_config":
            "configs/experiments/jetson-auto-policy-confirmation.json",
        "reference_confirmation_instance_seeds": development_seeds,
        "development_instance_seeds": development_seeds,
        "development_frozen_before_heldout": True,
        "selector_policy": summary_module.AUTO_PLAN_CONTROLLER_KIND,
        "selector_threshold_numerator": 1,
        "selector_threshold_denominator": 2,
        "measurement_batches_per_instance": 5,
        "timed_arm_schedule": "balanced-contiguous-triads-v1",
    }
    auto = value["variants"][2]
    auto["backend"] = summary_module.AUTO_PLAN_BACKEND
    auto["wire_layout"] = "automatic"
    auto.pop("calibration_template")
    return value


def calibration(
    family: str,
    effective_seed: int,
    trace_on: bool,
) -> str:
    label = f"{family}:{effective_seed}:{int(trace_on)}"
    return "fnv1a64:" + hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]


def evidence(execution: dict[str, Any]) -> dict[str, Any]:
    return {
        "circuit_semantic_digest":
            execution["circuit_semantic_digest"],
        "final_state_semantic_digest":
            execution["final_state_semantic_digest"],
        "exact_support_digest": execution["exact_support_digest"],
        "exact_support_amplitudes":
            execution["exact_support_amplitudes"],
        "final_state_amplitudes":
            execution["final_state_amplitudes"],
        "structural_false_zero_events": 0,
        "relative_l2": execution["relative_l2"],
    }


def selector_telemetry(
    *,
    gate_semantic_digests: list[str],
    converted: bool = False,
) -> dict[str, Any]:
    decisions = [
        {
            "gate_index": 0,
            "gate_semantic_digest": gate_semantic_digests[0],
            "cost_class_key": "single:h:local:b10",
            "online_choice": (
                "dense_cuquantum"
                if converted
                else "block_sparse_cuda"
            ),
            "reason": "converted" if converted else "sparse_predicted_winner",
            "curve_matched": True,
            "schedule_matched": True,
            "active_block_ratio_valid": True,
            "density_in_domain": True,
            "predicted_dense_win": converted,
            "horizon_in_domain": True,
            "offline_oracle_prefers_vendor": converted,
            "conversion_triggered": converted,
            "consecutive_dense_wins": int(converted),
            "remaining_gates": 2,
            "horizon_covered_gates": 2,
            "active_block_ratio": 0.25,
            "predicted_sparse_gate_ns": 1.0,
            "predicted_vendor_gate_ns": 2.0,
            "predicted_offline_oracle_gate_ns": 1.0,
            "predicted_remaining_fixed_sparse_ns": 2.0,
            "predicted_remaining_fixed_vendor_ns": 4.0,
            "predicted_remaining_offline_oracle_ns": 2.0,
            "predicted_online_counterfactual_ns": 2.0,
            "predicted_regret_input_ns": 0.0,
            "calibrated_conversion_ns": 1.0,
            "selector_elapsed_ns": 1.0,
        },
        {
            "gate_index": 1,
            "gate_semantic_digest": gate_semantic_digests[1],
            "cost_class_key": "single:x:local:b10",
            "online_choice": (
                "dense_cuquantum"
                if converted
                else "block_sparse_cuda"
            ),
            "reason": (
                "dense_resident"
                if converted
                else "conversion_not_amortized"
            ),
            "curve_matched": True,
            "schedule_matched": True,
            "active_block_ratio_valid": True,
            "density_in_domain": True,
            "predicted_dense_win": True,
            "horizon_in_domain": True,
            "offline_oracle_prefers_vendor": False,
            "conversion_triggered": False,
            "consecutive_dense_wins": int(converted),
            "remaining_gates": 1,
            "horizon_covered_gates": 1,
            "active_block_ratio": 0.25,
            "predicted_sparse_gate_ns": 1.0,
            "predicted_vendor_gate_ns": 2.0,
            "predicted_offline_oracle_gate_ns": 1.0,
            "predicted_remaining_fixed_sparse_ns": 1.0,
            "predicted_remaining_fixed_vendor_ns": 2.0,
            "predicted_remaining_offline_oracle_ns": 1.0,
            "predicted_online_counterfactual_ns": 1.0,
            "predicted_regret_input_ns": 0.0,
            "calibrated_conversion_ns": 1.0,
            "selector_elapsed_ns": 1.0,
        },
    ]
    return {
        "sparse_decision_gates": 1 if converted else 2,
        "matched_signature_gates": 1 if converted else 2,
        "signature_ood_gates": 0,
        "schedule_ood_gates": 0,
        "density_ood_gates": 0,
        "horizon_ood_evaluations": 0,
        "predicted_dense_win_gates": 1,
        "break_even_evaluations": 1,
        "amortized_conversion_decisions": int(converted),
        "nonamortized_conversion_decisions": int(not converted),
        "selector_elapsed_ns": 3.0 if converted else 2.0,
        "predicted_fixed_sparse_prefix_ns": 2.0,
        "predicted_fixed_vendor_prefix_ns": 4.0,
        "predicted_offline_oracle_prefix_ns": 2.0,
        "predicted_online_prefix_ns": 2.0,
        "decision_domain_coverage": 1.0,
        "decisions": decisions,
    }


def execution(
    *,
    variant: str,
    role: str,
    family: str,
    instance: int,
    effective_seed: int,
    elapsed_ns: float,
) -> dict[str, Any]:
    trace_on = role == "trace_replay"
    block_bits = 0 if family == "reversible" else 10
    value: dict[str, Any] = {
        "status": "PASS",
        "git_sha": TEST_SOURCE_GIT_HEAD[:12],
        "qubits": 8,
        "block_bits": block_bits,
        "gates_applied": 2,
        "circuit_semantic_digest": sha(f"logical-{family}-{instance}"),
        "execution_circuit_semantic_digest":
            sha(f"execution-{family}-{variant}-{instance}"),
        "gate_traces": [
            {
                "gate_index": index,
                "gate_semantic_digest": (
                    "fnv1a64-gate-v1:"
                    f"{family}-{variant}-{instance}-{index}"
                ),
            }
            for index in range(2)
        ],
        "elapsed_ns": elapsed_ns,
        # Deliberately contradictory; the summarizer must not use it.
        "backend_timed_region_ns": 1.0 if variant == "auto" else 10_000.0,
        "execution_policy_digest":
            sha(f"execution-policy-{variant}-{block_bits}"),
        "execution_policy_digest_algorithm": "sha256",
        "execution_policy_digest_scope":
            summary_module.EXECUTION_POLICY_DIGEST_SCOPE,
        "observer_evidence_policy_digest":
            sha(f"observer-policy-{variant}-{block_bits}-{role}"),
        "observer_evidence_policy_digest_algorithm": "sha256",
        "observer_evidence_policy_digest_scope":
            summary_module.OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE,
        "calibration_digest": (
            calibration(family, effective_seed, trace_on)
            if variant == "auto"
            else None
        ),
    }
    if role != "timed":
        value.update(
            {
                "accuracy_validated": True,
                "verified_final_state": True,
                "final_state_finite": True,
                "relative_l2_tolerance": 1.0e-5,
                "relative_l2": 1.0e-7,
                "final_state_semantic_digest":
                    sha(f"state-{family}-{variant}-{instance}"),
                "exact_support_digest":
                    sha(f"support-{family}-{instance}"),
                "exact_support_amplitudes": 4,
                "final_state_amplitudes": 256,
                "structural_false_zero_events": 0,
            }
        )
    if variant == "auto":
        value.update(
            {
                "auto_using_dense_backend": False,
                "conversion_attempts": 0,
                "conversion_failures": 0,
                "representation_conversions": 0,
                "conversion_elapsed_ns": 0.0,
                "conversion_host_staging_bytes": 0,
                "conversion_transfer_bytes": 0,
                "conversion_disable_events": 0,
                "conversion_disabled_due_to_export_cap": False,
                "conversion_disabled_due_to_failure": False,
                "conversion_disabled_reason": None,
                "auto_controller_kind":
                    "multi_signature_remaining_horizon_portfolio",
                "auto_dense_backend": "dense_cuquantum",
                "portfolio_selector_telemetry": selector_telemetry(
                    gate_semantic_digests=[
                        (
                            "fnv1a64-gate-v1:"
                            f"{family}-{variant}-{instance}-{index}"
                        )
                        for index in range(2)
                    ]
                ),
            }
        )
    return value


def record(
    *,
    task: dict[str, Any],
    auto_elapsed_ns: float,
    qualification: str = "claim_eligible",
) -> dict[str, Any]:
    variant = str(task["variant"])
    family = str(task["cell_id"])
    instance = int(task["instance_seed"])
    effective_seed = int(task["effective_seed"])
    elapsed = {
        "dense": 100.0,
        "certificate": 80.0,
        "auto": auto_elapsed_ns,
    }[variant]
    replay = execution(
        variant=variant,
        role="replay",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=9_000.0,
    )
    trace = execution(
        variant=variant,
        role="trace_replay",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=8_000.0,
    )
    timed = execution(
        variant=variant,
        role="timed",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=elapsed,
    )
    result = {
        **task,
        "family": family,
        "qualification": qualification,
        "timed": timed,
        "replay": replay,
        "replay_evidence": evidence(replay),
        "trace_replay": trace,
        "trace_replay_evidence": evidence(trace),
    }
    if variant == "auto":
        result.update(
            {
                "selector_decision_path_digest":
                    summary_module._selector_decision_path_digest(
                        timed,
                        context="test.timed",
                    ),
                "replay_selector_decision_path_digest":
                    summary_module._selector_decision_path_digest(
                        replay,
                        context="test.correctness_replay",
                    ),
                "trace_selector_decision_path_digest":
                    summary_module._selector_decision_path_digest(
                        trace,
                        context="test.support_trace_replay",
                    ),
            }
        )
    return result


def execution_v2(
    *,
    variant: str,
    role: str,
    family: str,
    instance: int,
    effective_seed: int,
    elapsed_ns: float,
    inclusive_elapsed_ns: float,
) -> dict[str, Any]:
    sparse_selected = family in {"reversible", "hybrid"}
    selected_variant = "certificate" if sparse_selected else "dense"
    semantic_variant = selected_variant if variant == "auto" else variant
    value = execution(
        variant=semantic_variant,
        role=role,
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=elapsed_ns,
    )
    signed_count = 2 if sparse_selected else 0
    for index, trace in enumerate(value["gate_traces"]):
        trace["algebra_class"] = (
            "signed_monomial"
            if index < signed_count
            else "general_unitary"
        )
    value["elapsed_ns_including_transformation_preprocessing"] = (
        inclusive_elapsed_ns
    )
    value["transformation_preprocessing_elapsed_ns"] = (
        inclusive_elapsed_ns - elapsed_ns
    )
    value["scheduled_logical_circuit_semantic_digest"] = sha(
        f"scheduled-{family}-{instance}"
    )
    if variant != "auto":
        return value

    selected_backend = (
        "block_sparse_cuda" if sparse_selected else "dense_cuquantum"
    )
    selected_layout = "planned" if sparse_selected else "identity"
    decision_reason = (
        "strict_majority_with_sparse_batching_enabled"
        if sparse_selected
        else "dense_fail_closed"
    )
    value.update(
        {
            "backend": summary_module.AUTO_PLAN_BACKEND,
            "wire_layout": selected_layout,
            "requested_wire_layout": "automatic",
            "calibration_digest": None,
            "deferred_monomial_epoch": True,
            "affine_phase_compiler": True,
            "auto_using_dense_backend": not sparse_selected,
            "conversion_attempts": 0,
            "conversion_failures": 0,
            "representation_conversions": 0,
            "conversion_elapsed_ns": 0.0,
            "conversion_host_staging_bytes": 0,
            "conversion_transfer_bytes": 0,
            "conversion_disable_events": 0,
            "conversion_disabled_due_to_export_cap": False,
            "conversion_disabled_due_to_failure": False,
            "conversion_disabled_reason": None,
            "auto_controller_kind":
                summary_module.AUTO_PLAN_CONTROLLER_KIND,
            "auto_dense_backend": "dense_cuquantum",
            "auto_plan_selector_telemetry": {
                "schema_version": 1,
                "policy": summary_module.AUTO_PLAN_CONTROLLER_KIND,
                "decision_scope":
                    "scheduled_logical_circuit_before_wire_layout",
                "selected_backend": selected_backend,
                "selected_wire_layout": selected_layout,
                "requested_wire_layout": "automatic",
                "decision_reason": decision_reason,
                "gate_count": 2,
                "signed_monomial_gate_count": signed_count,
                "signed_monomial_gate_fraction":
                    float(signed_count) / 2.0,
                "sparse_threshold_numerator": 1,
                "sparse_threshold_denominator": 2,
                "threshold_comparison": "strictly_greater",
                "tie_break": "dense_cuquantum",
                "deferred_monomial_epoch_required": True,
                "affine_phase_compiler_required": True,
                "deferred_monomial_epoch_enabled": True,
                "affine_phase_compiler_enabled": True,
                "runtime_gate_selector_evaluations": 0,
                "scheduled_logical_circuit_semantic_digest": sha(
                    f"scheduled-{family}-{instance}"
                ),
                "selector_elapsed_ns": 3.0,
            },
        }
    )
    return value


def record_v2(
    *,
    task: dict[str, Any],
    auto_inclusive_elapsed_ns: float,
    qualification: str = "claim_eligible",
) -> dict[str, Any]:
    variant = str(task["variant"])
    family = str(task["cell_id"])
    instance = int(task["instance_seed"])
    effective_seed = int(task["effective_seed"])
    sparse_selected = family in {"reversible", "hybrid"}
    inclusive = {
        "dense": 120.0 if sparse_selected else 100.0,
        "certificate": 100.0 if sparse_selected else 120.0,
        "auto": auto_inclusive_elapsed_ns,
    }[variant]
    replay = execution_v2(
        variant=variant,
        role="replay",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=9_000.0,
        inclusive_elapsed_ns=9_100.0,
    )
    trace = execution_v2(
        variant=variant,
        role="trace_replay",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        elapsed_ns=8_000.0,
        inclusive_elapsed_ns=8_100.0,
    )
    timed = execution_v2(
        variant=variant,
        role="timed",
        family=family,
        instance=instance,
        effective_seed=effective_seed,
        # The inclusive field, not this backend-only field, is claim-bearing.
        elapsed_ns=inclusive - 5.0,
        inclusive_elapsed_ns=inclusive,
    )
    result = {
        **task,
        "family": family,
        "qualification": qualification,
        "timed": timed,
        "replay": replay,
        "replay_evidence": evidence(replay),
        "trace_replay": trace,
        "trace_replay_evidence": evidence(trace),
    }
    if variant == "auto":
        timed_digest = summary_module._auto_plan_decision_path_digest(
            timed, context="test.v2.timed"
        )
        replay_digest = summary_module._auto_plan_decision_path_digest(
            replay, context="test.v2.correctness_replay"
        )
        trace_digest = summary_module._auto_plan_decision_path_digest(
            trace, context="test.v2.support_trace_replay"
        )
        if not (timed_digest == replay_digest == trace_digest):
            raise AssertionError("v2 selector fixture is role-dependent")
        result.update(
            {
                "selector_decision_path_digest": timed_digest,
                "replay_selector_decision_path_digest": replay_digest,
                "trace_selector_decision_path_digest": trace_digest,
            }
        )
    return result


def bind_manifest_record_seals(
    records: list[dict[str, Any]],
    manifest: dict[str, Any],
    config: dict[str, Any],
) -> None:
    execution_inventory: set[tuple[str, str, int, str]] = set()
    observer_inventory: set[tuple[str, str, int, str]] = set()
    selector_inventory: list[dict[str, Any]] = []
    commands: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    role_keys = (
        ("timed", "timed"),
        ("correctness_replay", "replay"),
        ("support_trace_replay", "trace_replay"),
    )
    for item in records:
        variant = str(item["variant"])
        role_digests: dict[str, str] = {}
        for role, key in role_keys:
            value = item[key]
            block_bits = int(value["block_bits"])
            execution_inventory.add(
                (
                    variant,
                    role,
                    block_bits,
                    str(value["execution_policy_digest"]),
                )
            )
            observer_inventory.add(
                (
                    variant,
                    role,
                    block_bits,
                    str(value["observer_evidence_policy_digest"]),
                )
            )
            command_key = (
                variant,
                str(item["family"]),
                int(item["effective_seed"]),
                role,
            )
            commands[command_key] = {
                "variant": command_key[0],
                "family": command_key[1],
                "effective_seed": command_key[2],
                "role": command_key[3],
                "command": [
                    "sparseq-run",
                    "--backend",
                    variant,
                    "--role",
                    role,
                    "--output",
                    "{output}",
                ],
            }
            if variant == "auto":
                digest_function = (
                    summary_module._auto_plan_decision_path_digest
                    if "auto_plan_selector_telemetry" in value
                    else summary_module._selector_decision_path_digest
                )
                role_digests[role] = digest_function(
                    value,
                    context=f"fixture.{role}",
                )
        if variant == "auto":
            item["selector_decision_path_digest"] = role_digests["timed"]
            item["replay_selector_decision_path_digest"] = role_digests[
                "correctness_replay"
            ]
            item["trace_selector_decision_path_digest"] = role_digests[
                "support_trace_replay"
            ]
            selector_inventory.append(
                {
                    "task_id": str(item["task_id"]),
                    "pair_id": str(item["pair_id"]),
                    "family": str(item["family"]),
                    "effective_seed": int(item["effective_seed"]),
                    "timed_correctness_decision_path_digest":
                        role_digests["timed"],
                    "support_trace_decision_path_digest":
                        role_digests["support_trace_replay"],
                    "support_trace_selector_performance_claim_eligible":
                        False,
                }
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
        selector_inventory,
        key=lambda entry: entry["task_id"],
    )
    role_commands = [commands[key] for key in sorted(commands)]
    for field, values in (
        ("execution_policy_digest_inventory", execution_values),
        ("observer_evidence_policy_digest_inventory", observer_values),
        ("auto_selector_decision_path_inventory", selector_values),
        ("role_command_inventory", role_commands),
    ):
        manifest[field] = values
        manifest[f"{field}_sha256"] = summary_module._canonical_sha256(
            values
        )
    manifest["seeded_family_unique_circuit_semantic_digest_counts"] = {
        family: len(
            {
                str(item["timed"]["circuit_semantic_digest"])
                for item in records
                if item["family"] == family
            }
        )
        for family in summary_module.EXPECTED_FAMILIES
    }
    binding_envelope = {
        "campaign_policy_history":
            summary_module.CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest":
            summary_module._campaign_policy_digest(config),
        "execution_policy_digest_inventory": execution_values,
        "observer_evidence_policy_digest_inventory": observer_values,
        "role_command_inventory": role_commands,
    }
    manifest["campaign_execution_policy_binding_digest"] = (
        "sha256:" + summary_module._canonical_sha256(binding_envelope)
    )


def campaign(
    *,
    qualification: str = "claim_eligible",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    config = preregistered_config()
    schedule = summary_module._expected_schedule(config)
    records: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    first_seed = summary_module.EXPECTED_INSTANCE_SEEDS[0]
    for task in schedule:
        auto_elapsed = (
            72.0
            if (
                int(task["instance_seed"]) == first_seed
                and int(task["thermal_block"]) == 0
            )
            else 81.6
        )
        records.append(
            record(
                task=copy.deepcopy(task),
                auto_elapsed_ns=auto_elapsed,
                qualification=qualification,
            )
        )

    calibration_cases = sorted(
        {
            (str(task["cell_id"]), int(task["effective_seed"]))
            for task in schedule
        }
    )
    for family, effective_seed in calibration_cases:
        for trace_on in (False, True):
            mode = "trace-on" if trace_on else "trace-off"
            inventory.append(
                {
                    "variant": "auto",
                    "family": family,
                    "effective_seed": effective_seed,
                    "trace_mode": mode,
                    "path": (
                        f"/sealed/{family}-{effective_seed}-{mode}.json"
                    ),
                    "sha256": raw_sha(
                        f"artifact-{family}-{effective_seed}-{mode}"
                    ),
                    "calibration_digest": calibration(
                        family,
                        effective_seed,
                        trace_on,
                    ),
                }
            )

    by_pair: dict[str, list[dict[str, Any]]] = {}
    for item in records:
        by_pair.setdefault(str(item["pair_id"]), []).append(item)
    schedule_audit = summary_module._validate_paired_schedule(by_pair)
    raw_hash_fields = (
        "config_sha256",
        "platform_sha256",
        "runner_sha256",
        "runner_source_sha256",
        "records_sha256",
        "task_telemetry_join_sha256",
        "qualification_sha256",
        "clock_preflight_sha256",
        "provenance_sha256",
        "calibration_preparation_manifest_sha256",
        "calibration_preparation_manifest_portfolio_inventory_sha256",
        "calibration_preparation_manifest_artifact_inventory_sha256",
        "calibration_preparation_manifest_training_members_sha256",
        "calibration_preparation_manifest_periodic_attestations_sha256",
        "calibration_preparation_manifest_qualification_sha256",
        "raw_thermal_telemetry_inventory_sha256",
        "parsed_thermal_telemetry_inventory_sha256",
        "execution_policy_digest_inventory_sha256",
        "observer_evidence_policy_digest_inventory_sha256",
        "role_command_inventory_sha256",
        "auto_selector_decision_path_inventory_sha256",
    )
    manifest: dict[str, Any] = {
        "schema_version": 3,
        "experiment": "jetson-paper-a-confirmation",
        "source_git_head": TEST_SOURCE_GIT_HEAD,
        "records": len(records),
        "correctness_replay_records": len(records),
        "support_trace_replay_records": len(records),
        "qualification": qualification,
        "claim_eligible": qualification == "claim_eligible",
        "promotion_eligible": qualification == "claim_eligible",
        "promotion_reasons": [],
        "schedule_sha256": summary_module._schedule_sha256(schedule),
        "campaign_policy_history":
            summary_module.CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest":
            summary_module._campaign_policy_digest(config),
        "campaign_execution_policy_binding_digest":
            sha("campaign-execution-policy-binding"),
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
        "triad_schedule_balance":
            summary_module._manifest_schedule_balance(schedule_audit),
        "calibration_artifact_inventory": inventory,
        "calibration_artifact_inventory_sha256": hashlib.sha256(
            summary_module._canonical_bytes(inventory)
        ).hexdigest(),
    }
    manifest.update(
        {
            field: raw_sha(f"manifest-placeholder:{field}")
            for field in raw_hash_fields
        }
    )
    manifest["calibration_artifact_inventory_sha256"] = hashlib.sha256(
        summary_module._canonical_bytes(inventory)
    ).hexdigest()
    bind_manifest_record_seals(records, manifest, config)
    return records, manifest, config


def campaign_v2(
    *,
    qualification: str = "claim_eligible",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    config = preregistered_config_v2()
    schedule = summary_module._expected_schedule(config)
    records = [
        record_v2(
            task=copy.deepcopy(task),
            auto_inclusive_elapsed_ns=101.0,
            qualification=qualification,
        )
        for task in schedule
    ]
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for item in records:
        by_pair.setdefault(str(item["pair_id"]), []).append(item)
    schedule_audit = summary_module._validate_paired_schedule(by_pair)
    raw_hash_fields = (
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
        "auto_plan_selector_source_sha256",
    )
    manifest: dict[str, Any] = {
        "schema_version": 3,
        "experiment": "jetson-paper-a-confirmation",
        "source_git_head": TEST_SOURCE_GIT_HEAD,
        "records": len(records),
        "correctness_replay_records": len(records),
        "support_trace_replay_records": len(records),
        "qualification": qualification,
        "claim_eligible": qualification == "claim_eligible",
        "promotion_eligible": qualification == "claim_eligible",
        "promotion_reasons": [],
        "schedule_sha256": summary_module._schedule_sha256(schedule),
        "campaign_policy_history":
            summary_module.CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest":
            summary_module._campaign_policy_digest(config),
        "campaign_execution_policy_binding_digest":
            sha("campaign-execution-policy-binding-v2"),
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
        "triad_schedule_balance":
            summary_module._manifest_schedule_balance(schedule_audit),
        "calibration_artifact_inventory": [],
        "calibration_artifact_inventory_sha256":
            summary_module._canonical_sha256([]),
        "auto_plan_selector_policy":
            copy.deepcopy(summary_module.AUTO_PLAN_SELECTOR_POLICY),
        "auto_plan_selector_policy_digest":
            summary_module._auto_plan_selector_policy_digest(),
        "auto_plan_selector_source_path":
            summary_module.AUTO_PLAN_SELECTOR_SOURCE_PATH,
        "auto_plan_selector_source_sha256": raw_sha(
            "apps/sparseq_run.cpp"
        ),
    }
    manifest.update(
        {
            field: raw_sha(f"manifest-v2-placeholder:{field}")
            for field in raw_hash_fields
        }
    )
    manifest["calibration_artifact_inventory_sha256"] = (
        summary_module._canonical_sha256([])
    )
    manifest["auto_plan_selector_source_sha256"] = raw_sha(
        "apps/sparseq_run.cpp"
    )
    bind_manifest_record_seals(records, manifest, config)
    return records, manifest, config


def set_manifest_counts(
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    manifest["records"] = len(records)
    manifest["correctness_replay_records"] = len(records)
    manifest["support_trace_replay_records"] = len(records)


def calibration_selector_plans(
    records: list[dict[str, Any]],
) -> dict[
    tuple[str, int, str],
    tuple[tuple[str, ...], tuple[str, ...]],
]:
    plans: dict[
        tuple[str, int, str],
        tuple[tuple[str, ...], tuple[str, ...]],
    ] = {}
    for item in records:
        if item["variant"] != "auto":
            continue
        family = str(item["family"])
        effective_seed = int(item["effective_seed"])
        for trace_mode, role_key in (
            ("trace-off", "timed"),
            ("trace-on", "trace_replay"),
        ):
            telemetry = item[role_key]["portfolio_selector_telemetry"]
            decisions = telemetry["decisions"]
            plans[(family, effective_seed, trace_mode)] = (
                tuple(
                    str(decision["gate_semantic_digest"])
                    for decision in decisions
                ),
                tuple(
                    str(decision["cost_class_key"])
                    for decision in decisions
                ),
            )
    return plans


class AutoPolicyConfirmationSummaryTest(unittest.TestCase):
    def test_binds_all_execution_git_shas_to_full_source_head(self) -> None:
        records, manifest, config = campaign_v2()
        summary_module.summarize(records, manifest, config)

        for field in ("timed", "replay", "trace_replay"):
            with self.subTest(field=field):
                corrupted = copy.deepcopy(records)
                corrupted[0][field]["git_sha"] = "b" * 12
                with self.assertRaisesRegex(
                    ValueError,
                    "git_sha differs from source HEAD",
                ):
                    summary_module.summarize(
                        corrupted,
                        manifest,
                        config,
                    )

        stale_manifest = copy.deepcopy(manifest)
        stale_manifest["source_git_head"] = "b" * 40
        with self.assertRaisesRegex(
            ValueError,
            "git_sha differs from source HEAD",
        ):
            summary_module.summarize(
                records,
                stale_manifest,
                config,
            )

        malformed_manifest = copy.deepcopy(manifest)
        malformed_manifest["source_git_head"] = TEST_SOURCE_GIT_HEAD[:12]
        with self.assertRaisesRegex(
            ValueError,
            "source_git_head is missing or invalid",
        ):
            summary_module.summarize(
                records,
                malformed_manifest,
                config,
            )

    def test_resolves_frozen_repository_source_head(self) -> None:
        self.assertRegex(
            summary_module._repository_source_git_head(REPOSITORY_ROOT),
            r"^[0-9a-f]{40}$",
        )

    def test_rejects_numeric_coercions_nonfinite_and_negative_values(
        self,
    ) -> None:
        records, manifest, config = campaign()

        elapsed_mutations: tuple[tuple[str, object, str], ...] = (
            ("integer", 100, "finite float"),
            ("boolean", True, "finite float"),
            ("string", "100.0", "finite float"),
            ("nan", float("nan"), "finite float"),
            ("infinity", float("inf"), "finite float"),
            ("negative", -1.0, "must be >="),
            ("zero timed interval", 0.0, "must be positive"),
        )
        for name, value, message in elapsed_mutations:
            with self.subTest(field="elapsed_ns", mutation=name):
                corrupted = copy.deepcopy(records)
                corrupted[0]["timed"]["elapsed_ns"] = value
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        count_mutations: tuple[tuple[str, object], ...] = (
            ("float", 2.0),
            ("boolean", True),
            ("negative", -1),
        )
        for name, value in count_mutations:
            with self.subTest(field="gates_applied", mutation=name):
                corrupted = copy.deepcopy(records)
                corrupted[0]["timed"]["gates_applied"] = value
                with self.assertRaisesRegex(ValueError, "must be an integer"):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        false_zero_mutations: tuple[tuple[str, object], ...] = (
            ("float", 0.0),
            ("boolean", False),
            ("negative", -1),
        )
        for name, value in false_zero_mutations:
            with self.subTest(
                field="structural_false_zero_events",
                mutation=name,
            ):
                corrupted = copy.deepcopy(records)
                corrupted[0]["replay"][
                    "structural_false_zero_events"
                ] = value
                corrupted[0]["replay_evidence"][
                    "structural_false_zero_events"
                ] = value
                with self.assertRaisesRegex(ValueError, "must be an integer"):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        evidence_count = copy.deepcopy(records)
        evidence_count[0]["replay_evidence"][
            "exact_support_amplitudes"
        ] = 4.0
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            summary_module.summarize(
                evidence_count, manifest, config
            )

        auto_index = next(
            index
            for index, item in enumerate(records)
            if item["variant"] == "auto"
        )
        selector_mutations: tuple[
            tuple[str, str, object, str], ...
        ] = (
            (
                "matched_signature_gates",
                "counter float",
                2.0,
                "must be an integer",
            ),
            (
                "matched_signature_gates",
                "counter boolean",
                True,
                "must be an integer",
            ),
            (
                "matched_signature_gates",
                "counter negative",
                -1,
                "must be an integer",
            ),
            (
                "selector_elapsed_ns",
                "timing integer",
                2,
                "finite float",
            ),
            (
                "selector_elapsed_ns",
                "timing nan",
                float("nan"),
                "finite float",
            ),
            (
                "selector_elapsed_ns",
                "timing infinity",
                float("inf"),
                "finite float",
            ),
            (
                "selector_elapsed_ns",
                "timing negative",
                -1.0,
                "must be >=",
            ),
        )
        for field, name, value, message in selector_mutations:
            with self.subTest(field=field, mutation=name):
                corrupted = copy.deepcopy(records)
                corrupted[auto_index]["timed"][
                    "portfolio_selector_telemetry"
                ][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        decision_mutations: tuple[
            tuple[str, str, object, str], ...
        ] = (
            (
                "remaining_gates",
                "counter float",
                2.0,
                "must be an integer",
            ),
            (
                "remaining_gates",
                "counter negative",
                -1,
                "must be an integer",
            ),
            (
                "predicted_sparse_gate_ns",
                "timing integer",
                1,
                "finite float",
            ),
            (
                "predicted_sparse_gate_ns",
                "timing infinity",
                float("inf"),
                "finite float",
            ),
            (
                "predicted_sparse_gate_ns",
                "timing negative",
                -1.0,
                "must be >=",
            ),
            (
                "curve_matched",
                "boolean encoded as integer",
                1,
                "decision booleans",
            ),
        )
        for field, name, value, message in decision_mutations:
            with self.subTest(field=field, mutation=name):
                corrupted = copy.deepcopy(records)
                corrupted[auto_index]["timed"][
                    "portfolio_selector_telemetry"
                ]["decisions"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        overflowed = copy.deepcopy(records)
        first_pair_id = str(overflowed[0]["pair_id"])
        for item in overflowed:
            if item["pair_id"] != first_pair_id:
                continue
            item["timed"]["elapsed_ns"] = (
                1.0e308 if item["variant"] == "auto" else 5.0e-324
            )
        with self.assertRaisesRegex(ValueError, "overflowed derived"):
            summary_module.summarize(overflowed, manifest, config)

    def test_rejects_manifest_and_config_numeric_coercions(self) -> None:
        records, manifest, config = campaign()
        manifest_mutations: tuple[
            tuple[str, object, str], ...
        ] = (
            ("schema_version", 3.0, "must be an integer"),
            ("records", 300.0, "must be an integer"),
            (
                "correctness_replay_records",
                True,
                "must be an integer",
            ),
            (
                "support_trace_replay_records",
                -300,
                "must be an integer",
            ),
        )
        for field, value, message in manifest_mutations:
            with self.subTest(scope="manifest", field=field):
                corrupted = copy.deepcopy(manifest)
                corrupted[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        records, corrupted, config
                    )

        trace_policy = copy.deepcopy(manifest)
        trace_policy["timed_trace_policy"][
            "trace_orbit_activity"
        ] = 0
        with self.assertRaisesRegex(ValueError, "trace policies"):
            summary_module.summarize(records, trace_policy, config)

        balance = copy.deepcopy(manifest)
        balance["triad_schedule_balance"]["pair_count"] = 100.0
        with self.assertRaisesRegex(
            ValueError, "triad_schedule_balance differs"
        ):
            summary_module.summarize(records, balance, config)

        seeded_counts = copy.deepcopy(manifest)
        seeded_counts[
            "seeded_family_unique_circuit_semantic_digest_counts"
        ]["hybrid"] = 5.0
        with self.assertRaisesRegex(
            ValueError, "seeded-family independence counts differ"
        ):
            summary_module.summarize(records, seeded_counts, config)

        config_mutations: tuple[
            tuple[str, object, str], ...
        ] = (
            ("schema_version", 2.0, "preregistered confirmation schema"),
            ("block_bits", 10.0, "numerical/platform/trace"),
            ("campaign_seed", 20260729.0, "config axes differ"),
        )
        for field, value, message in config_mutations:
            with self.subTest(scope="config", field=field):
                corrupted = copy.deepcopy(config)
                corrupted[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        records, manifest, corrupted
                    )

        boolean_axis = copy.deepcopy(config)
        boolean_axis["system_replicates"] = [False]
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            summary_module.summarize(records, manifest, boolean_axis)

        numeric_family_boolean = copy.deepcopy(config)
        numeric_family_boolean["families"][0]["active_qubits"] = False
        with self.assertRaisesRegex(ValueError, "config families differ"):
            summary_module.summarize(
                records, manifest, numeric_family_boolean
            )

    def test_requires_exact_record_context_and_unique_triad_sets(
        self,
    ) -> None:
        records, manifest, config = campaign()

        with self.assertRaisesRegex(ValueError, "list of objects"):
            summary_module.summarize(
                tuple(records),  # type: ignore[arg-type]
                manifest,
                config,
            )

        duplicated_task = copy.deepcopy(records)
        duplicated_task[-1] = copy.deepcopy(duplicated_task[0])
        with self.assertRaisesRegex(
            ValueError, "exact config-bound schedule"
        ):
            summary_module.summarize(
                duplicated_task, manifest, config
            )

        coerced_context = copy.deepcopy(records)
        zero_replicate = next(
            item
            for item in coerced_context
            if item["system_replicate"] == 0
        )
        zero_replicate["system_replicate"] = False
        with self.assertRaisesRegex(
            ValueError, "exact config-bound schedule"
        ):
            summary_module.summarize(
                coerced_context, manifest, config
            )

        by_pair: dict[str, list[dict[str, Any]]] = {}
        for item in copy.deepcopy(records):
            by_pair.setdefault(str(item["pair_id"]), []).append(item)
        first_pair = next(iter(by_pair.values()))
        first_pair[2]["variant"] = first_pair[1]["variant"]
        with self.assertRaisesRegex(
            ValueError, "duplicate or invalid arm"
        ):
            summary_module._validate_paired_schedule(by_pair)

        incomplete_pair = copy.deepcopy(by_pair)
        incomplete_pair[next(iter(incomplete_pair))].pop()
        with self.assertRaisesRegex(
            ValueError, "exactly three members"
        ):
            summary_module._validate_paired_schedule(incomplete_pair)

    def test_strict_json_rejects_nonfinite_and_duplicate_keys(self) -> None:
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(token=token):
                with self.assertRaisesRegex(
                    ValueError, "non-finite JSON"
                ):
                    summary_module._strict_json_loads(
                        f'{{"value": {token}}}',
                        context="hostile input",
                    )
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            summary_module._strict_json_loads(
                '{"records": 300, "records": 299}',
                context="hostile input",
            )

    def test_rejects_detached_selector_fields_and_counters(self) -> None:
        records, _, _ = campaign()
        auto = next(
            item for item in records if item["variant"] == "auto"
        )
        execution_value = auto["timed"]
        hostile_mutations = (
            (
                "gate digest",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("gate_semantic_digest", "detached-gate"),
                "unmatched or invalid",
            ),
            (
                "reason",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("reason", "banana"),
                "sparse decision prefix",
            ),
            (
                "building reason",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("reason", "building_dense_win_streak"),
                "reason/model flags",
            ),
            (
                "nonamortized oracle",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][1].__setitem__(
                    "offline_oracle_prefers_vendor", True
                ),
                "reason/model flags",
            ),
            (
                "predicted flag",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("predicted_dense_win", "true"),
                "decision booleans",
            ),
            (
                "predicted counter",
                lambda value: value[
                    "portfolio_selector_telemetry"
                ].__setitem__("predicted_dense_win_gates", 999),
                "sparse-prefix/conversion path",
            ),
        )
        for name, mutate, message in hostile_mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(execution_value)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    summary_module._selector_decision_path_digest(
                        corrupted,
                        context=f"hostile.{name}",
                    )

        fabricated_no_conversion = copy.deepcopy(execution_value)
        fabricated_no_conversion.update(
            {
                "conversion_elapsed_ns": 9.0,
                "conversion_host_staging_bytes": 11,
                "conversion_transfer_bytes": 13,
            }
        )
        with self.assertRaisesRegex(ValueError, "conversion accounting"):
            summary_module._auto_telemetry(
                fabricated_no_conversion,
                context="hostile.no_conversion_accounting",
            )

        fabricated_conversion = copy.deepcopy(execution_value)
        fabricated_conversion.update(
            {
                "auto_using_dense_backend": True,
                "conversion_attempts": 1,
                "representation_conversions": 1,
                "conversion_elapsed_ns": 0.0,
                "conversion_host_staging_bytes": 0,
                "conversion_transfer_bytes": 0,
                "portfolio_selector_telemetry": selector_telemetry(
                    gate_semantic_digests=[
                        str(trace["gate_semantic_digest"])
                        for trace in fabricated_conversion["gate_traces"]
                    ],
                    converted=True,
                ),
            }
        )
        with self.assertRaisesRegex(ValueError, "conversion accounting"):
            summary_module._auto_telemetry(
                fabricated_conversion,
                context="hostile.converted_accounting",
            )

    def test_artifact_backed_summary_binds_selector_cost_classes(
        self,
    ) -> None:
        records, manifest, config = campaign()
        plans = calibration_selector_plans(records)
        auto = next(
            item for item in records if item["variant"] == "auto"
        )
        for role_key in ("timed", "replay", "trace_replay"):
            auto[role_key]["portfolio_selector_telemetry"]["decisions"][
                0
            ]["cost_class_key"] = "arbitrary-class"
        bind_manifest_record_seals(records, manifest, config)
        with self.assertRaisesRegex(ValueError, "unmatched or invalid"):
            summary_module.summarize(
                records,
                manifest,
                config,
                artifact_backed=True,
                calibration_selector_plans=plans,
            )

    def test_artifact_backed_summary_binds_selector_gate_semantics(
        self,
    ) -> None:
        records, manifest, config = campaign()
        plans = calibration_selector_plans(records)
        auto = next(
            item for item in records if item["variant"] == "auto"
        )
        for role_key in ("timed", "replay", "trace_replay"):
            auto[role_key]["gate_traces"][0][
                "gate_semantic_digest"
            ] = "detached-gate"
            auto[role_key]["portfolio_selector_telemetry"]["decisions"][
                0
            ]["gate_semantic_digest"] = "detached-gate"
        bind_manifest_record_seals(records, manifest, config)
        with self.assertRaisesRegex(ValueError, "unmatched or invalid"):
            summary_module.summarize(
                records,
                manifest,
                config,
                artifact_backed=True,
                calibration_selector_plans=plans,
            )

    def test_v2_reports_inclusive_accuracy_runtime_throughput_and_axes(
        self,
    ) -> None:
        records, manifest, config = campaign_v2()
        result = summary_module.summarize(
            records,
            manifest,
            config,
            artifact_backed=True,
        )
        self.assertEqual(result["schema_name"], summary_module.SUMMARY_SCHEMA_NAME_V2)
        self.assertEqual(
            result["measurement_schema"]["name"],
            summary_module.MEASUREMENT_SCHEMA_NAME_V2,
        )
        self.assertEqual(
            result["measurement_schema"]["timing_source_field"],
            "timed.elapsed_ns_including_transformation_preprocessing",
        )
        self.assertEqual(
            result["campaign_design"],
            {
                "profile": summary_module.AUTO_POLICY_PROFILE_V2,
                "families": list(summary_module.EXPECTED_FAMILIES),
                "instance_seeds": config["instance_seeds"],
                "layout_seeds": [31],
                "system_replicates": [0],
                "measurement_batches": [0, 1, 2, 3, 4],
                "measurement_batch_count": 5,
                "pair_count": 100,
                "record_count": 300,
            },
        )
        self.assertEqual(
            result["overall"]["absolute_runtime_ns"]["auto"]["median"],
            101.0,
        )
        self.assertAlmostEqual(
            result["headline_metrics"]["runtime_ms"]["automatic"],
            101.0 / 1.0e6,
        )
        self.assertAlmostEqual(
            result["headline_metrics"][
                "throughput_million_gates_per_second"
            ]["automatic"],
            (2.0e9 / 101.0) / 1.0e6,
        )
        self.assertTrue(result["headline_metrics"]["accuracy"]["pass"])
        self.assertTrue(
            result["headline_metrics"]["eligibility"][
                "promotion_eligible"
            ]
        )
        self.assertEqual(
            result["selector_contract"],
            {
                "policy": summary_module.AUTO_PLAN_CONTROLLER_KIND,
                "calibration_required": False,
                "calibration_artifact_inventory_count": 0,
                "calibration_artifact_inventory_sha256":
                    summary_module._canonical_sha256([]),
                "runtime_gate_selector_evaluations": 0,
            },
        )
        selector = result["overall"]["auto_telemetry"]["selector"]
        self.assertEqual(
            selector["selected_backend_counts"],
            {"block_sparse_cuda": 50, "dense_cuquantum": 50},
        )
        self.assertEqual(
            selector["selected_wire_layout_counts"],
            {"identity": 50, "planned": 50},
        )
        self.assertEqual(selector["runtime_gate_selector_evaluations"], 0)
        self.assertEqual(
            result["overall"]["auto_telemetry"][
                "representation_conversions"
            ],
            0,
        )
        self.assertTrue(result["promotion_eligible"])

    def test_v2_rejects_unregistered_decisions_and_detached_timing(
        self,
    ) -> None:
        records, manifest, config = campaign_v2()
        auto_index = next(
            index
            for index, item in enumerate(records)
            if item["variant"] == "auto"
            and item["family"] in {"reversible", "hybrid"}
        )
        mutations = (
            (
                "wrong backend",
                lambda execution: execution[
                    "auto_plan_selector_telemetry"
                ].__setitem__("selected_backend", "dense_cuquantum"),
                "strict-majority rule",
            ),
            (
                "runtime selector",
                lambda execution: execution[
                    "auto_plan_selector_telemetry"
                ].__setitem__("runtime_gate_selector_evaluations", 1),
                "strict-majority rule",
            ),
            (
                "conversion",
                lambda execution: execution.__setitem__(
                    "representation_conversions", 1
                ),
                "performed a conversion",
            ),
            (
                "detached schedule digest",
                lambda execution: execution[
                    "auto_plan_selector_telemetry"
                ].__setitem__(
                    "scheduled_logical_circuit_semantic_digest",
                    sha("detached-schedule"),
                ),
                "strict-majority rule",
            ),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(records)
                mutate(corrupted[auto_index]["timed"])
                with self.assertRaisesRegex(ValueError, message):
                    summary_module.summarize(
                        corrupted, manifest, config
                    )

        detached_runtime = copy.deepcopy(records)
        execution_value = detached_runtime[auto_index]["timed"]
        execution_value[
            "elapsed_ns_including_transformation_preprocessing"
        ] += 1.0
        with self.assertRaisesRegex(ValueError, "elapsed plus transformation"):
            summary_module.summarize(
                detached_runtime, manifest, config
            )

        missing_inclusive = copy.deepcopy(records)
        del missing_inclusive[auto_index]["timed"][
            "elapsed_ns_including_transformation_preprocessing"
        ]
        with self.assertRaisesRegex(ValueError, "must be a finite float"):
            summary_module.summarize(
                missing_inclusive, manifest, config
            )

        leaked_preparation = copy.deepcopy(manifest)
        leaked_preparation[
            "calibration_preparation_manifest_sha256"
        ] = raw_sha("forbidden")
        with self.assertRaisesRegex(ValueError, "calibration-preparation"):
            summary_module.summarize(
                records, leaked_preparation, config
            )

    def test_reports_unclamped_measured_regret_runtime_and_bootstrap(self) -> None:
        records, manifest, config = campaign()
        result = summary_module.summarize(
            records,
            manifest,
            config,
            artifact_backed=True,
            calibration_selector_plans=calibration_selector_plans(records),
        )

        self.assertEqual(
            result["schema_name"],
            (
                "jetson_auto_policy_confirmation_"
                "actual_measured_oracle_timed_elapsed_ns_v1"
            ),
        )
        self.assertEqual(
            result["measurement_schema"]["timing_source_field"],
            "timed.elapsed_ns",
        )
        self.assertFalse(
            result["measurement_schema"]["regret"]["clamped"]
        )
        first = next(
            sample
            for sample in result["samples"]
            if sample["family"] == "hybrid"
            and sample["instance_seed"] == 3079
            and sample["thermal_block"] == 0
        )
        self.assertEqual(
            first["actual_measured_oracle"]["variant"],
            "certificate",
        )
        self.assertEqual(
            first["actual_measured_oracle"]["timed_elapsed_ns"],
            80.0,
        )
        self.assertAlmostEqual(first["signed_regret"], -0.1)
        self.assertAlmostEqual(result["overall"]["median_regret"], 0.02)
        self.assertAlmostEqual(result["overall"]["p95_regret"], 0.02)
        self.assertTrue(result["performance_gate_pass"])
        self.assertTrue(result["promotion_eligible"])
        self.assertEqual(
            result["overall"]["absolute_runtime_ns"]["auto"]["median"],
            81.6,
        )
        self.assertEqual(
            result["overall"]["throughput_gates_per_second"][
                "certificate"
            ]["median"],
            25_000_000.0,
        )
        bootstrap = result["overall"][
            "crossed_instance_measurement_batch_bootstrap_95ci"
        ]
        self.assertEqual(
            bootstrap["resample_axes"],
            ["instance_seed", "thermal_block"],
        )
        self.assertEqual(bootstrap["draws"], 10_000)
        schedule = result["paired_schedule"]
        self.assertTrue(schedule["contiguous_within_thermal_block"])
        self.assertTrue(schedule["balanced_within_one"])
        self.assertLessEqual(
            schedule["maximum_minus_minimum_count"],
            1,
        )
        self.assertEqual(len(schedule["permutation_counts"]), 6)

    def test_manifest_eligibility_caps_promotion_but_not_performance_gate(
        self,
    ) -> None:
        records, manifest, config = campaign(
            qualification="exploratory_only"
        )
        result = summary_module.summarize(records, manifest, config)
        self.assertTrue(result["performance_gate_pass"])
        self.assertFalse(result["manifest_claim_eligible"])
        self.assertFalse(result["promotion_eligible"])

    def test_aggregates_conversion_paths_bytes_and_labeled_declines(
        self,
    ) -> None:
        records, manifest, config = campaign()
        for item in records:
            if item["variant"] != "auto":
                continue
            item["timed"]["elapsed_ns"] = 90.0
            for key in ("timed", "replay", "trace_replay"):
                item[key].update(
                    {
                        "auto_using_dense_backend": True,
                        "conversion_attempts": 1,
                        "conversion_failures": 0,
                        "representation_conversions": 1,
                        "conversion_elapsed_ns": 7.0,
                        "conversion_host_staging_bytes": 4096,
                        "conversion_transfer_bytes": 13,
                        "portfolio_selector_telemetry":
                            selector_telemetry(
                                gate_semantic_digests=[
                                    str(trace["gate_semantic_digest"])
                                    for trace in item[key]["gate_traces"]
                                ],
                                converted=True,
                            ),
                    }
                )
        bind_manifest_record_seals(records, manifest, config)
        result = summary_module.summarize(records, manifest, config)
        telemetry = result["overall"]["auto_telemetry"]
        self.assertEqual(telemetry["conversion_attempts"], 100)
        self.assertEqual(telemetry["successful_conversions"], 100)
        self.assertEqual(telemetry["converted_run_count"], 100)
        self.assertEqual(telemetry["conversion_total_bytes"], 410_900)
        self.assertEqual(telemetry["representation_conversions"], 100)
        self.assertEqual(
            telemetry["controller_kind_counts"],
            {"multi_signature_remaining_horizon_portfolio": 100},
        )
        self.assertEqual(
            telemetry["measured_whole_run_wrong_attempt_proxy_count"],
            100,
        )
        self.assertEqual(
            telemetry["selector"]["online_choice_counts"],
            {"dense_cuquantum": 200},
        )
        self.assertEqual(
            telemetry["selector"]["decision_reason_counts"],
            {"converted": 100, "dense_resident": 100},
        )
        self.assertEqual(
            telemetry["selector"]["conversion_declined_decisions"],
            0,
        )
        self.assertFalse(result["performance_gate_pass"])

    def test_rejects_incomplete_or_context_mismatched_triads(self) -> None:
        records, manifest, config = campaign()
        missing = copy.deepcopy(records)
        missing.pop()
        missing_manifest = copy.deepcopy(manifest)
        set_manifest_counts(missing_manifest, missing)
        with self.assertRaisesRegex(ValueError, "exactly 300 records"):
            summary_module.summarize(missing, missing_manifest, config)

        mismatched = copy.deepcopy(records)
        mismatched[2]["layout_seed"] = 99
        with self.assertRaisesRegex(ValueError, "exact config-bound schedule"):
            summary_module.summarize(mismatched, manifest, config)

    def test_rejects_semantic_gate_and_support_mismatches(self) -> None:
        records, manifest, config = campaign()
        circuit = copy.deepcopy(records)
        for item in circuit:
            if (
                item["family"] == "reversible"
                and item["instance_seed"] == 3079
            ):
                item["timed"]["circuit_semantic_digest"] = sha("other")
        with self.assertRaisesRegex(ValueError, "circuit semantic digests"):
            summary_module.summarize(circuit, manifest, config)

        gates = copy.deepcopy(records)
        gates[2]["trace_replay"]["gates_applied"] = 1
        gates[2]["trace_replay"]["gate_traces"].pop()
        with self.assertRaisesRegex(ValueError, "gate counts differ"):
            summary_module.summarize(gates, manifest, config)

        support = copy.deepcopy(records)
        changed = sha("different-support")
        support[2]["replay"]["exact_support_digest"] = changed
        support[2]["replay_evidence"]["exact_support_digest"] = changed
        with self.assertRaisesRegex(ValueError, "support digests differ"):
            summary_module.summarize(support, manifest, config)

    def test_rejects_failed_accuracy_and_unbound_role_calibration(self) -> None:
        records, manifest, config = campaign()
        inaccurate = copy.deepcopy(records)
        inaccurate[2]["replay"]["relative_l2"] = 2.0e-5
        inaccurate[2]["replay_evidence"]["relative_l2"] = 2.0e-5
        with self.assertRaisesRegex(ValueError, "relative-L2"):
            summary_module.summarize(inaccurate, manifest, config)

        unbound = copy.deepcopy(records)
        unbound_auto = next(
            item for item in unbound if item["variant"] == "auto"
        )
        unbound_auto["timed"]["calibration_digest"] = (
            "fnv1a64:ffffffffffffffff"
        )
        with self.assertRaisesRegex(ValueError, "calibration"):
            summary_module.summarize(unbound, manifest, config)

        same_role = copy.deepcopy(records)
        same_role_auto = next(
            item for item in same_role if item["variant"] == "auto"
        )
        same_role_auto["trace_replay"]["calibration_digest"] = (
            same_role_auto["timed"]["calibration_digest"]
        )
        with self.assertRaisesRegex(ValueError, "distinct calibration"):
            summary_module.summarize(same_role, manifest, config)

        stale_schema = copy.deepcopy(manifest)
        del stale_schema["calibration_artifact_inventory"][0][
            "trace_mode"
        ]
        stale_schema["calibration_artifact_inventory_sha256"] = (
            hashlib.sha256(
                summary_module._canonical_bytes(
                    stale_schema["calibration_artifact_inventory"]
                )
            ).hexdigest()
        )
        with self.assertRaisesRegex(ValueError, "trace-aware inventory"):
            summary_module.summarize(records, stale_schema, config)

    def test_rejects_arbitrary_or_one_family_campaign(self) -> None:
        records, manifest, config = campaign()
        one_family = [
            item for item in records if item["family"] == "hybrid"
        ]
        one_family_manifest = copy.deepcopy(manifest)
        set_manifest_counts(one_family_manifest, one_family)
        with self.assertRaisesRegex(ValueError, "exactly 300 records"):
            summary_module.summarize(
                one_family,
                one_family_manifest,
                config,
            )

        arbitrary = copy.deepcopy(records)
        for item in arbitrary:
            if item["family"] == "hybrid":
                item["family"] = "arbitrary"
                item["cell_id"] = "arbitrary"
        with self.assertRaisesRegex(ValueError, "exact config-bound schedule"):
            summary_module.summarize(arbitrary, manifest, config)

    def test_each_family_must_pass_even_when_pooled_p95_passes(self) -> None:
        records, manifest, config = campaign()
        for item in records:
            if (
                item["variant"] == "auto"
                and item["family"] == "qft"
                and item["instance_seed"] == 3079
                and item["thermal_block"] in {1, 2}
            ):
                item["timed"]["elapsed_ns"] = 96.0
        result = summary_module.summarize(records, manifest, config)
        self.assertTrue(
            result["performance_gate"]["overall_threshold_pass"]
        )
        self.assertFalse(
            result["performance_gate"]["all_family_thresholds_pass"]
        )
        self.assertEqual(
            result["performance_gate"]["failed_families"],
            ["qft"],
        )
        families = {
            item["family"]: item for item in result["families"]
        }
        self.assertEqual(
            set(families),
            {"reversible", "hybrid", "qft", "adverse"},
        )
        self.assertTrue(families["hybrid"]["performance_threshold_pass"])
        self.assertFalse(families["qft"]["performance_threshold_pass"])
        self.assertFalse(result["performance_gate_pass"])
        self.assertFalse(result["promotion_eligible"])

    def test_rejects_unsealed_noncontiguous_or_imbalanced_schedule(
        self,
    ) -> None:
        records, manifest, config = campaign()
        fabricated_hash = copy.deepcopy(manifest)
        fabricated_hash["schedule_sha256"] = raw_sha(
            "syntactically-valid-but-fabricated-schedule"
        )
        with self.assertRaisesRegex(ValueError, "reconstructed schedule"):
            summary_module.summarize(records, fabricated_hash, config)

        stale_balance = copy.deepcopy(manifest)
        stale_balance["triad_schedule_balance"]["pair_count"] -= 1
        with self.assertRaisesRegex(
            ValueError, "triad_schedule_balance differs"
        ):
            summary_module.summarize(records, stale_balance, config)

        noncontiguous = copy.deepcopy(records)
        hybrid_auto = [
            item
            for item in noncontiguous
            if item["family"] == "hybrid"
            and item["variant"] == "auto"
            and item["thermal_block"] == 0
        ]
        first_auto, second_auto = hybrid_auto[:2]
        (
            first_auto["thermal_block_randomized_order"],
            second_auto["thermal_block_randomized_order"],
        ) = (
            second_auto["thermal_block_randomized_order"],
            first_auto["thermal_block_randomized_order"],
        )
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            noncontiguous_pairs: dict[str, list[dict[str, Any]]] = {}
            for item in noncontiguous:
                noncontiguous_pairs.setdefault(
                    str(item["pair_id"]), []
                ).append(item)
            summary_module._validate_paired_schedule(noncontiguous_pairs)

        imbalanced = copy.deepcopy(records)
        by_pair: dict[str, list[dict[str, Any]]] = {}
        for item in imbalanced:
            by_pair.setdefault(str(item["pair_id"]), []).append(item)
        for members in by_pair.values():
            start_block = min(
                int(item["thermal_block_randomized_order"])
                for item in members
            )
            start_global = min(
                int(item["global_randomized_order"])
                for item in members
            )
            by_variant = {
                str(item["variant"]): item for item in members
            }
            for offset, variant in enumerate(
                ("dense", "certificate", "auto")
            ):
                by_variant[variant]["pair_variant_permutation"] = [
                    "dense",
                    "certificate",
                    "auto",
                ]
                by_variant[variant]["pair_variant_position"] = offset
                by_variant[variant][
                    "thermal_block_randomized_order"
                ] = start_block + offset
                by_variant[variant][
                    "global_randomized_order"
                ] = start_global + offset
        with self.assertRaisesRegex(ValueError, "imbalanced"):
            summary_module._validate_paired_schedule(by_pair)

    def test_rejects_missing_auto_selector_conversion_or_controller_telemetry(
        self,
    ) -> None:
        records, manifest, config = campaign()
        for missing_field in (
            "portfolio_selector_telemetry",
            "conversion_attempts",
            "auto_controller_kind",
        ):
            corrupted = copy.deepcopy(records)
            first_auto = next(
                item for item in corrupted if item["variant"] == "auto"
            )
            del first_auto["timed"][missing_field]
            with self.subTest(missing_field=missing_field):
                with self.assertRaisesRegex(
                    ValueError,
                    "missing mandatory fields",
                ):
                    summary_module.summarize(
                        corrupted,
                        manifest,
                        config,
                    )

    def test_rejects_empty_selector_decision_paths(self) -> None:
        records, manifest, config = campaign()
        corrupted = copy.deepcopy(records)
        for item in corrupted:
            if item["variant"] != "auto":
                continue
            for key in ("timed", "replay", "trace_replay"):
                selector = item[key]["portfolio_selector_telemetry"]
                selector.update(
                    {
                        "sparse_decision_gates": 0,
                        "matched_signature_gates": 0,
                        "predicted_dense_win_gates": 0,
                        "break_even_evaluations": 0,
                        "amortized_conversion_decisions": 0,
                        "nonamortized_conversion_decisions": 0,
                        "decisions": [],
                    }
                )
        with self.assertRaisesRegex(
            ValueError, "sealed calibration domain"
        ):
            summary_module.summarize(corrupted, manifest, config)

    def test_cli_requires_records_sha_binding(self) -> None:
        records, manifest, _ = campaign()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records_path = root / "records.json"
            manifest_path = root / "manifest.json"
            output_path = root / "summary.json"
            records_path.write_text(
                json.dumps(records, sort_keys=True),
                encoding="utf-8",
            )
            manifest["records_sha256"] = "0" * 64
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True),
                encoding="utf-8",
            )
            rejected = subprocess.run(
                [
                    sys.executable,
                    str(
                        SCRIPTS
                        / "summarize_auto_policy_confirmation.py"
                    ),
                    "--records",
                    str(records_path),
                    "--manifest",
                    str(manifest_path),
                    "--config",
                    str(CONFIG_PATH),
                    "--runner",
                    "/bin/true",
                    "--output",
                    str(output_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("does not bind records", rejected.stderr)


if __name__ == "__main__":
    unittest.main()
