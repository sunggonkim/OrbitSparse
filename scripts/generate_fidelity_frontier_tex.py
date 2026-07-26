#!/usr/bin/env python3
"""Generate LaTeX macros from a validated fidelity-frontier summary."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import summarize_fidelity_frontier as summarizer


WORKLOAD_MACROS = {
    "heavy_tail_monomial": "FidelitySmokeHeavyTail",
    "affine_reversible": "FidelitySmokeAffine",
    "fixed_hamming": "FidelitySmokeFixedHamming",
    "qaoa_ring": "FidelitySmokeQaoa",
    "qft": "FidelitySmokeQft",
    "random": "FidelitySmokeRandom",
}
WORKLOAD_SUFFIXES = {
    workload: macro.removeprefix("FidelitySmoke")
    for workload, macro in WORKLOAD_MACROS.items()
}
WORKLOAD_DISPLAY = {
    "heavy_tail_monomial": "Heavy-tail",
    "affine_reversible": "Affine rev.",
    "fixed_hamming": "Fixed-Ham.",
    "qaoa_ring": "QAOA ring",
    "qft": "QFT",
    "random": "Random",
}

EXPECTED_VARIANTS = {
    "vendor_dense",
    "exact_sparse",
    "f9999_sparse",
    "f99_sparse",
    "f95_sparse",
    "f90_sparse",
}
BUDGETED_VARIANTS = {
    "f9999_sparse",
    "f99_sparse",
    "f95_sparse",
    "f90_sparse",
}
EXPECTED_TIMED_RECORDS = 72
EXPECTED_CORRECTNESS_RECORDS = 36
EXPECTED_PAIRED_CELLS = 12
EXPECTED_RAW_SCOPES = {
    summarizer.runner.RAW_INVENTORY_SCOPE_LEGACY,
    summarizer.runner.RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST,
}
# The paper currently cites the last pre-policy-digest campaign.  Preserve
# that immutable schema-v1 artifact as an explicitly pinned legacy reader
# instead of retroactively rewriting its raw bytes to look like a schema-v2
# run.  New campaigns must take the policy-sealed branch below.
LEGACY_SUMMARY_CANONICAL_SHA256 = (
    "2cf48ac8d8e259ea225a5e61e730fe8dd6fb607df1829c28f5fc6dc4d58ad7a9"
)
LEGACY_RAW_AGGREGATE_SHA256 = (
    "591f8f42ac8a20eeea6c422eb6e982fddf8ceda7bb055b03128bccaea4c876e7"
)
STRICT_V4_RECORD_TYPE = "sparseq_fidelity_frontier_summary_v4"
STRICT_V4_SUMMARY_POLICY = (
    "sparseq-fidelity-frontier-summary-v4-charged-time"
)
STRICT_V4_REPETITION_SCOPE = "per_seed_thermal_block"
STRICT_V4_SMOKE_AXES = {
    "instance_seeds": 1,
    "thermal_blocks": 1,
    "warmup_iterations": 1,
    "measured_repetitions": 1,
}
STRICT_V4_PRODUCTION_AXES = {
    "instance_seeds": 5,
    "thermal_blocks": 5,
    "warmup_iterations": 10,
    "measured_repetitions": 100,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} is invalid",
    )
    return float(value)


def command(name: str, value: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def load_object(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{label} root must be an object")
    return value


def _strict_v4(summary: dict[str, Any]) -> bool:
    return (
        summary.get("schema_version") == 4
        or summary.get("record_type") == STRICT_V4_RECORD_TYPE
    )


def _require_legacy_v1(summary: dict[str, Any]) -> None:
    require(
        summary.get("schema_version") == 1,
        "only immutable schema-v1 legacy or sealed schema-v4 summaries "
        "are supported",
    )


def _strict_v4_workloads(
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    workloads = summary.get("effective_workloads")
    require(
        isinstance(workloads, list) and workloads,
        "schema-v4 effective workloads are missing",
    )
    identifiers: list[str] = []
    checked: list[dict[str, Any]] = []
    for workload in workloads:
        require(
            isinstance(workload, dict),
            "schema-v4 effective workload is invalid",
        )
        identifier = workload.get("id")
        require(
            isinstance(identifier, str)
            and identifier in WORKLOAD_MACROS
            and identifier not in identifiers,
            "schema-v4 workload identity is unsupported or duplicated",
        )
        for field in ("qubits", "depth", "active_qubits", "epochs"):
            value = workload.get(field)
            require(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0,
                f"{identifier}: effective workload {field} is invalid",
            )
        require(
            0 <= int(workload["active_qubits"]) <= int(workload["qubits"]),
            f"{identifier}: active-qubit geometry is invalid",
        )
        identifiers.append(identifier)
        checked.append(workload)
    return checked


def _strict_v4_suite(
    workloads: list[dict[str, Any]], *, production: bool
) -> str:
    by_id = {str(workload["id"]): workload for workload in workloads}
    if set(by_id) == {"heavy_tail_monomial"}:
        expected = (
            {
                "qubits": 22,
                "depth": 192,
                "active_qubits": 14,
                "epochs": 0,
            }
            if production
            else {
                "qubits": 8,
                "depth": 16,
                "active_qubits": 8,
                "epochs": 0,
            }
        )
        require(
            all(
                by_id["heavy_tail_monomial"].get(key) == value
                for key, value in expected.items()
            ),
            "schema-v4 heavy-tail workload geometry differs",
        )
        return "heavy_tail"
    if set(by_id) == {"fixed_hamming", "qaoa_ring", "qft"}:
        expected = (
            {
                "fixed_hamming": {
                    "qubits": 18,
                    "depth": 128,
                    "active_qubits": 0,
                    "epochs": 0,
                },
                "qaoa_ring": {
                    "qubits": 18,
                    "depth": 2,
                    "active_qubits": 0,
                    "epochs": 0,
                },
                "qft": {
                    "qubits": 18,
                    "depth": 0,
                    "active_qubits": 0,
                    "epochs": 0,
                },
            }
            if production
            else {
                "fixed_hamming": {
                    "qubits": 10,
                    "depth": 16,
                    "active_qubits": 0,
                    "epochs": 0,
                },
                "qaoa_ring": {
                    "qubits": 10,
                    "depth": 1,
                    "active_qubits": 0,
                    "epochs": 0,
                },
                "qft": {
                    "qubits": 10,
                    "depth": 0,
                    "active_qubits": 0,
                    "epochs": 0,
                },
            }
        )
        require(
            all(
                all(by_id[identifier].get(key) == value
                    for key, value in geometry.items())
                for identifier, geometry in expected.items()
            ),
            "schema-v4 natural workload geometry differs",
        )
        return "natural"
    raise ValueError("schema-v4 workload suite is not a sealed C9 suite")


def _strict_v4_axes(summary: dict[str, Any]) -> dict[str, Any]:
    axes: dict[str, Any] = {}
    for field in ("instance_seeds", "thermal_blocks"):
        values = summary.get(field)
        require(
            isinstance(values, list)
            and values
            and all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in values
            )
            and len(values) == len(set(values)),
            f"schema-v4 {field} is invalid",
        )
        axes[field] = values
    for field in ("warmup_iterations", "measured_repetitions"):
        value = summary.get(field)
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 1,
            f"schema-v4 {field} is invalid",
        )
        axes[field] = value
    require(
        summary.get("repetition_scope") == STRICT_V4_REPETITION_SCOPE,
        "schema-v4 repetition scope differs",
    )
    return axes


def _strict_v4_group_index(
    summary: dict[str, Any],
    workloads: list[dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    groups = summary.get("groups")
    require(isinstance(groups, list), "schema-v4 groups are missing")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for group in groups:
        require(isinstance(group, dict), "schema-v4 group is invalid")
        key = (str(group.get("workload")), str(group.get("variant")))
        require(key not in indexed, "schema-v4 group is duplicated")
        indexed[key] = group
    expected = {
        (str(workload["id"]), variant)
        for workload in workloads
        for variant in EXPECTED_VARIANTS
    }
    require(
        set(indexed) == expected,
        "schema-v4 workload/variant crossing differs",
    )
    return indexed


def _strict_v4_promotion_state(
    summary: dict[str, Any],
) -> tuple[bool, bool]:
    production = summary.get("production")
    eligible = summary.get("paper_promotion_eligible")
    require(
        type(production) is bool and type(eligible) is bool,
        "schema-v4 production or promotion state is invalid",
    )
    hardware = summary.get("hardware_qualification")
    source = summary.get("source_cleanliness")
    promotion = summary.get("promotion_decision")
    require(
        isinstance(hardware, dict)
        and isinstance(source, dict)
        and isinstance(promotion, dict)
        and promotion.get("paper_promotion_eligible") is eligible
        and summary.get("promotion_reasons") == promotion.get("reasons"),
        "schema-v4 qualification/source/promotion binding differs",
    )
    reasons = promotion.get("reasons")
    checks = promotion.get("checks")
    require(
        isinstance(reasons, list)
        and all(isinstance(value, str) for value in reasons)
        and isinstance(checks, dict)
        and all(type(value) is bool for value in checks.values()),
        "schema-v4 promotion evidence is invalid",
    )
    if eligible:
        require(
            production
            and hardware.get("status") == "PASS"
            and hardware.get("qualification") == "claim_qualified"
            and source.get("status") == "PASS"
            and source.get("clean") is True
            and not reasons
            and checks
            and all(checks.values()),
            "paper-promoted schema-v4 evidence is not fully qualified",
        )
    else:
        require(
            reasons,
            "non-promoted schema-v4 evidence lacks explicit hold reasons",
        )
    if not production:
        require(
            eligible is False and "production_mode" in reasons,
            "schema-v4 smoke was relabeled paper-promotion eligible",
        )
    return production, eligible


def _validate_strict_v4_summary(
    summary: dict[str, Any],
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    str,
]:
    require(
        summary.get("schema_version") == 4
        and summary.get("record_type") == STRICT_V4_RECORD_TYPE
        and summary.get("summary_policy") == STRICT_V4_SUMMARY_POLICY
        and summary.get("experiment") == "jetson-fidelity-frontier"
        and summary.get("status") == "PASS",
        "fidelity summary is not a validated passing schema-v4 result",
    )
    timing_authority = summary.get("timing_charge_authority")
    require(
        isinstance(timing_authority, dict)
        and timing_authority.get("primary_time_field")
        == summarizer.runner.PRIMARY_CHARGED_TIME_FIELD
        and timing_authority.get("execution_time_field")
        == summarizer.runner.EXECUTION_TIME_FIELD
        and timing_authority.get("preprocessing_time_field")
        == summarizer.runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD
        and timing_authority.get(
            "speedup_uses_primary_charged_time"
        )
        is True
        and timing_authority.get(
            "preprocessing_is_never_amortized_or_excluded"
        )
        is True
        and timing_authority.get("primary_charged_time_boundary")
        == summarizer.runner.PRIMARY_CHARGED_TIME_BOUNDARY
        and timing_authority.get("primary_charged_time_excludes")
        == list(summarizer.runner.PRIMARY_CHARGED_TIME_EXCLUSIONS)
        and timing_authority.get("timed_execution_scope")
        == summarizer.runner.TIMED_EXECUTION_TIMING_SCOPE
        and timing_authority.get("correctness_execution_scope")
        == summarizer.runner.CORRECTNESS_EXECUTION_TIMING_SCOPE
        and timing_authority.get("backend_timed_region_scope")
        == summarizer.runner.BACKEND_TIMED_REGION_SCOPE
        and timing_authority.get("budgeted_finalization_requirement")
        == (
            "one_explicit_queued_tail_completion_fence_per_nonempty_"
            "invocation"
        ),
        "schema-v4 charged-time authority is absent or invalid",
    )
    require(
        summary.get("budgeted_approximation_publication")
        == {
            variant: summarizer.runner.APPROXIMATION_PUBLICATION_COMMIT
            for variant in sorted(BUDGETED_VARIANTS)
        }
        and isinstance(summary.get("minimum_retained_mass"), (int, float))
        and not isinstance(summary.get("minimum_retained_mass"), bool)
        and isinstance(summary.get("approximation_interval"), int)
        and not isinstance(summary.get("approximation_interval"), bool)
        and summary["approximation_interval"] > 0,
        "schema-v4 approximation publication policy is absent or invalid",
    )
    verification = summary.get("sealed_run_verification")
    bindings = summary.get("sealed_evidence_bindings")
    require(
        isinstance(verification, dict)
        and verification.get("status") == "PASS"
        and verification.get("schema_version")
        == summarizer.runner.ARTIFACT_SCHEMA_VERSION
        and isinstance(bindings, dict)
        and bindings.get("binding_policy")
        == "raw_inventory_plus_runner_fail_closed_verifier_v1",
        "schema-v4 verifier or evidence binding is absent",
    )
    aggregate = summary.get("raw_hash_aggregate_sha256")
    binding_inventory = bindings.get("raw_inventory")
    require(
        isinstance(aggregate, str)
        and len(aggregate) == 64
        and set(aggregate) <= set("0123456789abcdef")
        and verification.get("raw_inventory_aggregate_sha256") == aggregate
        and isinstance(binding_inventory, dict)
        and binding_inventory.get("aggregate_sha256") == aggregate,
        "schema-v4 raw inventory binding differs",
    )
    workloads = _strict_v4_workloads(summary)
    axes = _strict_v4_axes(summary)
    indexed = _strict_v4_group_index(summary, workloads)
    production, eligible = _strict_v4_promotion_state(summary)
    suite = _strict_v4_suite(workloads, production=production)
    expected_axes = (
        STRICT_V4_PRODUCTION_AXES
        if production
        else STRICT_V4_SMOKE_AXES
    )
    require(
        len(axes["instance_seeds"])
        == expected_axes["instance_seeds"]
        and len(axes["thermal_blocks"])
        == expected_axes["thermal_blocks"]
        and axes["warmup_iterations"]
        == expected_axes["warmup_iterations"]
        and axes["measured_repetitions"]
        == expected_axes["measured_repetitions"],
        "schema-v4 campaign axes differ from the sealed C9 mode",
    )
    if not production:
        require(
            eligible is False,
            "schema-v4 smoke promotion differs",
        )
    pair_count = (
        len(workloads)
        * len(axes["instance_seeds"])
        * len(axes["thermal_blocks"])
        * int(axes["measured_repetitions"])
    )
    timed_count = pair_count * len(EXPECTED_VARIANTS)
    correctness_count = (
        len(workloads)
        * len(axes["instance_seeds"])
        * len(EXPECTED_VARIANTS)
    )
    require(
        summary.get("paired_cells") == pair_count
        and summary.get("timed_records") == timed_count
        and summary.get("correctness_records") == correctness_count
        and (
            not production
            or (
                pair_count == 2_500 * len(workloads)
                and timed_count == 15_000 * len(workloads)
                and correctness_count == 30 * len(workloads)
            )
        ),
        "schema-v4 summary cardinality differs from the crossed axes",
    )
    expected_group_observations = (
        len(axes["instance_seeds"])
        * len(axes["thermal_blocks"])
        * int(axes["measured_repetitions"])
    )
    expected_group_cells = (
        len(axes["instance_seeds"]) * len(axes["thermal_blocks"])
    )
    for key, group in indexed.items():
        require(
            group.get("timed_observations") == expected_group_observations
            and group.get("independent_accuracy_replays")
            == len(axes["instance_seeds"]),
            f"{key}: schema-v4 group cardinality differs",
        )
        cells = group.get("per_seed_thermal_block")
        target = group.get("target_compliance")
        false_zero = group.get("structural_false_zero_audit")
        require(
            isinstance(cells, list)
            and len(cells) == expected_group_cells
            and {
                (
                    cell.get("instance_seed"),
                    cell.get("thermal_block"),
                )
                for cell in cells
                if isinstance(cell, dict)
            }
            == {
                (seed, block)
                for seed in axes["instance_seeds"]
                for block in axes["thermal_blocks"]
            }
            and all(
                isinstance(cell, dict)
                and cell.get("timed_repetitions")
                == axes["measured_repetitions"]
                and isinstance(
                    cell.get(
                        summarizer.runner.PRIMARY_CHARGED_TIME_FIELD
                    ),
                    dict,
                )
                and isinstance(
                    cell.get(summarizer.runner.EXECUTION_TIME_FIELD),
                    dict,
                )
                and isinstance(
                    cell.get(
                        summarizer.runner
                        .TRANSFORMATION_PREPROCESSING_TIME_FIELD
                    ),
                    dict,
                )
                and cell.get("target_compliant") is True
                and cell.get("structural_false_zero_events") == 0
                for cell in cells
            )
            and isinstance(target, dict)
            and target.get("all_replays_compliant") is True
            and target.get("replays") == len(axes["instance_seeds"])
            and isinstance(false_zero, dict)
            and false_zero.get("total_events") == 0
            and false_zero.get("status") == "PASS",
            f"{key}: schema-v4 accuracy or false-zero evidence differs",
        )
        timed_metrics = group.get("timed_metrics")
        memory = group.get("backend_owned_requested_capacity_bytes")
        require(
            isinstance(timed_metrics, dict)
            and {
                summarizer.runner.PRIMARY_CHARGED_TIME_FIELD,
                summarizer.runner.EXECUTION_TIME_FIELD,
                summarizer.runner.TRANSFORMATION_PREPROCESSING_TIME_FIELD,
            }.issubset(timed_metrics)
            and all(
                isinstance(distribution, dict)
                and distribution.get("samples")
                == expected_group_observations
                for distribution in timed_metrics.values()
            )
            and all(
                isinstance(group.get(field), dict)
                and group[field].get("samples")
                == expected_group_observations
                for field in (
                    "speedup_vs_dense_cuquantum",
                    "peak_memory_reduction_vs_dense",
                    "persistent_memory_reduction_vs_dense",
                )
            )
            and all(
                isinstance(group.get(field), dict)
                and group[field].get("samples")
                == len(axes["instance_seeds"])
                for field in (
                    "achieved_squared_fidelity",
                    "relative_l2",
                    "norm_drift",
                    "computational_basis_probability_total_variation_distance",
                    "max_single_qubit_z_expectation_error",
                    "hamming_weight_expectation_error",
                )
            )
            and isinstance(memory, dict)
            and all(
                isinstance(memory.get(field), dict)
                and memory[field].get("samples")
                == expected_group_observations
                for field in ("current", "peak")
            ),
            f"{key}: schema-v4 distribution cardinality differs",
        )
        for field in (
            "speedup_crossed_bootstrap",
            "peak_memory_crossed_bootstrap",
            "persistent_memory_crossed_bootstrap",
        ):
            bootstrap = group.get(field)
            require(
                isinstance(bootstrap, dict)
                and bootstrap.get("method")
                == "crossed_seed_thermal_block_cluster_bootstrap"
                and bootstrap.get("confidence_level") == 0.95
                and bootstrap.get("resamples", 0) >= 1_000
                and bootstrap.get("instance_seeds")
                == axes["instance_seeds"]
                and bootstrap.get("thermal_blocks")
                == axes["thermal_blocks"],
                f"{key}: {field} contract differs",
            )
    false_zero_audit = summary.get("structural_false_zero_audit")
    witness = summary.get("budgeted_witness_totals")
    expected_budgeted_timed = (
        len(workloads) * 4 * expected_group_observations
    )
    expected_budgeted_correctness = (
        len(workloads) * 4 * len(axes["instance_seeds"])
    )
    require(
        isinstance(false_zero_audit, dict)
        and false_zero_audit.get("timed_and_replay_events") == 0
        and false_zero_audit.get("required") == 0
        and false_zero_audit.get("status") == "PASS"
        and isinstance(witness, dict)
        and witness.get("timed_records") == expected_budgeted_timed
        and witness.get("correctness_records")
        == expected_budgeted_correctness
        and witness.get("records")
        == expected_budgeted_timed + expected_budgeted_correctness
        and witness.get("structural_false_zero_events") == 0
        and witness.get("structural_false_zero_vetoes") == 0
        and summary.get("failure_records_preserved") == [],
        "schema-v4 campaign witness/false-zero/failure audit differs",
    )
    return workloads, indexed, suite


def _normalized_v4_summary(value: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(value)
    bindings = normalized.get("sealed_evidence_bindings")
    if isinstance(bindings, dict):
        external = bindings.get("external_config")
        if isinstance(external, dict):
            external["path"] = "<hash-equivalent-external-config>"
    return normalized


def _recompute_strict_v4_summary(
    raw_dir: Path,
) -> dict[str, Any]:
    sealed_config = raw_dir / "artifacts" / "config" / "campaign.json"
    require(
        sealed_config.is_file(),
        "sealed schema-v4 campaign config is missing",
    )
    return summarizer.summarize(
        raw_dir,
        sealed_config,
        allow_legacy_unsealed=False,
    )


def _validate_strict_v4_evidence(
    summary: dict[str, Any], raw_dir: Path
) -> dict[str, Any]:
    # This must remain the first access to raw campaign evidence.  The runner
    # verifier recomputes the inventory, artifact identities, cardinality,
    # telemetry joins, hardware/source qualification, and promotion decision.
    try:
        verified = summarizer.runner.verify_sealed_campaign(raw_dir)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(
            f"sealed run verifier rejected campaign: {error}"
        ) from error
    require(
        summary.get("sealed_run_verification") == verified,
        "processed summary verifier result differs from the sealed campaign",
    )
    recomputed = _recompute_strict_v4_summary(raw_dir)
    require(
        _normalized_v4_summary(summary)
        == _normalized_v4_summary(recomputed),
        "processed schema-v4 summary does not reproduce from sealed evidence",
    )
    _validate_strict_v4_summary(summary)
    raw_hash = summarizer.runner.read_json(
        raw_dir / "raw-hash-manifest.json"
    )
    require(
        isinstance(raw_hash, dict)
        and raw_hash.get("scope") in EXPECTED_RAW_SCOPES
        and raw_hash.get("aggregate_sha256")
        == summary.get("raw_hash_aggregate_sha256"),
        "schema-v4 raw hash manifest differs",
    )
    return raw_hash


def _unique_integer_axis(
    manifest: dict[str, Any], name: str, expected_count: int
) -> list[int]:
    axis = manifest.get(name)
    require(
        isinstance(axis, list)
        and len(axis) == expected_count
        and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in axis
        )
        and len(set(axis)) == expected_count,
        f"campaign {name} differs from the sealed smoke axis",
    )
    return axis


def _validate_record_envelope(
    records: dict[str, Any],
    *,
    timed_count: int,
    correctness_count: int,
    campaign_policy_digest: str | None,
    legacy_schema_v1: bool = False,
) -> dict[str, int]:
    def validate_policy_item(item: dict[str, Any], label: str) -> None:
        record = item.get("record")
        if legacy_schema_v1:
            require(
                item.get("schema_version") == 1
                and item.get("campaign_policy_history") is None
                and item.get("campaign_policy_digest") is None
                and isinstance(record, dict)
                and record.get("execution_policy_digest") is None,
                f"{label} legacy execution policy boundary differs",
            )
            return
        variant = item.get("variant")
        budgeted = variant in BUDGETED_VARIANTS
        expected_scope = (
            summarizer.runner.EXECUTION_POLICY_DIGEST_SCOPE_V2
            if budgeted
            else summarizer.runner.EXECUTION_POLICY_DIGEST_SCOPE_V1
        )
        publication_valid = (
            record.get("approximation_publication_mode")
            == summarizer.runner.APPROXIMATION_PUBLICATION_COMMIT
            and record.get("approximation_deletion_authority")
            == summarizer.runner.APPROXIMATION_DELETION_AUTHORITY_COMMIT
            if budgeted and isinstance(record, dict)
            else isinstance(record, dict)
            and record.get("approximation_publication_mode") is None
            and record.get("approximation_deletion_authority") is None
        )
        counters = (
            record.get("cuda_budgeted_pruning_counters")
            if isinstance(record, dict)
            else None
        )
        metrics = item.get("metrics")
        role = item.get("role")
        expected_timing_scope = (
            summarizer.runner.CORRECTNESS_EXECUTION_TIMING_SCOPE
            if role == summarizer.runner.CORRECTNESS_ROLE
            else summarizer.runner.TIMED_EXECUTION_TIMING_SCOPE
        )
        finalization_actions = (
            metrics.get("finalization_actions")
            if isinstance(metrics, dict)
            else None
        )
        finalization_elapsed = (
            metrics.get("finalization_elapsed_ns")
            if isinstance(metrics, dict)
            else None
        )
        backend_timed_region = (
            metrics.get("backend_timed_region_ns")
            if isinstance(metrics, dict)
            else None
        )
        execution_elapsed = (
            metrics.get(summarizer.runner.EXECUTION_TIME_FIELD)
            if isinstance(metrics, dict)
            else None
        )
        timing_valid = (
            role
            in {
                summarizer.runner.TIMED_ROLE,
                summarizer.runner.CORRECTNESS_ROLE,
            }
            and isinstance(metrics, dict)
            and metrics.get("timing_scope") == expected_timing_scope
            and metrics.get("backend_timed_region_scope")
            == summarizer.runner.BACKEND_TIMED_REGION_SCOPE
            and isinstance(finalization_actions, int)
            and not isinstance(finalization_actions, bool)
            and finalization_actions >= 0
            and isinstance(finalization_elapsed, (int, float))
            and not isinstance(finalization_elapsed, bool)
            and math.isfinite(float(finalization_elapsed))
            and float(finalization_elapsed) >= 0.0
            and isinstance(backend_timed_region, (int, float))
            and not isinstance(backend_timed_region, bool)
            and math.isfinite(float(backend_timed_region))
            and float(backend_timed_region) >= 0.0
            and isinstance(execution_elapsed, (int, float))
            and not isinstance(execution_elapsed, bool)
            and math.isfinite(float(execution_elapsed))
            and float(execution_elapsed) >= 0.0
            and (
                not budgeted
                or (
                    finalization_actions == 1
                    and float(finalization_elapsed)
                    <= float(backend_timed_region) + 1.0
                    and float(backend_timed_region)
                    <= float(execution_elapsed) + 1.0
                )
            )
        )
        shadow_absent = (
            isinstance(record, dict)
            and record.get("shadow_trajectory_role") is None
            and record.get("approximation_shadow_cumulative_debit") is None
            and record.get("approximation_shadow_receipt_count") is None
            and record.get("approximation_shadow_semantic_generation") is None
            and isinstance(counters, dict)
            and all(
                counters.get(field) == 0
                for field in (
                    "shadow_projection_attempts",
                    "shadow_admissions",
                    "shadow_publication_vetoes",
                    "shadow_proposed_approximately_deleted_blocks",
                    "shadow_no_delete_exact_commits",
                )
            )
            if budgeted
            else True
        )
        require(
            item.get("schema_version")
            == summarizer.runner.ARTIFACT_SCHEMA_VERSION
            and item.get("campaign_policy_history")
            == summarizer.runner.CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest")
            == campaign_policy_digest
            and isinstance(record, dict)
            and isinstance(record.get("execution_policy_digest"), str)
            and summarizer.runner.SHA256_RE.fullmatch(
                record["execution_policy_digest"]
            )
            is not None
            and record.get("execution_policy_digest_algorithm") == "sha256"
            and record.get("execution_policy_digest_scope")
            == expected_scope
            and publication_valid
            and timing_valid
            and shadow_absent,
            f"{label} execution policy seal differs",
        )

    def validate_budgeted_witness(
        item: dict[str, Any], variant: str, label: str
    ) -> None:
        if variant not in BUDGETED_VARIANTS:
            return
        record = item.get("record")
        require(isinstance(record, dict), f"{label} record is missing")
        decisions = record.get("structural_zero_decisions")
        false_events = record.get("structural_false_zero_events")
        counters = record.get("cuda_budgeted_pruning_counters")
        require(
            isinstance(decisions, int)
            and not isinstance(decisions, bool)
            and decisions >= 0
            and false_events == 0
            and record.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and record.get("structural_false_zero_measurement")
            == (
                "backend_internal_prepublication_exact_candidate_payload_"
                "witness"
            )
            and isinstance(counters, dict)
            and counters.get("structural_zero_witnessed_decisions")
            == decisions
            and counters.get("structural_false_zero_vetoes") == 0
            and isinstance(
                counters.get("structural_zero_witness_payload_bytes_read"),
                int,
            )
            and (
                counters["structural_zero_witness_payload_bytes_read"] > 0
                or decisions == 0
            ),
            f"{label} lacks authoritative independent witness evidence",
        )

    if legacy_schema_v1:
        require(
            records.get("schema_version") == 1
            and records.get("campaign_policy_history") is None
            and records.get("campaign_policy_digest") is None,
            "legacy combined records schema differs",
        )
    else:
        require(
            records.get("schema_version")
            == summarizer.runner.ARTIFACT_SCHEMA_VERSION
            and records.get("campaign_policy_history")
            == summarizer.runner.CAMPAIGN_POLICY_HISTORY
            and records.get("campaign_policy_digest")
            == campaign_policy_digest,
            "combined records schema differs",
        )
    timed = records.get("timed")
    correctness = records.get("correctness_replay")
    require(
        isinstance(timed, list)
        and len(timed) == timed_count
        and isinstance(correctness, list)
        and len(correctness) == correctness_count,
        "combined records cardinality differs",
    )

    timed_ids: set[str] = set()
    replay_ids: set[str] = set()
    timed_cells: set[str] = set()
    replay_cells: set[str] = set()
    timed_group_counts: dict[tuple[str, str], int] = {}
    replay_group_counts: dict[tuple[str, str], int] = {}
    budgeted_totals = {
        "records": 0,
        "timed_records": 0,
        "correctness_records": 0,
        "structural_zero_witnessed_decisions": 0,
        "structural_zero_witness_payload_bytes_read": 0,
        "support_only_scans": 0,
        "mass_measurements": 0,
        "structural_false_zero_events": 0,
        "structural_false_zero_vetoes": 0,
    }

    def accumulate_budgeted(item: dict[str, Any], role: str) -> None:
        variant = item["variant"]
        if variant not in BUDGETED_VARIANTS:
            return
        record = item["record"]
        counters = record["cuda_budgeted_pruning_counters"]
        budgeted_totals["records"] += 1
        budgeted_totals[f"{role}_records"] += 1
        budgeted_totals[
            "structural_zero_witnessed_decisions"
        ] += counters["structural_zero_witnessed_decisions"]
        budgeted_totals[
            "structural_zero_witness_payload_bytes_read"
        ] += counters["structural_zero_witness_payload_bytes_read"]
        budgeted_totals["support_only_scans"] += counters[
            "support_only_scans"
        ]
        budgeted_totals["mass_measurements"] += counters[
            "mass_measurements"
        ]
        budgeted_totals["structural_false_zero_events"] += record[
            "structural_false_zero_events"
        ]
        budgeted_totals[
            "structural_false_zero_vetoes"
        ] += counters["structural_false_zero_vetoes"]
    for item in timed:
        require(isinstance(item, dict), "timed record is invalid")
        validate_policy_item(item, "timed")
        task_id = item.get("task_id")
        cell = item.get("accuracy_cell_id")
        workload = item.get("workload")
        variant = item.get("variant")
        require(
            isinstance(task_id, str)
            and task_id
            and task_id not in timed_ids
            and isinstance(cell, str)
            and cell
            and isinstance(workload, str)
            and workload in WORKLOAD_MACROS
            and isinstance(variant, str)
            and variant in EXPECTED_VARIANTS
            and item.get("phase") == "measured"
            and item.get("role") == "timed",
            "timed record identity or role differs",
        )
        timed_ids.add(task_id)
        timed_cells.add(cell)
        validate_budgeted_witness(item, variant, "timed")
        accumulate_budgeted(item, "timed")
        key = (workload, variant)
        timed_group_counts[key] = timed_group_counts.get(key, 0) + 1
    for item in correctness:
        require(isinstance(item, dict), "correctness record is invalid")
        validate_policy_item(item, "correctness")
        replay_id = item.get("replay_id")
        cell = item.get("accuracy_cell_id")
        workload = item.get("workload")
        variant = item.get("variant")
        require(
            isinstance(replay_id, str)
            and replay_id
            and replay_id not in replay_ids
            and isinstance(cell, str)
            and cell
            and cell not in replay_cells
            and isinstance(workload, str)
            and workload in WORKLOAD_MACROS
            and isinstance(variant, str)
            and variant in EXPECTED_VARIANTS
            and item.get("role") == "correctness_replay",
            "correctness record identity or role differs",
        )
        replay_ids.add(replay_id)
        replay_cells.add(cell)
        validate_budgeted_witness(item, variant, "correctness")
        accumulate_budgeted(item, "correctness")
        key = (workload, variant)
        replay_group_counts[key] = replay_group_counts.get(key, 0) + 1

    expected_groups = {
        (workload, variant)
        for workload in WORKLOAD_MACROS
        for variant in EXPECTED_VARIANTS
    }
    require(
        set(timed_group_counts) == expected_groups
        and all(count == 2 for count in timed_group_counts.values())
        and set(replay_group_counts) == expected_groups
        and all(count == 1 for count in replay_group_counts.values()),
        "combined records workload/variant crossing differs",
    )
    require(
        timed_cells == replay_cells and len(replay_cells) == correctness_count,
        "timed-to-correctness cell coverage differs",
    )
    return budgeted_totals


def validate_evidence(
    summary: dict[str, Any], raw_dir: Path
) -> dict[str, Any]:
    """Bind a processed summary to an immutable raw campaign.

    ``verify_raw_hash_manifest`` is deliberately shared with the summarizer:
    it hashes every listed byte, rejects missing or unlisted regular files
    (apart from the declared manifest/temporary-file policy), and recomputes
    the aggregate using the same canonical JSON encoding.
    """

    raw_dir = raw_dir.resolve()
    if _strict_v4(summary):
        return _validate_strict_v4_evidence(summary, raw_dir)
    _require_legacy_v1(summary)
    raw_hash = summarizer.verify_raw_hash_manifest(raw_dir)
    require(
        raw_hash.get("scope") in EXPECTED_RAW_SCOPES,
        "raw hash manifest scope differs",
    )
    aggregate = raw_hash.get("aggregate_sha256")
    require(
        summary.get("raw_hash_aggregate_sha256") == aggregate,
        "processed summary is not bound to this raw hash aggregate",
    )

    manifest = load_object(raw_dir / "manifest.json", "campaign manifest")
    campaign_policy_digest = summary.get("campaign_policy_digest")
    legacy_schema_v1 = (
        manifest.get("schema_version") == 1
        and summary.get("schema_version") == 1
        and manifest.get("campaign_policy_history") is None
        and summary.get("campaign_policy_history") is None
    )
    if legacy_schema_v1:
        canonical_summary = json.dumps(
            summary,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        require(
            aggregate == LEGACY_RAW_AGGREGATE_SHA256
            and hashlib.sha256(canonical_summary).hexdigest()
            == LEGACY_SUMMARY_CANONICAL_SHA256
            and campaign_policy_digest is None
            and manifest.get("campaign_policy_digest") is None
            and manifest.get("execution_policy_digest_inventory_sha256")
            is None
            and manifest.get("campaign_execution_policy_binding_digest")
            is None
            and manifest.get("experiment") == "jetson-fidelity-frontier"
            and manifest.get("experiment") == summary.get("experiment")
            and manifest.get("status") == "complete"
            and manifest.get("production") is False
            and manifest.get("qualification") == "exploratory_only",
            "legacy campaign identity or qualification differs",
        )
    else:
        require(
            manifest.get("schema_version")
            == summarizer.runner.ARTIFACT_SCHEMA_VERSION
            and manifest.get("experiment") == "jetson-fidelity-frontier"
            and manifest.get("experiment") == summary.get("experiment")
            and manifest.get("campaign_policy_history")
            == summarizer.runner.CAMPAIGN_POLICY_HISTORY
            and manifest.get("campaign_policy_history")
            == summary.get("campaign_policy_history")
            and isinstance(campaign_policy_digest, str)
            and summarizer.runner.SHA256_RE.fullmatch(
                campaign_policy_digest
            )
            is not None
            and manifest.get("campaign_policy_digest")
            == campaign_policy_digest
            and manifest.get("execution_policy_digest_inventory_sha256")
            == summary.get("execution_policy_digest_inventory_sha256")
            and manifest.get("campaign_execution_policy_binding_digest")
            == summary.get("campaign_execution_policy_binding_digest")
            and manifest.get("status") == "complete"
            and manifest.get("production") is False
            and manifest.get("qualification") == "exploratory_only",
            "campaign manifest status or qualification differs",
        )
    _unique_integer_axis(manifest, "instance_seeds", 1)
    _unique_integer_axis(manifest, "thermal_blocks", 1)
    require(
        manifest.get("measured_repetitions") == 2,
        "campaign repetition count differs from the sealed smoke",
    )
    require(
        manifest.get("timed_records") == EXPECTED_TIMED_RECORDS
        and manifest.get("expected_timed_records") == EXPECTED_TIMED_RECORDS
        and manifest.get("correctness_records")
        == EXPECTED_CORRECTNESS_RECORDS
        and manifest.get("expected_correctness_records")
        == EXPECTED_CORRECTNESS_RECORDS
        and manifest.get("failure_records") == 0,
        "campaign manifest record cardinality differs",
    )

    qualification = load_object(
        raw_dir / "thermal" / "qualification.json",
        "thermal qualification",
    )
    require(
        qualification.get("final") is True
        and qualification.get("qualification") == "exploratory_only",
        "thermal qualification differs from the exploratory smoke",
    )
    require(
        manifest.get("qualification_sha256")
        == summarizer.sha256(raw_dir / "thermal" / "qualification.json"),
        "campaign qualification digest differs",
    )

    records = load_object(raw_dir / "records.json", "combined records")
    budgeted_totals = _validate_record_envelope(
        records,
        timed_count=EXPECTED_TIMED_RECORDS,
        correctness_count=EXPECTED_CORRECTNESS_RECORDS,
        campaign_policy_digest=campaign_policy_digest,
        legacy_schema_v1=legacy_schema_v1,
    )
    require(
        summary.get("budgeted_witness_totals") == budgeted_totals,
        "processed witness totals differ from raw records",
    )
    require(
        summary.get("status") == "PASS"
        and summary.get("claim_qualification") == "exploratory_only"
        and summary.get("timed_records") == EXPECTED_TIMED_RECORDS
        and summary.get("correctness_records")
        == EXPECTED_CORRECTNESS_RECORDS
        and summary.get("paired_cells") == EXPECTED_PAIRED_CELLS
        and summary.get("failure_records_preserved") == [],
        "processed summary status or cardinality differs",
    )
    return raw_hash


def _render_legacy(summary: dict[str, Any]) -> str:
    require(
        summary.get("schema_version") == 1
        and summary.get("experiment") == "jetson-fidelity-frontier"
        and summary.get("status") == "PASS",
        "fidelity summary is not a validated passing schema-v1 result",
    )
    require(
        summary.get("claim_qualification") == "exploratory_only",
        "only the explicitly exploratory smoke may populate this draft",
    )
    aggregate = summary.get("raw_hash_aggregate_sha256")
    require(
        isinstance(aggregate, str)
        and len(aggregate) == 64
        and set(aggregate) <= set("0123456789abcdef"),
        "raw aggregate SHA-256 is invalid",
    )
    groups = summary.get("groups")
    require(isinstance(groups, list), "summary groups are missing")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for group in groups:
        require(isinstance(group, dict), "summary group is invalid")
        key = (str(group.get("workload")), str(group.get("variant")))
        require(key not in indexed, "summary group is duplicated")
        indexed[key] = group
    require(
        set(indexed)
        == {
            (workload, variant)
            for workload in WORKLOAD_MACROS
            for variant in EXPECTED_VARIANTS
        },
        "summary workload/variant group crossing differs",
    )

    lines = [
        "% Generated by scripts/generate_fidelity_frontier_tex.py.",
        "% Do not edit measured values by hand.",
        command("FidelitySmokeQualification", "exploratory-only"),
        command(
            "FidelitySmokeTimedRecords",
            str(int(summary.get("timed_records", -1))),
        ),
        command(
            "FidelitySmokeCorrectnessRecords",
            str(int(summary.get("correctness_records", -1))),
        ),
        command("FidelitySmokeRawHash", aggregate),
    ]
    witness = summary.get("budgeted_witness_totals")
    require(isinstance(witness, dict), "budgeted witness totals are missing")
    for suffix, key in (
        ("BudgetedRecords", "records"),
        ("BudgetedTimedRecords", "timed_records"),
        ("BudgetedCorrectnessRecords", "correctness_records"),
        (
            "WitnessDecisions",
            "structural_zero_witnessed_decisions",
        ),
        (
            "WitnessBytes",
            "structural_zero_witness_payload_bytes_read",
        ),
        ("SupportScans", "support_only_scans"),
        ("MassMeasurements", "mass_measurements"),
        ("FalseEvents", "structural_false_zero_events"),
        ("FalseVetoes", "structural_false_zero_vetoes"),
    ):
        value = witness.get(key)
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0,
            f"budgeted witness {key} is invalid",
        )
        lines.append(command(f"FidelitySmoke{suffix}", str(value)))
    require(
        summary.get("timed_records") == 72
        and summary.get("correctness_records") == 36,
        "checked-in smoke cardinality differs",
    )

    floor_minima: dict[str, float] = {}
    # TeX control-sequence names may contain letters only.  Keep the
    # human-facing numeric contracts in the values and use alphabetic macro
    # suffixes so the generated file is valid in the document preamble.
    for variant, suffix in (
        ("f9999_sparse", "FourNines"),
        ("f99_sparse", "NinetyNine"),
        ("f95_sparse", "NinetyFive"),
        ("f90_sparse", "Ninety"),
    ):
        values = [
            finite(
                indexed[(workload, variant)][
                    "minimum_achieved_squared_fidelity"
                ],
                f"{workload}/{variant} fidelity",
            )
            for workload in WORKLOAD_MACROS
        ]
        floor_minima[variant] = min(values)
        lines.append(
            command(
                f"FidelitySmokeMinimum{suffix}",
                f"{floor_minima[variant]:.6f}",
            )
        )

    for workload, prefix in WORKLOAD_MACROS.items():
        exact = indexed[(workload, "exact_sparse")]
        lines.extend(
            [
                command(
                    f"{prefix}ExactSpeedup",
                    f"{finite(exact['vendor_speedup_geomean'], 'speedup'):.4f}",
                ),
                command(
                    f"{prefix}ExactPeakReduction",
                    f"{finite(exact['peak_memory_reduction_geomean'], 'peak'):.3f}",
                ),
                command(
                    f"{prefix}ExactPersistentReduction",
                    f"{finite(exact['persistent_memory_reduction_geomean'], 'persistent'):.2f}",
                ),
            ]
        )
        approximate = [
            finite(
                indexed[(workload, variant)]["vendor_speedup_geomean"],
                f"{workload}/{variant} speedup",
            )
            for variant in (
                "f9999_sparse",
                "f99_sparse",
                "f95_sparse",
                "f90_sparse",
            )
        ]
        lines.extend(
            [
                command(
                    f"{prefix}ApproxSpeedupMin",
                    f"{min(approximate):.4f}",
                ),
                command(
                    f"{prefix}ApproxSpeedupMax",
                    f"{max(approximate):.4f}",
                ),
            ]
        )

    for variant, suffix in (
        ("f9999_sparse", "FourNines"),
        ("f99_sparse", "NinetyNine"),
        ("f95_sparse", "NinetyFive"),
        ("f90_sparse", "Ninety"),
    ):
        affine = indexed[("affine_reversible", variant)]
        lines.append(
            command(
                f"FidelitySmokeAffine{suffix}Speedup",
                f"{finite(affine['vendor_speedup_geomean'], 'affine speedup'):.4f}",
            )
        )

    all_approximate = [
        finite(group["vendor_speedup_geomean"], "approximate speedup")
        for group in groups
        if group.get("variant")
        in {"f9999_sparse", "f99_sparse", "f95_sparse", "f90_sparse"}
    ]
    lines.extend(
        [
            command(
                "FidelitySmokeApproxSpeedupMin",
                f"{min(all_approximate):.4f}",
            ),
            command(
                "FidelitySmokeApproxSpeedupMax",
                f"{max(all_approximate):.4f}",
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def _v3_namespace(
    summary: dict[str, Any],
    suite: str,
    *,
    allow_exploratory_v3: bool,
) -> tuple[str, str]:
    production, eligible = _strict_v4_promotion_state(summary)
    require(
        suite in {"heavy_tail", "natural"},
        "schema-v4 namespace suite is invalid",
    )
    suite_suffix = "HeavyTail" if suite == "heavy_tail" else "Natural"
    if eligible:
        return f"FidelityCNine{suite_suffix}", "paper-promotion-eligible"
    require(
        allow_exploratory_v3,
        "schema-v4 headline output requires paper_promotion_eligible=true; "
        "use the explicit exploratory mode for non-promotable evidence",
    )
    qualification = (
        "non-promotable-production-hold"
        if production
        else "non-promotable-q8-smoke"
    )
    return (
        f"FidelityCNine{suite_suffix}Exploratory",
        qualification,
    )


def _distribution_value(
    group: dict[str, Any],
    metric: str,
    statistic: str,
    label: str,
) -> float:
    metrics = group.get("timed_metrics")
    require(isinstance(metrics, dict), f"{label} timed metrics are missing")
    distribution = metrics.get(metric)
    require(
        isinstance(distribution, dict),
        f"{label} {metric} distribution is missing",
    )
    return finite(
        distribution.get(statistic),
        f"{label} {metric} {statistic}",
    )


def _bootstrap_interval(
    group: dict[str, Any],
    field: str,
    label: str,
) -> tuple[float, float, float]:
    bootstrap = group.get(field)
    require(isinstance(bootstrap, dict), f"{label} bootstrap is missing")
    lower = finite(bootstrap.get("lower"), f"{label} bootstrap lower")
    point = finite(
        bootstrap.get("point_estimate"), f"{label} bootstrap estimate"
    )
    upper = finite(bootstrap.get("upper"), f"{label} bootstrap upper")
    require(
        0.0 < lower <= point <= upper,
        f"{label} bootstrap interval is invalid",
    )
    return lower, point, upper


def _accuracy_error_maximum(
    group: dict[str, Any],
    field: str,
    label: str,
) -> float:
    distribution = group.get(field)
    require(
        isinstance(distribution, dict),
        f"{label} {field} distribution is missing",
    )
    return finite(
        distribution.get("maximum"),
        f"{label} {field} maximum",
    )


def _v3_accuracy_commands(
    *,
    tier: str,
    group: dict[str, Any],
    label: str,
) -> list[str]:
    born_tv = _accuracy_error_maximum(
        group,
        "computational_basis_probability_total_variation_distance",
        label,
    )
    z_error = _accuracy_error_maximum(
        group,
        "max_single_qubit_z_expectation_error",
        label,
    )
    hamming_error = _accuracy_error_maximum(
        group,
        "hamming_weight_expectation_error",
        label,
    )
    return [
        command(f"{tier}MaximumBornTV", f"{born_tv:.8g}"),
        command(f"{tier}MaximumZExpectationError", f"{z_error:.8g}"),
        command(
            f"{tier}MaximumHammingWeightError",
            f"{hamming_error:.8g}",
        ),
    ]


def _v3_tier_commands(
    *,
    prefix: str,
    suffix: str,
    group: dict[str, Any],
    label: str,
) -> list[str]:
    lower, point, upper = _bootstrap_interval(
        group,
        "speedup_crossed_bootstrap",
        f"{label} speedup",
    )
    reported = finite(
        group.get("vendor_speedup_geomean"),
        f"{label} speedup",
    )
    require(
        math.isclose(
            point,
            reported,
            rel_tol=1.0e-12,
            abs_tol=1.0e-12,
        ),
        f"{label} bootstrap estimate differs",
    )
    peak = finite(
        group.get("peak_memory_reduction_geomean"),
        f"{label} peak-memory reduction",
    )
    persistent = finite(
        group.get("persistent_memory_reduction_geomean"),
        f"{label} persistent-memory reduction",
    )
    fidelity = finite(
        group.get("minimum_achieved_squared_fidelity"),
        f"{label} fidelity",
    )
    density = 100.0 * _distribution_value(
        group,
        "post_prune_block_density",
        "mean",
        label,
    )
    median_ms = (
        _distribution_value(
            group,
            summarizer.runner.PRIMARY_CHARGED_TIME_FIELD,
            "p50",
            label,
        )
        / 1.0e6
    )
    p99_ms = (
        _distribution_value(
            group,
            summarizer.runner.PRIMARY_CHARGED_TIME_FIELD,
            "p99",
            label,
        )
        / 1.0e6
    )
    p999_ms = (
        _distribution_value(
            group,
            summarizer.runner.PRIMARY_CHARGED_TIME_FIELD,
            "p99_9",
            label,
        )
        / 1.0e6
    )
    tier = prefix + suffix
    return [
        command(f"{tier}Speedup", f"{point:.4f}"),
        command(f"{tier}SpeedupCILow", f"{lower:.4f}"),
        command(f"{tier}SpeedupCIHigh", f"{upper:.4f}"),
        command(f"{tier}PeakReduction", f"{peak:.3f}"),
        command(f"{tier}PersistentReduction", f"{persistent:.3f}"),
        command(f"{tier}MinimumFidelity", f"{fidelity:.6f}"),
        command(f"{tier}FinalDensityPercent", f"{density:.6f}"),
        command(f"{tier}MedianMilliseconds", f"{median_ms:.6f}"),
        command(f"{tier}PNinetyNineMilliseconds", f"{p99_ms:.6f}"),
        command(
            f"{tier}PNinetyNineNineMilliseconds",
            f"{p999_ms:.6f}",
        ),
        *_v3_accuracy_commands(tier=tier, group=group, label=label),
    ]


def _render_v3(
    summary: dict[str, Any], *, allow_exploratory_v3: bool
) -> str:
    workloads, indexed, suite = _validate_strict_v4_summary(summary)
    namespace, qualification = _v3_namespace(
        summary,
        suite,
        allow_exploratory_v3=allow_exploratory_v3,
    )
    aggregate = str(summary["raw_hash_aggregate_sha256"])
    production = summary["production"]
    lines = [
        "% Generated by scripts/generate_fidelity_frontier_tex.py.",
        (
            "% Sealed schema-v4 production evidence; do not edit measured "
            "values by hand."
            if summary["paper_promotion_eligible"]
            else (
                "% Explicitly exploratory, non-promotable schema-v4 "
                "evidence; do not cite as a paper result."
            )
        ),
        command(f"{namespace}Qualification", qualification),
        command(
            f"{namespace}Production",
            "yes" if production else "no",
        ),
        command(
            f"{namespace}PaperPromotionEligible",
            "yes" if summary["paper_promotion_eligible"] else "no",
        ),
        command(
            f"{namespace}TimedRecords",
            str(summary["timed_records"]),
        ),
        command(
            f"{namespace}CorrectnessRecords",
            str(summary["correctness_records"]),
        ),
        command(
            f"{namespace}PairedCells",
            str(summary["paired_cells"]),
        ),
        command(
            f"{namespace}SeedCount",
            str(len(summary["instance_seeds"])),
        ),
        command(
            f"{namespace}ThermalBlockCount",
            str(len(summary["thermal_blocks"])),
        ),
        command(
            f"{namespace}TimedRepeats",
            str(summary["measured_repetitions"]),
        ),
        command(f"{namespace}RawHash", aggregate),
    ]
    witness = summary.get("budgeted_witness_totals")
    require(isinstance(witness, dict), "budgeted witness totals are missing")
    for suffix, key in (
        ("BudgetedRecords", "records"),
        ("BudgetedTimedRecords", "timed_records"),
        ("BudgetedCorrectnessRecords", "correctness_records"),
        ("WitnessDecisions", "structural_zero_witnessed_decisions"),
        ("WitnessBytes", "structural_zero_witness_payload_bytes_read"),
        ("SupportScans", "support_only_scans"),
        ("MassMeasurements", "mass_measurements"),
        ("FalseEvents", "structural_false_zero_events"),
        ("FalseVetoes", "structural_false_zero_vetoes"),
    ):
        value = witness.get(key)
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 0,
            f"budgeted witness {key} is invalid",
        )
        lines.append(command(f"{namespace}{suffix}", str(value)))
    require(
        witness.get("structural_false_zero_events") == 0
        and witness.get("structural_false_zero_vetoes") == 0,
        "schema-v4 witness audit contains a false-zero event or veto",
    )

    variants = (
        ("f9999_sparse", "FourNines"),
        ("f99_sparse", "NinetyNine"),
        ("f95_sparse", "NinetyFive"),
        ("f90_sparse", "Ninety"),
    )
    workload_ids = [str(workload["id"]) for workload in workloads]
    for variant, suffix in variants:
        fidelity = min(
            finite(
                indexed[(workload, variant)].get(
                    "minimum_achieved_squared_fidelity"
                ),
                f"{workload}/{variant} fidelity",
            )
            for workload in workload_ids
        )
        lines.append(
            command(
                f"{namespace}Minimum{suffix}",
                f"{fidelity:.6f}",
            )
    )

    for workload in workload_ids:
        prefix = (
            namespace
            if suite == "heavy_tail" and workload == "heavy_tail_monomial"
            else namespace + WORKLOAD_SUFFIXES[workload]
        )
        exact = indexed[(workload, "exact_sparse")]
        vendor = indexed[(workload, "vendor_dense")]
        low, point, high = _bootstrap_interval(
            exact,
            "speedup_crossed_bootstrap",
            f"{workload}/exact speedup",
        )
        require(
            math.isclose(
                point,
                finite(
                    exact.get("vendor_speedup_geomean"),
                    f"{workload}/exact speedup",
                ),
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            ),
            f"{workload}/exact bootstrap estimate differs",
        )
        lines.extend(
            [
                command(f"{prefix}ExactSpeedup", f"{point:.4f}"),
                command(f"{prefix}ExactSpeedupCILow", f"{low:.4f}"),
                command(f"{prefix}ExactSpeedupCIHigh", f"{high:.4f}"),
                command(
                    f"{prefix}ExactPeakReduction",
                    f"{finite(exact.get('peak_memory_reduction_geomean'), 'peak'):.3f}",
                ),
                command(
                    f"{prefix}ExactPersistentReduction",
                    f"{finite(exact.get('persistent_memory_reduction_geomean'), 'persistent'):.2f}",
                ),
                command(
                    f"{prefix}ExactMedianMilliseconds",
                    f"{_distribution_value(exact, 'elapsed_ns', 'p50', workload) / 1.0e6:.6f}",
                ),
                command(
                    f"{prefix}ExactPNinetyNineMilliseconds",
                    f"{_distribution_value(exact, 'elapsed_ns', 'p99', workload) / 1.0e6:.6f}",
                ),
                command(
                    f"{prefix}ExactPNinetyNineNineMilliseconds",
                    f"{_distribution_value(exact, 'elapsed_ns', 'p99_9', workload) / 1.0e6:.6f}",
                ),
            ]
        )
        lines.extend(
            _v3_accuracy_commands(
                tier=f"{prefix}VendorDense",
                group=vendor,
                label=f"{workload}/vendor_dense",
            )
        )
        lines.extend(
            _v3_accuracy_commands(
                tier=f"{prefix}Exact",
                group=exact,
                label=f"{workload}/exact_sparse",
            )
        )
        for variant, variant_suffix in variants:
            lines.extend(
                _v3_tier_commands(
                    prefix=prefix,
                    suffix=variant_suffix,
                    group=indexed[(workload, variant)],
                    label=f"{workload}/{variant}",
                )
            )
        approximate = [
            finite(
                indexed[(workload, variant)].get(
                    "vendor_speedup_geomean"
                ),
                f"{workload}/{variant} speedup",
            )
            for variant, _suffix in variants
        ]
        lines.extend(
            [
                command(
                    f"{prefix}ApproxSpeedupMin",
                    f"{min(approximate):.4f}",
                ),
                command(
                    f"{prefix}ApproxSpeedupMax",
                    f"{max(approximate):.4f}",
                ),
            ]
        )
    all_approximate = [
        finite(
            indexed[(workload, variant)].get("vendor_speedup_geomean"),
            f"{workload}/{variant} speedup",
        )
        for workload in workload_ids
        for variant, _suffix in variants
    ]
    lines.extend(
        [
            command(
                f"{namespace}PortfolioApproxSpeedupMin",
                f"{min(all_approximate):.4f}",
            ),
            command(
                f"{namespace}PortfolioApproxSpeedupMax",
                f"{max(all_approximate):.4f}",
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def render(
    summary: dict[str, Any], *, allow_exploratory_v3: bool = False
) -> str:
    if _strict_v4(summary):
        return _render_v3(
            summary,
            allow_exploratory_v3=allow_exploratory_v3,
        )
    _require_legacy_v1(summary)
    return _render_legacy(summary)


def _index_groups(
    summary: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    groups = summary.get("groups")
    require(isinstance(groups, list), "summary groups are missing")
    indexed = {
        (str(group.get("workload")), str(group.get("variant"))): group
        for group in groups
        if isinstance(group, dict)
    }
    require(
        set(indexed)
        == {
            (workload, variant)
            for workload in WORKLOAD_MACROS
            for variant in EXPECTED_VARIANTS
        },
        "summary workload/variant group crossing differs",
    )
    return indexed


def _timed_mean(
    group: dict[str, Any], metric: str, label: str
) -> float:
    timed = group.get("timed_metrics")
    require(isinstance(timed, dict), f"{label} timed metrics are missing")
    distribution = timed.get(metric)
    require(
        isinstance(distribution, dict),
        f"{label} {metric} distribution is missing",
    )
    return finite(distribution.get("mean"), f"{label} {metric} mean")


def _render_legacy_summary_table(summary: dict[str, Any]) -> str:
    """Render the legible in-paper summary; the full matrix is an artifact."""

    indexed = _index_groups(summary)
    projection_mode = summary.get(
        "budgeted_projection_mode", "legacy_fixed_retain"
    )
    require(
        projection_mode
        in {
            "legacy_fixed_retain",
            "fixed_scoped",
            "mass_epoch_scoped",
        },
        "summary projection mode is invalid",
    )
    campaign_label = (
        "mass-epoch/ROI v2"
        if projection_mode == "mass_epoch_scoped"
        else "fixed-interval v12"
    )
    workload_rows = (
        ("heavy_tail_monomial", "Heavy-tail"),
        ("affine_reversible", "Affine rev."),
        ("fixed_hamming", "Fixed-Ham."),
        ("qaoa_ring", "QAOA ring"),
        ("qft", "QFT"),
        ("random", "Random"),
    )
    approximate_variants = (
        "f9999_sparse",
        "f99_sparse",
        "f95_sparse",
        "f90_sparse",
    )
    rows = []
    for workload, display in workload_rows:
        exact = indexed[(workload, "exact_sparse")]
        exact_speed = finite(
            exact.get("vendor_speedup_geomean"),
            f"{workload} exact speedup",
        )
        exact_peak = finite(
            exact.get("peak_memory_reduction_geomean"),
            f"{workload} exact peak reduction",
        )
        exact_persistent = finite(
            exact.get("persistent_memory_reduction_geomean"),
            f"{workload} exact persistent reduction",
        )
        final_density = 100.0 * _timed_mean(
            exact,
            "post_prune_block_density",
            f"{workload} exact",
        )
        approximate = [
            finite(
                indexed[(workload, variant)].get(
                    "vendor_speedup_geomean"
                ),
                f"{workload}/{variant} speedup",
            )
            for variant in approximate_variants
        ]
        rows.append(
            (
                f"    {display} & {exact_speed:.4f}"
                f" & {exact_peak:.3f} & {exact_persistent:.2f}"
                f" & {final_density:.3g}"
                f" & {min(approximate):.4f}--{max(approximate):.4f}"
                + r" \\"
            )
        )

    affine = [
        indexed[("affine_reversible", variant)]
        for variant in approximate_variants
    ]
    affine_speeds = [
        finite(group.get("vendor_speedup_geomean"), "affine speedup")
        for group in affine
    ]
    affine_deletions = [
        _timed_mean(
            group,
            "approximately_deleted_blocks",
            "affine tier",
        )
        for group in affine
    ]
    affine_fidelities = [
        finite(
            group.get("minimum_achieved_squared_fidelity"),
            "affine fidelity",
        )
        for group in affine
    ]
    if all(value == 0.0 for value in affine_deletions) and all(
        value == 1.0 for value in affine_fidelities
    ):
        affine_note = r"all \(F=1\), zero deletions."
    else:
        affine_note = (
            f"minimum \\(F={min(affine_fidelities):.6f}\\), "
            f"deleted blocks {min(affine_deletions):.0f}--"
            f"{max(affine_deletions):.0f}."
        )
    affine_values = "/".join(f"{value:.4f}" for value in affine_speeds)
    return "\n".join(
        [
            "% Generated by scripts/generate_fidelity_frontier_tex.py.",
            "% In-paper summary; do not edit measured values by hand.",
            r"\begin{table*}[t]",
            r"  \centering",
            r"  \footnotesize",
            r"  \setlength{\tabcolsep}{4.2pt}",
            (
                r"  \caption{Sealed exploratory q18 FP64 "
                + campaign_label
                + r" summary.  Exact"
            ),
            r"  columns report cuStateVec speedup, peak/persistent state-memory",
            r"  reduction, and final block density; the last column spans",
            r"  F99.99--F90 speedups.  The full \(6\times5\) tier matrix is",
            r"  retained as a generated artifact.  Above one favors sparse.}",
            r"  \label{tab:fidelity-smoke}",
            r"  \begin{tabular}{lrrrrr}",
            r"    \toprule",
            (
                r"    Workload & \multicolumn{3}{c}{Exact sparse}"
                r" & Final \(\rho_b\) & Budgeted \\"
            ),
            r"    \cmidrule(lr){2-4}",
            (
                r"     & Speed & Peak & Persist. & \% & speed range \\"
            ),
            r"    \midrule",
            *rows,
            r"    \midrule",
            (
                r"    \multicolumn{6}{l}{\textit{Affine F99.99/F99/F95/F90:"
                f" {affine_values}"
                r"\(\times\); "
                + affine_note
                + r"}}"
                r" \\"
            ),
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table*}",
            "",
        ]
    )


def _render_legacy_tier_matrix_artifact(summary: dict[str, Any]) -> str:
    """Render the complete 6-by-5 matrix for the companion artifact."""

    indexed = _index_groups(summary)
    projection_mode = summary.get(
        "budgeted_projection_mode", "legacy_fixed_retain"
    )
    require(
        projection_mode
        in {
            "legacy_fixed_retain",
            "fixed_scoped",
            "mass_epoch_scoped",
        },
        "summary projection mode is invalid",
    )
    campaign_label = (
        "mass-epoch/ROI v2"
        if projection_mode == "mass_epoch_scoped"
        else "fixed-interval v12"
    )

    def deleted_blocks(group: dict[str, Any], variant: str) -> str:
        if variant == "exact_sparse":
            return "--"
        timed = group.get("timed_metrics")
        require(isinstance(timed, dict), "timed metrics are missing")
        distribution = timed.get("approximately_deleted_blocks")
        require(
            isinstance(distribution, dict),
            "deletion distribution is missing",
        )
        minimum = finite(distribution.get("minimum"), "minimum deletion")
        maximum = finite(distribution.get("maximum"), "maximum deletion")
        mean = finite(distribution.get("mean"), "mean deletion")
        require(
            math.isclose(minimum, maximum, rel_tol=0.0, abs_tol=1.0e-12)
            and math.isclose(
                mean, round(mean), rel_tol=0.0, abs_tol=1.0e-12
            ),
            "smoke deletion count is not deterministic and integral",
        )
        return str(int(round(mean)))

    def cell(workload: str, variant: str) -> str:
        group = indexed[(workload, variant)]
        speed = finite(group.get("vendor_speedup_geomean"), "speedup")
        peak = finite(
            group.get("peak_memory_reduction_geomean"),
            "peak-memory reduction",
        )
        persistent = finite(
            group.get("persistent_memory_reduction_geomean"),
            "persistent-memory reduction",
        )
        fidelity = finite(
            group.get("minimum_achieved_squared_fidelity"),
            "achieved squared fidelity",
        )
        deleted = deleted_blocks(group, variant)
        timed = group.get("timed_metrics")
        require(isinstance(timed, dict), "timed metrics are missing")
        peak_density = timed.get("peak_block_density")
        final_density = timed.get("post_prune_block_density")
        require(
            isinstance(peak_density, dict)
            and isinstance(final_density, dict),
            "block-density distributions are missing",
        )
        peak_percent = 100.0 * finite(
            peak_density.get("mean"), "peak block density"
        )
        final_percent = 100.0 * finite(
            final_density.get("mean"), "final block density"
        )
        return (
            r"\shortstack{"
            f"{speed:.3f}/{peak:.2f}/{persistent:.2f}"
            r"\\"
            f"{fidelity:.6f}/{deleted}"
            r"\\"
            f"{peak_percent:.3g}/{final_percent:.3g}"
            "}"
        )

    variant_rows = (
        ("exact_sparse", "Exact"),
        ("f9999_sparse", "99.99"),
        ("f99_sparse", "99"),
        ("f95_sparse", "95"),
        ("f90_sparse", "90"),
    )
    workload_pairs = (
        (
            ("heavy_tail_monomial", "Heavy-tail"),
            ("affine_reversible", "Affine rev."),
        ),
        (
            ("fixed_hamming", "Fixed-Ham."),
            ("qaoa_ring", "QAOA ring"),
        ),
        (
            ("qft", "QFT"),
            ("random", "Random"),
        ),
    )
    subtables = []
    for pair in workload_pairs:
        rows = [
            (
                f"      {tier} & {cell(pair[0][0], variant)}"
                f" & {cell(pair[1][0], variant)}"
                + r" \\"
            )
            for variant, tier in variant_rows
        ]
        subtables.append(
            "\n".join(
                [
                    r"  \begin{minipage}[t]{0.32\textwidth}",
                    r"    \centering",
                    r"    \begin{tabular}{@{}lcc@{}}",
                    r"      \toprule",
                    (
                        f"      Tier & {pair[0][1]} & {pair[1][1]}"
                        + r" \\"
                    ),
                    r"      \midrule",
                    *rows,
                    r"      \bottomrule",
                    r"    \end{tabular}",
                    r"  \end{minipage}",
                ]
            )
        )
    return "\n".join(
        [
            "% Generated by scripts/generate_fidelity_frontier_tex.py.",
            "% Artifact-only full matrix; not input by paper/main.tex.",
            r"\begin{table*}[t]",
            r"  \centering",
            r"  \footnotesize",
            r"  \setlength{\tabcolsep}{1.6pt}",
            (
                r"  \caption{Artifact matrix for the exploratory q18 FP64 "
                + campaign_label
            ),
            r"  fidelity tiers.  Each cell",
            r"  reports three lines: cuStateVec speedup/peak-memory",
            r"  reduction/persistent-memory reduction; achieved squared",
            r"  normalized fidelity/mean deliberately deleted blocks; and",
            r"  mean peak/final block density (\%).  Above one favors sparse",
            r"  time or memory; ``--'' denotes the exact contract.}",
            subtables[0] + r"\hfill",
            subtables[1] + r"\hfill",
            subtables[2],
            r"\end{table*}",
            "",
        ]
    )


V3_VARIANT_ROWS = (
    ("vendor_dense", "cuStateVec"),
    ("exact_sparse", "Exact"),
    ("f9999_sparse", "F99.99"),
    ("f99_sparse", "F99"),
    ("f95_sparse", "F95"),
    ("f90_sparse", "F90"),
)


def _v3_campaign_caption(
    summary: dict[str, Any],
    workloads: list[dict[str, Any]],
    suite: str,
) -> tuple[str, str]:
    qubits = sorted({int(workload["qubits"]) for workload in workloads})
    geometry = (
        f"q{qubits[0]}"
        if len(qubits) == 1
        else "mixed-qubit"
    )
    suite_name = "heavy-tail" if suite == "heavy_tail" else "natural"
    if summary["paper_promotion_eligible"]:
        return (
            f"sealed production C9 {suite_name} {geometry} Jetson campaign",
            "paper-promotion eligible",
        )
    mode = "production hold" if summary["production"] else "smoke"
    return (
        (
            f"sealed non-promotable C9 {suite_name} "
            f"{geometry} Jetson {mode}"
        ),
        "exploratory pipeline validation only; not a paper result",
    )


def _v3_table_rows(
    indexed: dict[tuple[str, str], dict[str, Any]],
    workload_id: str,
    *,
    include_artifact_columns: bool,
) -> list[str]:
    rows: list[str] = []
    for variant, display in V3_VARIANT_ROWS:
        group = indexed[(workload_id, variant)]
        low, point, high = _bootstrap_interval(
            group,
            "speedup_crossed_bootstrap",
            f"{workload_id}/{variant} speedup",
        )
        reported = finite(
            group.get("vendor_speedup_geomean"),
            f"{workload_id}/{variant} speedup",
        )
        require(
            math.isclose(
                point,
                reported,
                rel_tol=1.0e-12,
                abs_tol=1.0e-12,
            ),
            f"{workload_id}/{variant} speedup estimate differs",
        )
        p50 = (
            _distribution_value(
                group, "elapsed_ns", "p50", f"{workload_id}/{variant}"
            )
            / 1.0e6
        )
        p99 = (
            _distribution_value(
                group, "elapsed_ns", "p99", f"{workload_id}/{variant}"
            )
            / 1.0e6
        )
        p999 = (
            _distribution_value(
                group, "elapsed_ns", "p99_9", f"{workload_id}/{variant}"
            )
            / 1.0e6
        )
        peak = finite(
            group.get("peak_memory_reduction_geomean"),
            f"{workload_id}/{variant} peak-memory reduction",
        )
        persistent = finite(
            group.get("persistent_memory_reduction_geomean"),
            f"{workload_id}/{variant} persistent-memory reduction",
        )
        fidelity = finite(
            group.get("minimum_achieved_squared_fidelity"),
            f"{workload_id}/{variant} fidelity",
        )
        final_density = 100.0 * _distribution_value(
            group,
            "post_prune_block_density",
            "mean",
            f"{workload_id}/{variant}",
        )
        base = (
            f"    {display} & {point:.4f} [{low:.4f}, {high:.4f}]"
            f" & {p50:.3f}/{p99:.3f}/{p999:.3f}"
            f" & {peak:.3f}/{persistent:.3f}"
            f" & {fidelity:.6f} & {final_density:.4g}"
        )
        if include_artifact_columns:
            born_tv = _accuracy_error_maximum(
                group,
                "computational_basis_probability_total_variation_distance",
                f"{workload_id}/{variant}",
            )
            z_error = _accuracy_error_maximum(
                group,
                "max_single_qubit_z_expectation_error",
                f"{workload_id}/{variant}",
            )
            hamming_error = _accuracy_error_maximum(
                group,
                "hamming_weight_expectation_error",
                f"{workload_id}/{variant}",
            )
            deleted_mean = _distribution_value(
                group,
                "approximately_deleted_blocks",
                "mean",
                f"{workload_id}/{variant}",
            )
            memory = group.get("backend_owned_requested_capacity_bytes")
            require(
                isinstance(memory, dict)
                and isinstance(memory.get("current"), dict)
                and isinstance(memory.get("peak"), dict),
                f"{workload_id}/{variant} memory distributions are missing",
            )
            current_mib = (
                finite(
                    memory["current"].get("mean"),
                    f"{workload_id}/{variant} current requested bytes",
                )
                / (1024.0 * 1024.0)
            )
            peak_mib = (
                finite(
                    memory["peak"].get("mean"),
                    f"{workload_id}/{variant} peak requested bytes",
                )
                / (1024.0 * 1024.0)
            )
            base += (
                f" & {born_tv:.3g}/{z_error:.3g}/{hamming_error:.3g}"
                f" & {deleted_mean:.2f}"
                f" & {current_mib:.3f}/{peak_mib:.3f}"
            )
        rows.append(base + r" \\")
    return rows


def _render_v3_summary_table(
    summary: dict[str, Any], *, allow_exploratory_v3: bool
) -> str:
    workloads, indexed, suite = _validate_strict_v4_summary(summary)
    _v3_namespace(
        summary,
        suite,
        allow_exploratory_v3=allow_exploratory_v3,
    )
    campaign, disposition = _v3_campaign_caption(
        summary, workloads, suite
    )
    rows: list[str] = []
    for workload in workloads:
        workload_id = str(workload["id"])
        if len(workloads) > 1:
            rows.append(
                "    "
                + rf"\multicolumn{{6}}{{l}}{{\textit{{{WORKLOAD_DISPLAY[workload_id]}}}}}"
                + r" \\"
            )
        rows.extend(
            _v3_table_rows(
                indexed,
                workload_id,
                include_artifact_columns=False,
            )
        )
    suite_label = "heavy-tail" if suite == "heavy_tail" else "natural"
    label = f"tab:fidelity-c9-{suite_label}"
    if not summary["paper_promotion_eligible"]:
        label += "-exploratory"
    return "\n".join(
        [
            "% Generated by scripts/generate_fidelity_frontier_tex.py.",
            (
                "% In-paper production summary; measured values are sealed."
                if summary["paper_promotion_eligible"]
                else (
                    "% Explicit exploratory rendering; this table must not "
                    "populate a headline claim."
                )
            ),
            r"\begin{table*}[t]",
            r"  \centering",
            r"  \footnotesize",
            r"  \setlength{\tabcolsep}{3.2pt}",
            (
                f"  \\caption{{{campaign}; {disposition}. Speedup is the "
                r"paired geometric mean over cuStateVec with a crossed-seed/"
            ),
            r"  thermal-block 95\% bootstrap interval. Latency is",
            r"  P50/P99/P99.9 in ms; memory is peak/persistent reduction;",
            r"  \(\rho_b\) is mean final block density. Above one favors",
            r"  sparse execution.}",
            f"  \\label{{{label}}}",
            r"  \resizebox{\textwidth}{!}{%",
            r"  \begin{tabular}{lrrrrr}",
            r"    \toprule",
            (
                r"    Tier & Speedup [95\% CI] & Latency P50/P99/P99.9"
                r" & Memory peak/persist. & Min. \(F\) & \(\rho_b\) (\%) \\"
            ),
            r"    \midrule",
            *rows,
            r"    \bottomrule",
            r"  \end{tabular}%",
            r"  }",
            r"\end{table*}",
            "",
        ]
    )


def render_summary_table(
    summary: dict[str, Any], *, allow_exploratory_v3: bool = False
) -> str:
    if _strict_v4(summary):
        return _render_v3_summary_table(
            summary,
            allow_exploratory_v3=allow_exploratory_v3,
        )
    _require_legacy_v1(summary)
    return _render_legacy_summary_table(summary)


def _render_v3_tier_matrix_artifact(
    summary: dict[str, Any], *, allow_exploratory_v3: bool
) -> str:
    workloads, indexed, suite = _validate_strict_v4_summary(summary)
    _v3_namespace(
        summary,
        suite,
        allow_exploratory_v3=allow_exploratory_v3,
    )
    campaign, disposition = _v3_campaign_caption(
        summary, workloads, suite
    )
    parts = [
        "% Generated by scripts/generate_fidelity_frontier_tex.py.",
        "% Artifact-only schema-v4 matrix; not input by paper/main.tex.",
    ]
    for workload in workloads:
        workload_id = str(workload["id"])
        rows = _v3_table_rows(
            indexed,
            workload_id,
            include_artifact_columns=True,
        )
        parts.extend(
            [
                r"\begin{table*}[t]",
                r"  \centering",
                r"  \scriptsize",
                r"  \setlength{\tabcolsep}{2.2pt}",
                (
                    f"  \\caption{{Artifact matrix for {campaign}, "
                    f"{WORKLOAD_DISPLAY[workload_id]}; {disposition}. "
                    r"Columns report paired speedup [95\% CI],"
                ),
                r"  P50/P99/P99.9 latency (ms), peak/persistent memory",
                r"  reduction, minimum squared fidelity, mean final block",
                r"  density, maximum Born-TV/\(Z\)-expectation/Hamming-weight",
                r"  errors, mean approximate block deletions, and mean",
                r"  current/peak backend-owned requested capacity (MiB).}",
                r"  \resizebox{\textwidth}{!}{%",
                r"  \begin{tabular}{lrrrrrrrr}",
                r"    \toprule",
                (
                    r"    Tier & Speedup [95\% CI] & Latency"
                    r" & Memory red. & Min. \(F\) & \(\rho_b\) (\%)"
                    r" & Max. TV/\(Z\)/HW & Approx. del."
                    r" & Current/peak MiB \\"
                ),
                r"    \midrule",
                *rows,
                r"    \bottomrule",
                r"  \end{tabular}%",
                r"  }",
                r"\end{table*}",
                "",
            ]
        )
    return "\n".join(parts)


def render_tier_matrix_artifact(
    summary: dict[str, Any], *, allow_exploratory_v3: bool = False
) -> str:
    if _strict_v4(summary):
        return _render_v3_tier_matrix_artifact(
            summary,
            allow_exploratory_v3=allow_exploratory_v3,
        )
    _require_legacy_v1(summary)
    return _render_legacy_tier_matrix_artifact(summary)


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table-output", type=Path, required=True)
    parser.add_argument("--artifact-output", type=Path, required=True)
    parser.add_argument(
        "--allow-exploratory-v4",
        "--allow-exploratory-v3",
        dest="allow_exploratory_v4",
        action="store_true",
        help=(
            "render non-promotable schema-v4 evidence under the separate "
            "FidelityExploratory namespace; never enables headline macros"
        ),
    )
    arguments = parser.parse_args()
    summary = load_object(arguments.summary, "summary")
    validate_evidence(summary, arguments.raw_dir)
    macros = render(
        summary,
        allow_exploratory_v3=arguments.allow_exploratory_v4,
    )
    table = render_summary_table(
        summary,
        allow_exploratory_v3=arguments.allow_exploratory_v4,
    )
    artifact = render_tier_matrix_artifact(
        summary,
        allow_exploratory_v3=arguments.allow_exploratory_v4,
    )
    atomic_write(arguments.output, macros)
    atomic_write(arguments.table_output, table)
    atomic_write(arguments.artifact_output, artifact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
