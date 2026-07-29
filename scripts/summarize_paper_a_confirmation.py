#!/usr/bin/env python3
"""Check and summarize sealed Paper-A confirmation artifacts.

The processor never upgrades an artifact's qualification.  In particular, a
clock-unlocked confirmation smoke can exercise every evidence edge while its
summary remains unsuitable for a paper performance claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Iterable


CAMPAIGN_POLICY_HISTORY = (
    "jetson-paper-a-confirmation-execution-policy-v2"
)
EXECUTION_POLICY_DIGEST_SCOPE = (
    "complete_cli_backend_execution_policy_v1"
)
SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median of empty values")
    middle = len(ordered) // 2
    return (ordered[middle] if len(ordered) % 2 else
            (ordered[middle - 1] + ordered[middle]) / 2.0)


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered or not 0.0 <= fraction <= 1.0:
        raise ValueError("invalid percentile request")
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_crossed_median(
    ratios_by_cell: dict[tuple[int, int], list[float]],
    *,
    seed: int,
    draws: int = 10000,
) -> dict[str, float | int] | None:
    """Independently resample circuit instances and thermal epochs.

    The campaign is fully crossed across those two axes.  Resampling only
    thermal epochs would treat the five circuit instances within an epoch as
    fixed and understate uncertainty over circuits.
    """

    blocks = sorted({block for block, _ in ratios_by_cell})
    instances = sorted({instance for _, instance in ratios_by_cell})
    if len(blocks) < 2 or len(instances) < 2:
        return None
    if any((block, instance) not in ratios_by_cell
           for block in blocks for instance in instances):
        raise ValueError("confirmation ratios are not fully crossed")
    generator = random.Random(seed)
    replicates: list[float] = []
    for _ in range(draws):
        sampled_blocks = [generator.choice(blocks) for _ in blocks]
        sampled_instances = [
            generator.choice(instances) for _ in instances
        ]
        values: list[float] = []
        for block in sampled_blocks:
            for instance in sampled_instances:
                values.extend(ratios_by_cell[(block, instance)])
        replicates.append(median(values))
    return {
        "method": "crossed_thermal_block_instance_nonparametric_bootstrap",
        "draws": draws,
        "ci95_low": percentile(replicates, 0.025),
        "ci95_high": percentile(replicates, 0.975),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _structural_zero_evidence(
    evidence: dict[str, Any], *, context: str
) -> tuple[int | None, int | None]:
    """Accept frozen legacy evidence or authoritative backend counters."""

    status = evidence.get("structural_false_zero_measurement")
    decisions = evidence.get("structural_zero_decisions")
    false_zeros = evidence.get("structural_false_zero_events")
    authority = evidence.get("structural_zero_authority")
    if status == "not_measured_by_final_state_export":
        _require(
            decisions is None and false_zeros is None and authority is None,
            f"{context}: legacy export manufactured structural evidence",
        )
        return None, None
    _require(
        isinstance(decisions, int)
        and not isinstance(decisions, bool)
        and decisions >= 0
        and false_zeros == 0,
        f"{context}: invalid backend structural-zero counters",
    )
    if authority == "exact_candidate_payload_witness":
        _require(
            status
            == (
                "backend_internal_prepublication_"
                "exact_candidate_payload_witness"
            ),
            f"{context}: exact structural authority has ambiguous status",
        )
    else:
        _require(
            authority == "not_applicable"
            and decisions == 0
            and status == "not_applicable_no_structural_zero_deletion",
            f"{context}: non-applicable backend fabricated deletion",
        )
    return decisions, false_zeros


def mean(values: Iterable[float]) -> float:
    checked = list(values)
    if not checked:
        raise ValueError("mean of empty values")
    return math.fsum(checked) / len(checked)


def _nonnegative_integer(value: Any, label: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{label} is invalid",
    )
    return int(value)


def _finite_number(value: Any, label: str, *, minimum: float = 0.0) -> float:
    _require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label} is invalid",
    )
    return float(value)


def _unavailable(reason: str) -> dict[str, Any]:
    return {"availability": "unavailable", "reason": reason}


def _validate_schema_two_manifest(manifest: dict[str, Any]) -> None:
    _require(
        manifest.get("correctness_replay_records") == manifest.get("records"),
        "schema-2 manifest correctness replay coverage is incomplete",
    )
    _require(
        manifest.get("support_trace_replay_records") == manifest.get("records"),
        "schema-2 manifest support-trace replay coverage is incomplete",
    )
    for key in ("timed_trace_policy", "correctness_replay_trace_policy"):
        policy = manifest.get(key)
        _require(isinstance(policy, dict), f"{key} is missing")
        _require(
            policy.get("trace_orbit_activity") is False
            and policy.get("trace_nonzero_amplitudes") is False,
            f"{key} is not trace-off",
        )
    trace_policy = manifest.get("timer_external_trace_replay_policy")
    _require(
        isinstance(trace_policy, dict)
        and trace_policy.get("trace_orbit_activity") is True
        and trace_policy.get("trace_nonzero_amplitudes") is True,
        "support-trace replay policy is not fully instrumented",
    )
    _require(
        manifest.get("support_trace_execution_path_equivalent_to_timed") is False,
        "support-trace replay cannot be execution-path equivalent to timed",
    )
    _require(
        manifest.get("support_trace_timing_claim_eligible") is False,
        "support-trace replay cannot be timing-claim eligible",
    )


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _validate_schema_three_policy(
    records: list[dict[str, Any]], manifest: dict[str, Any]
) -> None:
    """Reject pre-policy-seal records and cross-policy checkpoint mixtures."""

    _validate_schema_two_manifest(manifest)
    campaign_digest = manifest.get("campaign_policy_digest")
    _require(
        manifest.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
        and isinstance(campaign_digest, str)
        and SHA256_DIGEST_RE.fullmatch(campaign_digest) is not None,
        "schema-3 campaign policy seal is invalid",
    )
    inventory: set[tuple[str, str, int, str]] = set()
    for item in records:
        variant = item.get("variant")
        _require(
            variant in {"dense", "certificate"},
            "schema-3 policy variant is invalid",
        )
        _require(
            item.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest") == campaign_digest,
            "schema-3 record belongs to a different campaign policy",
        )
        expected_diagonal = variant == "certificate"
        for role, key in (
            ("timed", "timed"),
            ("correctness_replay", "replay"),
            ("support_trace_replay", "trace_replay"),
        ):
            execution = item.get(key)
            _require(
                isinstance(execution, dict),
                f"schema-3 {role} execution is missing",
            )
            digest = execution.get("execution_policy_digest")
            block_bits = execution.get("block_bits")
            _require(
                execution.get("external_diagonal_support_fast_path")
                is expected_diagonal
                and isinstance(digest, str)
                and SHA256_DIGEST_RE.fullmatch(digest) is not None
                and execution.get("execution_policy_digest_algorithm")
                == "sha256"
                and execution.get("execution_policy_digest_scope")
                == EXECUTION_POLICY_DIGEST_SCOPE
                and isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and block_bits >= 0,
                f"schema-3 {role} execution policy seal is invalid",
            )
            root_commits = execution.get(
                "external_diagonal_support_fast_path_commits"
            )
            root_direct_commits = execution.get(
                "external_all_active_direct_commits"
            )
            traces = execution.get("gate_traces")
            _require(
                isinstance(root_commits, int)
                and not isinstance(root_commits, bool)
                and root_commits >= 0
                and isinstance(root_direct_commits, int)
                and not isinstance(root_direct_commits, bool)
                and root_direct_commits >= 0
                and isinstance(traces, list),
                f"schema-3 {role} diagonal counters are invalid",
            )
            trace_commits = 0
            trace_direct_commits = 0
            for trace in traces:
                _require(
                    isinstance(trace, dict)
                    and isinstance(
                        trace.get(
                            "external_diagonal_support_fast_path_commits"
                        ),
                        int,
                    )
                    and not isinstance(
                        trace.get(
                            "external_diagonal_support_fast_path_commits"
                        ),
                        bool,
                    )
                    and trace[
                        "external_diagonal_support_fast_path_commits"
                    ]
                    in {0, 1},
                    f"schema-3 {role} gate diagonal counter is invalid",
                )
                gate_diagonal_commits = trace[
                    "external_diagonal_support_fast_path_commits"
                ]
                gate_direct_commits = trace.get(
                    "external_all_active_direct_commits"
                )
                _require(
                    isinstance(gate_direct_commits, int)
                    and not isinstance(gate_direct_commits, bool)
                    and gate_direct_commits in {0, 1}
                    and gate_direct_commits + gate_diagonal_commits <= 1,
                    f"schema-3 {role} external fast paths overlap",
                )
                trace_commits += gate_diagonal_commits
                trace_direct_commits += gate_direct_commits
            _require(
                trace_commits == root_commits
                and trace_direct_commits == root_direct_commits
                and root_commits + root_direct_commits <= len(traces)
                and (expected_diagonal or root_commits == 0),
                f"schema-3 {role} trace/root diagonal counters differ",
            )
            inventory.add((str(variant), role, block_bits, digest))
        _require(
            item["timed"].get("execution_policy_digest")
            == item["replay"].get("execution_policy_digest")
            and item["timed"].get("execution_policy_digest")
            != item["trace_replay"].get("execution_policy_digest"),
            "schema-3 invocation roles have mixed execution policies",
        )
    normalized = [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "execution_policy_digest": digest,
        }
        for variant, role, block_bits, digest in sorted(inventory)
    ]
    _require(
        manifest.get("execution_policy_digest_inventory") == normalized
        and manifest.get("execution_policy_digest_inventory_sha256")
        == hashlib.sha256(_canonical_bytes(normalized)).hexdigest(),
        "schema-3 execution policy inventory differs",
    )
    expected_binding = "sha256:" + hashlib.sha256(
        _canonical_bytes(
            {
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": campaign_digest,
                "execution_policy_digest_inventory": normalized,
            }
        )
    ).hexdigest()
    _require(
        manifest.get("campaign_execution_policy_binding_digest")
        == expected_binding,
        "schema-3 campaign/execution policy binding differs",
    )


def _validate_trace_policy(
    execution: dict[str, Any], *, context: str, traced: bool,
) -> None:
    _require(
        execution.get("trace_orbit_activity") is traced,
        f"{context}: orbit trace role is confused",
    )
    _require(
        execution.get("trace_nonzero_amplitudes") is traced,
        f"{context}: nonzero-amplitude trace role is confused",
    )


def _execution_sample(
    execution: dict[str, Any],
    *,
    context: str,
    strict: bool,
) -> dict[str, Any] | None:
    """Extract trace-off state and memory data without inventing old fields."""

    traces = execution.get("gate_traces")
    if traces is None and not strict:
        return None
    _require(isinstance(traces, list), f"{context}: gate traces are missing")
    gates_applied = execution.get("gates_applied")
    if gates_applied is not None:
        _require(
            _nonnegative_integer(gates_applied, f"{context}: gates_applied")
            == len(traces),
            f"{context}: gate trace cardinality mismatch",
        )
    qubits = execution.get("qubits")
    block_bits = execution.get("block_bits")
    if (qubits is None or block_bits is None) and not strict:
        return None
    qubits_value = _nonnegative_integer(qubits, f"{context}: qubits")
    block_bits_value = _nonnegative_integer(
        block_bits, f"{context}: block_bits"
    )
    _require(
        0 <= block_bits_value <= qubits_value < 64,
        f"{context}: invalid state geometry",
    )
    logical_blocks = 1 << (qubits_value - block_bits_value)

    block_densities: list[float] = []
    candidate_zero_ratios: list[float] = []
    candidate_blocks_total = 0
    survivor_blocks_total = 0
    candidate_field_count = 0
    persistent_bytes: int | None = None
    for index, trace in enumerate(traces):
        _require(isinstance(trace, dict), f"{context}: malformed gate trace")
        active_blocks = _nonnegative_integer(
            trace.get("active_blocks"),
            f"{context}: trace {index} active_blocks",
        )
        _require(
            active_blocks <= logical_blocks,
            f"{context}: trace {index} active blocks exceed geometry",
        )
        block_densities.append(active_blocks / logical_blocks)
        persistent_bytes = _nonnegative_integer(
            trace.get("allocated_bytes"),
            f"{context}: trace {index} allocated_bytes",
        )
        if "candidate_blocks" not in trace:
            continue
        candidate_field_count += 1
        candidate_blocks = _nonnegative_integer(
            trace["candidate_blocks"],
            f"{context}: trace {index} candidate_blocks",
        )
        if (
            candidate_blocks == 0
            or trace.get("support_proof") != "post_gate_exact_reduction"
        ):
            continue
        _require(
            active_blocks <= candidate_blocks,
            f"{context}: trace {index} survivors exceed candidates",
        )
        candidate_blocks_total += candidate_blocks
        survivor_blocks_total += active_blocks
        candidate_zero_ratios.append(
            (candidate_blocks - active_blocks) / candidate_blocks
        )
    _require(
        candidate_field_count in {0, len(traces)},
        f"{context}: candidate_blocks is only partially recorded",
    )

    peak_value = execution.get("peak_allocated_bytes")
    peak_bytes = (
        None
        if peak_value is None and not strict
        else _nonnegative_integer(peak_value, f"{context}: peak_allocated_bytes")
    )
    return {
        "block_densities": block_densities,
        "final_block_density": (
            block_densities[-1] if block_densities else None
        ),
        "peak_bytes": peak_bytes,
        "persistent_bytes": persistent_bytes,
        "candidate_field_recorded": candidate_field_count == len(traces),
        "candidate_blocks": candidate_blocks_total,
        "survivor_blocks": survivor_blocks_total,
        "candidate_zero_ratios": candidate_zero_ratios,
    }


def _aggregate_trace_off_samples(
    samples: list[dict[str, Any] | None],
    *,
    role: str,
    timing_claim_eligible: bool,
) -> dict[str, Any]:
    if not samples or all(sample is None for sample in samples):
        return {
            "execution_role": role,
            "timing_claim_eligible": timing_claim_eligible,
            **_unavailable("trace fields were not recorded"),
        }
    _require(
        all(sample is not None for sample in samples),
        f"{role}: trace evidence is only partially available",
    )
    checked = [sample for sample in samples if sample is not None]
    densities = [
        value for sample in checked for value in sample["block_densities"]
    ]
    finals = [
        sample["final_block_density"]
        for sample in checked
        if sample["final_block_density"] is not None
    ]
    block_density = (
        {
            "availability": "available",
            "gate_trace_samples": len(densities),
            "record_count": len(checked),
            "mean_block_density": mean(densities),
            "mean_final_block_density": mean(finals),
            "max_block_density": max(densities),
        }
        if densities and len(finals) == len(checked)
        else _unavailable("no post-gate block-density samples")
    )

    peaks = [sample["peak_bytes"] for sample in checked]
    persistents = [sample["persistent_bytes"] for sample in checked]
    memory = (
        {
            "availability": "available",
            "record_count": len(checked),
            "persistent_definition":
                "allocated_bytes in the final gate trace for this role",
            "mean_peak_allocated_bytes": mean(float(value) for value in peaks),
            "median_peak_allocated_bytes": median(
                float(value) for value in peaks
            ),
            "max_peak_allocated_bytes": max(peaks),
            "mean_persistent_allocated_bytes": mean(
                float(value) for value in persistents
            ),
            "median_persistent_allocated_bytes": median(
                float(value) for value in persistents
            ),
            "max_persistent_allocated_bytes": max(persistents),
        }
        if all(value is not None for value in peaks)
        and all(value is not None for value in persistents)
        else _unavailable("peak or final persistent allocation was not recorded")
    )

    candidate_recorded = all(
        sample["candidate_field_recorded"] for sample in checked
    )
    candidate_ratios = [
        ratio
        for sample in checked
        for ratio in sample["candidate_zero_ratios"]
    ]
    candidate_blocks = sum(sample["candidate_blocks"] for sample in checked)
    survivor_blocks = sum(sample["survivor_blocks"] for sample in checked)
    if not candidate_recorded:
        candidate_survivor = _unavailable(
            "candidate_blocks was not recorded by this artifact version"
        )
    elif not candidate_ratios or candidate_blocks == 0:
        candidate_survivor = _unavailable(
            "no exact post-reduction candidate-block samples"
        )
    else:
        candidate_survivor = {
            "availability": "available",
            "gate_trace_samples": len(candidate_ratios),
            "candidate_blocks": candidate_blocks,
            "survivor_blocks": survivor_blocks,
            "zero_candidate_blocks": candidate_blocks - survivor_blocks,
            "weighted_zero_candidate_ratio":
                (candidate_blocks - survivor_blocks) / candidate_blocks,
            "mean_gate_zero_candidate_ratio": mean(candidate_ratios),
            "max_gate_zero_candidate_ratio": max(candidate_ratios),
            "authority": "post_gate_exact_reduction_only",
        }
    return {
        "availability": "available",
        "execution_role": role,
        "timing_claim_eligible": timing_claim_eligible,
        "block_density": block_density,
        "memory": memory,
        "candidate_survivor": candidate_survivor,
    }


def _support_trace_sample(
    execution: dict[str, Any], *, context: str,
) -> dict[str, Any]:
    traces = execution.get("gate_traces")
    _require(isinstance(traces, list), f"{context}: gate traces are missing")
    _require(
        _nonnegative_integer(
            execution.get("gates_applied"), f"{context}: gates_applied"
        )
        == len(traces),
        f"{context}: gate trace cardinality mismatch",
    )
    qubits = _nonnegative_integer(execution.get("qubits"), f"{context}: qubits")
    _require(0 < qubits < 64, f"{context}: invalid qubit count")
    state_size = 1 << qubits
    amplitudes: list[float] = []
    skipped = 0
    eligible = 0
    traced_orbit_gates = 0
    for index, trace in enumerate(traces):
        _require(isinstance(trace, dict), f"{context}: malformed gate trace")
        nonzero = _nonnegative_integer(
            trace.get("nonzero_amplitudes"),
            f"{context}: trace {index} nonzero_amplitudes",
        )
        _require(
            nonzero <= state_size,
            f"{context}: trace {index} amplitudes exceed geometry",
        )
        amplitudes.append(nonzero / state_size)
        traced = trace.get("orbit_activity_traced")
        _require(
            isinstance(traced, bool),
            f"{context}: trace {index} orbit trace status is missing",
        )
        if not traced:
            continue
        gate_eligible = _nonnegative_integer(
            trace.get("eligible_orbits"),
            f"{context}: trace {index} eligible_orbits",
        )
        gate_skipped = _nonnegative_integer(
            trace.get("skipped_zero_orbits"),
            f"{context}: trace {index} skipped_zero_orbits",
        )
        _require(
            gate_skipped <= gate_eligible,
            f"{context}: trace {index} skipped orbits exceed eligible orbits",
        )
        eligible += gate_eligible
        skipped += gate_skipped
        traced_orbit_gates += 1
    return {
        "amplitude_densities": amplitudes,
        "final_amplitude_density": amplitudes[-1] if amplitudes else None,
        "eligible_orbits": eligible,
        "skipped_orbits": skipped,
        "traced_orbit_gates": traced_orbit_gates,
    }


def _aggregate_support_trace_samples(
    samples: list[dict[str, Any] | None],
) -> dict[str, Any]:
    base = {
        "execution_role": "instrumented_support_evolution_only",
        "execution_path_equivalent_to_timed": False,
        "timing_claim_eligible": False,
    }
    if not samples or all(sample is None for sample in samples):
        return {**base, **_unavailable("support-trace replay was not recorded")}
    _require(
        all(sample is not None for sample in samples),
        "support-trace replay evidence is only partially available",
    )
    checked = [sample for sample in samples if sample is not None]
    densities = [
        value for sample in checked for value in sample["amplitude_densities"]
    ]
    finals = [
        sample["final_amplitude_density"]
        for sample in checked
        if sample["final_amplitude_density"] is not None
    ]
    amplitude_density = (
        {
            "availability": "available",
            "gate_trace_samples": len(densities),
            "record_count": len(checked),
            "mean_amplitude_density": mean(densities),
            "mean_final_amplitude_density": mean(finals),
            "max_amplitude_density": max(densities),
        }
        if densities and len(finals) == len(checked)
        else _unavailable("no nonzero-amplitude samples")
    )
    eligible = sum(sample["eligible_orbits"] for sample in checked)
    skipped = sum(sample["skipped_orbits"] for sample in checked)
    traced_gates = sum(sample["traced_orbit_gates"] for sample in checked)
    orbit_skipping = (
        {
            "availability": "available",
            "gate_trace_samples": traced_gates,
            "eligible_orbits": eligible,
            "skipped_zero_orbits": skipped,
            "skipped_over_eligible_orbit_ratio": skipped / eligible,
        }
        if traced_gates > 0 and eligible > 0
        else _unavailable("backend emitted no traced eligible orbits")
    )
    return {
        **base,
        "availability": "available",
        "amplitude_density": amplitude_density,
        "orbit_skipping": orbit_skipping,
    }


def _add_paired_memory_ratios(
    aggregate: dict[str, Any],
    ratios: list[tuple[float, float]],
) -> None:
    memory = aggregate.get("memory")
    if not isinstance(memory, dict) or memory.get("availability") != "available":
        return
    if not ratios:
        memory["paired_dense_ratios"] = _unavailable(
            "no complete paired dense memory samples"
        )
        return
    peak_ratios = [peak for peak, _ in ratios]
    persistent_ratios = [persistent for _, persistent in ratios]
    memory["paired_dense_ratios"] = {
        "availability": "available",
        "paired_records": len(ratios),
        "variant_over_dense_peak_median": median(peak_ratios),
        "variant_over_dense_persistent_median": median(persistent_ratios),
        "dense_over_variant_peak_median": median(
            1.0 / value for value in peak_ratios
        ),
        "dense_over_variant_persistent_median": median(
            1.0 / value for value in persistent_ratios
        ),
    }


def summarize(
    records: list[dict[str, Any]], manifest: dict[str, Any]
) -> dict[str, Any]:
    _require(manifest.get("experiment") == "jetson-paper-a-confirmation",
             "unexpected confirmation manifest")
    _require(
        manifest.get("records") == len(records),
        "manifest record count mismatch",
    )
    source_qualification = manifest.get("qualification")
    _require(source_qualification in {"claim_eligible", "exploratory_only"},
             "invalid source qualification")
    manifest_schema = manifest.get("schema_version")
    _require(
        manifest_schema is None
        or (
            isinstance(manifest_schema, int)
            and not isinstance(manifest_schema, bool)
            and manifest_schema in {1, 2, 3}
        ),
        "unsupported confirmation manifest schema",
    )
    schema_two = manifest_schema in {2, 3}
    if manifest_schema == 2:
        _validate_schema_two_manifest(manifest)
    elif manifest_schema == 3:
        _validate_schema_three_policy(records, manifest)

    pairs: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        _require(record.get("qualification") == source_qualification,
                 "record qualification differs from manifest")
        pair_id = record.get("pair_id")
        _require(isinstance(pair_id, str) and pair_id, "pair ID is missing")
        pairs.setdefault(pair_id, []).append(record)

    ratios_by_family: dict[str, list[tuple[int, int, float]]] = {}
    elapsed_ratios_by_family: dict[str, list[tuple[int, int, float]]] = {}
    grouped_records: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = {}
    execution_samples: dict[
        tuple[str, str, str], dict[str, Any] | None
    ] = {}
    support_samples: dict[tuple[str, str], dict[str, Any] | None] = {}
    relative_l2_values: list[float] = []
    fidelity_values: list[float] = []
    norm_drift_values: list[float] = []
    structural_zero_decisions = 0
    structural_false_zero_events = 0
    structural_zero_measured = True
    for pair_id, members in pairs.items():
        _require(len(members) == 2, f"{pair_id}: pair does not have two members")
        variants = {member.get("variant"): member for member in members}
        _require(set(variants) == {"dense", "certificate"},
                 f"{pair_id}: expected dense/certificate pair")
        dense, certificate = variants["dense"], variants["certificate"]
        invariant_fields = (
            "family", "instance_seed", "layout_seed", "system_replicate",
            "thermal_block", "effective_seed",
        )
        for field in invariant_fields:
            _require(dense.get(field) == certificate.get(field),
                     f"{pair_id}: paired context differs in {field}")
        dense_timed, certificate_timed = dense.get("timed"), certificate.get("timed")
        _require(isinstance(dense_timed, dict) and isinstance(certificate_timed, dict),
                 f"{pair_id}: timed evidence is missing")
        _require(dense_timed.get("circuit_semantic_digest") ==
                 certificate_timed.get("circuit_semantic_digest"),
                 f"{pair_id}: paired circuit semantics differ")
        if schema_two:
            _validate_trace_policy(
                dense_timed, context=f"{pair_id}: dense timed", traced=False
            )
            _validate_trace_policy(
                certificate_timed,
                context=f"{pair_id}: certificate timed",
                traced=False,
            )
        dense_replay = dense.get("replay_evidence")
        certificate_replay = certificate.get("replay_evidence")
        _require(isinstance(dense_replay, dict) and
                 isinstance(certificate_replay, dict),
                 f"{pair_id}: replay evidence is missing")
        for field in (
            "circuit_semantic_digest", "exact_support_digest",
            "exact_support_amplitudes", "final_state_amplitudes",
        ):
            _require(dense_replay.get(field) == certificate_replay.get(field),
                     f"{pair_id}: replay evidence differs in {field}")
        for role, evidence in (
            ("dense", dense_replay),
            ("certificate", certificate_replay),
        ):
            for field, destination in (
                ("relative_l2", relative_l2_values),
                ("fidelity", fidelity_values),
                ("norm_drift", norm_drift_values),
            ):
                value = evidence.get(field)
                _require(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value)),
                    f"{pair_id}: {role} replay {field} is invalid",
                )
                destination.append(float(value))
            decisions, false_zeros = _structural_zero_evidence(
                evidence, context=f"{pair_id}: {role} replay"
            )
            if decisions is None or false_zeros is None:
                structural_zero_measured = False
            else:
                structural_zero_decisions += decisions
                structural_false_zero_events += false_zeros
        dense_ns = dense_timed.get("backend_timed_region_ns")
        certificate_ns = certificate_timed.get("backend_timed_region_ns")
        _require(isinstance(dense_ns, (int, float)) and dense_ns > 0
                 and isinstance(certificate_ns, (int, float)) and certificate_ns > 0,
                 f"{pair_id}: invalid timed-region duration")
        dense_elapsed_ns = dense_timed.get("elapsed_ns")
        certificate_elapsed_ns = certificate_timed.get("elapsed_ns")
        _require(
            isinstance(dense_elapsed_ns, (int, float))
            and not isinstance(dense_elapsed_ns, bool)
            and math.isfinite(float(dense_elapsed_ns))
            and float(dense_elapsed_ns) > 0.0
            and isinstance(certificate_elapsed_ns, (int, float))
            and not isinstance(certificate_elapsed_ns, bool)
            and math.isfinite(float(certificate_elapsed_ns))
            and float(certificate_elapsed_ns) > 0.0,
            f"{pair_id}: invalid complete-circuit elapsed duration",
        )
        family = dense.get("family")
        block = dense.get("thermal_block")
        instance = dense.get("instance_seed")
        _require(
            isinstance(family, str)
            and isinstance(block, int)
            and not isinstance(block, bool)
            and isinstance(instance, int)
            and not isinstance(instance, bool),
            f"{pair_id}: family, thermal block, or instance is invalid",
        )
        ratios_by_family.setdefault(family, []).append(
            (block, instance, float(dense_ns) / float(certificate_ns))
        )
        elapsed_ratios_by_family.setdefault(family, []).append(
            (
                block,
                instance,
                float(dense_elapsed_ns) / float(certificate_elapsed_ns),
            )
        )
        for variant, member in variants.items():
            grouped_records.setdefault((family, str(variant)), []).append(
                (pair_id, member)
            )
            timed_execution = member.get("timed")
            _require(
                isinstance(timed_execution, dict),
                f"{pair_id}: {variant} timed execution is missing",
            )
            correctness_execution = member.get("replay")
            trace_execution = member.get("trace_replay")
            if schema_two:
                _require(
                    isinstance(correctness_execution, dict),
                    f"{pair_id}: {variant} correctness replay is missing",
                )
                _require(
                    isinstance(trace_execution, dict),
                    f"{pair_id}: {variant} support-trace replay is missing",
                )
                _require(
                    member.get("replay_execution_role")
                    == "timer_external_correctness_and_final_state_evidence"
                    and member.get("replay_trace_policy_matches_timed") is True
                    and member.get("replay_timing_claim_eligible") is False,
                    f"{pair_id}: {variant} correctness replay role is confused",
                )
                _require(
                    member.get("trace_replay_execution_role")
                    == "instrumented_support_evolution_only"
                    and member.get(
                        "trace_replay_execution_path_equivalent_to_timed"
                    ) is False
                    and member.get("trace_replay_timing_claim_eligible") is False,
                    f"{pair_id}: {variant} support-trace replay role is confused",
                )
                _validate_trace_policy(
                    correctness_execution,
                    context=f"{pair_id}: {variant} correctness replay",
                    traced=False,
                )
                _validate_trace_policy(
                    trace_execution,
                    context=f"{pair_id}: {variant} support-trace replay",
                    traced=True,
                )
                expected_planner = variant == "certificate"
                expected_wire_layout = (
                    "planned" if variant == "certificate" else "identity"
                )
                for execution_role, execution in (
                    ("timed", timed_execution),
                    ("correctness replay", correctness_execution),
                    ("support-trace replay", trace_execution),
                ):
                    _require(
                        execution.get("active_id_orbit_planner")
                        is expected_planner,
                        f"{pair_id}: {variant} {execution_role} planner policy "
                        "mismatch",
                    )
                    if execution.get("wire_layout") is not None:
                        _require(
                            execution.get("wire_layout")
                            == expected_wire_layout,
                            f"{pair_id}: {variant} {execution_role} "
                            "wire-layout policy mismatch",
                        )
                    _require(
                        execution.get("circuit_semantic_digest")
                        == timed_execution.get("circuit_semantic_digest"),
                        f"{pair_id}: {variant} {execution_role} circuit "
                        "semantics differ",
                    )
                trace_evidence = member.get("trace_replay_evidence")
                _require(
                    isinstance(trace_evidence, dict),
                    f"{pair_id}: {variant} support-trace evidence is missing",
                )
                for field in (
                    "circuit_semantic_digest",
                    "exact_support_digest",
                    "exact_support_amplitudes",
                    "final_state_amplitudes",
                ):
                    _require(
                        trace_evidence.get(field)
                        == member["replay_evidence"].get(field),
                        f"{pair_id}: {variant} correctness/support trace "
                        f"differs in {field}",
                    )

            execution_samples[(pair_id, str(variant), "timed")] = (
                _execution_sample(
                    timed_execution,
                    context=f"{pair_id}: {variant} timed",
                    strict=schema_two,
                )
            )
            execution_samples[(pair_id, str(variant), "correctness_replay")] = (
                _execution_sample(
                    correctness_execution,
                    context=f"{pair_id}: {variant} correctness replay",
                    strict=schema_two,
                )
                if isinstance(correctness_execution, dict)
                else None
            )
            support_samples[(pair_id, str(variant))] = (
                _support_trace_sample(
                    trace_execution,
                    context=f"{pair_id}: {variant} support-trace replay",
                )
                if isinstance(trace_execution, dict)
                else None
            )

    families: list[dict[str, Any]] = []
    promotion_reasons: list[str] = []
    for family, entries in sorted(ratios_by_family.items()):
        by_cell: dict[tuple[int, int], list[float]] = {}
        for block, instance, ratio in entries:
            by_cell.setdefault((block, instance), []).append(ratio)
        blocks = sorted({block for block, _ in by_cell})
        instances = sorted({instance for _, instance in by_cell})
        bootstrap = bootstrap_crossed_median(
            by_cell,
            seed=int.from_bytes(
                hashlib.sha256(family.encode()).digest()[:8], "big"
            ),
        )
        elapsed_entries = elapsed_ratios_by_family.get(family)
        _require(
            isinstance(elapsed_entries, list)
            and len(elapsed_entries) == len(entries),
            f"{family}: incomplete complete-circuit elapsed ratios",
        )
        elapsed_by_cell: dict[tuple[int, int], list[float]] = {}
        for block, instance, ratio in elapsed_entries:
            elapsed_by_cell.setdefault((block, instance), []).append(ratio)
        elapsed_bootstrap = bootstrap_crossed_median(
            elapsed_by_cell,
            seed=int.from_bytes(
                hashlib.sha256(
                    f"{family}:complete-circuit-elapsed".encode()
                ).digest()[:8],
                "big",
            ),
        )
        if len(blocks) < 5:
            promotion_reasons.append(f"{family}: fewer than five thermal blocks")
        if len(instances) < 5:
            promotion_reasons.append(f"{family}: fewer than five circuit instances")
        variant_evidence: list[dict[str, Any]] = []
        for variant in ("dense", "certificate"):
            members = grouped_records.get((family, variant), [])
            timed_aggregate = _aggregate_trace_off_samples(
                [
                    execution_samples[(pair_id, variant, "timed")]
                    for pair_id, _ in members
                ],
                role="timed_trace_off",
                timing_claim_eligible=source_qualification == "claim_eligible",
            )
            correctness_aggregate = _aggregate_trace_off_samples(
                [
                    execution_samples[
                        (pair_id, variant, "correctness_replay")
                    ]
                    for pair_id, _ in members
                ],
                role="correctness_replay_trace_off",
                timing_claim_eligible=False,
            )
            for role, aggregate in (
                ("timed", timed_aggregate),
                ("correctness_replay", correctness_aggregate),
            ):
                memory_ratios: list[tuple[float, float]] = []
                for pair_id, _ in members:
                    sample = execution_samples[(pair_id, variant, role)]
                    dense_sample = execution_samples[(pair_id, "dense", role)]
                    if sample is None or dense_sample is None:
                        continue
                    peak = sample["peak_bytes"]
                    dense_peak = dense_sample["peak_bytes"]
                    persistent = sample["persistent_bytes"]
                    dense_persistent = dense_sample["persistent_bytes"]
                    if (
                        peak is None
                        or dense_peak is None
                        or persistent is None
                        or dense_persistent is None
                    ):
                        continue
                    _require(
                        peak > 0
                        and dense_peak > 0
                        and persistent > 0
                        and dense_persistent > 0,
                        f"{pair_id}: {role} memory ratio has a zero "
                        "denominator or numerator",
                    )
                    memory_ratios.append(
                        (
                            float(peak) / float(dense_peak),
                            float(persistent) / float(dense_persistent),
                        )
                    )
                _add_paired_memory_ratios(aggregate, memory_ratios)
            variant_evidence.append({
                "variant": variant,
                "record_count": len(members),
                "trace_off_evidence": {
                    "timed": timed_aggregate,
                    "correctness_replay": correctness_aggregate,
                },
                "support_trace_replay": _aggregate_support_trace_samples(
                    [
                        support_samples[(pair_id, variant)]
                        for pair_id, _ in members
                    ]
                ),
            })
        families.append({
            "family": family,
            "paired_records": len(entries),
            "thermal_blocks": blocks,
            "instance_seeds": instances,
            "paired_performance": {
                "complete_circuit_elapsed_ns": {
                    "dense_over_certificate_median": median(
                        ratio for _, _, ratio in elapsed_entries
                    ),
                    "crossed_bootstrap": elapsed_bootstrap,
                    "scope": (
                        "timed.elapsed_ns: complete gate sequence and "
                        "finalization; parsing, trace collection, export, "
                        "and correctness replay excluded"
                    ),
                },
                "backend_timed_region_ns": {
                    "dense_over_certificate_median": median(
                        ratio for _, _, ratio in entries
                    ),
                    "crossed_bootstrap": bootstrap,
                    "scope": "timed.backend_timed_region_ns",
                },
            },
            # Legacy backend-region fields retained for existing artifact
            # consumers.  Paper runtime claims must use paired_performance/
            # complete_circuit_elapsed_ns instead.
            "dense_over_certificate_median": median(
                ratio for _, _, ratio in entries
            ),
            "crossed_bootstrap": bootstrap,
            # Compatibility alias for existing artifact consumers.  The
            # method field explicitly identifies the corrected two-axis CI.
            "thermal_block_bootstrap": bootstrap,
            "variants": variant_evidence,
        })
    if source_qualification != "claim_eligible":
        promotion_reasons.append("source artifact is not claim_eligible")
    return {
        "schema_version": 2,
        "experiment": "jetson-paper-a-confirmation-summary",
        "qualification": source_qualification,
        "promotion_eligible": not promotion_reasons,
        "promotion_blockers": promotion_reasons,
        "pair_count": len(pairs),
        "evidence_roles": {
            "timed": {
                "trace_policy": "trace_off",
                "timing_claim_eligible":
                    source_qualification == "claim_eligible",
                "provides": [
                    "paired_performance",
                    "block_density",
                    "peak_and_final_persistent_memory",
                    "candidate_survivor_counts_when_recorded",
                ],
            },
            "correctness_replay": {
                "trace_policy": "trace_off",
                "timing_claim_eligible": False,
                "provides": [
                    "final_state_correctness",
                    "block_density",
                    "peak_and_final_persistent_memory",
                    "candidate_survivor_counts_when_recorded",
                ],
            },
            "support_trace_replay": {
                "trace_policy": "orbit_and_nonzero_amplitude_trace_on",
                "execution_path_equivalent_to_timed": False,
                "timing_claim_eligible": False,
                "provides": [
                    "amplitude_density",
                    "skipped_over_eligible_orbit_ratio",
                ],
            },
        },
        "correctness": {
            "replay_records": len(relative_l2_values),
            "maximum_relative_l2": max(relative_l2_values),
            "minimum_fidelity": min(fidelity_values),
            "maximum_norm_drift": max(norm_drift_values),
            "paired_exact_support_digest_matches": len(pairs),
            "structural_zero_decisions": (
                structural_zero_decisions
                if structural_zero_measured
                else None
            ),
            "structural_false_zero_events": (
                structural_false_zero_events
                if structural_zero_measured
                else None
            ),
            "structural_false_zero_measurement": (
                "backend_internal_prepublication_"
                "exact_candidate_payload_witness"
                if structural_zero_measured
                else "not_measured_by_final_state_export"
            ),
        },
        "families": families,
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.records.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    _require(
        isinstance(records, list)
        and all(isinstance(row, dict) for row in records),
        "records must be an array of objects",
    )
    _require(manifest.get("records_sha256") == sha256(args.records),
             "manifest does not bind records SHA-256")
    summary = summarize(records, manifest)
    summary["source"] = {
        "records_sha256": manifest["records_sha256"],
        "manifest_records": manifest["records"],
        "manifest_sha256": sha256(args.manifest),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, summary)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
