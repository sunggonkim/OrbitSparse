#!/usr/bin/env python3
"""Strict contracts for timer-external sparseQ correctness evidence."""

from __future__ import annotations

import re
from typing import Any


_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_EVIDENCE_SCOPE = "post_timer_backend_export_and_host_digest"
_LEGACY_FALSE_ZERO_STATUS = "not_measured_by_final_state_export"
_EXACT_FALSE_ZERO_STATUS = (
    "backend_internal_prepublication_exact_candidate_payload_witness"
)
_NOT_APPLICABLE_FALSE_ZERO_STATUS = (
    "not_applicable_no_structural_zero_deletion"
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(record: dict[str, Any], field: str, role: str) -> str:
    value = record.get(field)
    _require(
        isinstance(value, str) and _SHA256.fullmatch(value) is not None,
        f"{role}: {field} is not a schema-valid SHA-256 digest",
    )
    return value


def validate_final_state_evidence(
    record: dict[str, Any], *, role: str
) -> dict[str, Any]:
    """Validate evidence without deriving exact support from a tolerance."""

    _require(record.get("status") == "PASS", f"{role}: replay did not pass")
    _require(
        record.get("final_state_evidence_requested") is True,
        f"{role}: final-state evidence was not requested",
    )
    _require(
        record.get("final_state_evidence_scope") == _EVIDENCE_SCOPE,
        f"{role}: evidence was not collected outside the timed region",
    )
    _require(
        record.get("final_state_finite") is True,
        f"{role}: final state contains NaN or Inf",
    )
    _require(
        record.get("accuracy_validated") is True
        and record.get("verified_final_state") is True
        and record.get("accuracy_scope")
        == "final_state_dense_cuda_differential"
        and record.get("verification_backend") == "dense_cuda",
        f"{role}: dense-CUDA final-state differential was not validated",
    )
    precision = record.get("precision")
    _require(
        precision in {"fp32", "fp64"},
        f"{role}: unsupported precision in correctness evidence",
    )
    tolerance = 1.0e-5 if precision == "fp32" else 1.0e-12
    relative_l2 = record.get("relative_l2")
    norm_drift = record.get("norm_drift")
    norm_tolerance = record.get("norm_drift_tolerance")
    fidelity = record.get("fidelity")
    _require(
        isinstance(relative_l2, (int, float))
        and not isinstance(relative_l2, bool)
        and 0.0 <= relative_l2 <= tolerance,
        f"{role}: relative-L2 threshold failed",
    )
    _require(
        isinstance(norm_drift, (int, float))
        and not isinstance(norm_drift, bool)
        and isinstance(norm_tolerance, (int, float))
        and not isinstance(norm_tolerance, bool)
        and 0.0 < float(norm_tolerance) <= 1.0
        and 0.0 <= norm_drift <= float(norm_tolerance),
        f"{role}: norm-drift threshold failed",
    )
    _require(
        isinstance(fidelity, (int, float))
        and not isinstance(fidelity, bool)
        and 1.0 - (10.0 * tolerance) <= fidelity <= 1.0 + tolerance,
        f"{role}: fidelity threshold failed",
    )
    amplitudes = record.get("final_state_amplitudes")
    support = record.get("exact_support_amplitudes")
    _require(
        isinstance(amplitudes, int)
        and not isinstance(amplitudes, bool)
        and amplitudes > 0,
        f"{role}: invalid final_state_amplitudes",
    )
    _require(
        isinstance(support, int)
        and not isinstance(support, bool)
        and 0 <= support <= amplitudes,
        f"{role}: invalid exact_support_amplitudes",
    )
    structural_status = record.get("structural_false_zero_measurement")
    structural_authority = record.get("structural_zero_authority")
    structural_decisions = record.get("structural_zero_decisions")
    structural_false_zeros = record.get("structural_false_zero_events")
    if structural_status == _LEGACY_FALSE_ZERO_STATUS:
        _require(
            structural_false_zeros is None
            and structural_decisions is None
            and structural_authority is None,
            f"{role}: legacy final export must not manufacture a "
            "structural false-zero count",
        )
    else:
        _require(
            isinstance(structural_decisions, int)
            and not isinstance(structural_decisions, bool)
            and structural_decisions >= 0
            and isinstance(structural_false_zeros, int)
            and not isinstance(structural_false_zeros, bool)
            and 0 <= structural_false_zeros <= structural_decisions,
            f"{role}: invalid backend structural-zero counters",
        )
        if structural_authority == "exact_candidate_payload_witness":
            _require(
                structural_status == _EXACT_FALSE_ZERO_STATUS,
                f"{role}: exact structural-zero authority has an "
                "ambiguous measurement status",
            )
        elif structural_authority == "not_applicable":
            _require(
                structural_status == _NOT_APPLICABLE_FALSE_ZERO_STATUS
                and structural_decisions == 0
                and structural_false_zeros == 0,
                f"{role}: non-applicable backend fabricated a structural "
                "deletion",
            )
        else:
            raise ValueError(
                f"{role}: unknown structural-zero authority"
            )
        _require(
            structural_false_zeros == 0,
            f"{role}: backend-internal witness caught a structural false zero",
        )
    return {
        "circuit_digest": record.get("circuit_digest"),
        "circuit_semantic_digest": _digest(
            record, "circuit_semantic_digest", role
        ),
        "final_state_digest": _digest(record, "final_state_digest", role),
        "final_state_semantic_digest": _digest(
            record, "final_state_semantic_digest", role
        ),
        "exact_support_digest": _digest(
            record, "exact_support_digest", role
        ),
        "exact_support_amplitudes": support,
        "final_state_amplitudes": amplitudes,
        "structural_zero_authority": structural_authority,
        "structural_zero_decisions": structural_decisions,
        "structural_false_zero_events": structural_false_zeros,
        "structural_false_zero_measurement": structural_status,
        "precision": precision,
        "relative_l2": float(relative_l2),
        "norm_drift": float(norm_drift),
        "norm_drift_tolerance": float(norm_tolerance),
        "fidelity": float(fidelity),
    }


def compare_correctness_evidence(
    performance: dict[str, Any],
    replay: dict[str, Any],
    oracle: dict[str, Any],
) -> dict[str, Any]:
    """Hard-check one separate replay against its performance circuit and oracle."""

    _require(
        performance.get("final_state_evidence_requested") is False,
        "performance run unexpectedly enabled final-state evidence",
    )
    _require(
        performance.get("final_state_digest") is None
        and performance.get("exact_support_digest") is None,
        "performance run leaked final-state export into its evidence contract",
    )
    replay_evidence = validate_final_state_evidence(replay, role="variant replay")
    oracle_evidence = validate_final_state_evidence(oracle, role="dense oracle")
    performance_circuit = performance.get("circuit_digest")
    _require(
        isinstance(performance_circuit, str)
        and performance_circuit == replay_evidence["circuit_digest"]
        and performance_circuit == oracle_evidence["circuit_digest"],
        "performance, replay, and oracle circuit digests differ",
    )
    performance_semantics = performance.get("circuit_semantic_digest")
    _require(
        isinstance(performance_semantics, str)
        and performance_semantics
        == replay_evidence["circuit_semantic_digest"]
        == oracle_evidence["circuit_semantic_digest"],
        "performance, replay, and oracle circuit semantics differ",
    )
    for field in (
        "exact_support_digest",
        "exact_support_amplitudes",
        "final_state_amplitudes",
    ):
        _require(
            replay_evidence[field] == oracle_evidence[field],
            f"variant replay and dense oracle differ in {field}",
        )
    bitwise_match = (
        replay_evidence["final_state_digest"]
        == oracle_evidence["final_state_digest"]
    )
    semantic_match = (
        replay_evidence["final_state_semantic_digest"]
        == oracle_evidence["final_state_semantic_digest"]
    )
    return {
        **replay_evidence,
        "dense_oracle_final_state_digest": oracle_evidence[
            "final_state_digest"
        ],
        "dense_oracle_final_state_semantic_digest": oracle_evidence[
            "final_state_semantic_digest"
        ],
        "final_state_bitwise_match": bitwise_match,
        "final_state_semantic_match": semantic_match,
        "exact_support_match": True,
        "comparison_rule": (
            "relative-L2/norm/fidelity thresholds for numerical state; "
            "bitwise exact-support equality against same-precision dense "
            "CUDA; raw state digests are repeatability evidence only"
        ),
    }


__all__ = [
    "compare_correctness_evidence",
    "validate_final_state_evidence",
]
