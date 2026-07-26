#!/usr/bin/env python3
"""Regression tests for the timer-external correctness evidence contract."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import evidence_contract  # noqa: E402


SHA_A = "sha256:" + ("a" * 64)
SHA_B = "sha256:" + ("b" * 64)
SHA_C = "sha256:" + ("c" * 64)
SHA_D = "sha256:" + ("d" * 64)


def replay_record() -> dict[str, object]:
    return {
        "status": "PASS",
        "precision": "fp32",
        "circuit_digest": "fnv1a64-canonical-v1:0123456789abcdef",
        "circuit_semantic_digest": SHA_A,
        "final_state_evidence_requested": True,
        "final_state_evidence_scope": (
            "post_timer_backend_export_and_host_digest"
        ),
        "final_state_digest": SHA_B,
        "final_state_semantic_digest": SHA_C,
        "exact_support_digest": SHA_D,
        "exact_support_amplitudes": 3,
        "final_state_amplitudes": 16,
        "final_state_finite": True,
        "accuracy_validated": True,
        "verified_final_state": True,
        "accuracy_scope": "final_state_dense_cuda_differential",
        "verification_backend": "dense_cuda",
        "relative_l2": 1.0e-7,
        "norm_drift": 1.0e-7,
        "norm_drift_tolerance": 1.0e-5,
        "fidelity": 0.9999999,
        "structural_zero_authority": "exact_candidate_payload_witness",
        "structural_zero_decisions": 3,
        "structural_false_zero_events": 0,
        "structural_false_zero_measurement": (
            "backend_internal_prepublication_"
            "exact_candidate_payload_witness"
        ),
    }


def performance_record() -> dict[str, object]:
    record = replay_record()
    record["final_state_evidence_requested"] = False
    record["final_state_evidence_scope"] = "not_requested"
    record["final_state_digest"] = None
    record["final_state_semantic_digest"] = None
    record["exact_support_digest"] = None
    record["exact_support_amplitudes"] = None
    record["final_state_amplitudes"] = None
    record["final_state_finite"] = None
    return record


class EvidenceContractTests(unittest.TestCase):
    def test_matching_replay_is_accepted(self) -> None:
        summary = evidence_contract.compare_correctness_evidence(
            performance_record(), replay_record(), replay_record()
        )
        self.assertTrue(summary["final_state_bitwise_match"])
        self.assertTrue(summary["exact_support_match"])
        self.assertEqual(summary["structural_false_zero_events"], 0)
        self.assertEqual(summary["structural_zero_decisions"], 3)

    def test_support_mismatch_is_never_hidden_by_accuracy(self) -> None:
        oracle = replay_record()
        oracle["exact_support_digest"] = SHA_A
        oracle["relative_l2"] = 0.0
        with self.assertRaisesRegex(ValueError, "exact_support_digest"):
            evidence_contract.compare_correctness_evidence(
                performance_record(), replay_record(), oracle
            )

    def test_state_digest_mismatch_is_recorded_not_rejected(self) -> None:
        replay = replay_record()
        replay["final_state_digest"] = SHA_A
        summary = evidence_contract.compare_correctness_evidence(
            performance_record(), replay, replay_record()
        )
        self.assertFalse(summary["final_state_bitwise_match"])
        self.assertTrue(summary["exact_support_match"])

    def test_structural_false_zero_count_requires_backend_authority(self) -> None:
        replay = replay_record()
        replay["structural_zero_authority"] = None
        replay["structural_zero_decisions"] = None
        replay["structural_false_zero_events"] = 0
        replay["structural_false_zero_measurement"] = (
            "not_measured_by_final_state_export"
        )
        with self.assertRaisesRegex(ValueError, "must not manufacture"):
            evidence_contract.validate_final_state_evidence(
                replay, role="variant replay"
            )

    def test_caught_structural_false_zero_rejects_replay(self) -> None:
        replay = replay_record()
        replay["structural_false_zero_events"] = 1
        with self.assertRaisesRegex(ValueError, "caught a structural"):
            evidence_contract.validate_final_state_evidence(
                replay, role="variant replay"
            )

    def test_performance_export_is_rejected(self) -> None:
        performance = performance_record()
        performance["final_state_evidence_requested"] = True
        with self.assertRaisesRegex(ValueError, "performance run"):
            evidence_contract.compare_correctness_evidence(
                performance, replay_record(), replay_record()
            )

    def test_malformed_digest_is_rejected(self) -> None:
        replay = copy.deepcopy(replay_record())
        replay["final_state_digest"] = "sha256:not-a-digest"
        with self.assertRaisesRegex(ValueError, "schema-valid"):
            evidence_contract.validate_final_state_evidence(
                replay, role="variant replay"
            )


if __name__ == "__main__":
    unittest.main()
