#!/usr/bin/env python3
"""Focused tests for persistent zero-estimator sequence evidence."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "summarize_zero_estimator_sequences.py"
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_zero_estimator_sequences as estimator_summary  # noqa: E402


SHA_A = "sha256:" + ("a" * 64)
SHA_B = "sha256:" + ("b" * 64)
SHA_C = "sha256:" + ("c" * 64)
SHA_D = "sha256:" + ("d" * 64)


def base_trace(index: int) -> dict[str, object]:
    input_active = 1 if index == 0 else 8
    active = 1 if index == 0 else 16
    active_ratio = active / 16.0
    return {
        "gate_index": index,
        "gate_name": "generic",
        "candidate_orbits": 1 if index == 0 else 8,
        "candidate_blocks": 2 if index == 0 else 16,
        "eligible_orbits": 1 if index == 0 else 8,
        "skipped_zero_orbits": 0,
        "input_active_blocks": input_active,
        "support_proof": "post_gate_exact_reduction",
        "data_motion": "compact_sparse",
        "active_blocks": active,
        "active_block_ratio": active_ratio,
        "zero_block_ratio": 1.0 - active_ratio,
        "block_ratio_scope": "all_logical_blocks_in_representation",
        "nonzero_amplitudes": active * 64,
    }


def make_record(enabled: bool) -> dict[str, object]:
    traces: list[dict[str, object]] = []
    for index in range(2):
        trace = base_trace(index)
        trace.update(
            {
                "estimator_authority": "cost_only" if enabled else "disabled",
                "zero_estimator_prediction_valid": enabled,
                "zero_estimator_observation_valid": enabled,
                "predicted_candidate_zero_block_ratio": (
                    (0.8 if index == 0 else 0.4) if enabled else None
                ),
                "observed_candidate_zero_block_ratio": (
                    (0.5 if index == 0 else 0.0) if enabled else None
                ),
                "estimator_model_maturity": (
                    (0.0 if index == 0 else 1.0 / 17.0)
                    if enabled
                    else None
                ),
                "zero_estimator_elapsed_ns": (
                    float((index + 1) * 100) if enabled else 0.0
                ),
                "zero_estimator_observations": index if enabled else 0,
            }
        )
        traces.append(trace)

    record: dict[str, object] = {
        "schema_version": 1,
        "record_type": "run",
        "status": "PASS",
        "circuit_digest": "fnv1a64-canonical-v1:0123456789abcdef",
        "circuit_semantic_digest": SHA_A,
        "seed": 769,
        "benchmark": "file",
        "backend": "block_sparse_cuda",
        "precision": "fp32",
        "qubits": 10,
        "block_bits": 6,
        "requested_depth": 0,
        "requested_active_qubits": 0,
        "requested_epochs": 1,
        "gate_trace_reserve": 128,
        "trace_orbit_activity": True,
        "trace_nonzero_amplitudes": False,
        "certified_support_fast_path": False,
        "internal_all_active_direct_commit": True,
        "external_all_active_direct_commit": True,
        "external_diagonal_support_fast_path": True,
        "deferred_monomial_epoch": False,
        "affine_phase_compiler": False,
        "block_phase_frame": False,
        "active_id_orbit_planner": True,
        "sorted_inverse_publication_fast_path": True,
        "max_deferred_monomial_actions": 128,
        "platform": "jetson-thor",
        "platform_digest": SHA_B,
        "calibration_digest": None,
        "git_sha": "unknown",
        "version": "0.1.0",
        "build_flags": "strict-test-build",
        "backend_timed_region_scope": (
            "backend_gate_or_cuda_event_regions_exclude_"
            "zero_estimator_host_shadow"
        ),
        "numerical_contract": "strict",
        "relative_l2_tolerance": 1.0e-5,
        "norm_drift_tolerance": 1.0e-5,
        "final_state_verification_requested": False,
        "verification_requested": False,
        "verification_backend": None,
        "zero_estimator_shadow": enabled,
        "final_state_evidence_requested": True,
        "final_state_evidence_scope": (
            "post_timer_backend_export_and_host_digest"
        ),
        "final_state_finite": True,
        "final_state_digest": SHA_B,
        "final_state_semantic_digest": SHA_C,
        "exact_support_digest": SHA_D,
        "exact_support_amplitudes": 1024,
        "final_state_amplitudes": 1024,
        "gates_applied": 2,
        "gate_traces": traces,
        "zero_estimator_evaluation_scope": (
            "online_prequential_prediction_before_exact_observation"
            if enabled
            else "disabled"
        ),
        "zero_estimator_predictions": 2 if enabled else 0,
        "zero_estimator_observations": 2 if enabled else 0,
        "zero_estimator_total_elapsed_ns": 300.0 if enabled else 0.0,
        "zero_estimator_prequential_mae": 0.35 if enabled else None,
        "zero_estimator_prequential_rmse": (
            math.sqrt(0.125) if enabled else None
        ),
    }
    return record


class ZeroEstimatorSequenceSummaryTests(unittest.TestCase):
    def test_sequence_metrics_are_density_and_maturity_stratified(self) -> None:
        summary = estimator_summary.summarize_records(
            [make_record(False), make_record(True)]
        )

        self.assertEqual(summary["pair_count"], 1)
        self.assertFalse(summary["performance_claim_eligible"])
        self.assertTrue(
            summary["semantic_invariance"][
                "all_pairs_semantically_invariant"
            ]
        )
        aggregate = summary["aggregate"]
        self.assertEqual(aggregate["prediction_count"], 2)
        self.assertEqual(aggregate["observation_count"], 2)
        self.assertAlmostEqual(
            aggregate["prequential_candidate_zero_mae"], 0.35
        )
        self.assertAlmostEqual(
            aggregate["prequential_candidate_zero_rmse"], math.sqrt(0.125)
        )
        self.assertEqual(
            summary["estimator_host_overhead"]["total_ns"], 300.0
        )
        self.assertEqual(
            summary["estimator_host_overhead"]["mean_ns_per_prediction"],
            150.0,
        )

        density = summary["strata"]["input_global_block_density"]
        self.assertEqual(density[1]["prediction_count"], 1)
        self.assertAlmostEqual(
            density[1]["prequential_candidate_zero_mae"], 0.3
        )
        self.assertEqual(density[4]["prediction_count"], 1)
        maturity = summary["strata"]["model_maturity"]
        self.assertEqual(maturity[0]["prediction_count"], 2)
        self.assertEqual(
            summary["pairs"][0]["metrics"][
                "observations_before_prediction_max"
            ],
            1,
        )

    def test_state_and_support_mismatches_fail_closed(self) -> None:
        for field in ("final_state_digest", "exact_support_digest"):
            with self.subTest(field=field):
                enabled = make_record(True)
                enabled[field] = SHA_A
                with self.assertRaisesRegex(ValueError, field):
                    estimator_summary.summarize_records(
                        [make_record(False), enabled]
                    )

    def test_support_trajectory_mismatch_fails_closed(self) -> None:
        enabled = make_record(True)
        enabled["gate_traces"][0]["active_blocks"] = 2
        with self.assertRaisesRegex(
            ValueError, "global block-density evidence is inconsistent"
        ):
            estimator_summary.summarize_records(
                [make_record(False), enabled]
            )

    def test_observation_must_match_exact_candidate_counts(self) -> None:
        enabled = make_record(True)
        enabled["gate_traces"][0][
            "observed_candidate_zero_block_ratio"
        ] = 0.75
        enabled["zero_estimator_prequential_mae"] = 0.225
        enabled["zero_estimator_prequential_rmse"] = math.sqrt(
            ((0.8 - 0.75) ** 2 + (0.4 - 0.0) ** 2) / 2.0
        )
        with self.assertRaisesRegex(
            ValueError, "disagrees with exact candidate counts"
        ):
            estimator_summary.summarize_records(
                [make_record(False), enabled]
            )

    def test_discontinuous_sequence_is_rejected(self) -> None:
        enabled = make_record(True)
        enabled["gate_traces"][1]["zero_estimator_observations"] = 0
        with self.assertRaisesRegex(ValueError, "counter is discontinuous"):
            estimator_summary.summarize_records(
                [make_record(False), enabled]
            )

    def test_duplicate_or_unpaired_records_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unpaired estimator records"):
            estimator_summary.summarize_records([make_record(True)])
        with self.assertRaisesRegex(ValueError, "duplicate estimator-off"):
            estimator_summary.summarize_records(
                [make_record(False), make_record(False), make_record(True)]
            )

    def test_cli_writes_provenance_and_processed_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            off_path = root / "off.jsonl"
            on_path = root / "on.jsonl"
            output = root / "summary.json"
            off_path.write_text(
                json.dumps(make_record(False)) + "\n", encoding="utf-8"
            )
            on_path.write_text(
                json.dumps(make_record(True)) + "\n", encoding="utf-8"
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(off_path),
                    str(on_path),
                    "--output",
                    str(output),
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            artifact = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(artifact["pair_count"], 1)
            self.assertEqual(len(artifact["source_sha256"]), 2)
            self.assertIn("processor_sha256", artifact)

    def test_configuration_difference_does_not_silently_pair(self) -> None:
        enabled = copy.deepcopy(make_record(True))
        enabled["gate_trace_reserve"] = 256
        with self.assertRaisesRegex(ValueError, "unpaired estimator records"):
            estimator_summary.summarize_records(
                [make_record(False), enabled]
            )


if __name__ == "__main__":
    unittest.main()
