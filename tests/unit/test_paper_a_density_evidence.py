#!/usr/bin/env python3
"""Tests for role-separated Paper-A density and memory evidence."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import summarize_paper_a_confirmation as summary_module  # noqa: E402


def execution(
    *,
    variant: str,
    traced: bool,
) -> dict[str, Any]:
    dense = variant == "dense"
    active = (4, 4) if dense else (1, 2)
    allocated = (100, 100) if dense else (20, 40)
    nonzero = (16, 16) if dense else (2, 4)
    traces: list[dict[str, Any]] = []
    for index in range(2):
        traces.append({
            "gate_index": index,
            "active_blocks": active[index],
            "allocated_bytes": allocated[index],
            "candidate_blocks": 0 if dense else 4,
            "support_proof":
                "none" if dense else "post_gate_exact_reduction",
            "nonzero_amplitudes": nonzero[index] if traced else 0,
            "orbit_activity_traced": traced and not dense,
            "eligible_orbits": 8,
            "skipped_zero_orbits":
                (6 if index == 0 else 4) if traced and not dense else 0,
        })
    return {
        "circuit_semantic_digest": "sha256:circuit",
        "backend_timed_region_ns": 200.0 if dense else 100.0,
        "elapsed_ns": 300.0 if dense else 200.0,
        "qubits": 4,
        "block_bits": 2,
        "gates_applied": 2,
        "gate_traces": traces,
        "peak_allocated_bytes": 120 if dense else 60,
        "trace_orbit_activity": traced,
        "trace_nonzero_amplitudes": traced,
        "active_id_orbit_planner": not dense,
    }


def final_evidence() -> dict[str, Any]:
    return {
        "circuit_semantic_digest": "sha256:circuit",
        "exact_support_digest": "sha256:support",
        "exact_support_amplitudes": 4,
        "final_state_amplitudes": 16,
        "final_state_semantic_digest": "sha256:state",
        "relative_l2": 0.0,
        "fidelity": 1.0,
        "norm_drift": 0.0,
        "structural_false_zero_events": None,
        "structural_false_zero_measurement":
            "not_measured_by_final_state_export",
    }


def record(variant: str) -> dict[str, Any]:
    evidence = final_evidence()
    return {
        "pair_id": "pair-0",
        "family": "hybrid",
        "instance_seed": 41,
        "layout_seed": 17,
        "system_replicate": 0,
        "thermal_block": 0,
        "effective_seed": 101,
        "qualification": "claim_eligible",
        "variant": variant,
        "timed": execution(variant=variant, traced=False),
        "replay": execution(variant=variant, traced=False),
        "replay_evidence": evidence,
        "replay_execution_role":
            "timer_external_correctness_and_final_state_evidence",
        "replay_trace_policy_matches_timed": True,
        "replay_timing_claim_eligible": False,
        "trace_replay": execution(variant=variant, traced=True),
        "trace_replay_evidence": copy.deepcopy(evidence),
        "trace_replay_execution_role":
            "instrumented_support_evolution_only",
        "trace_replay_execution_path_equivalent_to_timed": False,
        "trace_replay_timing_claim_eligible": False,
    }


def manifest() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "experiment": "jetson-paper-a-confirmation",
        "records": 2,
        "qualification": "claim_eligible",
        "correctness_replay_records": 2,
        "support_trace_replay_records": 2,
        "timed_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "correctness_replay_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "timer_external_trace_replay_policy": {
            "trace_orbit_activity": True,
            "trace_nonzero_amplitudes": True,
        },
        "support_trace_execution_path_equivalent_to_timed": False,
        "support_trace_timing_claim_eligible": False,
    }


class PaperADensityEvidenceTest(unittest.TestCase):
    def test_aggregates_roles_without_using_support_trace_timing(self) -> None:
        summary = summary_module.summarize(
            [record("dense"), record("certificate")], manifest()
        )
        variants = {
            item["variant"]: item
            for item in summary["families"][0]["variants"]
        }
        certificate = variants["certificate"]
        timed = certificate["trace_off_evidence"]["timed"]
        density = timed["block_density"]
        self.assertEqual(density["mean_block_density"], 0.375)
        self.assertEqual(density["mean_final_block_density"], 0.5)
        self.assertEqual(density["max_block_density"], 0.5)

        candidate = timed["candidate_survivor"]
        self.assertEqual(candidate["candidate_blocks"], 8)
        self.assertEqual(candidate["survivor_blocks"], 3)
        self.assertEqual(candidate["weighted_zero_candidate_ratio"], 0.625)

        ratios = timed["memory"]["paired_dense_ratios"]
        self.assertEqual(ratios["variant_over_dense_peak_median"], 0.5)
        self.assertEqual(
            ratios["variant_over_dense_persistent_median"], 0.4
        )
        self.assertEqual(ratios["dense_over_variant_peak_median"], 2.0)
        self.assertEqual(
            ratios["dense_over_variant_persistent_median"], 2.5
        )

        support = certificate["support_trace_replay"]
        self.assertFalse(support["timing_claim_eligible"])
        self.assertFalse(support["execution_path_equivalent_to_timed"])
        self.assertEqual(
            support["amplitude_density"]["mean_amplitude_density"], 0.1875
        )
        self.assertEqual(
            support["orbit_skipping"]["skipped_over_eligible_orbit_ratio"],
            0.625,
        )

    def test_rejects_support_trace_role_confusion(self) -> None:
        records = [record("dense"), record("certificate")]
        records[1]["trace_replay_timing_claim_eligible"] = True
        with self.assertRaisesRegex(ValueError, "role is confused"):
            summary_module.summarize(records, manifest())

    def test_rejects_partially_recorded_candidate_blocks(self) -> None:
        records = [record("dense"), record("certificate")]
        del records[1]["timed"]["gate_traces"][1]["candidate_blocks"]
        with self.assertRaisesRegex(ValueError, "only partially recorded"):
            summary_module.summarize(records, manifest())


if __name__ == "__main__":
    unittest.main()
