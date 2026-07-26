#!/usr/bin/env python3
"""Pure-fixture tests for the sealed block-geometry study."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import run_block_geometry_study as runner  # noqa: E402
import summarize_block_geometry_study as summary  # noqa: E402


DIGEST_A = "sha256:" + ("a" * 64)
DIGEST_B = "sha256:" + ("b" * 64)
DIGEST_C = "sha256:" + ("c" * 64)
DIGEST_D = "sha256:" + ("d" * 64)


def fake_execution(
    *,
    backend: str,
    wire_layout: str,
    qubits: int,
    block_bits: int,
    seed: int,
    role: str,
    circuit_digest: str = DIGEST_A,
    false_zeros: int = 0,
) -> dict[str, Any]:
    traced = role == runner.SUPPORT_TRACE_ROLE
    verified = role != runner.TIMED_ROLE
    sparse = backend == "block_sparse_cuda"
    authority = (
        "exact_candidate_payload_witness" if sparse else "not_applicable"
    )
    status = (
        "backend_internal_prepublication_exact_candidate_payload_witness"
        if sparse
        else "not_applicable_no_structural_zero_deletion"
    )
    decisions = 1 if sparse else 0
    logical_blocks = 1 << (qubits - block_bits)
    gate_trace = {
        "gate_index": 0,
        "candidate_blocks": 1 if sparse else 0,
        "candidate_orbits": 1 if sparse else 0,
        "eligible_orbits": 1 if sparse else 0,
        "skipped_zero_orbits": 0,
        "active_blocks": 1 if sparse else logical_blocks,
        "input_active_blocks": 1 if sparse else logical_blocks,
        "nonzero_amplitudes": 1,
        "allocated_bytes": 64,
        "orbit_activity_traced": traced,
        "structural_zero_authority": authority,
        "structural_zero_decisions": decisions,
        "structural_false_zero_events": false_zeros,
    }
    record: dict[str, Any] = {
        "status": "PASS",
        "backend": backend,
        "wire_layout": wire_layout,
        "precision": "fp32",
        "numerical_contract": "accumulated-v1",
        "qubits": qubits,
        "block_bits": block_bits,
        "seed": seed,
        "circuit_digest": "legacy-circuit-digest",
        "circuit_semantic_digest": circuit_digest,
        "trace_orbit_activity": traced,
        "trace_nonzero_amplitudes": traced,
        "verification_requested": verified,
        "final_state_evidence_requested": verified,
        "gates_applied": 1,
        "gate_traces": [gate_trace],
        "structural_zero_authority": authority,
        "structural_zero_decisions": decisions,
        "structural_false_zero_events": false_zeros,
        "structural_false_zero_measurement": status,
        "elapsed_ns": 100.0,
        "wire_layout_preprocessing_elapsed_ns": 10.0,
        "elapsed_ns_including_layout_preprocessing": 110.0,
        "backend_timed_region_ns": 90.0,
        "finalization_elapsed_ns": 5.0,
        "peak_allocated_bytes": 128,
    }
    if verified:
        record.update(
            {
                "final_state_evidence_scope": (
                    "post_timer_backend_export_and_host_digest"
                ),
                "final_state_finite": True,
                "accuracy_validated": True,
                "verified_final_state": True,
                "accuracy_scope": "final_state_dense_cuda_differential",
                "verification_backend": "dense_cuda",
                "relative_l2": 0.0,
                "norm_drift": 0.0,
                "norm_drift_tolerance": 1.0e-5,
                "fidelity": 1.0,
                "final_state_amplitudes": 1 << qubits,
                "exact_support_amplitudes": 1,
                "final_state_digest": DIGEST_B,
                "final_state_semantic_digest": DIGEST_C,
                "exact_support_digest": DIGEST_D,
            }
        )
    else:
        record.update(
            {
                "final_state_digest": None,
                "final_state_semantic_digest": None,
                "exact_support_digest": None,
            }
        )
    return record


class BlockGeometryStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config_path = (
            REPOSITORY_ROOT
            / "configs"
            / "experiments"
            / "jetson-block-geometry.json"
        )
        cls.config = runner.load_config(cls.config_path)

    def test_b0_is_scheduled_and_passed_to_every_backend(self) -> None:
        schedule = runner.build_schedule(self.config)
        measured_b0 = [
            task
            for task in schedule
            if task["phase"] == "measured"
            and task["family"] == "reversible"
            and task["block_bits"] == 0
            and task["repetition"] == 0
        ]
        self.assertEqual(
            {task["variant"] for task in measured_b0},
            set(runner.EXPECTED_VARIANTS),
        )
        task = next(
            value
            for value in measured_b0
            if value["variant"] == "vendor_dense"
        )
        variants = {
            value["id"]: value for value in self.config["variants"]
        }
        families = {
            value["id"]: value for value in self.config["families"]
        }
        command = runner.command_for(
            Path("/fake/sparseq-run"),
            Path("/fake/platform.json"),
            self.config,
            families["reversible"],
            variants["vendor_dense"],
            task,
            role=runner.TIMED_ROLE,
            output=Path("/fake/output.jsonl"),
        )
        self.assertEqual(command[command.index("--block-bits") + 1], "0")
        self.assertEqual(
            command[command.index("--backend") + 1], "dense_cuquantum"
        )
        self.assertIn("--no-final-state-evidence", command)

    def test_full_state_replay_accepts_b0_vendor_record(self) -> None:
        timed = fake_execution(
            backend="dense_cuquantum",
            wire_layout="identity",
            qubits=4,
            block_bits=0,
            seed=7,
            role=runner.TIMED_ROLE,
        )
        correctness = fake_execution(
            backend="dense_cuquantum",
            wire_layout="identity",
            qubits=4,
            block_bits=0,
            seed=7,
            role=runner.CORRECTNESS_ROLE,
        )
        support = fake_execution(
            backend="dense_cuquantum",
            wire_layout="identity",
            qubits=4,
            block_bits=0,
            seed=7,
            role=runner.SUPPORT_TRACE_ROLE,
        )
        record = {
            "task_id": "task",
            "pair_id": "pair",
            "semantic_cell_id": "semantic",
            "family": "fixture",
            "variant": "vendor_dense",
            "block_bits": 0,
            "timed": timed,
            "correctness_replay": correctness,
            "support_trace_replay": support,
            "canonical_final_state_digest": DIGEST_C,
        }
        evidence = summary.validate_record(record)
        self.assertEqual(evidence["final_state_amplitudes"], 16)
        self.assertEqual(record["timed"]["backend"], "dense_cuquantum")

    def test_digest_mismatch_is_rejected(self) -> None:
        timed = {"circuit_semantic_digest": DIGEST_A}
        replay = {"circuit_semantic_digest": DIGEST_B}
        support = {"circuit_semantic_digest": DIGEST_A}
        evidence = {
            "circuit_semantic_digest": DIGEST_A,
            "final_state_digest": DIGEST_B,
            "final_state_semantic_digest": DIGEST_C,
            "exact_support_digest": DIGEST_D,
            "exact_support_amplitudes": 1,
            "final_state_amplitudes": 16,
            "structural_false_zero_events": 0,
        }
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            runner.validate_task_join(
                timed,
                replay,
                support,
                evidence,
                evidence,
                context="fixture",
            )

    def test_structural_false_zero_is_rejected(self) -> None:
        record = fake_execution(
            backend="block_sparse_cuda",
            wire_layout="identity",
            qubits=4,
            block_bits=0,
            seed=7,
            role=runner.TIMED_ROLE,
            false_zeros=1,
        )
        with self.assertRaisesRegex(ValueError, "false zero"):
            runner._validate_structural_zero(record, "fixture")

    def test_percentiles_use_linear_interpolation(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(summary.percentile(values, 0.5), 2.5)
        self.assertAlmostEqual(summary.percentile(values, 0.99), 3.97)
        self.assertAlmostEqual(summary.percentile(values, 0.999), 3.997)
        result = summary.distribution(values)
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["p50"], 2.5)

    def test_pareto_frontier_rejects_dominated_point(self) -> None:
        points = [
            {
                "variant": "fast",
                "block_bits": 0,
                "end_to_end_p50_ns": 1.0,
                "peak_p50_bytes": 3.0,
                "persistent_p50_bytes": 3.0,
            },
            {
                "variant": "small",
                "block_bits": 1,
                "end_to_end_p50_ns": 2.0,
                "peak_p50_bytes": 2.0,
                "persistent_p50_bytes": 2.0,
            },
            {
                "variant": "dominated",
                "block_bits": 2,
                "end_to_end_p50_ns": 3.0,
                "peak_p50_bytes": 3.0,
                "persistent_p50_bytes": 3.0,
            },
        ]
        frontier = summary.pareto_frontier(points)
        self.assertEqual(
            {value["variant"] for value in frontier}, {"fast", "small"}
        )

    def test_checkpoint_resume_accepts_once_and_rejects_duplicate(self) -> None:
        schedule_values = runner.build_schedule(self.config)
        task = next(
            value
            for value in schedule_values
            if value["phase"] == "measured"
        )
        families = {
            value["id"]: value for value in self.config["families"]
        }
        variants = {
            value["id"]: value for value in self.config["variants"]
        }
        variant = variants[str(task["variant"])]
        item = {
            **task,
            "record": fake_execution(
                backend=str(variant["backend"]),
                wire_layout=str(variant["wire_layout"]),
                qubits=int(families[str(task["family"])]["qubits"]),
                block_bits=int(task["block_bits"]),
                seed=int(task["effective_seed"]),
                role=runner.TIMED_ROLE,
            ),
        }
        schedule = {
            str(value["task_id"]): value for value in schedule_values
        }
        checked = runner.validate_checkpoint(
            [item],
            schedule,
            self.config,
            families,
            variants,
            phase="timed",
        )
        self.assertEqual(len(checked), 1)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            runner.validate_checkpoint(
                [item, item],
                schedule,
                self.config,
                families,
                variants,
                phase="timed",
            )

    def test_dry_run_seals_schedule_and_raw_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "geometry"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(
                        REPOSITORY_ROOT
                        / "scripts"
                        / "run_block_geometry_study.py"
                    ),
                    "--config",
                    str(self.config_path),
                    "--output-dir",
                    str(output),
                    "--dry-run",
                ],
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "dry_run")
            summary.verify_raw_hash_manifest(output)
            self.assertEqual(
                len(runner.load_jsonl(output / "schedule.jsonl")),
                manifest["schedule_records"],
            )


if __name__ == "__main__":
    unittest.main()
