#!/usr/bin/env python3
"""Contract tests for the exploratory exact-qubit scaling campaign."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPOSITORY_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_exact_qubit_scaling as campaign  # noqa: E402
import summarize_exact_qubit_scaling as summarizer  # noqa: E402


CONFIG_PATH = (
    REPOSITORY_ROOT
    / "configs"
    / "experiments"
    / "jetson-exact-qubit-scaling.json"
)
RUNNER_PATH = SCRIPTS / "run_exact_qubit_scaling.py"
HEX_DIGEST = "sha256:" + "a" * 64


def _digest(label: str) -> str:
    return campaign.value_digest({"label": label})


def _variants(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(variant["id"]): variant for variant in config["variants"]
    }


def _synthetic_record(
    config: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
    *,
    elapsed_ns: float = 1000.0,
    relative_l2: float = 1.0e-14,
) -> dict[str, Any]:
    qubits = int(task["qubits"])
    logical_blocks = 1 << (qubits - 8)
    if variant["id"] == "vendor_dense":
        active_blocks = logical_blocks
    elif task["family"] == "heavy_tail_monomial":
        active_blocks = min(logical_blocks, 1 << (14 - 8))
    elif task["family"] == "fixed_hamming":
        active_blocks = min(logical_blocks, 4)
    else:
        active_blocks = 1
    allocated_bytes = active_blocks * (1 << 8) * 16
    candidate_blocks = active_blocks + (
        0 if variant["id"] == "vendor_dense" else 1
    )
    direct_commits = 0
    diagonal_commits = (
        1 if variant["external_diagonal_support_fast_path"] else 0
    )
    radix_builds = (
        0
        if variant["sorted_inverse_publication_fast_path"]
        else 1
    )
    sorted_builds = (
        1
        if variant["sorted_inverse_publication_fast_path"]
        else 0
    )
    structural_zero = (
        logical_blocks - active_blocks
        if variant["id"] == "exact_sparse"
        else 0
    )
    cell_id = str(task["cell_id"])
    record: dict[str, Any] = {
        "status": "PASS",
        "backend": variant["backend"],
        "benchmark": task["builtin"],
        "precision": "fp64",
        "qubits": qubits,
        "block_bits": 8,
        "seed": 41,
        "requested_depth": task["depth"],
        "requested_active_qubits": task["active_qubits"],
        "requested_epochs": task["epochs"],
        "wire_layout": "identity",
        "gate_schedule": "identity",
        "numerical_contract": "strict",
        "accuracy_contract_id": "exact",
        "trace_orbit_activity": False,
        "trace_nonzero_amplitudes": False,
        "zero_estimator_shadow": False,
        "verified_each_gate": False,
        "certified_support_fast_path": variant["certified_support"],
        "internal_all_active_direct_commit":
            variant["internal_all_active_direct_commit"],
        "gate_scratch_reuse": variant["gate_scratch_reuse"],
        "deferred_monomial_epoch":
            variant["deferred_monomial_epoch"],
        "affine_phase_compiler": variant["affine_phase_compiler"],
        "block_phase_frame": variant["block_phase_frame"],
        "active_id_orbit_planner":
            variant["active_id_orbit_planner"],
        "sorted_inverse_publication_fast_path":
            variant["sorted_inverse_publication_fast_path"],
        "external_all_active_direct_commit":
            variant["external_all_active_direct_commit"],
        "external_diagonal_support_fast_path":
            variant["external_diagonal_support_fast_path"],
        "execution_policy_digest":
            campaign.execution_policy_digest(config, variant),
        "execution_policy_digest_algorithm": "sha256",
        "execution_policy_digest_scope":
            "complete_cli_backend_execution_policy_v1",
        "gates_applied": 1,
        "gate_traces": [
            {
                "gate_index": 0,
                "candidate_blocks": candidate_blocks,
                "active_blocks": active_blocks,
                "allocated_bytes": allocated_bytes,
                "structural_zero_decisions": structural_zero,
                "structural_false_zero_events": 0,
                "sparse_inverse_radix_sort_builds": radix_builds,
                "sparse_inverse_sorted_validation_builds":
                    sorted_builds,
                "external_all_active_direct_commits": direct_commits,
                "external_diagonal_support_fast_path_commits":
                    diagonal_commits,
            }
        ],
        "elapsed_ns": elapsed_ns,
        "peak_allocated_bytes": allocated_bytes,
        "finalization_actions": 0,
        "structural_zero_decisions": structural_zero,
        "structural_false_zero_events": 0,
        "sparse_inverse_radix_sort_builds": radix_builds,
        "sparse_inverse_sorted_validation_builds": sorted_builds,
        "external_all_active_direct_commits": direct_commits,
        "external_diagonal_support_fast_path_commits":
            diagonal_commits,
        "circuit_digest": _digest(f"{cell_id}:circuit"),
        "circuit_semantic_digest": _digest(f"{cell_id}:semantic"),
        "execution_circuit_digest": _digest(
            f"{cell_id}:execution-circuit"
        ),
        "execution_circuit_semantic_digest": _digest(
            f"{cell_id}:execution-semantic"
        ),
        "git_sha": "0123456789abcdef",
        "version": "test-version",
        "build_flags": "-Wall -Wextra -Werror",
        "compiled_cuda_architectures": "110",
        "cuda_runtime_version": "13.0",
        "cuda_driver_version": "580.0",
        "gpu_name": "NVIDIA Thor",
        "gpu_compute_capability": "11.0",
        "cuquantum_version": "26.03",
        "platform": "jetson-thor",
        "platform_digest": _digest("jetson-thor"),
    }
    if task["role"] in campaign.TIMED_ROLES:
        record.update(
            {
                "verification_requested": False,
                "final_state_verification_requested": False,
                "verified_final_state": False,
                "verification_backend": None,
                "final_state_evidence_requested": False,
                "final_state_evidence_scope": "not_requested",
                "final_state_digest": None,
                "final_state_semantic_digest": None,
                "exact_support_digest": None,
                "exact_support_amplitudes": None,
                "final_state_finite": None,
                "final_state_amplitudes": None,
                "final_state_export_elapsed_ns": None,
                "final_state_digest_elapsed_ns": None,
                "final_state_layout_restore_elapsed_ns": None,
                "accuracy_validated": False,
                "accuracy_scope": "not_computed",
                "relative_l2": None,
                "norm_drift": None,
                "fidelity": None,
            }
        )
    else:
        record.update(
            {
                "verification_requested": True,
                "final_state_verification_requested": True,
                "verified_final_state": True,
                "verification_backend": "dense_cuquantum",
                "accuracy_scope":
                    "final_state_dense_cuquantum_differential",
                "accuracy_validated": True,
                "final_state_evidence_requested": True,
                "final_state_evidence_scope":
                    "post_timer_backend_export_and_host_digest",
                "final_state_finite": True,
                "relative_l2": relative_l2,
                "fidelity": 1.0 - relative_l2,
                "norm_drift": relative_l2,
                "norm_drift_tolerance": 1.0e-12,
                "final_state_amplitudes": 1 << qubits,
                "exact_support_amplitudes": active_blocks,
                "final_state_export_elapsed_ns": 100.0,
                "final_state_digest_elapsed_ns": 200.0,
                "final_state_layout_restore_elapsed_ns": 0.0,
                "final_state_digest": _digest(
                    f"{cell_id}:{variant['id']}:state"
                ),
                "final_state_semantic_digest": _digest(
                    f"{cell_id}:{variant['id']}:semantic-state"
                ),
                "exact_support_digest": _digest(
                    f"{cell_id}:{variant['id']}:support"
                ),
            }
        )
    return record


def _synthetic_envelope(
    config: dict[str, Any],
    task: dict[str, Any],
    *,
    elapsed_ns: float = 1000.0,
    relative_l2: float = 1.0e-14,
) -> dict[str, Any]:
    variant = _variants(config)[str(task["variant"])]
    record = _synthetic_record(
        config,
        task,
        variant,
        elapsed_ns=elapsed_ns,
        relative_l2=relative_l2,
    )
    return campaign.make_envelope(record, config, task, variant)


class ExactQubitScalingTest(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.config = campaign.load_config(CONFIG_PATH)
        self.schedule = campaign.build_schedule(self.config)
        self.variants = _variants(self.config)

    def test_config_and_schedule_are_fully_sealed(self) -> None:
        self.assertEqual(
            Counter(task["role"] for task in self.schedule),
            {
                "warmup": 90,
                "measured": 300,
                "correctness_replay": 30,
            },
        )
        self.assertEqual(len(self.schedule), 420)
        self.assertEqual(
            sorted(
                {
                    (
                        task["family"],
                        task["qubits"],
                        task["depth"],
                        task["active_qubits"],
                    )
                    for task in self.schedule
                }
            ),
            [
                ("affine_reversible", 18, 256, 0),
                ("affine_reversible", 20, 256, 0),
                ("affine_reversible", 22, 256, 0),
                ("affine_reversible", 24, 256, 0),
                ("affine_reversible", 26, 256, 0),
                ("fixed_hamming", 18, 128, 0),
                ("fixed_hamming", 20, 128, 0),
                ("fixed_hamming", 22, 128, 0),
                ("fixed_hamming", 24, 128, 0),
                ("fixed_hamming", 26, 128, 0),
                ("heavy_tail_monomial", 18, 192, 14),
                ("heavy_tail_monomial", 20, 192, 14),
                ("heavy_tail_monomial", 22, 192, 14),
                ("heavy_tail_monomial", 24, 192, 14),
                ("heavy_tail_monomial", 26, 192, 14),
            ],
        )
        for role, repeats in (("warmup", 3), ("measured", 10)):
            pairs: dict[tuple[str, int], list[dict[str, Any]]] = {}
            for task in self.schedule:
                if task["role"] == role:
                    key = (str(task["cell_id"]), int(task["pair_index"]))
                    pairs.setdefault(key, []).append(task)
            self.assertEqual(len(pairs), 15 * repeats)
            for (_, repeat), pair in pairs.items():
                ordered = sorted(
                    pair, key=lambda task: int(task["pair_position"])
                )
                expected = (
                    ["vendor_dense", "exact_sparse"]
                    if repeat % 2 == 0
                    else ["exact_sparse", "vendor_dense"]
                )
                self.assertEqual(
                    [task["variant"] for task in ordered], expected
                )
        self.assertTrue(
            all(
                task["seed"] == 41 and task["thermal_block"] == 0
                for task in self.schedule
            )
        )
        self.assertFalse(
            self.variants["vendor_dense"][
                "internal_all_active_direct_commit"
            ]
        )
        self.assertTrue(
            self.variants["exact_sparse"][
                "internal_all_active_direct_commit"
            ]
        )
        self.assertFalse(
            self.variants["vendor_dense"]["gate_scratch_reuse"]
        )
        self.assertTrue(
            self.variants["exact_sparse"]["gate_scratch_reuse"]
        )
        self.assertEqual(campaign.SCHEMA_VERSION, 2)
        self.assertEqual(
            campaign.EXPERIMENT, "jetson-exact-qubit-scaling-v2"
        )
        self.assertFalse(
            self.variants["vendor_dense"][
                "external_diagonal_support_fast_path"
            ]
        )
        self.assertTrue(
            self.variants["exact_sparse"][
                "external_diagonal_support_fast_path"
            ]
        )
        dense_digest = campaign.execution_policy_digest(
            self.config, self.variants["vendor_dense"]
        )
        sparse_digest = campaign.execution_policy_digest(
            self.config, self.variants["exact_sparse"]
        )
        self.assertRegex(dense_digest, r"^sha256:[0-9a-f]{64}$")
        self.assertRegex(sparse_digest, r"^sha256:[0-9a-f]{64}$")
        self.assertNotEqual(dense_digest, sparse_digest)
        self.assertEqual(
            dense_digest,
            "sha256:b00dc15ee2fabee9ac5f4d0c08ac68d9073934484208310"
            "cd62b90dd3064e890",
        )
        self.assertEqual(
            sparse_digest,
            "sha256:7028a621782254aa32b13f07f4a87bfc9dbf83aea4872f"
            "481ccd361930fd3057",
        )
        diagonal_off = copy.deepcopy(self.variants["exact_sparse"])
        diagonal_off["external_diagonal_support_fast_path"] = False
        self.assertNotEqual(
            sparse_digest,
            campaign.execution_policy_digest(
                self.config, diagonal_off
            ),
        )
        mutated = copy.deepcopy(self.config)
        mutated["evidence_policy"]["unexpected"] = True
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mutated.json"
            campaign.write_json(path, mutated)
            with self.assertRaisesRegex(
                ValueError, "evidence_policy keys differ"
            ):
                campaign.load_config(path)

            legacy = copy.deepcopy(self.config)
            legacy["schema_version"] = 1
            legacy["experiment"] = "jetson-exact-qubit-scaling"
            campaign.write_json(path, legacy)
            with self.assertRaisesRegex(
                ValueError, "unsupported scaling schema"
            ):
                campaign.load_config(path)

    def test_commands_separate_timing_from_correctness(self) -> None:
        platform = campaign.platform_path(self.config)
        timed_task = next(
            task for task in self.schedule
            if task["role"] == "measured"
            and task["variant"] == "exact_sparse"
        )
        replay_task = next(
            task for task in self.schedule
            if task["role"] == "correctness_replay"
            and task["variant"] == "exact_sparse"
        )
        timed = campaign.command_for(
            Path("/sealed/sparseq-run"),
            platform,
            self.config,
            timed_task,
            self.variants["exact_sparse"],
            Path("/tmp/timed.jsonl"),
        )
        replay = campaign.command_for(
            Path("/sealed/sparseq-run"),
            platform,
            self.config,
            replay_task,
            self.variants["exact_sparse"],
            Path("/tmp/replay.jsonl"),
        )
        for flag in (
            "--certified-support",
            "--internal-all-active-direct-commit",
            "--gate-scratch-reuse",
            "--deferred-monomial-epoch",
            "--affine-phase-compiler",
            "--block-phase-frame",
            "--active-id-orbit-planner",
            "--sorted-inverse-publication-fast-path",
            "--external-all-active-direct-commit",
            "--external-diagonal-support-fast-path",
        ):
            self.assertIn(flag, timed)
            self.assertIn(flag, replay)
        for flag in (
            "--no-trace-orbit-activity",
            "--no-trace-nonzero-amplitudes",
            "--no-zero-estimator-shadow",
            "--no-verify-each-gate",
        ):
            self.assertIn(flag, timed)
            self.assertIn(flag, replay)
        self.assertIn("--no-verify-final-state", timed)
        self.assertIn("--no-final-state-evidence", timed)
        self.assertNotIn("--verify-final-state", timed)
        self.assertNotIn("--final-state-evidence", timed)
        self.assertIn("--verify-final-state", replay)
        self.assertIn("--final-state-evidence", replay)
        verifier = replay.index("--verification-backend")
        self.assertEqual(replay[verifier + 1], "dense_cuquantum")

        dense_task = next(
            task for task in self.schedule
            if task["role"] == "measured"
            and task["variant"] == "vendor_dense"
        )
        dense = campaign.command_for(
            Path("/sealed/sparseq-run"),
            platform,
            self.config,
            dense_task,
            self.variants["vendor_dense"],
            Path("/tmp/dense.jsonl"),
        )
        for flag in (
            "--no-certified-support",
            "--no-internal-all-active-direct-commit",
            "--no-gate-scratch-reuse",
            "--no-deferred-monomial-epoch",
            "--no-affine-phase-compiler",
            "--no-block-phase-frame",
            "--no-active-id-orbit-planner",
            "--no-sorted-inverse-publication-fast-path",
            "--no-external-all-active-direct-commit",
            "--no-external-diagonal-support-fast-path",
        ):
            self.assertIn(flag, dense)

    def test_dry_run_is_atomic_and_refuses_overwrite_or_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "dry"
            command = [
                sys.executable,
                str(RUNNER_PATH),
                "--config",
                str(CONFIG_PATH),
                "--output-dir",
                str(output),
                "--dry-run",
            ]
            first = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            self.assertEqual(first.returncode, 0, first.stderr)
            status = json.loads(first.stdout)
            self.assertEqual(status["schedule_records"], 420)
            manifest = campaign.read_json(output / "manifest.json")
            self.assertEqual(manifest["status"], "dry_run")
            self.assertFalse(manifest["promotion_eligible"])
            self.assertEqual(
                len(campaign.read_jsonl(output / "schedule.jsonl")), 420
            )
            second = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            self.assertNotEqual(second.returncode, 0)
            self.assertIn("refusing to overwrite", second.stderr)
            resumed = subprocess.run(
                command + ["--resume"],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(resumed.returncode, 0)
            self.assertIn(
                "--resume cannot be combined with --dry-run",
                resumed.stderr,
            )
            self.assertFalse(any(output.rglob("*.tmp")))

    def test_record_contract_rejects_timing_and_accuracy_leaks(self) -> None:
        timed_task = next(
            task for task in self.schedule
            if task["role"] == "measured"
            and task["variant"] == "exact_sparse"
        )
        variant = self.variants["exact_sparse"]
        valid = _synthetic_record(
            self.config, timed_task, variant
        )
        campaign.validate_record(valid, self.config, timed_task, variant)
        for field, value, message in (
            ("verification_requested", True, "verification entered"),
            (
                "final_state_evidence_requested",
                True,
                "final export entered",
            ),
            (
                "trace_orbit_activity",
                True,
                "orbit trace entered",
            ),
            (
                "zero_estimator_shadow",
                True,
                "zero estimator entered",
            ),
            (
                "active_id_orbit_planner",
                False,
                "active_id_orbit_planner policy differs",
            ),
            (
                "internal_all_active_direct_commit",
                False,
                "internal_all_active_direct_commit policy differs",
            ),
            (
                "gate_scratch_reuse",
                False,
                "gate_scratch_reuse policy differs",
            ),
            (
                "external_diagonal_support_fast_path",
                False,
                "external_diagonal_support_fast_path policy differs",
            ),
        ):
            mutated = copy.deepcopy(valid)
            mutated[field] = value
            with self.assertRaisesRegex(ValueError, message):
                campaign.validate_record(
                    mutated, self.config, timed_task, variant
                )

        finalized = copy.deepcopy(valid)
        finalized["sparse_inverse_radix_sort_builds"] += 1
        finalized["finalization_actions"] = 1
        _, finalized_metrics = campaign.validate_record(
            finalized, self.config, timed_task, variant
        )
        self.assertEqual(
            finalized_metrics["finalization_sparse_inverse_builds"], 1
        )
        self.assertEqual(finalized_metrics["finalization_actions"], 1)

        below_trace = copy.deepcopy(valid)
        below_trace["sparse_inverse_sorted_validation_builds"] = 0
        with self.assertRaisesRegex(
            ValueError, "root sparse_inverse_sorted.*below"
        ):
            campaign.validate_record(
                below_trace, self.config, timed_task, variant
            )

        excessive_finalization = copy.deepcopy(valid)
        excessive_finalization[
            "sparse_inverse_radix_sort_builds"
        ] += 1
        with self.assertRaisesRegex(
            ValueError, "finalization inverse-build delta exceeds"
        ):
            campaign.validate_record(
                excessive_finalization,
                self.config,
                timed_task,
                variant,
            )

        direct_mismatch = copy.deepcopy(valid)
        direct_mismatch["external_all_active_direct_commits"] = 1
        with self.assertRaisesRegex(
            ValueError, "external_all_active_direct_commits differs"
        ):
            campaign.validate_record(
                direct_mismatch, self.config, timed_task, variant
            )

        diagonal_mismatch = copy.deepcopy(valid)
        diagonal_mismatch[
            "external_diagonal_support_fast_path_commits"
        ] = 0
        with self.assertRaisesRegex(
            ValueError,
            "external_diagonal_support_fast_path_commits differs",
        ):
            campaign.validate_record(
                diagonal_mismatch, self.config, timed_task, variant
            )

        policy_digest_mismatch = copy.deepcopy(valid)
        policy_digest_mismatch["execution_policy_digest"] = HEX_DIGEST
        with self.assertRaisesRegex(
            ValueError, "execution policy digest differs"
        ):
            campaign.validate_record(
                policy_digest_mismatch,
                self.config,
                timed_task,
                variant,
            )

        replay_task = next(
            task for task in self.schedule
            if task["role"] == "correctness_replay"
            and task["variant"] == "exact_sparse"
        )
        replay = _synthetic_record(
            self.config, replay_task, variant
        )
        campaign.validate_record(
            replay, self.config, replay_task, variant
        )
        mutations = (
            ("relative_l2", 1.1e-12, "relative-L2"),
            ("fidelity", 0.99, "fidelity"),
            ("norm_drift", 2.0e-12, "norm drift"),
            (
                "structural_false_zero_events",
                1,
                "false-zero count",
            ),
            (
                "final_state_amplitudes",
                (1 << int(replay_task["qubits"])) - 1,
                "full-state export",
            ),
        )
        for field, value, message in mutations:
            mutated = copy.deepcopy(replay)
            mutated[field] = value
            with self.assertRaisesRegex(ValueError, message):
                campaign.validate_record(
                    mutated, self.config, replay_task, variant
                )

    def test_checkpoint_rejects_mutation_duplication_and_wrong_hash(self) -> None:
        tasks = [
            task for task in self.schedule
            if task["role"] == "measured"
        ][:2]
        envelopes = [
            _synthetic_envelope(self.config, task) for task in tasks
        ]
        schedule_by_id = {
            str(task["task_id"]): task for task in self.schedule
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"

            def write(records: list[dict[str, Any]],
                      config_hash: str = "config") -> None:
                campaign.write_json(
                    path,
                    campaign.checkpoint_document(
                        "measured",
                        records,
                        config_sha256=config_hash,
                        schedule_sha256="schedule",
                    ),
                )

            def load() -> list[dict[str, Any]]:
                return campaign.load_checkpoint(
                    path,
                    "measured",
                    config=self.config,
                    schedule_by_id=schedule_by_id,
                    variants=self.variants,
                    config_sha256="config",
                    schedule_sha256="schedule",
                )

            write(envelopes)
            self.assertEqual(load(), envelopes)
            mutated = copy.deepcopy(envelopes)
            mutated[0]["record"]["elapsed_ns"] += 1.0
            write(mutated)
            with self.assertRaisesRegex(
                ValueError, "record hash differs"
            ):
                load()
            write([envelopes[0], envelopes[0]])
            with self.assertRaisesRegex(
                ValueError, "unknown, duplicated, or replayed"
            ):
                load()
            write(envelopes, config_hash="wrong")
            with self.assertRaisesRegex(
                ValueError, "config hash differs"
            ):
                load()

    def test_progress_completeness_rejects_missing_role_record(self) -> None:
        progress = {
            role: [
                {"task_id": task["task_id"]}
                for task in self.schedule
                if task["role"] == role
            ]
            for role in campaign.ALL_ROLES
        }
        campaign.validate_progress_completeness(
            progress, self.schedule, campaign.ALL_ROLES
        )
        progress["warmup"].pop()
        with self.assertRaisesRegex(
            ValueError, "warmup progress is incomplete"
        ):
            campaign.validate_progress_completeness(
                progress, self.schedule, campaign.ALL_ROLES
            )

    def test_inventory_and_sealed_manifest_reject_file_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_jsonl(
                root / "schedule.jsonl", [{"task": 1}]
            )
            campaign.write_json(
                root / "provenance.json",
                {
                    "config_sha256": "config",
                    "runner_sha256": "runner",
                    "orchestrator_sha256": "orchestrator",
                    "platform_sha256": "platform",
                    "schedule_sha256":
                        campaign.file_sha256(root / "schedule.jsonl"),
                },
            )
            campaign.write_jsonl(
                root / "records.jsonl", [{"record": 1}]
            )
            inventory = campaign.build_raw_inventory(
                root,
                (
                    "schedule.jsonl",
                    "provenance.json",
                    "records.jsonl",
                ),
            )
            campaign.write_json(root / "raw-inventory.json", inventory)
            manifest = {
                "schema_version": campaign.SCHEMA_VERSION,
                "experiment": campaign.EXPERIMENT,
                "status": "sealed",
                "exploratory_only": True,
                "promotion_eligible": False,
                "execution_policy_digest_required": True,
                "execution_policy_digest_scope":
                    "complete_cli_backend_execution_policy_v1",
                "schedule_sha256":
                    campaign.file_sha256(root / "schedule.jsonl"),
                "provenance_sha256":
                    campaign.file_sha256(root / "provenance.json"),
                "records_sha256":
                    campaign.file_sha256(root / "records.jsonl"),
                "raw_inventory_sha256":
                    campaign.file_sha256(root / "raw-inventory.json"),
                "raw_inventory_digest": inventory["inventory_digest"],
                "config_sha256": "config",
                "runner_sha256": "runner",
                "orchestrator_sha256": "orchestrator",
                "platform_sha256": "platform",
            }
            campaign.write_json(root / "manifest.json", manifest)
            campaign.verify_sealed_artifact(root)
            legacy_manifest = copy.deepcopy(manifest)
            legacy_manifest["schema_version"] = 1
            legacy_manifest["experiment"] = "jetson-exact-qubit-scaling"
            campaign.write_json(root / "manifest.json", legacy_manifest)
            with self.assertRaisesRegex(
                ValueError, "manifest schema differs"
            ):
                campaign.verify_sealed_artifact(root)
            campaign.write_json(root / "manifest.json", manifest)
            changed_manifest = copy.deepcopy(manifest)
            changed_manifest["runner_sha256"] = "different-runner"
            campaign.write_json(
                root / "manifest.json", changed_manifest
            )
            with self.assertRaisesRegex(
                ValueError,
                "manifest/provenance runner_sha256 differs",
            ):
                campaign.verify_sealed_artifact(root)
            campaign.write_json(root / "manifest.json", manifest)
            campaign.write_jsonl(
                root / "schedule.jsonl", [{"task": 2}]
            )
            with self.assertRaisesRegex(
                ValueError, "schedule_sha256 differs"
            ):
                campaign.verify_sealed_artifact(root)

    def _full_evidence(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        measured: list[dict[str, Any]] = []
        replays: list[dict[str, Any]] = []
        family_base = {
            "affine_reversible": 1000.0,
            "fixed_hamming": 1500.0,
            "heavy_tail_monomial": 2000.0,
        }
        initial_speedup = {
            "affine_reversible": 0.8,
            "fixed_hamming": 1.2,
            "heavy_tail_monomial": 0.7,
        }
        speedup_growth = {
            "affine_reversible": 1.18,
            "fixed_hamming": 1.10,
            "heavy_tail_monomial": 1.30,
        }
        for task in self.schedule:
            if task["role"] == "measured":
                q_step = (int(task["qubits"]) - 18) // 2
                dense_time = (
                    family_base[str(task["family"])]
                    * (2.0 ** (0.8 * q_step))
                    * (1.0 + 0.003 * int(task["pair_index"]))
                )
                speedup = (
                    initial_speedup[str(task["family"])]
                    * speedup_growth[str(task["family"])] ** q_step
                    * (1.0 + 0.002 * (int(task["pair_index"]) - 4))
                )
                elapsed = (
                    dense_time
                    if task["variant"] == "vendor_dense"
                    else dense_time / speedup
                )
                measured.append(
                    _synthetic_envelope(
                        self.config, task, elapsed_ns=elapsed
                    )
                )
            elif task["role"] == "correctness_replay":
                replays.append(
                    _synthetic_envelope(
                        self.config, task, elapsed_ns=5000.0
                    )
                )
        return measured, replays

    def _write_sealed_artifact(
        self, root: Path
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        measured, replays = self._full_evidence()
        warmups = [
            _synthetic_envelope(self.config, task, elapsed_ns=750.0)
            for task in self.schedule
            if task["role"] == "warmup"
        ]
        campaign.write_jsonl(root / "schedule.jsonl", self.schedule)
        schedule_hash = campaign.file_sha256(root / "schedule.jsonl")
        config_hash = campaign.file_sha256(CONFIG_PATH)
        platform_hash = campaign.file_sha256(
            campaign.platform_path(self.config)
        )
        runner_hash = "synthetic-sealed-binary"
        orchestrator_hash = campaign.file_sha256(RUNNER_PATH)
        campaign.write_json(
            root / "provenance.json",
            {
                "schema_version": campaign.SCHEMA_VERSION,
                "experiment": campaign.EXPERIMENT,
                "config_sha256": config_hash,
                "runner_sha256": runner_hash,
                "orchestrator_sha256": orchestrator_hash,
                "platform_sha256": platform_hash,
                "schedule_sha256": schedule_hash,
                "clock_lock_asserted": False,
            },
        )
        role_data = {
            "warmup": (
                warmups,
                "checkpoints/warmup-progress.json",
                "raw/warmups.jsonl",
            ),
            "measured": (
                measured,
                "checkpoints/measured-progress.json",
                "raw/measured.jsonl",
            ),
            "correctness_replay": (
                replays,
                "checkpoints/replay-progress.json",
                "raw/replays.jsonl",
            ),
        }
        for role, (records, checkpoint, raw) in role_data.items():
            campaign.write_json(
                root / checkpoint,
                campaign.checkpoint_document(
                    role,
                    records,
                    config_sha256=config_hash,
                    schedule_sha256=schedule_hash,
                ),
            )
            campaign.write_jsonl(root / raw, records)
        index = campaign.records_index(measured, replays)
        campaign.write_jsonl(root / "records.jsonl", index)
        inventory_paths = (
            "schedule.jsonl",
            "provenance.json",
            "records.jsonl",
            "checkpoints/warmup-progress.json",
            "checkpoints/measured-progress.json",
            "checkpoints/replay-progress.json",
            "raw/warmups.jsonl",
            "raw/measured.jsonl",
            "raw/replays.jsonl",
        )
        inventory = campaign.build_raw_inventory(
            root, inventory_paths
        )
        campaign.write_json(root / "raw-inventory.json", inventory)
        campaign.write_json(
            root / "manifest.json",
            {
                "schema_version": campaign.SCHEMA_VERSION,
                "experiment": campaign.EXPERIMENT,
                "status": "sealed",
                "qualification": "exploratory_only",
                "exploratory_only": True,
                "promotion_eligible": False,
                "execution_policy_digest_required": True,
                "execution_policy_digest_scope":
                    "complete_cli_backend_execution_policy_v1",
                "qualification_reasons": [
                    "single_seed",
                    "single_thermal_block",
                    "unlocked_clocks",
                ],
                "negative_results_preserved": True,
                "config_sha256": config_hash,
                "runner_sha256": runner_hash,
                "orchestrator_sha256": orchestrator_hash,
                "platform_sha256": platform_hash,
                "schedule_sha256": schedule_hash,
                "provenance_sha256": campaign.file_sha256(
                    root / "provenance.json"
                ),
                "records_sha256": campaign.file_sha256(
                    root / "records.jsonl"
                ),
                "raw_inventory_sha256": campaign.file_sha256(
                    root / "raw-inventory.json"
                ),
                "raw_inventory_digest": inventory["inventory_digest"],
                "schedule_records": 420,
                "warmup_records": 90,
                "measured_records": 300,
                "correctness_replay_records": 30,
                "records": 300,
                "seed_count": 1,
                "thermal_block_count": 1,
                "same_binary_required": True,
                "timed_export_forbidden": True,
                "timed_verification_forbidden": True,
                "timed_trace_forbidden": True,
            },
        )
        return measured, replays

    def test_summarizer_loads_the_sealed_binary_evidence_contract(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected_measured, expected_replays = (
                self._write_sealed_artifact(root)
            )
            measured, replays, manifest = (
                summarizer.load_and_validate(root, CONFIG_PATH)
            )
            self.assertEqual(measured, expected_measured)
            self.assertEqual(replays, expected_replays)
            self.assertEqual(
                manifest["runner_sha256"],
                "synthetic-sealed-binary",
            )
            summary = summarizer.summarize_records(
                measured, replays, manifest
            )
            self.assertEqual(summary["paired_repeat_count"], 150)
            self.assertEqual(
                summary["source_evidence"]["runner_sha256"],
                "synthetic-sealed-binary",
            )

    def test_join_validation_rejects_missing_duplicate_and_mutated_pairs(
        self,
    ) -> None:
        measured, replays = self._full_evidence()
        campaign.validate_campaign_joins(
            measured, replays, self.schedule
        )
        with self.assertRaisesRegex(
            ValueError, "measured checkpoint is incomplete"
        ):
            campaign.validate_campaign_joins(
                measured[:-1], replays, self.schedule
            )
        duplicated = measured + [measured[0]]
        with self.assertRaisesRegex(
            ValueError, "pair is incomplete"
        ):
            campaign.validate_campaign_joins(
                duplicated, replays, self.schedule
            )
        mutated = copy.deepcopy(measured)
        mutated[0]["joins"]["build_digest"] = HEX_DIGEST
        with self.assertRaisesRegex(
            ValueError, "timed/replay build_digest differs"
        ):
            campaign.validate_campaign_joins(
                mutated, replays, self.schedule
            )

    def test_summary_preserves_negatives_and_reports_q_scaling(self) -> None:
        measured, replays = self._full_evidence()
        manifest = {
            "exploratory_only": True,
            "promotion_eligible": False,
            "negative_results_preserved": True,
            "execution_policy_digest_required": True,
            "execution_policy_digest_scope":
                "complete_cli_backend_execution_policy_v1",
            "qualification_reasons": [
                "single_seed",
                "single_thermal_block",
                "unlocked_clocks",
            ],
            "seed_count": 1,
            "thermal_block_count": 1,
            "config_sha256": "config",
            "runner_sha256": "runner",
            "orchestrator_sha256": "orchestrator",
            "platform_sha256": "platform",
            "schedule_sha256": "schedule",
            "provenance_sha256": "provenance",
            "records_sha256": "records",
            "raw_inventory_sha256": "inventory",
            "raw_inventory_digest": "inventory-digest",
        }
        summary = summarizer.summarize_records(
            measured, replays, manifest
        )
        self.assertEqual(summary["paired_repeat_count"], 150)
        self.assertEqual(summary["cell_count"], 15)
        self.assertEqual(summary["family_count"], 3)
        self.assertEqual(summary["seed_count"], 1)
        self.assertEqual(summary["thermal_block_count"], 1)
        self.assertTrue(summary["exploratory_only"])
        self.assertFalse(summary["promotion_eligible"])
        self.assertGreater(summary["negative_repeat_count"], 0)
        self.assertEqual(
            summary["negative_repeat_count"],
            len(summary["negative_repeats"]),
        )
        self.assertEqual(summary["false_zero_events_total"], 0)
        self.assertEqual(
            summary["finalization_sparse_inverse_builds_total"], 0
        )
        self.assertFalse(
            summary["sealed_variant_policy"]["vendor_dense"][
                "internal_all_active_direct_commit"
            ]
        )
        self.assertTrue(
            summary["sealed_variant_policy"]["exact_sparse"][
                "internal_all_active_direct_commit"
            ]
        )
        self.assertFalse(
            summary["sealed_variant_policy"]["vendor_dense"][
                "gate_scratch_reuse"
            ]
        )
        self.assertTrue(
            summary["sealed_variant_policy"]["exact_sparse"][
                "gate_scratch_reuse"
            ]
        )
        self.assertFalse(
            summary["sealed_variant_policy"]["vendor_dense"][
                "external_diagonal_support_fast_path"
            ]
        )
        self.assertTrue(
            summary["sealed_variant_policy"]["exact_sparse"][
                "external_diagonal_support_fast_path"
            ]
        )
        self.assertEqual(
            summary["sealed_variant_policy"]["exact_sparse"][
                "execution_policy_digest"
            ],
            campaign.execution_policy_digest(
                self.config, self.variants["exact_sparse"]
            ),
        )
        self.assertGreater(
            summary[
                "external_diagonal_support_fast_path_commits_total"
            ],
            0,
        )
        self.assertTrue(
            all(
                len(cell["negative_repeat_ids"])
                == cell["negative_repeat_count"]
                for cell in summary["cells"]
            )
        )
        for scaling in summary["family_q_scaling"]:
            self.assertEqual(
                scaling["qubit_points"], [18, 20, 22, 24, 26]
            )
            self.assertTrue(
                math.isfinite(
                    scaling[
                        "dense_log2_elapsed_ns_per_qubit"
                    ]["slope"]
                )
            )
            self.assertTrue(
                math.isfinite(
                    scaling[
                        "sparse_log2_elapsed_ns_per_qubit"
                    ]["slope"]
                )
            )
            self.assertIsNotNone(
                scaling[
                    "first_observed_q_with_median_speedup_ge_1"
                ]
            )
            self.assertIsNotNone(
                scaling["modeled_equal_time_crossover_q"]
            )
        repeat = summary["paired_repeats"][0]
        for field in (
            "exact_final_block_density",
            "exact_peak_block_density",
            "peak_memory_reduction_fraction",
            "persistent_memory_reduction_fraction",
            "candidate_blocks_total",
            "finalization_actions",
            "finalization_sparse_inverse_builds",
            "external_all_active_direct_commits",
            "external_diagonal_support_fast_path_commits",
            "dense_execution_policy_digest",
            "sparse_execution_policy_digest",
            "sparse_inverse_radix_sort_builds",
            "sparse_inverse_sorted_validation_builds",
            "correctness_replay",
        ):
            self.assertIn(field, repeat)
        self.assertEqual(
            repeat["sparse_execution_policy_digest"],
            campaign.execution_policy_digest(
                self.config, self.variants["exact_sparse"]
            ),
        )


if __name__ == "__main__":
    unittest.main()
