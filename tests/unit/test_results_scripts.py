#!/usr/bin/env python3
"""Regression tests for sparseQ's JSONL evidence-processing scripts."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIRECTORY = REPOSITORY_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIRECTORY))

import calibrate_auto  # noqa: E402
import confirmation_schedule  # noqa: E402
import run_paper_a_confirmation  # noqa: E402
import summarize_paper_a_confirmation  # noqa: E402
import summarize_paper_a  # noqa: E402
import summarize_results  # noqa: E402


SCREENING_GENERATOR = SCRIPTS_DIRECTORY / "generate_paper_screening_tex.py"
ARTIFACT_VALUES_GENERATOR = (
    SCRIPTS_DIRECTORY / "generate_paper_artifact_values_tex.py"
)
CONFIRMATION_GENERATOR = (
    SCRIPTS_DIRECTORY / "generate_paper_confirmation_tex.py"
)


def measurement(
    backend: str,
    ratio: float,
    elapsed_ns: float,
    *,
    gate: str = "rz",
    target_class: str = "low",
    target: int | None = None,
    precision: str = "fp64",
    qubits: int = 12,
    block_bits: int = 6,
    hostname: str = "jetson-thor",
    record_type: str = "measurement",
    seed: int = 41,
    max_deferred_monomial_actions: int = 1024,
) -> dict[str, object]:
    effective_target = target if target is not None else 0
    algebra_class = {
        "h": "mixing",
        "rz": "general_diagonal",
    }.get(gate, "signed_monomial")
    semantic_suffix = hashlib.sha256(
        f"{gate}:{effective_target}:none".encode("utf-8")
    ).hexdigest()[:16]
    result: dict[str, object] = {
        "schema_version": 1,
        "record_type": record_type,
        "benchmark": "cpu_gate",
        "backend": backend,
        "precision": precision,
        "qubits": qubits,
        "block_bits": block_bits,
        "density": ratio,
        "active_block_ratio": ratio,
        "gate": gate,
        "algebra_class": algebra_class,
        "arity": 1,
        "target_signature": str(effective_target),
        "target": effective_target,
        "target_stride": 1 << effective_target,
        "control_count": 0,
        "control_signature": "none",
        "gate_semantic_digest": f"fnv1a64-gate-v1:{semantic_suffix}",
        "target_class": target_class,
        "elapsed_ns": elapsed_ns,
        "iteration": 0,
        "seed": seed,
        "warmup_iterations": 10,
        "measured_iterations": 100,
        "gate_trace_reserve": 110,
        "device": "NVIDIA Jetson AGX Thor",
        "hostname": hostname,
        "git_sha": "0123456789abcdef",
        "version": "0.1.0",
        "build_type": "release",
        "build_flags": "CXX20;-O3;-Werror",
        "compiler": "GCC 13",
        "cuda_runtime_version": 13000,
        "cuda_driver_version": 13000,
        "compute_capability": "11.0",
        "compiled_cuda_architectures": "110",
        "power_profile": "MAXN",
        "timing_scope": "one ApplyGate call",
        "source_file": "measurements.jsonl",
        "source_line": 1,
    }
    if record_type == "cuda_gate_raw":
        sparse = backend == "block_sparse_cuda"
        result.update(
            {
                "benchmark": "cuda_gate",
                "case_id": (
                    f"{gate}-q{qubits}-b{block_bits}-t{effective_target}"
                    f"-a{ratio}-s{seed}"
                ),
                "implementation_variant": (
                    "sparse_gate_algebra" if sparse else "dense_cuda"
                ),
                "algebra_class": algebra_class,
                "arity": 1,
                "target_signature": str(effective_target),
                "target_locality": target_class,
                "control_count": 0,
                "control_signature": "none",
                "control_locality": "none",
                "certified_support_fast_path": True,
                "external_diagonal_support_fast_path": True,
                "finiteness_precondition": "none",
                "trace_orbit_activity": True,
                "deferred_monomial_epoch": True,
                "affine_phase_compiler": False,
                "block_phase_frame": True,
                "active_id_orbit_planner": False,
                "max_deferred_monomial_actions":
                    max_deferred_monomial_actions,
                "support_proof": (
                    "signed_permutation" if sparse else "none"
                ),
                "orbit_activity_traced": sparse,
                "data_motion": (
                    "sparse_payload_kernel"
                    if sparse
                    else "dense_payload_kernel"
                ),
                "payload_stationary": False,
                "payload_traffic_exact": False,
                "directory_materialized": False,
                "phase_frame_materialized": False,
                "finiteness_certificate_scanned": False,
                "metadata_program_flushed": False,
                "metadata_program_append_ns": 0.0,
                "metadata_epoch_depth": 0,
                "metadata_program_actions_pending": 0,
                "metadata_program_actions_flushed": 0,
            }
        )
    return result


def boundary_measurement(
    backend: str,
    *,
    apply_elapsed_ns: float,
    finalize_elapsed_ns: float,
    pending_actions: int,
) -> dict[str, object]:
    result = measurement(
        backend,
        0.25,
        apply_elapsed_ns + finalize_elapsed_ns,
        gate="x",
        target_class="external",
        target=8,
        record_type="cuda_gate_raw",
    )
    sparse = backend == "block_sparse_cuda"
    metadata_bytes_read = 64 if pending_actions else 0
    metadata_bytes_written = 32 if pending_actions else 0
    result.update(
        {
            "trace_orbit_activity": False,
            "orbit_activity_traced": False,
            "data_motion": (
                "metadata_program_append"
                if pending_actions
                else ("sparse_payload_kernel" if sparse else "dense_payload_kernel")
            ),
            "payload_stationary": pending_actions != 0,
            "payload_traffic_exact": pending_actions != 0,
            "metadata_program_append_ns": (
                apply_elapsed_ns if pending_actions else 0.0
            ),
            "metadata_epoch_depth": pending_actions,
            "metadata_program_actions_pending": pending_actions,
            "metadata_program_actions_flushed": 0,
            "gate_trace_reserve": 1,
            "pre_state_policy": "fresh_backend_import_per_iteration",
            "measurement_boundary":
                calibrate_auto.BOUNDARY_MEASUREMENT,
            "timing_scope": calibrate_auto.BOUNDARY_TIMING_SCOPE,
            "apply_gate_elapsed_ns": apply_elapsed_ns,
            "boundary_finalize_elapsed_ns": finalize_elapsed_ns,
            "boundary_finalize_invoked": True,
            "boundary_finalization_actions": pending_actions,
            "boundary_finalization_metadata_bytes_read":
                metadata_bytes_read,
            "boundary_finalization_metadata_bytes_written":
                metadata_bytes_written,
            "boundary_backend_finalization_elapsed_ns": (
                finalize_elapsed_ns if pending_actions else 0.0
            ),
            "post_boundary_metadata_program_actions_pending": 0,
        }
    )
    return result


def cuda_finalize(
    backend: str,
    elapsed_ns: float,
    *,
    digest: str = "fnv1a64:0123456789abcdef",
) -> dict[str, object]:
    result = measurement(
        backend,
        0.25,
        elapsed_ns,
        gate="x",
        target=5,
        record_type="cuda_gate_raw",
    )
    for field in (
        "density",
        "active_block_ratio",
        "algebra_class",
        "arity",
        "target_class",
        "target_locality",
        "target",
        "target_stride",
        "control_count",
        "control_locality",
        "iteration",
        "support_proof",
        "orbit_activity_traced",
        "data_motion",
        "payload_stationary",
        "payload_traffic_exact",
        "directory_materialized",
        "phase_frame_materialized",
        "finiteness_certificate_scanned",
        "metadata_program_flushed",
        "metadata_program_append_ns",
        "metadata_epoch_depth",
        "metadata_program_actions_pending",
        "metadata_program_actions_flushed",
    ):
        result.pop(field, None)
    sparse = backend == "block_sparse_cuda"
    metadata_elapsed = elapsed_ns * (0.25 if sparse else 0.0)
    result.update(
        {
            "record_type": "cuda_gate_finalize",
            "requested_block_density": 0.25,
            "timing_scope": (
                "host_wall_Finalize_plus_optional_ExportState"
            ),
            "final_export_enabled": True,
            "metadata_finalize_elapsed_ns": metadata_elapsed,
            "state_export_elapsed_ns": elapsed_ns - metadata_elapsed,
            "finalization_actions": 2 if sparse else 0,
            "finalization_metadata_bytes_read": 64 if sparse else 0,
            "finalization_metadata_bytes_written": 32 if sparse else 0,
            "final_state_amplitudes": 4096,
            "final_state_digest": digest,
            "peak_allocated_bytes": 65536,
        }
    )
    return result


class PaperASummaryTest(unittest.TestCase):
    def test_summary_requires_sealed_paired_dense_replays(self) -> None:
        def result(elapsed: float, digest: str, verification_backend: str | None = None) -> dict[str, object]:
            value: dict[str, object] = {
                "status": "PASS", "backend_timed_region_ns": elapsed,
                "circuit_semantic_digest": digest,
            }
            if verification_backend is not None:
                value["verification_backend"] = verification_backend
            return value

        records = []
        for seed, dense, sparse in ((41, 100.0, 50.0), (97, 300.0, 150.0)):
            for variant, elapsed in (("dense", dense), ("certificate", sparse)):
                records.append({"family": "hybrid", "variant": variant, "seed": seed,
                                "qualification": "exploratory_only",
                                "timed": result(elapsed, f"circuit-{seed}"),
                                "replay": result(elapsed, f"circuit-{seed}", "dense_cuda")})
        payload = json.dumps(records).encode("utf-8")
        digest = __import__("hashlib").sha256(payload).hexdigest()
        manifest = {"schema_version": 1, "experiment": "jetson-paper-a-screening",
                    "qualification": "exploratory_only", "records": len(records),
                    "records_sha256": digest}
        summary = summarize_paper_a.summarize(records, manifest, digest)
        certificate = summary["families"][0]["variants"]["certificate"]
        self.assertEqual(certificate["paired_records"], 2)
        self.assertEqual(certificate["dense_over_variant_median"], 2.0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            summarize_paper_a.summarize(records, manifest, "not-the-digest")
        duplicate = [*records, records[0]]
        duplicate_manifest = {**manifest, "records": len(duplicate)}
        duplicate_digest = __import__("hashlib").sha256(
            json.dumps(duplicate).encode("utf-8")).hexdigest()
        duplicate_manifest["records_sha256"] = duplicate_digest
        with self.assertRaisesRegex(ValueError, "duplicate family/variant/seed"):
            summarize_paper_a.summarize(duplicate, duplicate_manifest, duplicate_digest)


class PaperAScreeningTexTest(unittest.TestCase):
    def test_generator_binds_all_families_to_checked_manifest(self) -> None:
        families = []
        for index, family in enumerate((
            "hybrid", "reversible", "phase", "transition", "hamming",
            "qft", "qaoa", "adverse",
        ), start=1):
            families.append({
                "family": family,
                "variants": {"certificate": {
                    "dense_over_variant_median": float(index),
                }},
            })
        records_sha256 = "a" * 64
        summary = {
            "experiment": "jetson-paper-a-screening-summary",
            "qualification": "exploratory_only",
            "source": {
                "records_sha256": records_sha256,
                "manifest_records": 48,
            },
            "families": families,
        }
        manifest = {
            "experiment": "jetson-paper-a-screening",
            "records": 48,
            "records_sha256": records_sha256,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            manifest_path = root / "manifest.json"
            output_path = root / "screening.tex"
            summary_path.write_text(json.dumps(summary), encoding="utf-8")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(SCREENING_GENERATOR),
                 "--summary", str(summary_path), "--manifest", str(manifest_path),
                 "--output", str(output_path)],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            generated = output_path.read_text(encoding="utf-8")
            self.assertIn("\\newcommand{\\ScreeningRecordCount}{48}", generated)
            self.assertIn("\\newcommand{\\ScreeningHybridSpeedup}{1.000}", generated)
            self.assertIn("\\newcommand{\\ScreeningRandomSpeedup}{8.000}", generated)

            manifest["records_sha256"] = "b" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            rejected = subprocess.run(
                [sys.executable, str(SCREENING_GENERATOR),
                 "--summary", str(summary_path), "--manifest", str(manifest_path),
                 "--output", str(output_path)],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("not bound", rejected.stderr)


class PaperArtifactValuesTexTest(unittest.TestCase):
    def test_generator_rebuilds_frozen_values_and_rejects_unbound_summary(self) -> None:
        processed = REPOSITORY_ROOT / "data/processed/jetson"
        raw = REPOSITORY_ROOT / "data/raw/jetson"
        arguments = [
            sys.executable, str(ARTIFACT_VALUES_GENERATOR),
            "--summary", str(processed / "gate_summary_20260722T231337Z.json"),
            "--calibration", str(processed / "auto_q22_b12_t11_fp32_20260722T231337Z.json"),
            "--cpu-raw", str(raw / "benchmarks/cpu_gate_20260722T231337Z.jsonl"),
            "--cuda-raw", str(raw / "benchmarks/cuda_gate_20260722T231337Z.jsonl"),
            "--correctness", str(raw / "correctness/correctness_20260722T231337Z.jsonl"),
            "--auto-correctness", str(raw / "correctness/auto_cuda_20260722T231337Z.jsonl"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_path = root / "artifact-values.tex"
            completed = subprocess.run(
                [*arguments, "--output", str(output_path)],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            generated = output_path.read_text(encoding="utf-8")
            self.assertIn("\\newcommand{\\CorrectnessCases}{70}", generated)
            self.assertIn("\\newcommand{\\PFFiftyOne}{1.831}", generated)
            self.assertIn("\\newcommand{\\CalibratedCrossover}{5.17}", generated)
            self.assertIn(
                "\\newcommand{\\FPTwoMaxRelLTwoPlot}{3.51879924e-07}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\FPFourMaxNormDriftPlot}{9.48676936e-15}",
                generated,
            )

            summary = json.loads((processed / "gate_summary_20260722T231337Z.json").read_text(encoding="utf-8"))
            summary["source_sha256"]["data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl"] = "0" * 64
            tampered = root / "tampered-summary.json"
            tampered.write_text(json.dumps(summary), encoding="utf-8")
            rejected = subprocess.run(
                [*arguments[:3], str(tampered), *arguments[4:], "--output", str(output_path)],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("not bound", rejected.stderr)


class PaperAConfirmationTexTest(unittest.TestCase):
    def test_generator_binds_qualified_density_and_memory_evidence(self) -> None:
        processed = REPOSITORY_ROOT / "data/processed/jetson"
        raw = REPOSITORY_ROOT / "data/raw/jetson"
        summary_path = (
            processed
            / "paper_a_confirmation_20260726T_locked_current_source_v1.json"
        )
        manifest_path = (
            raw
            / "paper-a-confirmation/20260726T-locked-current-source-v1"
            / "manifest.json"
        )
        records_path = manifest_path.with_name("records.json")
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "confirmation.tex"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(CONFIRMATION_GENERATOR),
                    "--records",
                    str(records_path),
                    "--summary",
                    str(summary_path),
                    "--manifest",
                    str(manifest_path),
                    "--output",
                    str(output_path),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            generated = output_path.read_text(encoding="utf-8")
            self.assertIn(
                "\\newcommand{\\ConfirmationReversible"
                "MeanBlockDensityPercent}{0.3906}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "FinalBlockDensityPercent}{25.0000}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationQft"
                "PeakSparseToDense}{2.0201}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationAdverse"
                "PersistentSparseToDense}{1.0337}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseRuntimeMs}{3.349}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseRuntimeCiLowMs}{",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseRuntimeCiHighMs}{",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseKiloGatesPerSecond}{80.619}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseThroughputCiLow}{",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybrid"
                "SparseThroughputCiHigh}{",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationAdverse"
                "DenseKiloGatesPerSecond}{58.923}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybridSpeedup}{1.853}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationReplayRecordCount}{200}",
                generated,
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationMaxRelativeLTwo}"
                "{1.79140462e-06}",
                generated,
            )

    def test_generator_binds_unpromoted_thermal_confirmation(self) -> None:
        processed = REPOSITORY_ROOT / "data/processed/jetson"
        raw = REPOSITORY_ROOT / "data/raw/jetson"
        summary_path = (
            processed
            / "paper_a_confirmation_20260725T_unlocked_checkpoint_v1.json"
        )
        manifest_path = (
            raw
            / "paper-a-confirmation/20260725T-unlocked-checkpoint-v1"
            / "manifest.json"
        )
        records_path = manifest_path.with_name("records.json")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_path = root / "confirmation.tex"
            arguments = [
                sys.executable, str(CONFIRMATION_GENERATOR),
                "--records", str(records_path),
                "--summary", str(summary_path),
                "--manifest", str(manifest_path),
                "--output", str(output_path),
            ]
            completed = subprocess.run(
                arguments, check=False, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            generated = output_path.read_text(encoding="utf-8")
            self.assertIn(
                "\\newcommand{\\ConfirmationRecordCount}{200}", generated
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationHybridSpeedup}{2.456}", generated
            )
            self.assertIn(
                "\\newcommand{\\ConfirmationAdverseSpeedup}{0.073}", generated
            )

            tampered_manifest = root / "tampered-manifest.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["records"] = 199
            tampered_manifest.write_text(json.dumps(payload), encoding="utf-8")
            rejected = subprocess.run(
                [
                    sys.executable, str(CONFIRMATION_GENERATOR),
                    "--records", str(records_path),
                    "--summary", str(summary_path),
                    "--manifest", str(tampered_manifest),
                    "--output", str(output_path),
                ],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("not bound", rejected.stderr)

            tampered_records = root / "tampered-records.json"
            records = json.loads(records_path.read_text(encoding="utf-8"))
            records[0]["variant"] = "tampered"
            tampered_records.write_text(json.dumps(records), encoding="utf-8")
            rejected = subprocess.run(
                [
                    sys.executable, str(CONFIRMATION_GENERATOR),
                    "--records", str(tampered_records),
                    "--summary", str(summary_path),
                    "--manifest", str(manifest_path),
                    "--output", str(output_path),
                ],
                check=False, capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("raw records", rejected.stderr)


class ConfirmationScheduleTest(unittest.TestCase):
    def test_schedule_fully_crosses_independent_axes_and_pairs_variants(self) -> None:
        schedule = confirmation_schedule.build_schedule(
            instance_seeds=[11, 13], layout_seeds=[17, 19],
            system_replicates=[0, 1], thermal_blocks=[0, 1, 2],
            cells=[{"id": "favorable"}, {"id": "adverse"}],
            variants=["dense", "sparse"], campaign_seed=23,
        )
        self.assertEqual(len(schedule), 2 * 2 * 2 * 3 * 2 * 2)
        self.assertEqual(
            {task["global_randomized_order"] for task in schedule},
            set(range(len(schedule))),
        )
        pair_members: dict[str, list[dict[str, object]]] = {}
        for task in schedule:
            pair_members.setdefault(str(task["pair_id"]), []).append(task)
        self.assertEqual(len(pair_members), 2 * 2 * 2 * 3 * 2)
        for members in pair_members.values():
            self.assertEqual({member["variant"] for member in members},
                             {"dense", "sparse"})
            self.assertEqual(len(members), 2)
        crossed = {
            (task["instance_seed"], task["layout_seed"],
             task["system_replicate"], task["thermal_block"])
            for task in schedule
        }
        self.assertEqual(len(crossed), 2 * 2 * 2 * 3)

    def test_schedule_rejects_cosmetic_or_duplicate_axes(self) -> None:
        with self.assertRaisesRegex(ValueError, "instance_seeds"):
            confirmation_schedule.build_schedule(
                instance_seeds=[1, 1], layout_seeds=[2],
                system_replicates=[0], thermal_blocks=[0],
                cells=[{"id": "cell"}], variants=["dense"], campaign_seed=1,
            )

    def test_paper_a_confirmation_config_derives_actual_circuit_seeds(self) -> None:
        config_path = (
            REPOSITORY_ROOT / "configs/experiments/jetson-paper-a-confirmation.json"
        )
        config = run_paper_a_confirmation.load_config(config_path)
        schedule = confirmation_schedule.build_schedule(
            instance_seeds=config["instance_seeds"],
            layout_seeds=config["layout_seeds"],
            system_replicates=config["system_replicates"],
            thermal_blocks=config["thermal_blocks"], cells=config["families"],
            variants=[variant["id"] for variant in config["variants"]],
            campaign_seed=config["campaign_seed"],
        )
        self.assertEqual(len(schedule), 200)
        hybrid = next(family for family in config["families"]
                      if family["id"] == "hybrid")
        first = run_paper_a_confirmation.effective_seed(
            instance_seed=41, layout_seed=17, family_id="hybrid"
        )
        second = run_paper_a_confirmation.effective_seed(
            instance_seed=97, layout_seed=17, family_id="hybrid"
        )
        self.assertNotEqual(first, second)
        self.assertEqual(
            first,
            run_paper_a_confirmation.effective_seed(
                instance_seed=41, layout_seed=17, family_id=hybrid["id"]
            ),
        )

    def test_confirmation_commands_isolate_timed_and_trace_replay_work(self) -> None:
        config_path = (
            REPOSITORY_ROOT
            / "configs/experiments/jetson-paper-a-confirmation.json"
        )
        config = run_paper_a_confirmation.load_config(config_path)
        family = next(
            item for item in config["families"] if item["id"] == "hybrid"
        )
        certificate = next(
            item for item in config["variants"]
            if item["id"] == "certificate"
        )
        dense = next(
            item for item in config["variants"] if item["id"] == "dense"
        )

        timed = run_paper_a_confirmation.command_for(
            Path("/runner"), Path("/platform"), config, family, certificate,
            123, role=run_paper_a_confirmation.TIMED_ROLE,
            output=Path("/timed.jsonl"),
        )
        self.assertIn("--active-id-orbit-planner", timed)
        self.assertIn("--external-diagonal-support-fast-path", timed)
        self.assertNotIn("--no-active-id-orbit-planner", timed)
        self.assertIn("--no-trace-orbit-activity", timed)
        self.assertIn("--no-trace-nonzero-amplitudes", timed)
        self.assertNotIn("--trace-orbit-activity", timed)
        self.assertNotIn("--trace-nonzero-amplitudes", timed)
        self.assertIn("--no-verify-final-state", timed)
        self.assertIn("--no-final-state-evidence", timed)

        correctness = run_paper_a_confirmation.command_for(
            Path("/runner"), Path("/platform"), config, family, certificate,
            123, role=run_paper_a_confirmation.CORRECTNESS_REPLAY_ROLE,
            output=Path("/correctness.jsonl"),
        )
        self.assertIn("--active-id-orbit-planner", correctness)
        self.assertIn("--no-trace-orbit-activity", correctness)
        self.assertIn("--no-trace-nonzero-amplitudes", correctness)
        self.assertNotIn("--trace-orbit-activity", correctness)
        self.assertNotIn("--trace-nonzero-amplitudes", correctness)
        self.assertIn("--verify-final-state", correctness)
        self.assertIn("--final-state-evidence", correctness)

        support_trace = run_paper_a_confirmation.command_for(
            Path("/runner"), Path("/platform"), config, family, certificate,
            123, role=run_paper_a_confirmation.SUPPORT_TRACE_REPLAY_ROLE,
            output=Path("/support-trace.jsonl"),
        )
        self.assertIn("--active-id-orbit-planner", support_trace)
        self.assertIn("--trace-orbit-activity", support_trace)
        self.assertIn("--trace-nonzero-amplitudes", support_trace)
        self.assertNotIn("--no-trace-orbit-activity", support_trace)
        self.assertNotIn("--no-trace-nonzero-amplitudes", support_trace)
        self.assertIn("--verify-final-state", support_trace)
        self.assertIn("--final-state-evidence", support_trace)

        dense_timed = run_paper_a_confirmation.command_for(
            Path("/runner"), Path("/platform"), config, family, dense,
            123, role=run_paper_a_confirmation.TIMED_ROLE,
            output=Path("/dense.jsonl"),
        )
        self.assertIn("--no-active-id-orbit-planner", dense_timed)
        self.assertNotIn("--active-id-orbit-planner", dense_timed)
        self.assertIn(
            "--no-external-diagonal-support-fast-path", dense_timed
        )

    def test_auto_portfolio_calibration_template_builds_command(self) -> None:
        source_path = (
            REPOSITORY_ROOT
            / "configs/experiments/jetson-paper-a-confirmation.json"
        )
        source = json.loads(source_path.read_text(encoding="utf-8"))
        automatic = {
            **source["variants"][1],
            "id": "auto",
            "backend": "auto_cuda_cuquantum_portfolio",
            "calibration_template": (
                "data/processed/auto-confirmation/"
                "{family}-{effective_seed}.json"
            ),
        }
        source["variants"].append(automatic)
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "config.json"
            config_path.write_text(json.dumps(source), encoding="utf-8")
            config = run_paper_a_confirmation.load_config(config_path)

        family = next(
            item for item in config["families"] if item["id"] == "hybrid"
        )
        variant = next(
            item for item in config["variants"] if item["id"] == "auto"
        )
        command = run_paper_a_confirmation.command_for(
            Path("/runner"),
            Path("/platform"),
            config,
            family,
            variant,
            123,
            role=run_paper_a_confirmation.TIMED_ROLE,
            output=Path("/output.jsonl"),
        )
        calibration_index = command.index("--calibration")
        self.assertEqual(
            Path(command[calibration_index + 1]),
            (
                REPOSITORY_ROOT
                / "data/processed/auto-confirmation/hybrid-123.json"
            ).resolve(),
        )

        for changed, message in (
            (
                {
                    **automatic,
                    "calibration_template": None,
                },
                "calibration_template is required",
            ),
            (
                {
                    **automatic,
                    "calibration_template": "calibration/{family}.json",
                },
                "must contain",
            ),
        ):
            invalid = json.loads(source_path.read_text(encoding="utf-8"))
            invalid["variants"].append(changed)
            with tempfile.TemporaryDirectory() as temporary:
                invalid_path = Path(temporary) / "invalid.json"
                invalid_path.write_text(
                    json.dumps(invalid), encoding="utf-8"
                )
                with self.assertRaisesRegex(ValueError, message):
                    run_paper_a_confirmation.load_config(invalid_path)

        forbidden = json.loads(source_path.read_text(encoding="utf-8"))
        forbidden["variants"][0]["calibration_template"] = (
            "calibration/{family}-{effective_seed}.json"
        )
        with tempfile.TemporaryDirectory() as temporary:
            forbidden_path = Path(temporary) / "forbidden.json"
            forbidden_path.write_text(
                json.dumps(forbidden), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, "calibration_template is not valid"
            ):
                run_paper_a_confirmation.load_config(forbidden_path)

    def test_calibration_inventory_rejects_missing_and_changed_files(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            variant = {
                "id": "auto",
                "backend": "auto_cuda_cuquantum_portfolio",
                "calibration_template": str(
                    root / "{family}-{effective_seed}.json"
                ),
            }
            family = {"id": "hybrid"}
            families = {"hybrid": family}
            variants = {"auto": variant}
            schedule = [
                {
                    "variant": "auto",
                    "cell_id": "hybrid",
                    "effective_seed": seed,
                }
                for seed in (11, 13)
            ]
            first = root / "hybrid-11.json"
            first.write_bytes(b"first calibration")
            with self.assertRaisesRegex(
                ValueError, "calibration artifact is missing"
            ):
                run_paper_a_confirmation.build_calibration_artifact_inventory(
                    schedule, families, variants
                )

            second = root / "hybrid-13.json"
            second.write_bytes(b"second calibration")
            inventory = (
                run_paper_a_confirmation
                .build_calibration_artifact_inventory(
                    schedule, families, variants
                )
            )
            self.assertEqual(len(inventory), 2)
            binding = run_paper_a_confirmation.calibration_inventory_binding(
                inventory
            )
            self.assertEqual(
                binding["calibration_artifact_inventory"], inventory
            )
            self.assertRegex(
                binding["calibration_artifact_inventory_sha256"],
                r"^[0-9a-f]{64}$",
            )

            index = run_paper_a_confirmation.calibration_inventory_index(
                inventory
            )
            identity = run_paper_a_confirmation.calibration_identity_for(
                index, variant, family, 11
            )
            self.assertIsNotNone(identity)
            first.write_bytes(b"changed calibration")
            with self.assertRaisesRegex(
                ValueError, "changed after inventory"
            ):
                run_paper_a_confirmation.validate_calibration_binding(
                    {"calibration_digest": identity["calibration_digest"]},
                    variant,
                    family,
                    11,
                    identity,
                    role_label="timed",
                )

    def test_calibration_digest_must_match_runner_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "hybrid-17.json"
            path.write_bytes(b"hello")
            variant = {
                "id": "auto",
                "backend": "auto_cuda_cuquantum_portfolio",
                "calibration_template": str(
                    path.parent / "{family}-{effective_seed}.json"
                ),
            }
            family = {"id": "hybrid"}
            schedule = [{
                "variant": "auto",
                "cell_id": "hybrid",
                "effective_seed": 17,
            }]
            inventory = (
                run_paper_a_confirmation
                .build_calibration_artifact_inventory(
                    schedule,
                    {"hybrid": family},
                    {"auto": variant},
                )
            )
            identity = inventory[0]
            self.assertEqual(
                identity["calibration_digest"],
                "fnv1a64:a430d84680aabd0b",
            )
            run_paper_a_confirmation.validate_calibration_binding(
                {"calibration_digest": identity["calibration_digest"]},
                variant,
                family,
                17,
                identity,
                role_label="timed",
            )
            with self.assertRaisesRegex(
                ValueError, "calibration digest mismatch"
            ):
                run_paper_a_confirmation.validate_calibration_binding(
                    {"calibration_digest": "fnv1a64:0000000000000000"},
                    variant,
                    family,
                    17,
                    identity,
                    role_label="timed",
                )

    def test_confirmation_config_requires_explicit_planner_and_trace_policy(
        self,
    ) -> None:
        source = json.loads((
            REPOSITORY_ROOT
            / "configs/experiments/jetson-paper-a-confirmation.json"
        ).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            missing_planner = json.loads(json.dumps(source))
            del missing_planner["variants"][1]["active_id_orbit_planner"]
            missing_planner_path = root / "missing-planner.json"
            missing_planner_path.write_text(
                json.dumps(missing_planner), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, "active_id_orbit_planner must be bool"
            ):
                run_paper_a_confirmation.load_config(missing_planner_path)

            integer_planner = json.loads(json.dumps(source))
            integer_planner["variants"][1]["active_id_orbit_planner"] = 1
            integer_planner_path = root / "integer-planner.json"
            integer_planner_path.write_text(
                json.dumps(integer_planner), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, "active_id_orbit_planner must be bool"
            ):
                run_paper_a_confirmation.load_config(integer_planner_path)

            missing_diagonal = json.loads(json.dumps(source))
            del missing_diagonal["variants"][1][
                "external_diagonal_support_fast_path"
            ]
            missing_diagonal_path = root / "missing-diagonal.json"
            missing_diagonal_path.write_text(
                json.dumps(missing_diagonal), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError,
                "external_diagonal_support_fast_path must be bool",
            ):
                run_paper_a_confirmation.load_config(
                    missing_diagonal_path
                )

            missing_trace_policy = json.loads(json.dumps(source))
            del missing_trace_policy["timer_external_trace_replay"]
            missing_trace_path = root / "missing-trace.json"
            missing_trace_path.write_text(
                json.dumps(missing_trace_policy), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, "timer_external_trace_replay configuration"
            ):
                run_paper_a_confirmation.load_config(missing_trace_path)

            disabled_trace = json.loads(json.dumps(source))
            disabled_trace["timer_external_trace_replay"][
                "trace_orbit_activity"
            ] = False
            disabled_trace_path = root / "disabled-trace.json"
            disabled_trace_path.write_text(
                json.dumps(disabled_trace), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValueError, "trace_orbit_activity must be explicitly true"
            ):
                run_paper_a_confirmation.load_config(disabled_trace_path)

    def test_both_checked_in_confirmation_configs_enable_three_roles(
        self,
    ) -> None:
        for name in (
            "jetson-paper-a-confirmation.json",
            "jetson-paper-a-confirmation-smoke.json",
        ):
            config = run_paper_a_confirmation.load_config(
                REPOSITORY_ROOT / "configs/experiments" / name
            )
            variants = {
                item["id"]: item for item in config["variants"]
            }
            self.assertIs(
                variants["dense"]["active_id_orbit_planner"], False
            )
            self.assertIs(
                variants["certificate"]["active_id_orbit_planner"], True
            )
            self.assertIs(
                variants["dense"][
                    "external_diagonal_support_fast_path"
                ],
                False,
            )
            self.assertIs(
                variants["certificate"][
                    "external_diagonal_support_fast_path"
                ],
                True,
            )
            self.assertEqual(
                config["timer_external_trace_replay"],
                {
                    "trace_orbit_activity": True,
                    "trace_nonzero_amplitudes": True,
                },
            )

    def test_confirmation_record_policy_rejects_stale_planner_checkpoint(
        self,
    ) -> None:
        config = run_paper_a_confirmation.load_config(
            REPOSITORY_ROOT
            / "configs/experiments/jetson-paper-a-confirmation.json"
        )
        certificate = next(
            item for item in config["variants"]
            if item["id"] == "certificate"
        )
        valid_timed = {
            "status": "PASS",
            "backend": "block_sparse_cuda",
            "precision": "fp32",
            "platform": "jetson-thor",
            "platform_digest": run_paper_a_confirmation.fnv1a64(
                REPOSITORY_ROOT / "configs/platforms/jetson-thor.json"
            ),
            "numerical_contract": "accumulated-v1",
            "active_id_orbit_planner": True,
            "sorted_inverse_publication_fast_path": True,
            "external_diagonal_support_fast_path": True,
            "certified_support_fast_path": True,
            "deferred_monomial_epoch": True,
            "affine_phase_compiler": True,
            "block_phase_frame": True,
            "execution_policy_digest": "sha256:" + ("a" * 64),
            "execution_policy_digest_algorithm": "sha256",
            "execution_policy_digest_scope":
                "complete_cli_state_evolution_policy_v3_"
                "observer_choices_excluded",
            "observer_evidence_policy_digest": "sha256:" + ("b" * 64),
            "observer_evidence_policy_digest_algorithm": "sha256",
            "observer_evidence_policy_digest_scope":
                "complete_cli_observer_evidence_policy_v1_"
                "sync_export_trace_choices",
            "external_diagonal_support_fast_path_commits": 0,
            "external_all_active_direct_commits": 0,
            "wire_layout": "planned",
            "gate_schedule": "identity",
            "internal_all_active_direct_commit": True,
            "external_all_active_direct_commit": True,
            "gate_scratch_reuse": True,
            "zero_estimator_shadow": False,
            "max_deferred_monomial_actions": 1024,
            "per_gate_state_digest_trace_requested": False,
            "approximation_selection_witness_requested": False,
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
            "verification_requested": False,
            "verified_each_gate": False,
            "final_state_verification_requested": False,
            "verification_backend": None,
            "final_state_evidence_requested": False,
            "primary_timing_comparable": True,
            "timing_scope": (
                "backend gate application loop plus explicit backend "
                "finalization; final validation excluded"
            ),
            "elapsed_ns": 1.0,
            "gates_applied": 1,
            "qubits": 12,
            "block_bits": 8,
            "gate_traces": [{
                "gate_index": 0,
                "candidate_orbits": 8,
                "eligible_orbits": 1,
                "skipped_zero_orbits": 7,
                "active_blocks": 1,
                "nonzero_amplitudes": 1,
                "orbit_activity_traced": False,
                "external_diagonal_support_fast_path_commits": 0,
                "external_all_active_direct_commits": 0,
            }],
        }
        run_paper_a_confirmation.validate_phase_record(
            valid_timed, config, certificate,
            role=run_paper_a_confirmation.TIMED_ROLE,
        )

        stale = {**valid_timed, "active_id_orbit_planner": False}
        with self.assertRaisesRegex(
            ValueError, "active_id_orbit_planner policy mismatch"
        ):
            run_paper_a_confirmation.validate_phase_record(
                stale, config, certificate,
                role=run_paper_a_confirmation.TIMED_ROLE,
            )

        stale_diagonal = {
            **valid_timed,
            "external_diagonal_support_fast_path": False,
        }
        with self.assertRaisesRegex(
            ValueError, "external diagonal support policy mismatch"
        ):
            run_paper_a_confirmation.validate_phase_record(
                stale_diagonal,
                config,
                certificate,
                role=run_paper_a_confirmation.TIMED_ROLE,
            )

        stale_digest = {
            **valid_timed,
            "execution_policy_digest": "sha256:old",
        }
        with self.assertRaisesRegex(
            ValueError, "execution policy digest is invalid"
        ):
            run_paper_a_confirmation.validate_phase_record(
                stale_digest,
                config,
                certificate,
                role=run_paper_a_confirmation.TIMED_ROLE,
            )

        valid_correctness = {
            **valid_timed,
            "verification_requested": True,
            "final_state_verification_requested": True,
            "verification_backend": "dense_cuda",
            "final_state_evidence_requested": True,
            "timing_scope": (
                "backend and verification-backend gate application loops "
                "plus explicit finalization; final exports, digest, and "
                "comparison excluded; distribution and observable metrics "
                "are also performed after and excluded"
            ),
        }
        run_paper_a_confirmation.validate_phase_record(
            valid_correctness, config, certificate,
            role=run_paper_a_confirmation.CORRECTNESS_REPLAY_ROLE,
        )

        valid_support_trace = {
            **valid_correctness,
            "trace_orbit_activity": True,
            "trace_nonzero_amplitudes": True,
            "gate_traces": [{
                **valid_correctness["gate_traces"][0],
                "orbit_activity_traced": True,
            }],
        }
        run_paper_a_confirmation.validate_phase_record(
            valid_support_trace, config, certificate,
            role=run_paper_a_confirmation.SUPPORT_TRACE_REPLAY_ROLE,
        )

        for invalid_record, role, message in (
            (
                {**valid_timed, "trace_orbit_activity": True},
                run_paper_a_confirmation.TIMED_ROLE,
                "orbit-trace policy mismatch",
            ),
            (
                {**valid_correctness, "trace_nonzero_amplitudes": True},
                run_paper_a_confirmation.CORRECTNESS_REPLAY_ROLE,
                "nonzero-amplitude-trace policy mismatch",
            ),
            (
                {**valid_support_trace, "trace_orbit_activity": False},
                run_paper_a_confirmation.SUPPORT_TRACE_REPLAY_ROLE,
                "orbit-trace policy mismatch",
            ),
            (
                {**valid_support_trace, "gate_traces": []},
                run_paper_a_confirmation.SUPPORT_TRACE_REPLAY_ROLE,
                "gate trace cardinality mismatch",
            ),
        ):
            with self.assertRaisesRegex(ValueError, message):
                run_paper_a_confirmation.validate_phase_record(
                    invalid_record, config, certificate, role=role
                )

    def test_confirmation_summary_requires_pairs_and_thermal_blocks(self) -> None:
        records: list[dict[str, object]] = []
        for block in range(5):
            for instance in (41, 97, 193, 389, 769):
                common = {
                    "pair_id": f"pair-{block}-{instance}",
                    "family": "hybrid",
                    "instance_seed": instance,
                    "layout_seed": 17,
                    "system_replicate": 0,
                    "thermal_block": block,
                    "effective_seed": 100 + instance,
                    "qualification": "claim_eligible",
                }
                for variant, elapsed in (("dense", 200.0),
                                         ("certificate", 100.0)):
                    records.append({
                        **common, "variant": variant,
                        "timed": {
                            "circuit_semantic_digest":
                                f"sha256:circuit-{instance}",
                            "backend_timed_region_ns": elapsed,
                            "elapsed_ns": (
                                300.0 if variant == "dense" else 200.0
                            ),
                        },
                        "replay_evidence": {
                            "circuit_semantic_digest":
                                f"sha256:circuit-{instance}",
                            "exact_support_digest":
                                f"sha256:support-{instance}",
                            "exact_support_amplitudes": 4,
                            "final_state_amplitudes": 16,
                            "final_state_semantic_digest":
                                f"sha256:state-{instance}",
                            "relative_l2": 0.0,
                            "fidelity": 1.0,
                            "norm_drift": 0.0,
                            "structural_false_zero_events": None,
                            "structural_false_zero_measurement":
                                "not_measured_by_final_state_export",
                        },
                    })
        summary = summarize_paper_a_confirmation.summarize(
            records, {
                "experiment": "jetson-paper-a-confirmation", "records": 50,
             "qualification": "claim_eligible"},
        )
        self.assertTrue(summary["promotion_eligible"])
        family = summary["families"][0]
        self.assertEqual(family["dense_over_certificate_median"], 2.0)
        self.assertEqual(
            family["paired_performance"]["complete_circuit_elapsed_ns"][
                "dense_over_certificate_median"
            ],
            1.5,
        )
        self.assertIsNotNone(family["thermal_block_bootstrap"])
        self.assertEqual(
            family["crossed_bootstrap"]["method"],
            "crossed_thermal_block_instance_nonparametric_bootstrap",
        )

        malformed = [*records]
        malformed[-1] = {**malformed[-1], "variant": "dense"}
        with self.assertRaisesRegex(ValueError, "dense/certificate"):
            summarize_paper_a_confirmation.summarize(
                malformed, {
                    "experiment": "jetson-paper-a-confirmation", "records": 50,
                 "qualification": "claim_eligible"},
            )


class SummarizeResultsTest(unittest.TestCase):
    def test_percentile_uses_linear_interpolation(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual(summarize_results.percentile(values, 0.50), 2.5)
        self.assertAlmostEqual(
            summarize_results.percentile(values, 0.99), 3.97
        )
        with self.assertRaisesRegex(ValueError, "empty"):
            summarize_results.percentile([], 0.50)

    def test_summarize_groups_and_computes_dense_speedup(self) -> None:
        dense = [measurement("cpu_reference", 0.25, value) for value in (100, 300)]
        sparse = [measurement("block_sparse", 0.25, value) for value in (50, 150)]
        result = summarize_results.summarize([*dense, *sparse])

        self.assertEqual(result["record_count"], 4)
        self.assertEqual(len(result["groups"]), 2)
        groups = {item["backend"]: item for item in result["groups"]}
        self.assertEqual(groups["cpu_reference"]["p50_ns"], 200.0)
        self.assertEqual(groups["block_sparse"]["p50_ns"], 100.0)
        self.assertEqual(groups["block_sparse"]["dense_p50_speedup"], 2.0)

    def test_summarize_keeps_target_strides_separate(self) -> None:
        target_zero = measurement(
            "block_sparse_cuda", 0.25, 10.0, gate="x", target=0
        )
        target_five = measurement(
            "block_sparse_cuda", 0.25, 20.0, gate="x", target=5
        )
        result = summarize_results.summarize([target_zero, target_five])
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(
            {group["target"] for group in result["groups"]}, {0, 5}
        )

    def test_summarize_keeps_certified_support_ablations_separate(self) -> None:
        records: list[dict[str, object]] = []
        for enabled, sparse_ns, dense_ns in (
            (False, 50.0, 100.0),
            (True, 20.0, 120.0),
        ):
            sparse = measurement("block_sparse_cuda", 0.25, sparse_ns)
            dense = measurement("dense_cuda", 0.25, dense_ns)
            sparse["certified_support_fast_path"] = enabled
            dense["certified_support_fast_path"] = enabled
            sparse["support_proof"] = (
                "signed_permutation" if enabled else "post_gate_exact_reduction"
            )
            dense["support_proof"] = "none"
            records.extend((sparse, dense))

        result = summarize_results.summarize(records)
        sparse_groups = [
            group
            for group in result["groups"]
            if group["backend"] == "block_sparse_cuda"
        ]
        self.assertEqual(len(sparse_groups), 2)
        speedups = {
            group["certified_support_fast_path"]:
                group["dense_p50_speedup"]
            for group in sparse_groups
        }
        self.assertEqual(speedups, {False: 2.0, True: 6.0})

    def test_summarize_keeps_active_id_planner_ablations_separate(self) -> None:
        records: list[dict[str, object]] = []
        for enabled, sparse_ns, dense_ns in (
            (False, 50.0, 100.0),
            (True, 25.0, 100.0),
        ):
            sparse = measurement(
                "block_sparse_cuda",
                0.25,
                sparse_ns,
                record_type="cuda_gate_raw",
            )
            dense = measurement(
                "dense_cuda",
                0.25,
                dense_ns,
                record_type="cuda_gate_raw",
            )
            sparse["active_id_orbit_planner"] = enabled
            dense["active_id_orbit_planner"] = enabled
            records.extend((sparse, dense))

        result = summarize_results.summarize(records)
        sparse_groups = [
            group
            for group in result["groups"]
            if group["backend"] == "block_sparse_cuda"
        ]
        self.assertEqual(len(sparse_groups), 2)
        speedups = {
            group["active_id_orbit_planner"]:
                group["dense_p50_speedup"]
            for group in sparse_groups
        }
        self.assertEqual(speedups, {False: 2.0, True: 4.0})

    def test_summarize_pairs_actual_backend_results_by_invariants(self) -> None:
        sparse = measurement(
            "block_sparse_cuda",
            0.25,
            50.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        dense = measurement(
            "dense_cuda",
            0.25,
            100.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        sparse.update(
            {
                "support_proof": "external_block_monomial",
                "data_motion": "metadata_only",
                "payload_stationary": True,
                "payload_traffic_exact": True,
                "directory_materialized": True,
            }
        )

        result = summarize_results.summarize([sparse, dense])
        groups = {item["backend"]: item for item in result["groups"]}
        self.assertEqual(
            groups["block_sparse_cuda"]["dense_p50_speedup"], 2.0
        )
        self.assertNotEqual(
            groups["block_sparse_cuda"]["implementation_variant"],
            groups["dense_cuda"]["implementation_variant"],
        )
        self.assertNotEqual(
            groups["block_sparse_cuda"]["data_motion"],
            groups["dense_cuda"]["data_motion"],
        )

    def test_summarize_joins_finalize_only_with_finalize(self) -> None:
        sparse_raw = measurement(
            "block_sparse_cuda",
            0.25,
            25.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        sparse_finalize = cuda_finalize("block_sparse_cuda", 80.0)
        dense_finalize = cuda_finalize("dense_cuda", 160.0)

        result = summarize_results.summarize(
            [sparse_raw, sparse_finalize, dense_finalize]
        )
        sparse_groups = {
            group["record_type"]: group
            for group in result["groups"]
            if group["backend"] == "block_sparse_cuda"
        }
        self.assertNotIn(
            "dense_p50_speedup", sparse_groups["cuda_gate_raw"]
        )
        self.assertEqual(
            sparse_groups["cuda_gate_finalize"][
                "dense_finalize_p50_speedup"
            ],
            2.0,
        )
        self.assertNotIn(
            "dense_p50_speedup", sparse_groups["cuda_gate_finalize"]
        )

    def test_summarize_never_pairs_speedup_across_provenance(self) -> None:
        dense = measurement("cpu_reference", 0.25, 100.0)
        sparse = measurement(
            "block_sparse", 0.25, 50.0, hostname="different-host"
        )
        result = summarize_results.summarize([dense, sparse])
        groups = {item["backend"]: item for item in result["groups"]}
        self.assertNotIn("dense_p50_speedup", groups["block_sparse"])
        self.assertEqual(
            {item["hostname"] for item in result["groups"]},
            {"jetson-thor", "different-host"},
        )

    def test_summarize_never_pairs_different_pre_state_contracts(self) -> None:
        dense = measurement("cpu_reference", 0.25, 100.0)
        sparse = measurement("block_sparse", 0.25, 50.0)
        dense.update({
            "pre_state_policy": "fresh_backend_import_per_iteration",
            "pre_state_digest": "fnv1a64:dense-input",
        })
        sparse.update({
            "pre_state_policy": "fresh_backend_import_per_iteration",
            "pre_state_digest": "fnv1a64:sparse-input",
        })
        result = summarize_results.summarize([dense, sparse])
        sparse_group = next(
            group for group in result["groups"]
            if group["backend"] == "block_sparse"
        )
        self.assertNotIn("dense_p50_speedup", sparse_group)

    def test_summarizer_rejects_non_microbenchmark_records(self) -> None:
        run_record = measurement("block_sparse", 0.25, 10.0)
        run_record["record_type"] = "run"
        with self.assertRaisesRegex(ValueError, "microbenchmark type"):
            summarize_results.summarize([run_record])

    def test_summarizer_rejects_non_boolean_diagonal_policy(self) -> None:
        record = measurement(
            "block_sparse_cuda",
            0.25,
            10.0,
            record_type="cuda_gate_raw",
        )
        record["external_diagonal_support_fast_path"] = "true"
        with self.assertRaisesRegex(
            ValueError, "external_diagonal_support_fast_path"
        ):
            summarize_results.summarize([record])

    def test_summarizer_rejects_malformed_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            first = measurement("cpu_reference", 0.25, 10.0)
            first.pop("source_file")
            first.pop("source_line")
            path.write_text(json.dumps(first) + "\nnot-json\n")
            with self.assertRaisesRegex(ValueError, r"bad\.jsonl:2"):
                list(summarize_results.iter_records([path]))

    def test_source_root_produces_portable_labels_and_rejects_outsiders(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "data" / "measurements.jsonl"
            nested.parent.mkdir()
            row = measurement("cpu_reference", 0.25, 10.0)
            row.pop("source_file")
            row.pop("source_line")
            nested.write_text(json.dumps(row) + "\n", encoding="utf-8")
            records = list(
                summarize_results.iter_records(
                    [nested], source_root=root
                )
            )
            self.assertEqual(
                records[0]["source_file"], "data/measurements.jsonl"
            )
            with self.assertRaisesRegex(ValueError, "outside --source-root"):
                summarize_results.portable_source_label(
                    Path(__file__), root
                )


class CalibrationTest(unittest.TestCase):
    def test_pre_state_digest_pairs_backends_but_may_vary_by_density(
        self,
    ) -> None:
        records: list[dict[str, object]] = []
        for ratio, digest in (
            (0.25, "fnv1a64:density-one"),
            (0.50, "fnv1a64:density-two"),
        ):
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuquantum", 20.0),
            ):
                row = measurement(
                    backend,
                    ratio,
                    elapsed,
                    record_type="cuda_gate_raw",
                )
                row["pre_state_policy"] = (
                    "fresh_backend_import_per_iteration"
                )
                row["pre_state_digest"] = digest
                records.append(row)
        result = calibrate_auto.build_calibration(
            records, "block_sparse_cuda", "dense_cuquantum"
        )
        self.assertEqual(len(result["points"]), 2)
        self.assertNotIn("pre_state_digest", result["domain"])

        records[1]["pre_state_digest"] = "fnv1a64:mismatch"
        with self.assertRaisesRegex(ValueError, "unpaired"):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuquantum"
            )

    def test_builds_p50_points_from_matched_contexts_and_writes_atomically(
        self,
    ) -> None:
        records: list[dict[str, object]] = []
        cases = (
            (1.0, "x", "low", 0, (90.0, 110.0), (70.0, 90.0)),
            (0.25, "x", "low", 0, (10.0, 14.0), (30.0, 34.0)),
        )
        for (
            ratio,
            gate,
            target_class,
            target,
            sparse_values,
            dense_values,
        ) in cases:
            for value in sparse_values:
                records.append(
                    measurement(
                        "block_sparse",
                        ratio,
                        value,
                        gate=gate,
                        target_class=target_class,
                        target=target,
                    )
                )
            for value in dense_values:
                records.append(
                    measurement(
                        "cpu_reference",
                        ratio,
                        value,
                        gate=gate,
                        target_class=target_class,
                        target=target,
                    )
                )

        result = calibrate_auto.build_calibration(
            records, "block_sparse", "cpu_reference"
        )
        self.assertEqual(result["schema_version"], 3)
        self.assertEqual(result["domain"]["arity"], 1)
        self.assertEqual(result["domain"]["target_signature"], "0")
        self.assertEqual(result["domain"]["control_signature"], "none")
        self.assertTrue(
            str(result["domain"]["gate_semantic_digest"]).startswith(
                "fnv1a64-gate-v1:"
            )
        )
        self.assertEqual(result["selected_record_count"], 8)
        self.assertEqual(
            result["points"],
            [
                {
                    "active_block_ratio": 0.25,
                    "sparse_gate_ns": 12.0,
                    "dense_gate_ns": 32.0,
                    "matched_context_count": 1,
                    "samples_per_backend": 2,
                },
                {
                    "active_block_ratio": 1.0,
                    "sparse_gate_ns": 100.0,
                    "dense_gate_ns": 80.0,
                    "matched_context_count": 1,
                    "samples_per_backend": 2,
                },
            ],
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested" / "calibration.json"
            calibrate_auto.atomic_write_json(output, result)
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertEqual(list(output.parent.glob(".calibration.json.*.tmp")), [])

    def test_calibration_requires_and_isolates_gate_semantics(self) -> None:
        missing_digest = measurement("block_sparse", 0.25, 10.0)
        missing_digest.pop("gate_semantic_digest")
        with self.assertRaisesRegex(ValueError, "gate_semantic_digest"):
            calibrate_auto.build_calibration(
                [missing_digest], "block_sparse", "cpu_reference"
            )

        records: list[dict[str, object]] = []
        for ratio, digest_suffix in (
            (0.25, "0000000000000001"),
            (1.0, "0000000000000002"),
        ):
            for backend, elapsed in (
                ("block_sparse", 10.0),
                ("cpu_reference", 20.0),
            ):
                row = measurement(backend, ratio, elapsed, gate="x", target=0)
                row["gate_semantic_digest"] = (
                    f"fnv1a64-gate-v1:{digest_suffix}"
                )
                records.append(row)
        with self.assertRaisesRegex(ValueError, "gate_semantic_digest"):
            calibrate_auto.build_calibration(
                records, "block_sparse", "cpu_reference"
            )

        controlled_records = [
            measurement("block_sparse", 0.25, 10.0, gate="x", target=0),
            measurement("cpu_reference", 0.25, 20.0, gate="x", target=0),
            measurement("block_sparse", 1.0, 10.0, gate="x", target=0),
            measurement("cpu_reference", 1.0, 20.0, gate="x", target=0),
        ]
        for row in controlled_records[2:]:
            row["control_count"] = 1
            row["control_signature"] = "1=0"
            row["gate_semantic_digest"] = "fnv1a64-gate-v1:0000000000000003"
        with self.assertRaisesRegex(ValueError, "control_signature"):
            calibrate_auto.build_calibration(
                controlled_records, "block_sparse", "cpu_reference"
            )

    def test_requires_one_domain_and_supports_repeated_where_filters(self) -> None:
        records: list[dict[str, object]] = []
        contexts = (
            {"qubits": 12, "block_bits": 6, "target": 5, "precision": "fp64"},
            {"qubits": 22, "block_bits": 8, "target": 7, "precision": "fp32"},
        )
        for context in contexts:
            for ratio in (0.25, 1.0):
                records.extend(
                    (
                        measurement(
                            "block_sparse_cuda",
                            ratio,
                            10.0,
                            gate="x",
                            record_type="cuda_gate_raw",
                            **context,
                        ),
                        measurement(
                            "dense_cuda",
                            ratio,
                            20.0,
                            gate="x",
                            record_type="cuda_gate_raw",
                            **context,
                        ),
                    )
                )

        with self.assertRaisesRegex(ValueError, "multiple calibration domains"):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )

        filters = calibrate_auto.parse_where(
            (
                "qubits=22",
                "block_bits=8",
                "gate=x",
                "target=7",
                "precision=fp32",
            )
        )
        selected = calibrate_auto.filter_records(records, filters)
        result = calibrate_auto.build_calibration(
            selected, "block_sparse_cuda", "dense_cuda"
        )
        self.assertEqual(result["domain"]["qubits"], 22)
        self.assertEqual(result["domain"]["target"], 7)
        self.assertEqual(result["domain"]["precision"], "fp32")
        self.assertNotIn("case_id", result["domain"])
        self.assertNotIn("implementation_variant", result["domain"])
        self.assertNotIn("data_motion", result["domain"])
        self.assertEqual(len(result["points"]), 2)

        with self.assertRaisesRegex(ValueError, "unsupported --where field"):
            calibrate_auto.parse_where(("typo=22",))
        with self.assertRaisesRegex(ValueError, "duplicate --where field"):
            calibrate_auto.parse_where(("qubits=22", "qubits=12"))

    def test_calibration_never_mixes_deferred_action_caps(self) -> None:
        records: list[dict[str, object]] = []
        for cap, ratio in ((64, 0.25), (1024, 1.0)):
            records.extend(
                (
                    measurement(
                        "block_sparse_cuda",
                        ratio,
                        10.0,
                        gate="x",
                        target=5,
                        record_type="cuda_gate_raw",
                        max_deferred_monomial_actions=cap,
                    ),
                    measurement(
                        "dense_cuda",
                        ratio,
                        20.0,
                        gate="x",
                        target=5,
                        record_type="cuda_gate_raw",
                        max_deferred_monomial_actions=cap,
                    ),
                )
            )

        with self.assertRaisesRegex(
            ValueError, "max_deferred_monomial_actions"
        ):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )

        selected = calibrate_auto.filter_records(
            records,
            calibrate_auto.parse_where(
                ("max_deferred_monomial_actions=64",)
            ),
        )
        result = calibrate_auto.build_calibration(
            selected, "block_sparse_cuda", "dense_cuda"
        )
        self.assertEqual(
            result["domain"]["max_deferred_monomial_actions"], 64
        )

    def test_calibration_never_mixes_certified_support_ablations(self) -> None:
        records: list[dict[str, object]] = []
        for enabled in (False, True):
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            ):
                row = measurement(
                    backend,
                    0.25,
                    elapsed,
                    gate="x",
                    target=5,
                    record_type="cuda_gate_raw",
                )
                row["certified_support_fast_path"] = enabled
                records.append(row)

        with self.assertRaisesRegex(ValueError, "multiple calibration domains"):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )
        selected = calibrate_auto.filter_records(
            records,
            calibrate_auto.parse_where(
                ("certified_support_fast_path=true",)
            ),
        )
        result = calibrate_auto.build_calibration(
            selected, "block_sparse_cuda", "dense_cuda"
        )
        self.assertIs(
            result["domain"]["certified_support_fast_path"], True
        )

    def test_cuda_calibration_requires_diagonal_policy_binding(self) -> None:
        records = [
            measurement(
                backend,
                0.25,
                elapsed,
                gate="rz",
                target=5,
                record_type="cuda_gate_raw",
            )
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            )
        ]
        for record in records:
            record.pop("external_diagonal_support_fast_path")
        with self.assertRaisesRegex(
            ValueError, "external_diagonal_support_fast_path"
        ):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )

    def test_cuda_calibration_accepts_runtime_scan_domain(self) -> None:
        records = [
            measurement(
                backend,
                0.25,
                elapsed,
                gate="rz",
                target=5,
                record_type="cuda_gate_raw",
            )
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            )
        ]
        for record in records:
            record["finiteness_precondition"] = "runtime_scan_included"
            record["pre_state_policy"] = (
                "fresh_backend_import_then_clear_finiteness_certificate"
            )
            record["finiteness_certificate_scanned"] = (
                record["backend"] == "block_sparse_cuda"
            )
        result = calibrate_auto.build_calibration(
            records, "block_sparse_cuda", "dense_cuda"
        )
        self.assertEqual(
            result["domain"]["finiteness_precondition"],
            "runtime_scan_included",
        )

    def test_cuda_calibration_rejects_unobserved_runtime_scan(self) -> None:
        records = [
            measurement(
                backend,
                0.25,
                elapsed,
                gate="rz",
                target=5,
                record_type="cuda_gate_raw",
            )
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            )
        ]
        for record in records:
            record["finiteness_precondition"] = "runtime_scan_included"
            record["pre_state_policy"] = (
                "fresh_backend_import_then_clear_finiteness_certificate"
            )
            record["finiteness_certificate_scanned"] = False
        with self.assertRaisesRegex(
            ValueError, "sparse timing must observe"
        ):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )

    def test_calibration_never_mixes_active_id_planner_ablations(self) -> None:
        records: list[dict[str, object]] = []
        for enabled in (False, True):
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            ):
                row = measurement(
                    backend,
                    0.25,
                    elapsed,
                    gate="x",
                    target=5,
                    record_type="cuda_gate_raw",
                )
                row["active_id_orbit_planner"] = enabled
                records.append(row)

        with self.assertRaisesRegex(ValueError, "multiple calibration domains"):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )
        selected = calibrate_auto.filter_records(
            records,
            calibrate_auto.parse_where(
                ("active_id_orbit_planner=true",)
            ),
        )
        result = calibrate_auto.build_calibration(
            selected, "block_sparse_cuda", "dense_cuda"
        )
        self.assertIs(result["domain"]["active_id_orbit_planner"], True)

    def test_calibration_never_mixes_zero_estimator_ablations(self) -> None:
        records: list[dict[str, object]] = []
        for enabled in (False, True):
            for backend, elapsed in (
                ("block_sparse_cuda", 10.0),
                ("dense_cuda", 20.0),
            ):
                row = measurement(
                    backend,
                    0.25,
                    elapsed,
                    gate="h",
                    target=5,
                    record_type="cuda_gate_raw",
                )
                row["zero_estimator_shadow"] = enabled
                records.append(row)

        with self.assertRaisesRegex(ValueError, "multiple calibration domains"):
            calibrate_auto.build_calibration(
                records, "block_sparse_cuda", "dense_cuda"
            )
        selected = calibrate_auto.filter_records(
            records,
            calibrate_auto.parse_where(("zero_estimator_shadow=true",)),
        )
        result = calibrate_auto.build_calibration(
            selected, "block_sparse_cuda", "dense_cuda"
        )
        self.assertIs(result["domain"]["zero_estimator_shadow"], True)

    def test_rejects_provenance_mismatch_and_run_records(self) -> None:
        provenance_mismatch = [
            measurement("block_sparse", 0.25, 10.0),
            measurement(
                "cpu_reference", 0.25, 20.0, hostname="another-host"
            ),
        ]
        with self.assertRaisesRegex(ValueError, "multiple calibration domains"):
            calibrate_auto.build_calibration(
                provenance_mismatch, "block_sparse", "cpu_reference"
            )

        run_record = measurement("block_sparse", 0.25, 10.0)
        run_record["record_type"] = "run"
        with self.assertRaisesRegex(ValueError, "microbenchmark type"):
            calibrate_auto.build_calibration(
                [run_record], "block_sparse", "cpu_reference"
            )

        incomplete_cuda = measurement(
            "block_sparse_cuda",
            0.25,
            10.0,
            record_type="cuda_gate_raw",
        )
        incomplete_cuda.pop("compiler")
        with self.assertRaisesRegex(ValueError, "provenance field compiler"):
            calibrate_auto.build_calibration(
                [incomplete_cuda], "block_sparse_cuda", "dense_cuda"
            )

        unidentified_cuda = measurement(
            "block_sparse_cuda",
            0.25,
            10.0,
            record_type="cuda_gate_raw",
        )
        unidentified_cuda.pop("case_id")
        with self.assertRaisesRegex(ValueError, "case_id"):
            calibrate_auto.build_calibration(
                [unidentified_cuda], "block_sparse_cuda", "dense_cuda"
            )

    def test_load_and_infer_cpu_pair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "measurements.jsonl"
            rows = [
                measurement("block_sparse", 0.5, 10.0),
                measurement("cpu_reference", 0.5, 20.0),
            ]
            for row in rows:
                row.pop("source_file")
                row.pop("source_line")
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            loaded = calibrate_auto.load_records([path])
            self.assertEqual(
                calibrate_auto.infer_backend_pair(loaded),
                ("block_sparse", "cpu_reference"),
            )

    def test_infer_vendor_custatevec_pair(self) -> None:
        rows = [
            measurement("block_sparse_cuda", 0.5, 10.0),
            measurement("dense_cuquantum", 0.5, 20.0),
        ]
        self.assertEqual(
            calibrate_auto.infer_backend_pair(rows),
            ("block_sparse_cuda", "dense_cuquantum"),
        )

    def test_calibration_skips_finalize_records(self) -> None:
        sparse = measurement(
            "block_sparse_cuda",
            0.25,
            40.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        dense = measurement(
            "dense_cuda",
            0.25,
            80.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        records = [
            sparse,
            dense,
            cuda_finalize("block_sparse_cuda", 120.0),
            cuda_finalize("dense_cuda", 100.0),
        ]
        result = calibrate_auto.build_calibration(
            records, "block_sparse_cuda", "dense_cuda"
        )
        self.assertEqual(result["selected_record_count"], 2)
        self.assertEqual(result["points"][0]["sparse_gate_ns"], 40.0)
        self.assertEqual(result["points"][0]["dense_gate_ns"], 80.0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.jsonl"
            serialized: list[str] = []
            for record in records:
                row = dict(record)
                row.pop("source_file")
                row.pop("source_line")
                serialized.append(json.dumps(row))
            path.write_text("\n".join(serialized) + "\n", encoding="utf-8")
            loaded = calibrate_auto.load_records([path])
            self.assertEqual(len(loaded), 2)
            self.assertTrue(
                all(
                    row["record_type"] == "cuda_gate_raw"
                    for row in loaded
                )
            )

    def test_calibration_rejects_enqueue_only_cuda_raw(self) -> None:
        sparse = measurement(
            "block_sparse_cuda",
            0.25,
            5.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        sparse.update(
            {
                "data_motion": "metadata_program_append",
                "payload_stationary": True,
                "payload_traffic_exact": True,
                "metadata_program_append_ns": 4.0,
                "metadata_epoch_depth": 1,
                "metadata_program_actions_pending": 1,
            }
        )
        dense = measurement(
            "dense_cuda",
            0.25,
            80.0,
            gate="x",
            target=5,
            record_type="cuda_gate_raw",
        )
        with self.assertRaisesRegex(ValueError, "enqueue-only"):
            calibrate_auto.build_calibration(
                [sparse, dense], "block_sparse_cuda", "dense_cuda"
            )

    def test_calibration_accepts_exact_boundary_inclusive_pair(self) -> None:
        sparse = boundary_measurement(
            "block_sparse_cuda",
            apply_elapsed_ns=5.0,
            finalize_elapsed_ns=40.0,
            pending_actions=1,
        )
        dense = boundary_measurement(
            "dense_cuda",
            apply_elapsed_ns=80.0,
            finalize_elapsed_ns=0.0,
            pending_actions=0,
        )

        result = calibrate_auto.build_calibration(
            [sparse, dense], "block_sparse_cuda", "dense_cuda"
        )

        self.assertEqual(result["selected_record_count"], 2)
        self.assertEqual(result["domain"]["timing_scope"],
                         calibrate_auto.BOUNDARY_TIMING_SCOPE)
        self.assertEqual(result["points"][0]["sparse_gate_ns"], 45.0)
        self.assertEqual(result["points"][0]["dense_gate_ns"], 80.0)

    def test_calibration_boundary_evidence_is_fail_closed(self) -> None:
        sparse = boundary_measurement(
            "block_sparse_cuda",
            apply_elapsed_ns=5.0,
            finalize_elapsed_ns=40.0,
            pending_actions=1,
        )
        dense = boundary_measurement(
            "dense_cuda",
            apply_elapsed_ns=80.0,
            finalize_elapsed_ns=0.0,
            pending_actions=0,
        )
        invalid_cases = {
            "missing_finalize_invocation": (
                {**sparse, "boundary_finalize_invoked": False},
                "boundary_finalize_invoked",
            ),
            "old_apply_only_scope": (
                {
                    **sparse,
                    "timing_scope": "host_wall_Backend::ApplyGate",
                },
                "timing_scope",
            ),
            "pending_after_boundary": (
                {
                    **sparse,
                    "post_boundary_metadata_program_actions_pending": 1,
                },
                "retained deferred metadata actions",
            ),
            "wrong_finalization_action_delta": (
                {**sparse, "boundary_finalization_actions": 0},
                "must exactly flush",
            ),
            "elapsed_decomposition_mismatch": (
                {**sparse, "elapsed_ns": 44.0},
                "must equal apply_gate_elapsed_ns",
            ),
            "zero_backend_finalize_time": (
                {
                    **sparse,
                    "boundary_backend_finalization_elapsed_ns": 0.0,
                },
                "positive host/backend time",
            ),
            "backend_time_outside_host_boundary": (
                {
                    **sparse,
                    "boundary_backend_finalization_elapsed_ns": 41.1,
                },
                "exceeds its enclosing host boundary",
            ),
            "pending_payload_motion": (
                {**sparse, "data_motion": "sparse_payload_kernel"},
                "pending metadata work is inconsistent",
            ),
            "pending_epoch_mismatch": (
                {**sparse, "metadata_epoch_depth": 0},
                "pending metadata work is inconsistent",
            ),
            "pending_trace_claims_prior_flush": (
                {**sparse, "metadata_program_actions_flushed": 1},
                "pending metadata work is inconsistent",
            ),
            "non_sparse_pending_work": (
                {**sparse, "backend": "dense_cuda"},
                "non-sparse backend fabricated",
            ),
        }

        for name, (invalid_sparse, error_pattern) in invalid_cases.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, error_pattern):
                    calibrate_auto.build_calibration(
                        [invalid_sparse, dense],
                        "block_sparse_cuda",
                        "dense_cuda",
                    )

    def test_production_calibration_requires_exact_iteration_coverage(
        self,
    ) -> None:
        production_warmups = (
            calibrate_auto.PRODUCTION_WARMUP_ITERATIONS
        )
        production_samples = (
            calibrate_auto.PRODUCTION_MEASURED_ITERATIONS
        )
        rows: list[dict[str, object]] = []
        for pair_order in (
            "dense_then_sparse",
            "sparse_then_dense",
        ):
            for iteration in range(production_samples):
                for backend, apply_elapsed in (
                    ("block_sparse_cuda", 5.0),
                    ("dense_cuda", 80.0),
                ):
                    row = boundary_measurement(
                        backend,
                        apply_elapsed_ns=apply_elapsed,
                        finalize_elapsed_ns=(
                            40.0
                            if backend == "block_sparse_cuda"
                            else 0.0
                        ),
                        pending_actions=(
                            1 if backend == "block_sparse_cuda" else 0
                        ),
                    )
                    row.update(
                        {
                            "case_id": f"case-{pair_order}",
                            "backend_order_protocol":
                                "paired_mirrored_dense_sparse_v1",
                            "backend_pair_order": pair_order,
                            "density_order_protocol":
                                "seeded_density_permutation_v1",
                            "density_order_position": 0,
                            "warmup_iterations": production_warmups,
                            "measured_iterations": production_samples,
                            "iteration": iteration,
                        }
                    )
                    rows.append(row)

        result = calibrate_auto.build_calibration(
            rows,
            "block_sparse_cuda",
            "dense_cuda",
            require_balanced_order=True,
        )
        self.assertEqual(result["points"][0]["samples_per_backend"], 200)

        duplicate = [*rows, dict(rows[0])]
        with self.assertRaisesRegex(ValueError, "duplicate iteration"):
            calibrate_auto.build_calibration(
                duplicate,
                "block_sparse_cuda",
                "dense_cuda",
                require_balanced_order=True,
            )

        truncated = [
            row
            for row in rows
            if not (
                row["backend_pair_order"] == "dense_then_sparse"
                and row["iteration"]
                == production_samples - 1
            )
        ]
        with self.assertRaisesRegex(
            ValueError, "iteration coverage is incomplete"
        ):
            calibrate_auto.build_calibration(
                truncated,
                "block_sparse_cuda",
                "dense_cuda",
                require_balanced_order=True,
            )

        half_samples = [
            {
                **row,
                "measured_iterations": 50,
            }
            for row in rows
            if int(row["iteration"]) < 50
        ]
        with self.assertRaisesRegex(
            ValueError, "exactly 10 warmups and 100 measured"
        ):
            calibrate_auto.build_calibration(
                half_samples,
                "block_sparse_cuda",
                "dense_cuda",
                require_balanced_order=True,
            )

    def test_production_balanced_order_rejects_apply_only_scope(
        self,
    ) -> None:
        rows: list[dict[str, object]] = []
        for pair_order in (
            "dense_then_sparse",
            "sparse_then_dense",
        ):
            for backend in ("block_sparse_cuda", "dense_cuda"):
                row = boundary_measurement(
                    backend,
                    apply_elapsed_ns=10.0,
                    finalize_elapsed_ns=0.0,
                    pending_actions=0,
                )
                for field in calibrate_auto.BOUNDARY_PROOF_FIELDS:
                    row.pop(field, None)
                row.update(
                    {
                        "timing_scope": "host_wall_Backend::ApplyGate",
                        "case_id": f"eager-{pair_order}",
                        "backend_order_protocol":
                            "paired_mirrored_dense_sparse_v1",
                        "backend_pair_order": pair_order,
                        "density_order_protocol":
                            "seeded_density_permutation_v1",
                        "density_order_position": 0,
                        "measured_iterations": 1,
                        "iteration": 0,
                    }
                )
                rows.append(row)
        with self.assertRaisesRegex(
            ValueError, "boundary-inclusive ApplyGate-plus-Finalize"
        ):
            calibrate_auto.build_calibration(
                rows,
                "block_sparse_cuda",
                "dense_cuda",
                require_balanced_order=True,
            )

    def test_rejects_malformed_or_unpaired_measurements(self) -> None:
        malformed_cases = {
            "non_object": ["not-an-object"],
            "non_finite_ratio": [
                measurement("block_sparse", float("nan"), 10.0)
            ],
            "density_mismatch": [
                {
                    **measurement("block_sparse", 0.5, 10.0),
                    "density": 0.25,
                }
            ],
            "unreserved_gate_trace": [
                {
                    **measurement("block_sparse", 0.5, 10.0),
                    "gate_trace_reserve": 0,
                }
            ],
        }
        for name, rows in malformed_cases.items():
            with self.subTest(name=name):
                if name == "non_object":
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "bad.jsonl"
                        path.write_text(json.dumps(rows[0]) + "\n")
                        with self.assertRaisesRegex(ValueError, "must be an object"):
                            calibrate_auto.load_records([path])
                else:
                    with self.assertRaises(ValueError):
                        calibrate_auto.build_calibration(
                            rows, "block_sparse", "cpu_reference"
                        )

        unpaired = [
            measurement("block_sparse", 0.25, 10.0),
            measurement("cpu_reference", 0.5, 20.0),
        ]
        with self.assertRaisesRegex(ValueError, "unpaired"):
            calibrate_auto.build_calibration(
                unpaired, "block_sparse", "cpu_reference"
            )

        unbalanced = [
            measurement("block_sparse", 0.25, 10.0),
            measurement("block_sparse", 0.25, 11.0),
            measurement("cpu_reference", 0.25, 20.0),
        ]
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            calibrate_auto.build_calibration(
                unbalanced, "block_sparse", "cpu_reference"
            )


if __name__ == "__main__":
    unittest.main()
