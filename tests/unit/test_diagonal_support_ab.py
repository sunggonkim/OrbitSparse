from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "diagonal_support_ab",
    ROOT / "scripts" / "summarize_diagonal_support_ab.py",
)
assert SPEC is not None and SPEC.loader is not None
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


class DiagonalSupportAbTest(unittest.TestCase):
    @staticmethod
    def _environment() -> dict:
        return {
            "schema_version": 1,
            "record_type": "sparseq_local_environment",
            "captured_at_utc": "2026-07-26T00:00:00Z",
            "host": {
                "hostname": "thor",
                "kernel_release": "test",
                "machine": "aarch64",
            },
            "source": {
                "git_repository": True,
                "git_dirty": True,
                "git_sha": "a" * 40,
                "tracked_tree_sha256": "b" * 64,
                "working_tree_status_sha256": "c" * 64,
            },
            "artifacts": {
                "cuda_runtime_header": {
                    "present": True,
                    "bytes": 1,
                    "sha256": "d" * 64,
                }
            },
        }

    @staticmethod
    def _common(
        *,
        mode: str,
        backend: str,
        density: float,
        block_id: int,
        density_id: int,
    ) -> dict:
        input_blocks = int(density * 1024)
        return {
            "schema_version": 1,
            "benchmark": "cuda_gate",
            "case_id": (
                f"rz-q22-b12-t18-cnone-a{input_blocks}-"
                f"s{1000 + block_id + density_id}"
            ),
            "device": "NVIDIA Thor",
            "hostname": "thor",
            "git_sha": "a" * 12,
            "version": "0.1.0",
            "build_type": "release",
            "build_flags": "strict;fingerprint=test",
            "compiler": "13.3.0",
            "cuda_runtime_version": 13000,
            "cuda_driver_version": 13000,
            "compute_capability": "11.0",
            "compiled_cuda_architectures": "110",
            "power_profile": "MAXN;clocks=unverified",
            "backend": backend,
            "implementation_variant": (
                "vendor_custatevec"
                if backend == summary.DENSE_BACKEND
                else "sparse_generic"
            ),
            **summary.COMMON_POLICY,
            **summary.MODE_POLICY[mode],
            "precision": "fp32",
            "qubits": 22,
            "block_bits": 12,
            "gate": "rz",
            "algebra_class": "general_diagonal",
            "gate_semantic_digest": (
                "fnv1a64-gate-v1:0123456789abcdef"
            ),
            "arity": 1,
            "target_signature": "18",
            "control_count": 0,
            "control_signature": "none",
            "requested_block_density": density,
            "seed": 1000 + block_id + density_id,
            "pre_state_digest": (
                f"fnv1a64:{block_id * 16 + density_id:016x}"
            ),
        }

    @classmethod
    def _raw_row(
        cls,
        *,
        mode: str,
        backend: str,
        density: float,
        block_id: int,
        density_id: int,
        iteration: int,
    ) -> dict:
        input_blocks = int(density * 1024)
        dense = backend == summary.DENSE_BACKEND
        on_sparse = not dense and mode == "on"
        base = float(
            1000
            + 100 * block_id
            + 10 * density_id
            + iteration
        )
        elapsed_multiplier = (
            4.0 if dense else (1.0 if mode == "on" else 2.0)
        )
        candidate_blocks = (
            0 if dense else (input_blocks if on_sparse else 2 * input_blocks)
        )
        active_blocks = 1024 if dense else input_blocks
        decisions = (
            0
            if dense or on_sparse
            else candidate_blocks - active_blocks
        )
        return {
            **cls._common(
                mode=mode,
                backend=backend,
                density=density,
                block_id=block_id,
                density_id=density_id,
            ),
            "record_type": "cuda_gate_raw",
            "target_class": "external",
            "target_locality": "external",
            "target": 18,
            "target2": None,
            "target_stride": 262144,
            "control_locality": "none",
            "density": density,
            "active_block_ratio": density,
            "input_active_blocks": input_blocks,
            "realized_output_block_density": (
                1.0 if dense else density
            ),
            "representation_block_density": (
                1.0 if dense else density
            ),
            "warmups": 10,
            "iterations": 100,
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "iteration": iteration,
            "gate_trace_reserve": 1,
            "timing_scope": "host_wall_Backend::ApplyGate",
            "elapsed_ns": base * elapsed_multiplier,
            "cuda_event_region_ns": base * elapsed_multiplier - 1.0,
            "candidate_blocks": candidate_blocks,
            "support_proof": (
                "none"
                if dense
                else (
                    "diagonal_support_nonexpanding"
                    if on_sparse
                    else "post_gate_exact_reduction"
                )
            ),
            "data_motion": (
                "dense_payload_kernel"
                if dense
                else (
                    "sparse_payload_support_nonexpanding"
                    if on_sparse
                    else "sparse_payload_kernel"
                )
            ),
            "finiteness_certificate_scanned": on_sparse,
            "external_diagonal_support_fast_path_commits": (
                1 if on_sparse else 0
            ),
            "structural_zero_authority": (
                "not_applicable"
                if dense
                else "exact_candidate_payload_witness"
            ),
            "structural_zero_decisions": decisions,
            "structural_false_zero_events": 0,
            "trace_input_active_blocks": 1024 if dense else input_blocks,
            "active_blocks": active_blocks,
        }

    @classmethod
    def _finalize_row(
        cls,
        *,
        mode: str,
        backend: str,
        density: float,
        block_id: int,
        density_id: int,
    ) -> dict:
        dense = backend == summary.DENSE_BACKEND
        on_sparse = not dense and mode == "on"
        input_blocks = int(density * 1024)
        decisions = 0 if dense or on_sparse else input_blocks
        return {
            **cls._common(
                mode=mode,
                backend=backend,
                density=density,
                block_id=block_id,
                density_id=density_id,
            ),
            "record_type": "cuda_gate_finalize",
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "gate_trace_reserve": 100,
            "timing_scope": (
                "host_wall_Finalize_plus_optional_ExportState"
            ),
            "final_export_enabled": False,
            "final_state_amplitudes": 0,
            "final_state_digest": None,
            "elapsed_ns": 1.0,
            "metadata_finalize_elapsed_ns": 1.0,
            "structural_zero_authority": (
                "not_applicable"
                if dense
                else "exact_candidate_payload_witness"
            ),
            "structural_zero_decisions": decisions,
            "structural_false_zero_events": 0,
            "external_diagonal_support_fast_path_commits": (
                1 if on_sparse else 0
            ),
        }

    @classmethod
    def _populate(cls, root: Path) -> None:
        (root / "environment.json").write_text(
            json.dumps(cls._environment()), encoding="utf-8"
        )
        for block_id in range(summary.BLOCK_COUNT):
            for mode in summary.MODE_POLICY:
                rows: list[dict] = []
                for density_id, density in enumerate(summary.DENSITIES):
                    for backend in summary.BACKENDS:
                        rows.extend(
                            cls._raw_row(
                                mode=mode,
                                backend=backend,
                                density=density,
                                block_id=block_id,
                                density_id=density_id,
                                iteration=iteration,
                            )
                            for iteration in range(
                                summary.MEASURED_ITERATIONS
                            )
                        )
                        rows.append(
                            cls._finalize_row(
                                mode=mode,
                                backend=backend,
                                density=density,
                                block_id=block_id,
                                density_id=density_id,
                            )
                        )
                (root / f"block-{block_id}-{mode}.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows),
                    encoding="utf-8",
                )

    @staticmethod
    def _mutate_first_row(
        path: Path, key: str, value: object, *, row_index: int = 0
    ) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[row_index])
        row[key] = value
        lines[row_index] = json.dumps(row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_exhaustive_bootstrap_is_deterministic(self) -> None:
        first = summary.paired_bootstrap_geomean_ci([2.0] * 5)
        second = summary.paired_bootstrap_geomean_ci([2.0] * 5)
        self.assertEqual(first, second)
        self.assertEqual(first["resamples"], 3125)
        self.assertEqual(first["lower"], 2.0)
        self.assertEqual(first["upper"], 2.0)
        self.assertIsNone(first["random_seed"])

    def test_summary_uses_paired_block_p50s(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            result = summary.summarize(root)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["protocol"]["paired_blocks"], 5)
        self.assertEqual(
            result["protocol"]["measured_iterations_per_context"], 100
        )
        self.assertEqual(
            result["protocol"]["order_crossing_evidence"], "unavailable"
        )
        self.assertEqual(
            result["mechanism_audit"]["fast_on_sparse"],
            {
                "timed_rows": 2000,
                "finiteness_scans": 2000,
                "fast_path_commits": 2000,
                "false_zero_events": 0,
            },
        )
        for item in result["densities"]:
            self.assertEqual(len(item["paired_block_p50_samples"]), 5)
            self.assertTrue(
                math.isclose(
                    item["fast_on_vs_off"]["geometric_mean_speedup"],
                    2.0,
                )
            )
            self.assertTrue(
                math.isclose(
                    item["fast_on_vs_custatevec"][
                        "geometric_mean_speedup"
                    ],
                    4.0,
                )
            )
            self.assertEqual(
                item["fast_on_vs_off"]["bootstrap_95_percent_ci"][
                    "resamples"
                ],
                3125,
            )
        self.assertEqual(len(result["source_manifest"]), 11)
        self.assertRegex(result["source_aggregate_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(
            result["processor_aggregate_sha256"], r"^[0-9a-f]{64}$"
        )

    def test_fails_closed_on_scan_and_protocol_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            target = root / "block-0-on.jsonl"
            self._mutate_first_row(
                target,
                "finiteness_certificate_scanned",
                False,
                row_index=101,
            )
            with self.assertRaisesRegex(ValueError, "runtime scan"):
                summary.summarize(root)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            target = root / "block-0-off.jsonl"
            self._mutate_first_row(target, "warmups", 9)
            with self.assertRaisesRegex(ValueError, "10/100"):
                summary.summarize(root)

    def test_fails_closed_on_unpaired_semantics_or_false_zero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            target = root / "block-0-off.jsonl"
            self._mutate_first_row(
                target,
                "gate_semantic_digest",
                "fnv1a64-gate-v1:fedcba9876543210",
            )
            with self.assertRaisesRegex(
                ValueError, "identity drifts|pairing differs"
            ):
                summary.summarize(root)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            target = root / "block-0-on.jsonl"
            self._mutate_first_row(
                target, "structural_false_zero_events", 1
            )
            with self.assertRaisesRegex(ValueError, "false-zero event"):
                summary.summarize(root)

    def test_fails_closed_on_absolute_domain_and_provenance_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            self._mutate_first_row(
                root / "block-0-on.jsonl", "target_locality", "internal"
            )
            with self.assertRaisesRegex(ValueError, "state-density protocol"):
                summary.summarize(root)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            self._mutate_first_row(
                root / "block-0-on.jsonl", "build_flags", ""
            )
            with self.assertRaisesRegex(ValueError, "provenance string"):
                summary.summarize(root)

    def test_requires_distinct_seed_and_pre_state_per_block(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            for mode in summary.MODE_POLICY:
                path = root / f"block-1-{mode}.jsonl"
                lines = path.read_text(encoding="utf-8").splitlines()
                for index in range(202):
                    row = json.loads(lines[index])
                    row["seed"] = 1000
                    row["case_id"] = (
                        "rz-q22-b12-t18-cnone-a16-s1000"
                    )
                    row["pre_state_digest"] = "fnv1a64:" + "0" * 16
                    lines[index] = json.dumps(row)
                path.write_text(
                    "\n".join(lines) + "\n", encoding="utf-8"
                )
            with self.assertRaisesRegex(
                ValueError, "distinct seeds and pre-states"
            ):
                summary.summarize(root)

    def test_main_refuses_to_write_into_raw_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._populate(root)
            with self.assertRaisesRegex(ValueError, "refusing to write"):
                summary.main(
                    (
                        "--raw-dir",
                        str(root),
                        "--output",
                        str(root / "summary.json"),
                    )
                )


if __name__ == "__main__":
    unittest.main()
