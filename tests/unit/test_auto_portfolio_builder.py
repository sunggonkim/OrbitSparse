#!/usr/bin/env python3
"""Regression tests for production auto-calibration portfolio sealing."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIRECTORY = REPOSITORY_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIRECTORY))

import build_auto_portfolio as portfolio  # noqa: E402


CURVE_BUILD_FLAGS = (
    "NDEBUG;CXX20;CUDA20;-O3;-Wall;-Wextra;-Wconversion;-Wshadow;-Werror;"
    "fingerprint=cuda-build-001;"
    "cuquantum_fingerprint=cuquantum-build-001"
)
EVIDENCE_BUILD_FLAGS = (
    "C++20;-Wall;-Wextra;-Wpedantic;-Wconversion;-Wshadow;-Werror;"
    "core_fingerprint=core-build-001;"
    "cuda_fingerprint=cuda-build-001;"
    "cuquantum_fingerprint=cuquantum-build-001"
)
DIGEST_A = "fnv1a64-gate-v1:00000000000000a1"
DIGEST_B = "fnv1a64-gate-v1:00000000000000b2"
DIGEST_C = "fnv1a64-gate-v1:00000000000000c3"
KEY_A = portfolio.cost_class_key(
    2, "general_diagonal", [0], []
)
KEY_B = portfolio.cost_class_key(2, "mixing", [5], [])


def common_domain() -> dict[str, object]:
    return {
        "record_type": "cuda_gate_raw",
        "benchmark": "cuda_gate",
        "precision": "fp32",
        "qubits": 6,
        "block_bits": 2,
        "device": "NVIDIA Test GPU",
        "hostname": "test-host",
        "git_sha": "0123456789ab",
        "version": "0.1.0",
        "build_type": "release",
        "build_flags": CURVE_BUILD_FLAGS,
        "compiler": "GCC 15.1",
        "cuda_runtime_version": 13000,
        "cuda_driver_version": 13000,
        "compute_capability": "11.0",
        "compiled_cuda_architectures": "110",
        "power_profile": "TEST-MAXN",
        "timing_scope": portfolio.GATE_TIMING_SCOPE,
        "gate_trace_reserve": 1,
        "warmup_iterations": 10,
        "measured_iterations": 100,
        "certified_support_fast_path": True,
        "internal_all_active_direct_commit": True,
        "external_all_active_direct_commit": True,
        "external_diagonal_support_fast_path": True,
        "trace_orbit_activity": True,
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": False,
        "block_phase_frame": True,
        "active_id_orbit_planner": False,
        "sorted_inverse_publication_fast_path": True,
        "gate_scratch_reuse": True,
        "zero_estimator_shadow": False,
        "max_deferred_monomial_actions": 1024,
    }


def curve(digest: str, target: int) -> dict[str, object]:
    domain = common_domain()
    domain.update(
        {
            "gate": "rz" if target == 0 else "h",
            "target_class": "internal" if target < 2 else "external",
            "target_locality": "internal" if target < 2 else "external",
            "target": target,
            "target_signature": str(target),
            "target_stride": 1 << target,
            "arity": 1,
            "control_count": 0,
            "control_signature": "none",
            "control_locality": "none",
            "algebra_class": (
                "general_diagonal" if target == 0 else "mixing"
            ),
            "gate_semantic_digest": digest,
            "pre_state_policy": "fresh_backend_import_per_iteration",
            "finiteness_precondition": "none",
        }
    )
    return {
        "schema_version": 3,
        "kind": "sparseq.auto-calibration",
        "aggregation": "p50_of_matched_context_p50_ns",
        "sparse_backend": portfolio.SPARSE_BACKEND,
        "dense_backend": portfolio.DENSE_BACKEND,
        "selected_record_count": 400,
        "domain": domain,
        "points": [
            {
                "active_block_ratio": 0.25,
                "sparse_gate_ns": 100.0 + target,
                "dense_gate_ns": 200.0 + target,
                "matched_context_count": 1,
                "samples_per_backend": 100,
            },
            {
                "active_block_ratio": 1.0,
                "sparse_gate_ns": 300.0 + target,
                "dense_gate_ns": 150.0 + target,
                "matched_context_count": 1,
                "samples_per_backend": 100,
            },
        ],
    }


def conversion_record(
    iteration: int, *, elapsed_ns: float | None = None
) -> dict[str, object]:
    result = common_domain()
    result.pop("record_type")
    result.pop("benchmark")
    result.pop("timing_scope")
    result.update(
        {
            "schema_version": 1,
            "record_type": portfolio.CONVERSION_RECORD_TYPE,
            "benchmark": portfolio.CONVERSION_BENCHMARK,
            "case_id": "conversion-q6-b2-a8-s41-fp32",
            "source_backend": portfolio.SPARSE_BACKEND,
            "destination_backend": portfolio.DENSE_BACKEND,
            "backend": "block_sparse_cuda_to_dense_cuquantum",
            "implementation_variant": "host_staged_exact",
            "timing_scope": portfolio.CONVERSION_TIMING_SCOPE,
            "iteration": iteration,
            "seed": 41,
            "production_protocol": True,
            "pre_state_policy": "fixed_sparse_source_per_case",
            "requested_block_density": 0.5,
            "active_block_ratio": 0.5,
            "active_blocks": 8,
            "logical_blocks": 16,
            "block_amplitudes": 4,
            "elapsed_ns": (
                float(iteration + 1)
                if elapsed_ns is None
                else elapsed_ns
            ),
            "source_state_digest": "fnv1a64:0011223344556677",
            "sparse_export_state_digest": "fnv1a64:0011223344556677",
            "dense_import_state_digest": "fnv1a64:0011223344556677",
            "state_digest_method": (
                "fnv1a64-complex128-components-le-v1"
            ),
            "state_digest_verified": True,
            "host_staging_bytes": 1024,
            "sparse_payload_bytes": 256,
            "sparse_index_bytes": 64,
            "sparse_phase_bytes": 32,
            "dense_payload_bytes": 512,
            "estimated_transfer_bytes": 864,
            "sparse_peak_allocated_bytes": 4096,
            "dense_peak_allocated_bytes": 8192,
            "custatevec_version": "1.14.0",
            "benchmark_build_fingerprint": "conversion-bench-001",
        }
    )
    return result


def schedule_evidence() -> dict[str, object]:
    return {
        "schema_version": 1,
        "record_type": "plan",
        "status": "PASS",
        "backend_constructed": False,
        "backend_initialized": False,
        "gates_executed": 0,
        "state_observations": 0,
        "calibration_digest": None,
        "backend": "block_sparse_cuda",
        "precision": "fp32",
        "qubits": 6,
        "block_bits": 2,
        "gate_trace_reserve": 3,
        "certified_support_fast_path": True,
        "internal_all_active_direct_commit": True,
        "external_all_active_direct_commit": True,
        "external_diagonal_support_fast_path": True,
        "trace_orbit_activity": True,
        "deferred_monomial_epoch": True,
        "affine_phase_compiler": False,
        "block_phase_frame": True,
        "active_id_orbit_planner": False,
        "sorted_inverse_publication_fast_path": True,
        "gate_scratch_reuse": True,
        "zero_estimator_shadow": False,
        "max_deferred_monomial_actions": 1024,
        "hostname": "test-host",
        "git_sha": "0123456789ab",
        "version": "0.1.0",
        "compiler": "GCC 15.1",
        "build_type": "release",
        "power_profile": "TEST-MAXN",
        "compiled_cuda_architectures": "110",
        "cuda_runtime_version": 13000,
        "cuda_driver_version": 13000,
        "gpu_name": "NVIDIA Test GPU",
        "gpu_compute_capability": "11.0",
        "build_flags": EVIDENCE_BUILD_FLAGS,
        "execution_circuit_semantic_digest": (
            "sha256-circuit-semantic-v1:deadbeef"
        ),
        "execution_circuit_digest": "fnv1a64-circuit-v1:deadbeef",
        "scheduled_logical_circuit_digest": (
            "fnv1a64-circuit-v1:feedface"
        ),
        "gate_schedule": "proof-gated-locality",
        "wire_layout": "auto",
        "wire_layout_digest": "fnv1a64-layout-v1:cafebabe",
        "planned_gate_semantic_digests": [DIGEST_A, DIGEST_B, DIGEST_C],
        "planned_gate_cost_class_keys": [KEY_A, KEY_B, KEY_A],
        "planned_gates": [
            {
                "gate_index": 2,
                "gate_semantic_digest": DIGEST_C,
                "target_signature": "1",
                "control_signature": "none",
                "algebra_class": "general_diagonal",
            },
            {
                "gate_index": 0,
                "gate_semantic_digest": DIGEST_A,
                "target_signature": "0",
                "control_signature": "none",
                "algebra_class": "general_diagonal",
            },
            {
                "gate_index": 1,
                "gate_semantic_digest": DIGEST_B,
                "target_signature": "5",
                "control_signature": "none",
                "algebra_class": "mixing",
            },
        ],
    }


class AutoPortfolioBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.curve_a = curve(DIGEST_A, 0)
        self.curve_b = curve(DIGEST_B, 5)
        self.domain = self.curve_a["domain"]
        assert isinstance(self.domain, dict)
        self.records = [conversion_record(index) for index in range(100)]

    def test_rejects_legacy_apply_only_gate_timing_scope(self) -> None:
        invalid = curve(DIGEST_A, 0)
        domain = invalid["domain"]
        assert isinstance(domain, dict)
        domain["timing_scope"] = "host_wall_Backend::ApplyGate"
        with self.assertRaisesRegex(ValueError, "gate timing_scope"):
            portfolio.validate_curve(invalid, "curve")

    def test_balanced_evidence_binds_counts_not_only_labels(self) -> None:
        exact = curve(DIGEST_A, 0)
        exact_domain = exact["domain"]
        assert isinstance(exact_domain, dict)
        exact_domain.update(
            {
                "backend_order_protocol":
                    "paired_mirrored_dense_sparse_v1",
                "density_order_protocol":
                    "seeded_density_permutation_v1",
            }
        )
        points = exact["points"]
        assert isinstance(points, list)
        for point in points:
            assert isinstance(point, dict)
            point["samples_per_backend"] = 200
            point["matched_context_count"] = 2
        exact["selected_record_count"] = 800
        exact["order_evidence"] = {
            "schema": "balanced-gate-calibration-order-v1",
            "backend_order_protocol":
                "paired_mirrored_dense_sparse_v1",
            "density_order_protocol":
                "seeded_density_permutation_v1",
            "density_count": 2,
            "mirrored_case_count_per_density": {
                "0.25": 1,
                "1.0": 1,
            },
        }
        portfolio.validate_balanced_curve_evidence([exact])

        forged = json.loads(json.dumps(exact))
        forged["points"][0]["samples_per_backend"] = 100
        forged["points"][0]["matched_context_count"] = 1
        with self.assertRaisesRegex(
            ValueError, "inconsistent sample/context counts"
        ):
            portfolio.validate_balanced_curve_evidence([forged])

        forged_density_count = json.loads(json.dumps(exact))
        forged_density_count["order_evidence"]["density_count"] = 1
        with self.assertRaisesRegex(ValueError, "wrong density_count"):
            portfolio.validate_balanced_curve_evidence(
                [forged_density_count]
            )

        conservative = json.loads(json.dumps(exact))
        conservative["aggregation"] = (
            "conservative_min_sparse_p50_max_dense_p50_across_"
            "frozen_exact_contexts"
        )
        conservative["selected_record_count"] = 1600
        conservative["order_evidence"] = {
            "schema": "balanced-gate-calibration-order-v1",
            "backend_order_protocol":
                "paired_mirrored_dense_sparse_v1",
            "density_order_protocol":
                "seeded_density_permutation_v1",
            "density_count": 2,
            "representative_count": 2,
            "exact_gate_semantic_digests": [DIGEST_A, DIGEST_B],
        }
        for point in conservative["points"]:
            point["samples_per_backend"] = 400
            point["matched_context_count"] = 4
        portfolio.validate_balanced_curve_evidence([conservative])

    def test_aggregate_conversion_reports_robust_tail_metadata(self) -> None:
        aggregate = portfolio.aggregate_conversion(
            self.records, self.domain
        )
        self.assertEqual(aggregate["aggregation"], "p50_of_complete_case_p50_ns")
        self.assertEqual(aggregate["elapsed_ns"], 50.5)
        self.assertEqual(aggregate["sample_count"], 100)
        self.assertEqual(aggregate["case_count"], 1)
        percentiles = aggregate["percentiles_ns"]
        self.assertIsInstance(percentiles, dict)
        assert isinstance(percentiles, dict)
        self.assertAlmostEqual(percentiles["raw_sample_p99"], 99.01)
        self.assertAlmostEqual(percentiles["raw_sample_p99_9"], 99.901)

    def test_rejects_nonproduction_or_incomplete_conversion(self) -> None:
        nonproduction = [dict(record) for record in self.records]
        nonproduction[0]["production_protocol"] = False
        with self.assertRaisesRegex(ValueError, "production protocol"):
            portfolio.aggregate_conversion(nonproduction, self.domain)

        with self.assertRaisesRegex(ValueError, "exactly one sample"):
            portfolio.aggregate_conversion(self.records[:-1], self.domain)

    def test_rejects_state_or_build_domain_mismatch(self) -> None:
        corrupted = [dict(record) for record in self.records]
        corrupted[3]["dense_import_state_digest"] = (
            "fnv1a64:8899aabbccddeeff"
        )
        with self.assertRaisesRegex(ValueError, "changed the state digest"):
            portfolio.aggregate_conversion(corrupted, self.domain)

        mismatched = [dict(record) for record in self.records]
        mismatched[0]["build_flags"] = "different"
        with self.assertRaisesRegex(ValueError, "build_flags"):
            portfolio.aggregate_conversion(mismatched, self.domain)

    def test_extracts_final_post_schedule_layout_order(self) -> None:
        (
            sequence,
            cost_classes,
            metadata,
        ) = portfolio.extract_planned_gate_digests(
            schedule_evidence(), self.domain, "evidence"
        )
        self.assertEqual(sequence, [DIGEST_A, DIGEST_B, DIGEST_C])
        self.assertEqual(cost_classes, [KEY_A, KEY_B, KEY_A])
        self.assertEqual(metadata["gate_count"], 3)

        invalid = schedule_evidence()
        invalid["gpu_name"] = "different"
        with self.assertRaisesRegex(ValueError, "gpu_name"):
            portfolio.extract_planned_gate_digests(
                invalid, self.domain, "evidence"
            )

        digest_only = schedule_evidence()
        digest_only.pop("planned_gates")
        with self.assertRaisesRegex(ValueError, "requires full planned_gates"):
            portfolio.extract_planned_gate_digests(
                digest_only, self.domain, "evidence"
            )

    def test_load_curves_rejects_mixed_platform(self) -> None:
        altered = curve(DIGEST_B, 5)
        altered_domain = altered["domain"]
        assert isinstance(altered_domain, dict)
        altered_domain["power_profile"] = "OTHER"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path_a = root / "a.json"
            path_b = root / "b.json"
            path_a.write_text(json.dumps(self.curve_a), encoding="utf-8")
            path_b.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "power_profile"):
                portfolio.load_curves([path_a, path_b])

    def test_load_curves_rejects_duplicate_cost_class(self) -> None:
        same_class = curve(DIGEST_C, 0)
        same_domain = same_class["domain"]
        assert isinstance(same_domain, dict)
        same_domain["target"] = 1
        same_domain["target_signature"] = "1"
        same_domain["target_stride"] = 2
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path_a = root / "a.json"
            path_c = root / "c.json"
            path_a.write_text(json.dumps(self.curve_a), encoding="utf-8")
            path_c.write_text(json.dumps(same_class), encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "duplicate gate cost class"
            ):
                portfolio.load_curves([path_a, path_c])

    def test_cost_class_preserves_order_and_ignores_control_value(
        self,
    ) -> None:
        self.assertEqual(
            KEY_A,
            "sparseq-cost-class-v1:b=2|a=general_diagonal"
            "|r=1|t=I|c=0|u=none",
        )
        self.assertEqual(
            KEY_B,
            "sparseq-cost-class-v1:b=2|a=mixing"
            "|r=1|t=E|c=0|u=none",
        )
        self.assertEqual(
            portfolio.cost_class_key(
                2, "signed_monomial", [0], [1, 5]
            ),
            portfolio.cost_class_key(
                2, "signed_monomial", [1], [0, 4]
            ),
        )
        self.assertNotEqual(
            portfolio.cost_class_key(
                2, "signed_monomial", [0, 5], []
            ),
            portfolio.cost_class_key(
                2, "signed_monomial", [5, 0], []
            ),
        )

    def test_rejects_duplicate_and_overlapping_qubits(self) -> None:
        invalid_domains = [
            {
                "arity": 2,
                "target_signature": "0,0",
            },
            {
                "control_count": 2,
                "control_signature": "1=0,1=1",
            },
            {
                "control_count": 1,
                "control_signature": "0=1",
            },
        ]
        for update in invalid_domains:
            with self.subTest(update=update):
                invalid = curve(DIGEST_A, 0)
                domain = invalid["domain"]
                assert isinstance(domain, dict)
                domain.update(update)
                with self.assertRaisesRegex(
                    ValueError, "duplicate|overlapping"
                ):
                    portfolio.validate_curve(invalid, "curve")

    def test_load_curves_accepts_runtime_scan_domain(self) -> None:
        runtime_scan_curve = curve(DIGEST_A, 0)
        runtime_scan_domain = runtime_scan_curve["domain"]
        assert isinstance(runtime_scan_domain, dict)
        runtime_scan_domain["finiteness_precondition"] = (
            "runtime_scan_included"
        )
        runtime_scan_domain["pre_state_policy"] = (
            "fresh_backend_import_then_clear_finiteness_certificate"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime-scan.json"
            path.write_text(
                json.dumps(runtime_scan_curve), encoding="utf-8"
            )
            curves, domain = portfolio.load_curves([path])
        self.assertEqual(len(curves), 1)
        curve_domain = curves[0]["domain"]
        assert isinstance(curve_domain, dict)
        self.assertEqual(
            curve_domain["finiteness_precondition"],
            "runtime_scan_included",
        )
        self.assertEqual(domain["precision"], "fp32")

    def test_cli_writes_atomic_hashed_executable_portfolio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            curve_a_path = root / "curve-a.json"
            curve_b_path = root / "curve-b.json"
            conversion_path = root / "conversion.jsonl"
            evidence_path = root / "evidence.json"
            output_path = root / "portfolio.json"
            curve_a_path.write_text(
                json.dumps(self.curve_a), encoding="utf-8"
            )
            curve_b_path.write_text(
                json.dumps(self.curve_b), encoding="utf-8"
            )
            conversion_path.write_text(
                "".join(
                    json.dumps(record) + "\n" for record in self.records
                ),
                encoding="utf-8",
            )
            evidence_path.write_text(
                json.dumps(schedule_evidence()), encoding="utf-8"
            )
            command = [
                sys.executable,
                str(SCRIPTS_DIRECTORY / "build_auto_portfolio.py"),
                "--curve",
                str(curve_a_path),
                "--curve",
                str(curve_b_path),
                "--conversion-jsonl",
                str(conversion_path),
                "--schedule-evidence",
                str(evidence_path),
                "--source-root",
                str(root),
                "--output",
                str(output_path),
            ]
            completed = subprocess.run(
                command,
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            sealed = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(sealed["schema_version"], 2)
            self.assertEqual(sealed["kind"], portfolio.PORTFOLIO_KIND)
            self.assertEqual(
                sealed["planned_gate_semantic_digests"],
                [DIGEST_A, DIGEST_B, DIGEST_C],
            )
            self.assertEqual(
                sealed["planned_gate_cost_class_keys"],
                [KEY_A, KEY_B, KEY_A],
            )
            self.assertEqual(
                {item["cost_class_key"] for item in sealed["curves"]},
                {KEY_A, KEY_B},
            )
            self.assertEqual(sealed["conversion"]["elapsed_ns"], 50.5)
            self.assertRegex(
                sealed["conversion"]["artifact_digest"],
                r"^sha256:[0-9a-f]{64}$",
            )
            self.assertEqual(
                set(sealed["input_sha256"]),
                {
                    "curve_files",
                    "conversion_jsonl_files",
                    "schedule_evidence_file",
                },
            )
            self.assertFalse(
                list(root.glob(f".{output_path.name}.*.tmp")),
                "atomic writer left a temporary sibling",
            )


if __name__ == "__main__":
    unittest.main()
