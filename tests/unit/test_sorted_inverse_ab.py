from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "sorted_inverse_ab", ROOT / "scripts" / "run_sorted_inverse_ab.py"
)
assert SPEC is not None and SPEC.loader is not None
sorted_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sorted_ab)


class SortedInverseAbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = sorted_ab.load_config(
            ROOT
            / "configs"
            / "experiments"
            / "jetson-sorted-inverse-ab.json"
        )

    def fake_rows(
        self,
        *,
        fast_path: bool,
        elapsed_scale: float,
        digest_suffix: str = "",
    ) -> list[dict]:
        rows: list[dict] = []
        for density_index, density in enumerate(sorted_ab.EXPECTED_DENSITIES):
            common = {
                "schema_version": 1,
                "benchmark": "cuda_gate",
                "case_id": f"h-q18-b10-t17-cnone-d{density}",
                "device": "NVIDIA Thor",
                "hostname": "jetson",
                "git_sha": "abc",
                "version": "0.1",
                "build_type": "release",
                "build_flags": "strict",
                "compiler": "gcc",
                "cuda_runtime_version": 13000,
                "cuda_driver_version": 13000,
                "compute_capability": "11.0",
                "compiled_cuda_architectures": "110",
                "power_profile": "jetson-maxn-uncontrolled-clocks",
                "qubits": 18,
                "block_bits": 10,
                "gate": "h",
                "precision": "fp32",
                "target_signature": "17",
                "control_count": 0,
                "requested_block_density": density,
                "seed": 20260726 + density_index,
                "pre_state_digest": f"fnv1a64:pre{density_index}",
                "sorted_inverse_publication_fast_path": fast_path,
                "active_id_orbit_planner": True,
                "external_all_active_direct_commit": False,
                "trace_orbit_activity": False,
            }
            expected_radix = 0 if fast_path else 1
            expected_sorted = 1 if fast_path else 0
            for backend in ("dense_cuda", "block_sparse_cuda"):
                sparse = backend == "block_sparse_cuda"
                rows.append(
                    {
                        **common,
                        "record_type": "cuda_gate_raw",
                        "backend": backend,
                        "pre_state_policy": (
                            "fresh_backend_import_per_iteration"
                        ),
                        "warmup_iterations": 0,
                        "measured_iterations": 1,
                        "iteration": 0,
                        "timing_scope": "host_wall_Backend::ApplyGate",
                        "elapsed_ns": elapsed_scale * (density_index + 1),
                        "data_motion": (
                            "sparse_payload_kernel"
                            if sparse
                            else "dense_kernel"
                        ),
                        "directory_materialized": False,
                        "candidate_blocks": 4 * (density_index + 1),
                        "input_active_blocks": 2 * (density_index + 1),
                        "active_blocks": 4 * (density_index + 1),
                        "gate_semantic_digest": "sha256:gate",
                        "structural_zero_authority": (
                            "exact_candidate_payload_witness"
                            if sparse
                            else "not_applicable"
                        ),
                        "structural_false_zero_events": 0,
                        "sparse_inverse_radix_sort_builds": (
                            expected_radix if sparse else 0
                        ),
                        "sparse_inverse_sorted_validation_builds": (
                            expected_sorted if sparse else 0
                        ),
                    }
                )
                rows.append(
                    {
                        **common,
                        "record_type": "cuda_gate_finalize",
                        "backend": backend,
                        "final_export_enabled": True,
                        "final_state_amplitudes": 1 << 18,
                        "final_state_digest": (
                            f"fnv1a64:final{density_index}{digest_suffix}"
                        ),
                        "structural_zero_authority": (
                            "exact_candidate_payload_witness"
                            if sparse
                            else "not_applicable"
                        ),
                        "structural_false_zero_events": 0,
                        "sparse_inverse_radix_sort_builds": (
                            expected_radix if sparse else 0
                        ),
                        "sparse_inverse_sorted_validation_builds": (
                            expected_sorted if sparse else 0
                        ),
                    }
                )
        return rows

    @staticmethod
    def write_rows(path: Path, rows: list[dict]) -> None:
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )

    def populate(self, root: Path, *, ratio: float = 1.2) -> None:
        for pair in range(self.config["measured_pairs"]):
            self.write_rows(
                root / f"measure-{pair:02d}-on.jsonl",
                self.fake_rows(fast_path=True, elapsed_scale=10.0),
            )
            self.write_rows(
                root / f"measure-{pair:02d}-off.jsonl",
                self.fake_rows(
                    fast_path=False, elapsed_scale=10.0 * ratio
                ),
            )

    def test_percentile_and_geometric_mean(self) -> None:
        self.assertEqual(
            sorted_ab.percentile_nearest_rank(
                [float(value) for value in range(1, 21)], 0.90
            ),
            18.0,
        )
        self.assertTrue(
            math.isclose(sorted_ab.geometric_mean([1.2, 1.2]), 1.2)
        )

    def test_command_differs_only_in_same_binary_toggle(self) -> None:
        binary = ROOT / "build-cuquantum" / "cuda_gate_bench"
        on = sorted_ab.command_for(binary, self.config, fast_path=True)
        off = sorted_ab.command_for(binary, self.config, fast_path=False)
        self.assertEqual(on[0], off[0])
        differences = [
            (left, right)
            for left, right in zip(on, off, strict=True)
            if left != right
        ]
        self.assertEqual(differences, [("on", "off")])
        self.assertIn("--final-export", on)
        self.assertIn("--active-id-orbit-planner", on)

    def test_summary_enforces_counter_and_digest_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.populate(root)
            result = sorted_ab.summarize_raw(root, self.config)
            self.assertTrue(
                math.isclose(
                    result[
                        "aggregate_geomean_of_density_paired_medians"
                    ],
                    1.2,
                )
            )
            self.assertEqual(result["aggregate_pair_samples"], 80)
            self.assertFalse(result["claim_qualified"])
            for item in result["densities"].values():
                self.assertTrue(
                    math.isclose(item["paired_ratio_median"], 1.2)
                )
                self.assertTrue(
                    math.isclose(
                        item["paired_ratio_p90_nearest_rank"], 1.2
                    )
                )
                self.assertEqual(
                    item["sorted_fast_path_on"][
                        "sorted_validation_builds_per_gate"
                    ],
                    1,
                )
                self.assertEqual(
                    item["sorted_fast_path_off"][
                        "radix_sort_builds_per_gate"
                    ],
                    1,
                )

            tampered = root / "measure-00-on.jsonl"
            rows = [
                json.loads(line)
                for line in tampered.read_text(encoding="utf-8").splitlines()
            ]
            for row in rows:
                if (
                    row["record_type"] == "cuda_gate_finalize"
                    and row["backend"] == "block_sparse_cuda"
                    and row["requested_block_density"]
                    == sorted_ab.EXPECTED_DENSITIES[0]
                ):
                    row["final_state_digest"] = "fnv1a64:tampered"
                    break
            self.write_rows(tampered, rows)
            with self.assertRaisesRegex(
                ValueError, "full-state digest differs"
            ):
                sorted_ab.summarize_raw(root, self.config)

    def test_wrong_publication_counter_is_rejected(self) -> None:
        rows = self.fake_rows(fast_path=True, elapsed_scale=10.0)
        for row in rows:
            if (
                row["record_type"] == "cuda_gate_raw"
                and row["backend"] == "block_sparse_cuda"
            ):
                row["sparse_inverse_radix_sort_builds"] = 1
                break
        with self.assertRaisesRegex(
            ValueError, "publication counters differ"
        ):
            sorted_ab.validate_run_rows(
                rows,
                self.config,
                fast_path=True,
                label="tampered",
            )

    def test_hash_manifest_detects_raw_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "one.jsonl").write_text("{}\n", encoding="utf-8")
            sorted_ab.atomic_json(
                root / "manifest.json", {"schema_version": 1}
            )
            manifest = sorted_ab.raw_hash_manifest(root)
            sorted_ab.atomic_json(root / "raw-hash-manifest.json", manifest)
            sorted_ab.verify_raw_hash_manifest(root)
            (root / "one.jsonl").write_text("{} \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                sorted_ab.verify_raw_hash_manifest(root)


if __name__ == "__main__":
    unittest.main()
