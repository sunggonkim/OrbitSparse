from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "direct_publication_ab",
    ROOT / "scripts" / "run_direct_publication_ab.py",
)
assert SPEC is not None and SPEC.loader is not None
direct_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(direct_ab)


class DirectPublicationAbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = direct_ab.load_config(
            ROOT
            / "configs"
            / "experiments"
            / "jetson-direct-publication-ab.json"
        )

    def fake_rows(
        self,
        *,
        direct_publication: bool,
        elapsed_scale: float,
        digest_suffix: str = "",
    ) -> list[dict]:
        rows: list[dict] = []
        counters = direct_ab.expected_counters(
            self.config,
            direct_publication,
        )
        for density_index, density in enumerate(
            direct_ab.EXPECTED_DENSITIES
        ):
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
                "gate_semantic_digest": "sha256:gate",
                "internal_all_active_direct_commit": False,
                "external_all_active_direct_commit": direct_publication,
                "sorted_inverse_publication_fast_path": True,
                "active_id_orbit_planner": True,
                "trace_orbit_activity": False,
            }
            input_blocks = 2 * (density_index + 1)
            candidate_blocks = 4 * (density_index + 1)
            for backend in ("dense_cuda", "block_sparse_cuda"):
                sparse = backend == "block_sparse_cuda"
                row_counters = (
                    counters
                    if sparse
                    else {key: 0 for key in direct_ab.COUNTER_KEYS}
                )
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
                        "candidate_blocks": candidate_blocks,
                        "input_active_blocks": input_blocks,
                        "trace_input_active_blocks": input_blocks,
                        "active_blocks": candidate_blocks,
                        "structural_zero_authority": (
                            "exact_candidate_payload_witness"
                            if sparse
                            else "not_applicable"
                        ),
                        "structural_zero_decisions": 0,
                        "structural_false_zero_events": 0,
                        "peak_allocated_bytes": (
                            1_000 + 10 * density_index
                            if direct_publication
                            else 1_200 + 10 * density_index
                        ),
                        **row_counters,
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
                        "structural_zero_decisions": 0,
                        "structural_false_zero_events": 0,
                        **row_counters,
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
        direct_ab.atomic_json(
            root / "environment.json",
            {
                "schema_version": 1,
                "clock_control": "uncontrolled",
                "qualification": "exploratory_only",
                "promotion_eligible": False,
            },
        )
        for phase, pair_count in (
            ("warmup", self.config["warmup_pairs"]),
            ("measure", self.config["measured_pairs"]),
        ):
            for pair in range(pair_count):
                self.write_rows(
                    root / f"{phase}-{pair:02d}-on.jsonl",
                    self.fake_rows(
                        direct_publication=True,
                        elapsed_scale=10.0,
                    ),
                )
                self.write_rows(
                    root / f"{phase}-{pair:02d}-off.jsonl",
                    self.fake_rows(
                        direct_publication=False,
                        elapsed_scale=10.0 * ratio,
                    ),
                )

    def test_command_differs_only_in_external_direct_toggle(self) -> None:
        binary = ROOT / "build-cuquantum" / "cuda_gate_bench"
        on = direct_ab.command_for(
            binary,
            self.config,
            direct_publication=True,
        )
        off = direct_ab.command_for(
            binary,
            self.config,
            direct_publication=False,
        )
        direct_ab.validate_command_pair(off, on)
        self.assertEqual(on[0], off[0])
        differences = [
            (left, right)
            for left, right in zip(on, off, strict=True)
            if left != right
        ]
        self.assertEqual(differences, [("on", "off")])
        sorted_index = on.index(
            "--sorted-inverse-publication-fast-path"
        )
        planner_index = on.index("--active-id-orbit-planner")
        self.assertEqual(on[sorted_index + 1], "on")
        self.assertEqual(on[planner_index + 1], "on")
        tampered = list(on)
        tampered[tampered.index("--qubits") + 1] = "19"
        with self.assertRaisesRegex(ValueError, "differ beyond"):
            direct_ab.validate_command_pair(off, tampered)

    def test_summary_enforces_digest_count_and_counter_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.populate(root)
            result = direct_ab.summarize_raw(root, self.config)
            self.assertEqual(result["qualification"], "exploratory_only")
            self.assertFalse(result["promotion_eligible"])
            self.assertEqual(result["aggregate_pair_samples"], 80)
            self.assertTrue(
                math.isclose(
                    result[
                        "aggregate_geomean_of_density_paired_medians"
                    ],
                    1.2,
                )
            )
            for item in result["densities"].values():
                self.assertTrue(
                    math.isclose(item["paired_ratio_median"], 1.2)
                )
                self.assertEqual(
                    item["direct_publication_on"][
                        "external_all_active_direct_commits"
                    ],
                    1,
                )
                self.assertEqual(
                    item["direct_publication_on"][
                        "sparse_inverse_radix_sort_builds"
                    ],
                    1,
                )
                self.assertEqual(
                    item["direct_publication_off"][
                        "external_all_active_direct_commits"
                    ],
                    0,
                )
                self.assertEqual(
                    item["direct_publication_off"][
                        "sparse_inverse_sorted_validation_builds"
                    ],
                    1,
                )
                self.assertEqual(
                    item["candidate_blocks"],
                    item["output_active_blocks"],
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
                    == direct_ab.EXPECTED_DENSITIES[0]
                ):
                    row["final_state_digest"] = "fnv1a64:tampered"
                    break
            self.write_rows(tampered, rows)
            with self.assertRaisesRegex(
                ValueError,
                "full-state digest differs",
            ):
                direct_ab.summarize_raw(root, self.config)

    def test_wrong_direct_counter_or_active_count_is_rejected(self) -> None:
        rows = self.fake_rows(
            direct_publication=True,
            elapsed_scale=10.0,
        )
        for row in rows:
            if (
                row["record_type"] == "cuda_gate_raw"
                and row["backend"] == "block_sparse_cuda"
            ):
                row["external_all_active_direct_commits"] = 0
                break
        with self.assertRaisesRegex(
            ValueError,
            "direct-publication counters differ",
        ):
            direct_ab.validate_run_rows(
                rows,
                self.config,
                direct_publication=True,
                label="counter-tampered",
            )

        rows = self.fake_rows(
            direct_publication=True,
            elapsed_scale=10.0,
        )
        for row in rows:
            if (
                row["record_type"] == "cuda_gate_raw"
                and row["backend"] == "block_sparse_cuda"
            ):
                row["active_blocks"] -= 1
                break
        with self.assertRaisesRegex(
            ValueError,
            "exact-active count authority differs",
        ):
            direct_ab.validate_run_rows(
                rows,
                self.config,
                direct_publication=True,
                label="count-tampered",
            )

    def test_exact_raw_file_set_and_hash_are_sealed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.populate(root)
            direct_ab.atomic_json(
                root / "manifest.json",
                {
                    "schema_version": 1,
                    "qualification": "exploratory_only",
                    "promotion_eligible": False,
                },
            )
            manifest = direct_ab.raw_hash_manifest(root, self.config)
            self.assertEqual(
                len(manifest["files"]),
                2
                * (
                    self.config["warmup_pairs"]
                    + self.config["measured_pairs"]
                )
                + 2,
            )
            self.assertEqual(
                manifest["qualification"],
                "exploratory_only",
            )
            direct_ab.atomic_json(
                root / "raw-hash-manifest.json",
                manifest,
            )
            direct_ab.verify_raw_hash_manifest(root, self.config)
            path = root / "measure-00-on.jsonl"
            path.write_text(
                path.read_text(encoding="utf-8") + " ",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                direct_ab.verify_raw_hash_manifest(root, self.config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.populate(root)
            direct_ab.atomic_json(root / "manifest.json", {})
            (root / "unregistered.txt").write_text("x", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "file set differs"):
                direct_ab.raw_hash_manifest(root, self.config)


if __name__ == "__main__":
    unittest.main()
