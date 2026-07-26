from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "support_ab", ROOT / "scripts" / "run_support_only_ab.py"
)
assert SPEC is not None and SPEC.loader is not None
support_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(support_ab)
TEX_SPEC = importlib.util.spec_from_file_location(
    "support_ab_tex", ROOT / "scripts" / "generate_support_only_ab_tex.py"
)
assert TEX_SPEC is not None and TEX_SPEC.loader is not None
support_ab_tex = importlib.util.module_from_spec(TEX_SPEC)
TEX_SPEC.loader.exec_module(support_ab_tex)


class SupportOnlyAbTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = support_ab.load_config(
            ROOT
            / "configs"
            / "experiments"
            / "jetson-support-only-ab.json"
        )

    def fake_record(
        self, *, support_only: bool, elapsed_ns: float
    ) -> dict:
        mass = 16 if support_only else 128
        support = 112 if support_only else 0
        return {
            "status": "PASS",
            "backend": "block_sparse_budgeted_cuda",
            "benchmark": "fixed-hamming",
            "qubits": 18,
            "requested_depth": 128,
            "precision": "fp64",
            "block_bits": 8,
            "accuracy_contract_id": "f99",
            "approximation_policy_name": "retained-mass",
            "approximation_policy_config": {
                "budgeted_signed_monomial_fast_path": True,
                "budgeted_support_only_fast_path": support_only,
            },
            "structural_zero_authority": "exact_candidate_payload_witness",
            "structural_false_zero_measurement": (
                support_ab.WITNESS_MEASUREMENT
            ),
            "structural_zero_decisions": 1048,
            "structural_false_zero_events": 0,
            "cuda_budgeted_pruning_counters": {
                "mass_measurements": mass,
                "support_only_scans": support,
                "structural_zero_witnessed_decisions": 1048,
                "structural_false_zero_vetoes": 0,
                "structural_zero_witness_payload_bytes_read": 4292608,
            },
            "elapsed_ns": elapsed_ns,
            "circuit_semantic_digest": "sha256:circuit",
            "execution_circuit_semantic_digest": "sha256:execution",
            "build_flags": "strict",
            "git_sha": "abc",
            "gpu_name": "Jetson",
            "cuda_runtime_version": 13000,
            "cuquantum_version": "cuStateVec 1.14.0",
            "approximation_experiment_policy_digest": (
                "sha256:on" if support_only else "sha256:off"
            ),
        }

    def test_percentile_uses_nearest_rank(self) -> None:
        self.assertEqual(
            support_ab.percentile_nearest_rank(
                [float(value) for value in range(1, 21)], 0.90
            ),
            18.0,
        )

    def test_summary_enforces_same_binary_mechanism_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for pair in range(self.config["measured_pairs"]):
                for mode in ("on", "off"):
                    record = self.fake_record(
                        support_only=mode == "on",
                        elapsed_ns=10.0 if mode == "on" else 12.0,
                    )
                    (root / f"measure-{pair:02d}-{mode}.json").write_text(
                        json.dumps(record), encoding="utf-8"
                    )
            result = support_ab.summarize_raw(root, self.config)
            self.assertTrue(
                math.isclose(result["paired_ratio_median"], 1.2)
            )
            self.assertTrue(
                math.isclose(result["paired_ratio_p90"], 1.2)
            )
            self.assertTrue(
                math.isclose(result["ratio_of_marginal_medians"], 1.2)
            )
            self.assertTrue(
                math.isclose(
                    result["ratio_of_marginal_p90_latencies"], 1.2
                )
            )
            self.assertEqual(
                result["paired_ratio_direction"],
                (
                    "support_only_off_elapsed_ns_over_"
                    "support_only_on_elapsed_ns"
                ),
            )
            self.assertEqual(result["structural_false_zero_events"], 0)

            tampered = root / "measure-00-on.json"
            record = json.loads(tampered.read_text(encoding="utf-8"))
            record["structural_false_zero_measurement"] = "unavailable"
            tampered.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "witness is missing"):
                support_ab.summarize_raw(root, self.config)

    def test_summary_distinguishes_paired_and_marginal_ratios(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for pair in range(self.config["measured_pairs"]):
                on_elapsed = float(pair + 1)
                off_elapsed = 20.0
                support_ab.atomic_json(
                    root / f"measure-{pair:02d}-on.json",
                    self.fake_record(
                        support_only=True, elapsed_ns=on_elapsed
                    ),
                )
                support_ab.atomic_json(
                    root / f"measure-{pair:02d}-off.json",
                    self.fake_record(
                        support_only=False, elapsed_ns=off_elapsed
                    ),
                )

            result = support_ab.summarize_raw(root, self.config)
            ratios = [
                20.0 / float(pair + 1)
                for pair in range(self.config["measured_pairs"])
            ]
            self.assertTrue(
                math.isclose(
                    result["paired_ratio_median"],
                    support_ab.statistics.median(ratios),
                )
            )
            self.assertTrue(
                math.isclose(
                    result["paired_ratio_p90"],
                    support_ab.percentile_nearest_rank(ratios, 0.90),
                )
            )
            self.assertTrue(
                math.isclose(
                    result["ratio_of_marginal_medians"],
                    20.0 / 10.5,
                )
            )
            self.assertTrue(
                math.isclose(
                    result["ratio_of_marginal_p90_latencies"],
                    20.0 / 18.0,
                )
            )
            self.assertFalse(
                math.isclose(
                    result["paired_ratio_p90"],
                    result["ratio_of_marginal_p90_latencies"],
                )
            )

    def test_tex_generator_rejects_raw_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for pair in range(self.config["measured_pairs"]):
                for mode in ("on", "off"):
                    record = self.fake_record(
                        support_only=mode == "on",
                        elapsed_ns=10.0 if mode == "on" else 12.0,
                    )
                    support_ab.atomic_json(
                        root / f"measure-{pair:02d}-{mode}.json",
                        record,
                    )
            result = support_ab.summarize_raw(root, self.config)
            manifest = {
                "schema_version": 1,
                "experiment": self.config["experiment"],
                "status": "complete",
                "source_config": (
                    "configs/experiments/jetson-support-only-ab.json"
                ),
                "source_config_sha256": support_ab.sha256(
                    ROOT
                    / "configs"
                    / "experiments"
                    / "jetson-support-only-ab.json"
                ),
                "warmup_pairs": 3,
                "measured_pairs": 20,
                "result": result,
            }
            support_ab.atomic_json(root / "manifest.json", manifest)
            hashes = support_ab.raw_hash_manifest(root)
            support_ab.atomic_json(root / "raw-hash-manifest.json", hashes)
            result["raw_hash_aggregate_sha256"] = hashes[
                "aggregate_sha256"
            ]
            result["source_config_sha256"] = manifest[
                "source_config_sha256"
            ]
            support_ab_tex.validate(result, root)
            rendered = support_ab_tex.render(result)
            self.assertIn(
                r"\newcommand{\SupportAbPairedMedianSpeedup}{1.200}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\SupportAbPairedPninetySpeedup}{1.200}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\SupportAbMarginalMedianRatio}{1.200}",
                rendered,
            )
            self.assertIn(
                r"\newcommand{\SupportAbMarginalPninetyRatio}{1.200}",
                rendered,
            )
            self.assertNotIn(r"\SupportAbMedianSpeedup", rendered)
            self.assertNotIn(r"\SupportAbPninetySpeedup", rendered)
            target = root / "measure-00-on.json"
            target.write_bytes(target.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "manifest file set"):
                support_ab_tex.validate(result, root)


if __name__ == "__main__":
    unittest.main()
