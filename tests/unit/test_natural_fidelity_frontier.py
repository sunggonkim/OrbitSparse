#!/usr/bin/env python3
"""Contract tests for the sealed Jetson natural-workload frontier."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import run_fidelity_frontier as runner  # noqa: E402


CONFIG_PATH = (
    REPOSITORY_ROOT
    / "configs"
    / "experiments"
    / "jetson-fidelity-frontier-natural.json"
)


class NaturalFidelityFrontierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = runner.load_config(CONFIG_PATH)
        cls.workloads = {
            str(value["id"]): value
            for value in cls.config["workloads"]
        }
        cls.variants = {
            str(value["id"]): value
            for value in cls.config["variants"]
        }

    def _load_mutation(self, mutate: Any) -> dict[str, Any]:
        value = json.loads(json.dumps(self.config))
        mutate(value)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mutated.json"
            path.write_text(
                json.dumps(value, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            return runner.load_config(path)

    def test_suite_locks_supported_natural_regimes_and_tiers(self) -> None:
        self.assertEqual(
            self.config["workload_suite"], "c9_natural_frontier"
        )
        self.assertIn(
            self.config["workload_suite"],
            runner.HARDENED_WORKLOAD_SUITES,
        )
        self.assertEqual(
            {
                identifier: (
                    workload["builtin"],
                    workload["sparsity_regime"],
                    workload["qubits"],
                    workload["depth"],
                )
                for identifier, workload in self.workloads.items()
            },
            {
                "fixed_hamming": (
                    "fixed-hamming",
                    "favorable_structured",
                    18,
                    128,
                ),
                "qaoa_ring": (
                    "qaoa-ring",
                    "transitional_mixed_to_dense",
                    18,
                    2,
                ),
                "qft": (
                    "qft-seeded",
                    "adverse_dense",
                    18,
                    0,
                ),
            },
        )
        self.assertEqual(set(self.variants), set(runner.VARIANT_CONTRACT))
        self.assertEqual(
            {
                identifier: float(value["target_squared_fidelity"])
                for identifier, value in self.variants.items()
            },
            {
                "vendor_dense": 1.0,
                "exact_sparse": 1.0,
                "f9999_sparse": 0.9999,
                "f99_sparse": 0.99,
                "f95_sparse": 0.95,
                "f90_sparse": 0.9,
            },
        )

    def test_production_schedule_is_fully_crossed_and_pair_contiguous(
        self,
    ) -> None:
        axes = runner.effective_axes(self.config, production=True)
        self.assertEqual(axes["instance_seeds"], [41, 73, 107, 149, 193])
        self.assertEqual(axes["thermal_blocks"], [0, 1, 2, 3, 4])
        self.assertEqual(axes["warmup_iterations"], 10)
        self.assertEqual(axes["measured_repetitions"], 100)
        self.assertEqual(
            axes["repetition_scope"], "per_seed_thermal_block"
        )

        schedule = runner.build_schedule(
            self.config, production=True
        )
        replay = runner.build_correctness_schedule(
            self.config, production=True
        )
        self.assertEqual(len(schedule), 49_500)
        self.assertEqual(
            Counter(item["phase"] for item in schedule),
            {"warmup": 4_500, "measured": 45_000},
        )
        self.assertEqual(len(replay), 90)

        measured = [
            item for item in schedule if item["phase"] == "measured"
        ]
        cells = Counter(
            (
                item["workload"],
                item["instance_seed"],
                item["thermal_block"],
                item["variant"],
            )
            for item in measured
        )
        self.assertEqual(len(cells), 3 * 5 * 5 * 6)
        self.assertEqual(set(cells.values()), {100})

        pairs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in measured:
            pairs[str(item["pair_id"])].append(item)
        self.assertEqual(len(pairs), 3 * 5 * 5 * 100)
        for items in pairs.values():
            self.assertEqual(len(items), 6)
            self.assertEqual(
                {str(item["variant"]) for item in items},
                set(runner.VARIANT_CONTRACT),
            )
            positions = sorted(
                int(item["global_randomized_order"]) for item in items
            )
            self.assertEqual(
                positions,
                list(range(positions[0], positions[0] + 6)),
            )

    def test_smoke_geometry_exercises_all_supported_builtin_commands(
        self,
    ) -> None:
        workloads = {
            str(value["id"]): value
            for value in runner.effective_workloads(
                self.config, production=False
            )
        }
        self.assertEqual(
            {
                identifier: (
                    value["qubits"],
                    value["depth"],
                    value["active_qubits"],
                )
                for identifier, value in workloads.items()
            },
            {
                "fixed_hamming": (10, 16, 0),
                "qaoa_ring": (10, 1, 0),
                "qft": (10, 0, 0),
            },
        )
        schedule = runner.build_schedule(
            self.config, production=False
        )
        replay = runner.build_correctness_schedule(
            self.config, production=False
        )
        self.assertEqual(len(schedule), 36)
        self.assertEqual(len(replay), 18)

        for workload_id, workload in workloads.items():
            task = next(
                item
                for item in schedule
                if item["phase"] == "measured"
                and item["workload"] == workload_id
                and item["variant"] == "f99_sparse"
            )
            command = runner.command_for(
                Path("/sealed/sparseq-run"),
                Path("/sealed/platform.json"),
                self.config,
                workload,
                self.variants["f99_sparse"],
                task,
                role=runner.TIMED_ROLE,
                output=Path("/tmp/natural-smoke.jsonl"),
            )
            self.assertEqual(
                command[command.index("--builtin") + 1],
                workload["builtin"],
            )
            self.assertIn("--budgeted-projection-mode", command)
            self.assertIn("mass_epoch_scoped", command)
            self.assertIn("--minimum-avoided-block-gate-uses", command)
            self.assertIn("256", command)
            self.assertEqual(
                command[
                    command.index("--approximation-publication") + 1
                ],
                runner.APPROXIMATION_PUBLICATION_COMMIT,
            )
            self.assertIn("--no-verify-final-state", command)

    def test_hardened_contract_and_geometry_mutations_fail_closed(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError, "hardened evidence contract differs"
        ):
            self._load_mutation(
                lambda value: value["hardened_evidence"].update(
                    {"collector_executable": "/tmp/tegrastats"}
                )
            )
        with self.assertRaisesRegex(
            ValueError, "qft: C9 natural workload geometry differs"
        ):
            self._load_mutation(
                lambda value: value["workloads"][2].update(
                    {"builtin": "random", "depth": 80}
                )
            )
        with self.assertRaisesRegex(
            ValueError, "mass-epoch ROI policy must be exactly 256"
        ):
            self._load_mutation(
                lambda value: value.update(
                    {"minimum_avoided_block_gate_uses": 255}
                )
            )

    def test_production_dry_run_seals_exact_cardinality(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "raw"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(
                        REPOSITORY_ROOT
                        / "scripts"
                        / "run_fidelity_frontier.py"
                    ),
                    "--config",
                    str(CONFIG_PATH),
                    "--output-dir",
                    str(output),
                    "--production",
                    "--dry-run",
                ],
                cwd=REPOSITORY_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = runner.read_json(output / "manifest.json")
            self.assertEqual(manifest["status"], "dry_run")
            self.assertTrue(manifest["sealed"])
            self.assertTrue(manifest["inventory_complete"])
            self.assertEqual(manifest["schedule_records"], 49_500)
            self.assertEqual(
                manifest["correctness_schedule_records"], 90
            )
            self.assertEqual(
                {
                    value["id"]
                    for value in manifest["effective_workloads"]
                },
                {"fixed_hamming", "qaoa_ring", "qft"},
            )
            runner.verify_raw_hash_manifest_local(output)


if __name__ == "__main__":
    unittest.main()
