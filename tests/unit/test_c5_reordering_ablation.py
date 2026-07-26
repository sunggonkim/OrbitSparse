"""Tests for the executable C5 exact-reordering experiment boundary."""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "run_c5_reordering_ablation.py"
SPEC = importlib.util.spec_from_file_location("c5_reordering", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
c5 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(c5)


class C5ReorderingAblationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = c5.load_config(
            ROOT
            / "configs"
            / "experiments"
            / "jetson-c5-reordering-smoke.json"
        )

    def _write_config(self, value: dict[str, object]) -> Path:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_only_semantically_implemented_rows_enter_schedule(self) -> None:
        schedule = c5.build_schedule(self.config)
        variants = {task["variant"] for task in schedule}
        self.assertEqual(variants, {"R0", "R1", "R2", "R4"})
        self.assertNotIn("R3", variants)
        self.assertNotIn("R5", variants)
        families = len(self.config["families"])
        seeds = len(self.config["instance_seeds"])
        expected = families * seeds * 4 * (
            self.config["warmup_iterations"]
            + self.config["measured_repetitions"]
            + 1
        )
        self.assertEqual(len(schedule), expected)
        self.assertEqual(
            len({task["task_id"] for task in schedule}), len(schedule)
        )

    def test_r3_cannot_be_relabelled_as_active_id_planner(self) -> None:
        changed = copy.deepcopy(self.config)
        r3 = next(
            variant for variant in changed["variants"]
            if variant["id"] == "R3"
        )
        r3["implemented"] = True
        r3["wire_layout"] = "identity"
        r3["gate_schedule"] = "identity"
        r3["semantic_authority"] = "active-id-orbit-planner"
        with self.assertRaisesRegex(
            ValueError, "R3: executable transformation contract changed"
        ):
            c5.load_config(self._write_config(changed))

    def test_r5_cannot_run_without_basis_authority(self) -> None:
        changed = copy.deepcopy(self.config)
        r5 = next(
            variant for variant in changed["variants"]
            if variant["id"] == "R5"
        )
        r5["implemented"] = True
        r5["wire_layout"] = "planned"
        r5["gate_schedule"] = "greedy-locality"
        r5["semantic_authority"] = "wire-plus-schedule"
        with self.assertRaisesRegex(
            ValueError, "R5: executable transformation contract changed"
        ):
            c5.load_config(self._write_config(changed))

    def test_commands_isolate_wire_and_schedule_axes(self) -> None:
        schedule = c5.build_schedule(self.config)
        families = {
            family["id"]: family for family in self.config["families"]
        }
        variants = {
            variant["id"]: variant for variant in self.config["variants"]
        }
        platform = ROOT / "configs" / "platforms" / "jetson-thor.json"
        runner = ROOT / "build-cuquantum" / "sparseq-run"
        for task in schedule:
            if task["phase"] != "correctness":
                continue
            command = c5.command_for(
                runner,
                platform,
                self.config,
                families[task["family"]],
                variants[task["variant"]],
                task,
            )
            expected_wire = {
                "R0": "identity",
                "R1": "planned",
                "R2": "identity",
                "R4": "planned",
            }[task["variant"]]
            expected_schedule = {
                "R0": "identity",
                "R1": "identity",
                "R2": "greedy-locality",
                "R4": "greedy-locality",
            }[task["variant"]]
            self.assertEqual(
                command[command.index("--wire-layout") + 1],
                expected_wire,
            )
            self.assertEqual(
                command[command.index("--gate-schedule") + 1],
                expected_schedule,
            )
            self.assertIn("--verify-each-gate", command)
            self.assertIn("--final-state-evidence", command)
            self.assertIn("--trace-orbit-activity", command)
            self.assertNotIn("--accuracy-contract", command)
            self.assertNotIn("R3", command)
            self.assertNotIn("R5", command)

    def test_kill_matrix_prevents_promotion_on_missing_bytes_or_fallback(
        self,
    ) -> None:
        criteria = {
            row["criterion"]: row for row in self.config["kill_matrix"]
        }
        self.assertEqual(
            set(criteria),
            {
                "exact_semantics",
                "realized_opportunity",
                "net_data_motion",
                "end_to_end_pareto",
                "held_out_safety",
            },
        )
        self.assertIn(
            "cannot-promote",
            criteria["net_data_motion"]["failure_action"],
        )
        self.assertIn(
            "cannot-promote",
            criteria["held_out_safety"]["failure_action"],
        )


if __name__ == "__main__":
    unittest.main()
