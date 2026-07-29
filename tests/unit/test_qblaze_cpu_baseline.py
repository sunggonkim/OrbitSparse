#!/usr/bin/env python3
"""Hermetic tests for the qblaze CPU baseline evidence harness."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPOSITORY_ROOT / "scripts/run_qblaze_cpu_baseline.py"
SPEC = importlib.util.spec_from_file_location("run_qblaze_cpu_baseline", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {SCRIPT}")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def instruction(name: str, *, clbits: tuple[object, ...] = ()):
    return types.SimpleNamespace(
        operation=types.SimpleNamespace(name=name),
        qubits=(),
        clbits=clbits,
    )


class QblazeCpuBaselineTests(unittest.TestCase):
    def test_parse_circuit_spec_rejects_escape_and_absolute_paths(self) -> None:
        self.assertEqual(
            runner.parse_circuit_spec("bv=medium/bv_n14/bv_n14.qasm"),
            ("bv", "medium/bv_n14/bv_n14.qasm"),
        )
        with self.assertRaises(Exception):
            runner.parse_circuit_spec("bv=../bv.qasm")
        with self.assertRaises(Exception):
            runner.parse_circuit_spec("bv=/tmp/bv.qasm")
        with self.assertRaises(Exception):
            runner.parse_circuit_spec("bv=medium/bv.txt")

    def test_operation_plan_excludes_barriers_and_final_measurements(self) -> None:
        circuit = types.SimpleNamespace(
            data=[
                instruction("h"),
                instruction("barrier"),
                instruction("cx"),
                instruction("barrier"),
                instruction("measure", clbits=(object(),)),
                instruction("measure", clbits=(object(),)),
            ]
        )
        plan = runner.operation_plan(circuit)
        self.assertEqual(plan["unitary_gate_count"], 2)
        self.assertEqual(plan["removed_barrier_count"], 2)
        self.assertEqual(plan["removed_final_measurement_count"], 2)
        self.assertEqual(
            [item.operation.name for item in plan["instructions"]], ["h", "cx"]
        )

    def test_operation_plan_rejects_quantum_work_after_measurement(self) -> None:
        circuit = types.SimpleNamespace(
            data=[
                instruction("h"),
                instruction("measure", clbits=(object(),)),
                instruction("x"),
            ]
        )
        with self.assertRaisesRegex(runner.BaselineError, "only final"):
            runner.operation_plan(circuit)

    def test_operation_plan_rejects_reset_and_classical_gate(self) -> None:
        with self.assertRaisesRegex(runner.BaselineError, "reset"):
            runner.operation_plan(
                types.SimpleNamespace(data=[instruction("reset")])
            )
        with self.assertRaisesRegex(runner.BaselineError, "classical"):
            runner.operation_plan(
                types.SimpleNamespace(
                    data=[instruction("x", clbits=(object(),))]
                )
            )

    def test_percentile_uses_linear_interpolation(self) -> None:
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual(runner.percentile(values, 0.0), 1.0)
        self.assertEqual(runner.percentile(values, 0.25), 1.75)
        self.assertEqual(runner.percentile(values, 0.5), 2.5)
        self.assertEqual(runner.percentile(values, 1.0), 4.0)

    def test_summary_preserves_claim_relevant_statistics(self) -> None:
        records = []
        for index, elapsed in enumerate((100.0, 200.0, 300.0)):
            records.append(
                {
                    "circuit": {"name": "c", "unitary_gate_count": 10},
                    "elapsed_ns": elapsed,
                    "gates_per_second": 10.0e9 / elapsed,
                    "verification": {
                        "passed": True,
                        "max_abs_error_global_phase_aligned": index * 1e-12,
                        "qblaze_norm_error": index * 2e-12,
                        "qblaze_state_sha256": "sha256:same",
                    },
                }
            )
        [summary] = runner.summarize_records(records, ["c"])
        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["elapsed_ns"]["median"], 200.0)
        self.assertTrue(summary["all_state_checks_passed"])
        self.assertTrue(summary["stable_state_digest"])
        self.assertEqual(summary["maximum_state_error"], 2e-12)

    def test_refuses_to_overwrite_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.jsonl"
            path.write_text("existing\n", encoding="utf-8")
            with self.assertRaisesRegex(runner.BaselineError, "overwrite"):
                runner.require_new_outputs([path])


if __name__ == "__main__":
    unittest.main()
