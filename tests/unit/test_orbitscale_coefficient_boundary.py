#!/usr/bin/env python3
"""Regression tests for the OrbitScale coefficient-boundary supplement."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPOSITORY_ROOT / "scripts"
CONFIG_PATH = (
    REPOSITORY_ROOT
    / "configs"
    / "experiments"
    / "orbitscale-coefficient-boundary.json"
)


def load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(
        name, REPOSITORY_ROOT / relative
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {relative}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(SCRIPTS_ROOT))
runner = load_script(
    "run_orbitscale_coefficient_boundary",
    "scripts/run_orbitscale_coefficient_boundary.py",
)
summarizer = load_script(
    "summarize_orbitscale_coefficient_boundary",
    "scripts/summarize_orbitscale_coefficient_boundary.py",
)


class OrbitScaleCoefficientBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = runner.load_config(CONFIG_PATH)
        cls.schedule = runner.expand_schedule(cls.config)

    def test_frozen_schedule_is_ten_tasks_and_twenty_cells(self) -> None:
        self.assertEqual(len(self.schedule), 10)
        self.assertEqual(
            sum(
                len(task.topologies)
                * len(task.controller_horizons)
                for task in self.schedule
            ),
            20,
        )
        self.assertEqual(
            {task.seed for task in self.schedule}, {211, 233}
        )
        self.assertEqual(
            {
                runner.task_metadata_weight(task)
                for task in self.schedule
            },
            {1, 23, 24, 26, 27},
        )
        self.assertTrue(
            all(
                task.workload == "hadamard-prefix"
                and task.qubits == 18
                and task.block_bits == 8
                and task.ranks == 4
                and task.active_qubits == 18
                and task.depth == 18
                and task.topologies
                == ("ring", "two_group_hierarchical")
                and task.controller_horizons == (4,)
                for task in self.schedule
            )
        )
        self.assertEqual(
            self.config["boundary_comparisons"],
            [
                {"seed": 211, "lower_weight": 26, "upper_weight": 27},
                {"seed": 233, "lower_weight": 23, "upper_weight": 24},
            ],
        )

    def test_cli_binds_only_the_frozen_metadata_weight(self) -> None:
        task = next(
            value
            for value in self.schedule
            if value.seed == 211
            and runner.task_metadata_weight(value) == 27
        )
        coefficients = runner.coefficients(self.config, 27)
        command = runner.task_command(
            task,
            binary=Path("/tmp/orbitscale-run"),
            source_digest="source",
            build_digest="build",
            binary_digest="binary",
            config_digest="config",
            controller_version=runner.CONTROLLER_VERSION,
            policy_coefficients=coefficients,
        )
        options = dict(zip(command[1::2], command[2::2], strict=True))
        self.assertEqual(options["--workload"], "hadamard-prefix")
        self.assertEqual(options["--qubits"], "18")
        self.assertEqual(options["--depth"], "18")
        self.assertEqual(options["--active-qubits"], "18")
        self.assertEqual(options["--block-bits"], "8")
        self.assertEqual(options["--ranks"], "4")
        self.assertEqual(options["--controller-horizons"], "4")
        self.assertEqual(
            options["--topologies"], "ring,two_group_hierarchical"
        )
        self.assertEqual(
            options["--fallback-metadata-byte-weight"], "27"
        )
        for option in (
            "--fallback-routed-byte-weight",
            "--fallback-message-weight",
            "--fallback-migration-byte-weight",
            "--fallback-rank-imbalance-weight",
            "--fallback-conversion-byte-weight",
        ):
            self.assertEqual(options[option], "1")

    def test_config_mutations_are_rejected(self) -> None:
        values = []
        weights = copy.deepcopy(self.config)
        weights["matrix"]["fallback_metadata_byte_weights"] = [1, 27]
        values.append(weights)
        expected_epoch = copy.deepcopy(self.config)
        expected_epoch["boundary_comparisons"][0][
            "expected_epoch"
        ] = 17
        values.append(expected_epoch)
        anchor = copy.deepcopy(self.config)
        anchor["robustness_anchor"]["config_sha256"] = "0" * 64
        values.append(anchor)
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(runner.BoundaryError):
                    runner.validate_config(value)

    def test_run_task_seals_gzip_and_resumes_without_reexecution(
        self,
    ) -> None:
        task = self.schedule[0]
        validation = {
            "row_count": 1,
            "exactness_failures": 0,
            "support_mismatch_total": 0,
            "zero_violation_totals": {
                field: 0
                for field in runner.robustness.ZERO_VIOLATION_FIELDS
            },
            "cell_metrics": [],
        }

        def pass_capture(_command, **kwargs):
            kwargs["stdout"].write(b'{"fake":true}\n')
            kwargs["stderr"].write(b"fake pass\n")
            return runner.campaign.ProcessResult(
                returncode=0,
                timed_out=False,
                elapsed_ns=17,
            )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            common = {
                "command": ["fake-orbitscale-run"],
                "environment": {},
                "timeout": 1,
                "source_digest": "source",
                "build_digest": "build",
                "binary_digest": "binary",
                "config_digest": "config",
                "policy_coefficients": runner.coefficients(
                    self.config, 1
                ),
                "controller_version": runner.CONTROLLER_VERSION,
            }
            with mock.patch.object(
                runner.campaign,
                "run_captured",
                side_effect=pass_capture,
            ) as captured, mock.patch.object(
                runner,
                "validate_task_output",
                return_value=validation,
            ):
                first = runner.run_task(
                    output, task, resume=False, **common
                )
                second = runner.run_task(
                    output, task, resume=True, **common
                )
            self.assertEqual(captured.call_count, 1)
            self.assertEqual(first, second)
            evidence = output / first["evidence"]["path"]
            self.assertTrue(evidence.is_file())
            self.assertEqual(evidence.read_bytes()[4:8], b"\x00\x00\x00\x00")
            self.assertEqual(first["experiment"], runner.EXPERIMENT)
            self.assertEqual(
                first["metadata_weight"],
                runner.task_metadata_weight(task),
            )

    def test_observed_adjacent_boundaries_are_derived_from_cells(
        self,
    ) -> None:
        cells = []
        for seed in runner.SEEDS:
            threshold = 27 if seed == 211 else 24
            for weight in runner.METADATA_WEIGHTS:
                for topology in runner.TOPOLOGIES:
                    above = weight >= threshold
                    cells.append(
                        {
                            "task_id": f"{seed}-{weight}-{topology}",
                            "seed": seed,
                            "metadata_weight": weight,
                            "topology": topology,
                            "controller_horizon": 4,
                            "expected_conversion": True,
                            "role_mismatch": False,
                            "observed_conversion": True,
                            "first_conversion_epoch":
                                17 if above else 18,
                            "fallback_reason":
                                "dense_cost_lower"
                                if above
                                else
                                "sparse_representation_not_smaller",
                            "fallback_policy_state_traffic_bytes":
                                10_485_760 if above else 8_388_608,
                            "fallback_policy_messages": 4 if above else 0,
                            "input_active_blocks_at_conversion":
                                512 if above else 1024,
                            "fallback_sparse_representation_bytes":
                                2_129_920 if above else 4_243_456,
                            "fallback_dense_representation_bytes":
                                4_194_304,
                            "predicted_sparse_total_cost": 1,
                            "predicted_dense_total_cost": 0,
                            "predicted_fallback_savings": 1,
                        }
                    )
        result = summarizer.summarize_cells(self.config, cells)
        self.assertEqual(result["status"], "OBSERVED")
        self.assertEqual(result["cell_count"], 20)
        self.assertEqual(
            result["decision_boundary_observed_count"], 4
        )
        self.assertEqual(
            result["decision_boundary_comparison_count"], 4
        )
        self.assertTrue(
            all(
                value["decision_boundary_observed"]
                and value["traffic_boundary_observed"]
                for value in result["comparisons"]
            )
        )
        tex = summarizer.render_tex(
            {
                "boundary": result,
                "correctness": {
                    "exactness_failure_total": 0,
                    "support_mismatch_total": 0,
                    "semantic_violation_total": 0,
                },
            }
        )
        self.assertIn(
            r"\providecommand{\OrbitScaleCoefficientBoundaryStatus}"
            "{OBSERVED}",
            tex,
        )
        self.assertIn(r"\detokenize{ring}", tex)
        self.assertIn("10485760", tex)
        self.assertIn(
            r"\providecommand{\OrbitScaleCoefficientBoundarySemanticViolations}"
            "{0}",
            tex,
        )

    def test_conversion_details_extract_raw_epoch_without_expectation(
        self,
    ) -> None:
        task = self.schedule[0]
        rows = []
        for topology in task.topologies:
            rows.append(
                {
                    "policy": "sparse_to_dense_fallback",
                    "topology_digest": topology,
                    "controller_horizon": 4,
                    "converted_to_dense": True,
                    "epoch_index": 19,
                    "fallback_reason": "dense_cost_lower",
                    "input_active_blocks": 500,
                    "fallback_sparse_representation_bytes": 2,
                    "fallback_dense_representation_bytes": 3,
                    "predicted_sparse_current_cost_total_cost": 9,
                    "predicted_dense_suffix_cost_total_cost": 7,
                    "predicted_fallback_savings": 2,
                }
            )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evidence.jsonl"
            path.write_bytes(
                b"".join(runner.canonical_bytes(row) for row in rows)
            )
            details = summarizer._conversion_details(path, task)
        self.assertEqual(
            details[("ring", 4)]["first_conversion_epoch"], 19
        )
        self.assertEqual(
            details[("two_group_hierarchical", 4)][
                "first_conversion_epoch"
            ],
            19,
        )
        self.assertEqual(
            details[("ring", 4)]["predicted_fallback_savings"], 2
        )


if __name__ == "__main__":
    unittest.main()
