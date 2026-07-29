#!/usr/bin/env python3
"""Regression tests for the sealed OrbitScale robustness campaign."""

from __future__ import annotations

import copy
import csv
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
    / "orbitscale-robustness.json"
)
PRIMARY_RAW_ROOT = (
    REPOSITORY_ROOT
    / "data"
    / "raw"
    / "jetson"
    / "orbitscale-v2"
    / "20260728-evidence-primary-v2"
)
PRIMARY_PROCESSED_ROOT = (
    REPOSITORY_ROOT
    / "data"
    / "processed"
    / "orbitscale-v2"
    / "20260728-evidence-primary-v2"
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
    "run_orbitscale_robustness",
    "scripts/run_orbitscale_robustness.py",
)
summarizer = load_script(
    "summarize_orbitscale_robustness",
    "scripts/summarize_orbitscale_robustness.py",
)


class OrbitScaleRobustnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = runner.load_config(CONFIG_PATH)
        cls.schedule = runner.expand_schedule(cls.config)

    def test_frozen_schedule_has_exact_bounded_matrix(self) -> None:
        block = [
            task
            for task in self.schedule
            if task.phase == "block_sensitivity"
        ]
        coefficient = [
            task
            for task in self.schedule
            if task.phase == "coefficient_sensitivity"
        ]
        self.assertEqual(len(self.schedule), 110)
        self.assertEqual(len(block), 60)
        self.assertEqual(len(coefficient), 50)
        self.assertEqual(len({task.task_id for task in self.schedule}), 110)
        self.assertNotIn(
            "random", {task.workload for task in self.schedule}
        )
        self.assertEqual(
            {task.block_bits for task in block}, {4, 8, 12}
        )
        self.assertEqual({task.ranks for task in block}, {2, 8})
        self.assertEqual(
            {task.controller_horizons for task in block}, {(1, 8)}
        )
        self.assertEqual(
            {task.topologies for task in block},
            {("ring", "two_group_hierarchical")},
        )
        self.assertEqual(
            {task.seed for task in self.schedule}, {211, 233}
        )
        self.assertEqual(
            {
                task.coefficient_profile
                for task in coefficient
            },
            set(runner.COEFFICIENT_PROFILES),
        )
        self.assertEqual({task.ranks for task in coefficient}, {4})
        self.assertEqual(
            {task.controller_horizons for task in coefficient}, {(4,)}
        )
        self.assertTrue(
            all(
                task.depth == 18
                for task in self.schedule
                if task.workload == "hadamard-prefix"
            )
        )
        self.assertTrue(
            all(
                task.depth == 64
                for task in self.schedule
                if task.workload != "hadamard-prefix"
            )
        )
        self.assertTrue(
            all(
                task.generator_gate_count == 185
                for task in block
                if task.workload == "qft-seeded"
            )
        )
        self.assertEqual(
            self.config["excluded_random_reason"],
            "measured_probe_827.75s_without_completion",
        )

    def test_config_tampering_is_rejected_fail_closed(self) -> None:
        cases = []
        random_reason = copy.deepcopy(self.config)
        random_reason["excluded_random_reason"] = "changed"
        cases.append(random_reason)
        block_bits = copy.deepcopy(self.config)
        block_bits["block_sensitivity"]["block_bits"] = [8]
        cases.append(block_bits)
        residual_scope = copy.deepcopy(self.config)
        residual_scope["interpretation_contract"][
            "ownership_residual_scope"
        ] = "ownership-only"
        cases.append(residual_scope)
        primary_hash = copy.deepcopy(self.config)
        primary_hash["primary_anchor"]["summary_sha256"] = "0" * 64
        cases.append(primary_hash)
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(runner.RobustnessError):
                    runner.validate_config(value)

    def test_coefficient_profiles_are_exactly_reflected_in_cli(self) -> None:
        profiles = runner.coefficient_profiles(self.config)
        communication = profiles["communication-heavy"]
        self.assertEqual(communication["fallback_routed_byte_weight"], 4)
        self.assertEqual(communication["fallback_message_weight"], 4)
        self.assertEqual(
            communication["fallback_migration_byte_weight"], 4
        )
        self.assertEqual(communication["fallback_metadata_byte_weight"], 1)

        task = next(
            task
            for task in self.schedule
            if task.phase == "coefficient_sensitivity"
            and task.coefficient_profile == "communication-heavy"
        )
        command = runner.task_command(
            task,
            binary=Path("/tmp/orbitscale-run"),
            source_digest="source",
            build_digest="build",
            binary_digest="binary",
            config_digest="config",
            controller_version=runner.CONTROLLER_VERSION,
            policy_coefficients=communication,
        )
        options = dict(zip(command[1::2], command[2::2], strict=True))
        self.assertEqual(options["--fallback-routed-byte-weight"], "4")
        self.assertEqual(options["--fallback-message-weight"], "4")
        self.assertEqual(options["--fallback-migration-byte-weight"], "4")
        self.assertEqual(options["--fallback-metadata-byte-weight"], "1")
        self.assertEqual(options["--controller-horizons"], "4")
        self.assertEqual(
            options["--topologies"], "ring,two_group_hierarchical"
        )
        self.assertEqual(options["--timing-mode"], "measured")

    def test_semantic_validator_enforces_zero_violation_and_one_conversion(
        self,
    ) -> None:
        task = next(
            task
            for task in self.schedule
            if task.phase == "block_sensitivity"
            and task.workload == "hadamard-prefix"
        )
        rows = []
        for topology in task.topologies:
            for horizon in task.controller_horizons:
                rows.append(
                    {
                        "topology_digest": topology,
                        "controller_horizon": horizon,
                        "epoch_index": 18,
                        "policy": "sparse_to_dense_fallback",
                        "converted_to_dense": True,
                        "exactness_pass": True,
                        "support_mismatch_count": 0,
                        "policy_routed_bytes": 0,
                        "policy_migration_bytes": 0,
                        "policy_replica_bytes": 0,
                        "sparse_to_dense_conversion_bytes": 64,
                        "policy_message_count": 1,
                        **{
                            field: 0
                            for field in runner.ZERO_VIOLATION_FIELDS
                        },
                    }
                )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evidence.jsonl"
            path.write_bytes(
                b"".join(runner.canonical_bytes(row) for row in rows)
            )
            result = runner.validate_semantic_rows(path, task)
            self.assertEqual(result["conversion_count"], 4)
            self.assertEqual(result["role_mismatch_count"], 0)
            self.assertEqual(len(result["cell_metrics"]), 4)
            self.assertTrue(
                all(
                    cell["observed_conversion"]
                    for cell in result["cell_metrics"]
                )
            )

            violated = copy.deepcopy(rows)
            violated[0]["lost_updates"] = 1
            path.write_bytes(
                b"".join(
                    runner.canonical_bytes(row) for row in violated
                )
            )
            with self.assertRaisesRegex(
                runner.RobustnessError, "semantic violation gate"
            ):
                runner.validate_semantic_rows(path, task)

            duplicated = rows + [copy.deepcopy(rows[0])]
            path.write_bytes(
                b"".join(
                    runner.canonical_bytes(row) for row in duplicated
                )
            )
            with self.assertRaisesRegex(
                runner.RobustnessError, "converted more than once"
            ):
                runner.validate_semantic_rows(path, task)

    def test_failed_attempts_are_retained_outside_canonical_cells(
        self,
    ) -> None:
        task = self.schedule[0]

        def fail_capture(_command, **kwargs):
            kwargs["stdout"].write(b'{"partial":true}\n')
            kwargs["stderr"].write(b"intentional failure\n")
            return runner.campaign.ProcessResult(
                returncode=7,
                timed_out=False,
                elapsed_ns=19,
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
                "policy_coefficients": runner.coefficient_profiles(
                    self.config
                )["default"],
                "controller_version": runner.CONTROLLER_VERSION,
            }
            with mock.patch.object(
                runner.campaign,
                "run_captured",
                side_effect=fail_capture,
            ):
                with self.assertRaises(runner.RobustnessError):
                    runner.run_task(
                        output, task, resume=False, **common
                    )
                with self.assertRaises(runner.RobustnessError):
                    runner.run_task(
                        output, task, resume=True, **common
                    )
            failure_root = output / "raw" / "failures" / task.task_id
            attempts = sorted(failure_root.glob("attempt-*"))
            self.assertEqual(
                [path.name for path in attempts],
                ["attempt-0001", "attempt-0002"],
            )
            self.assertFalse(
                (output / "raw" / "cells" / task.task_id).exists()
            )
            for attempt in attempts:
                metadata = runner.load_json(attempt / "task.json")
                self.assertEqual(metadata["status"], "failed")
                self.assertEqual(metadata["returncode"], 7)
                self.assertTrue(
                    (attempt / "stdout.failed.jsonl").is_file()
                )
                self.assertTrue((attempt / "stderr.txt").is_file())

    def test_primary_evidence_end_to_end_is_hash_verified_and_emitted(
        self,
    ) -> None:
        self.assertTrue(PRIMARY_RAW_ROOT.is_dir())
        self.assertTrue(PRIMARY_PROCESSED_ROOT.is_dir())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "processed"
            tex_output = root / "orbitscale-robustness.tex"
            summary = summarizer.summarize(
                config_path=CONFIG_PATH,
                raw_root=PRIMARY_RAW_ROOT,
                processed_root=PRIMARY_PROCESSED_ROOT,
                robustness_root=None,
                output_dir=output,
                tex_output=tex_output,
                replace=False,
            )
            horizon = summary["primary_horizon"]
            self.assertEqual(horizon["status"], "PASS")
            self.assertEqual(horizon["cell_count"], 630)
            self.assertEqual(horizon["role_mismatch_count"], 0)
            self.assertTrue(horizon["conversion_epoch_invariant"])
            self.assertEqual(
                [
                    (
                        row["controller_horizon"],
                        row["cell_count"],
                        row["conversion_count"],
                    )
                    for row in horizon["by_horizon"]
                ],
                [(1, 210, 120), (4, 210, 120), (8, 210, 120)],
            )
            self.assertEqual(
                horizon["random_anchor"]["status"],
                "EXISTING_PRIMARY_B8_ONLY",
            )
            self.assertEqual(
                horizon["random_anchor"]["cell_count"], 90
            )

            ownership = summary["ownership_scaling"]
            self.assertEqual(ownership["status"], "PASS")
            self.assertEqual(
                ownership["active_block_values"],
                [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
            )
            self.assertEqual(
                [row["sample_count"] for row in ownership["rows"]],
                [90, 90, 90, 90, 810, 90, 90, 90, 90, 90],
            )
            self.assertEqual(
                ownership["residual_scope"],
                runner.EXPECTED_RESIDUAL_SCOPE,
            )
            self.assertEqual(
                ownership["network_time_scope"], "not_measured"
            )
            self.assertEqual(summary["targeted"]["status"], "NOT_RUN")
            self.assertEqual(
                summary["excluded_random_reason"],
                "measured_probe_827.75s_without_completion",
            )

            for path in (
                output / "summary.json",
                output / "robustness.csv",
                output / "manifest.json",
                tex_output,
            ):
                self.assertTrue(path.is_file(), str(path))
            manifest = runner.load_json(output / "manifest.json")
            unsigned = dict(manifest)
            digest = unsigned.pop("manifest_digest")
            self.assertEqual(digest, runner.canonical_digest(unsigned))
            for artifact in manifest["artifacts"]:
                path = Path(artifact["path"])
                self.assertEqual(
                    artifact["sha256"], runner.sha256_file(path)
                )
                self.assertEqual(
                    artifact["bytes"], path.stat().st_size
                )

            with (output / "robustness.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            self.assertEqual(
                sum(
                    row["record_type"] == "ownership_scaling"
                    for row in rows
                ),
                10,
            )
            tex = tex_output.read_text(encoding="utf-8")
            self.assertIn(
                r"\providecommand{\OrbitScaleRobustnessHorizonCells}{630}",
                tex,
            )
            self.assertIn(
                "general runtime bookkeeping; not ownership-only", tex
            )
            self.assertIn(
                "measured_probe_827.75s_without_completion", tex
            )


if __name__ == "__main__":
    unittest.main()
