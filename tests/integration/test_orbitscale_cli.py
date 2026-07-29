#!/usr/bin/env python3

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ENVIRONMENT_KEYS = (
    "ORBITSCALE_RUN_BINARY",
    "SPARSEQ_ORBITSCALE_RUN_BINARY",
)

EXPECTED_POLICIES = {
    "dense_static_range_partition",
    "static_sparse_owner",
    "full_replica_sparse",
    "topology_blind_active_routing",
    "certified_orbit_ownership",
    "sparse_to_dense_fallback",
}

VIOLATION_FIELDS = (
    "false_zero_violations",
    "duplicate_kernel_invocations",
    "double_execution_violations",
    "accepted_stale_messages",
    "accepted_wrong_version_messages",
    "lost_updates",
    "authoritative_owner_conflicts",
    "present_without_owner",
    "unfenced_stale_writes",
    "partial_epoch_publications",
    "support_directory_digest_mismatches",
    "absent_payload_objects",
    "absent_directory_entries",
)


def discover_binary() -> Path | None:
    for key in ENVIRONMENT_KEYS:
        value = os.environ.get(key)
        if value:
            return Path(value)
    # This also permits a simple direct invocation:
    #   python test_orbitscale_cli.py /path/to/orbitscale-run
    if len(sys.argv) == 2:
        candidate = Path(sys.argv[1])
        if candidate.is_file():
            del sys.argv[1]
            return candidate
    return None


class OrbitScaleCliIntegrationTest(unittest.TestCase):
    binary: Path

    @classmethod
    def setUpClass(cls) -> None:
        discovered = discover_binary()
        if discovered is None:
            raise unittest.SkipTest(
                "set ORBITSCALE_RUN_BINARY to test the evidence CLI"
            )
        resolved = discovered.resolve()
        if not resolved.is_file():
            raise AssertionError(f"CLI binary does not exist: {resolved}")
        if not os.access(resolved, os.X_OK):
            raise AssertionError(f"CLI binary is not executable: {resolved}")
        cls.binary = resolved

    def run_cli(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.update(
            {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
            }
        )
        return subprocess.run(
            [str(self.binary), *arguments],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            env=environment,
        )

    @staticmethod
    def base_arguments(output_format: str = "jsonl") -> list[str]:
        return [
            "--workload",
            "phase-heavy",
            "--qubits",
            "4",
            "--depth",
            "2",
            "--active-qubits",
            "2",
            "--epochs",
            "1",
            "--seed",
            "41",
            "--precision",
            "fp64",
            "--block-bits",
            "2",
            "--ranks",
            "2",
            "--controller-horizon",
            "2",
            "--topology-digest",
            "ring:test-ring-v1",
            "--uniform-remote-distance-cost",
            "2",
            "--ring-hop-distance-cost",
            "3",
            "--hierarchy-intra-group-distance-cost",
            "5",
            "--hierarchy-inter-group-distance-cost",
            "11",
            "--fallback-density-guard-enabled",
            "on",
            "--fallback-density-numerator",
            "1",
            "--fallback-density-denominator",
            "4",
            "--fallback-routed-byte-weight",
            "2",
            "--fallback-message-weight",
            "3",
            "--fallback-migration-byte-weight",
            "100",
            "--fallback-rank-imbalance-weight",
            "5",
            "--fallback-metadata-byte-weight",
            "1",
            "--fallback-conversion-byte-weight",
            "1",
            "--fallback-minimum-savings",
            "7",
            "--metadata-bytes-per-block",
            "32",
            "--metadata-bytes-per-orbit",
            "16",
            "--controller-base-time-ns",
            "7",
            "--controller-time-per-orbit-ns",
            "11",
            "--controller-time-per-lookahead-orbit-ns",
            "13",
            "--run-id",
            "run:test-cli-v1",
            "--source-digest",
            "source:test",
            "--build-digest",
            "build:test",
            "--binary-digest",
            "binary:test",
            "--config-digest",
            "config:test",
            "--coefficient-digest",
            "coefficients:test",
            "--controller-version",
            "controller:test-v1",
            "--timing-mode",
            "zero",
            "--output-format",
            output_format,
        ]

    def test_help_and_schema_description(self) -> None:
        help_result = self.run_cli("--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--controller-horizons", help_result.stdout)
        self.assertIn("--topologies", help_result.stdout)
        self.assertIn("--timing-mode measured|zero", help_result.stdout)
        self.assertIn(
            "never reports physical network time", help_result.stdout
        )

        schema_result = self.run_cli("--describe-schema")
        self.assertEqual(schema_result.returncode, 0, schema_result.stderr)
        schema = json.loads(schema_result.stdout)
        self.assertEqual(
            schema["schema_name"], "sparseq.orbitscale.policy_epoch.v2"
        )
        self.assertEqual(schema["schema_version"], 2)
        self.assertEqual(schema["rows_per_epoch"], 6)
        self.assertTrue(schema["policy_coefficients_explicit_in_every_row"])
        self.assertEqual(
            schema["fallback_controller"],
            "density_guard_then_current_representation_footprint_then_"
            "symmetric_horizon_integer_cost",
        )
        self.assertEqual(
            schema["supported_topologies"],
            [
                "uniform",
                "ring",
                "ring:LABEL",
                "two_group",
                "two_group_hierarchical",
            ],
        )
        self.assertEqual(schema["network_timing_scope"], "not_measured")
        self.assertEqual(
            schema["traffic_scope"],
            "emulated_semantic_state_bytes_and_messages",
        )

    def test_deterministic_jsonl_and_all_six_policies(self) -> None:
        arguments = self.base_arguments()
        first = self.run_cli(*arguments)
        second = self.run_cli(*arguments)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        self.assertIn("network_time=not_measured", first.stderr)

        rows = [
            json.loads(line)
            for line in first.stdout.splitlines()
            if line
        ]
        # phase-heavy contains active_qubits preparation gates and depth
        # diagonal gates: four semantic epochs, six replay rows per epoch.
        self.assertEqual(len(rows), 6 * (2 + 2))
        self.assertEqual({row["policy"] for row in rows}, EXPECTED_POLICIES)
        self.assertEqual(
            {row["epoch_index"] for row in rows}, {0, 1, 2, 3}
        )
        for epoch in range(4):
            epoch_rows = [
                row for row in rows if row["epoch_index"] == epoch
            ]
            self.assertEqual(len(epoch_rows), 6)
            self.assertEqual(
                {row["policy"] for row in epoch_rows}, EXPECTED_POLICIES
            )

        for row in rows:
            self.assertEqual(row["schema_version"], 2)
            self.assertEqual(
                row["schema_name"],
                "sparseq.orbitscale.policy_epoch.v2",
            )
            self.assertEqual(row["timing_scope"], "excluded_deterministic_zero")
            self.assertEqual(row["local_kernel_time_ns"], 0)
            self.assertTrue(row["exactness_pass"])
            self.assertEqual(row["support_mismatch_count"], 0)
            self.assertLessEqual(row["relative_l2"], 2.0e-12)
            self.assertLessEqual(row["max_absolute_error"], 2.0e-12)
            self.assertGreaterEqual(row["squared_fidelity"], 1.0 - 2.0e-11)
            self.assertEqual(row["virtual_rank_count"], 2)
            self.assertEqual(row["topology_digest"], "ring:test-ring-v1")
            self.assertEqual(row["topology_kind"], "ring")
            self.assertEqual(row["uniform_remote_distance_cost"], 2)
            self.assertEqual(row["ring_hop_distance_cost"], 3)
            self.assertEqual(
                row["hierarchy_intra_group_distance_cost"], 5
            )
            self.assertEqual(
                row["hierarchy_inter_group_distance_cost"], 11
            )
            self.assertTrue(row["fallback_density_guard_enabled"])
            self.assertEqual(row["fallback_density_numerator"], 1)
            self.assertEqual(row["fallback_density_denominator"], 4)
            self.assertEqual(row["fallback_routed_byte_weight"], 2)
            self.assertEqual(row["fallback_message_weight"], 3)
            self.assertEqual(
                row["fallback_migration_byte_weight"], 100
            )
            self.assertEqual(
                row["fallback_rank_imbalance_weight"], 5
            )
            self.assertEqual(row["fallback_metadata_byte_weight"], 1)
            self.assertEqual(
                row["fallback_conversion_byte_weight"], 1
            )
            self.assertEqual(row["fallback_minimum_savings"], 7)
            self.assertEqual(row["metadata_bytes_per_block"], 32)
            self.assertEqual(row["metadata_bytes_per_orbit"], 16)
            self.assertEqual(row["controller_base_time_ns"], 7)
            self.assertEqual(row["controller_time_per_orbit_ns"], 11)
            self.assertEqual(
                row["controller_time_per_lookahead_orbit_ns"], 13
            )
            self.assertEqual(
                row["selected_topology_distance_cost"],
                sum(row["orbit_owner_topology_costs"]),
            )
            if row["orbit_owner_topology_costs"]:
                self.assertEqual(
                    len(row["orbit_owner_topology_costs"]),
                    len(row["orbit_owner_ranks"]),
                )
            predicted_components = (
                ("routed_bytes", "routed_cost",
                 "fallback_routed_byte_weight"),
                ("messages", "message_cost",
                 "fallback_message_weight"),
                ("migration_bytes", "migration_cost",
                 "fallback_migration_byte_weight"),
                ("rank_imbalance_units", "rank_imbalance_cost",
                 "fallback_rank_imbalance_weight"),
                ("metadata_bytes", "metadata_cost",
                 "fallback_metadata_byte_weight"),
                ("conversion_bytes", "conversion_cost",
                 "fallback_conversion_byte_weight"),
            )
            for prefix in (
                "predicted_sparse_current_cost",
                "predicted_dense_suffix_cost",
            ):
                weighted_total = 0
                for raw, weighted, weight in predicted_components:
                    expected = row[f"{prefix}_{raw}"] * row[weight]
                    self.assertEqual(row[f"{prefix}_{weighted}"], expected)
                    weighted_total += expected
                self.assertEqual(
                    row[f"{prefix}_total_cost"], weighted_total
                )
            if row["policy"] == "sparse_to_dense_fallback":
                self.assertEqual(
                    row["controller_reason"], row["fallback_reason"]
                )
                if row["dense_before"]:
                    self.assertEqual(
                        row["fallback_dense_epochs_considered"], 0
                    )
                    self.assertEqual(
                        row["fallback_sparse_representation_bytes"], 0
                    )
                    self.assertEqual(
                        row["fallback_dense_representation_bytes"], 0
                    )
                else:
                    self.assertGreater(
                        row["fallback_dense_epochs_considered"], 0
                    )
                    self.assertEqual(
                        len(row["fallback_sparse_candidate_owner_ranks"]),
                        len(row["orbit_owner_ranks"]),
                    )
                    block_bytes = (
                        (1 << row["block_bits"])
                        * (16 if row["precision"] == "fp64" else 8)
                    )
                    self.assertEqual(
                        row["fallback_sparse_representation_bytes"],
                        row["input_active_blocks"] * block_bytes
                        + row["input_active_blocks"]
                        * row["metadata_bytes_per_block"]
                        + row["complete_orbit_count"]
                        * row["metadata_bytes_per_orbit"],
                    )
                    self.assertEqual(
                        row["fallback_dense_representation_bytes"],
                        row["logical_block_count"] * block_bytes,
                    )
                    self.assertEqual(
                        row["predicted_fallback_savings"],
                        max(
                            row[
                                "predicted_sparse_current_cost_total_cost"
                            ]
                            - row[
                                "predicted_dense_suffix_cost_total_cost"
                            ],
                            0,
                        ),
                    )
            else:
                self.assertEqual(row["fallback_reason"], "not_applicable")
                self.assertFalse(row["fallback_density_guard_passed"])
                self.assertEqual(
                    row["fallback_sparse_representation_bytes"], 0
                )
                self.assertEqual(
                    row["fallback_dense_representation_bytes"], 0
                )
                self.assertEqual(
                    row["fallback_sparse_candidate_owner_ranks"], []
                )
                self.assertEqual(
                    row["fallback_dense_epochs_considered"], 0
                )
            self.assertNotIn("network_time_ns", row)
            for field in VIOLATION_FIELDS:
                self.assertEqual(row[field], 0, field)

    def test_csv_has_one_fixed_width_header(self) -> None:
        result = self.run_cli(*self.base_arguments("csv"))
        self.assertEqual(result.returncode, 0, result.stderr)
        records = list(csv.reader(io.StringIO(result.stdout, newline="")))
        self.assertEqual(len(records), 1 + 6 * (2 + 2))
        self.assertGreater(len(records[0]), 100)
        width = len(records[0])
        self.assertEqual(len(set(records[0])), width)
        self.assertIn("timing_scope", records[0])
        self.assertIn("policy", records[0])
        self.assertIn("topology_kind", records[0])
        self.assertIn("orbit_owner_topology_costs", records[0])
        self.assertIn("selected_topology_distance_cost", records[0])
        self.assertIn("fallback_density_guard_enabled", records[0])
        self.assertIn("fallback_reason", records[0])
        self.assertIn(
            "fallback_sparse_representation_bytes", records[0]
        )
        self.assertIn(
            "fallback_dense_representation_bytes", records[0]
        )
        self.assertIn(
            "fallback_sparse_candidate_owner_ranks", records[0]
        )
        self.assertIn(
            "predicted_sparse_current_cost_total_cost", records[0]
        )
        self.assertIn(
            "predicted_dense_suffix_cost_total_cost", records[0]
        )
        self.assertIn("predicted_fallback_savings", records[0])
        for record in records:
            self.assertEqual(len(record), width)

    def test_topology_horizon_matrix_reuses_one_output_contract(self) -> None:
        arguments = self.base_arguments()
        horizon_position = arguments.index("--controller-horizon")
        del arguments[horizon_position : horizon_position + 2]
        topology_position = arguments.index("--topology-digest")
        del arguments[topology_position : topology_position + 2]
        arguments.extend(
            [
                "--controller-horizons",
                "1,4",
                "--topologies",
                "uniform,ring,two_group,two_group_hierarchical",
            ]
        )
        result = self.run_cli(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(rows), 8 * 6 * (2 + 2))
        cells = {
            (row["topology_digest"], row["controller_horizon"])
            for row in rows
        }
        self.assertEqual(
            cells,
            {
                ("uniform", 1),
                ("uniform", 4),
                ("ring", 1),
                ("ring", 4),
                ("two_group", 1),
                ("two_group", 4),
                ("two_group_hierarchical", 1),
                ("two_group_hierarchical", 4),
            },
        )
        self.assertEqual({row["timing_scope"] for row in rows},
                         {"excluded_deterministic_zero"})
        self.assertEqual(len({row["run_id"] for row in rows}), 8)
        self.assertEqual(len({row["config_digest"] for row in rows}), 8)
        expected_kinds = {
            "uniform": "uniform",
            "ring": "ring",
            "two_group": "two_group_hierarchy",
            "two_group_hierarchical": "two_group_hierarchy",
        }
        for row in rows:
            self.assertEqual(
                row["topology_kind"],
                expected_kinds[row["topology_digest"]],
            )
        for cell in cells:
            cell_rows = [
                row
                for row in rows
                if (row["topology_digest"], row["controller_horizon"])
                == cell
            ]
            self.assertEqual(len(cell_rows), 6 * (2 + 2))

    def test_malformed_and_unsupported_options_fail(self) -> None:
        cases = (
            ("--ranks", "3"),
            ("--qubits", "not-a-number"),
            ("--precision", "fp16"),
            ("--output-format", "yaml"),
            ("--timing-mode", "network"),
            ("--workload", "not-a-workload"),
            ("--unknown-option", "1"),
            ("--controller-horizons", "1,,4"),
            ("--topologies", "ring,ring"),
            ("--topology-digest", "mesh"),
            ("--topology-digest", "ring:"),
            ("--topologies", "ring,dragonfly"),
            ("--fallback-density-guard-enabled", "maybe"),
            ("--fallback-density-denominator", "0"),
            ("--fallback-density-numerator", "3"),
            ("--fallback-message-weight", "-1"),
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("orbitscale-run: error:", result.stderr)

    def test_external_circuit_load_and_explicit_geometry_mismatch(self) -> None:
        circuit = {
            "schema_version": 1,
            "num_qubits": 4,
            "seed": 0,
            "gates": [
                {
                    "name": "external-h",
                    "targets": [0],
                    "controls": [],
                    "matrix": [
                        [2 ** -0.5, 0.0],
                        [2 ** -0.5, 0.0],
                        [2 ** -0.5, 0.0],
                        [-2 ** -0.5, 0.0],
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            circuit_path = Path(directory) / "circuit.json"
            circuit_path.write_text(
                json.dumps(circuit), encoding="utf-8"
            )
            arguments = [
                "--circuit",
                str(circuit_path),
                "--workload",
                "external:test-fixture",
                "--block-bits",
                "2",
                "--ranks",
                "2",
                "--timing-mode",
                "zero",
            ]
            result = self.run_cli(*arguments)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [
                json.loads(line)
                for line in result.stdout.splitlines()
                if line
            ]
            self.assertTrue(rows)
            self.assertEqual(
                {row["workload_name"] for row in rows},
                {"external:test-fixture"},
            )
            self.assertTrue(all(row["exactness_pass"] for row in rows))

            qubit_mismatch = self.run_cli(
                *arguments, "--qubits", "5"
            )
            self.assertNotEqual(qubit_mismatch.returncode, 0)
            self.assertIn(
                "--qubits=5 does not match --circuit num_qubits=4",
                qubit_mismatch.stderr,
            )

            depth_mismatch = self.run_cli(
                *arguments, "--depth", "2"
            )
            self.assertNotEqual(depth_mismatch.returncode, 0)
            self.assertIn(
                "--depth=2 does not match --circuit gate count=1",
                depth_mismatch.stderr,
            )


if __name__ == "__main__":
    unittest.main()
