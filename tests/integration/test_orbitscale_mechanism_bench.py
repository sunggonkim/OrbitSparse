#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


SCHEMA_NAME = "sparseq.orbitscale.mechanism_bench.v1"
POLICIES = {
    "dense_static_range_partition",
    "static_sparse_owner",
    "full_replica_sparse",
    "topology_blind_active_routing",
    "certified_orbit_ownership",
    "sparse_to_dense_fallback",
}

COMMON_FIELDS = {
    "schema_name",
    "schema_version",
    "record_type",
    "sample_index",
    "warmup_repetitions",
    "measured_repetitions",
    "workload",
    "num_qubits",
    "requested_depth",
    "circuit_gate_count",
    "seed",
    "precision",
    "block_bits",
    "virtual_rank_count",
    "controller_horizon",
    "adaptive_controller_profile",
    "fallback_required",
    "state_amplitudes",
    "logical_block_count",
    "native_block_bytes",
    "circuit_digest",
    "config_digest",
    "run_digest",
    "git_revision",
    "core_build_fingerprint",
    "benchmark_build_fingerprint",
    "clock",
    "timing_scope",
    "network_timing_scope",
    "traffic_scope",
    "power_profile",
}

EXACTNESS_FIELDS = {
    "exactness_pass",
    "relative_l2",
    "maximum_absolute_error",
    "squared_fidelity",
    "support_mismatch_count",
}

VIRTUAL_FIELDS = {
    "epoch_index",
    "input_generation",
    "output_generation",
    "gate_name",
    "gate_semantic_digest",
    "semantic_class",
    "input_active_blocks",
    "output_active_blocks",
    "complete_orbit_count",
    "routed_state_bytes",
    "message_count",
    "epoch_wall_time_ns",
    "exact_orbit_kernel_sum_ns",
    "residual_local_ownership_directory_protocol_time_ns",
    "committed_directory_snapshot_time_ns",
    "committed_directory_entry_count",
    "committed_view_validation_time_ns",
    "residual_definition",
    "timing_decomposition_pass",
    "committed_view_valid",
    "fault_detection_count",
    "semantic_violation_count",
    "final_state_checksum",
}

POLICY_FIELDS = {
    "policy",
    "replay_wall_time_ns",
    "replay_epoch_count",
    "routed_bytes",
    "messages",
    "migration_bytes",
    "replica_bytes",
    "metadata_bytes",
    "sparse_to_dense_conversion_bytes",
    "total_charged_bytes",
    "semantic_trace_digest",
    "policy_digest",
    "replay_digest",
    "result_checksum",
    "semantic_violation_count",
}

ADAPTIVE_FIELDS = {
    "attempt_index",
    "gate_index",
    "gate_name",
    "gate_semantic_digest",
    "controller_model_digest",
    "decision_digest",
    "representation_before",
    "representation_after",
    "choice",
    "reason",
    "active_blocks",
    "logical_blocks",
    "support_density_numerator",
    "support_density_denominator",
    "live_orbits",
    "complete_orbit_members",
    "block_members_per_orbit",
    "cross_owner_members",
    "cross_owner_ratio_numerator",
    "cross_owner_ratio_denominator",
    "predicted_sparse_gate_cost",
    "predicted_dense_gate_cost",
    "predicted_conversion_cost",
    "predicted_dense_total_cost",
    "predicted_densification_savings",
    "gate_wall_time_ns",
    "controller_time_ns",
    "conversion_time_ns",
    "residual_gate_execution_time_ns",
    "timing_decomposition_pass",
    "fallback_gate",
    "conversion_attempted",
    "conversion_succeeded",
    "conversion_failure",
    "frozen_sparse_generation",
    "frozen_sparse_semantic_digest",
    "conversion_bytes",
    "sparse_resident_bytes",
    "dense_resident_bytes",
    "conversion_staging_bytes",
    "simultaneous_sparse_dense_resident_bytes",
    "conversion_process_peak_bytes",
    "workload_successful_conversions",
    "workload_final_representation_dense",
    "violation_scope",
    "semantic_violation_count",
    "final_state_checksum",
}


def discover_binary() -> Path | None:
    configured = os.environ.get("ORBITSCALE_MECHANISM_BENCH_BINARY")
    if configured:
        return Path(configured)
    if len(sys.argv) == 2:
        candidate = Path(sys.argv[1])
        if candidate.is_file():
            del sys.argv[1]
            return candidate
    return None


class OrbitScaleMechanismBenchTest(unittest.TestCase):
    binary: Path

    @classmethod
    def setUpClass(cls) -> None:
        discovered = discover_binary()
        if discovered is None:
            raise unittest.SkipTest(
                "set ORBITSCALE_MECHANISM_BENCH_BINARY"
            )
        resolved = discovered.resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise AssertionError(
                f"mechanism benchmark is not executable: {resolved}"
            )
        cls.binary = resolved

    def run_bench(
        self, *arguments: str, timeout: int = 120
    ) -> subprocess.CompletedProcess[str]:
        environment = os.environ.copy()
        environment.update(
            {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
                "SPARSEQ_POWER_PROFILE": "TEST_MAXN",
            }
        )
        return subprocess.run(
            [str(self.binary), *arguments],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=environment,
        )

    @staticmethod
    def base_arguments(
        *,
        precision: str = "fp64",
        ranks: int = 4,
        qubits: int = 6,
        depth: int = 6,
        block_bits: int = 2,
        adaptive_controller: str = "default",
    ) -> list[str]:
        return [
            "--workload",
            "hadamard-rich",
            "--qubits",
            str(qubits),
            "--depth",
            str(depth),
            "--seed",
            "41",
            "--precision",
            precision,
            "--block-bits",
            str(block_bits),
            "--ranks",
            str(ranks),
            "--controller-horizon",
            "2",
            "--warmups",
            "5",
            "--repetitions",
            "10",
            "--adaptive-controller",
            adaptive_controller,
        ]

    def parse_successful_run(
        self, arguments: list[str], *, expected_gate_count: int
    ) -> list[dict[str, object]]:
        result = self.run_bench(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("orbitscale_mechanism_bench: PASS", result.stderr)
        self.assertIn("network_time=not_measured", result.stderr)
        rows = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line
        ]
        self.assertEqual(
            len(rows), 10 * (2 * expected_gate_count + 6)
        )
        for row in rows:
            self.assertEqual(row["schema_name"], SCHEMA_NAME)
            self.assertEqual(row["schema_version"], 1)
            self.assertEqual(row["warmup_repetitions"], 5)
            self.assertEqual(row["measured_repetitions"], 10)
            self.assertEqual(row["circuit_gate_count"], expected_gate_count)
            self.assertEqual(row["clock"], "std::chrono::steady_clock")
            self.assertEqual(row["timing_scope"], "local_cpu_only")
            self.assertEqual(row["network_timing_scope"], "not_measured")
            self.assertEqual(
                row["traffic_scope"],
                "virtual_semantic_state_bytes_and_messages",
            )
            self.assertEqual(row["power_profile"], "TEST_MAXN")
            self.assertTrue(row["exactness_pass"])
            self.assertEqual(row["support_mismatch_count"], 0)
            self.assertEqual(row["semantic_violation_count"], 0)
            self.assertGreaterEqual(row["squared_fidelity"], 1.0 - 4.0e-4)

            expected = COMMON_FIELDS | EXACTNESS_FIELDS
            if row["record_type"] == "virtual_rank_epoch":
                expected |= VIRTUAL_FIELDS
            elif row["record_type"] == "policy_controller_replay":
                expected |= POLICY_FIELDS
            elif row["record_type"] == "adaptive_lifecycle":
                expected |= ADAPTIVE_FIELDS
            else:
                self.fail(f"unknown record type: {row['record_type']}")
            self.assertEqual(set(row), expected)

        self.assertEqual(len({row["config_digest"] for row in rows}), 1)
        self.assertEqual(len({row["run_digest"] for row in rows}), 1)
        self.assertEqual(len({row["circuit_digest"] for row in rows}), 1)
        return rows

    def test_schema_timing_exactness_and_one_way_fallback(self) -> None:
        rows = self.parse_successful_run(
            self.base_arguments(), expected_gate_count=6
        )
        virtual = [
            row for row in rows
            if row["record_type"] == "virtual_rank_epoch"
        ]
        policy = [
            row for row in rows
            if row["record_type"] == "policy_controller_replay"
        ]
        adaptive = [
            row for row in rows
            if row["record_type"] == "adaptive_lifecycle"
        ]
        self.assertEqual(len(virtual), 60)
        self.assertEqual(len(policy), 60)
        self.assertEqual(len(adaptive), 60)

        for sample in range(10):
            epochs = [
                row for row in virtual
                if row["sample_index"] == sample
            ]
            self.assertEqual(
                {row["epoch_index"] for row in epochs}, set(range(6))
            )
            for row in epochs:
                self.assertTrue(row["committed_view_valid"])
                self.assertTrue(row["timing_decomposition_pass"])
                self.assertEqual(row["fault_detection_count"], 0)
                self.assertEqual(
                    row["epoch_wall_time_ns"],
                    row["exact_orbit_kernel_sum_ns"]
                    + row[
                        "residual_local_ownership_directory_protocol_time_ns"
                    ],
                )
                self.assertEqual(
                    row["committed_directory_entry_count"],
                    row["output_active_blocks"],
                )
                self.assertGreaterEqual(
                    row["committed_directory_snapshot_time_ns"], 0
                )
                self.assertGreaterEqual(
                    row["committed_view_validation_time_ns"], 0
                )

            replays = [
                row for row in policy
                if row["sample_index"] == sample
            ]
            self.assertEqual({row["policy"] for row in replays}, POLICIES)
            for row in replays:
                self.assertEqual(row["replay_epoch_count"], 6)
                self.assertTrue(
                    row["semantic_trace_digest"].startswith(
                        "fnv1a64-orbit-semantic-trace-v1:"
                    )
                )
                self.assertTrue(
                    row["replay_digest"].startswith(
                        "fnv1a64-orbit-policy-replay-v2:"
                    )
                )
                self.assertTrue(
                    row["result_checksum"].startswith(
                        "fnv1a64-orbitscale-policy-result-v1:"
                    )
                )

            lifecycle = sorted(
                (
                    row for row in adaptive
                    if row["sample_index"] == sample
                ),
                key=lambda row: row["gate_index"],
            )
            self.assertEqual(
                [row["gate_index"] for row in lifecycle], list(range(6))
            )
            conversions = [
                row for row in lifecycle if row["conversion_succeeded"]
            ]
            self.assertEqual(len(conversions), 1)
            conversion = conversions[0]
            self.assertTrue(conversion["fallback_gate"])
            self.assertTrue(conversion["conversion_attempted"])
            self.assertEqual(conversion["conversion_failure"], "none")
            self.assertEqual(conversion["choice"], "densify")
            self.assertEqual(
                conversion["representation_before"], "certified_sparse"
            )
            self.assertEqual(conversion["representation_after"], "dense")
            self.assertTrue(conversion["frozen_sparse_semantic_digest"])
            self.assertEqual(
                conversion["conversion_bytes"],
                conversion["sparse_resident_bytes"]
                + conversion["dense_resident_bytes"],
            )
            self.assertEqual(
                conversion["simultaneous_sparse_dense_resident_bytes"],
                conversion["sparse_resident_bytes"]
                + conversion["dense_resident_bytes"],
            )
            self.assertEqual(
                conversion["conversion_process_peak_bytes"],
                conversion["simultaneous_sparse_dense_resident_bytes"]
                + conversion["conversion_staging_bytes"],
            )
            conversion_gate = conversion["gate_index"]
            for row in lifecycle:
                self.assertTrue(row["timing_decomposition_pass"])
                self.assertEqual(
                    row["gate_wall_time_ns"],
                    row["controller_time_ns"]
                    + row["conversion_time_ns"]
                    + row["residual_gate_execution_time_ns"],
                )
                self.assertEqual(row["workload_successful_conversions"], 1)
                self.assertTrue(row["workload_final_representation_dense"])
                if row["gate_index"] > conversion_gate:
                    self.assertEqual(row["choice"], "stay_dense")
                    self.assertEqual(
                        row["representation_before"], "dense"
                    )
                    self.assertEqual(
                        row["representation_after"], "dense"
                    )
                    self.assertFalse(row["conversion_attempted"])

        for policy_name in POLICIES:
            matching = [
                row for row in policy if row["policy"] == policy_name
            ]
            self.assertEqual(
                len({row["replay_digest"] for row in matching}), 1
            )
            self.assertEqual(
                len({row["result_checksum"] for row in matching}), 1
            )

    def test_primary_geometry_all_qubit_hadamards_trigger_fallback(
        self,
    ) -> None:
        rows = self.parse_successful_run(
            self.base_arguments(
                ranks=2,
                qubits=18,
                depth=18,
                block_bits=8,
                adaptive_controller="default",
            ),
            expected_gate_count=18,
        )
        self.assertEqual({row["num_qubits"] for row in rows}, {18})
        self.assertEqual({row["requested_depth"] for row in rows}, {18})
        self.assertEqual({row["logical_block_count"] for row in rows}, {1024})
        adaptive = [
            row for row in rows
            if row["record_type"] == "adaptive_lifecycle"
        ]
        self.assertEqual(len(adaptive), 180)

        for sample in range(10):
            lifecycle = sorted(
                (
                    row for row in adaptive
                    if row["sample_index"] == sample
                ),
                key=lambda row: row["gate_index"],
            )
            self.assertEqual(
                [row["gate_index"] for row in lifecycle], list(range(18))
            )
            conversions = [
                row for row in lifecycle if row["conversion_succeeded"]
            ]
            self.assertEqual(len(conversions), 1)
            conversion = conversions[0]
            conversion_gate = int(conversion["gate_index"])
            self.assertLess(conversion_gate, len(lifecycle) - 1)
            self.assertEqual(conversion["active_blocks"], 512)
            self.assertEqual(conversion["logical_blocks"], 1024)
            self.assertEqual(conversion["choice"], "densify")
            self.assertEqual(
                conversion["reason"], "densification_cost_lower"
            )
            self.assertTrue(conversion["fallback_gate"])
            self.assertTrue(conversion["conversion_attempted"])
            self.assertEqual(conversion["conversion_failure"], "none")
            self.assertEqual(
                conversion["representation_before"], "certified_sparse"
            )
            self.assertEqual(conversion["representation_after"], "dense")
            self.assertGreater(
                conversion["predicted_sparse_gate_cost"],
                conversion["predicted_dense_total_cost"],
            )
            self.assertTrue(conversion["workload_final_representation_dense"])
            self.assertEqual(conversion["workload_successful_conversions"], 1)

            for row in lifecycle[:conversion_gate]:
                self.assertEqual(row["choice"], "stay_sparse")
                self.assertEqual(
                    row["representation_before"], "certified_sparse"
                )
                self.assertEqual(
                    row["representation_after"], "certified_sparse"
                )
                self.assertFalse(row["conversion_attempted"])

            for row in lifecycle[conversion_gate + 1 :]:
                self.assertEqual(row["choice"], "stay_dense")
                self.assertEqual(row["reason"], "one_way_dense_commit")
                self.assertEqual(row["representation_before"], "dense")
                self.assertEqual(row["representation_after"], "dense")
                self.assertFalse(row["conversion_attempted"])

    def test_fp32_rank2_and_fp64_rank8(self) -> None:
        fp32_rows = self.parse_successful_run(
            self.base_arguments(
                precision="fp32",
                ranks=2,
                qubits=4,
                depth=2,
                block_bits=2,
                adaptive_controller="force-immediate-fallback",
            ),
            expected_gate_count=2,
        )
        self.assertEqual({row["precision"] for row in fp32_rows}, {"fp32"})
        self.assertEqual(
            {row["virtual_rank_count"] for row in fp32_rows}, {2}
        )

        rank8_rows = self.parse_successful_run(
            self.base_arguments(
                precision="fp64",
                ranks=8,
                qubits=4,
                depth=2,
                block_bits=2,
                adaptive_controller="force-immediate-fallback",
            ),
            expected_gate_count=2,
        )
        self.assertEqual(
            {row["virtual_rank_count"] for row in rank8_rows}, {8}
        )

    def test_schema_description_and_minimum_repetitions(self) -> None:
        schema_result = self.run_bench("--describe-schema")
        self.assertEqual(schema_result.returncode, 0, schema_result.stderr)
        schema = json.loads(schema_result.stdout)
        self.assertEqual(schema["schema_name"], SCHEMA_NAME)
        self.assertEqual(schema["schema_version"], 1)
        self.assertEqual(schema["minimum_warmups"], 5)
        self.assertEqual(schema["minimum_measured_repetitions"], 10)
        self.assertEqual(schema["network_timing_scope"], "not_measured")

        rejected = self.run_bench(
            *self.base_arguments(),
            "--repetitions",
            "9",
        )
        # Duplicate options are rejected before any benchmark work begins.
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("duplicate option: repetitions", rejected.stderr)

        too_few = self.run_bench(
            "--workload",
            "hadamard-rich",
            "--qubits",
            "4",
            "--depth",
            "2",
            "--block-bits",
            "2",
            "--ranks",
            "2",
            "--warmups",
            "5",
            "--repetitions",
            "9",
        )
        self.assertEqual(too_few.returncode, 2)
        self.assertIn("--repetitions must be in [10, 10000]", too_few.stderr)


if __name__ == "__main__":
    unittest.main()
