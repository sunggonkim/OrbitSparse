#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


SCHEMA_NAME = "sparseq.orbitscale.mpi_transport_calibration.v1"


def discover_binary() -> Path | None:
    configured = os.environ.get("ORBITSCALE_MPI_TRANSPORT_BENCH_BINARY")
    if configured:
        return Path(configured)
    if len(sys.argv) >= 2:
        candidate = Path(sys.argv[1])
        if candidate.is_file():
            del sys.argv[1]
            return candidate
    return None


class OrbitScaleMpiTransportBenchTest(unittest.TestCase):
    binary: Path
    mpiexec: str
    numproc_flag: str

    @classmethod
    def setUpClass(cls) -> None:
        discovered = discover_binary()
        if discovered is None:
            raise unittest.SkipTest(
                "set ORBITSCALE_MPI_TRANSPORT_BENCH_BINARY"
            )
        cls.binary = discovered.resolve()
        if not cls.binary.is_file() or not os.access(cls.binary, os.X_OK):
            raise AssertionError(
                f"MPI transport benchmark is not executable: {cls.binary}"
            )
        cls.mpiexec = os.environ.get("SPARSEQ_MPIEXEC", "mpiexec")
        cls.numproc_flag = os.environ.get(
            "SPARSEQ_MPIEXEC_NUMPROC_FLAG", "-n"
        )

    def test_help_fixes_claim_boundary(self) -> None:
        result = subprocess.run(
            [str(self.binary), "--help"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exactly two MPI ranks", result.stdout)
        self.assertIn("not OrbitScale end-to-end execution", result.stdout)
        self.assertIn("not", result.stdout)
        self.assertIn("multi-node", result.stdout)

    def test_rejects_single_process_execution(self) -> None:
        result = subprocess.run(
            [
                str(self.binary),
                "--semantic-payload-bytes",
                "64",
                "--message-counts",
                "1",
                "--warmups",
                "0",
                "--repetitions",
                "1",
                "--transport-label",
                "invalid_single_process",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("exactly two MPI ranks are required", result.stderr)

    def test_two_process_jsonl_contract(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "LC_ALL": "C",
                "LANG": "C",
                "TZ": "UTC",
            }
        )
        command = [
            self.mpiexec,
            self.numproc_flag,
            "2",
            str(self.binary),
            "--semantic-payload-bytes",
            "64,1024",
            "--message-counts",
            "1,4",
            "--warmups",
            "1",
            "--repetitions",
            "3",
            "--transport-label",
            "ctest_same_host_default",
        ]
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=45,
            env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "scope=single_host_process_transport_calibration",
            result.stderr,
        )
        self.assertIn("not_orbitscale_end_to_end=true", result.stderr)
        self.assertIn("multi_node=false", result.stderr)

        rows = [
            json.loads(line)
            for line in result.stdout.splitlines()
            if line.startswith("{")
        ]
        self.assertEqual(len(rows), 2 * 2 * 3)
        cells: dict[tuple[int, int], list[dict[str, object]]] = {}
        for row in rows:
            self.assertEqual(row["schema_name"], SCHEMA_NAME)
            self.assertEqual(row["schema_version"], 1)
            self.assertEqual(row["record_type"], "sample")
            self.assertEqual(row["mode"], "host_buffer_ping_pong")
            self.assertEqual(
                row["scope"],
                "single_host_process_transport_calibration",
            )
            self.assertEqual(
                row["payload_scope"],
                "synthetic_trace_shaped_host_buffer",
            )
            self.assertEqual(row["rank_count"], 2)
            self.assertEqual(row["node_count"], 1)
            self.assertEqual(row["gpu_count"], 1)
            self.assertEqual(
                row["gpu_count_scope"],
                "declared_single_jetson_capability_not_used_by_benchmark",
            )
            self.assertTrue(row["host_buffer"])
            self.assertTrue(row["same_host_process_transport"])
            self.assertFalse(row["cuda_aware"])
            self.assertFalse(row["nccl"])
            self.assertFalse(row["nvlink"])
            self.assertFalse(row["multi_node"])
            self.assertFalse(row["orbitscale_end_to_end"])
            self.assertFalse(row["physical_ownership_data_plane"])
            self.assertTrue(row["process_transport_time_measured"])
            self.assertFalse(row["network_time_measured"])
            self.assertEqual(
                row["byte_accounting_scope"],
                (
                    "application_payload_and_64_byte_envelope_"
                    "not_mpi_wire_bytes"
                ),
            )
            self.assertEqual(
                row["transport_label"], "ctest_same_host_default"
            )
            self.assertEqual(
                row["transport_selection"], "external_mpirun_cli"
            )
            self.assertEqual(row["wire_header_bytes_per_message"], 64)
            self.assertEqual(row["warmup_repetitions"], 1)
            self.assertEqual(row["measured_repetitions"], 3)
            self.assertGreater(row["round_trip_ns"], 0)
            self.assertGreater(row["sample_one_way_equivalent_ns"], 0)
            self.assertEqual(
                row["timed_region"],
                "mpi_nonblocking_post_wait_round_trip_only",
            )
            self.assertTrue(row["checksum_pass"])
            self.assertTrue(row["pass"])
            self.assertTrue(row["payload_checksum"])
            self.assertTrue(row["mpi_library_version"])
            self.assertNotIn("\x00", row["mpi_library_version"])
            self.assertTrue(row["benchmark_build_fingerprint"])

            payload = int(row["semantic_payload_bytes_per_direction"])
            messages = int(row["semantic_message_count_per_direction"])
            self.assertEqual(
                row["application_payload_bytes_round_trip"],
                2 * payload,
            )
            self.assertEqual(
                row["application_control_bytes_round_trip"],
                2 * messages * 64,
            )
            self.assertEqual(
                row["application_total_bytes_round_trip"],
                2 * payload + 2 * messages * 64,
            )
            self.assertEqual(
                row["mpi_data_messages_round_trip"], 2 * messages
            )
            cells.setdefault((payload, messages), []).append(row)

        self.assertEqual(
            set(cells),
            {(64, 1), (64, 4), (1024, 1), (1024, 4)},
        )
        for samples in cells.values():
            self.assertEqual(
                [row["sample_index"] for row in samples], [0, 1, 2]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
