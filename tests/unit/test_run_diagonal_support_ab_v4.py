from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys
import threading
import time
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load_module(
    "run_diagonal_support_ab_v4",
    ROOT / "scripts" / "run_diagonal_support_ab_v4.py",
)
v3_tests = load_module(
    "test_run_diagonal_support_ab_frozen_helper",
    ROOT / "tests" / "unit" / "test_run_diagonal_support_ab.py",
)
CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "jetson-diagonal-support-runtime-scan-ab-v4.json"
)


def write_v4_mock_benchmark(path: pathlib.Path) -> None:
    """Adapt the frozen V3 mock to the exact current V4 row schemas."""

    inner = path.with_name(path.name + ".inner")
    v3_tests.write_mock_benchmark(inner)
    schemas = {
        key: sorted(value)
        for key, value in runner.V4_SCHEMA_FIELDS_BY_RECORD_TYPE.items()
    }
    source = f"""#!/usr/bin/env python3
import json
import os
import subprocess
import sys

schemas = {schemas!r}
child = subprocess.Popen(
    [{str(inner)!r}, *sys.argv[1:]],
    env=os.environ.copy(),
    text=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
pid_file = os.environ.get("MOCK_PID_FILE")
if pid_file:
    with open(pid_file, "w", encoding="utf-8") as stream:
        stream.write(str(child.pid))
stdout, stderr = child.communicate()
completed_returncode = child.returncode
sys.stderr.write(stderr)
if "--help" in sys.argv:
    sys.stdout.write(stdout)
else:
    for line in stdout.splitlines():
        row = json.loads(line)
        if row["record_type"] == "cuda_gate_raw":
            logical_blocks = 1 << (row["qubits"] - row["block_bits"])
            realized = row["input_active_blocks"] / logical_blocks
            row["density"] = realized
            row["active_block_ratio"] = realized
            if row["backend"] == "block_sparse_cuda":
                row["realized_output_block_density"] = realized
                row["representation_block_density"] = realized
        expected = schemas[row["record_type"]]
        for key in expected:
            row.setdefault(key, None)
        print(json.dumps(row, sort_keys=True))
raise SystemExit(completed_returncode)
"""
    path.write_text(source, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def fake_collector_identity(path: pathlib.Path) -> dict[str, object]:
    return {
        "requested_path": str(path),
        "resolved_path": str(path),
        "sha256": "a" * 64,
        "size_bytes": 1,
        "device": 1,
        "inode": 2,
        "mode": 0o755,
        "uid": 0,
        "gid": 0,
        "mtime_ns": 3,
        "root_owned": True,
        "group_or_world_writable": False,
    }


class FakeCapture:
    """Portable timestamp producer for runner lifecycle tests."""

    unavailable = False

    def __init__(
        self,
        raw_path: pathlib.Path,
        parsed_path: pathlib.Path,
        thermal_epoch: int,
    ) -> None:
        self.raw_path = raw_path
        self.parsed_path = parsed_path
        self.thermal_epoch = thermal_epoch
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @classmethod
    def start(cls, **kwargs):
        if kwargs["executable"] != "/usr/bin/tegrastats":
            raise ValueError("production collector path was not fixed")
        if kwargs["interval_ms"] != 200:
            raise ValueError("production interval was not fixed")
        if kwargs["sysfs_root"] != pathlib.Path("/sys"):
            raise ValueError("sysfs merge was not requested")
        return cls(
            kwargs["raw_path"],
            kwargs["parsed_path"],
            kwargs["thermal_epoch"],
        )

    def _run(self) -> None:
        with self.raw_path.open("w", encoding="utf-8") as raw:
            with self.parsed_path.open("w", encoding="utf-8") as parsed:
                index = 0
                while not self.stop_event.is_set():
                    timestamp = runner.utc_now()
                    monotonic_ns = time.monotonic_ns()
                    line = "portable fake telemetry"
                    raw.write(f"{timestamp}\t{monotonic_ns}\t{line}\n")
                    row = {
                        "schema_version": 1,
                        "record_type": "tegrastats_sample",
                        "sample_index": index,
                        "thermal_epoch": self.thermal_epoch,
                        "captured_at_utc": timestamp,
                        "captured_at_monotonic_ns": monotonic_ns,
                        "raw_line_sha256": hashlib.sha256(
                            line.encode("utf-8")
                        ).hexdigest(),
                        "temperatures_celsius": {},
                        "clock_observations_mhz": {},
                        "clock_summary_mhz": {},
                        "utilization_observations_percent": {},
                        "throttle_observation": {
                            "status": "not_reported",
                            "signals": [],
                        },
                        "parse_status": "no_supported_fields",
                    }
                    parsed.write(
                        json.dumps(
                            row, sort_keys=True, separators=(",", ":")
                        )
                        + "\n"
                    )
                    raw.flush()
                    parsed.flush()
                    index += 1
                    self.stop_event.wait(0.05)

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5.0)
        if self.thread.is_alive():
            raise RuntimeError("fake telemetry thread did not stop")


def rehash_inventory(
    output: pathlib.Path, manifest: dict[str, object], relative: str
) -> None:
    inventory_path = output / "run-inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    entry = next(
        item for item in inventory["files"] if item["path"] == relative
    )
    path = output / relative
    entry["sha256"] = runner.sha256_file(path)
    entry["bytes"] = path.stat().st_size
    if path.suffix == ".jsonl":
        entry["records"] = len(
            runner.decode_jsonl_bytes(path.read_bytes(), relative)
        )
    inventory["inventory_digest"] = runner.value_digest(inventory["files"])
    inventory_path.write_bytes(runner.canonical_bytes(inventory) + b"\n")
    manifest["run_inventory"]["sha256"] = runner.sha256_file(inventory_path)
    manifest["run_inventory"]["inventory_digest"] = inventory[
        "inventory_digest"
    ]


class DiagonalSupportV4Test(unittest.TestCase):
    def make_complete_smoke(self, root: pathlib.Path):
        binary = root / "mock_cuda_gate_bench"
        write_v4_mock_benchmark(binary)
        output = root / "run"
        manifest = runner.run_campaign(
            config_path=CONFIG,
            binary_override=binary,
            output_dir=output,
            clock_preflight=None,
            timeout_seconds=30.0,
            dry_run=False,
            smoke_q8=True,
            capture_factory=FakeCapture.start,
            collector_identity_factory=fake_collector_identity,
        )
        return output, manifest

    def test_v4_contract_fixes_absolute_200ms_sysfs_telemetry(self) -> None:
        config = runner.load_config(CONFIG)
        self.assertEqual(
            config["telemetry"]["collector_executable"],
            "/usr/bin/tegrastats",
        )
        self.assertEqual(config["telemetry"]["interval_ms"], 200)
        self.assertEqual(config["telemetry"]["sysfs_root"], "/sys")
        effective = runner.effective_config(config, "smoke_q8")
        schedule = runner.build_schedule(
            pathlib.Path("/audit/cuda_gate_bench"), effective
        )
        self.assertEqual(len(schedule), 21)
        self.assertIsNone(schedule[0]["thermal_epoch"])
        self.assertTrue(
            all(task["thermal_epoch"] == 0 for task in schedule[1:])
        )
        self.assertEqual(effective["qubits"], 8)
        self.assertEqual(effective["timed_protocol"]["measured_iterations"], 2)

    def test_complete_smoke_is_self_verified_but_not_promoted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-complete-") as temp:
            output, manifest = self.make_complete_smoke(pathlib.Path(temp))
            self.assertEqual(manifest["status"], "sealed")
            self.assertEqual(len(manifest["launches"]), 21)
            self.assertEqual(
                manifest["hardware_telemetry_qualification"][
                    "qualification"
                ],
                "exploratory_only",
            )
            self.assertTrue(
                manifest["hardware_telemetry_qualification"][
                    "all_launches_strictly_bracketed"
                ]
            )
            self.assertFalse(
                manifest["promotion_decision"]["paper_promotion_eligible"]
            )
            self.assertFalse(
                json.loads(
                    (
                        output / "environment/state-identity-v4.json"
                    ).read_text(encoding="utf-8")
                )["cryptographic_full_state_digest_available"]
            )
            runner.verify_sealed_run(
                output, collector_identity_factory=fake_collector_identity
            )
            with self.assertRaisesRegex(
                FileExistsError, "refusing to overwrite"
            ):
                runner.run_campaign(
                    config_path=CONFIG,
                    binary_override=pathlib.Path(temp)
                    / "mock_cuda_gate_bench",
                    output_dir=output,
                    clock_preflight=None,
                    timeout_seconds=30.0,
                    dry_run=True,
                    smoke_q8=True,
                )

    def test_missing_preflight_cannot_be_relabelled_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-preflight-") as temp:
            output, _ = self.make_complete_smoke(pathlib.Path(temp))
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["preflight_validation"] = {
                "status": "PASS",
                "accepted_type": "jetson_readonly_clock_preflight",
                "validation_reasons": [],
                "records_sha256": runner.value_digest([]),
            }
            manifest["hardware_telemetry_qualification"][
                "qualification"
            ] = "claim_eligible"
            manifest["hardware_telemetry_qualification"]["reasons"] = []
            manifest_path.write_bytes(runner.canonical_bytes(manifest) + b"\n")
            with self.assertRaisesRegex(
                runner.CampaignError,
                "preflight status does not reproduce",
            ):
                runner.verify_sealed_run(
                    output,
                    collector_identity_factory=fake_collector_identity,
                )

    def test_dirty_source_promotion_relabel_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-promotion-") as temp:
            output, _ = self.make_complete_smoke(pathlib.Path(temp))
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["promotion_decision"]["paper_promotion_eligible"] = True
            manifest["promotion_decision"]["reasons"] = []
            manifest_path.write_bytes(runner.canonical_bytes(manifest) + b"\n")
            with self.assertRaisesRegex(
                runner.CampaignError, "promotion decision does not reproduce"
            ):
                runner.verify_sealed_run(
                    output,
                    collector_identity_factory=fake_collector_identity,
                )

    def test_rehashed_join_tampering_fails_semantic_verification(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-joins-") as temp:
            output, _ = self.make_complete_smoke(pathlib.Path(temp))
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            relative = "telemetry/task-sample-joins-v4.jsonl"
            path = output / relative
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            rows[0]["telemetry_join_status"] = "uncovered"
            path.write_bytes(
                b"".join(
                    runner.canonical_bytes(row) + b"\n" for row in rows
                )
            )
            rehash_inventory(output, manifest, relative)
            manifest_path.write_bytes(runner.canonical_bytes(manifest) + b"\n")
            with self.assertRaisesRegex(
                runner.CampaignError, "joins do not reproduce"
            ):
                runner.verify_sealed_run(
                    output,
                    collector_identity_factory=fake_collector_identity,
                )

    def test_forged_operator_assertion_cannot_replace_live_evidence(self) -> None:
        config = runner.load_config(CONFIG)
        profile = runner.read_json(
            runner.resolve_repo_path(config["platform_profile"])
        )
        environment = {
            "operator_clock_lock_asserted": True,
            "source": {
                "git_repository": True,
                "git_sha": "0" * 40,
                "git_dirty": False,
                "working_tree_status_sha256": "0" * 64,
                "tracked_worktree_sha256": "1" * 64,
            },
        }
        collector = {
            "stable": True,
            "trusted_absolute_identity": True,
        }
        result = runner.derive_hardware_qualification(
            platform_profile=profile,
            environment=environment,
            samples=[],
            joins=[],
            preflight={
                "status": "missing",
                "records_sha256": runner.value_digest([]),
            },
            preflight_records=[],
            collector_identity=collector,
        )
        self.assertTrue(
            result["evaluate_claim_qualification_result"][
                "operator_lock_asserted"
            ]
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertIn("sealed_preflight_missing_or_invalid", result["reasons"])
        self.assertIn("insufficient_telemetry_samples", result["reasons"])
        self.assertIn(
            "timed_or_replay_launch_not_strictly_bracketed",
            result["reasons"],
        )
        self.assertIn(
            "supplementary sealed assertion only",
            result["operator_assertion_role"],
        )

    def test_failed_replay_stops_and_retains_partial_capture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-partial-") as temp:
            root = pathlib.Path(temp)
            binary = root / "mock_cuda_gate_bench"
            write_v4_mock_benchmark(binary)
            output = root / "run"
            with mock.patch.dict(
                os.environ, {"MOCK_BAD_NUMERICAL": "1"}, clear=False
            ):
                with self.assertRaisesRegex(
                    runner.CampaignError, "accuracy_pass differs"
                ):
                    runner.run_campaign(
                        config_path=CONFIG,
                        binary_override=binary,
                        output_dir=output,
                        clock_preflight=None,
                        timeout_seconds=30.0,
                        dry_run=False,
                        smoke_q8=True,
                        capture_factory=FakeCapture.start,
                        collector_identity_factory=fake_collector_identity,
                    )
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["phase"], "aborted")
            self.assertFalse(
                manifest["promotion_decision"]["paper_promotion_eligible"]
            )
            partial_paths = {
                item["path"] for item in manifest["partial_file_inventory"]
            }
            self.assertIn("failed/tegrastats-v4.log.partial", partial_paths)
            self.assertIn("failed/samples-v4.jsonl.partial", partial_paths)

    @unittest.skipUnless(
        pathlib.Path("/usr/bin/tegrastats").is_file(),
        "Jetson tegrastats is not installed",
    )
    def test_sigterm_stops_benchmark_group_and_retains_capture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-v4-sigterm-") as temp:
            root = pathlib.Path(temp)
            binary = root / "mock_cuda_gate_bench"
            write_v4_mock_benchmark(binary)
            output = root / "run"
            pid_file = root / "benchmark-child.pid"
            environment = os.environ.copy()
            environment.update(
                {
                    "MOCK_SLEEP": "1",
                    "MOCK_PID_FILE": str(pid_file),
                }
            )
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "scripts/run_diagonal_support_ab_v4.py"),
                    "--config",
                    str(CONFIG),
                    "--binary",
                    str(binary),
                    "--output-dir",
                    str(output),
                    "--smoke-q8",
                    "--timeout-seconds",
                    "120",
                ],
                cwd=ROOT,
                env=environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            manifest_path = output / "manifest.json"
            deadline = time.monotonic() + 20.0
            active_task = None
            while time.monotonic() < deadline:
                if manifest_path.is_file():
                    try:
                        current = json.loads(
                            manifest_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        time.sleep(0.02)
                        continue
                    active_task = current.get("active_task_id")
                    if (
                        isinstance(active_task, str)
                        and active_task.startswith("timed:")
                        and pid_file.is_file()
                    ):
                        break
                time.sleep(0.02)
            self.assertIsNotNone(active_task)
            child_pid = int(pid_file.read_text(encoding="utf-8"))
            process.terminate()
            stdout, stderr = process.communicate(timeout=15.0)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(
                manifest["failure"]["type"], "CampaignTermination"
            )
            partial_paths = {
                item["path"] for item in manifest["partial_file_inventory"]
            }
            self.assertIn("failed/tegrastats-v4.log.partial", partial_paths)
            self.assertIn("failed/samples-v4.jsonl.partial", partial_paths)
            child_path = pathlib.Path("/proc") / str(child_pid)
            child_deadline = time.monotonic() + 5.0
            while child_path.exists() and time.monotonic() < child_deadline:
                time.sleep(0.02)
            self.assertFalse(
                child_path.exists(),
                "benchmark descendant survived process-group cleanup",
            )

    @unittest.skipUnless(
        pathlib.Path("/usr/bin/tegrastats").is_file(),
        "Jetson tegrastats is not installed",
    )
    def test_live_collector_identity_is_trusted_and_absolute(self) -> None:
        identity = runner.trusted_executable_identity(
            pathlib.Path("/usr/bin/tegrastats")
        )
        self.assertEqual(identity["requested_path"], "/usr/bin/tegrastats")
        self.assertEqual(identity["resolved_path"], "/usr/bin/tegrastats")
        self.assertTrue(identity["root_owned"])
        self.assertFalse(identity["group_or_world_writable"])
        self.assertRegex(identity["sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
