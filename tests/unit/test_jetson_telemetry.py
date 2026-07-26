#!/usr/bin/env python3
"""Fixture-based tests for Jetson telemetry evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import jetson_telemetry  # noqa: E402
import capture_jetson_preflight  # noqa: E402
import capture_jetson_readonly_preflight  # noqa: E402


UTC_BASE = "2026-07-23T00:00:00Z"


def sample(
    index: int,
    monotonic_ns: int,
    *,
    gpu: float = 918.0,
    emc: float = 2040.0,
    throttle: str = "clear",
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "record_type": "tegrastats_sample",
        "sample_index": index,
        "thermal_epoch": 0,
        "captured_at_utc": f"2026-07-23T00:00:0{index}Z",
        "captured_at_monotonic_ns": monotonic_ns,
        "clock_observations_mhz": {"gpu": [gpu], "emc": [emc]},
        "throttle_observation": {"status": throttle, "signals": []},
    }


def platform_contract() -> dict[str, object]:
    return {
        "evidence_clock_contract": {
            "expected_clocks_mhz": {
                "gpu": {"minimum": 900.0, "maximum": 930.0},
                "emc": {"minimum": 2000.0, "maximum": 2100.0},
            },
            "minimum_samples": 3,
            "minimum_clock_sample_coverage": 1.0,
            "maximum_telemetry_gap_ms": 250.0,
            "minimum_throttle_status_coverage": 1.0,
            "require_no_explicit_throttling": True,
            "require_task_telemetry_join": True,
        }
    }


def write_thor_snapshot_fixture(
    sysfs_root: Path, proc_root: Path, *, fan_pwm: int = 255
) -> None:
    def write(root: Path, relative: str, value: str) -> None:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value + "\n", encoding="utf-8")

    write(proc_root, "sys/kernel/random/boot_id", "test-boot-id")
    for field in (
        "scaling_cur_freq",
        "scaling_min_freq",
        "scaling_max_freq",
    ):
        write(
            sysfs_root,
            f"devices/system/cpu/cpu0/cpufreq/{field}",
            "2601000",
        )
    for domain, frequency in (
        ("gpu-gpc-0", "1575000000"),
        ("bwmgr", "4266000000"),
    ):
        for field in ("cur_freq", "min_freq", "max_freq"):
            write(
                sysfs_root,
                f"class/devfreq/{domain}/{field}",
                frequency,
            )
    write(sysfs_root, "class/thermal/thermal_zone0/type", "gpu-thermal")
    write(sysfs_root, "class/thermal/thermal_zone0/temp", "45000")
    write(
        sysfs_root,
        "class/thermal/thermal_zone0/trip_point_0_type",
        "passive",
    )
    write(
        sysfs_root,
        "class/thermal/thermal_zone0/trip_point_0_temp",
        "109000",
    )
    write(sysfs_root, "class/hwmon/hwmon1/name", "pwmfan")
    write(sysfs_root, "class/hwmon/hwmon1/pwm1", str(fan_pwm))


def strict_thor_contract() -> dict[str, object]:
    return {
        "expected_clocks_mhz": {
            "cpu": {"minimum": 2601.0, "maximum": 2601.0},
            "gpu": {"minimum": 1575.0, "maximum": 1575.0},
            "emc": {"minimum": 4266.0, "maximum": 4266.0},
        },
        "minimum_samples": 3,
        "minimum_clock_sample_coverage": 1.0,
        "maximum_telemetry_gap_ms": 500.0,
        "minimum_throttle_status_coverage": 1.0,
        "require_no_explicit_throttling": True,
        "require_task_telemetry_join": True,
        "require_clock_limits_locked": True,
        "minimum_thermal_trip_margin_celsius": 10.0,
        "required_power_mode": "MAXN",
        "required_fan_pwm": 255,
        "required_fan_hwmon_name": "pwmfan",
        "maximum_preflight_age_seconds": 900.0,
    }


def sealed_command_record(
    command: list[str],
    stdout: str,
    completed_ns: int,
    *,
    returncode: int = 0,
) -> dict[str, object]:
    captured_utc = jetson_telemetry.utc_now()
    return {
        "schema_version": 1,
        "record_type": "clock_preflight",
        "command": command,
        "started_at_utc": captured_utc,
        "completed_at_utc": captured_utc,
        "started_at_monotonic_ns": completed_ns - 1,
        "completed_at_monotonic_ns": completed_ns,
        "returncode": returncode,
        "timed_out": False,
        "launch_error": None,
        "stdout": stdout,
        "stderr": "",
        "stdout_sha256": hashlib.sha256(stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "stdout_truncated": False,
        "stderr_truncated": False,
        "executable_identity": jetson_telemetry._executable_identity(
            command[0]
        ),
        "executable_identity_stable": True,
    }


def nvpmodel_record(completed_ns: int) -> dict[str, object]:
    return sealed_command_record(
        ["/usr/sbin/nvpmodel", "-q"],
        "NV Power Mode: MAXN\n0\n",
        completed_ns,
    )


def reseal_snapshot(record: dict[str, object]) -> None:
    stdout = json.dumps(
        record["snapshot"],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    record["stdout"] = stdout
    record["stdout_sha256"] = hashlib.sha256(stdout.encode()).hexdigest()


class JetsonTelemetryTests(unittest.TestCase):
    def test_root_preflight_writer_is_atomic_and_refuses_replacement_links(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-preflight-") as temporary:
            root = Path(temporary)
            output = root / "preflight.json"
            payload = {"schema_version": 1, "records": []}
            capture_jetson_preflight.write_new_json(
                output, payload, replace=False
            )
            self.assertEqual(json.loads(output.read_text()), payload)
            self.assertEqual(output.stat().st_mode & 0o777, 0o644)
            with self.assertRaises(FileExistsError):
                capture_jetson_preflight.write_new_json(
                    output, payload, replace=False
                )

            link = root / "linked.json"
            link.symlink_to(output)
            with self.assertRaises((FileExistsError, ValueError)):
                capture_jetson_preflight.write_new_json(
                    link, payload, replace=True
                )

            raced = root / "raced.json"
            original_link = capture_jetson_preflight.os.link

            def concurrent_creator(
                source: object,
                destination: object,
                *,
                follow_symlinks: bool,
            ) -> None:
                del source, follow_symlinks
                Path(destination).write_text(
                    '{"winner":true}\n', encoding="utf-8"
                )
                raise FileExistsError("simulated concurrent creator")

            try:
                capture_jetson_preflight.os.link = concurrent_creator
                with self.assertRaises(FileExistsError):
                    capture_jetson_preflight.write_new_json(
                        raced, payload, replace=False
                    )
            finally:
                capture_jetson_preflight.os.link = original_link
            self.assertEqual(
                json.loads(raced.read_text(encoding="utf-8")),
                {"winner": True},
            )

    def test_parser_extracts_clock_temperature_and_utilization(self) -> None:
        parsed = jetson_telemetry.parse_tegrastats_line(
            "RAM 1024/65536MB CPU [5%@1190,off,17%@1190] "
            "GR3D_FREQ 42%@[918,918] EMC_FREQ 12%@2040 "
            "cpu@43.5C gpu@45.25C tj@47C"
        )
        self.assertEqual(parsed["clock_observations_mhz"]["cpu"], [1190.0, 1190.0])
        self.assertEqual(parsed["clock_observations_mhz"]["gpu"], [918.0, 918.0])
        self.assertEqual(parsed["clock_observations_mhz"]["emc"], [2040.0])
        self.assertEqual(parsed["temperatures_celsius"]["gpu"], 45.25)
        self.assertEqual(
            parsed["utilization_observations_percent"]["cpu"], [5.0, 17.0]
        )
        self.assertEqual(parsed["throttle_observation"]["status"], "not_reported")

    def test_parser_does_not_treat_missing_throttle_token_as_clear(self) -> None:
        absent = jetson_telemetry.parse_tegrastats_line("GR3D_FREQ 0%@918")
        asserted = jetson_telemetry.parse_tegrastats_line(
            "GR3D_FREQ 99%@918 THROTTLED=1"
        )
        cleared = jetson_telemetry.parse_tegrastats_line(
            "GR3D_FREQ 0%@918 hw_throttle=off"
        )
        self.assertEqual(absent["throttle_observation"]["status"], "not_reported")
        self.assertEqual(asserted["throttle_observation"]["status"], "asserted")
        self.assertEqual(cleared["throttle_observation"]["status"], "clear")

    def test_sysfs_observer_supplies_thor_clocks_and_positive_trip_evidence(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-sysfs-") as temporary:
            root = Path(temporary)

            def write(relative: str, value: str) -> None:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value + "\n", encoding="utf-8")

            for field, value in (
                ("scaling_cur_freq", "2601000"),
                ("scaling_min_freq", "2601000"),
                ("scaling_max_freq", "2601000"),
            ):
                write(f"devices/system/cpu/cpu0/cpufreq/{field}", value)
            for domain, frequency in (
                ("gpu-gpc-0", "1575000000"),
                ("bwmgr", "4266000000"),
            ):
                for field in ("cur_freq", "min_freq", "max_freq"):
                    write(f"class/devfreq/{domain}/{field}", frequency)
            write("class/thermal/thermal_zone0/type", "gpu-thermal")
            write("class/thermal/thermal_zone0/temp", "45000")
            write("class/thermal/thermal_zone0/trip_point_0_type", "passive")
            write("class/thermal/thermal_zone0/trip_point_0_temp", "109000")

            observation = jetson_telemetry.capture_jetson_sysfs_observation(root)
            self.assertEqual(observation["source_status"], "complete")
            self.assertEqual(
                observation["clock_observations_mhz"]["gpu"], [1575.0]
            )
            self.assertEqual(
                observation["clock_observations_mhz"]["emc"], [4266.0]
            )
            self.assertEqual(
                observation["clock_observations_mhz"]["cpu"], [2601.0]
            )
            self.assertEqual(
                observation["thermal_trip_observation"]["status"], "clear"
            )
            self.assertEqual(
                observation["thermal_trip_observation"][
                    "minimum_margin_celsius"
                ],
                64.0,
            )

            record = jetson_telemetry.make_telemetry_record(
                "RAM 1024/4096MB",
                sample_index=0,
                thermal_epoch=0,
                captured_at_utc=UTC_BASE,
                captured_at_monotonic_ns=1,
                sysfs_root=root,
            )
            self.assertEqual(
                record["clock_limits_mhz"]["gpu"],
                {"minimum": [1575.0], "maximum": [1575.0]},
            )
            self.assertEqual(
                record["throttle_observation"]["status"], "clear"
            )

    def test_sysfs_observer_asserts_crossed_passive_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-sysfs-") as temporary:
            root = Path(temporary)
            zone = root / "class/thermal/thermal_zone0"
            zone.mkdir(parents=True)
            (zone / "type").write_text("gpu-thermal\n", encoding="utf-8")
            (zone / "temp").write_text("110000\n", encoding="utf-8")
            (zone / "trip_point_0_type").write_text(
                "passive\n", encoding="utf-8"
            )
            (zone / "trip_point_0_temp").write_text(
                "109000\n", encoding="utf-8"
            )
            observation = jetson_telemetry.capture_jetson_sysfs_observation(root)
            self.assertEqual(
                observation["thermal_trip_observation"]["status"], "asserted"
            )
            self.assertEqual(
                observation["thermal_trip_observation"][
                    "minimum_margin_celsius"
                ],
                -1.0,
            )

    def test_readonly_preflight_is_boot_bound_and_contract_checked(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-readonly-preflight-"
        ) as temporary:
            root = Path(temporary)
            sysfs_root = root / "sys"
            proc_root = root / "proc"
            write_thor_snapshot_fixture(sysfs_root, proc_root)
            snapshot = jetson_telemetry.capture_readonly_clock_snapshot(
                sysfs_root=sysfs_root, proc_root=proc_root
            )
            first_sample_ns = time.monotonic_ns()
            records = [
                snapshot,
                nvpmodel_record(snapshot["completed_at_monotonic_ns"] + 1),
            ]
            reasons = jetson_telemetry.validate_clock_preflight(
                records,
                contract=strict_thor_contract(),
                first_sample_monotonic_ns=first_sample_ns,
                proc_root=proc_root,
            )
            self.assertEqual(reasons, [])
            sealed = snapshot["snapshot"]
            self.assertEqual(
                sealed["boot_id_sha256"],
                hashlib.sha256(b"test-boot-id").hexdigest(),
            )
            self.assertEqual(
                sealed["fan_pwm_observations"],
                [
                    {
                        "hwmon_name": "pwmfan",
                        "sysfs_path": "class/hwmon/hwmon1/pwm1",
                        "pwm": 255,
                    }
                ],
            )

            cases: list[tuple[str, object, str]] = [
                (
                    "fan",
                    lambda value: value["snapshot"][
                        "fan_pwm_observations"
                    ][0].__setitem__("pwm", 128),
                    "clock_preflight_fan_pwm_mismatch",
                ),
                (
                    "unlocked",
                    lambda value: value["snapshot"]["sysfs_observation"][
                        "clock_limits_mhz"
                    ]["gpu"]["minimum"].__setitem__(0, 1200.0),
                    "clock_preflight_gpu_limits_not_locked",
                ),
                (
                    "range",
                    lambda value: (
                        value["snapshot"]["sysfs_observation"][
                            "clock_observations_mhz"
                        ]["gpu"].__setitem__(0, 1200.0),
                        value["snapshot"]["sysfs_observation"][
                            "clock_limits_mhz"
                        ]["gpu"]["minimum"].__setitem__(0, 1200.0),
                        value["snapshot"]["sysfs_observation"][
                            "clock_limits_mhz"
                        ]["gpu"]["maximum"].__setitem__(0, 1200.0),
                    ),
                    "clock_preflight_gpu_out_of_expected_range",
                ),
                (
                    "thermal",
                    lambda value: value["snapshot"]["sysfs_observation"][
                        "thermal_trip_observation"
                    ].__setitem__("status", "asserted"),
                    "clock_preflight_thermal_status_not_clear",
                ),
                (
                    "thermal-contradiction",
                    lambda value: (
                        value["snapshot"]["sysfs_observation"][
                            "thermal_trip_observation"
                        ]["signals"][0].__setitem__("value", "on"),
                        value["snapshot"]["sysfs_observation"][
                            "thermal_trip_observation"
                        ]["signals"][0].__setitem__(
                            "margin_celsius", -1.0
                        ),
                        value["snapshot"]["sysfs_observation"][
                            "thermal_trip_observation"
                        ].__setitem__(
                            "minimum_margin_celsius", -1.0
                        ),
                    ),
                    "clock_preflight_thermal_status_not_clear",
                ),
                (
                    "fan-identity",
                    lambda value: value["snapshot"][
                        "fan_pwm_observations"
                    ][0].__setitem__(
                        "hwmon_name", "unrelated-regulator"
                    ),
                    "clock_preflight_fan_identity_mismatch",
                ),
            ]
            for name, mutate, expected_reason in cases:
                with self.subTest(name=name):
                    broken = copy.deepcopy(snapshot)
                    mutate(broken)
                    reseal_snapshot(broken)
                    rejected = jetson_telemetry.validate_clock_preflight(
                        [broken, records[1]],
                        contract=strict_thor_contract(),
                        first_sample_monotonic_ns=first_sample_ns,
                        proc_root=proc_root,
                    )
                    self.assertIn(expected_reason, rejected)

            missing_contract = jetson_telemetry.validate_clock_preflight(
                records,
                contract=None,
                first_sample_monotonic_ns=first_sample_ns,
                proc_root=proc_root,
            )
            self.assertIn(
                "clock_preflight_snapshot_contract_missing",
                missing_contract,
            )
            duplicate = jetson_telemetry.validate_clock_preflight(
                [snapshot, snapshot, records[1]],
                contract=strict_thor_contract(),
                first_sample_monotonic_ns=first_sample_ns,
                proc_root=proc_root,
            )
            self.assertIn("clock_preflight_duplicate_command", duplicate)

            missing_digest = copy.deepcopy(snapshot)
            del missing_digest["stdout_sha256"]
            self.assertIn(
                "clock_preflight_output_digest_mismatch",
                jetson_telemetry.validate_clock_preflight(
                    [missing_digest, records[1]],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )
            missing_schema = copy.deepcopy(snapshot)
            del missing_schema["schema_version"]
            self.assertIn(
                "clock_preflight_record_schema_invalid",
                jetson_telemetry.validate_clock_preflight(
                    [missing_schema, records[1]],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )
            missing_timestamp = copy.deepcopy(snapshot)
            del missing_timestamp["started_at_utc"]
            self.assertIn(
                "clock_preflight_utc_timestamp_invalid",
                jetson_telemetry.validate_clock_preflight(
                    [missing_timestamp, records[1]],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )
            unexpected_record = sealed_command_record(
                ["/usr/bin/true"], "", first_sample_ns - 1
            )
            self.assertIn(
                "clock_preflight_unexpected_command",
                jetson_telemetry.validate_clock_preflight(
                    [snapshot, records[1], unexpected_record],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )
            future_record = copy.deepcopy(records[1])
            future_record["started_at_monotonic_ns"] = first_sample_ns + 1
            future_record["completed_at_monotonic_ns"] = first_sample_ns + 2
            self.assertIn(
                "clock_preflight_after_telemetry",
                jetson_telemetry.validate_clock_preflight(
                    [snapshot, future_record],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )
            reversed_interval = copy.deepcopy(records[1])
            reversed_interval["started_at_monotonic_ns"] = (
                reversed_interval["completed_at_monotonic_ns"] + 1
            )
            self.assertIn(
                "clock_preflight_monotonic_interval_invalid",
                jetson_telemetry.validate_clock_preflight(
                    [snapshot, reversed_interval],
                    contract=strict_thor_contract(),
                    first_sample_monotonic_ns=first_sample_ns,
                    proc_root=proc_root,
                ),
            )

            wrong_proc = root / "other-proc"
            (wrong_proc / "sys/kernel/random").mkdir(parents=True)
            (wrong_proc / "sys/kernel/random/boot_id").write_text(
                "other-boot\n", encoding="utf-8"
            )
            wrong_boot = jetson_telemetry.validate_clock_preflight(
                records,
                contract=strict_thor_contract(),
                first_sample_monotonic_ns=first_sample_ns,
                proc_root=wrong_proc,
            )
            self.assertIn("clock_preflight_boot_id_mismatch", wrong_boot)

    def test_readonly_preflight_payload_has_profile_and_script_digests(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-readonly-envelope-"
        ) as temporary:
            root = Path(temporary)
            sysfs_root = root / "sys"
            proc_root = root / "proc"
            write_thor_snapshot_fixture(sysfs_root, proc_root)
            profile_path = root / "platform.json"
            profile = {
                "schema_version": 1,
                "platform": "fixture-thor",
                "evidence_clock_contract": strict_thor_contract(),
            }
            profile_path.write_text(json.dumps(profile), encoding="utf-8")
            original_capture = (
                capture_jetson_readonly_preflight.capture_clock_preflight
            )
            try:
                capture_jetson_readonly_preflight.capture_clock_preflight = (
                    lambda command: nvpmodel_record(time.monotonic_ns())
                )
                payload = capture_jetson_readonly_preflight.capture_payload(
                    profile_path,
                    sysfs_root=sysfs_root,
                    proc_root=proc_root,
                )
            finally:
                capture_jetson_readonly_preflight.capture_clock_preflight = (
                    original_capture
                )
            self.assertEqual(payload["status"], "PASS")
            self.assertEqual(
                payload["record_type"],
                "jetson_readonly_clock_preflight",
            )
            self.assertEqual(payload["platform"], "fixture-thor")
            self.assertRegex(payload["platform_profile_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(payload["capture_script_sha256"], r"^[0-9a-f]{64}$")

    def test_preflight_seals_success_and_permission_failure(self) -> None:
        success = jetson_telemetry.capture_clock_preflight(
            ["/usr/bin/printf", "clock-state"], timeout_seconds=2.0
        )
        self.assertEqual(success["returncode"], 0)
        self.assertFalse(success["timed_out"])
        self.assertEqual(success["stdout"], "clock-state")
        self.assertEqual(
            success["stdout_sha256"],
            __import__("hashlib").sha256(b"clock-state").hexdigest(),
        )
        failed = jetson_telemetry.capture_clock_preflight(
            ["/usr/bin/false"], timeout_seconds=2.0
        )
        self.assertEqual(failed["returncode"], 1)
        self.assertEqual(failed["stderr"], "")
        self.assertFalse(failed["stdout_truncated"])
        missing = jetson_telemetry.capture_clock_preflight(
            ["/definitely/missing/sparseq-preflight"], timeout_seconds=2.0
        )
        self.assertIsNone(missing["returncode"])
        self.assertEqual(
            missing["launch_error"], "executable_identity_failed"
        )
        self.assertIsNone(missing["executable_identity"])
        self.assertFalse(missing["executable_identity_stable"])

    def test_failed_or_missing_preflight_disqualifies_claim(self) -> None:
        samples = [
            sample(0, 1_000_000_000),
            sample(1, 1_200_000_000),
            sample(2, 1_400_000_000),
        ]
        preflight = [
            sealed_command_record(
                ["/usr/bin/jetson_clocks", "--show"],
                "",
                900_000_000,
                returncode=1,
            ),
            nvpmodel_record(950_000_000),
        ]
        result = jetson_telemetry.evaluate_claim_qualification(
            platform_contract(), operator_lock_asserted=True, samples=samples,
            task_joins=[{"telemetry_join_status": "covered"}],
            clock_preflight_records=preflight,
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertIn("clock_preflight_command_failed", result["reasons"])
        self.assertTrue(result["clock_preflight_checked"])

    def test_operator_assertion_alone_never_qualifies(self) -> None:
        preflight = jetson_telemetry.preflight_qualification(
            {}, operator_lock_asserted=True
        )
        final = jetson_telemetry.evaluate_claim_qualification(
            {},
            operator_lock_asserted=True,
            samples=[],
            task_joins=[],
        )
        self.assertEqual(preflight["qualification"], "exploratory_only")
        self.assertEqual(final["qualification"], "exploratory_only")
        self.assertIn("expected_clock_contract_missing", final["reasons"])

    def test_matching_timestamped_evidence_qualifies(self) -> None:
        samples = [
            sample(0, 1_000_000_000),
            sample(1, 1_200_000_000),
            sample(2, 1_400_000_000),
        ]
        tasks = [
            {
                "task_id": "task-a",
                "thermal_epoch": 0,
                "started_at_utc": UTC_BASE,
                "completed_at_utc": "2026-07-23T00:00:01Z",
                "started_at_monotonic_ns": 1_050_000_000,
                "completed_at_monotonic_ns": 1_350_000_000,
            }
        ]
        joins = jetson_telemetry.join_tasks_to_samples(
            tasks, samples, sampling_interval_ms=200
        )
        result = jetson_telemetry.evaluate_claim_qualification(
            platform_contract(),
            operator_lock_asserted=True,
            samples=samples,
            task_joins=joins,
        )
        self.assertEqual(joins[0]["telemetry_join_status"], "covered")
        self.assertEqual(result["qualification"], "claim_eligible")
        self.assertEqual(result["reasons"], [])

    def test_strict_thor_contract_validates_limits_trip_margin_and_preflight(
        self,
    ) -> None:
        profile = platform_contract()
        contract = profile["evidence_clock_contract"]
        assert isinstance(contract, dict)
        contract.update(
            {
                "require_clock_limits_locked": True,
                "minimum_thermal_trip_margin_celsius": 10.0,
                "required_power_mode": "MAXN",
                "required_fan_pwm": 255,
                "required_fan_hwmon_name": "pwmfan",
                "maximum_preflight_age_seconds": 1.0,
            }
        )
        samples = [
            sample(0, 1_000_000_000),
            sample(1, 1_200_000_000),
            sample(2, 1_400_000_000),
        ]
        for item in samples:
            item["clock_limits_mhz"] = {
                "gpu": {"minimum": [918.0], "maximum": [918.0]},
                "emc": {"minimum": [2040.0], "maximum": [2040.0]},
            }
            item["jetson_sysfs_observation"] = {
                "thermal_trip_observation": {
                    "minimum_margin_celsius": 50.0
                }
            }
        preflight = [
            sealed_command_record(
                ["/usr/bin/jetson_clocks", "--show"],
                (
                    "FAN Dynamic Speed Control=disabled hwmon1_pwm1=255\n"
                    "NV Power Mode: MAXN\n"
                ),
                900_000_000,
            ),
            nvpmodel_record(950_000_000),
        ]
        result = jetson_telemetry.evaluate_claim_qualification(
            profile,
            operator_lock_asserted=True,
            samples=samples,
            task_joins=[{"telemetry_join_status": "covered"}],
            clock_preflight_records=preflight,
        )
        self.assertEqual(result["qualification"], "claim_eligible")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(
            result["observations"]["minimum_thermal_trip_margin_celsius"],
            50.0,
        )

        broken = copy.deepcopy(samples)
        broken[1]["clock_limits_mhz"]["gpu"]["minimum"] = [300.0]
        rejected = jetson_telemetry.evaluate_claim_qualification(
            profile,
            operator_lock_asserted=True,
            samples=broken,
            task_joins=[{"telemetry_join_status": "covered"}],
            clock_preflight_records=preflight,
        )
        self.assertIn("gpu_clock_limits_not_locked", rejected["reasons"])

    def test_out_of_range_clock_or_throttle_disqualifies(self) -> None:
        samples = [
            sample(0, 1_000_000_000),
            sample(1, 1_200_000_000, gpu=700.0),
            sample(2, 1_400_000_000, throttle="asserted"),
        ]
        joins = [{"telemetry_join_status": "covered"}]
        result = jetson_telemetry.evaluate_claim_qualification(
            platform_contract(),
            operator_lock_asserted=True,
            samples=samples,
            task_joins=joins,
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertIn("gpu_clock_out_of_expected_range", result["reasons"])
        self.assertIn("explicit_throttling_observed", result["reasons"])

    def test_missing_throttle_status_cannot_qualify(self) -> None:
        samples = [
            sample(0, 1_000_000_000, throttle="not_reported"),
            sample(1, 1_200_000_000, throttle="not_reported"),
            sample(2, 1_400_000_000, throttle="not_reported"),
        ]
        result = jetson_telemetry.evaluate_claim_qualification(
            platform_contract(),
            operator_lock_asserted=True,
            samples=samples,
            task_joins=[{"telemetry_join_status": "covered"}],
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertIn(
            "throttle_status_coverage_insufficient", result["reasons"]
        )

    def test_malformed_timestamp_and_uncovered_task_disqualify(self) -> None:
        samples = [
            sample(0, 1_000_000_000),
            sample(1, 1_200_000_000),
            sample(2, 1_400_000_000),
        ]
        malformed = copy.deepcopy(samples)
        malformed[1]["captured_at_utc"] = "local-time"
        result = jetson_telemetry.evaluate_claim_qualification(
            platform_contract(),
            operator_lock_asserted=True,
            samples=malformed,
            task_joins=[{"telemetry_join_status": "uncovered"}],
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertIn(
            "telemetry_utc_timestamp_missing_or_invalid", result["reasons"]
        )
        self.assertIn("task_telemetry_join_incomplete", result["reasons"])

    def test_capture_timestamps_and_seals_mock_process_output(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sparseq-telemetry-") as temporary:
            root = Path(temporary)
            executable = root / "mock-tegrastats"
            executable.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' 'GR3D_FREQ 10%@918 gpu@41.5C'\n"
                "printf '%s\\n' 'EMC_FREQ 20%@2040 cpu@42C throttle=off'\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            raw_path = root / "raw.log"
            parsed_path = root / "parsed.jsonl"
            capture = jetson_telemetry.TegrastatsCapture.start(
                raw_path=raw_path,
                parsed_path=parsed_path,
                interval_ms=200,
                thermal_epoch=2,
                executable=str(executable),
            )
            assert capture.process is not None
            capture.process.wait(timeout=5.0)
            capture.stop()
            records = [
                json.loads(line)
                for line in parsed_path.read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual(len(records), 2)
            self.assertEqual(
                [record["sample_index"] for record in records], [0, 1]
            )
            self.assertTrue(
                all(record["thermal_epoch"] == 2 for record in records)
            )
            self.assertLess(
                records[0]["captured_at_monotonic_ns"],
                records[1]["captured_at_monotonic_ns"],
            )
            self.assertEqual(
                records[0]["clock_observations_mhz"]["gpu"], [918.0]
            )
            self.assertEqual(
                records[1]["throttle_observation"]["status"], "clear"
            )
            self.assertEqual(len(raw_path.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
