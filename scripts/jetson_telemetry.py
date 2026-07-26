#!/usr/bin/env python3
"""Timestamped Jetson telemetry parsing and evidence qualification.

The claim contract is deliberately evidence-driven.  An operator assertion is
necessary but never sufficient.  A platform that wants claim-eligible results
must provide an ``evidence_clock_contract`` object with all of these fields:

* ``expected_clocks_mhz``: non-empty mapping from ``cpu``, ``gpu``, or ``emc``
  to inclusive ``minimum``/``maximum`` bounds.
* ``minimum_samples``: minimum number of timestamped tegrastats samples.
* ``minimum_clock_sample_coverage``: required fraction of samples containing
  each expected clock.
* ``maximum_telemetry_gap_ms``: maximum gap between adjacent samples.
* ``minimum_throttle_status_coverage``: required fraction of samples with an
  explicit clear or asserted throttle observation.
* ``require_no_explicit_throttling``: whether an asserted throttle signal
  disqualifies the run.
* ``require_task_telemetry_join``: whether every timed task must overlap, or be
  tightly bracketed by, timestamped telemetry.

The parser never interprets the absence of a throttle token as proof that no
throttling occurred.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import re
import signal
import stat
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence, TextIO


_TEMPERATURE_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?P<name>[A-Za-z][A-Za-z0-9_.-]*)@"
    r"(?P<value>-?[0-9]+(?:\.[0-9]+)?)C\b",
    re.IGNORECASE,
)
_CPU_RE = re.compile(r"\bCPU\s*\[(?P<body>[^\]]*)\]", re.IGNORECASE)
_CPU_ENTRY_RE = re.compile(
    r"(?P<util>[0-9]+(?:\.[0-9]+)?)%\s*@\s*"
    r"(?P<clock>[0-9]+(?:\.[0-9]+)?)"
)
_ACCELERATOR_RE = re.compile(
    r"\b(?P<name>GR3D_FREQ|GPU_FREQ|EMC_FREQ)\s+"
    r"(?:(?P<util>[0-9]+(?:\.[0-9]+)?)%\s*)?"
    r"(?:@\s*)?(?:\[\s*)?"
    r"(?P<clocks>[0-9]+(?:\.[0-9]+)?"
    r"(?:\s*,\s*[0-9]+(?:\.[0-9]+)?)*)"
    r"(?:\s*\])?",
    re.IGNORECASE,
)
_THROTTLE_RE = re.compile(
    r"\b(?P<name>"
    r"throttl(?:e|ed|ing)|thermal[_ -]?alert|oc[_ -]?event|hw[_ -]?throttle"
    r")\b\s*(?:[:=]\s*)?(?P<value>active|inactive|on|off|yes|no|true|false|1|0)?",
    re.IGNORECASE,
)
_UTC_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
    r"(?:\.\d+)?Z$"
)
_CLOCK_KEYS = frozenset({"cpu", "gpu", "emc"})
_PREFLIGHT_OUTPUT_LIMIT = 64 * 1024
_JETSON_CLOCKS_COMMAND = ("/usr/bin/jetson_clocks", "--show")
_NVPMODEL_COMMAND = ("/usr/sbin/nvpmodel", "-q")
_SYSFS_SNAPSHOT_COMMAND = ("jetson_sysfs", "snapshot")


def utc_now() -> str:
    """Return a canonical UTC timestamp."""

    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _executable_identity(executable: str) -> dict[str, Any]:
    """Seal the absolute, root-owned executable used by a preflight query."""

    requested = pathlib.Path(executable)
    if not requested.is_absolute():
        raise ValueError("clock preflight executable must be an absolute path")
    resolved = requested.resolve(strict=True)
    metadata = resolved.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("clock preflight executable must be a regular file")
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "requested_path": str(requested),
        "resolved_path": str(resolved),
        "sha256": digest.hexdigest(),
        "size_bytes": metadata.st_size,
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "mode": stat.S_IMODE(metadata.st_mode),
        "uid": metadata.st_uid,
        "gid": metadata.st_gid,
        "mtime_ns": metadata.st_mtime_ns,
        "root_owned": metadata.st_uid == 0,
        "group_or_world_writable": (
            stat.S_IMODE(metadata.st_mode) & 0o022
        )
        != 0,
    }


def capture_clock_preflight(
    command: Sequence[str], *, timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Run one read-only clock query and seal its bounded raw output.

    A successful command is evidence, not a claim qualification: expected
    ranges and timestamped task telemetry are still checked separately.  The
    caller intentionally passes a fixed argv sequence (never a shell string),
    so an operator's environment cannot turn provenance capture into command
    injection.  Both stdout and stderr are retained because a privilege error
    is itself material evidence that a run must remain exploratory.
    """

    if not command or any(not isinstance(item, str) or not item for item in command):
        raise ValueError("clock preflight command must be a non-empty argv")
    if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ValueError("clock preflight timeout must be positive")
    started_utc = utc_now()
    started_ns = time.monotonic_ns()
    executable_before: dict[str, Any] | None
    launch_error: str | None = None
    try:
        executable_before = _executable_identity(command[0])
    except (OSError, ValueError) as error:
        executable_before = None
        stdout = ""
        stderr = f"executable identity failed: {type(error).__name__}"
        returncode = None
        timed_out = False
        launch_error = "executable_identity_failed"
    else:
        try:
            completed = subprocess.run(
                list(command), text=True, capture_output=True, check=False,
                timeout=float(timeout_seconds),
            )
            stdout, stderr = completed.stdout, completed.stderr
            returncode = completed.returncode
            timed_out = False
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or ""
            stderr = error.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            returncode = None
            timed_out = True
            launch_error = "timeout"
        except OSError as error:
            stdout = ""
            stderr = f"command launch failed: {type(error).__name__}"
            returncode = None
            timed_out = False
            launch_error = "command_launch_failed"
    completed_ns = time.monotonic_ns()
    completed_utc = utc_now()
    try:
        executable_after = _executable_identity(command[0])
    except (OSError, ValueError):
        executable_after = None

    def bounded(value: str) -> tuple[str, bool]:
        encoded = value.encode("utf-8", errors="replace")
        if len(encoded) <= _PREFLIGHT_OUTPUT_LIMIT:
            return value, False
        return (
            encoded[:_PREFLIGHT_OUTPUT_LIMIT].decode("utf-8", errors="replace"),
            True,
        )

    stdout, stdout_truncated = bounded(stdout)
    stderr, stderr_truncated = bounded(stderr)
    return {
        "schema_version": 1,
        "record_type": "clock_preflight",
        "command": list(command),
        "started_at_utc": started_utc,
        "completed_at_utc": completed_utc,
        "started_at_monotonic_ns": started_ns,
        "completed_at_monotonic_ns": completed_ns,
        "returncode": returncode,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_sha256": hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr.encode("utf-8")).hexdigest(),
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
        "executable_identity": executable_before,
        "executable_identity_stable": (
            executable_before is not None
            and executable_before == executable_after
        ),
    }


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def parse_tegrastats_line(line: str) -> dict[str, Any]:
    """Parse clock, temperature, utilization, and throttle observations."""

    temperatures: dict[str, float] = {}
    for match in _TEMPERATURE_RE.finditer(line):
        temperatures[match.group("name").lower()] = float(match.group("value"))

    clocks: dict[str, list[float]] = {}
    utilizations: dict[str, list[float]] = {}
    cpu_match = _CPU_RE.search(line)
    if cpu_match is not None:
        cpu_clocks: list[float] = []
        cpu_utilizations: list[float] = []
        for match in _CPU_ENTRY_RE.finditer(cpu_match.group("body")):
            cpu_utilizations.append(float(match.group("util")))
            cpu_clocks.append(float(match.group("clock")))
        if cpu_clocks:
            clocks["cpu"] = cpu_clocks
            utilizations["cpu"] = cpu_utilizations

    accelerator_names = {
        "gr3d_freq": "gpu",
        "gpu_freq": "gpu",
        "emc_freq": "emc",
    }
    for match in _ACCELERATOR_RE.finditer(line):
        key = accelerator_names[match.group("name").lower()]
        observed = [
            float(value.strip())
            for value in match.group("clocks").split(",")
        ]
        clocks.setdefault(key, []).extend(observed)
        utilization = match.group("util")
        if utilization is not None:
            utilizations.setdefault(key, []).append(float(utilization))

    positive = {"active", "on", "yes", "true", "1"}
    negative = {"inactive", "off", "no", "false", "0"}
    throttle_signals: list[dict[str, str | None]] = []
    asserted = False
    cleared = False
    for match in _THROTTLE_RE.finditer(line):
        value = match.group("value")
        normalized = value.lower() if value is not None else None
        throttle_signals.append(
            {
                "name": match.group("name").lower().replace(" ", "_"),
                "value": normalized,
            }
        )
        asserted = asserted or normalized in positive
        cleared = cleared or normalized in negative
    if asserted:
        throttle_status = "asserted"
    elif throttle_signals and cleared:
        throttle_status = "clear"
    else:
        throttle_status = "not_reported"

    return {
        "temperatures_celsius": temperatures,
        "clock_observations_mhz": clocks,
        "clock_summary_mhz": {
            key: _summary(values) for key, values in sorted(clocks.items())
        },
        "utilization_observations_percent": utilizations,
        "throttle_observation": {
            "status": throttle_status,
            "signals": throttle_signals,
        },
        "parse_status": (
            "parsed"
            if temperatures or clocks or throttle_signals
            else "no_supported_fields"
        ),
    }


def _read_sysfs_text(path: pathlib.Path) -> str | None:
    """Read one bounded sysfs scalar without turning telemetry into a failure."""

    try:
        value = path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, OSError, PermissionError, UnicodeError):
        return None
    return value if value and len(value) <= 4096 else None


def _read_sysfs_frequency(
    paths: Iterable[pathlib.Path], *, divisor: float
) -> list[float]:
    values: list[float] = []
    for path in paths:
        raw = _read_sysfs_text(path)
        if raw is None:
            continue
        try:
            value = float(raw) / divisor
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0.0:
            values.append(value)
    return values


def capture_jetson_sysfs_observation(
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
) -> dict[str, Any]:
    """Read Thor clock limits and thermal trip state from unprivileged sysfs.

    Recent Thor ``tegrastats`` output does not expose GPU/EMC clocks or a
    throttle token.  Treating those missing tokens as a clear state would be
    unsound.  This observer instead records positive evidence: current clock
    values and min/max limits, plus every readable passive/critical thermal
    trip.  A clear throttle observation is emitted only if at least one such
    trip was read and none is asserted.
    """

    clock_paths: dict[str, dict[str, list[pathlib.Path]]] = {
        "cpu": {
            "current": sorted(
                sysfs_root.glob(
                    "devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"
                )
            ),
            "minimum": sorted(
                sysfs_root.glob(
                    "devices/system/cpu/cpu[0-9]*/cpufreq/scaling_min_freq"
                )
            ),
            "maximum": sorted(
                sysfs_root.glob(
                    "devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq"
                )
            ),
        },
        "gpu": {
            name: [sysfs_root / "class/devfreq/gpu-gpc-0" / filename]
            for name, filename in (
                ("current", "cur_freq"),
                ("minimum", "min_freq"),
                ("maximum", "max_freq"),
            )
        },
        "emc": {
            name: [sysfs_root / "class/devfreq/bwmgr" / filename]
            for name, filename in (
                ("current", "cur_freq"),
                ("minimum", "min_freq"),
                ("maximum", "max_freq"),
            )
        },
    }
    divisors = {"cpu": 1_000.0, "gpu": 1_000_000.0, "emc": 1_000_000.0}
    clocks: dict[str, list[float]] = {}
    limits: dict[str, dict[str, list[float]]] = {}
    missing: list[str] = []
    for domain, fields in clock_paths.items():
        observed: dict[str, list[float]] = {
            name: _read_sysfs_frequency(paths, divisor=divisors[domain])
            for name, paths in fields.items()
        }
        current = observed["current"]
        if current:
            clocks[domain] = current
        if observed["minimum"] and observed["maximum"]:
            limits[domain] = {
                "minimum": observed["minimum"],
                "maximum": observed["maximum"],
            }
        for name, values in observed.items():
            if not values:
                missing.append(f"{domain}.{name}")

    temperatures: dict[str, float] = {}
    trip_signals: list[dict[str, Any]] = []
    minimum_margin: float | None = None
    for zone in sorted((sysfs_root / "class/thermal").glob("thermal_zone*")):
        zone_type = _read_sysfs_text(zone / "type")
        raw_temperature = _read_sysfs_text(zone / "temp")
        if zone_type is None or raw_temperature is None:
            continue
        try:
            temperature = float(raw_temperature) / 1_000.0
        except ValueError:
            continue
        if not math.isfinite(temperature):
            continue
        temperatures[zone_type] = temperature
        for type_path in sorted(zone.glob("trip_point_*_type")):
            trip_type = _read_sysfs_text(type_path)
            if trip_type not in {"passive", "critical"}:
                continue
            stem = type_path.name.removesuffix("_type")
            raw_threshold = _read_sysfs_text(zone / f"{stem}_temp")
            if raw_threshold is None:
                continue
            try:
                threshold = float(raw_threshold) / 1_000.0
            except ValueError:
                continue
            if not math.isfinite(threshold):
                continue
            margin = threshold - temperature
            minimum_margin = (
                margin if minimum_margin is None else min(minimum_margin, margin)
            )
            trip_signals.append(
                {
                    "name": f"sysfs:{zone_type}:{stem}:{trip_type}",
                    "value": "on" if margin <= 0.0 else "off",
                    "temperature_celsius": temperature,
                    "threshold_celsius": threshold,
                    "margin_celsius": margin,
                }
            )

    asserted = any(signal["value"] == "on" for signal in trip_signals)
    throttle_status = (
        "asserted"
        if asserted
        else ("clear" if trip_signals else "not_reported")
    )
    complete_clocks = all(
        domain in clocks and domain in limits for domain in _CLOCK_KEYS
    )
    return {
        "source": "jetson_sysfs_v1",
        "source_status": (
            "complete"
            if complete_clocks and trip_signals
            else ("partial" if clocks or trip_signals else "unavailable")
        ),
        "clock_observations_mhz": clocks,
        "clock_limits_mhz": limits,
        "temperatures_celsius": temperatures,
        "thermal_trip_observation": {
            "status": throttle_status,
            "signals": trip_signals,
            "minimum_margin_celsius": minimum_margin,
        },
        "missing_clock_fields": sorted(missing),
    }


def _boot_id_sha256(proc_root: pathlib.Path) -> str | None:
    """Hash the current boot identifier without retaining the identifier."""

    value = _read_sysfs_text(proc_root / "sys/kernel/random/boot_id")
    if value is None:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _capture_fan_pwm_observations(
    sysfs_root: pathlib.Path,
) -> list[dict[str, Any]]:
    """Capture every readable hwmon pwm1 value with its stable evidence path."""

    observations: list[dict[str, Any]] = []
    for hwmon in sorted((sysfs_root / "class/hwmon").glob("hwmon*")):
        raw_pwm = _read_sysfs_text(hwmon / "pwm1")
        if raw_pwm is None:
            continue
        try:
            pwm = int(raw_pwm, 10)
        except ValueError:
            continue
        if pwm < 0 or pwm > 255:
            continue
        try:
            relative_path = (hwmon / "pwm1").relative_to(sysfs_root)
        except ValueError:
            continue
        observations.append(
            {
                "hwmon_name": _read_sysfs_text(hwmon / "name"),
                "sysfs_path": relative_path.as_posix(),
                "pwm": pwm,
            }
        )
    return observations


def capture_readonly_clock_snapshot(
    *,
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    proc_root: pathlib.Path = pathlib.Path("/proc"),
) -> dict[str, Any]:
    """Seal an unprivileged Jetson clock, thermal, fan, and boot snapshot.

    Unlike ``jetson_clocks --show``, every source read here is a read-only
    sysfs/procfs attribute.  Qualification remains contract-driven: capturing
    a snapshot never by itself proves that clocks are locked or in range.
    """

    started_utc = utc_now()
    started_ns = time.monotonic_ns()
    snapshot = {
        "source": "jetson_readonly_sysfs_v1",
        "boot_id_sha256": _boot_id_sha256(proc_root),
        "sysfs_observation": capture_jetson_sysfs_observation(sysfs_root),
        "fan_pwm_observations": _capture_fan_pwm_observations(sysfs_root),
    }
    stdout = json.dumps(
        snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    completed_ns = time.monotonic_ns()
    completed_utc = utc_now()
    return {
        "schema_version": 1,
        "record_type": "clock_preflight",
        "command": list(_SYSFS_SNAPSHOT_COMMAND),
        "started_at_utc": started_utc,
        "completed_at_utc": completed_utc,
        "started_at_monotonic_ns": started_ns,
        "completed_at_monotonic_ns": completed_ns,
        "returncode": 0,
        "timed_out": False,
        "stdout": stdout,
        "stderr": "",
        "stdout_sha256": hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(b"").hexdigest(),
        "stdout_truncated": False,
        "stderr_truncated": False,
        "snapshot": snapshot,
    }


def _merge_sysfs_observation(
    parsed: dict[str, Any], observation: dict[str, Any]
) -> dict[str, Any]:
    """Fill fields absent from tegrastats and retain both evidence sources."""

    clocks = parsed["clock_observations_mhz"]
    for domain, values in observation["clock_observations_mhz"].items():
        if domain not in clocks or not clocks[domain]:
            clocks[domain] = list(values)
    parsed["clock_summary_mhz"] = {
        key: _summary(values) for key, values in sorted(clocks.items())
    }
    for name, value in observation["temperatures_celsius"].items():
        parsed["temperatures_celsius"].setdefault(name, value)

    raw_throttle = parsed["throttle_observation"]
    sysfs_throttle = observation["thermal_trip_observation"]
    statuses = {raw_throttle["status"], sysfs_throttle["status"]}
    if "asserted" in statuses:
        status = "asserted"
    elif "clear" in statuses:
        status = "clear"
    else:
        status = "not_reported"
    raw_throttle["status"] = status
    raw_throttle["signals"] = [
        *raw_throttle["signals"],
        *sysfs_throttle["signals"],
    ]
    parsed["clock_limits_mhz"] = observation["clock_limits_mhz"]
    parsed["jetson_sysfs_observation"] = {
        key: value
        for key, value in observation.items()
        if key not in {"clock_observations_mhz", "temperatures_celsius"}
    }
    if observation["source_status"] != "unavailable":
        parsed["parse_status"] = "parsed"
    return parsed


def make_telemetry_record(
    line: str,
    *,
    sample_index: int,
    thermal_epoch: int,
    captured_at_utc: str,
    captured_at_monotonic_ns: int,
    sysfs_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Attach the two clocks used for deterministic task/sample joins."""

    parsed = parse_tegrastats_line(line)
    if sysfs_root is not None:
        parsed = _merge_sysfs_observation(
            parsed, capture_jetson_sysfs_observation(sysfs_root)
        )
    return {
        "schema_version": 1,
        "record_type": "tegrastats_sample",
        "sample_index": sample_index,
        "thermal_epoch": thermal_epoch,
        "captured_at_utc": captured_at_utc,
        "captured_at_monotonic_ns": captured_at_monotonic_ns,
        "raw_line_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
        **parsed,
    }


def _validate_timestamped_samples(samples: list[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    previous: int | None = None
    for sample in samples:
        timestamp = sample.get("captured_at_utc")
        monotonic = sample.get("captured_at_monotonic_ns")
        if not isinstance(timestamp, str) or _UTC_RE.fullmatch(timestamp) is None:
            reasons.append("telemetry_utc_timestamp_missing_or_invalid")
            break
        if (
            isinstance(monotonic, bool)
            or not isinstance(monotonic, int)
            or monotonic < 0
        ):
            reasons.append("telemetry_monotonic_timestamp_missing_or_invalid")
            break
        if previous is not None and monotonic <= previous:
            reasons.append("telemetry_monotonic_timestamps_not_strictly_increasing")
            break
        previous = monotonic
    return reasons


def preflight_qualification(
    platform_profile: dict[str, Any], *, operator_lock_asserted: bool
) -> dict[str, Any]:
    """Return a non-final qualification before telemetry has been observed."""

    contract = platform_profile.get("evidence_clock_contract")
    reasons: list[str] = []
    if not operator_lock_asserted:
        reasons.append("operator_clock_lock_assertion_missing")
    if not isinstance(contract, dict):
        reasons.append("expected_clock_contract_missing")
    return {
        "qualification": (
            "pending_telemetry_validation" if not reasons else "exploratory_only"
        ),
        "final": False,
        "reasons": reasons or ["telemetry_not_yet_observed"],
        "operator_lock_asserted": operator_lock_asserted,
    }


def _validate_contract(contract: Any) -> tuple[dict[str, Any] | None, list[str]]:
    if not isinstance(contract, dict):
        return None, ["expected_clock_contract_missing"]
    required = {
        "expected_clocks_mhz",
        "minimum_samples",
        "minimum_clock_sample_coverage",
        "maximum_telemetry_gap_ms",
        "minimum_throttle_status_coverage",
        "require_no_explicit_throttling",
        "require_task_telemetry_join",
    }
    optional = {
        "require_clock_limits_locked",
        "minimum_thermal_trip_margin_celsius",
        "required_power_mode",
        "required_fan_pwm",
        "required_fan_hwmon_name",
        "maximum_preflight_age_seconds",
    }
    if not required.issubset(contract) or not set(contract).issubset(
        required | optional
    ):
        return None, ["expected_clock_contract_schema_invalid"]
    expected = contract["expected_clocks_mhz"]
    if not isinstance(expected, dict) or not expected:
        return None, ["expected_clocks_mhz_missing"]
    for key, bounds in expected.items():
        if key not in _CLOCK_KEYS or not isinstance(bounds, dict):
            return None, ["expected_clock_bounds_invalid"]
        if set(bounds) != {"minimum", "maximum"}:
            return None, ["expected_clock_bounds_invalid"]
        minimum = bounds["minimum"]
        maximum = bounds["maximum"]
        if (
            isinstance(minimum, bool)
            or isinstance(maximum, bool)
            or not isinstance(minimum, (int, float))
            or not isinstance(maximum, (int, float))
            or not math.isfinite(float(minimum))
            or not math.isfinite(float(maximum))
            or float(minimum) < 0.0
            or float(maximum) < float(minimum)
        ):
            return None, ["expected_clock_bounds_invalid"]
    minimum_samples = contract["minimum_samples"]
    coverage = contract["minimum_clock_sample_coverage"]
    maximum_gap = contract["maximum_telemetry_gap_ms"]
    throttle_coverage = contract["minimum_throttle_status_coverage"]
    if (
        isinstance(minimum_samples, bool)
        or not isinstance(minimum_samples, int)
        or minimum_samples <= 0
    ):
        return None, ["minimum_samples_invalid"]
    if (
        isinstance(coverage, bool)
        or not isinstance(coverage, (int, float))
        or not 0.0 < float(coverage) <= 1.0
    ):
        return None, ["minimum_clock_sample_coverage_invalid"]
    if (
        isinstance(maximum_gap, bool)
        or not isinstance(maximum_gap, (int, float))
        or not math.isfinite(float(maximum_gap))
        or float(maximum_gap) <= 0.0
    ):
        return None, ["maximum_telemetry_gap_ms_invalid"]
    if (
        isinstance(throttle_coverage, bool)
        or not isinstance(throttle_coverage, (int, float))
        or not 0.0 < float(throttle_coverage) <= 1.0
    ):
        return None, ["minimum_throttle_status_coverage_invalid"]
    if not isinstance(contract["require_no_explicit_throttling"], bool):
        return None, ["require_no_explicit_throttling_invalid"]
    if not isinstance(contract["require_task_telemetry_join"], bool):
        return None, ["require_task_telemetry_join_invalid"]
    if (
        "require_clock_limits_locked" in contract
        and not isinstance(contract["require_clock_limits_locked"], bool)
    ):
        return None, ["require_clock_limits_locked_invalid"]
    margin = contract.get("minimum_thermal_trip_margin_celsius")
    if (
        margin is not None
        and (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(float(margin))
            or float(margin) < 0.0
        )
    ):
        return None, ["minimum_thermal_trip_margin_celsius_invalid"]
    power_mode = contract.get("required_power_mode")
    if power_mode is not None and (
        not isinstance(power_mode, str) or not power_mode.strip()
    ):
        return None, ["required_power_mode_invalid"]
    fan_pwm = contract.get("required_fan_pwm")
    if fan_pwm is not None and (
        isinstance(fan_pwm, bool)
        or not isinstance(fan_pwm, int)
        or fan_pwm < 0
        or fan_pwm > 255
    ):
        return None, ["required_fan_pwm_invalid"]
    fan_name = contract.get("required_fan_hwmon_name")
    if fan_pwm is not None and (
        not isinstance(fan_name, str) or not fan_name.strip()
    ):
        return None, ["required_fan_hwmon_name_invalid"]
    preflight_age = contract.get("maximum_preflight_age_seconds")
    if preflight_age is not None and (
        isinstance(preflight_age, bool)
        or not isinstance(preflight_age, (int, float))
        or not math.isfinite(float(preflight_age))
        or float(preflight_age) <= 0.0
    ):
        return None, ["maximum_preflight_age_seconds_invalid"]
    return contract, []


def _parse_preflight_utc(value: Any) -> dt.datetime | None:
    if not isinstance(value, str) or _UTC_RE.fullmatch(value) is None:
        return None
    try:
        parsed = dt.datetime.fromisoformat(
            value.removesuffix("Z") + "+00:00"
        )
    except ValueError:
        return None
    return parsed if parsed.tzinfo == dt.timezone.utc else None


def _validate_preflight_record_envelope(
    record: dict[str, Any], command: tuple[str, ...]
) -> list[str]:
    """Validate timestamps, output seals, and executable identity."""

    reasons: list[str] = []
    if (
        record.get("schema_version") != 1
        or record.get("record_type") != "clock_preflight"
    ):
        reasons.append("clock_preflight_record_schema_invalid")

    started_utc = _parse_preflight_utc(record.get("started_at_utc"))
    completed_utc = _parse_preflight_utc(record.get("completed_at_utc"))
    started_ns = record.get("started_at_monotonic_ns")
    completed_ns = record.get("completed_at_monotonic_ns")
    valid_monotonic = all(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
        for value in (started_ns, completed_ns)
    )
    if started_utc is None or completed_utc is None:
        reasons.append("clock_preflight_utc_timestamp_invalid")
    elif completed_utc < started_utc:
        reasons.append("clock_preflight_utc_interval_invalid")
    if not valid_monotonic:
        reasons.append("clock_preflight_monotonic_timestamp_invalid")
    elif completed_ns < started_ns:
        reasons.append("clock_preflight_monotonic_interval_invalid")

    for stream in ("stdout", "stderr"):
        value = record.get(stream)
        digest = record.get(f"{stream}_sha256")
        if (
            not isinstance(value, str)
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or hashlib.sha256(value.encode("utf-8")).hexdigest() != digest
        ):
            reasons.append("clock_preflight_output_digest_mismatch")
    if (
        record.get("stdout_truncated") is not False
        or record.get("stderr_truncated") is not False
    ):
        reasons.append("clock_preflight_output_truncated")

    if command != _SYSFS_SNAPSHOT_COMMAND:
        identity = record.get("executable_identity")
        if not isinstance(identity, dict):
            reasons.append("clock_preflight_executable_identity_missing")
        else:
            try:
                current_identity = _executable_identity(command[0])
            except (OSError, ValueError):
                current_identity = None
            if current_identity is None or identity != current_identity:
                reasons.append("clock_preflight_executable_identity_mismatch")
            if (
                identity.get("requested_path") != command[0]
                or identity.get("resolved_path") != command[0]
                or identity.get("root_owned") is not True
                or identity.get("group_or_world_writable") is not False
            ):
                reasons.append("clock_preflight_executable_untrusted")
        if record.get("executable_identity_stable") is not True:
            reasons.append("clock_preflight_executable_identity_unstable")
    return reasons


def validate_clock_preflight(
    records: Iterable[dict[str, Any]],
    *,
    contract: dict[str, Any] | None = None,
    first_sample_monotonic_ns: int | None = None,
    proc_root: pathlib.Path = pathlib.Path("/proc"),
) -> list[str]:
    """Validate the sealed read-only preflight required by the runner.

    This deliberately validates execution evidence rather than trusting an
    environment assertion.  A future platform contract may narrow the parsed
    clock values further, but it can never promote a run whose fixed clock or
    power-mode query failed, timed out, or had truncated output.
    """

    observed: dict[tuple[str, ...], dict[str, Any]] = {}
    reasons: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            return ["clock_preflight_record_invalid"]
        command = record.get("command")
        if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
            return ["clock_preflight_command_invalid"]
        command_key = tuple(command)
        if command_key in observed:
            reasons.append("clock_preflight_duplicate_command")
            continue
        observed[command_key] = record

    snapshot_command = _SYSFS_SNAPSHOT_COMMAND
    root_command = _JETSON_CLOCKS_COMMAND
    snapshot_mode = snapshot_command in observed
    required = {
        snapshot_command if snapshot_mode else root_command,
        _NVPMODEL_COMMAND,
    }
    if snapshot_mode and root_command in observed:
        required.add(root_command)
    unexpected = set(observed) - required
    if unexpected:
        reasons.append("clock_preflight_unexpected_command")
    for command in sorted(required):
        record = observed.get(command)
        if record is None:
            reasons.append("clock_preflight_command_missing")
            continue
        reasons.extend(_validate_preflight_record_envelope(record, command))
        if record.get("timed_out") is not False:
            reasons.append("clock_preflight_command_timed_out")
        if record.get("returncode") != 0:
            reasons.append("clock_preflight_command_failed")
        if (
            command != snapshot_command
            and record.get("launch_error") is not None
        ):
            reasons.append("clock_preflight_command_launch_error")

    validated_snapshot_contract: dict[str, Any] | None = contract
    if snapshot_mode:
        validated_snapshot_contract, contract_reasons = _validate_contract(
            contract
        )
        reasons.extend(contract_reasons)
        if validated_snapshot_contract is None:
            reasons.append("clock_preflight_snapshot_contract_missing")
        snapshot_record = observed[snapshot_command]
        snapshot = snapshot_record.get("snapshot")
        if (
            snapshot_record.get("schema_version") != 1
            or snapshot_record.get("record_type") != "clock_preflight"
            or not isinstance(snapshot, dict)
            or set(snapshot)
            != {
                "source",
                "boot_id_sha256",
                "sysfs_observation",
                "fan_pwm_observations",
            }
            or snapshot.get("source") != "jetson_readonly_sysfs_v1"
        ):
            reasons.append("clock_preflight_snapshot_schema_invalid")
            snapshot = None
        if snapshot is not None:
            sealed_stdout = json.dumps(
                snapshot,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            if snapshot_record.get("stdout") != sealed_stdout:
                reasons.append("clock_preflight_snapshot_seal_mismatch")

            boot_digest = snapshot.get("boot_id_sha256")
            current_boot_digest = _boot_id_sha256(proc_root)
            if (
                not isinstance(boot_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", boot_digest) is None
                or current_boot_digest is None
            ):
                reasons.append("clock_preflight_boot_id_unavailable")
            elif boot_digest != current_boot_digest:
                reasons.append("clock_preflight_boot_id_mismatch")

            observation = snapshot.get("sysfs_observation")
            if (
                not isinstance(observation, dict)
                or observation.get("source") != "jetson_sysfs_v1"
                or observation.get("source_status") != "complete"
            ):
                reasons.append("clock_preflight_sysfs_snapshot_incomplete")
                observation = None

            if observation is not None and validated_snapshot_contract is not None:
                expected = validated_snapshot_contract["expected_clocks_mhz"]
                all_clocks = observation.get("clock_observations_mhz")
                all_limits = observation.get("clock_limits_mhz")
                for domain, bounds in sorted(expected.items()):
                    currents = (
                        all_clocks.get(domain)
                        if isinstance(all_clocks, dict)
                        else None
                    )
                    limits = (
                        all_limits.get(domain)
                        if isinstance(all_limits, dict)
                        else None
                    )
                    minima = (
                        limits.get("minimum")
                        if isinstance(limits, dict)
                        else None
                    )
                    maxima = (
                        limits.get("maximum")
                        if isinstance(limits, dict)
                        else None
                    )
                    vectors = (currents, minima, maxima)
                    valid_vectors = all(
                        isinstance(values, list)
                        and bool(values)
                        and all(
                            isinstance(value, (int, float))
                            and not isinstance(value, bool)
                            and math.isfinite(float(value))
                            for value in values
                        )
                        for values in vectors
                    )
                    if not valid_vectors:
                        reasons.append(
                            f"clock_preflight_{domain}_snapshot_missing"
                        )
                        continue
                    assert isinstance(currents, list)
                    assert isinstance(minima, list)
                    assert isinstance(maxima, list)
                    numeric_currents = [float(value) for value in currents]
                    numeric_minima = [float(value) for value in minima]
                    numeric_maxima = [float(value) for value in maxima]
                    if not (
                        len(numeric_currents)
                        == len(numeric_minima)
                        == len(numeric_maxima)
                    ) or any(
                        current != minimum or minimum != maximum
                        for current, minimum, maximum in zip(
                            numeric_currents,
                            numeric_minima,
                            numeric_maxima,
                        )
                    ):
                        reasons.append(
                            f"clock_preflight_{domain}_limits_not_locked"
                        )
                    lower = float(bounds["minimum"])
                    upper = float(bounds["maximum"])
                    if any(
                        value < lower or value > upper
                        for values in (
                            numeric_currents,
                            numeric_minima,
                            numeric_maxima,
                        )
                        for value in values
                    ):
                        reasons.append(
                            f"clock_preflight_{domain}_out_of_expected_range"
                        )

                thermal = observation.get("thermal_trip_observation")
                signals = (
                    thermal.get("signals")
                    if isinstance(thermal, dict)
                    else None
                )
                valid_signals = (
                    isinstance(signals, list)
                    and bool(signals)
                    and all(
                        isinstance(signal, dict)
                        and set(signal)
                        == {
                            "name",
                            "value",
                            "temperature_celsius",
                            "threshold_celsius",
                            "margin_celsius",
                        }
                        and isinstance(signal.get("name"), str)
                        and bool(signal["name"])
                        and signal.get("value") == "off"
                        and all(
                            isinstance(signal.get(field), (int, float))
                            and not isinstance(signal.get(field), bool)
                            and math.isfinite(float(signal[field]))
                            for field in (
                                "temperature_celsius",
                                "threshold_celsius",
                                "margin_celsius",
                            )
                        )
                        and float(signal["margin_celsius"]) > 0.0
                        and math.isclose(
                            float(signal["threshold_celsius"])
                            - float(signal["temperature_celsius"]),
                            float(signal["margin_celsius"]),
                            rel_tol=0.0,
                            abs_tol=1.0e-9,
                        )
                        for signal in signals
                    )
                )
                if (
                    not isinstance(thermal, dict)
                    or thermal.get("status") != "clear"
                    or not valid_signals
                ):
                    reasons.append(
                        "clock_preflight_thermal_status_not_clear"
                    )
                reported_margin = (
                    thermal.get("minimum_margin_celsius")
                    if isinstance(thermal, dict)
                    else None
                )
                computed_margin = (
                    min(float(signal["margin_celsius"]) for signal in signals)
                    if valid_signals
                    else None
                )
                if (
                    isinstance(reported_margin, bool)
                    or not isinstance(reported_margin, (int, float))
                    or not math.isfinite(float(reported_margin))
                    or computed_margin is None
                    or not math.isclose(
                        float(reported_margin),
                        computed_margin,
                        rel_tol=0.0,
                        abs_tol=1.0e-9,
                    )
                ):
                    reasons.append(
                        "clock_preflight_thermal_margin_inconsistent"
                    )
                required_margin = validated_snapshot_contract.get(
                    "minimum_thermal_trip_margin_celsius"
                )
                if required_margin is not None:
                    if (
                        isinstance(reported_margin, bool)
                        or not isinstance(reported_margin, (int, float))
                        or not math.isfinite(float(reported_margin))
                    ):
                        reasons.append(
                            "clock_preflight_thermal_margin_missing"
                        )
                    elif float(reported_margin) < float(required_margin):
                        reasons.append(
                            "clock_preflight_thermal_margin_insufficient"
                        )

            if validated_snapshot_contract is not None:
                required_fan_pwm = validated_snapshot_contract.get(
                    "required_fan_pwm"
                )
                if required_fan_pwm is not None:
                    fans = snapshot.get("fan_pwm_observations")
                    valid_fans = (
                        isinstance(fans, list)
                        and bool(fans)
                        and all(
                            isinstance(fan, dict)
                            and set(fan)
                            == {"hwmon_name", "sysfs_path", "pwm"}
                            and isinstance(fan.get("hwmon_name"), str)
                            and bool(fan["hwmon_name"])
                            and isinstance(fan.get("sysfs_path"), str)
                            and re.fullmatch(
                                r"class/hwmon/hwmon[0-9]+/pwm1",
                                fan["sysfs_path"],
                            )
                            is not None
                            and isinstance(fan.get("pwm"), int)
                            and not isinstance(fan.get("pwm"), bool)
                            and 0 <= fan["pwm"] <= 255
                            for fan in fans
                        )
                        and len(
                            {
                                (fan["hwmon_name"], fan["sysfs_path"])
                                for fan in fans
                            }
                        )
                        == len(fans)
                    )
                    if not valid_fans:
                        reasons.append("clock_preflight_fan_pwm_missing")
                    else:
                        required_fan_name = str(
                            validated_snapshot_contract[
                                "required_fan_hwmon_name"
                            ]
                        )
                        matching_fans = [
                            fan
                            for fan in fans
                            if fan["hwmon_name"] == required_fan_name
                        ]
                        if not matching_fans:
                            reasons.append(
                                "clock_preflight_fan_identity_mismatch"
                            )
                        elif any(
                            fan["pwm"] != int(required_fan_pwm)
                            for fan in matching_fans
                        ):
                            reasons.append(
                                "clock_preflight_fan_pwm_mismatch"
                            )

    if contract is not None:
        required_power_mode = contract.get("required_power_mode")
        if required_power_mode is not None:
            power_record = observed.get(_NVPMODEL_COMMAND, {})
            outputs = str(power_record.get("stdout", ""))
            modes = re.findall(
                r"\bNV Power Mode:\s*([^\s]+)", outputs, re.IGNORECASE
            )
            if not modes:
                reasons.append("clock_preflight_power_mode_missing")
            elif any(
                mode.casefold() != str(required_power_mode).casefold()
                for mode in modes
            ):
                reasons.append("clock_preflight_power_mode_mismatch")
        required_fan_pwm = contract.get("required_fan_pwm")
        if required_fan_pwm is not None and not snapshot_mode:
            outputs = "\n".join(
                str(record.get("stdout", "")) for record in observed.values()
            )
            pwm_values = [
                int(value)
                for value in re.findall(
                    r"(?:^|[^A-Za-z0-9])(?:hwmon\d+_)?pwm1=(\d+)\b",
                    outputs,
                )
            ]
            if not pwm_values:
                reasons.append("clock_preflight_fan_pwm_missing")
            elif any(value != int(required_fan_pwm) for value in pwm_values):
                reasons.append("clock_preflight_fan_pwm_mismatch")

        maximum_age = contract.get("maximum_preflight_age_seconds")
        if maximum_age is not None:
            completed = [
                record.get("completed_at_monotonic_ns")
                for command, record in observed.items()
                if command in required
            ]
            if (
                first_sample_monotonic_ns is None
                or isinstance(first_sample_monotonic_ns, bool)
                or not isinstance(first_sample_monotonic_ns, int)
                or not completed
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in completed
                )
            ):
                reasons.append("clock_preflight_freshness_unavailable")
            else:
                if max(completed) > first_sample_monotonic_ns:
                    reasons.append("clock_preflight_after_telemetry")
                age_ns = first_sample_monotonic_ns - min(completed)
                if age_ns > float(maximum_age) * 1_000_000_000.0:
                    reasons.append("clock_preflight_too_old")
    return list(dict.fromkeys(reasons))


def evaluate_claim_qualification(
    platform_profile: dict[str, Any],
    *,
    operator_lock_asserted: bool,
    samples: Iterable[dict[str, Any]],
    task_joins: Iterable[dict[str, Any]],
    clock_preflight_records: Iterable[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate claim eligibility from sealed, timestamped observations."""

    sample_list = [
        sample
        for sample in samples
        if sample.get("record_type") == "tegrastats_sample"
    ]
    joins = list(task_joins)
    reasons: list[str] = []
    if not operator_lock_asserted:
        reasons.append("operator_clock_lock_assertion_missing")
    contract, contract_reasons = _validate_contract(
        platform_profile.get("evidence_clock_contract")
    )
    reasons.extend(contract_reasons)
    reasons.extend(_validate_timestamped_samples(sample_list))
    if clock_preflight_records is not None:
        first_sample_monotonic_ns = min(
            (
                sample["captured_at_monotonic_ns"]
                for sample in sample_list
                if isinstance(sample.get("captured_at_monotonic_ns"), int)
                and not isinstance(sample.get("captured_at_monotonic_ns"), bool)
            ),
            default=None,
        )
        reasons.extend(
            validate_clock_preflight(
                clock_preflight_records,
                contract=contract,
                first_sample_monotonic_ns=first_sample_monotonic_ns,
            )
        )

    observation_summary: dict[str, Any] = {
        "timestamped_samples": len(sample_list),
        "expected_clock_coverage": {},
        "clock_limit_coverage": {},
        "maximum_observed_gap_ms": None,
        "minimum_thermal_trip_margin_celsius": None,
        "explicit_throttle_samples": 0,
        "throttle_status_samples": 0,
        "throttle_status_coverage": 0.0,
        "joined_tasks": len(joins),
        "uncovered_tasks": sum(
            join.get("telemetry_join_status") != "covered" for join in joins
        ),
    }
    if contract is not None:
        minimum_samples = int(contract["minimum_samples"])
        if len(sample_list) < minimum_samples:
            reasons.append("insufficient_telemetry_samples")

        samples_by_epoch: dict[int, list[int]] = {}
        for sample in sample_list:
            epoch = sample.get("thermal_epoch")
            monotonic = sample.get("captured_at_monotonic_ns")
            if (
                isinstance(epoch, int)
                and not isinstance(epoch, bool)
                and isinstance(monotonic, int)
                and not isinstance(monotonic, bool)
            ):
                samples_by_epoch.setdefault(epoch, []).append(monotonic)
        gaps_ms = [
            (right - left) / 1_000_000.0
            for values in samples_by_epoch.values()
            for left, right in zip(values, values[1:])
        ]
        if gaps_ms:
            observation_summary["maximum_observed_gap_ms"] = max(gaps_ms)
            if max(gaps_ms) > float(contract["maximum_telemetry_gap_ms"]):
                reasons.append("telemetry_gap_exceeded")
        elif any(len(values) >= 2 for values in samples_by_epoch.values()):
            reasons.append("telemetry_gap_unavailable")

        required_coverage = float(contract["minimum_clock_sample_coverage"])
        expected = contract["expected_clocks_mhz"]
        for key, bounds in sorted(expected.items()):
            observations: list[float] = []
            covered_samples = 0
            out_of_range = False
            for sample in sample_list:
                clocks = sample.get("clock_observations_mhz")
                values = clocks.get(key) if isinstance(clocks, dict) else None
                if not isinstance(values, list) or not values:
                    continue
                numeric = [
                    float(value)
                    for value in values
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                ]
                if not numeric:
                    continue
                covered_samples += 1
                observations.extend(numeric)
                out_of_range = out_of_range or any(
                    value < float(bounds["minimum"])
                    or value > float(bounds["maximum"])
                    for value in numeric
                )
            coverage = (
                covered_samples / len(sample_list) if sample_list else 0.0
            )
            observation_summary["expected_clock_coverage"][key] = {
                "samples": covered_samples,
                "fraction": coverage,
                "minimum_observed_mhz": min(observations)
                if observations
                else None,
                "maximum_observed_mhz": max(observations)
                if observations
                else None,
                "expected_minimum_mhz": float(bounds["minimum"]),
                "expected_maximum_mhz": float(bounds["maximum"]),
            }
            if coverage < required_coverage:
                reasons.append(f"{key}_clock_coverage_insufficient")
            if out_of_range:
                reasons.append(f"{key}_clock_out_of_expected_range")

            if bool(contract.get("require_clock_limits_locked", False)):
                limit_samples = 0
                unlocked = False
                minimum_limits: list[float] = []
                maximum_limits: list[float] = []
                for sample in sample_list:
                    all_limits = sample.get("clock_limits_mhz")
                    limits = (
                        all_limits.get(key)
                        if isinstance(all_limits, dict)
                        else None
                    )
                    if not isinstance(limits, dict):
                        continue
                    minima = limits.get("minimum")
                    maxima = limits.get("maximum")
                    if (
                        not isinstance(minima, list)
                        or not isinstance(maxima, list)
                        or not minima
                        or not maxima
                    ):
                        continue
                    numeric_minima = [
                        float(value)
                        for value in minima
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    ]
                    numeric_maxima = [
                        float(value)
                        for value in maxima
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(float(value))
                    ]
                    if (
                        len(numeric_minima) != len(minima)
                        or len(numeric_maxima) != len(maxima)
                    ):
                        continue
                    limit_samples += 1
                    minimum_limits.extend(numeric_minima)
                    maximum_limits.extend(numeric_maxima)
                    unlocked = unlocked or (
                        len(numeric_minima) != len(numeric_maxima)
                        or any(
                            minimum != maximum
                            for minimum, maximum in zip(
                                numeric_minima, numeric_maxima
                            )
                        )
                    )
                limit_coverage = (
                    limit_samples / len(sample_list) if sample_list else 0.0
                )
                observation_summary["clock_limit_coverage"][key] = {
                    "samples": limit_samples,
                    "fraction": limit_coverage,
                    "minimum_limit_observed_mhz": (
                        min(minimum_limits) if minimum_limits else None
                    ),
                    "maximum_limit_observed_mhz": (
                        max(maximum_limits) if maximum_limits else None
                    ),
                }
                if limit_coverage < required_coverage:
                    reasons.append(f"{key}_clock_limit_coverage_insufficient")
                if unlocked:
                    reasons.append(f"{key}_clock_limits_not_locked")

        throttle_samples = sum(
            isinstance(sample.get("throttle_observation"), dict)
            and sample["throttle_observation"].get("status") == "asserted"
            for sample in sample_list
        )
        throttle_status_samples = sum(
            isinstance(sample.get("throttle_observation"), dict)
            and sample["throttle_observation"].get("status")
            in {"clear", "asserted"}
            for sample in sample_list
        )
        throttle_status_coverage = (
            throttle_status_samples / len(sample_list)
            if sample_list
            else 0.0
        )
        observation_summary["explicit_throttle_samples"] = throttle_samples
        observation_summary["throttle_status_samples"] = (
            throttle_status_samples
        )
        observation_summary["throttle_status_coverage"] = (
            throttle_status_coverage
        )
        if throttle_status_coverage < float(
            contract["minimum_throttle_status_coverage"]
        ):
            reasons.append("throttle_status_coverage_insufficient")
        if (
            bool(contract["require_no_explicit_throttling"])
            and throttle_samples > 0
        ):
            reasons.append("explicit_throttling_observed")
        required_margin = contract.get(
            "minimum_thermal_trip_margin_celsius"
        )
        if required_margin is not None:
            margins: list[float] = []
            for sample in sample_list:
                sysfs = sample.get("jetson_sysfs_observation")
                trip = (
                    sysfs.get("thermal_trip_observation")
                    if isinstance(sysfs, dict)
                    else None
                )
                margin = (
                    trip.get("minimum_margin_celsius")
                    if isinstance(trip, dict)
                    else None
                )
                if (
                    isinstance(margin, (int, float))
                    and not isinstance(margin, bool)
                    and math.isfinite(float(margin))
                ):
                    margins.append(float(margin))
            observation_summary[
                "minimum_thermal_trip_margin_celsius"
            ] = min(margins) if margins else None
            margin_coverage = (
                len(margins) / len(sample_list) if sample_list else 0.0
            )
            if margin_coverage < required_coverage:
                reasons.append("thermal_trip_margin_coverage_insufficient")
            elif min(margins) < float(required_margin):
                reasons.append("thermal_trip_margin_insufficient")
        if bool(contract["require_task_telemetry_join"]):
            if not joins:
                reasons.append("task_telemetry_join_missing")
            elif any(
                join.get("telemetry_join_status") != "covered"
                for join in joins
            ):
                reasons.append("task_telemetry_join_incomplete")

    reasons = list(dict.fromkeys(reasons))
    return {
        "qualification": "claim_eligible" if not reasons else "exploratory_only",
        "final": True,
        "reasons": reasons,
        "operator_lock_asserted": operator_lock_asserted,
        "contract_present": contract is not None,
        "clock_preflight_checked": clock_preflight_records is not None,
        "observations": observation_summary,
    }


def join_tasks_to_samples(
    tasks: Iterable[dict[str, Any]],
    samples: Iterable[dict[str, Any]],
    *,
    sampling_interval_ms: int,
) -> list[dict[str, Any]]:
    """Join timed task intervals to samples from the same thermal epoch."""

    if sampling_interval_ms < 100 or sampling_interval_ms > 200:
        raise ValueError("sampling_interval_ms must be in [100, 200]")
    sample_list = [
        sample
        for sample in samples
        if sample.get("record_type") == "tegrastats_sample"
        and isinstance(sample.get("captured_at_monotonic_ns"), int)
        and not isinstance(sample.get("captured_at_monotonic_ns"), bool)
    ]
    by_epoch: dict[int, list[dict[str, Any]]] = {}
    for sample in sample_list:
        epoch = sample.get("thermal_epoch")
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            by_epoch.setdefault(epoch, []).append(sample)
    for epoch_samples in by_epoch.values():
        epoch_samples.sort(key=lambda value: value["captured_at_monotonic_ns"])

    maximum_bracket_gap_ns = sampling_interval_ms * 2 * 1_000_000
    joins: list[dict[str, Any]] = []
    for task in tasks:
        task_id = task.get("task_id")
        epoch = task.get("thermal_epoch")
        start = task.get("started_at_monotonic_ns")
        end = task.get("completed_at_monotonic_ns")
        if (
            not isinstance(task_id, str)
            or isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start < 0
            or end < start
        ):
            raise ValueError("invalid task interval")
        candidates = by_epoch.get(epoch, [])
        within = [
            sample
            for sample in candidates
            if start <= sample["captured_at_monotonic_ns"] <= end
        ]
        before = next(
            (
                sample
                for sample in reversed(candidates)
                if sample["captured_at_monotonic_ns"] < start
            ),
            None,
        )
        after = next(
            (
                sample
                for sample in candidates
                if sample["captured_at_monotonic_ns"] > end
            ),
            None,
        )
        before_gap = (
            start - int(before["captured_at_monotonic_ns"])
            if before is not None
            else None
        )
        after_gap = (
            int(after["captured_at_monotonic_ns"]) - end
            if after is not None
            else None
        )
        bracketed = (
            before_gap is not None
            and after_gap is not None
            and before_gap <= maximum_bracket_gap_ns
            and after_gap <= maximum_bracket_gap_ns
        )
        covered = bool(within) or bracketed
        joins.append(
            {
                "schema_version": 1,
                "task_id": task_id,
                "thermal_epoch": epoch,
                "task_started_at_utc": task.get("started_at_utc"),
                "task_completed_at_utc": task.get("completed_at_utc"),
                "task_started_at_monotonic_ns": start,
                "task_completed_at_monotonic_ns": end,
                "sample_indexes_within_task": [
                    sample["sample_index"] for sample in within
                ],
                "nearest_sample_before_index": (
                    before["sample_index"] if before is not None else None
                ),
                "nearest_sample_after_index": (
                    after["sample_index"] if after is not None else None
                ),
                "nearest_sample_before_gap_ns": before_gap,
                "nearest_sample_after_gap_ns": after_gap,
                "maximum_bracket_gap_ns": maximum_bracket_gap_ns,
                "telemetry_join_status": "covered" if covered else "uncovered",
                "coverage_method": (
                    "within_task"
                    if within
                    else ("bounded_bracket" if bracketed else "none")
                ),
            }
        )
    return joins


@dataclass
class TegrastatsCapture:
    """Own a tegrastats process and timestamp its output in a reader thread."""

    process: subprocess.Popen[str] | None
    reader: threading.Thread | None
    raw_stream: TextIO
    parsed_stream: TextIO
    unavailable: bool = False

    @classmethod
    def start(
        cls,
        *,
        raw_path: pathlib.Path,
        parsed_path: pathlib.Path,
        interval_ms: int,
        thermal_epoch: int,
        executable: str = "tegrastats",
        sysfs_root: pathlib.Path | None = pathlib.Path("/sys"),
    ) -> "TegrastatsCapture":
        if interval_ms < 100 or interval_ms > 200:
            raise ValueError("tegrastats interval must be in [100, 200] ms")
        raw_stream = raw_path.open("w", encoding="utf-8")
        parsed_stream = parsed_path.open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                [executable, "--interval", str(interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except (FileNotFoundError, OSError, PermissionError) as error:
            timestamp = utc_now()
            monotonic = time.monotonic_ns()
            raw_stream.write(f"{timestamp}\t{monotonic}\tcollector unavailable: {error}\n")
            parsed_stream.write(
                json.dumps(
                    {
                        "schema_version": 1,
                        "record_type": "collector_status",
                        "thermal_epoch": thermal_epoch,
                        "captured_at_utc": timestamp,
                        "captured_at_monotonic_ns": monotonic,
                        "status": "unavailable",
                        "error": f"{type(error).__name__}: {error}",
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
            raw_stream.flush()
            parsed_stream.flush()
            return cls(None, None, raw_stream, parsed_stream, unavailable=True)

        assert process.stdout is not None

        def consume() -> None:
            sample_index = 0
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                captured_at_utc = utc_now()
                captured_at_monotonic_ns = time.monotonic_ns()
                raw_stream.write(
                    f"{captured_at_utc}\t{captured_at_monotonic_ns}\t{line}\n"
                )
                record = make_telemetry_record(
                    line,
                    sample_index=sample_index,
                    thermal_epoch=thermal_epoch,
                    captured_at_utc=captured_at_utc,
                    captured_at_monotonic_ns=captured_at_monotonic_ns,
                    sysfs_root=sysfs_root,
                )
                parsed_stream.write(
                    json.dumps(
                        record,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                raw_stream.flush()
                parsed_stream.flush()
                sample_index += 1

        reader = threading.Thread(
            target=consume,
            name=f"tegrastats-reader-{thermal_epoch}",
            daemon=True,
        )
        reader.start()
        return cls(process, reader, raw_stream, parsed_stream)

    def stop(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5.0)
        if self.reader is not None:
            self.reader.join(timeout=5.0)
            if self.reader.is_alive():
                raise RuntimeError("tegrastats reader did not terminate")
        if self.process is not None and self.process.stdout is not None:
            self.process.stdout.close()
        for stream in (self.raw_stream, self.parsed_stream):
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
