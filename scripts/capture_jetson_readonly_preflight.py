#!/usr/bin/env python3
"""Capture a contract-checked Jetson preflight without root credentials.

The helper accepts no command string and performs no writes to sysfs.  It
captures the fixed ``nvpmodel -q`` query together with a read-only sysfs/procfs
snapshot, validates both against the selected platform contract, and atomically
seals the result for a benchmark runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import sys
import time
from typing import Any

import capture_jetson_preflight as writer_module
import jetson_telemetry as telemetry_module
from capture_jetson_preflight import canonical_bytes, write_new_json
from jetson_telemetry import (
    capture_clock_preflight,
    capture_readonly_clock_snapshot,
    utc_now,
    validate_clock_preflight,
)


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_platform(path: pathlib.Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("platform profile must be a JSON object")
    contract = value.get("evidence_clock_contract")
    if not isinstance(contract, dict):
        raise ValueError("platform profile has no evidence_clock_contract")
    return value


def capture_payload(
    platform_path: pathlib.Path,
    *,
    sysfs_root: pathlib.Path = pathlib.Path("/sys"),
    proc_root: pathlib.Path = pathlib.Path("/proc"),
) -> dict[str, Any]:
    """Capture and validate one immutable, boot-bound preflight payload."""

    profile = _load_platform(platform_path)
    contract = profile["evidence_clock_contract"]
    records = [
        capture_readonly_clock_snapshot(
            sysfs_root=sysfs_root, proc_root=proc_root
        ),
        capture_clock_preflight(["/usr/sbin/nvpmodel", "-q"]),
    ]
    reasons = validate_clock_preflight(
        records,
        contract=contract,
        first_sample_monotonic_ns=time.monotonic_ns(),
        proc_root=proc_root,
    )
    script_path = pathlib.Path(__file__).resolve()
    telemetry_path = pathlib.Path(telemetry_module.__file__).resolve()
    writer_path = pathlib.Path(writer_module.__file__).resolve()
    python_path = pathlib.Path(sys.executable).resolve(strict=True)
    return {
        "schema_version": 1,
        "record_type": "jetson_readonly_clock_preflight",
        "captured_at_utc": utc_now(),
        "captured_by_euid": os.geteuid(),
        "platform": profile.get("platform"),
        "platform_profile_sha256": hashlib.sha256(
            canonical_bytes(profile)
        ).hexdigest(),
        "capture_script_sha256": hashlib.sha256(
            script_path.read_bytes()
        ).hexdigest(),
        "evidence_module_sha256": {
            "jetson_telemetry": _sha256_file(telemetry_path),
            "capture_jetson_preflight": _sha256_file(writer_path),
        },
        "python_runtime": {
            "executable": str(python_path),
            "executable_sha256": _sha256_file(python_path),
            "version": platform.python_version(),
        },
        "boot_id_sha256": records[0]["snapshot"]["boot_id_sha256"],
        "status": "PASS" if not reasons else "FAIL",
        "validation_reasons": reasons,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    payload = capture_payload(args.platform)
    write_new_json(args.output, payload, replace=args.replace)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(args.output.resolve()),
                "reasons": payload["validation_reasons"],
            },
            sort_keys=True,
        )
    )
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=__import__("sys").stderr)
        raise SystemExit(1)
