#!/usr/bin/env python3
"""Capture the two fixed root-only Jetson clock queries for a user campaign.

This helper deliberately accepts no command string and no credential.  Run it
from an already authenticated root shell, then pass the resulting read-only
JSON file to ``run_paper_a_confirmation.py --clock-preflight``.  The benchmark
itself continues as the unprivileged user.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import tempfile
from typing import Any

from jetson_telemetry import (
    capture_clock_preflight,
    utc_now,
    validate_clock_preflight,
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def boot_id_digest() -> str | None:
    try:
        value = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
    except (FileNotFoundError, OSError, PermissionError, UnicodeError):
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_new_json(path: pathlib.Path, value: Any, *, replace: bool) -> None:
    path = path.absolute()
    if path.exists() and not replace:
        raise FileExistsError(f"refusing to replace existing preflight: {path}")
    if path.is_symlink():
        raise ValueError("refusing symlink preflight target")
    path.parent.mkdir(parents=True, exist_ok=True)
    path = path.parent.resolve() / path.name
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = pathlib.Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o644)
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            if path.is_symlink():
                raise ValueError("refusing symlink preflight target")
            os.replace(temporary, path)
        else:
            # link(2) is the portable same-filesystem no-clobber publication
            # primitive: a concurrent creator wins with EEXIST rather than
            # being overwritten between an exists() check and rename().
            os.link(temporary, path, follow_symlinks=False)
            temporary.unlink()
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise PermissionError(
            "capture must run in an already authenticated root shell"
        )
    records = [
        capture_clock_preflight(["/usr/bin/jetson_clocks", "--show"]),
        capture_clock_preflight(["/usr/sbin/nvpmodel", "-q"]),
    ]
    reasons = validate_clock_preflight(records)
    payload = {
        "schema_version": 1,
        "record_type": "jetson_root_clock_preflight",
        "captured_at_utc": utc_now(),
        "captured_by_euid": os.geteuid(),
        "boot_id_sha256": boot_id_digest(),
        "status": "PASS" if not reasons else "FAIL",
        "validation_reasons": reasons,
        "records": records,
    }
    write_new_json(args.output, payload, replace=args.replace)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(args.output.resolve()),
                "reasons": reasons,
            },
            sort_keys=True,
        )
    )
    return 0 if not reasons else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, PermissionError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=__import__("sys").stderr)
        raise SystemExit(1)
