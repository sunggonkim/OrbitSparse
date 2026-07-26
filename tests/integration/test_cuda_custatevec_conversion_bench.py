#!/usr/bin/env python3
"""Smoke-test the measured CUDA-to-cuStateVec conversion boundary."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run_case(binary: Path, precision: str, density: str) -> None:
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "CTEST-SMOKE"
    completed = subprocess.run(
        [
            str(binary),
            "--qubits",
            "4",
            "--block-bits",
            "2",
            "--density",
            density,
            "--precision",
            precision,
            "--warmup",
            "1",
            "--iterations",
            "2",
            "--seed",
            "41",
        ],
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    if completed.returncode == 77:
        raise SystemExit(77)
    require(completed.returncode == 0, completed.stderr)
    records = [
        json.loads(line)
        for line in completed.stdout.splitlines()
        if line.strip()
    ]
    require(len(records) == 2, "smoke run did not emit two measured rows")
    state_digest: str | None = None
    for iteration, record in enumerate(records):
        require(
            record["schema_version"] == 1
            and record["record_type"]
            == "cuda_custatevec_conversion_raw"
            and record["benchmark"] == "cuda_custatevec_conversion",
            "conversion record identity is incomplete",
        )
        require(
            record["source_backend"] == "block_sparse_cuda"
            and record["destination_backend"] == "dense_cuquantum"
            and record["implementation_variant"] == "host_staged_exact",
            "conversion backend pair or implementation is wrong",
        )
        require(
            record["qubits"] == 4
            and record["block_bits"] == 2
            and record["precision"] == precision
            and record["iteration"] == iteration
            and record["warmup_iterations"] == 1
            and record["measured_iterations"] == 2
            and record["production_protocol"] is False,
            "smoke protocol or geometry was not recorded",
        )
        require(
            record["elapsed_ns"] > 0.0
            and record["host_staging_bytes"] == 16 * 16
            and record["dense_payload_bytes"]
            == 16 * (8 if precision == "fp32" else 16)
            and record["estimated_transfer_bytes"] > 0,
            "conversion timing or byte accounting is invalid",
        )
        require(
            record["external_diagonal_support_fast_path"] is True
            and record["sorted_inverse_publication_fast_path"] is True,
            "conversion calibration row omitted an exact sparse policy",
        )
        digests = {
            record["source_state_digest"],
            record["sparse_export_state_digest"],
            record["dense_import_state_digest"],
        }
        require(
            len(digests) == 1
            and record["state_digest_verified"] is True
            and re.fullmatch(r"fnv1a64:[0-9a-f]{16}", next(iter(digests)))
            is not None,
            "host-staged conversion did not preserve the state digest",
        )
        if state_digest is None:
            state_digest = next(iter(digests))
        require(
            next(iter(digests)) == state_digest,
            "fixed source state changed between measured iterations",
        )
        require(
            isinstance(record["device"], str)
            and bool(record["device"])
            and isinstance(record["hostname"], str)
            and bool(record["hostname"])
            and record["cuda_runtime_version"] > 0
            and record["cuda_driver_version"] > 0
            and isinstance(record["compute_capability"], str)
            and bool(record["compute_capability"])
            and record["compiled_cuda_architectures"] != "unknown"
            and record["custatevec_version"] != "unknown"
            and record["benchmark_build_fingerprint"] != "unknown"
            and record["power_profile"] == "CTEST-SMOKE",
            "platform/build provenance is incomplete",
        )


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError(
            "usage: test_cuda_custatevec_conversion_bench.py BINARY"
        )
    binary = Path(sys.argv[1]).resolve()
    require(binary.is_file(), f"missing benchmark binary: {binary}")
    run_case(binary, "fp32", "0.5")
    run_case(binary, "fp64", "1.0")
    print("CUDA/cuStateVec conversion benchmark smoke test passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        print(
            f"test_cuda_custatevec_conversion_bench.py: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
