#!/usr/bin/env python3
"""Capture a reproducible Nsight Systems CUDA-gate profile artifact.

Profiles are implementation diagnostics, not performance claims.  This tool
therefore records the exact benchmark argv, both raw Nsight CSV reports, their
hashes, and the extracted exact-block-classifier aggregate in one directory.
It never marks an artifact claim-qualified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=path.parent,
                                     prefix=f".{path.name}.") as temporary:
        temporary.write(canonical_bytes(value) + b"\n")
        temporary.flush()
        name = Path(temporary.name)
    name.replace(path)


def run(command: list[str], output: Path) -> None:
    completed = subprocess.run(command, check=False, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output.write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}")


def parse_kernel_family(
    report: Path, family: str
) -> dict[str, float | int] | None:
    rows = list(csv.reader(report.read_text(encoding="utf-8").splitlines()))
    header_index = next((index for index, row in enumerate(rows)
                         if row and row[0] == "Time (%)"), None)
    if header_index is None:
        raise ValueError("Nsight kernel report lacks CSV header")
    header = rows[header_index]
    index = {name: position for position, name in enumerate(header)}
    required = {"Total Time (ns)", "Instances", "Avg (ns)", "Name"}
    if not required.issubset(index):
        raise ValueError("Nsight kernel report lacks required columns")
    matches = [
        row
        for row in rows[header_index + 1 :]
        if len(row) == len(header) and family in row[index["Name"]]
    ]
    if not matches:
        return None
    total_ns = sum(float(row[index["Total Time (ns)"]]) for row in matches)
    instances = sum(int(row[index["Instances"]]) for row in matches)
    return {
        "total_ns": total_ns,
        "instances": instances,
        "average_ns": total_ns / instances,
        "symbol_rows": len(matches),
    }


def parse_kernel_total(report: Path) -> float:
    rows = list(csv.reader(report.read_text(encoding="utf-8").splitlines()))
    header_index = next((index for index, row in enumerate(rows)
                         if row and row[0] == "Time (%)"), None)
    if header_index is None:
        raise ValueError("Nsight kernel report lacks CSV header")
    header = rows[header_index]
    try:
        total_index = header.index("Total Time (ns)")
    except ValueError as error:
        raise ValueError(
            "Nsight kernel report lacks Total Time (ns)"
        ) from error
    return sum(
        float(row[total_index])
        for row in rows[header_index + 1 :]
        if len(row) == len(header)
    )


def parse_api_family(
    report: Path, family: str
) -> dict[str, float | int] | None:
    rows = list(csv.reader(report.read_text(encoding="utf-8").splitlines()))
    header_index = next((index for index, row in enumerate(rows)
                         if row and row[0] == "Time (%)"), None)
    if header_index is None:
        raise ValueError("Nsight API report lacks CSV header")
    header = rows[header_index]
    index = {name: position for position, name in enumerate(header)}
    required = {"Total Time (ns)", "Num Calls", "Avg (ns)", "Name"}
    if not required.issubset(index):
        raise ValueError("Nsight API report lacks required columns")
    matches = [
        row
        for row in rows[header_index + 1 :]
        if len(row) == len(header) and family in row[index["Name"]]
    ]
    if not matches:
        return None
    total_ns = sum(float(row[index["Total Time (ns)"]]) for row in matches)
    calls = sum(int(row[index["Num Calls"]]) for row in matches)
    return {
        "total_ns": total_ns,
        "calls": calls,
        "average_ns": total_ns / calls,
        "symbol_rows": len(matches),
    }


def parse_api_total(report: Path) -> float:
    rows = list(csv.reader(report.read_text(encoding="utf-8").splitlines()))
    header_index = next((index for index, row in enumerate(rows)
                         if row and row[0] == "Time (%)"), None)
    if header_index is None:
        raise ValueError("Nsight API report lacks CSV header")
    header = rows[header_index]
    try:
        total_index = header.index("Total Time (ns)")
    except ValueError as error:
        raise ValueError(
            "Nsight API report lacks Total Time (ns)"
        ) from error
    return sum(
        float(row[total_index])
        for row in rows[header_index + 1 :]
        if len(row) == len(header)
    )


def with_kernel_fraction(
    aggregate: dict[str, float | int] | None, total_ns: float
) -> dict[str, float | int] | None:
    if aggregate is None:
        return None
    if total_ns <= 0.0:
        raise ValueError("Nsight kernel total must be positive")
    return {
        **aggregate,
        "fraction_of_kernel_time": float(aggregate["total_ns"]) / total_ns,
    }


def with_api_fraction(
    aggregate: dict[str, float | int] | None, total_ns: float
) -> dict[str, float | int] | None:
    if aggregate is None:
        return None
    if total_ns <= 0.0:
        raise ValueError("Nsight API total must be positive")
    return {
        **aggregate,
        "fraction_of_api_time": float(aggregate["total_ns"]) / total_ns,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-bench", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("benchmark_args", nargs=argparse.REMAINDER,
                        help="arguments after '--' are passed to cuda_gate_bench")
    args = parser.parse_args()
    if args.benchmark_args and args.benchmark_args[0] == "--":
        args.benchmark_args.pop(0)
    gate_bench = args.gate_bench.resolve(strict=True)
    nsys = shutil.which(args.nsys)
    if nsys is None:
        raise FileNotFoundError(f"nsys executable not found: {args.nsys}")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"profile output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    prefix = output_dir / "profile"
    profile_command = [nsys, "profile", "--trace=cuda", "--sample=none",
                       "--force-overwrite=true", f"--output={prefix}",
                       str(gate_bench), *args.benchmark_args]
    run(profile_command, output_dir / "profile-command.log")
    report = prefix.with_suffix(".nsys-rep")
    if not report.is_file():
        raise FileNotFoundError("nsys did not produce .nsys-rep")
    kernel_csv = output_dir / "cuda_gpu_kern_sum.csv"
    api_csv = output_dir / "cuda_api_sum.csv"
    for report_name, destination in (("cuda_gpu_kern_sum", kernel_csv),
                                     ("cuda_api_sum", api_csv)):
        run([nsys, "stats", "--force-export=true", "--report", report_name,
             "--format", "csv", str(report)], destination)
    classifier_families = {
        family: parse_kernel_family(kernel_csv, family)
        for family in (
            "CountExactActiveBlocksKernel",
            "MarkSortedCandidateBlocksKernel",
            "CompactNonzeroBlocksKernel",
        )
    }
    kernel_total_ns = parse_kernel_total(kernel_csv)
    stage_families = {
        stage: with_kernel_fraction(
            parse_kernel_family(kernel_csv, symbol), kernel_total_ns
        )
        for stage, symbol in {
            "radix_sort": "DeviceRadixSort",
            "active_orbit_construction": "BuildActiveIdOrbitsKernel",
            "exact_candidate_classification":
                "MarkSortedCandidateBlocksKernel",
            "active_payload_scatter": "ScatterSortedActiveBlocksKernel",
            "sorted_inverse_validation": "ValidateSortedIndexKernel",
            "physical_slot_initialization": "InitializePhysicalSlotsKernel",
            "exclusive_scan": "DeviceScanKernel",
            "exclusive_scan_initialization": "DeviceScanInitKernel",
        }.items()
    }
    api_total_ns = parse_api_total(api_csv)
    api_families = {
        stage: with_api_fraction(
            parse_api_family(api_csv, symbol), api_total_ns
        )
        for stage, symbol in {
            "device_allocation": "cudaMalloc",
            "device_free": "cudaFree",
            "memory_copy": "cudaMemcpy",
            "memory_set": "cudaMemset",
            "kernel_launch": "cudaLaunchKernel",
            "device_synchronize": "cudaDeviceSynchronize",
            "event_synchronize": "cudaEventSynchronize",
        }.items()
    }
    manifest = {
        "schema_version": 2,
        "experiment": "cuda-gate-profiler-diagnostic",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "profile_command": profile_command,
        "gate_bench_sha256": sha256(gate_bench),
        "nsys_report_sha256": sha256(report),
        "kernel_csv_sha256": sha256(kernel_csv),
        "api_csv_sha256": sha256(api_csv),
        # Keep the singular key for compatibility with the first diagnostic.
        "exact_block_classifier": classifier_families[
            "CountExactActiveBlocksKernel"
        ],
        "exact_block_classifiers": classifier_families,
        "kernel_time_total_ns": kernel_total_ns,
        "kernel_time_breakdown": stage_families,
        "cuda_api_time_total_ns": api_total_ns,
        "cuda_api_time_breakdown": api_families,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
