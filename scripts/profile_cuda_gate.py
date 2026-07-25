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
    manifest = {
        "schema_version": 1,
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
    }
    atomic_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
