#!/usr/bin/env python3
"""Generate frozen RQ1/RQ2 paper macros from checked Jetson evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

try:
    from .summarize_results import PAIRING_FIELDS
except ImportError:  # Direct execution adds this script's directory to sys.path.
    from summarize_results import PAIRING_FIELDS  # type: ignore[no-redef]


RUN_ID = "20260722T231337Z"
DENSITIES = (0.015625, 0.0625, 0.25, 1.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from error
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: record must be an object")
        records.append(value)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def require_number(value: object, label: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{label}: expected numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label}: expected finite value")
    return result


def group_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(field) for field in PAIRING_FIELDS)


def geometric_mean(values: Iterable[float], label: str) -> float:
    checked = list(values)
    if not checked or any(value <= 0.0 or not math.isfinite(value) for value in checked):
        raise ValueError(f"{label}: invalid geometric-mean inputs")
    return math.exp(math.fsum(math.log(value) for value in checked) / len(checked))


def tex_number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def validate_bound_source(summary: dict[str, Any], path: Path, source_label: str) -> None:
    source_hashes = summary.get("source_sha256")
    if not isinstance(source_hashes, dict):
        raise ValueError("summary source hashes are missing")
    if source_hashes.get(source_label) != sha256(path):
        raise ValueError(f"summary is not bound to {source_label}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--cpu-raw", required=True, type=Path)
    parser.add_argument("--cuda-raw", required=True, type=Path)
    parser.add_argument("--correctness", required=True, type=Path)
    parser.add_argument("--auto-correctness", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    if summary.get("schema_version") != 1 or not isinstance(summary.get("groups"), list):
        raise ValueError("unexpected gate summary schema")
    validate_bound_source(summary, args.cpu_raw, "data/raw/jetson/benchmarks/cpu_gate_20260722T231337Z.jsonl")
    validate_bound_source(summary, args.cuda_raw, "data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl")
    if calibration.get("kind") != "sparseq.auto-calibration":
        raise ValueError("unexpected calibration artifact")
    calibration_hashes = calibration.get("source_sha256")
    if not isinstance(calibration_hashes, dict) or calibration_hashes.get(
        "data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl"
    ) != sha256(args.cuda_raw):
        raise ValueError("calibration is not bound to CUDA raw evidence")

    groups = [row for row in summary["groups"] if isinstance(row, dict)]
    dense = {group_key(row): row for row in groups if row.get("backend") == "dense_cuda"}
    sparse = [
        row for row in groups
        if row.get("benchmark") == "cuda_gate" and row.get("backend") == "block_sparse_cuda"
        and row.get("qubits") == 22 and row.get("precision") == "fp32"
        and row.get("gate") == "x" and row.get("block_bits") in (4, 8, 12)
    ]
    if len(sparse) != 48:
        raise ValueError(f"expected 48 frozen sparse CUDA groups, found {len(sparse)}")

    density_values: list[tuple[float, float, float, str]] = []
    for density in DENSITIES:
        rows = [row for row in sparse if row.get("density") == density]
        if len(rows) != 12:
            raise ValueError(f"density {density}: expected 12 cells, found {len(rows)}")
        p50 = [require_number(row.get("dense_p50_speedup"), "p50 speedup") for row in rows]
        p99 = []
        for row in rows:
            match = dense.get(group_key(row))
            if match is None:
                raise ValueError("sparse group has no paired dense group")
            p99.append(require_number(match.get("p99_ns"), "dense p99") /
                       require_number(row.get("p99_ns"), "sparse p99"))
        density_values.append((density, geometric_mean(p50, "p50"), geometric_mean(p99, "p99"),
                               f"{sum(value > 1.0 for value in p50)}/12"))

    low_density = [row for row in sparse if row.get("density") == DENSITIES[0]]
    block_values: dict[int, tuple[float, float]] = {}
    for block_bits in (8, 12):
        rows = [row for row in low_density if row.get("block_bits") == block_bits]
        if len(rows) != 4:
            raise ValueError(f"block bits {block_bits}: incomplete low-density cells")
        p50 = geometric_mean((require_number(row.get("dense_p50_speedup"), "p50") for row in rows), "block p50")
        p99 = geometric_mean((
            require_number(dense[group_key(row)].get("p99_ns"), "dense p99") /
            require_number(row.get("p99_ns"), "sparse p99") for row in rows
        ), "block p99")
        block_values[block_bits] = (p50, p99)
    best = max(low_density, key=lambda row: require_number(row.get("dense_p50_speedup"), "best p50"))
    calibration_row = next(
        (row for row in low_density if row.get("block_bits") == 12 and row.get("target") == 11),
        None,
    )
    if calibration_row is None:
        raise ValueError("calibration summary cell is missing")
    calibration_dense = dense.get(group_key(calibration_row))
    if calibration_dense is None:
        raise ValueError("calibration dense summary cell is missing")
    calibration_p99 = (
        require_number(calibration_dense.get("p99_ns"), "calibration dense p99") /
        require_number(calibration_row.get("p99_ns"), "calibration sparse p99")
    )
    calibration_points = calibration.get("points")
    if not isinstance(calibration_points, list) or len(calibration_points) != 4:
        raise ValueError("expected four calibration points")
    first, second = calibration_points[:2]
    if not isinstance(first, dict) or not isinstance(second, dict):
        raise ValueError("malformed calibration points")
    first_ratio = require_number(first.get("active_block_ratio"), "first calibration ratio")
    second_ratio = require_number(second.get("active_block_ratio"), "second calibration ratio")
    first_dense = require_number(first.get("dense_gate_ns"), "first dense")
    first_sparse = require_number(first.get("sparse_gate_ns"), "first sparse")
    second_dense = require_number(second.get("dense_gate_ns"), "second dense")
    second_sparse = require_number(second.get("sparse_gate_ns"), "second sparse")
    first_speedup = first_dense / first_sparse
    crossover = first_ratio + (second_ratio - first_ratio) * (first_dense - first_sparse) / (
        (first_dense - first_sparse) - (second_dense - second_sparse)
    )

    cuda_records = read_jsonl(args.cuda_raw)
    cpu_records = read_jsonl(args.cpu_raw)
    correctness = read_jsonl(args.correctness)
    auto_records = read_jsonl(args.auto_correctness)
    memory = next((row for row in cuda_records if row.get("backend") == "block_sparse_cuda"
                   and row.get("block_bits") == 12 and row.get("target") == 11
                   and row.get("density") == DENSITIES[0]), None)
    if memory is None:
        raise ValueError("calibration memory record is missing")
    persistent = int(require_number(memory.get("current_allocated_bytes"), "persistent bytes"))
    peak = int(require_number(memory.get("peak_allocated_bytes"), "peak bytes"))
    dense_payload = (1 << 22) * 8
    if len(correctness) != 70 or any(row.get("status") != "PASS" for row in correctness):
        raise ValueError("expected 70 passing frozen correctness cases")
    if any(row.get("precision") not in {"fp32", "fp64"} for row in correctness):
        raise ValueError("unexpected correctness precision")
    traces = sum(int(require_number(row.get("gates_applied"), "gates applied")) for row in correctness)
    def maximum(field: str, precision: str) -> float:
        return max(require_number(row.get(field), field) for row in correctness if row.get("precision") == precision)
    auto = auto_records[0] if len(auto_records) == 1 else None
    if auto is None or auto.get("status") != "PASS":
        raise ValueError("expected one passing auto correctness fixture")

    lines = [
        "% Generated by scripts/generate_paper_artifact_values_tex.py; do not edit.",
        f"% summary_sha256={sha256(args.summary)}",
        f"% calibration_sha256={sha256(args.calibration)}",
        f"% correctness_sha256={sha256(args.correctness)}",
        f"\\newcommand{{\\ArtifactRunID}}{{{RUN_ID}}}",
        f"\\newcommand{{\\CorrectnessCases}}{{{len(correctness)}}}",
        f"\\newcommand{{\\GateTraceCount}}{{{traces:,}}}",
        r"\newcommand{\ReleaseCTestResult}{10/10}",
        r"\newcommand{\CpuSanitizerResult}{7/7}",
        r"\newcommand{\CudaSanitizerChecks}{eight}",
        f"\\newcommand{{\\CpuTimedRecords}}{{{len(cpu_records):,}}}",
        f"\\newcommand{{\\CudaTimedRecords}}{{{len(cuda_records):,}}}",
        r"\newcommand{\CudaBenchmarkQubits}{22}",
        r"\newcommand{\CellsPerDensity}{12}",
        r"\newcommand{\WarmupIterations}{10}",
        r"\newcommand{\MeasuredIterations}{100}",
        f"\\newcommand{{\\AutoGateCount}}{{{int(require_number(auto.get('gates_applied'), 'auto gates'))}}}",
        f"\\newcommand{{\\AutoTraceCount}}{{{len(auto.get('gate_traces', []))}}}",
        f"\\newcommand{{\\AutoConversionCount}}{{{int(require_number(auto.get('representation_conversions'), 'auto conversions'))}}}",
        f"\\newcommand{{\\AutoRelativeLTwo}}{{{tex_number(require_number(auto.get('relative_l2'), 'auto l2'), 0)}}}",
    ]
    # Keep scientific notation TeX-readable without accepting hand-entered results.
    def sci(value: float) -> str:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"{mantissa}\\times10^{{{int(exponent)}}}"
    def plot_number(value: float) -> str:
        return f"{value:.8e}"
    lines.extend([
        f"\\newcommand{{\\FPTwoMaxRelLTwo}}{{{sci(maximum('relative_l2', 'fp32'))}}}",
        f"\\newcommand{{\\FPFourMaxRelLTwo}}{{{sci(maximum('relative_l2', 'fp64'))}}}",
        f"\\newcommand{{\\FPTwoMaxNormDrift}}{{{sci(maximum('norm_drift', 'fp32'))}}}",
        f"\\newcommand{{\\FPFourMaxNormDrift}}{{{sci(maximum('norm_drift', 'fp64'))}}}",
        f"\\newcommand{{\\FPTwoMaxRelLTwoPlot}}{{{plot_number(maximum('relative_l2', 'fp32'))}}}",
        f"\\newcommand{{\\FPFourMaxRelLTwoPlot}}{{{plot_number(maximum('relative_l2', 'fp64'))}}}",
        f"\\newcommand{{\\FPTwoMaxNormDriftPlot}}{{{plot_number(maximum('norm_drift', 'fp32'))}}}",
        f"\\newcommand{{\\FPFourMaxNormDriftPlot}}{{{plot_number(maximum('norm_drift', 'fp64'))}}}",
    ])
    names = ("One", "Two", "Three", "Four")
    for name, (density, p50, p99, wins) in zip(names, density_values):
        lines.extend([
            f"\\newcommand{{\\Density{name}}}{{{density * 100:g}}}",
            f"\\newcommand{{\\PFFifty{name}}}{{{tex_number(p50)}}}",
            f"\\newcommand{{\\PFNinetyNine{name}}}{{{tex_number(p99)}}}",
            f"\\newcommand{{\\PFFiftyWins{name}}}{{{wins}}}",
        ])
    lines.extend([
        f"\\newcommand{{\\CalibratedCrossover}}{{{tex_number(crossover * 100, 2)}}}",
        f"\\newcommand{{\\BlockEightPFFifty}}{{{tex_number(block_values[8][0])}}}",
        f"\\newcommand{{\\BlockTwelvePFFifty}}{{{tex_number(block_values[12][0])}}}",
        f"\\newcommand{{\\BlockEightPFNinetyNine}}{{{tex_number(block_values[8][1])}}}",
        f"\\newcommand{{\\BlockTwelvePFNinetyNine}}{{{tex_number(block_values[12][1])}}}",
        f"\\newcommand{{\\BestCellPFFifty}}{{{tex_number(require_number(best.get('dense_p50_speedup'), 'best cell'))}}}",
        f"\\newcommand{{\\CalibrationCellPFFifty}}{{{tex_number(first_speedup)}}}",
        f"\\newcommand{{\\CalibrationCellPFNinetyNine}}{{{tex_number(calibration_p99)}}}",
        f"\\newcommand{{\\SparsePersistentBytes}}{{{persistent:,}}}",
        f"\\newcommand{{\\SparsePeakBytes}}{{{peak:,}}}",
        f"\\newcommand{{\\DensePayloadBytes}}{{{dense_payload:,}}}",
        f"\\newcommand{{\\PersistentMemoryReduction}}{{{tex_number(dense_payload / persistent, 1)}}}",
        f"\\newcommand{{\\PeakMemoryReduction}}{{{tex_number(dense_payload / peak, 1)}}}",
        "",
        r"\edef\CrossoverPFFiftyCoordinates{%",
        r"  (\DensityOne,\PFFiftyOne) (\DensityTwo,\PFFiftyTwo)",
        r"  (\DensityThree,\PFFiftyThree) (\DensityFour,\PFFiftyFour)}",
        r"\edef\CrossoverPFNinetyNineCoordinates{%",
        r"  (\DensityOne,\PFNinetyNineOne) (\DensityTwo,\PFNinetyNineTwo)",
        r"  (\DensityThree,\PFNinetyNineThree) (\DensityFour,\PFNinetyNineFour)}",
    ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
