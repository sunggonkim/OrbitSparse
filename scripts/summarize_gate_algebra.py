#!/usr/bin/env python3
"""Seal-aware summarization for a sparseQ gate-algebra campaign.

The study runner keeps raw timing, replay, telemetry, and a detached SHA-256
seal in one directory.  This program is the only supported raw-to-processed
step for that study: it refuses a mutated seal, checks the post-timing dense
replay, pairs variants on their identical circuit cell, and propagates the
platform qualification instead of turning exploratory observations into
performance claims.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected JSON object")
        rows.append(value)
    return rows


def verify_seal(run_dir: Path) -> dict[str, str]:
    sealed = load_json(run_dir / "SEALED.json")
    if sealed.get("schema_version") != 1 or sealed.get("status") != "SEALED":
        raise ValueError("gate-algebra artifact is not sealed")
    if sealed.get("algorithm") != "sha256" or sealed.get("seal_file") != "seal.sha256":
        raise ValueError("unsupported gate-algebra seal format")
    seal_path = run_dir / "seal.sha256"
    expected: dict[str, str] = {}
    for line_number, line in enumerate(seal_path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or len(fields[0]) != 64:
            raise ValueError(f"{seal_path}:{line_number}: malformed SHA-256 entry")
        digest, relative = fields
        if relative in expected or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"{seal_path}:{line_number}: unsafe or duplicate path")
        expected[relative] = digest
    if len(expected) != sealed.get("sealed_file_count"):
        raise ValueError("sealed file count does not match seal manifest")
    for relative, digest in expected.items():
        path = run_dir / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"gate-algebra seal verification failed: {relative}")
    if sha256_file(seal_path) != sealed.get("seal_sha256"):
        raise ValueError("gate-algebra seal digest does not match SEALED.json")
    return expected


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of no values")
    ordered = sorted(values)
    position = quantile * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def geomean(values: Iterable[float]) -> float:
    values = list(values)
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("speedup values must be finite and positive")
    return math.exp(statistics.fmean(math.log(value) for value in values))


CELL_FIELDS = (
    "phase", "gate_id", "epoch_length", "requested_block_density", "seed",
    "thermal_epoch", "circuit_semantic_digest", "precision", "qubits", "block_bits",
)
GROUP_FIELDS = ("phase", "variant", "gate_id", "epoch_length",
                "requested_block_density", "precision", "qubits", "block_bits")


def require_finite_elapsed(record: dict[str, Any], location: str) -> float:
    value = record.get("elapsed_ns")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location}: elapsed_ns is not numeric")
    elapsed = float(value)
    if not math.isfinite(elapsed) or elapsed <= 0.0:
        raise ValueError(f"{location}: elapsed_ns is not positive and finite")
    return elapsed


def summarize(records: list[dict[str, Any]], qualification: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    cells: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    seen_task_ids: set[str] = set()
    for index, record in enumerate(records, 1):
        location = f"records.jsonl:{index}"
        if record.get("status") != "PASS":
            raise ValueError(f"{location}: timed task did not pass")
        task_id = record.get("task_id")
        variant = record.get("variant")
        if not isinstance(task_id, str) or not task_id or not isinstance(variant, str) or not variant:
            raise ValueError(f"{location}: missing task or variant identity")
        if task_id in seen_task_ids:
            raise ValueError(f"{location}: duplicate task_id")
        seen_task_ids.add(task_id)
        if record.get("claim_eligible") is True and record.get("pending_metadata_actions_at_end") != 0:
            raise ValueError(f"{location}: claim-eligible task retained deferred work")
        elapsed = require_finite_elapsed(record, location)
        groups[tuple(record.get(field) for field in GROUP_FIELDS)].append(elapsed)
        cell = tuple(record.get(field) for field in CELL_FIELDS)
        if variant in cells[cell]:
            raise ValueError(f"{location}: duplicate variant in paired cell")
        cells[cell][variant] = elapsed

    summaries = []
    for key, elapsed in sorted(groups.items(), key=lambda item: repr(item[0])):
        row = dict(zip(GROUP_FIELDS, key))
        row.update({"count": len(elapsed), "mean_elapsed_ns": statistics.fmean(elapsed),
                    "p50_elapsed_ns": percentile(elapsed, 0.5),
                    "p99_elapsed_ns": percentile(elapsed, 0.99)})
        summaries.append(row)

    paired: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for cell, variants in cells.items():
        dense = variants.get("dense_cuda")
        if dense is None:
            continue
        for variant, elapsed in variants.items():
            if variant != "dense_cuda":
                paired[(cell[0], variant, cell[1], cell[2], cell[3],
                        cell[7], cell[8], cell[9])].append(dense / elapsed)
    speedups = []
    for key, values in sorted(paired.items(), key=lambda item: repr(item[0])):
        (phase, variant, gate_id, epoch_length, density, precision,
         qubits, block_bits) = key
        speedups.append({"phase": phase, "variant": variant, "gate_id": gate_id,
                         "epoch_length": epoch_length,
                         "requested_block_density": density,
                         "precision": precision, "qubits": qubits,
                         "block_bits": block_bits, "paired_count": len(values),
                         "dense_over_variant_gmean": geomean(values),
                         "performance_claim_eligible": qualification == "claim_qualified"})
    return summaries, speedups


def atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", delete=False, dir=path.parent,
                                     prefix=f".{path.name}.") as temporary:
        temporary.write(canonical_bytes(value) + b"\n")
        temporary.flush()
        temporary_name = Path(temporary.name)
    temporary_name.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    sealed_files = verify_seal(run_dir)
    campaign = load_json(run_dir / "campaign.json")
    if campaign.get("status") != "PASS" or campaign.get("experiment") != "jetson-gate-algebra":
        raise ValueError("gate-algebra campaign did not pass")
    qualification = campaign.get("qualification")
    if qualification not in {"claim_qualified", "exploratory_only"}:
        raise ValueError("gate-algebra campaign has invalid qualification")
    records_path = run_dir / "records.jsonl"
    correctness_path = run_dir / "correctness.jsonl"
    if campaign.get("records_sha256") != sha256_file(records_path):
        raise ValueError("campaign records hash does not match raw records")
    if campaign.get("correctness_sha256") != sha256_file(correctness_path):
        raise ValueError("campaign correctness hash does not match replay")
    records = load_jsonl(records_path)
    correctness = load_jsonl(correctness_path)
    if len(records) != int(campaign.get("completed_tasks", {}).get("total", -1)):
        raise ValueError("completed task count does not match records")
    if len(correctness) != len(records):
        raise ValueError("post-timing replay does not cover every timed task")
    for index, row in enumerate(correctness, 1):
        if row.get("relative_l2") != 0.0 or row.get("fidelity") != 1.0:
            raise ValueError(f"correctness.jsonl:{index}: dense replay mismatch")
    summaries, speedups = summarize(records, qualification)
    output = {
        "schema_version": 1,
        "experiment": "jetson-gate-algebra-summary",
        "run_id": campaign.get("run_id"),
        "qualification": qualification,
        "promotion_eligible": qualification == "claim_qualified",
        "records_sha256": sha256_file(records_path),
        "correctness_sha256": sha256_file(correctness_path),
        "seal_sha256": sha256_file(run_dir / "seal.sha256"),
        "sealed_files": sealed_files,
        "groups": summaries,
        "paired_speedups": speedups,
    }
    atomic_write(args.output, output)
    print(f"summarized {len(records)} sealed gate-algebra records: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
