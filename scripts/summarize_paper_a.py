#!/usr/bin/env python3
"""Derive a checked summary from immutable Paper-A timed/replay pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def timing(record: object, location: str) -> float:
    if not isinstance(record, dict):
        raise ValueError(f"{location}: record must be an object")
    value = record.get("backend_timed_region_ns")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{location}: missing numeric backend_timed_region_ns")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{location}: invalid backend_timed_region_ns")
    return result


def summarize(records: object, manifest: object, records_sha256: str) -> dict[str, Any]:
    """Validate pairing/sealing and calculate per-family variant medians."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("unsupported manifest schema")
    if manifest.get("experiment") != "jetson-paper-a-screening":
        raise ValueError("manifest does not describe Paper-A screening")
    if manifest.get("qualification") != "exploratory_only":
        raise ValueError("Paper-A artifact must remain exploratory_only")
    if manifest.get("records_sha256") != records_sha256:
        raise ValueError("records SHA-256 does not match manifest")
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a non-empty JSON array")
    if manifest.get("records") != len(records):
        raise ValueError("manifest record count does not match records")

    grouped: dict[str, dict[str, list[float]]] = {}
    paired_seeds: dict[str, dict[str, set[int]]] = {}
    for index, pair in enumerate(records):
        location = f"records[{index}]"
        if not isinstance(pair, dict):
            raise ValueError(f"{location}: pair must be an object")
        family, variant, seed = pair.get("family"), pair.get("variant"), pair.get("seed")
        if not isinstance(family, str) or not family:
            raise ValueError(f"{location}: family must be a non-empty string")
        if not isinstance(variant, str) or not variant:
            raise ValueError(f"{location}: variant must be a non-empty string")
        if type(seed) is not int:
            raise ValueError(f"{location}: seed must be an integer")
        if pair.get("qualification") != "exploratory_only":
            raise ValueError(f"{location}: qualification changed")
        timed, replay = pair.get("timed"), pair.get("replay")
        if not isinstance(timed, dict) or not isinstance(replay, dict):
            raise ValueError(f"{location}: timed/replay records are required")
        if timed.get("status") != "PASS" or replay.get("status") != "PASS":
            raise ValueError(f"{location}: timed/replay status must be PASS")
        if timed.get("circuit_semantic_digest") != replay.get("circuit_semantic_digest"):
            raise ValueError(f"{location}: timed/replay circuit digest mismatch")
        if replay.get("verification_backend") != "dense_cuda":
            raise ValueError(f"{location}: replay must use dense_cuda")
        variant_seeds = paired_seeds.setdefault(family, {}).setdefault(variant, set())
        if seed in variant_seeds:
            raise ValueError(f"{location}: duplicate family/variant/seed record")
        variant_seeds.add(seed)
        grouped.setdefault(family, {}).setdefault(variant, []).append(timing(timed, location))

    families: list[dict[str, Any]] = []
    for family in sorted(grouped):
        variants = grouped[family]
        if "dense" not in variants:
            raise ValueError(f"{family}: dense denominator is missing")
        dense_median = statistics.median(variants["dense"])
        output_variants: dict[str, dict[str, float | int]] = {}
        dense_seeds = paired_seeds[family]["dense"]
        for variant in sorted(variants):
            if paired_seeds[family][variant] != dense_seeds:
                raise ValueError(f"{family}/{variant}: seed pairing differs from dense")
            median = statistics.median(variants[variant])
            output_variants[variant] = {
                "paired_records": len(variants[variant]),
                "median_backend_timed_region_ns": median,
                "dense_over_variant_median": dense_median / median,
            }
        families.append({"family": family, "variants": output_variants})
    return {
        "schema_version": 1,
        "experiment": "jetson-paper-a-screening-summary",
        "qualification": "exploratory_only",
        "source": {"records_sha256": records_sha256, "manifest_records": manifest["records"],
                   "config_sha256": manifest.get("config_sha256"),
                   "platform_sha256": manifest.get("platform_sha256"),
                   "runner_sha256": manifest.get("runner_sha256")},
        "timing_field": "backend_timed_region_ns", "families": families,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records_path = args.artifact_dir / "records.json"
    if args.output.exists():
        raise ValueError(f"refusing to overwrite output: {args.output}")
    result = summarize(json.loads(records_path.read_text(encoding="utf-8")),
                       json.loads((args.artifact_dir / "manifest.json").read_text(encoding="utf-8")),
                       sha256(records_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps({"status": "PASS", "output": str(args.output),
                      "qualification": result["qualification"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=os.sys.stderr)
        raise SystemExit(1)
