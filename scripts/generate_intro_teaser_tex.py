#!/usr/bin/env python3
"""Generate the Introduction teaser data from the sealed current Jetson smoke."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import generate_fidelity_frontier_tex as fidelity_generator


EXPECTED_SUMMARY_SHA256 = (
    "7fbc6328214df95c277414fa95791318a34d8f9fa3913ee4e5d251c5de684399"
)
EXPECTED_RAW_AGGREGATE_SHA256 = (
    "591f8f42ac8a20eeea6c422eb6e982fddf8ceda7bb055b03128bccaea4c876e7"
)
EXPECTED_QUBITS = 18
EXPECTED_PRECISION = "fp64"

EXACT_WORKLOADS = {
    "heavy_tail_monomial": "HeavyTail",
    "affine_reversible": "Affine",
    "fixed_hamming": "FixedHamming",
    "qaoa_ring": "Qaoa",
    "qft": "Qft",
    "random": "Random",
}
FRONTIER_WORKLOADS = {
    "affine_reversible": "Affine",
    "fixed_hamming": "FixedHamming",
    "random": "Random",
}
FRONTIER_VARIANTS = {
    "f9999_sparse": "FourNines",
    "f99_sparse": "NinetyNine",
    "f95_sparse": "NinetyFive",
    "f90_sparse": "Ninety",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} is not finite",
    )
    return float(value)


def load_object(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{label} root must be an object")
    return value


def command(name: str, value: str) -> str:
    require(name.isalpha(), f"TeX command name is not alphabetic: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def deterministic_mean(
    group: dict[str, Any], metric: str, label: str
) -> float:
    timed = group.get("timed_metrics")
    require(isinstance(timed, dict), f"{label} timed metrics are missing")
    distribution = timed.get(metric)
    require(
        isinstance(distribution, dict),
        f"{label} {metric} distribution is missing",
    )
    minimum = finite(distribution.get("minimum"), f"{label} minimum")
    mean = finite(distribution.get("mean"), f"{label} mean")
    maximum = finite(distribution.get("maximum"), f"{label} maximum")
    require(
        math.isclose(minimum, maximum, rel_tol=0.0, abs_tol=1.0e-12)
        and math.isclose(mean, minimum, rel_tol=0.0, abs_tol=1.0e-12),
        f"{label} differs across the two timed repetitions",
    )
    return mean


def index_groups(
    summary: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    groups = summary.get("groups")
    require(isinstance(groups, list), "summary groups are missing")
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for group in groups:
        require(isinstance(group, dict), "summary group is invalid")
        key = (str(group.get("workload")), str(group.get("variant")))
        require(key not in indexed, "summary group is duplicated")
        indexed[key] = group
    expected = {
        (workload, variant)
        for workload in fidelity_generator.WORKLOAD_MACROS
        for variant in fidelity_generator.EXPECTED_VARIANTS
    }
    require(set(indexed) == expected, "summary group crossing differs")
    return indexed


def validate_record_scope(raw_dir: Path) -> None:
    records = load_object(raw_dir / "records.json", "combined records")
    items = records.get("timed", []) + records.get("correctness_replay", [])
    require(len(items) == 108, "combined record count differs")
    for item in items:
        require(isinstance(item, dict), "combined record is invalid")
        record = item.get("record")
        require(
            isinstance(record, dict)
            and record.get("qubits") == EXPECTED_QUBITS
            and record.get("precision") == EXPECTED_PRECISION
            and item.get("instance_seed") == 41,
            "record qubit, precision, or instance-seed scope differs",
        )
        if item.get("role") == "timed":
            require(
                item.get("thermal_block") == 0
                and item.get("repetition") in {0, 1},
                "timed thermal block or repetition differs",
            )


def validate_and_load(
    summary_path: Path, raw_dir: Path
) -> dict[str, Any]:
    require(
        sha256(summary_path) == EXPECTED_SUMMARY_SHA256,
        "processed current summary SHA-256 differs",
    )
    summary = load_object(summary_path, "processed summary")
    raw_hash = fidelity_generator.validate_evidence(summary, raw_dir)
    require(
        raw_hash.get("aggregate_sha256")
        == EXPECTED_RAW_AGGREGATE_SHA256,
        "sealed current raw aggregate SHA-256 differs",
    )
    # Reuse the existing renderer's full schema/group/numeric checks even
    # though its macro output is not used by this teaser.
    fidelity_generator.render(summary)
    validate_record_scope(raw_dir)
    return summary


def render(summary: dict[str, Any]) -> str:
    indexed = index_groups(summary)
    lines = [
        "% Generated by scripts/generate_intro_teaser_tex.py.",
        "% Sealed exploratory Jetson q18 mass-epoch v2 data; do not edit by hand.",
        command("TeaserCurrentSummaryHash", EXPECTED_SUMMARY_SHA256),
        command("TeaserCurrentRawHash", EXPECTED_RAW_AGGREGATE_SHA256),
        command("TeaserCurrentQubits", str(EXPECTED_QUBITS)),
        command("TeaserCurrentSeedCount", "1"),
        command("TeaserCurrentThermalBlockCount", "1"),
        command("TeaserCurrentTimedRepeats", "2"),
    ]

    for workload, suffix in EXACT_WORKLOADS.items():
        group = indexed[(workload, "exact_sparse")]
        density = 100.0 * deterministic_mean(
            group,
            "post_prune_block_density",
            f"{workload}/exact final block density",
        )
        speedup = finite(
            group.get("vendor_speedup_geomean"),
            f"{workload}/exact speedup",
        )
        persistent = finite(
            group.get("persistent_memory_reduction_geomean"),
            f"{workload}/exact persistent-memory reduction",
        )
        require(
            density > 0.0 and speedup > 0.0 and persistent > 0.0,
            f"{workload}/exact teaser value is non-positive",
        )
        marker_radius = 1.5 + 1.5 * math.log10(max(1.0, persistent))
        prefix = f"TeaserExact{suffix}"
        lines.extend(
            [
                command(f"{prefix}Density", f"{density:.6f}"),
                command(f"{prefix}Speedup", f"{speedup:.6f}"),
                command(f"{prefix}Persistent", f"{persistent:.2f}"),
                command(f"{prefix}Marker", f"{marker_radius:.2f}"),
            ]
        )

    for workload, workload_suffix in FRONTIER_WORKLOADS.items():
        for variant, variant_suffix in FRONTIER_VARIANTS.items():
            group = indexed[(workload, variant)]
            fidelity = finite(
                group.get("minimum_achieved_squared_fidelity"),
                f"{workload}/{variant} fidelity",
            )
            speedup = finite(
                group.get("vendor_speedup_geomean"),
                f"{workload}/{variant} speedup",
            )
            deleted = deterministic_mean(
                group,
                "approximately_deleted_blocks",
                f"{workload}/{variant} approximate deletions",
            )
            require(
                math.isclose(
                    deleted, round(deleted), rel_tol=0.0, abs_tol=1.0e-12
                ),
                f"{workload}/{variant} deletion count is not integral",
            )
            prefix = f"Teaser{workload_suffix}{variant_suffix}"
            lines.extend(
                [
                    command(f"{prefix}Fidelity", f"{fidelity:.6f}"),
                    command(f"{prefix}Speedup", f"{speedup:.6f}"),
                    command(f"{prefix}Deleted", str(int(round(deleted)))),
                ]
            )

    affine_deletions = [
        deterministic_mean(
            indexed[("affine_reversible", variant)],
            "approximately_deleted_blocks",
            f"affine/{variant} approximate deletions",
        )
        for variant in FRONTIER_VARIANTS
    ]
    require(
        all(value == 0.0 for value in affine_deletions)
        and all(
            finite(
                indexed[("affine_reversible", variant)].get(
                    "vendor_speedup_geomean"
                ),
                f"affine/{variant} speedup",
            )
            > 1.0
            and finite(
                indexed[("affine_reversible", variant)].get(
                    "minimum_achieved_squared_fidelity"
                ),
                f"affine/{variant} fidelity",
            )
            == 1.0
            for variant in FRONTIER_VARIANTS
        ),
        "affine zero-deletion/non-causal annotation no longer matches v12",
    )
    return "\n".join(lines) + "\n"


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summary = validate_and_load(arguments.summary, arguments.raw_dir)
    write_atomic(arguments.output, render(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
