#!/usr/bin/env python3
"""Deterministically compare two exploratory Nsight CUDA profiles.

The input manifests are emitted by ``profile_cuda_gate.py``.  This summarizer
accepts only a same-binary pair whose profile commands differ in exactly two
places: the Nsight output path and the sorted-inverse publication fast-path
value.  It deliberately preserves the exploratory qualification; a profiler
comparison is mechanism evidence, not a claim-qualified performance result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TOGGLE = "--sorted-inverse-publication-fast-path"


def canonical_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def require_number(
    value: object,
    location: str,
    *,
    positive: bool,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{location}: expected a numeric value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{location}: expected a finite value")
    if positive and result <= 0.0:
        raise ValueError(f"{location}: expected a positive value")
    if not positive and result < 0.0:
        raise ValueError(f"{location}: expected a nonnegative value")
    return result


def require_count(value: object, location: str, *, positive: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location}: expected an integer count")
    if positive and value <= 0:
        raise ValueError(f"{location}: expected a positive count")
    if not positive and value < 0:
        raise ValueError(f"{location}: expected a nonnegative count")
    return value


def comparison(off: float | int, on: float | int) -> dict[str, float | int]:
    off_value = require_number(off, "comparison.off", positive=True)
    on_value = require_number(on, "comparison.on", positive=True)
    return {
        "off": off,
        "on": on,
        "on_minus_off": on - off,
        "off_over_on": off_value / on_value,
        "off_minus_on_fraction_of_off": (
            off_value - on_value
        ) / off_value,
    }


def _find_benchmark(command: list[str], location: str) -> int:
    matches = [
        index
        for index, argument in enumerate(command)
        if Path(argument).name == "cuda_gate_bench"
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{location}: expected exactly one cuda_gate_bench command"
        )
    return matches[0]


def normalize_profile_command(
    value: object,
    expected_toggle: str,
    location: str,
) -> tuple[list[str], str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(argument, str) or not argument for argument in value)
    ):
        raise ValueError(f"{location}: profile_command must be string argv")
    command = list(value)
    benchmark_index = _find_benchmark(command, location)

    toggle_indices = [
        index for index, argument in enumerate(command) if argument == TOGGLE
    ]
    if len(toggle_indices) != 1:
        raise ValueError(f"{location}: expected exactly one {TOGGLE}")
    toggle_index = toggle_indices[0]
    if toggle_index <= benchmark_index or toggle_index + 1 >= len(command):
        raise ValueError(f"{location}: malformed benchmark toggle")
    if command[toggle_index + 1] != expected_toggle:
        raise ValueError(
            f"{location}: expected {TOGGLE}={expected_toggle}"
        )
    command[toggle_index + 1] = "<sorted-inverse-fast-path>"

    output_value: str | None = None
    normalized: list[str] = []
    index = 0
    while index < len(command):
        argument = command[index]
        if index < benchmark_index and argument.startswith("--output="):
            if output_value is not None:
                raise ValueError(
                    f"{location}: multiple Nsight output paths"
                )
            output_value = argument.split("=", 1)[1]
            if not output_value:
                raise ValueError(f"{location}: empty Nsight output path")
            normalized.append("--output=<profile-output>")
        elif index < benchmark_index and argument == "--output":
            if output_value is not None or index + 1 >= benchmark_index:
                raise ValueError(
                    f"{location}: malformed Nsight output path"
                )
            output_value = command[index + 1]
            normalized.append("--output=<profile-output>")
            index += 1
        else:
            normalized.append(argument)
        index += 1
    if output_value is None:
        raise ValueError(f"{location}: missing Nsight output path")
    return normalized, output_value


def validate_manifest(
    manifest: dict[str, Any],
    expected_toggle: str,
    location: str,
) -> tuple[list[str], str]:
    if manifest.get("schema_version") != 2:
        raise ValueError(f"{location}: unsupported profile schema")
    if manifest.get("experiment") != "cuda-gate-profiler-diagnostic":
        raise ValueError(f"{location}: unexpected experiment")
    if manifest.get("qualification") != "exploratory_only":
        raise ValueError(
            f"{location}: profiler evidence must remain exploratory_only"
        )
    if manifest.get("promotion_eligible") is not False:
        raise ValueError(
            f"{location}: profiler evidence must not be promotion eligible"
        )
    binary_hash = manifest.get("gate_bench_sha256")
    if (
        not isinstance(binary_hash, str)
        or len(binary_hash) != 64
        or any(character not in "0123456789abcdef" for character in binary_hash)
    ):
        raise ValueError(f"{location}: invalid gate_bench_sha256")
    return normalize_profile_command(
        manifest.get("profile_command"),
        expected_toggle,
        location,
    )


def stage_metric(
    off: dict[str, Any],
    on: dict[str, Any],
    name: str,
) -> dict[str, dict[str, float | int]]:
    off_stages = off.get("kernel_time_breakdown")
    on_stages = on.get("kernel_time_breakdown")
    if not isinstance(off_stages, dict) or not isinstance(on_stages, dict):
        raise ValueError("missing kernel_time_breakdown")
    off_stage = off_stages.get(name)
    on_stage = on_stages.get(name)
    if not isinstance(off_stage, dict) or not isinstance(on_stage, dict):
        raise ValueError(f"missing kernel stage: {name}")
    off_instances = require_count(
        off_stage.get("instances"),
        f"off.kernel_time_breakdown.{name}.instances",
        positive=True,
    )
    on_instances = require_count(
        on_stage.get("instances"),
        f"on.kernel_time_breakdown.{name}.instances",
        positive=True,
    )
    off_time = require_number(
        off_stage.get("total_ns"),
        f"off.kernel_time_breakdown.{name}.total_ns",
        positive=True,
    )
    on_time = require_number(
        on_stage.get("total_ns"),
        f"on.kernel_time_breakdown.{name}.total_ns",
        positive=True,
    )
    return {
        "instances": comparison(off_instances, on_instances),
        "total_ns": comparison(off_time, on_time),
    }


def api_metric(
    off: dict[str, Any],
    on: dict[str, Any],
    name: str,
) -> dict[str, dict[str, float | int]]:
    off_breakdown = off.get("cuda_api_time_breakdown")
    on_breakdown = on.get("cuda_api_time_breakdown")
    if not isinstance(off_breakdown, dict) or not isinstance(on_breakdown, dict):
        raise ValueError("missing cuda_api_time_breakdown")
    off_api = off_breakdown.get(name)
    on_api = on_breakdown.get(name)
    if not isinstance(off_api, dict) or not isinstance(on_api, dict):
        raise ValueError(f"missing CUDA API family: {name}")
    off_calls = require_count(
        off_api.get("calls"),
        f"off.cuda_api_time_breakdown.{name}.calls",
        positive=True,
    )
    on_calls = require_count(
        on_api.get("calls"),
        f"on.cuda_api_time_breakdown.{name}.calls",
        positive=True,
    )
    off_time = require_number(
        off_api.get("total_ns"),
        f"off.cuda_api_time_breakdown.{name}.total_ns",
        positive=True,
    )
    on_time = require_number(
        on_api.get("total_ns"),
        f"on.cuda_api_time_breakdown.{name}.total_ns",
        positive=True,
    )
    return {
        "calls": comparison(off_calls, on_calls),
        "total_ns": comparison(off_time, on_time),
    }


KERNEL_STAGES = (
    "radix_sort",
    "exact_candidate_classification",
    "active_orbit_construction",
    "active_payload_scatter",
    "exclusive_scan",
    "exclusive_scan_initialization",
)
API_FAMILIES = ("device_allocation", "device_free", "memory_copy")


def summarize(
    off: dict[str, Any],
    on: dict[str, Any],
    *,
    off_path: str,
    on_path: str,
    off_sha256: str,
    on_sha256: str,
) -> dict[str, Any]:
    normalized_off, output_off = validate_manifest(off, "off", "off")
    normalized_on, output_on = validate_manifest(on, "on", "on")
    if off.get("gate_bench_sha256") != on.get("gate_bench_sha256"):
        raise ValueError("profile pair uses different gate_bench binaries")
    if normalized_off != normalized_on:
        raise ValueError(
            "profile commands differ beyond output path and sorted toggle"
        )
    if output_off == output_on:
        raise ValueError("profile pair must use distinct Nsight output paths")

    off_kernel_total = require_number(
        off.get("kernel_time_total_ns"),
        "off.kernel_time_total_ns",
        positive=True,
    )
    on_kernel_total = require_number(
        on.get("kernel_time_total_ns"),
        "on.kernel_time_total_ns",
        positive=True,
    )
    off_api_total = require_number(
        off.get("cuda_api_time_total_ns"),
        "off.cuda_api_time_total_ns",
        positive=True,
    )
    on_api_total = require_number(
        on.get("cuda_api_time_total_ns"),
        "on.cuda_api_time_total_ns",
        positive=True,
    )

    return {
        "schema_version": 1,
        "experiment": "cuda-profile-pair-summary",
        "status": "PASS",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "claim_scope": (
            "same-binary single-profile mechanism diagnostic; "
            "not claim-qualified performance evidence"
        ),
        "comparison_direction": {
            "delta": "sorted_fast_path_on_minus_off",
            "ratio": "sorted_fast_path_off_over_on",
            "fractional_reduction": (
                "(sorted_fast_path_off-sorted_fast_path_on)"
                "/sorted_fast_path_off"
            ),
        },
        "inputs": {
            "sorted_fast_path_off": {
                "manifest": off_path,
                "manifest_sha256": off_sha256,
            },
            "sorted_fast_path_on": {
                "manifest": on_path,
                "manifest_sha256": on_sha256,
            },
        },
        "pair_validation": {
            "same_gate_bench_sha256": True,
            "gate_bench_sha256": off["gate_bench_sha256"],
            "same_command_after_allowed_normalization": True,
            "allowed_command_differences": [
                "nsys_output_path",
                "sorted_inverse_publication_fast_path_off_vs_on",
            ],
            "normalized_profile_command": normalized_off,
        },
        "kernel_metrics": {
            "total_ns": comparison(off_kernel_total, on_kernel_total),
            "stages": {
                stage: stage_metric(off, on, stage)
                for stage in KERNEL_STAGES
            },
        },
        "cuda_api_metrics": {
            "total_ns": comparison(off_api_total, on_api_total),
            "families": {
                family: api_metric(off, on, family)
                for family in API_FAMILIES
            },
        },
    }


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def write_summary(
    off_path: Path,
    on_path: Path,
    output_path: Path,
) -> tuple[dict[str, Any], str]:
    off_sha256 = sha256_file(off_path)
    on_sha256 = sha256_file(on_path)
    result = summarize(
        load_manifest(off_path),
        load_manifest(on_path),
        off_path=display_path(off_path),
        on_path=display_path(on_path),
        off_sha256=off_sha256,
        on_sha256=on_sha256,
    )
    content = canonical_bytes(result)
    processed_sha256 = sha256_bytes(content)
    atomic_write(output_path, content)
    sidecar = {
        "schema_version": 1,
        "algorithm": "sha256",
        "path": output_path.name,
        "size_bytes": len(content),
        "sha256": processed_sha256,
        "raw_manifest_sha256": {
            "sorted_fast_path_off": off_sha256,
            "sorted_fast_path_on": on_sha256,
        },
    }
    atomic_write(
        output_path.with_suffix(".sha256.json"),
        canonical_bytes(sidecar),
    )
    return result, processed_sha256


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--off-manifest", type=Path, required=True)
    parser.add_argument("--on-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result, digest = write_summary(
        arguments.off_manifest,
        arguments.on_manifest,
        arguments.output,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "qualification": result["qualification"],
                "output": str(arguments.output),
                "sha256": digest,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"summarize_cuda_profile_pair: {error}") from error
