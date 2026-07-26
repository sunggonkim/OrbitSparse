#!/usr/bin/env python3
"""Hash-bound comparison of direct-publication Nsight profiles.

Only one mechanism bit may differ between inputs:
``--external-all-active-direct-commit off/on``.  The profiler output path is
the sole non-benchmark exception.  Missing kernels are represented as exact
zero-instance observations; undefined zero-denominator ratios remain JSON
``null`` with an explicit status instead of being serialized as infinity.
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
EXTERNAL_TOGGLE = "--external-all-active-direct-commit"
FIXED_OPTIONS = {
    "--qubits": "18",
    "--block-bits": "10",
    "--target": "17",
    "--gate": "h",
    "--precision": "fp32",
    "--internal-all-active-direct-commit": "off",
    "--active-id-orbit-planner": "on",
    "--sorted-inverse-publication-fast-path": "on",
}
BREAKDOWN_STAGES = {
    "active_payload_scatter": "active_payload_scatter",
    "exclusive_scan": "exclusive_scan",
    "exclusive_scan_initialization": "exclusive_scan_initialization",
    "radix_sort": "radix_sort",
    "sorted_inverse_validation": "sorted_inverse_validation",
    "physical_slot_initialization": "physical_slot_initialization",
}
CLASSIFIER_STAGES = {
    "count_exact_active_blocks": "CountExactActiveBlocksKernel",
    "mark_sorted_candidate_blocks": "MarkSortedCandidateBlocksKernel",
}
API_FAMILIES = {
    "malloc": "device_allocation",
    "free": "device_free",
    "memcpy": "memory_copy",
    "memset": "memory_set",
    "kernel_launch": "kernel_launch",
    "synchronization": "event_synchronize",
}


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


def number(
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


def count(value: object, location: str, *, positive: bool) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{location}: expected an integer count")
    if positive and value <= 0:
        raise ValueError(f"{location}: expected a positive count")
    if not positive and value < 0:
        raise ValueError(f"{location}: expected a nonnegative count")
    return value


def comparison(
    off: float | int,
    on: float | int,
) -> dict[str, float | int | str | None]:
    off_value = number(off, "comparison.off", positive=False)
    on_value = number(on, "comparison.on", positive=False)
    ratio = off_value / on_value if on_value > 0.0 else None
    reduction = (
        (off_value - on_value) / off_value
        if off_value > 0.0
        else None
    )
    return {
        "off": off,
        "on": on,
        "on_minus_off": on - off,
        "off_over_on": ratio,
        "off_over_on_status": (
            "defined" if ratio is not None else "undefined_on_zero"
        ),
        "off_minus_on_fraction_of_off": reduction,
        "reduction_status": (
            "defined" if reduction is not None else "undefined_off_zero"
        ),
    }


def find_benchmark(command: list[str], location: str) -> int:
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


def option_value(
    command: list[str],
    benchmark_index: int,
    option: str,
    location: str,
) -> tuple[int, str]:
    indices = [
        index
        for index, argument in enumerate(command)
        if argument == option and index > benchmark_index
    ]
    if len(indices) != 1 or indices[0] + 1 >= len(command):
        raise ValueError(f"{location}: expected exactly one {option}")
    return indices[0], command[indices[0] + 1]


def normalize_profile_command(
    value: object,
    expected_external: str,
    location: str,
) -> tuple[list[str], str]:
    if (
        not isinstance(value, list)
        or not value
        or any(
            not isinstance(argument, str) or not argument
            for argument in value
        )
    ):
        raise ValueError(f"{location}: profile_command must be string argv")
    command = list(value)
    benchmark_index = find_benchmark(command, location)
    for option, expected in FIXED_OPTIONS.items():
        _, observed = option_value(
            command,
            benchmark_index,
            option,
            location,
        )
        if observed != expected:
            raise ValueError(
                f"{location}: expected {option}={expected}"
            )
    external_index, external_value = option_value(
        command,
        benchmark_index,
        EXTERNAL_TOGGLE,
        location,
    )
    if external_value != expected_external:
        raise ValueError(
            f"{location}: expected {EXTERNAL_TOGGLE}={expected_external}"
        )
    command[external_index + 1] = "<external-direct-publication>"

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
            if not output_value:
                raise ValueError(f"{location}: empty Nsight output path")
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
    expected_external: str,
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
        or any(
            character not in "0123456789abcdef"
            for character in binary_hash
        )
    ):
        raise ValueError(f"{location}: invalid gate_bench_sha256")
    return normalize_profile_command(
        manifest.get("profile_command"),
        expected_external,
        location,
    )


def optional_stage(
    parent: dict[str, Any],
    key: str,
    location: str,
) -> tuple[int, float, bool]:
    if key not in parent:
        raise ValueError(f"{location}: missing stage key")
    value = parent[key]
    if value is None:
        return 0, 0.0, False
    if not isinstance(value, dict):
        raise ValueError(f"{location}: stage is not an object or null")
    instances = count(
        value.get("instances"),
        f"{location}.instances",
        positive=True,
    )
    total_ns = number(
        value.get("total_ns"),
        f"{location}.total_ns",
        positive=True,
    )
    return instances, total_ns, True


def stage_comparison(
    off: tuple[int, float, bool],
    on: tuple[int, float, bool],
) -> dict[str, Any]:
    return {
        "present": {"off": off[2], "on": on[2]},
        "instances": comparison(off[0], on[0]),
        "total_ns": comparison(off[1], on[1]),
    }


def classifier_metric(
    off: dict[str, Any],
    on: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    off_parent = off.get("exact_block_classifiers")
    on_parent = on.get("exact_block_classifiers")
    if not isinstance(off_parent, dict) or not isinstance(on_parent, dict):
        raise ValueError("missing exact_block_classifiers")
    return stage_comparison(
        optional_stage(
            off_parent,
            key,
            f"off.exact_block_classifiers.{key}",
        ),
        optional_stage(
            on_parent,
            key,
            f"on.exact_block_classifiers.{key}",
        ),
    )


def breakdown_metric(
    off: dict[str, Any],
    on: dict[str, Any],
    key: str,
) -> dict[str, Any]:
    off_parent = off.get("kernel_time_breakdown")
    on_parent = on.get("kernel_time_breakdown")
    if not isinstance(off_parent, dict) or not isinstance(on_parent, dict):
        raise ValueError("missing kernel_time_breakdown")
    return stage_comparison(
        optional_stage(
            off_parent,
            key,
            f"off.kernel_time_breakdown.{key}",
        ),
        optional_stage(
            on_parent,
            key,
            f"on.kernel_time_breakdown.{key}",
        ),
    )


def api_metric(
    off: dict[str, Any],
    on: dict[str, Any],
    label: str,
    key: str,
) -> dict[str, Any]:
    off_parent = off.get("cuda_api_time_breakdown")
    on_parent = on.get("cuda_api_time_breakdown")
    if not isinstance(off_parent, dict) or not isinstance(on_parent, dict):
        raise ValueError("missing cuda_api_time_breakdown")
    if key not in off_parent or key not in on_parent:
        raise ValueError(f"missing CUDA API family: {label}")
    off_value = off_parent[key]
    on_value = on_parent[key]
    if not isinstance(off_value, dict) or not isinstance(on_value, dict):
        raise ValueError(f"CUDA API family is absent: {label}")
    off_calls = count(
        off_value.get("calls"),
        f"off.cuda_api_time_breakdown.{key}.calls",
        positive=True,
    )
    on_calls = count(
        on_value.get("calls"),
        f"on.cuda_api_time_breakdown.{key}.calls",
        positive=True,
    )
    off_time = number(
        off_value.get("total_ns"),
        f"off.cuda_api_time_breakdown.{key}.total_ns",
        positive=True,
    )
    on_time = number(
        on_value.get("total_ns"),
        f"on.cuda_api_time_breakdown.{key}.total_ns",
        positive=True,
    )
    return {
        "manifest_family": key,
        "calls": comparison(off_calls, on_calls),
        "total_ns": comparison(off_time, on_time),
    }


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
            "profile commands differ beyond output path and external toggle"
        )
    if output_off == output_on:
        raise ValueError("profile pair must use distinct Nsight output paths")
    off_kernel_total = number(
        off.get("kernel_time_total_ns"),
        "off.kernel_time_total_ns",
        positive=True,
    )
    on_kernel_total = number(
        on.get("kernel_time_total_ns"),
        "on.kernel_time_total_ns",
        positive=True,
    )
    off_api_total = number(
        off.get("cuda_api_time_total_ns"),
        "off.cuda_api_time_total_ns",
        positive=True,
    )
    on_api_total = number(
        on.get("cuda_api_time_total_ns"),
        "on.cuda_api_time_total_ns",
        positive=True,
    )
    off_api_breakdown = off.get("cuda_api_time_breakdown")
    on_api_breakdown = on.get("cuda_api_time_breakdown")
    if (
        not isinstance(off_api_breakdown, dict)
        or not isinstance(on_api_breakdown, dict)
        or "device_synchronize" not in off_api_breakdown
        or "device_synchronize" not in on_api_breakdown
    ):
        raise ValueError("missing device_synchronize presence evidence")
    if (
        off_api_breakdown["device_synchronize"] is not None
        or on_api_breakdown["device_synchronize"] is not None
    ):
        raise ValueError(
            "device_synchronize is present; synchronization aggregation "
            "must be extended before comparison"
        )

    stages: dict[str, Any] = {}
    for label, key in CLASSIFIER_STAGES.items():
        stages[label] = classifier_metric(off, on, key)
    for label, key in BREAKDOWN_STAGES.items():
        stages[label] = breakdown_metric(off, on, key)
    api_families = {
        label: api_metric(off, on, label, key)
        for label, key in API_FAMILIES.items()
    }
    return {
        "schema_version": 1,
        "experiment": "direct-publication-cuda-profile-pair-summary",
        "status": "PASS",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "claim_scope": (
            "exploratory same-binary direct-publication mechanism "
            "diagnostic; not performance-claim evidence"
        ),
        "comparison_direction": {
            "delta": "direct_publication_on_minus_off",
            "ratio": "direct_publication_off_over_on",
            "fractional_reduction": (
                "(direct_publication_off-direct_publication_on)"
                "/direct_publication_off"
            ),
            "zero_denominator_policy": (
                "undefined ratios are null with an explicit status"
            ),
        },
        "inputs": {
            "direct_publication_off": {
                "manifest": off_path,
                "manifest_sha256": off_sha256,
            },
            "direct_publication_on": {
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
                "external_all_active_direct_commit_off_vs_on",
            ],
            "fixed_policy": {
                "internal_all_active_direct_commit": False,
                "active_id_orbit_planner": True,
                "sorted_inverse_publication_fast_path": True,
            },
            "normalized_profile_command": normalized_off,
        },
        "kernel_metrics": {
            "total_ns": comparison(off_kernel_total, on_kernel_total),
            "stages": stages,
        },
        "cuda_api_metrics": {
            "total_ns": comparison(off_api_total, on_api_total),
            "families": api_families,
            "synchronization_scope": (
                "event_synchronize; device_synchronize absent in both"
            ),
            "device_synchronize_present": {
                "off": False,
                "on": False,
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
            "direct_publication_off": off_sha256,
            "direct_publication_on": on_sha256,
        },
        "qualification": "exploratory_only",
        "promotion_eligible": False,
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
        raise SystemExit(
            f"summarize_direct_publication_profile_pair: {error}"
        ) from error
