#!/usr/bin/env python3
"""Run and seal the same-binary sorted-inverse publication A/B."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_DENSITIES = (1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0)
PROVENANCE_KEYS = (
    "device",
    "hostname",
    "git_sha",
    "version",
    "build_type",
    "build_flags",
    "compiler",
    "cuda_runtime_version",
    "cuda_driver_version",
    "compute_capability",
    "compiled_cuda_architectures",
    "power_profile",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(
        path,
        json.dumps(value, indent=2, sort_keys=True) + "\n",
    )


def integer(value: Any, label: str, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} is invalid",
    )
    return value


def finite(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} is invalid",
    )
    return float(value)


def density_key(value: Any) -> str:
    return format(finite(value, "density"), ".12g")


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "config root is not an object")
    required_identity = {
        "schema_version": 1,
        "experiment": "jetson-sorted-inverse-ab",
        "binary": "build-cuquantum/cuda_gate_bench",
        "workload": "single-external-hadamard",
        "qubits": 18,
        "block_bits": 10,
        "target": 17,
        "gate": "h",
        "precision": "fp32",
        "timed_iterations_per_process": 1,
        "pair_order": "alternating_even_radix_off_first",
        "certified_support": False,
        "trace_orbit_activity": False,
        "deferred_monomial_epoch": False,
        "affine_phase_compiler": False,
        "block_phase_frame": False,
        "active_id_orbit_planner": True,
        "external_all_active_direct_commit": False,
        "zero_estimator_shadow": False,
        "gate_scratch_reuse": True,
        "final_export": True,
        "clock_control": "uncontrolled",
        "claim_scope": (
            "exploratory_same_binary_single_gate_mechanism_microbenchmark"
        ),
    }
    require(
        all(value.get(key) == expected for key, expected in required_identity.items()),
        "config changes the sealed sorted-inverse mechanism comparison",
    )
    require(
        tuple(float(item) for item in value.get("densities", []))
        == EXPECTED_DENSITIES,
        "config density set or order differs",
    )
    require(
        integer(value.get("warmup_pairs"), "warmup pairs", 3) >= 3,
        "at least three warmup pairs are required",
    )
    require(
        integer(value.get("measured_pairs"), "measured pairs", 20) >= 20,
        "at least twenty measured pairs are required",
    )
    integer(value.get("seed"), "seed")
    require(
        isinstance(value.get("power_profile_label"), str)
        and value["power_profile_label"],
        "power profile label is missing",
    )
    return value


def percentile_nearest_rank(
    values: list[float], probability: float
) -> float:
    require(values, "percentile input is empty")
    require(0.0 < probability <= 1.0, "percentile is invalid")
    ordered = sorted(values)
    return ordered[max(1, math.ceil(probability * len(ordered))) - 1]


def geometric_mean(values: list[float]) -> float:
    require(values, "geometric-mean input is empty")
    require(all(value > 0.0 for value in values), "ratios must be positive")
    return math.exp(math.fsum(math.log(value) for value in values) / len(values))


def on_off(value: bool) -> str:
    return "on" if value else "off"


def command_for(
    binary: Path, config: dict[str, Any], *, fast_path: bool
) -> list[str]:
    return [
        str(binary),
        "--qubits",
        str(config["qubits"]),
        "--block-bits",
        str(config["block_bits"]),
        "--target",
        str(config["target"]),
        "--gate",
        str(config["gate"]),
        "--precision",
        str(config["precision"]),
        "--seed",
        str(config["seed"]),
        "--warmup",
        "0",
        "--iterations",
        str(config["timed_iterations_per_process"]),
        "--certified-support",
        on_off(config["certified_support"]),
        "--trace-orbit-activity",
        on_off(config["trace_orbit_activity"]),
        "--deferred-monomial-epoch",
        on_off(config["deferred_monomial_epoch"]),
        "--affine-phase-compiler",
        on_off(config["affine_phase_compiler"]),
        "--block-phase-frame",
        on_off(config["block_phase_frame"]),
        "--active-id-orbit-planner",
        on_off(config["active_id_orbit_planner"]),
        "--external-all-active-direct-commit",
        on_off(config["external_all_active_direct_commit"]),
        "--sorted-inverse-publication-fast-path",
        on_off(fast_path),
        "--zero-estimator-shadow",
        on_off(config["zero_estimator_shadow"]),
        "--gate-scratch-reuse",
        on_off(config["gate_scratch_reuse"]),
        "--final-export",
        on_off(config["final_export"]),
    ]


def parse_jsonl_text(value: str, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(value.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank JSONL row")
        row = json.loads(line)
        require(
            isinstance(row, dict),
            f"{label}:{line_number}: row is not an object",
        )
        rows.append(row)
    require(rows, f"{label}: no JSONL rows")
    return rows


def _common_identity(
    row: dict[str, Any],
    config: dict[str, Any],
    *,
    fast_path: bool,
    label: str,
) -> None:
    require(
        row.get("schema_version") == 1
        and row.get("benchmark") == "cuda_gate"
        and row.get("qubits") == config["qubits"]
        and row.get("block_bits") == config["block_bits"]
        and row.get("gate") == config["gate"]
        and row.get("precision") == config["precision"]
        and row.get("target_signature") == str(config["target"])
        and row.get("control_count") == 0
        and row.get("sorted_inverse_publication_fast_path") is fast_path
        and row.get("active_id_orbit_planner") is True
        and row.get("external_all_active_direct_commit") is False
        and row.get("trace_orbit_activity") is False
        and row.get("power_profile") == config["power_profile_label"],
        f"{label}: benchmark or policy identity differs",
    )


def validate_run_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    fast_path: bool,
    label: str,
) -> dict[str, Any]:
    require(
        len(rows) == len(EXPECTED_DENSITIES) * 4,
        f"{label}: expected exactly 16 raw/finalize rows",
    )
    record_types = {row.get("record_type") for row in rows}
    require(
        record_types == {"cuda_gate_raw", "cuda_gate_finalize"},
        f"{label}: unexpected record types",
    )
    expected_provenance: dict[str, Any] | None = None
    metrics: dict[str, dict[str, Any]] = {}
    for density_index, expected_density in enumerate(EXPECTED_DENSITIES):
        key = density_key(expected_density)
        matching = [
            row
            for row in rows
            if density_key(row.get("requested_block_density")) == key
        ]
        require(len(matching) == 4, f"{label}/{key}: wrong row count")
        by_kind_backend = {
            (row.get("record_type"), row.get("backend")): row
            for row in matching
        }
        require(
            set(by_kind_backend)
            == {
                ("cuda_gate_raw", "dense_cuda"),
                ("cuda_gate_raw", "block_sparse_cuda"),
                ("cuda_gate_finalize", "dense_cuda"),
                ("cuda_gate_finalize", "block_sparse_cuda"),
            },
            f"{label}/{key}: backend/record coverage differs",
        )
        expected_seed = config["seed"] + density_index
        for row in matching:
            _common_identity(
                row,
                config,
                fast_path=fast_path,
                label=f"{label}/{key}",
            )
            require(
                finite(
                    row.get("requested_block_density"),
                    f"{label}/{key}: requested density",
                )
                == expected_density
                and row.get("seed") == expected_seed,
                f"{label}/{key}: state seed or density differs",
            )
            provenance = {name: row.get(name) for name in PROVENANCE_KEYS}
            if expected_provenance is None:
                expected_provenance = provenance
            require(
                provenance == expected_provenance,
                f"{label}/{key}: provenance drifts within process",
            )
        raw_dense = by_kind_backend[("cuda_gate_raw", "dense_cuda")]
        raw_sparse = by_kind_backend[
            ("cuda_gate_raw", "block_sparse_cuda")
        ]
        final_dense = by_kind_backend[
            ("cuda_gate_finalize", "dense_cuda")
        ]
        final_sparse = by_kind_backend[
            ("cuda_gate_finalize", "block_sparse_cuda")
        ]
        pre_digests = {row.get("pre_state_digest") for row in matching}
        require(
            len(pre_digests) == 1
            and isinstance(next(iter(pre_digests)), str)
            and str(next(iter(pre_digests))).startswith("fnv1a64:"),
            f"{label}/{key}: pre-state digest differs",
        )
        require(
            raw_dense.get("pre_state_policy")
            == "fresh_backend_import_per_iteration"
            and raw_sparse.get("pre_state_policy")
            == "fresh_backend_import_per_iteration"
            and raw_dense.get("warmup_iterations") == 0
            and raw_sparse.get("warmup_iterations") == 0
            and raw_dense.get("measured_iterations") == 1
            and raw_sparse.get("measured_iterations") == 1
            and raw_dense.get("iteration") == 0
            and raw_sparse.get("iteration") == 0
            and raw_dense.get("timing_scope")
            == "host_wall_Backend::ApplyGate"
            and raw_sparse.get("timing_scope")
            == "host_wall_Backend::ApplyGate",
            f"{label}/{key}: timed fixed-pre-state contract differs",
        )
        require(
            raw_sparse.get("data_motion") == "sparse_payload_kernel"
            and raw_sparse.get("directory_materialized") is False
            and integer(
                raw_sparse.get("candidate_blocks"),
                f"{label}/{key}: candidate blocks",
                1,
            )
            > 0
            and integer(
                raw_sparse.get("active_blocks"),
                f"{label}/{key}: active blocks",
                1,
            )
            > 0,
            f"{label}/{key}: sparse compaction/publication did not run",
        )
        expected_radix = 0 if fast_path else 1
        expected_sorted = 1 if fast_path else 0
        for sparse_row in (raw_sparse, final_sparse):
            require(
                sparse_row.get("structural_zero_authority")
                == "exact_candidate_payload_witness"
                and sparse_row.get("structural_false_zero_events") == 0
                and sparse_row.get("sparse_inverse_radix_sort_builds")
                == expected_radix
                and sparse_row.get(
                    "sparse_inverse_sorted_validation_builds"
                )
                == expected_sorted,
                f"{label}/{key}: sparse publication counters differ",
            )
        for dense_row in (raw_dense, final_dense):
            require(
                dense_row.get("structural_zero_authority")
                == "not_applicable"
                and dense_row.get("structural_false_zero_events") == 0
                and dense_row.get("sparse_inverse_radix_sort_builds") == 0
                and dense_row.get(
                    "sparse_inverse_sorted_validation_builds"
                )
                == 0,
                f"{label}/{key}: dense row fabricated sparse evidence",
            )
        final_digests = {
            final_dense.get("final_state_digest"),
            final_sparse.get("final_state_digest"),
        }
        require(
            len(final_digests) == 1
            and isinstance(next(iter(final_digests)), str)
            and str(next(iter(final_digests))).startswith("fnv1a64:")
            and final_dense.get("final_export_enabled") is True
            and final_sparse.get("final_export_enabled") is True
            and final_dense.get("final_state_amplitudes")
            == (1 << config["qubits"])
            and final_sparse.get("final_state_amplitudes")
            == (1 << config["qubits"]),
            f"{label}/{key}: dense/sparse full-state digest differs",
        )
        elapsed_ns = finite(
            raw_sparse.get("elapsed_ns"), f"{label}/{key}: elapsed time"
        )
        require(elapsed_ns > 0.0, f"{label}/{key}: nonpositive elapsed time")
        metrics[key] = {
            "elapsed_ns": elapsed_ns,
            "case_id": raw_sparse.get("case_id"),
            "pre_state_digest": next(iter(pre_digests)),
            "final_state_digest": next(iter(final_digests)),
            "gate_semantic_digest": raw_sparse.get("gate_semantic_digest"),
            "candidate_blocks": raw_sparse.get("candidate_blocks"),
            "input_active_blocks": raw_sparse.get("input_active_blocks"),
            "output_active_blocks": raw_sparse.get("active_blocks"),
            "structural_false_zero_events": 0,
            "sparse_inverse_radix_sort_builds": expected_radix,
            "sparse_inverse_sorted_validation_builds": expected_sorted,
        }
    require(expected_provenance is not None, f"{label}: no provenance")
    return {"provenance": expected_provenance, "densities": metrics}


def read_validated_run(
    path: Path,
    config: dict[str, Any],
    *,
    fast_path: bool,
) -> dict[str, Any]:
    require(path.is_file(), f"missing raw output {path.name}")
    return validate_run_rows(
        parse_jsonl_text(path.read_text(encoding="utf-8"), path.name),
        config,
        fast_path=fast_path,
        label=path.name,
    )


def summarize_raw(
    raw_dir: Path, config: dict[str, Any]
) -> dict[str, Any]:
    measured: dict[tuple[int, str], dict[str, Any]] = {}
    reference_provenance: dict[str, Any] | None = None
    reference_identity: dict[tuple[str, str], Any] = {}
    for pair in range(config["measured_pairs"]):
        for mode in ("on", "off"):
            record = read_validated_run(
                raw_dir / f"measure-{pair:02d}-{mode}.jsonl",
                config,
                fast_path=mode == "on",
            )
            measured[(pair, mode)] = record
            if reference_provenance is None:
                reference_provenance = record["provenance"]
            require(
                record["provenance"] == reference_provenance,
                f"pair {pair}/{mode}: build or hardware provenance differs",
            )
            for density, item in record["densities"].items():
                for key in (
                    "case_id",
                    "pre_state_digest",
                    "final_state_digest",
                    "gate_semantic_digest",
                    "candidate_blocks",
                    "input_active_blocks",
                    "output_active_blocks",
                ):
                    identity_key = (density, key)
                    if identity_key not in reference_identity:
                        reference_identity[identity_key] = item[key]
                    require(
                        item[key] == reference_identity[identity_key],
                        f"pair {pair}/{mode}/{density}: state/circuit differs",
                    )
    density_results: dict[str, Any] = {}
    density_paired_medians: list[float] = []
    all_paired_ratios: list[float] = []
    for density in (density_key(value) for value in EXPECTED_DENSITIES):
        on_values: list[float] = []
        off_values: list[float] = []
        paired_ratios: list[float] = []
        for pair in range(config["measured_pairs"]):
            on_elapsed = measured[(pair, "on")]["densities"][density][
                "elapsed_ns"
            ]
            off_elapsed = measured[(pair, "off")]["densities"][density][
                "elapsed_ns"
            ]
            on_values.append(on_elapsed)
            off_values.append(off_elapsed)
            paired_ratios.append(off_elapsed / on_elapsed)
        paired_median = statistics.median(paired_ratios)
        density_paired_medians.append(paired_median)
        all_paired_ratios.extend(paired_ratios)
        first_on = measured[(0, "on")]["densities"][density]
        first_off = measured[(0, "off")]["densities"][density]
        density_results[density] = {
            "requested_block_density": float(density),
            "measured_pairs": config["measured_pairs"],
            "sorted_fast_path_on": {
                "median_elapsed_ns": statistics.median(on_values),
                "p90_elapsed_ns": percentile_nearest_rank(on_values, 0.90),
                "minimum_elapsed_ns": min(on_values),
                "maximum_elapsed_ns": max(on_values),
                "radix_sort_builds_per_gate": first_on[
                    "sparse_inverse_radix_sort_builds"
                ],
                "sorted_validation_builds_per_gate": first_on[
                    "sparse_inverse_sorted_validation_builds"
                ],
            },
            "sorted_fast_path_off": {
                "median_elapsed_ns": statistics.median(off_values),
                "p90_elapsed_ns": percentile_nearest_rank(off_values, 0.90),
                "minimum_elapsed_ns": min(off_values),
                "maximum_elapsed_ns": max(off_values),
                "radix_sort_builds_per_gate": first_off[
                    "sparse_inverse_radix_sort_builds"
                ],
                "sorted_validation_builds_per_gate": first_off[
                    "sparse_inverse_sorted_validation_builds"
                ],
            },
            "paired_ratio_direction": (
                "sorted_fast_path_off_elapsed_ns_over_"
                "sorted_fast_path_on_elapsed_ns"
            ),
            "paired_ratio_median": paired_median,
            "paired_ratio_p90_nearest_rank": percentile_nearest_rank(
                paired_ratios, 0.90
            ),
            "ratio_of_marginal_medians": (
                statistics.median(off_values) / statistics.median(on_values)
            ),
            "ratio_of_marginal_p90_latencies": (
                percentile_nearest_rank(off_values, 0.90)
                / percentile_nearest_rank(on_values, 0.90)
            ),
            "pre_state_digest": first_on["pre_state_digest"],
            "final_state_digest": first_on["final_state_digest"],
            "candidate_blocks": first_on["candidate_blocks"],
            "input_active_blocks": first_on["input_active_blocks"],
            "output_active_blocks": first_on["output_active_blocks"],
            "structural_false_zero_events": 0,
        }
    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "PASS",
        "claim_scope": config["claim_scope"],
        "claim_qualified": False,
        "clock_control": config["clock_control"],
        "clock_limitation": (
            "Jetson clocks were not privilege-locked; timing is "
            "exploratory-only."
        ),
        "binary_identity": "one_sha256_identical_binary_for_on_and_off",
        "pair_order": config["pair_order"],
        "warmup_pairs": config["warmup_pairs"],
        "measured_pairs": config["measured_pairs"],
        "timed_iterations_per_process": 1,
        "timing_scope": config["timing_scope"],
        "correctness_scope": (
            "full_state_export_digest_equal_across_dense_sparse_on_off"
        ),
        "provenance": reference_provenance,
        "densities": density_results,
        "aggregate_geomean_of_density_paired_medians": geometric_mean(
            density_paired_medians
        ),
        "aggregate_geomean_of_all_paired_ratios": geometric_mean(
            all_paired_ratios
        ),
        "aggregate_pair_samples": len(all_paired_ratios),
        "structural_false_zero_events": 0,
    }


def raw_hash_manifest(raw_dir: Path) -> dict[str, Any]:
    entries = []
    for path in sorted(raw_dir.iterdir()):
        if (
            not path.is_file()
            or path.name == "raw-hash-manifest.json"
            or path.suffix == ".tmp"
        ):
            continue
        entries.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    require(entries, "raw hash manifest has no source files")
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": "all_files_except_this_manifest_and_temporary_files",
        "files": entries,
        "aggregate_sha256": hashlib.sha256(
            canonical_bytes(entries)
        ).hexdigest(),
    }


def verify_raw_hash_manifest(raw_dir: Path) -> dict[str, Any]:
    path = raw_dir / "raw-hash-manifest.json"
    require(path.is_file(), "raw hash manifest is missing")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    expected = raw_hash_manifest(raw_dir)
    require(recorded == expected, "raw hash manifest differs")
    return recorded


def capture_environment(config: dict[str, Any]) -> dict[str, Any]:
    completed = subprocess.run(
        ["nvpmodel", "-q"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "schema_version": 1,
        "power_profile_label": config["power_profile_label"],
        "clock_control": config["clock_control"],
        "claim_qualified": False,
        "clock_lock_evidence": "unavailable_not_privilege_locked",
        "nvpmodel_query": {
            "command": ["nvpmodel", "-q"],
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        },
    }


def run_one(
    command: list[str],
    output: Path,
    config: dict[str, Any],
    *,
    fast_path: bool,
) -> None:
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = config["power_profile_label"]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
        env=environment,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{output.name} failed with exit {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    require(
        completed.stderr == "",
        f"{output.name}: benchmark emitted unexpected stderr",
    )
    rows = parse_jsonl_text(completed.stdout, output.name)
    validate_run_rows(
        rows,
        config,
        fast_path=fast_path,
        label=output.name,
    )
    atomic_text(output, completed.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-sorted-inverse-ab.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    config_path = (ROOT / arguments.config).resolve()
    config = load_config(config_path)
    binary = (ROOT / config["binary"]).resolve()
    platform = (ROOT / config["platform_profile"]).resolve()
    output_dir = (ROOT / arguments.output_dir).resolve()
    summary_path = (ROOT / arguments.summary).resolve()
    summary_hash_path = summary_path.with_suffix(".sha256.json")
    require(binary.is_file(), f"missing binary: {binary}")
    require(platform.is_file(), f"missing platform profile: {platform}")
    require(not output_dir.exists(), f"output directory exists: {output_dir}")
    require(not summary_path.exists(), f"summary exists: {summary_path}")
    require(
        not summary_hash_path.exists(),
        f"summary hash exists: {summary_hash_path}",
    )
    output_dir.mkdir(parents=True)
    atomic_json(output_dir / "environment.json", capture_environment(config))
    started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    for phase, pair_count in (
        ("warmup", config["warmup_pairs"]),
        ("measure", config["measured_pairs"]),
    ):
        for pair in range(pair_count):
            order = ("off", "on") if pair % 2 == 0 else ("on", "off")
            for mode in order:
                output = output_dir / f"{phase}-{pair:02d}-{mode}.jsonl"
                run_one(
                    command_for(binary, config, fast_path=mode == "on"),
                    output,
                    config,
                    fast_path=mode == "on",
                )
    result = summarize_raw(output_dir, config)
    manifest = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "complete",
        "started_utc": started,
        "completed_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "source_config": str(arguments.config),
        "source_config_sha256": sha256(config_path),
        "platform_profile": config["platform_profile"],
        "platform_profile_sha256": sha256(platform),
        "binary": config["binary"],
        "binary_sha256": sha256(binary),
        "pair_order": config["pair_order"],
        "warmup_pairs": config["warmup_pairs"],
        "measured_pairs": config["measured_pairs"],
        "clock_control": config["clock_control"],
        "claim_qualified": False,
        "result": result,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    hashes = raw_hash_manifest(output_dir)
    atomic_json(output_dir / "raw-hash-manifest.json", hashes)
    result["source_config_sha256"] = manifest["source_config_sha256"]
    result["platform_profile_sha256"] = manifest[
        "platform_profile_sha256"
    ]
    result["binary_sha256"] = manifest["binary_sha256"]
    result["raw_hash_aggregate_sha256"] = hashes["aggregate_sha256"]
    atomic_json(summary_path, result)
    atomic_json(
        summary_hash_path,
        {
            "schema_version": 1,
            "algorithm": "sha256",
            "path": summary_path.name,
            "size_bytes": summary_path.stat().st_size,
            "sha256": sha256(summary_path),
            "raw_hash_aggregate_sha256": hashes["aggregate_sha256"],
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_dir": str(output_dir),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "raw_hash_aggregate_sha256": hashes["aggregate_sha256"],
                "aggregate_geomean": result[
                    "aggregate_geomean_of_density_paired_medians"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"run_sorted_inverse_ab: {error}", file=sys.stderr)
        raise SystemExit(1)
