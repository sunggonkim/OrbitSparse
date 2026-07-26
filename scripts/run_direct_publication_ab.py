#!/usr/bin/env python3
"""Run and seal the external all-active direct-publication A/B.

The two arms invoke one SHA-identical ``cuda_gate_bench`` binary and differ
only in ``--external-all-active-direct-commit``.  Every process emits both a
dense and sparse full-state replay.  The runner refuses timing data unless the
states, exact-active authority, false-zero audit, and path-specific counters
all agree with the preregistered mechanism contract.
"""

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
COUNTER_KEYS = (
    "external_all_active_direct_commits",
    "sparse_inverse_radix_sort_builds",
    "sparse_inverse_sorted_validation_builds",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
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
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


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
        "experiment": "jetson-external-direct-publication-ab",
        "binary": "build-cuquantum/cuda_gate_bench",
        "workload": "single-external-hadamard",
        "qubits": 18,
        "block_bits": 10,
        "target": 17,
        "gate": "h",
        "precision": "fp32",
        "timed_iterations_per_process": 1,
        "pair_order": (
            "alternating_even_direct_publication_off_first"
        ),
        "certified_support": False,
        "trace_orbit_activity": False,
        "deferred_monomial_epoch": False,
        "affine_phase_compiler": False,
        "block_phase_frame": False,
        "internal_all_active_direct_commit": False,
        "active_id_orbit_planner": True,
        "sorted_inverse_publication_fast_path": True,
        "zero_estimator_shadow": False,
        "gate_scratch_reuse": True,
        "final_export": True,
        "exact_active_count_authority": (
            "exact_candidate_payload_witness_and_candidate_equals_active"
        ),
        "clock_control": "uncontrolled",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "claim_scope": (
            "exploratory_same_binary_external_all_active_"
            "direct_publication_microbenchmark"
        ),
    }
    require(
        all(
            value.get(key) == expected
            for key, expected in required_identity.items()
        ),
        "config changes the sealed direct-publication comparison",
    )
    require(
        tuple(float(item) for item in value.get("densities", []))
        == EXPECTED_DENSITIES,
        "config density set or order differs",
    )
    require(
        integer(value.get("warmup_pairs"), "warmup pairs", 3) == 3,
        "exactly three warmup pairs are preregistered",
    )
    require(
        integer(value.get("measured_pairs"), "measured pairs", 20) == 20,
        "exactly twenty measured pairs are preregistered",
    )
    expected_counters = {
        "direct_publication_on": {
            "external_all_active_direct_commits": 1,
            "sparse_inverse_radix_sort_builds": 1,
            "sparse_inverse_sorted_validation_builds": 0,
        },
        "direct_publication_off": {
            "external_all_active_direct_commits": 0,
            "sparse_inverse_radix_sort_builds": 0,
            "sparse_inverse_sorted_validation_builds": 1,
        },
    }
    require(
        value.get("expected_counters") == expected_counters,
        "direct-publication counter contract differs",
    )
    integer(value.get("seed"), "seed")
    require(
        isinstance(value.get("platform_profile"), str)
        and value["platform_profile"]
        and isinstance(value.get("power_profile_label"), str)
        and value["power_profile_label"],
        "platform identity is missing",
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
    return math.exp(
        math.fsum(math.log(value) for value in values) / len(values)
    )


def on_off(value: bool) -> str:
    return "on" if value else "off"


def command_for(
    binary: Path,
    config: dict[str, Any],
    *,
    direct_publication: bool,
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
        "--internal-all-active-direct-commit",
        on_off(config["internal_all_active_direct_commit"]),
        "--active-id-orbit-planner",
        on_off(config["active_id_orbit_planner"]),
        "--sorted-inverse-publication-fast-path",
        on_off(config["sorted_inverse_publication_fast_path"]),
        "--external-all-active-direct-commit",
        on_off(direct_publication),
        "--zero-estimator-shadow",
        on_off(config["zero_estimator_shadow"]),
        "--gate-scratch-reuse",
        on_off(config["gate_scratch_reuse"]),
        "--final-export",
        on_off(config["final_export"]),
    ]


def validate_command_pair(
    off_command: list[str],
    on_command: list[str],
) -> None:
    require(
        len(off_command) == len(on_command) and off_command,
        "A/B commands have different shapes",
    )
    toggle_indices = [
        index
        for index, argument in enumerate(off_command)
        if argument == "--external-all-active-direct-commit"
    ]
    require(
        len(toggle_indices) == 1,
        "A/B command lacks one external direct-publication toggle",
    )
    toggle_value_index = toggle_indices[0] + 1
    require(
        toggle_value_index < len(off_command)
        and off_command[toggle_value_index] == "off"
        and on_command[toggle_value_index] == "on"
        and [
            index
            for index, (off, on) in enumerate(
                zip(off_command, on_command, strict=True)
            )
            if off != on
        ]
        == [toggle_value_index],
        "A/B commands differ beyond the external direct-publication toggle",
    )


def parse_jsonl_text(value: str, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(value.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank row")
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
    direct_publication: bool,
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
        and row.get("internal_all_active_direct_commit") is False
        and row.get("external_all_active_direct_commit")
        is direct_publication
        and row.get("sorted_inverse_publication_fast_path") is True
        and row.get("active_id_orbit_planner") is True
        and row.get("trace_orbit_activity") is False
        and row.get("power_profile") == config["power_profile_label"],
        f"{label}: benchmark or policy identity differs",
    )


def expected_counters(
    config: dict[str, Any],
    direct_publication: bool,
) -> dict[str, int]:
    arm = (
        "direct_publication_on"
        if direct_publication
        else "direct_publication_off"
    )
    counters = config["expected_counters"][arm]
    return {
        key: integer(counters.get(key), f"{arm}.{key}")
        for key in COUNTER_KEYS
    }


def validate_run_rows(
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    direct_publication: bool,
    label: str,
) -> dict[str, Any]:
    require(
        len(rows) == len(EXPECTED_DENSITIES) * 4,
        f"{label}: expected exactly 16 raw/finalize rows",
    )
    require(
        {row.get("record_type") for row in rows}
        == {"cuda_gate_raw", "cuda_gate_finalize"},
        f"{label}: unexpected record types",
    )
    counters = expected_counters(config, direct_publication)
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
                direct_publication=direct_publication,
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
        case_ids = {row.get("case_id") for row in matching}
        gate_digests = {
            row.get("gate_semantic_digest") for row in matching
        }
        require(
            len(pre_digests) == 1
            and isinstance(next(iter(pre_digests)), str)
            and str(next(iter(pre_digests))).startswith("fnv1a64:"),
            f"{label}/{key}: pre-state digest differs",
        )
        require(
            len(case_ids) == 1
            and isinstance(next(iter(case_ids)), str)
            and next(iter(case_ids))
            and len(gate_digests) == 1
            and isinstance(next(iter(gate_digests)), str)
            and next(iter(gate_digests)),
            f"{label}/{key}: case or gate identity differs",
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

        candidate_blocks = integer(
            raw_sparse.get("candidate_blocks"),
            f"{label}/{key}: candidate blocks",
            1,
        )
        active_blocks = integer(
            raw_sparse.get("active_blocks"),
            f"{label}/{key}: active blocks",
            1,
        )
        input_active_blocks = integer(
            raw_sparse.get("input_active_blocks"),
            f"{label}/{key}: input active blocks",
            1,
        )
        trace_input_active_blocks = integer(
            raw_sparse.get("trace_input_active_blocks"),
            f"{label}/{key}: trace input active blocks",
            1,
        )
        require(
            raw_sparse.get("data_motion") == "sparse_payload_kernel"
            and raw_sparse.get("directory_materialized") is False
            and candidate_blocks == active_blocks
            and trace_input_active_blocks == input_active_blocks
            and raw_sparse.get("structural_zero_decisions") == 0,
            f"{label}/{key}: exact-active count authority differs",
        )
        for sparse_row in (raw_sparse, final_sparse):
            require(
                sparse_row.get("structural_zero_authority")
                == "exact_candidate_payload_witness"
                and sparse_row.get("structural_zero_decisions") == 0
                and sparse_row.get("structural_false_zero_events") == 0
                and all(
                    sparse_row.get(counter) == expected
                    for counter, expected in counters.items()
                ),
                f"{label}/{key}: sparse direct-publication counters differ",
            )
        for dense_row in (raw_dense, final_dense):
            require(
                dense_row.get("structural_zero_authority")
                == "not_applicable"
                and dense_row.get("structural_zero_decisions") == 0
                and dense_row.get("structural_false_zero_events") == 0
                and all(dense_row.get(counter) == 0 for counter in COUNTER_KEYS),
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
            raw_sparse.get("elapsed_ns"),
            f"{label}/{key}: elapsed time",
        )
        require(elapsed_ns > 0.0, f"{label}/{key}: nonpositive elapsed")
        metrics[key] = {
            "elapsed_ns": elapsed_ns,
            "case_id": next(iter(case_ids)),
            "pre_state_digest": next(iter(pre_digests)),
            "final_state_digest": next(iter(final_digests)),
            "gate_semantic_digest": next(iter(gate_digests)),
            "candidate_blocks": candidate_blocks,
            "input_active_blocks": input_active_blocks,
            "output_active_blocks": active_blocks,
            "peak_allocated_bytes": integer(
                raw_sparse.get("peak_allocated_bytes"),
                f"{label}/{key}: peak allocated bytes",
                1,
            ),
            "structural_false_zero_events": 0,
            **counters,
        }
    require(expected_provenance is not None, f"{label}: no provenance")
    return {"provenance": expected_provenance, "densities": metrics}


def read_validated_run(
    path: Path,
    config: dict[str, Any],
    *,
    direct_publication: bool,
) -> dict[str, Any]:
    require(path.is_file(), f"missing raw output {path.name}")
    return validate_run_rows(
        parse_jsonl_text(path.read_text(encoding="utf-8"), path.name),
        config,
        direct_publication=direct_publication,
        label=path.name,
    )


def expected_jsonl_names(config: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for phase, pair_count in (
        ("warmup", config["warmup_pairs"]),
        ("measure", config["measured_pairs"]),
    ):
        for pair in range(pair_count):
            names.add(f"{phase}-{pair:02d}-off.jsonl")
            names.add(f"{phase}-{pair:02d}-on.jsonl")
    return names


def validate_pre_summary_file_set(
    raw_dir: Path,
    config: dict[str, Any],
) -> None:
    actual = {
        path.name
        for path in raw_dir.iterdir()
        if path.is_file()
    }
    expected = expected_jsonl_names(config) | {"environment.json"}
    require(actual == expected, "raw pre-summary file set differs")
    environment = json.loads(
        (raw_dir / "environment.json").read_text(encoding="utf-8")
    )
    require(
        isinstance(environment, dict)
        and environment.get("schema_version") == 1
        and environment.get("qualification") == "exploratory_only"
        and environment.get("promotion_eligible") is False
        and environment.get("clock_control") == config["clock_control"],
        "raw environment qualification differs",
    )


def summarize_raw(
    raw_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    validate_pre_summary_file_set(raw_dir, config)
    runs: dict[tuple[str, int, str], dict[str, Any]] = {}
    reference_provenance: dict[str, Any] | None = None
    reference_identity: dict[tuple[str, str], Any] = {}
    for phase, pair_count in (
        ("warmup", config["warmup_pairs"]),
        ("measure", config["measured_pairs"]),
    ):
        for pair in range(pair_count):
            for mode in ("on", "off"):
                record = read_validated_run(
                    raw_dir / f"{phase}-{pair:02d}-{mode}.jsonl",
                    config,
                    direct_publication=mode == "on",
                )
                runs[(phase, pair, mode)] = record
                if reference_provenance is None:
                    reference_provenance = record["provenance"]
                require(
                    record["provenance"] == reference_provenance,
                    f"{phase}/{pair}/{mode}: provenance differs",
                )
                for density, item in record["densities"].items():
                    for identity in (
                        "case_id",
                        "pre_state_digest",
                        "final_state_digest",
                        "gate_semantic_digest",
                        "candidate_blocks",
                        "input_active_blocks",
                        "output_active_blocks",
                    ):
                        identity_key = (density, identity)
                        if identity_key not in reference_identity:
                            reference_identity[identity_key] = item[identity]
                        require(
                            item[identity]
                            == reference_identity[identity_key],
                            f"{phase}/{pair}/{mode}/{density}: "
                            "state/circuit/count differs",
                        )

    density_results: dict[str, Any] = {}
    density_paired_medians: list[float] = []
    all_paired_ratios: list[float] = []
    for density in (density_key(value) for value in EXPECTED_DENSITIES):
        on_values: list[float] = []
        off_values: list[float] = []
        paired_ratios: list[float] = []
        for pair in range(config["measured_pairs"]):
            on_elapsed = runs[("measure", pair, "on")]["densities"][
                density
            ]["elapsed_ns"]
            off_elapsed = runs[("measure", pair, "off")]["densities"][
                density
            ]["elapsed_ns"]
            on_values.append(on_elapsed)
            off_values.append(off_elapsed)
            paired_ratios.append(off_elapsed / on_elapsed)
        paired_median = statistics.median(paired_ratios)
        density_paired_medians.append(paired_median)
        all_paired_ratios.extend(paired_ratios)
        first_on = runs[("measure", 0, "on")]["densities"][density]
        first_off = runs[("measure", 0, "off")]["densities"][density]
        density_results[density] = {
            "requested_block_density": float(density),
            "measured_pairs": config["measured_pairs"],
            "direct_publication_on": {
                "median_elapsed_ns": statistics.median(on_values),
                "p90_elapsed_ns": percentile_nearest_rank(on_values, 0.90),
                "minimum_elapsed_ns": min(on_values),
                "maximum_elapsed_ns": max(on_values),
                "peak_allocated_bytes": first_on["peak_allocated_bytes"],
                **{
                    counter: first_on[counter]
                    for counter in COUNTER_KEYS
                },
            },
            "direct_publication_off": {
                "median_elapsed_ns": statistics.median(off_values),
                "p90_elapsed_ns": percentile_nearest_rank(off_values, 0.90),
                "minimum_elapsed_ns": min(off_values),
                "maximum_elapsed_ns": max(off_values),
                "peak_allocated_bytes": first_off["peak_allocated_bytes"],
                **{
                    counter: first_off[counter]
                    for counter in COUNTER_KEYS
                },
            },
            "paired_ratio_direction": (
                "direct_publication_off_elapsed_ns_over_"
                "direct_publication_on_elapsed_ns"
            ),
            "paired_ratio_median": paired_median,
            "paired_ratio_p90_nearest_rank": percentile_nearest_rank(
                paired_ratios,
                0.90,
            ),
            "ratio_of_marginal_medians": (
                statistics.median(off_values)
                / statistics.median(on_values)
            ),
            "ratio_of_marginal_p90_latencies": (
                percentile_nearest_rank(off_values, 0.90)
                / percentile_nearest_rank(on_values, 0.90)
            ),
            "off_over_on_peak_allocated_bytes": (
                first_off["peak_allocated_bytes"]
                / first_on["peak_allocated_bytes"]
            ),
            "pre_state_digest": first_on["pre_state_digest"],
            "final_state_digest": first_on["final_state_digest"],
            "candidate_blocks": first_on["candidate_blocks"],
            "input_active_blocks": first_on["input_active_blocks"],
            "output_active_blocks": first_on["output_active_blocks"],
            "active_count_authority": (
                config["exact_active_count_authority"]
            ),
            "structural_false_zero_events": 0,
        }
    return {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "PASS",
        "qualification": config["qualification"],
        "promotion_eligible": False,
        "claim_qualified": False,
        "claim_scope": config["claim_scope"],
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
        "active_count_authority": config["exact_active_count_authority"],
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


def raw_hash_manifest(
    raw_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    source_files = {
        path.name
        for path in raw_dir.iterdir()
        if path.is_file()
        and path.name != "raw-hash-manifest.json"
    }
    expected = expected_jsonl_names(config) | {
        "environment.json",
        "manifest.json",
    }
    require(source_files == expected, "sealed raw file set differs")
    entries = []
    for name in sorted(source_files):
        path = raw_dir / name
        entries.append(
            {
                "path": name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": "exact_preregistered_raw_file_set",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "files": entries,
        "aggregate_sha256": hashlib.sha256(
            canonical_bytes(entries)
        ).hexdigest(),
    }


def verify_raw_hash_manifest(
    raw_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    path = raw_dir / "raw-hash-manifest.json"
    require(path.is_file(), "raw hash manifest is missing")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    expected = raw_hash_manifest(raw_dir, config)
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
        "qualification": "exploratory_only",
        "promotion_eligible": False,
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
    direct_publication: bool,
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
        direct_publication=direct_publication,
        label=output.name,
    )
    atomic_text(output, completed.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-direct-publication-ab.json"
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
    commands = {
        mode: command_for(
            binary,
            config,
            direct_publication=mode == "on",
        )
        for mode in ("off", "on")
    }
    validate_command_pair(commands["off"], commands["on"])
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
                direct_publication = mode == "on"
                run_one(
                    commands[mode],
                    output,
                    config,
                    direct_publication=direct_publication,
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
        "binary_identity": "one_sha256_identical_binary_for_on_and_off",
        "command_argv": commands,
        "pair_order": config["pair_order"],
        "warmup_pairs": config["warmup_pairs"],
        "measured_pairs": config["measured_pairs"],
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "claim_qualified": False,
        "result": result,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    hashes = raw_hash_manifest(output_dir, config)
    atomic_json(output_dir / "raw-hash-manifest.json", hashes)
    verify_raw_hash_manifest(output_dir, config)
    result["source_config_sha256"] = manifest["source_config_sha256"]
    result["platform_profile_sha256"] = manifest[
        "platform_profile_sha256"
    ]
    result["binary_sha256"] = manifest["binary_sha256"]
    result["raw_hash_aggregate_sha256"] = hashes["aggregate_sha256"]
    result["sealed_raw_file_count"] = len(hashes["files"])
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
            "qualification": "exploratory_only",
            "promotion_eligible": False,
        },
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "qualification": "exploratory_only",
                "promotion_eligible": False,
                "output_dir": str(output_dir),
                "summary": str(summary_path),
                "summary_sha256": sha256(summary_path),
                "raw_hash_aggregate_sha256": hashes[
                    "aggregate_sha256"
                ],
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
        print(f"run_direct_publication_ab: {error}", file=sys.stderr)
        raise SystemExit(1)
