#!/usr/bin/env python3
"""Run and seal a same-binary CUDA support-only A/B microbenchmark."""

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
WITNESS_MEASUREMENT = (
    "backend_internal_prepublication_exact_candidate_payload_witness"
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


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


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


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "config root is not an object")
    require(
        value.get("schema_version") == 1
        and value.get("experiment") == "jetson-support-only-ab"
        and value.get("workload") == "fixed-hamming"
        and value.get("precision") == "fp64"
        and value.get("accuracy_contract") == "f99"
        and value.get("approximation_policy") == "retained-mass"
        and value.get("budgeted_signed_monomial_fast_path") is True
        and value.get("pair_order")
        == "alternating_even_support_only_first",
        "config changes the sealed mechanism comparison",
    )
    for key in (
        "qubits",
        "depth",
        "block_bits",
        "approximation_interval",
        "warmup_pairs",
        "measured_pairs",
    ):
        integer(value.get(key), key, 1)
    require(value["measured_pairs"] >= 20, "at least 20 pairs are required")
    finite(value.get("minimum_retained_mass"), "minimum retained mass")
    return value


def percentile_nearest_rank(values: list[float], probability: float) -> float:
    require(values, "percentile input is empty")
    require(0.0 < probability <= 1.0, "percentile is invalid")
    ordered = sorted(values)
    rank = max(1, math.ceil(probability * len(ordered)))
    return ordered[rank - 1]


def command_for(
    binary: Path,
    platform: Path,
    config: dict[str, Any],
    *,
    support_only: bool,
    output: Path,
) -> list[str]:
    return [
        str(binary),
        "--builtin",
        str(config["workload"]),
        "--qubits",
        str(config["qubits"]),
        "--depth",
        str(config["depth"]),
        "--backend",
        "block_sparse_budgeted_cuda",
        "--precision",
        str(config["precision"]),
        "--block-bits",
        str(config["block_bits"]),
        "--platform",
        str(platform),
        "--numerical-contract",
        str(config["numerical_contract"]),
        "--accuracy-contract",
        str(config["accuracy_contract"]),
        "--approximation-policy",
        str(config["approximation_policy"]),
        "--minimum-retained-mass",
        str(config["minimum_retained_mass"]),
        "--approximation-interval",
        str(config["approximation_interval"]),
        "--budgeted-signed-monomial-fast-path",
        (
            "--budgeted-support-only-fast-path"
            if support_only
            else "--no-budgeted-support-only-fast-path"
        ),
        "--no-verify-each-gate",
        "--no-verify-final-state",
        "--no-final-state-evidence",
        "--no-trace-orbit-activity",
        "--no-trace-nonzero-amplitudes",
        "--output",
        str(output),
    ]


def validate_record(
    record: dict[str, Any],
    config: dict[str, Any],
    *,
    support_only: bool,
    label: str,
) -> dict[str, Any]:
    require(
        record.get("status") == "PASS"
        and record.get("backend") == "block_sparse_budgeted_cuda"
        and record.get("benchmark") == config["workload"]
        and record.get("qubits") == config["qubits"]
        and record.get("requested_depth") == config["depth"]
        and record.get("precision") == config["precision"]
        and record.get("block_bits") == config["block_bits"]
        and record.get("accuracy_contract_id") == config["accuracy_contract"]
        and record.get("approximation_policy_name")
        == config["approximation_policy"],
        f"{label}: execution identity differs",
    )
    policy = record.get("approximation_policy_config")
    require(
        isinstance(policy, dict)
        and policy.get("budgeted_signed_monomial_fast_path") is True
        and policy.get("budgeted_support_only_fast_path") is support_only,
        f"{label}: A/B policy is not explicit",
    )
    decisions = integer(
        record.get("structural_zero_decisions"),
        f"{label}: structural decisions",
    )
    require(
        record.get("structural_zero_authority")
        == "exact_candidate_payload_witness"
        and record.get("structural_false_zero_measurement")
        == WITNESS_MEASUREMENT
        and record.get("structural_false_zero_events") == 0,
        f"{label}: independent false-zero witness is missing",
    )
    counters = record.get("cuda_budgeted_pruning_counters")
    require(isinstance(counters, dict), f"{label}: counters are missing")
    witnessed = integer(
        counters.get("structural_zero_witnessed_decisions"),
        f"{label}: witnessed decisions",
    )
    vetoes = integer(
        counters.get("structural_false_zero_vetoes"),
        f"{label}: false-zero vetoes",
    )
    witness_bytes = integer(
        counters.get("structural_zero_witness_payload_bytes_read"),
        f"{label}: witness bytes",
    )
    mass = integer(counters.get("mass_measurements"), f"{label}: mass scans")
    support = integer(
        counters.get("support_only_scans"), f"{label}: support scans"
    )
    require(
        witnessed == decisions
        and vetoes == 0
        and (witness_bytes > 0 or decisions == 0),
        f"{label}: witness counters differ",
    )
    if support_only:
        require(support > 0, f"{label}: support-only path was not exercised")
    else:
        require(support == 0, f"{label}: disabled path ran support-only scans")
    elapsed = finite(record.get("elapsed_ns"), f"{label}: elapsed time")
    require(elapsed > 0.0, f"{label}: elapsed time is not positive")
    return {
        "elapsed_ns": elapsed,
        "mass_measurements": mass,
        "support_only_scans": support,
        "witnessed_decisions": witnessed,
        "witness_bytes": witness_bytes,
        "false_zero_events": 0,
        "circuit_semantic_digest": record.get("circuit_semantic_digest"),
        "execution_circuit_semantic_digest": record.get(
            "execution_circuit_semantic_digest"
        ),
        "build_flags": record.get("build_flags"),
        "git_sha": record.get("git_sha"),
        "gpu_name": record.get("gpu_name"),
        "cuda_runtime_version": record.get("cuda_runtime_version"),
        "cuquantum_version": record.get("cuquantum_version"),
        "policy_digest": record.get(
            "approximation_experiment_policy_digest"
        ),
    }


def summarize_raw(
    raw_dir: Path, config: dict[str, Any]
) -> dict[str, Any]:
    values: dict[str, list[float]] = {"on": [], "off": []}
    metrics: dict[tuple[int, str], dict[str, Any]] = {}
    invariant_keys = (
        "circuit_semantic_digest",
        "execution_circuit_semantic_digest",
        "build_flags",
        "git_sha",
        "gpu_name",
        "cuda_runtime_version",
        "cuquantum_version",
    )
    for pair in range(config["measured_pairs"]):
        for mode in ("on", "off"):
            path = raw_dir / f"measure-{pair:02d}-{mode}.json"
            require(path.is_file(), f"missing raw record {path.name}")
            record = json.loads(path.read_text(encoding="utf-8"))
            require(isinstance(record, dict), f"{path.name}: invalid JSON")
            item = validate_record(
                record,
                config,
                support_only=mode == "on",
                label=path.name,
            )
            metrics[(pair, mode)] = item
            values[mode].append(item["elapsed_ns"])
        on = metrics[(pair, "on")]
        off = metrics[(pair, "off")]
        require(
            all(on[key] == off[key] for key in invariant_keys),
            f"pair {pair}: hardware/build/circuit differs",
        )
        require(
            on["policy_digest"] != off["policy_digest"]
            and on["witnessed_decisions"] == off["witnessed_decisions"]
            and on["mass_measurements"] < off["mass_measurements"],
            f"pair {pair}: A/B mechanism separation differs",
        )
    for mode in ("on", "off"):
        policy_digests = {
            metrics[(pair, mode)]["policy_digest"]
            for pair in range(config["measured_pairs"])
        }
        require(len(policy_digests) == 1, f"{mode}: policy digest drift")
    on_median = statistics.median(values["on"])
    off_median = statistics.median(values["off"])
    on_p90 = percentile_nearest_rank(values["on"], 0.90)
    off_p90 = percentile_nearest_rank(values["off"], 0.90)
    paired_off_over_on_ratios = [
        metrics[(pair, "off")]["elapsed_ns"]
        / metrics[(pair, "on")]["elapsed_ns"]
        for pair in range(config["measured_pairs"])
    ]
    return {
        "schema_version": 2,
        "experiment": config["experiment"],
        "status": "PASS",
        "claim_scope": config["claim_scope"],
        "measured_pairs": config["measured_pairs"],
        "warmup_pairs": config["warmup_pairs"],
        "support_only_on": {
            "median_elapsed_ns": on_median,
            "p90_elapsed_ns": on_p90,
            "minimum_elapsed_ns": min(values["on"]),
            "maximum_elapsed_ns": max(values["on"]),
            "mass_measurements_per_run": metrics[(0, "on")][
                "mass_measurements"
            ],
            "support_only_scans_per_run": metrics[(0, "on")][
                "support_only_scans"
            ],
            "witnessed_decisions_per_run": metrics[(0, "on")][
                "witnessed_decisions"
            ],
            "policy_digest": metrics[(0, "on")]["policy_digest"],
        },
        "support_only_off": {
            "median_elapsed_ns": off_median,
            "p90_elapsed_ns": off_p90,
            "minimum_elapsed_ns": min(values["off"]),
            "maximum_elapsed_ns": max(values["off"]),
            "mass_measurements_per_run": metrics[(0, "off")][
                "mass_measurements"
            ],
            "support_only_scans_per_run": metrics[(0, "off")][
                "support_only_scans"
            ],
            "witnessed_decisions_per_run": metrics[(0, "off")][
                "witnessed_decisions"
            ],
            "policy_digest": metrics[(0, "off")]["policy_digest"],
        },
        "paired_ratio_direction": (
            "support_only_off_elapsed_ns_over_support_only_on_elapsed_ns"
        ),
        "paired_ratio_count": len(paired_off_over_on_ratios),
        "paired_ratio_median": statistics.median(
            paired_off_over_on_ratios
        ),
        "paired_ratio_p90": percentile_nearest_rank(
            paired_off_over_on_ratios, 0.90
        ),
        "ratio_of_marginal_medians": off_median / on_median,
        "ratio_of_marginal_p90_latencies": off_p90 / on_p90,
        "structural_false_zero_events": 0,
        "timing_statistic": (
            "paired_off_over_on_ratio_distribution_with_nearest_rank_p90"
            "_and_marginal_latency_summaries"
        ),
    }


def run_one(command: list[str], label: str) -> None:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{label} failed with exit {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )


def raw_hash_manifest(raw_dir: Path) -> dict[str, Any]:
    entries = []
    for path in sorted(raw_dir.glob("*.json")):
        if path.name == "raw-hash-manifest.json" or path.suffix == ".tmp":
            continue
        entries.append(
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    aggregate = hashlib.sha256(canonical_bytes(entries)).hexdigest()
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": "all_json_except_this_manifest_and_temporary_files",
        "files": entries,
        "aggregate_sha256": aggregate,
    }


def verify_raw_hash_manifest(raw_dir: Path) -> dict[str, Any]:
    path = raw_dir / "raw-hash-manifest.json"
    require(path.is_file(), "raw hash manifest is missing")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(recorded, dict)
        and recorded.get("schema_version") == 1
        and recorded.get("algorithm") == "sha256"
        and recorded.get("scope")
        == "all_json_except_this_manifest_and_temporary_files",
        "raw hash manifest schema differs",
    )
    expected = raw_hash_manifest(raw_dir)
    require(
        recorded.get("files") == expected["files"],
        "raw hash manifest file set, size, or digest differs",
    )
    require(
        recorded.get("aggregate_sha256") == expected["aggregate_sha256"],
        "raw hash aggregate differs",
    )
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-support-only-ab.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build-cuquantum")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    arguments = parser.parse_args()
    config_path = (ROOT / arguments.config).resolve()
    config = load_config(config_path)
    binary = (ROOT / arguments.build_dir / "sparseq-run").resolve()
    platform = (ROOT / config["platform_profile"]).resolve()
    output_dir = (ROOT / arguments.output_dir).resolve()
    summary_path = (ROOT / arguments.summary).resolve()
    require(binary.is_file(), f"missing binary: {binary}")
    require(platform.is_file(), f"missing platform: {platform}")
    require(not output_dir.exists(), f"output directory exists: {output_dir}")
    output_dir.mkdir(parents=True)
    started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    for phase, pairs in (
        ("warmup", config["warmup_pairs"]),
        ("measure", config["measured_pairs"]),
    ):
        for pair in range(pairs):
            order = ("on", "off") if pair % 2 == 0 else ("off", "on")
            for mode in order:
                output = output_dir / f"{phase}-{pair:02d}-{mode}.json"
                run_one(
                    command_for(
                        binary,
                        platform,
                        config,
                        support_only=mode == "on",
                        output=output,
                    ),
                    output.name,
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
        "binary": str(binary.relative_to(ROOT)),
        "binary_sha256": sha256(binary),
        "pair_order": config["pair_order"],
        "warmup_pairs": config["warmup_pairs"],
        "measured_pairs": config["measured_pairs"],
        "result": result,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    hashes = raw_hash_manifest(output_dir)
    atomic_json(output_dir / "raw-hash-manifest.json", hashes)
    result["raw_hash_aggregate_sha256"] = hashes["aggregate_sha256"]
    result["source_config_sha256"] = manifest["source_config_sha256"]
    result["binary_sha256"] = manifest["binary_sha256"]
    atomic_json(summary_path, result)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_dir": str(output_dir),
                "summary": str(summary_path),
                "paired_ratio_median": result["paired_ratio_median"],
                "paired_ratio_p90": result["paired_ratio_p90"],
                "ratio_of_marginal_medians": result[
                    "ratio_of_marginal_medians"
                ],
                "ratio_of_marginal_p90_latencies": result[
                    "ratio_of_marginal_p90_latencies"
                ],
                "raw_hash_aggregate_sha256": hashes["aggregate_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"run_support_only_ab: {error}", file=sys.stderr)
        raise SystemExit(1)
