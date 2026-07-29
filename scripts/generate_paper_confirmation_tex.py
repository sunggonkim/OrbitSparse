#!/usr/bin/env python3
"""Generate evidence-bound qualified or exploratory confirmation macros."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics


MACROS = {"hybrid": "ConfirmationHybridSpeedup", "reversible": "ConfirmationReversibleSpeedup", "qft": "ConfirmationQftSpeedup", "adverse": "ConfirmationAdverseSpeedup"}
FAMILY_MACRO_PREFIXES = {
    family: macro.removesuffix("Speedup")
    for family, macro in MACROS.items()
}
VARIANT_LABELS = {
    "certificate": "Sparse",
    "dense": "Dense",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered or not 0.0 <= fraction <= 1.0:
        raise ValueError("invalid percentile request")
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def crossed_median_interval(
    values_by_cell: dict[tuple[int, int], float],
    *,
    seed_material: str,
    draws: int = 10000,
) -> tuple[float, float]:
    """Resample circuit instances and measurement batches independently."""
    blocks = sorted({block for block, _ in values_by_cell})
    instances = sorted({instance for _, instance in values_by_cell})
    if len(blocks) < 2 or len(instances) < 2:
        raise ValueError("crossed interval requires at least two axes")
    if any(
        (block, instance) not in values_by_cell
        for block in blocks
        for instance in instances
    ):
        raise ValueError("complete-circuit values are not fully crossed")
    seed = int(
        hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16],
        16,
    )
    generator = random.Random(seed)
    replicates: list[float] = []
    for _ in range(draws):
        sampled_blocks = [generator.choice(blocks) for _ in blocks]
        sampled_instances = [
            generator.choice(instances) for _ in instances
        ]
        sample = [
            values_by_cell[(block, instance)]
            for block in sampled_blocks
            for instance in sampled_instances
        ]
        replicates.append(statistics.median(sample))
    return percentile(replicates, 0.025), percentile(replicates, 0.975)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = json.loads(args.records.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError("confirmation records must be an array of objects")
    qualified = (
        summary.get("qualification") == "claim_eligible"
        and summary.get("promotion_eligible") is True
    )
    exploratory = (
        summary.get("qualification") == "exploratory_only"
        and summary.get("promotion_eligible") is False
    )
    if (
        summary.get("experiment")
        != "jetson-paper-a-confirmation-summary"
        or not (qualified or exploratory)
    ):
        raise ValueError("confirmation qualification/promotion state is invalid")
    source = summary.get("source")
    records_sha256 = digest(args.records)
    if (manifest.get("experiment") != "jetson-paper-a-confirmation" or
            manifest.get("records") != len(records) or
            manifest.get("records_sha256") != records_sha256):
        raise ValueError("confirmation manifest is not bound to raw records")
    if (not isinstance(source, dict) or
            source.get("manifest_sha256") != digest(args.manifest) or
            source.get("records_sha256") != records_sha256 or
            source.get("manifest_records") != len(records)):
        raise ValueError("confirmation summary is not bound to raw manifest")
    rows = {row.get("family"): row for row in summary.get("families", []) if isinstance(row, dict)}
    if set(rows) != set(MACROS) or manifest.get("records") != 200:
        raise ValueError("unexpected confirmation family or record coverage")
    correctness = summary.get("correctness")
    if not isinstance(correctness, dict):
        raise ValueError("confirmation correctness summary is missing")
    replay_records = correctness.get("replay_records")
    max_relative_l2 = correctness.get("maximum_relative_l2")
    support_digest_matches = correctness.get(
        "paired_exact_support_digest_matches"
    )
    if (
        not isinstance(replay_records, int)
        or isinstance(replay_records, bool)
        or replay_records != 200
        or not isinstance(max_relative_l2, (int, float))
        or isinstance(max_relative_l2, bool)
        or not math.isfinite(float(max_relative_l2))
        or float(max_relative_l2) < 0.0
        or not isinstance(support_digest_matches, int)
        or isinstance(support_digest_matches, bool)
        or support_digest_matches != 100
    ):
        raise ValueError("confirmation correctness coverage is invalid")
    replay_tolerances = {
        record.get("replay", {}).get("relative_l2_tolerance")
        for record in records
        if isinstance(record.get("replay"), dict)
    }
    if (
        len(replay_tolerances) != 1
        or not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) > 0.0
            for value in replay_tolerances
        )
        or not all(
            record.get("replay", {}).get("accuracy_validated") is True
            for record in records
            if isinstance(record.get("replay"), dict)
        )
    ):
        raise ValueError("confirmation replay tolerance or status is invalid")
    replay_tolerance = float(next(iter(replay_tolerances)))
    values = {}
    intervals = {}
    density_memory = {}
    end_to_end = {}
    for family, row in rows.items():
        if (
            row.get("paired_records") != 25
            or row.get("thermal_blocks") != [0, 1, 2, 3, 4]
        ):
            raise ValueError(f"{family}: incomplete thermal crossing")
        if qualified and row.get("instance_seeds") != [41, 97, 193, 389, 769]:
            raise ValueError(f"{family}: incomplete circuit-instance crossing")
        paired_performance = row.get("paired_performance")
        circuit_performance = (
            paired_performance.get("complete_circuit_elapsed_ns")
            if isinstance(paired_performance, dict)
            else None
        )
        value = (
            circuit_performance.get("dense_over_certificate_median")
            if isinstance(circuit_performance, dict)
            else None
        )
        if (not isinstance(value, (int, float)) or isinstance(value, bool) or
                not math.isfinite(value) or value <= 0.0):
            raise ValueError(
                f"{family}: invalid complete-circuit confirmation speedup"
            )
        values[family] = float(value)
        interval = (
            circuit_performance.get("crossed_bootstrap")
            if isinstance(circuit_performance, dict)
            else None
        )
        allowed_methods = (
            {"crossed_thermal_block_instance_nonparametric_bootstrap"}
            if qualified
            else {
                "thermal_block_nonparametric_bootstrap",
                "crossed_thermal_block_instance_nonparametric_bootstrap",
            }
        )
        if (
            not isinstance(interval, dict)
            or interval.get("method") not in allowed_methods
            or not all(
                isinstance(interval.get(key), (int, float))
                and not isinstance(interval.get(key), bool)
                and math.isfinite(float(interval[key]))
                for key in ("ci95_low", "ci95_high")
            )
        ):
            raise ValueError(f"{family}: crossed confidence interval is missing")
        intervals[family] = (
            float(interval["ci95_low"]),
            float(interval["ci95_high"]),
        )
        variants = row.get("variants")
        certificate = next(
            (
                variant
                for variant in variants
                if isinstance(variant, dict)
                and variant.get("variant") == "certificate"
            ),
            None,
        ) if isinstance(variants, list) else None
        trace_off_evidence = (
            certificate.get("trace_off_evidence")
            if isinstance(certificate, dict)
            else None
        )
        timed = (
            trace_off_evidence.get("timed")
            if isinstance(trace_off_evidence, dict)
            else None
        )
        block_density = (
            timed.get("block_density")
            if isinstance(timed, dict)
            else None
        )
        memory = timed.get("memory") if isinstance(timed, dict) else None
        paired_memory = (
            memory.get("paired_dense_ratios")
            if isinstance(memory, dict)
            else None
        )
        density_fields = (
            block_density.get("mean_block_density")
            if isinstance(block_density, dict)
            else None,
            block_density.get("mean_final_block_density")
            if isinstance(block_density, dict)
            else None,
            paired_memory.get("variant_over_dense_peak_median")
            if isinstance(paired_memory, dict)
            else None,
            paired_memory.get("variant_over_dense_persistent_median")
            if isinstance(paired_memory, dict)
            else None,
        )
        density_available = (
            isinstance(block_density, dict)
            and block_density.get("availability") == "available"
            and isinstance(paired_memory, dict)
            and paired_memory.get("availability") == "available"
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0.0
                for value in density_fields
            )
            and float(density_fields[2]) > 0.0
            and float(density_fields[3]) > 0.0
        )
        if qualified and not density_available:
            raise ValueError(
                f"{family}: qualified density/memory evidence is missing"
            )
        if density_available:
            density_memory[family] = tuple(
                float(value) for value in density_fields
            )
        family_records = [
            record for record in records
            if record.get("family") == family
        ]
        if len(family_records) != 50:
            raise ValueError(f"{family}: incomplete complete-circuit records")
        end_to_end[family] = {}
        for variant, label in VARIANT_LABELS.items():
            variant_records = [
                record for record in family_records
                if record.get("variant") == variant
            ]
            if len(variant_records) != 25:
                    raise ValueError(
                        f"{family}/{variant}: incomplete complete-circuit records"
                    )
            elapsed_ns = []
            gates = []
            throughput = []
            runtime_by_cell: dict[tuple[int, int], float] = {}
            throughput_by_cell: dict[tuple[int, int], float] = {}
            for record in variant_records:
                timed_record = record.get("timed")
                if not isinstance(timed_record, dict):
                    raise ValueError(
                        f"{family}/{variant}: timed execution is missing"
                    )
                elapsed = timed_record.get("elapsed_ns")
                gate_count = timed_record.get("gates_applied")
                if (
                    not isinstance(elapsed, (int, float))
                    or isinstance(elapsed, bool)
                    or not math.isfinite(float(elapsed))
                    or float(elapsed) <= 0.0
                    or not isinstance(gate_count, int)
                    or isinstance(gate_count, bool)
                    or gate_count <= 0
                ):
                    raise ValueError(
                        f"{family}/{variant}: invalid timed execution"
                    )
                thermal_block = record.get("thermal_block")
                instance_seed = record.get("instance_seed")
                if (
                    not isinstance(thermal_block, int)
                    or isinstance(thermal_block, bool)
                    or not isinstance(instance_seed, int)
                    or isinstance(instance_seed, bool)
                ):
                    raise ValueError(
                        f"{family}/{variant}: crossed cell identity is invalid"
                    )
                cell = (thermal_block, instance_seed)
                if cell in runtime_by_cell:
                    raise ValueError(
                        f"{family}/{variant}: duplicate crossed cell"
                    )
                elapsed_ns.append(float(elapsed))
                gates.append(gate_count)
                throughput.append(gate_count * 1.0e9 / float(elapsed))
                runtime_by_cell[cell] = float(elapsed) / 1.0e6
                throughput_by_cell[cell] = (
                    gate_count * 1.0e9 / float(elapsed) / 1.0e3
                )
            median_gates = statistics.median(gates)
            if not float(median_gates).is_integer():
                raise ValueError(
                    f"{family}/{variant}: non-integral median gate count"
                )
            runtime_ms = statistics.median(elapsed_ns) / 1.0e6
            kgates_per_second = statistics.median(throughput) / 1.0e3
            runtime_ci_low_ms, runtime_ci_high_ms = crossed_median_interval(
                runtime_by_cell,
                seed_material=f"{family}/{variant}/runtime",
            )
            throughput_ci_low, throughput_ci_high = crossed_median_interval(
                throughput_by_cell,
                seed_material=f"{family}/{variant}/throughput",
            )
            end_to_end[family][label] = {
                "gates": int(median_gates),
                "gate_counts": sorted(gates),
                "runtime_ms": runtime_ms,
                "runtime_ci_low_ms": runtime_ci_low_ms,
                "runtime_ci_high_ms": runtime_ci_high_ms,
                "runtime_error_minus_ms": runtime_ms - runtime_ci_low_ms,
                "runtime_error_plus_ms": runtime_ci_high_ms - runtime_ms,
                "kgates_per_second": kgates_per_second,
                "throughput_ci_low": throughput_ci_low,
                "throughput_ci_high": throughput_ci_high,
                "throughput_error_minus": (
                    kgates_per_second - throughput_ci_low
                ),
                "throughput_error_plus": (
                    throughput_ci_high - kgates_per_second
                ),
            }
        if (
            end_to_end[family]["Sparse"]["gate_counts"]
            != end_to_end[family]["Dense"]["gate_counts"]
        ):
            raise ValueError(
                f"{family}: sparse and dense gate counts differ"
            )
    lines = [
        "% Generated by generate_paper_confirmation_tex.py; do not edit.",
        f"% summary_sha256={digest(args.summary)}",
        f"% records_sha256={records_sha256}",
        f"\\newcommand{{\\ConfirmationRecordCount}}{{{manifest['records']}}}",
        f"\\newcommand{{\\ConfirmationClaimQualified}}{{{1 if qualified else 0}}}",
        f"\\newcommand{{\\ConfirmationReplayRecordCount}}{{{replay_records}}}",
        f"\\newcommand{{\\ConfirmationPairedSupportDigestMatches}}"
        f"{{{support_digest_matches}}}",
        f"\\newcommand{{\\ConfirmationMaxRelativeLTwo}}"
        f"{{{float(max_relative_l2):.9g}}}",
        f"\\newcommand{{\\ConfirmationRelativeLTwoTolerance}}"
        f"{{{replay_tolerance:.9g}}}",
    ]
    lines += [f"\\newcommand{{\\{macro}}}{{{values[family]:.3f}}}" for family, macro in MACROS.items()]
    for family, macro in MACROS.items():
        low, high = intervals[family]
        lines.append(f"\\newcommand{{\\{macro}CiLow}}{{{low:.3f}}}")
        lines.append(f"\\newcommand{{\\{macro}CiHigh}}{{{high:.3f}}}")
    for family, prefix in FAMILY_MACRO_PREFIXES.items():
        for label in VARIANT_LABELS.values():
            result = end_to_end[family][label]
            lines.extend([
                f"\\newcommand{{\\{prefix}{label}GateCount}}"
                f"{{{result['gates']}}}",
                f"\\newcommand{{\\{prefix}{label}RuntimeMs}}"
                f"{{{result['runtime_ms']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}RuntimeCiLowMs}}"
                f"{{{result['runtime_ci_low_ms']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}RuntimeCiHighMs}}"
                f"{{{result['runtime_ci_high_ms']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}RuntimeErrorMinusMs}}"
                f"{{{result['runtime_error_minus_ms']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}RuntimeErrorPlusMs}}"
                f"{{{result['runtime_error_plus_ms']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}KiloGatesPerSecond}}"
                f"{{{result['kgates_per_second']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}ThroughputCiLow}}"
                f"{{{result['throughput_ci_low']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}ThroughputCiHigh}}"
                f"{{{result['throughput_ci_high']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}ThroughputErrorMinus}}"
                f"{{{result['throughput_error_minus']:.3f}}}",
                f"\\newcommand{{\\{prefix}{label}ThroughputErrorPlus}}"
                f"{{{result['throughput_error_plus']:.3f}}}",
            ])
    if density_memory:
        if set(density_memory) != set(MACROS):
            raise ValueError(
                "density/memory evidence is incomplete across families"
            )
        for family, prefix in FAMILY_MACRO_PREFIXES.items():
            mean_density, final_density, peak_ratio, persistent_ratio = (
                density_memory[family]
            )
            lines.extend([
                f"\\newcommand{{\\{prefix}MeanBlockDensityPercent}}"
                f"{{{100.0 * mean_density:.4f}}}",
                f"\\newcommand{{\\{prefix}FinalBlockDensityPercent}}"
                f"{{{100.0 * final_density:.4f}}}",
                f"\\newcommand{{\\{prefix}PeakSparseToDense}}"
                f"{{{peak_ratio:.4f}}}",
                f"\\newcommand{{\\{prefix}PersistentSparseToDense}}"
                f"{{{persistent_ratio:.4f}}}",
            ])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
