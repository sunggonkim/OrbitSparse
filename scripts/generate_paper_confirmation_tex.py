#!/usr/bin/env python3
"""Generate evidence-bound qualified or exploratory confirmation macros."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path


MACROS = {"hybrid": "ConfirmationHybridSpeedup", "reversible": "ConfirmationReversibleSpeedup", "qft": "ConfirmationQftSpeedup", "adverse": "ConfirmationAdverseSpeedup"}
FAMILY_MACRO_PREFIXES = {
    family: macro.removesuffix("Speedup")
    for family, macro in MACROS.items()
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    values = {}
    intervals = {}
    density_memory = {}
    for family, row in rows.items():
        if (
            row.get("paired_records") != 25
            or row.get("thermal_blocks") != [0, 1, 2, 3, 4]
        ):
            raise ValueError(f"{family}: incomplete thermal crossing")
        if qualified and row.get("instance_seeds") != [41, 97, 193, 389, 769]:
            raise ValueError(f"{family}: incomplete circuit-instance crossing")
        value = row.get("dense_over_certificate_median")
        if (not isinstance(value, (int, float)) or isinstance(value, bool) or
                not math.isfinite(value) or value <= 0.0):
            raise ValueError(f"{family}: invalid confirmation speedup")
        values[family] = float(value)
        interval = (
            row.get("crossed_bootstrap")
            if qualified
            else row.get("thermal_block_bootstrap")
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
    lines = [
        "% Generated by generate_paper_confirmation_tex.py; do not edit.",
        f"% summary_sha256={digest(args.summary)}",
        f"% records_sha256={records_sha256}",
        f"\\newcommand{{\\ConfirmationRecordCount}}{{{manifest['records']}}}",
        f"\\newcommand{{\\ConfirmationClaimQualified}}{{{1 if qualified else 0}}}",
    ]
    lines += [f"\\newcommand{{\\{macro}}}{{{values[family]:.3f}}}" for family, macro in MACROS.items()]
    for family, macro in MACROS.items():
        low, high = intervals[family]
        lines.append(f"\\newcommand{{\\{macro}CiLow}}{{{low:.3f}}}")
        lines.append(f"\\newcommand{{\\{macro}CiHigh}}{{{high:.3f}}}")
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
