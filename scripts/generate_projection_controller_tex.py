#!/usr/bin/env python3
"""Render hash-bound TeX macros for the projection-controller A/B artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any


EXPECTED_SUMMARY_SHA256 = (
    "c1158684d342e05afe62a10d6cc6b8b03781d9d1e0256b137d00577f982f1f8c"
)
PRIMARY_COMPARISON = "mass_epoch_scoped_v2_vs_fixed_scoped"
PRIMARY_CAMPAIGNS = {
    "legacy_fixed_retain",
    "fixed_scoped",
    "mass_epoch_scoped_v2",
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
        f"{label} must be finite",
    )
    return float(value)


def integer(value: Any, label: str) -> int:
    require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        f"{label} must be a non-negative integer",
    )
    return int(value)


def mapping(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    return value


def sequence(value: Any, label: str) -> list[Any]:
    require(isinstance(value, list), f"{label} must be an array")
    return value


def geometric_mean(values: list[float], label: str) -> float:
    require(values and all(value > 0.0 for value in values), f"{label} is invalid")
    return math.exp(math.fsum(math.log(value) for value in values) / len(values))


def command(name: str, value: str) -> str:
    require(name.isalpha(), f"TeX command name is not alphabetic: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def comparison_for_regime(summary: dict[str, Any], regime: str) -> dict[str, Any]:
    regimes = mapping(summary.get("overall_geometric_means"), "overall regimes")
    regime_data = mapping(regimes.get(regime), f"{regime} regime")
    comparisons = mapping(
        regime_data.get("paired_mode_comparisons"),
        f"{regime} comparisons",
    )
    comparison = mapping(
        comparisons.get(PRIMARY_COMPARISON),
        f"{regime} primary comparison",
    )
    require(comparison.get("same_binary") is True, f"{regime} is not same-binary")
    require(
        comparison.get("comparison_class") == "primary_same_binary",
        f"{regime} comparison class differs",
    )
    return comparison


def comparison_metric(
    comparison: dict[str, Any], metric: str, label: str
) -> float:
    distribution = mapping(comparison.get(metric), f"{label} distribution")
    value = finite(distribution.get("geometric_mean"), f"{label} geometric mean")
    require(integer(distribution.get("samples"), f"{label} samples") == 24,
            f"{label} sample count differs")
    return value


def workload_geometric_mean(
    summary: dict[str, Any], workload: str, metric: str
) -> float:
    values: list[float] = []
    variants: set[str] = set()
    for raw_cell in sequence(summary.get("cells"), "cells"):
        cell = mapping(raw_cell, "cell")
        if cell.get("workload") != workload:
            continue
        comparisons = mapping(cell.get("paired_mode_comparisons"), "cell comparisons")
        comparison = mapping(
            comparisons.get(PRIMARY_COMPARISON),
            f"{workload} primary comparison",
        )
        require(
            comparison.get("same_binary") is True
            and comparison.get("comparison_class") == "primary_same_binary",
            f"{workload} cell is not a primary same-binary comparison",
        )
        distribution = mapping(comparison.get(metric), f"{workload} {metric}")
        values.append(
            finite(
                distribution.get("geometric_mean"),
                f"{workload} {metric} geometric mean",
            )
        )
        variants.add(str(cell.get("variant")))
    require(
        variants == {"f9999_sparse", "f99_sparse", "f95_sparse", "f90_sparse"},
        f"{workload} fidelity crossing differs",
    )
    return geometric_mean(values, f"{workload} {metric}")


def validate(summary: dict[str, Any]) -> None:
    require(summary.get("schema_version") == 1, "schema version differs")
    require(summary.get("status") == "PASS", "summary status is not PASS")
    require(
        summary.get("claim_qualification") == "exploratory_only",
        "claim qualification differs",
    )
    require(integer(summary.get("budgeted_cells"), "budgeted cells") == 24,
            "budgeted cell count differs")
    require(
        integer(summary.get("repeat_level_keys_per_campaign"), "repeat keys") == 72,
        "repeat-key count differs",
    )

    registry = mapping(summary.get("comparison_registry"), "comparison registry")
    require(
        set(sequence(registry.get("primary_same_binary_campaigns"), "primary campaigns"))
        == PRIMARY_CAMPAIGNS,
        "primary same-binary campaign set differs",
    )
    require(
        isinstance(registry.get("primary_build_identity_sha256"), str)
        and len(registry["primary_build_identity_sha256"]) == 64,
        "primary build identity is invalid",
    )
    comparisons = mapping(registry.get("comparisons"), "comparison registry entries")
    primary = mapping(comparisons.get(PRIMARY_COMPARISON), "primary comparison entry")
    require(
        primary.get("same_binary") is True
        and primary.get("comparison_class") == "primary_same_binary",
        "primary comparison is not same-binary",
    )

    comparison_for_regime(summary, "favorable")
    comparison_for_regime(summary, "adverse")

    totals = mapping(summary.get("campaign_counter_totals"), "campaign totals")
    mass = mapping(totals.get("mass_epoch_scoped_v2"), "mass v2 totals")
    combined = mapping(mass.get("combined"), "mass v2 combined counters")
    opportunities = integer(combined.get("mass_epoch_opportunities"), "opportunities")
    preflight = integer(combined.get("roi_preflight_vetoes"), "preflight vetoes")
    measurements = integer(combined.get("mass_measurements"), "mass measurements")
    evaluations = integer(combined.get("roi_evaluations"), "ROI evaluations")
    admissions = integer(combined.get("roi_admissions"), "ROI admissions")
    vetoes = integer(combined.get("roi_vetoes"), "ROI vetoes")
    require(preflight + measurements == opportunities,
            "preflight plus measurements does not balance opportunities")
    require(admissions + vetoes == evaluations,
            "admissions plus vetoes does not balance evaluations")
    require(
        integer(combined.get("mass_epoch_schedule_ood_fallbacks"), "OOD fallbacks") == 0,
        "OOD fallback count is non-zero",
    )
    require(
        integer(combined.get("structural_false_zero_vetoes"), "false-zero vetoes") == 0,
        "false-zero veto count is non-zero",
    )

    promotion = mapping(summary.get("promotion_gates"), "promotion gates")
    require(
        promotion.get("decision") == "HOLD"
        and promotion.get("all_passed") is False
        and promotion.get("hold_reasons") == ["production_thermal_evidence_qualified"],
        "promotion decision or hold reason differs",
    )


def render(summary: dict[str, Any]) -> str:
    validate(summary)
    favorable = comparison_for_regime(summary, "favorable")
    adverse = comparison_for_regime(summary, "adverse")
    registry = mapping(summary["comparison_registry"], "comparison registry")
    combined = mapping(
        mapping(
            mapping(summary["campaign_counter_totals"], "campaign totals")[
                "mass_epoch_scoped_v2"
            ],
            "mass v2 totals",
        )["combined"],
        "mass v2 combined counters",
    )

    values = {
        "ControllerFavorableSpeedup": comparison_metric(
            favorable, "candidate_speedup_vs_baseline", "favorable speed"
        ),
        "ControllerFavorablePeakReduction": comparison_metric(
            favorable,
            "candidate_peak_memory_reduction_vs_baseline",
            "favorable peak memory",
        ),
        "ControllerFavorablePersistentReduction": comparison_metric(
            favorable,
            "candidate_persistent_memory_reduction_vs_baseline",
            "favorable persistent memory",
        ),
        "ControllerAdverseSpeedup": comparison_metric(
            adverse, "candidate_speedup_vs_baseline", "adverse speed"
        ),
        "ControllerAdversePeakReduction": comparison_metric(
            adverse,
            "candidate_peak_memory_reduction_vs_baseline",
            "adverse peak memory",
        ),
        "ControllerAdversePersistentReduction": comparison_metric(
            adverse,
            "candidate_persistent_memory_reduction_vs_baseline",
            "adverse persistent memory",
        ),
        "ControllerRandomSpeedup": workload_geometric_mean(
            summary, "random", "candidate_speedup_vs_baseline"
        ),
        "ControllerHeavyPersistentReduction": workload_geometric_mean(
            summary,
            "heavy_tail_monomial",
            "candidate_persistent_memory_reduction_vs_baseline",
        ),
    }

    lines = [
        "% Generated by scripts/generate_projection_controller_tex.py.",
        "% Hash-bound exploratory Jetson controller evidence; do not edit.",
        command("ControllerArtifactHash", EXPECTED_SUMMARY_SHA256),
        command(
            "ControllerPrimaryBuildHash",
            str(registry["primary_build_identity_sha256"]),
        ),
        command("ControllerCampaignCount", "3"),
        command("ControllerCampaignTaskCount", "432"),
        command("ControllerBudgetedCellCount", "24"),
        command("ControllerPairedRepeatKeys", "48"),
    ]
    for name, value in values.items():
        lines.append(command(name, f"{value:.6f}"))
    counter_macros = {
        "ControllerOpportunities": "mass_epoch_opportunities",
        "ControllerPreflightVetoes": "roi_preflight_vetoes",
        "ControllerMassMeasurements": "mass_measurements",
        "ControllerRoiEvaluations": "roi_evaluations",
        "ControllerRoiAdmissions": "roi_admissions",
        "ControllerRoiVetoes": "roi_vetoes",
        "ControllerOodFallbacks": "mass_epoch_schedule_ood_fallbacks",
        "ControllerFalseZeroVetoes": "structural_false_zero_vetoes",
    }
    for macro, key in counter_macros.items():
        lines.append(command(macro, str(integer(combined.get(key), key))))
    lines.append(command("ControllerPromotionDecision", "HOLD"))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    require(
        sha256(args.summary) == EXPECTED_SUMMARY_SHA256,
        "controller summary SHA-256 differs",
    )
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    require(isinstance(summary, dict), "summary root must be an object")
    output = render(summary)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp")
    temporary.write_text(output, encoding="utf-8")
    os.replace(temporary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
