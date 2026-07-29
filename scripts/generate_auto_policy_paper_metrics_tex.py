#!/usr/bin/env python3
"""Generate the small, public paper metric surface from a verified summary.

The upstream paper-metrics summarizer owns all raw-evidence validation.  This
generator deliberately exposes only the three quantities used in the paper:
accuracy, complete-circuit runtime, and throughput.  It independently checks
the derived arithmetic and fails closed unless the distribution-level claim
gate passes for every preregistered workload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


SCHEMA_NAME = "jetson_auto_policy_paper_metrics_distribution_v1"
EXPECTED_FAMILIES = (
    ("Reversible", "reversible"),
    ("Mixed", "hybrid"),
    ("QFT", "qft"),
    ("Random", "adverse"),
)
FAMILY_MACROS = {
    "Reversible": "Reversible",
    "Mixed": "Mixed",
    "QFT": "Qft",
    "Random": "Random",
}
RAW_SHA256 = re.compile(r"^[0-9a-f]{64}$")
SAFE_NUMBER = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?$")
MEDIAN_RUNTIME_RATIO_LIMIT = 1.05
P95_RUNTIME_RATIO_LIMIT = 1.10


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def mapping(value: object, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    return value


def sequence(value: object, label: str) -> list[Any]:
    require(isinstance(value, list), f"{label} must be an array")
    return value


def boolean(value: object, label: str) -> bool:
    require(type(value) is bool, f"{label} must be boolean")
    return bool(value)


def integer(value: object, label: str, *, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} must be an integer >= {minimum}",
    )
    return int(value)


def finite(
    value: object,
    label: str,
    *,
    minimum: float | None = None,
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} must be finite",
    )
    checked = float(value)
    if minimum is not None:
        require(checked >= minimum, f"{label} must be >= {minimum}")
    return checked


def same(left: float, right: float, label: str) -> None:
    require(
        math.isclose(left, right, rel_tol=1.0e-12, abs_tol=1.0e-12),
        f"{label} differs from independently recomputed value",
    )


def distribution(value: object, label: str) -> dict[str, float]:
    checked = mapping(value, label)
    require(
        set(checked) == {"p5", "median", "p95"},
        f"{label} must contain exactly p5/median/p95",
    )
    result = {
        key: finite(checked.get(key), f"{label}.{key}", minimum=0.0)
        for key in ("p5", "median", "p95")
    }
    require(
        result["p5"] <= result["median"] <= result["p95"],
        f"{label} quantiles are not ordered",
    )
    return result


def metric_surface(value: object, label: str) -> dict[str, dict[str, float]]:
    checked = mapping(value, label)
    require(
        set(checked)
        == {"runtime_ms", "throughput_million_gates_per_second"},
        f"{label} has unexpected metric fields",
    )
    runtime = distribution(checked.get("runtime_ms"), f"{label}.runtime_ms")
    throughput = distribution(
        checked.get("throughput_million_gates_per_second"),
        f"{label}.throughput",
    )
    require(
        runtime["median"] > 0.0 and throughput["median"] > 0.0,
        f"{label} median runtime/throughput must be positive",
    )
    return {"runtime_ms": runtime, "throughput": throughput}


def validate(metrics: object) -> dict[str, Any]:
    checked = mapping(metrics, "paper metrics")
    require(
        checked.get("schema_name") == SCHEMA_NAME
        and checked.get("schema_version") == 1,
        "paper metric schema is unsupported",
    )

    provenance = mapping(checked.get("provenance"), "provenance")
    require(
        set(provenance)
        == {
            "source_summary_sha256",
            "source_summary_schema_name",
            "source_summary_schema_version",
        },
        "provenance fields differ from the sealed schema",
    )
    source_sha = provenance.get("source_summary_sha256")
    require(
        isinstance(source_sha, str)
        and RAW_SHA256.fullmatch(source_sha) is not None,
        "source summary SHA-256 is invalid",
    )
    require(
        isinstance(provenance.get("source_summary_schema_name"), str)
        and bool(provenance["source_summary_schema_name"])
        and integer(
            provenance.get("source_summary_schema_version"),
            "provenance.source_summary_schema_version",
            minimum=1,
        )
        >= 1,
        "source summary schema provenance is invalid",
    )

    coverage = mapping(checked.get("coverage"), "coverage")
    require(
        integer(coverage.get("family_count"), "coverage.family_count") == 4
        and integer(
            coverage.get("samples_per_family"),
            "coverage.samples_per_family",
        )
        == 25
        and integer(coverage.get("pair_count"), "coverage.pair_count") == 100
        and integer(coverage.get("record_count"), "coverage.record_count")
        == 300,
        "paper metric coverage is not the complete preregistered campaign",
    )

    accuracy = mapping(checked.get("accuracy"), "accuracy")
    maximum_error = finite(
        accuracy.get("maximum_relative_l2_error"),
        "accuracy.maximum_relative_l2_error",
        minimum=0.0,
    )
    error_limit = finite(
        accuracy.get("relative_l2_error_limit"),
        "accuracy.relative_l2_error_limit",
        minimum=0.0,
    )
    require(
        error_limit > 0.0
        and maximum_error <= error_limit
        and integer(
            accuracy.get("structural_false_zero_events"),
            "accuracy.structural_false_zero_events",
        )
        == 0
        and integer(
            accuracy.get("correctness_replay_records"),
            "accuracy.correctness_replay_records",
        )
        == 300
        and integer(
            accuracy.get("support_trace_replay_records"),
            "accuracy.support_trace_replay_records",
        )
        == 300
        and integer(
            accuracy.get("exact_support_digest_matches"),
            "accuracy.exact_support_digest_matches",
        )
        == 100
        and boolean(accuracy.get("pass"), "accuracy.pass"),
        "accuracy gate is incomplete or failed",
    )

    selector = mapping(checked.get("selector"), "selector")
    selected_backend_counts = mapping(
        selector.get("selected_backend_counts"),
        "selector.selected_backend_counts",
    )
    require(
        selected_backend_counts
        == {"block_sparse_cuda": 50, "dense_cuquantum": 50}
        and integer(
            selector.get("conversion_attempts"),
            "selector.conversion_attempts",
        )
        == 0
        and integer(
            selector.get("representation_conversions"),
            "selector.representation_conversions",
        )
        == 0
        and integer(
            selector.get("runtime_gate_selector_evaluations"),
            "selector.runtime_gate_selector_evaluations",
        )
        == 0
        and boolean(
            selector.get("deterministic_child_consistency"),
            "selector.deterministic_child_consistency",
        ),
        "automatic-choice selector contract failed",
    )

    gate = mapping(checked.get("paper_claim_gate"), "paper_claim_gate")
    require(
        gate.get("comparison")
        == "automatic_to_selected_fixed_child_distribution_ratio",
        "paper claim comparison is unsupported",
    )
    same(
        finite(
            gate.get("median_runtime_ratio_limit"),
            "paper_claim_gate.median_runtime_ratio_limit",
        ),
        MEDIAN_RUNTIME_RATIO_LIMIT,
        "median runtime ratio limit",
    )
    same(
        finite(
            gate.get("p95_runtime_ratio_limit"),
            "paper_claim_gate.p95_runtime_ratio_limit",
        ),
        P95_RUNTIME_RATIO_LIMIT,
        "P95 runtime ratio limit",
    )

    raw_families = sequence(checked.get("families"), "families")
    require(
        len(raw_families) == len(EXPECTED_FAMILIES),
        "paper metrics must contain exactly four families",
    )
    validated_families: list[dict[str, Any]] = []
    family_passes: list[bool] = []
    for index, (public_name, source_name) in enumerate(EXPECTED_FAMILIES):
        family = mapping(raw_families[index], f"families[{index}]")
        require(
            family.get("name") == public_name
            and family.get("source_family") == source_name
            and integer(
                family.get("sample_count"),
                f"families[{index}].sample_count",
            )
            == 25,
            f"{public_name} identity or coverage differs",
        )
        child = mapping(
            family.get("selected_fixed_child"),
            f"{public_name}.selected_fixed_child",
        )
        expected_backend = (
            "block_sparse_cuda"
            if source_name in {"reversible", "hybrid"}
            else "dense_cuquantum"
        )
        expected_variant = (
            "certificate"
            if expected_backend == "block_sparse_cuda"
            else "dense"
        )
        require(
            child.get("backend") == expected_backend
            and child.get("source_variant") == expected_variant
            and mapping(
                child.get("observed_backend_counts"),
                f"{public_name}.observed_backend_counts",
            )
            == {expected_backend: 25}
            and boolean(
                child.get("consistent"),
                f"{public_name}.selected_fixed_child.consistent",
            ),
            f"{public_name} selected fixed child is inconsistent",
        )

        automatic = metric_surface(
            family.get("automatic"), f"{public_name}.automatic"
        )
        cu_state_vec = metric_surface(
            family.get("cuStateVec"), f"{public_name}.cuStateVec"
        )
        selected = metric_surface(
            family.get("selected_fixed_child_metrics"),
            f"{public_name}.selected_fixed_child_metrics",
        )
        family_gate = mapping(
            family.get("paper_claim_gate"),
            f"{public_name}.paper_claim_gate",
        )
        median_ratio = (
            automatic["runtime_ms"]["median"]
            / selected["runtime_ms"]["median"]
        )
        p95_ratio = (
            automatic["runtime_ms"]["p95"]
            / selected["runtime_ms"]["p95"]
        )
        same(
            finite(
                family_gate.get("median_runtime_ratio"),
                f"{public_name}.median_runtime_ratio",
            ),
            median_ratio,
            f"{public_name} median runtime ratio",
        )
        same(
            finite(
                family_gate.get("p95_runtime_ratio"),
                f"{public_name}.p95_runtime_ratio",
            ),
            p95_ratio,
            f"{public_name} P95 runtime ratio",
        )
        median_pass = median_ratio <= MEDIAN_RUNTIME_RATIO_LIMIT
        p95_pass = p95_ratio <= P95_RUNTIME_RATIO_LIMIT
        family_pass = median_pass and p95_pass
        require(
            boolean(
                family_gate.get("median_pass"),
                f"{public_name}.median_pass",
            )
            == median_pass
            and boolean(
                family_gate.get("p95_pass"),
                f"{public_name}.p95_pass",
            )
            == p95_pass
            and boolean(
                family_gate.get("pass"),
                f"{public_name}.paper_claim_gate.pass",
            )
            == family_pass,
            f"{public_name} gate booleans differ from recomputed ratios",
        )
        family_passes.append(family_pass)
        validated_families.append(
            {
                **family,
                "_automatic": automatic,
                "_cuStateVec": cu_state_vec,
                "_selected": selected,
                "_median_ratio": median_ratio,
                "_p95_ratio": p95_ratio,
            }
        )

    all_families_pass = all(family_passes)
    require(
        boolean(
            gate.get("all_families_pass"),
            "paper_claim_gate.all_families_pass",
        )
        == all_families_pass,
        "aggregate paper claim gate differs from family metrics",
    )

    diagnostic = mapping(
        checked.get("nonblocking_paired_regret_diagnostic"),
        "nonblocking_paired_regret_diagnostic",
    )
    require(
        boolean(
            diagnostic.get("affects_paper_claim_eligibility"),
            "nonblocking diagnostic eligibility flag",
        )
        is False,
        "paired-regret diagnostic must remain nonblocking",
    )

    reasons = sequence(checked.get("reasons"), "reasons")
    require(
        all(isinstance(reason, str) and bool(reason) for reason in reasons),
        "paper claim reasons are malformed",
    )
    eligible = boolean(
        checked.get("paper_claim_eligible"),
        "paper_claim_eligible",
    )
    independently_eligible = all_families_pass
    require(
        eligible == independently_eligible,
        "paper claim eligibility differs from recomputed metrics",
    )
    require(
        eligible and not reasons,
        "paper TeX generation requires an eligible, reason-free artifact",
    )
    return {
        **checked,
        "_validated_families": validated_families,
        "_validated_accuracy": accuracy,
        "_validated_selector": selector,
        "_validated_gate": gate,
    }


def format_fixed(value: float, places: int) -> str:
    checked = finite(value, "TeX value")
    if abs(checked) < 0.5 * 10.0 ** (-places):
        checked = 0.0
    rendered = f"{checked:.{places}f}"
    require(SAFE_NUMBER.fullmatch(rendered) is not None, "unsafe TeX number")
    return rendered


def command(name: str, value: str) -> str:
    require(name.isalpha(), f"invalid TeX command name: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def render(metrics: object, input_sha256: str) -> str:
    require(
        RAW_SHA256.fullmatch(input_sha256) is not None,
        "paper metrics input SHA-256 is invalid",
    )
    checked = validate(metrics)
    accuracy = mapping(
        checked["_validated_accuracy"], "validated accuracy"
    )
    selector = mapping(
        checked["_validated_selector"], "validated selector"
    )
    lines = [
        "% Generated by scripts/generate_auto_policy_paper_metrics_tex.py.",
        "% Accuracy, Runtime, and Throughput only; do not edit.",
        f"% Input paper-metrics SHA-256: {input_sha256}",
        command("AutoPaperMetricsSha", input_sha256),
        command("AutoPaperClaimEligible", "1"),
        command(
            "AutoPaperMaximumRelativeLTwo",
            format_fixed(
                float(accuracy["maximum_relative_l2_error"]), 9
            ),
        ),
        command(
            "AutoPaperRelativeLTwoLimit",
            format_fixed(float(accuracy["relative_l2_error_limit"]), 9),
        ),
        command(
            "AutoPaperStructuralFalseZeroCount",
            str(int(accuracy["structural_false_zero_events"])),
        ),
        command(
            "AutoPaperCorrectnessReplayCount",
            str(int(accuracy["correctness_replay_records"])),
        ),
        command(
            "AutoPaperSupportReplayCount",
            str(int(accuracy["support_trace_replay_records"])),
        ),
        command(
            "AutoPaperExactSupportMatchCount",
            str(int(accuracy["exact_support_digest_matches"])),
        ),
        command(
            "AutoPaperRuntimeSelectorEvaluationCount",
            str(int(selector["runtime_gate_selector_evaluations"])),
        ),
        command(
            "AutoPaperRepresentationConversionCount",
            str(int(selector["representation_conversions"])),
        ),
        command(
            "AutoPaperMedianRuntimeRatioLimit",
            format_fixed(MEDIAN_RUNTIME_RATIO_LIMIT, 2),
        ),
        command(
            "AutoPaperPninetyfiveRuntimeRatioLimit",
            format_fixed(P95_RUNTIME_RATIO_LIMIT, 2),
        ),
    ]
    for family in checked["_validated_families"]:
        prefix = FAMILY_MACROS[str(family["name"])]
        for public_variant, key in (
            ("Automatic", "_automatic"),
            ("CuStateVec", "_cuStateVec"),
        ):
            surface = family[key]
            for quantile, quantile_macro in (
                ("p5", "Pfive"),
                ("median", "Median"),
                ("p95", "Pninetyfive"),
            ):
                runtime = surface["runtime_ms"][quantile]
                throughput_million = surface["throughput"][quantile]
                lines.extend(
                    [
                        command(
                            (
                                f"AutoPaper{prefix}{public_variant}"
                                f"Runtime{quantile_macro}Ms"
                            ),
                            format_fixed(runtime, 6),
                        ),
                        command(
                            (
                                f"AutoPaper{prefix}{public_variant}"
                                f"Throughput{quantile_macro}KGatePerSecond"
                            ),
                            format_fixed(throughput_million * 1.0e3, 3),
                        ),
                    ]
                )
        lines.extend(
            [
                command(
                    f"AutoPaper{prefix}MedianRuntimeRatio",
                    format_fixed(float(family["_median_ratio"]), 6),
                ),
                command(
                    f"AutoPaper{prefix}PninetyfiveRuntimeRatio",
                    format_fixed(float(family["_p95_ratio"]), 6),
                ),
                command(f"AutoPaper{prefix}ClaimPass", "1"),
            ]
        )
    return "\n".join(lines) + "\n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    value = json.loads(args.metrics.read_text(encoding="utf-8"))
    write_atomic(args.output, render(value, sha256(args.metrics)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=os.sys.stderr)
        raise SystemExit(1)
