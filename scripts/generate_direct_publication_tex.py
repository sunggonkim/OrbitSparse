#!/usr/bin/env python3
"""Generate hash-bound TeX macros for the direct-publication diagnostics."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_direct_publication_ab as direct_ab  # noqa: E402
import summarize_direct_publication_profile_pair as profile_pair  # noqa: E402


EXPECTED_SUMMARY_SHA256 = (
    "882faa41d9ebdd4b4bf73125bc2d50ad7de467ead8e57834250cb4b74cd6913b"
)
EXPECTED_RAW_AGGREGATE_SHA256 = (
    "29e5c1b32b0367080978bbf7ef0dca3a1f474eb2304b4d24fa41915d18350587"
)
EXPECTED_PROFILE_SUMMARY_SHA256 = (
    "56f1057baa4ba00155ed137d68f372042338fbd6972baf890aa8445404c9df27"
)
EXPECTED_PROFILE_OFF_MANIFEST_SHA256 = (
    "36dd936a72d32ceceb2d374dd1dd66d40f03aee04c4031f20d2ce8a701ac75f8"
)
EXPECTED_PROFILE_ON_MANIFEST_SHA256 = (
    "f4ebfe0102037245f854ed7759cbd2f33831426d1b4eac465589e199b3a04e50"
)
EXPECTED_CONFIG_SHA256 = (
    "f0c8e1bf983f99a2fb2c57d5f887948663e7df275111cfbf2a6937c021dc679b"
)
EXPECTED_DENSITIES = (
    ("0.015625", "OneSixtyFourth", "1/64"),
    ("0.0625", "OneSixteenth", "1/16"),
    ("0.25", "OneFourth", "1/4"),
    ("1", "Full", "1"),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_object(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{label} root is not an object")
    return value


def finite(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value)),
        f"{label} is invalid",
    )
    return float(value)


def command(name: str, value: str) -> str:
    require(name.isalpha(), f"TeX command name is not alphabetic: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def validate_and_load(
    summary_path: Path,
    raw_dir: Path,
    config_path: Path,
    profile_summary_path: Path,
    profile_off_manifest_path: Path,
    profile_on_manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    require(
        direct_ab.sha256(summary_path) == EXPECTED_SUMMARY_SHA256,
        "processed direct-publication summary SHA-256 differs",
    )
    summary = load_object(summary_path, "direct-publication summary")
    require(
        summary.get("schema_version") == 1
        and summary.get("experiment")
        == "jetson-external-direct-publication-ab"
        and summary.get("status") == "PASS"
        and summary.get("qualification") == "exploratory_only"
        and summary.get("promotion_eligible") is False
        and summary.get("claim_qualified") is False
        and summary.get("warmup_pairs") == 3
        and summary.get("measured_pairs") == 20
        and summary.get("aggregate_pair_samples") == 80
        and summary.get("structural_false_zero_events") == 0
        and summary.get("binary_identity")
        == "one_sha256_identical_binary_for_on_and_off"
        and summary.get("active_count_authority")
        == "exact_candidate_payload_witness_and_candidate_equals_active",
        "direct-publication summary identity or qualification differs",
    )

    require(
        direct_ab.sha256(config_path) == EXPECTED_CONFIG_SHA256
        == summary.get("source_config_sha256"),
        "direct-publication config SHA-256 differs",
    )
    config = direct_ab.load_config(config_path)
    raw_hash = direct_ab.verify_raw_hash_manifest(raw_dir, config)
    require(
        raw_hash.get("aggregate_sha256")
        == EXPECTED_RAW_AGGREGATE_SHA256
        == summary.get("raw_hash_aggregate_sha256")
        and len(raw_hash.get("files", [])) == 48
        and summary.get("sealed_raw_file_count") == 48,
        "direct-publication raw aggregate or file count differs",
    )
    campaign = load_object(raw_dir / "manifest.json", "campaign manifest")
    require(
        campaign.get("schema_version") == 1
        and campaign.get("experiment") == summary["experiment"]
        and campaign.get("status") == "complete"
        and campaign.get("qualification") == "exploratory_only"
        and campaign.get("promotion_eligible") is False
        and campaign.get("claim_qualified") is False
        and campaign.get("source_config_sha256")
        == EXPECTED_CONFIG_SHA256
        and campaign.get("binary_sha256") == summary.get("binary_sha256"),
        "direct-publication campaign manifest differs",
    )
    # The runner summarizes before it writes its two sealing manifests.
    # Recreate that exact read-only view so the paper generator independently
    # recomputes the result without mutating the sealed campaign directory.
    with tempfile.TemporaryDirectory(
        prefix="sparseq-direct-publication-paper-"
    ) as temporary:
        pre_summary = Path(temporary)
        for name in direct_ab.expected_jsonl_names(config) | {
            "environment.json"
        }:
            os.symlink((raw_dir / name).resolve(), pre_summary / name)
        recomputed = direct_ab.summarize_raw(pre_summary, config)
    require(
        campaign.get("result") == recomputed,
        "direct-publication campaign result differs from raw records",
    )
    for key, value in recomputed.items():
        require(
            summary.get(key) == value,
            f"direct-publication processed {key} differs from raw records",
        )

    require(
        direct_ab.sha256(profile_summary_path)
        == EXPECTED_PROFILE_SUMMARY_SHA256,
        "processed direct-publication profile SHA-256 differs",
    )
    profile = load_object(
        profile_summary_path, "direct-publication profile summary"
    )
    require(
        profile.get("schema_version") == 1
        and profile.get("experiment")
        == "direct-publication-cuda-profile-pair-summary"
        and profile.get("status") == "PASS"
        and profile.get("qualification") == "exploratory_only"
        and profile.get("promotion_eligible") is False,
        "direct-publication profile identity or qualification differs",
    )
    off_hash = direct_ab.sha256(profile_off_manifest_path)
    on_hash = direct_ab.sha256(profile_on_manifest_path)
    require(
        off_hash == EXPECTED_PROFILE_OFF_MANIFEST_SHA256
        and on_hash == EXPECTED_PROFILE_ON_MANIFEST_SHA256,
        "direct-publication profile manifest SHA-256 differs",
    )
    inputs = profile.get("inputs")
    require(
        isinstance(inputs, dict)
        and inputs.get("direct_publication_off", {}).get(
            "manifest_sha256"
        )
        == off_hash
        and inputs.get("direct_publication_on", {}).get(
            "manifest_sha256"
        )
        == on_hash,
        "profile summary is not bound to the supplied manifests",
    )
    recomputed_profile = profile_pair.summarize(
        load_object(profile_off_manifest_path, "off profile manifest"),
        load_object(profile_on_manifest_path, "on profile manifest"),
        off_path=str(inputs["direct_publication_off"]["manifest"]),
        on_path=str(inputs["direct_publication_on"]["manifest"]),
        off_sha256=off_hash,
        on_sha256=on_hash,
    )
    require(
        profile == recomputed_profile,
        "direct-publication profile differs from raw manifests",
    )
    require(
        profile.get("pair_validation", {}).get("gate_bench_sha256")
        == summary.get("binary_sha256"),
        "A/B and profile evidence use different binaries",
    )
    return summary, profile


def render(
    summary: dict[str, Any], profile: dict[str, Any]
) -> str:
    densities = summary.get("densities")
    require(isinstance(densities, dict), "density results are missing")
    require(
        set(densities) == {key for key, _, _ in EXPECTED_DENSITIES},
        "direct-publication density crossing differs",
    )
    lines = [
        "% Generated by scripts/generate_direct_publication_tex.py.",
        "% Sealed exploratory evidence; do not edit measured values by hand.",
        command("DirectPublicationSummaryHash", EXPECTED_SUMMARY_SHA256),
        command("DirectPublicationRawHash", EXPECTED_RAW_AGGREGATE_SHA256),
        command(
            "DirectPublicationProfileSummaryHash",
            EXPECTED_PROFILE_SUMMARY_SHA256,
        ),
        command(
            "DirectPublicationProfileOffManifestHash",
            EXPECTED_PROFILE_OFF_MANIFEST_SHA256,
        ),
        command(
            "DirectPublicationProfileOnManifestHash",
            EXPECTED_PROFILE_ON_MANIFEST_SHA256,
        ),
        command(
            "DirectPublicationMeasuredPairs",
            str(summary["measured_pairs"]),
        ),
        command(
            "DirectPublicationPairSamples",
            str(summary["aggregate_pair_samples"]),
        ),
        command(
            "DirectPublicationDensityGeomeanMedian",
            (
                f"{finite(summary['aggregate_geomean_of_density_paired_medians'], 'density geomean'):.3f}"
            ),
        ),
    ]
    for key, suffix, display in EXPECTED_DENSITIES:
        density = densities[key]
        require(isinstance(density, dict), f"density {key} is invalid")
        require(
            density.get("measured_pairs") == summary["measured_pairs"]
            and density.get("structural_false_zero_events") == 0
            and density.get("paired_ratio_direction")
            == (
                "direct_publication_off_elapsed_ns_over_"
                "direct_publication_on_elapsed_ns"
            ),
            f"density {key} scope or authority differs",
        )
        lines.extend(
            [
                command(
                    f"DirectPublication{suffix}Density",
                    display,
                ),
                command(
                    f"DirectPublication{suffix}PairedMedian",
                    (
                        f"{finite(density['paired_ratio_median'], f'{key} paired median'):.3f}"
                    ),
                ),
                command(
                    f"DirectPublication{suffix}PeakReduction",
                    (
                        f"{finite(density['off_over_on_peak_allocated_bytes'], f'{key} peak reduction'):.3f}"
                    ),
                ),
            ]
        )

    kernel = finite(
        profile["kernel_metrics"]["total_ns"][
            "off_minus_on_fraction_of_off"
        ],
        "kernel-time reduction",
    )
    api = finite(
        profile["cuda_api_metrics"]["total_ns"][
            "off_minus_on_fraction_of_off"
        ],
        "CUDA API-time reduction",
    )
    require(
        kernel > 0.0 and api < 0.0,
        "profile no longer shows the sealed kernel/API tradeoff",
    )
    lines.extend(
        [
            command(
                "DirectPublicationKernelReductionPercent",
                f"{100.0 * kernel:.2f}",
            ),
            command(
                "DirectPublicationCudaApiIncreasePercent",
                f"{-100.0 * api:.2f}",
            ),
        ]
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
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--profile-summary", required=True, type=Path)
    parser.add_argument("--profile-off-manifest", required=True, type=Path)
    parser.add_argument("--profile-on-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summary, profile = validate_and_load(
        arguments.summary,
        arguments.raw_dir.resolve(),
        arguments.config,
        arguments.profile_summary,
        arguments.profile_off_manifest,
        arguments.profile_on_manifest,
    )
    write_atomic(arguments.output, render(summary, profile))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"generate_direct_publication_tex: {error}", file=sys.stderr)
        raise SystemExit(1)
