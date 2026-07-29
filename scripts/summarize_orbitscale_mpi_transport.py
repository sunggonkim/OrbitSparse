#!/usr/bin/env python3
"""Verify and summarize sealed same-host MPI process-transport evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import run_orbitscale_mpi_transport as campaign


SUMMARY_SCHEMA = "sparseq.orbitscale.mpi_transport_summary.v1"
FIT_FORMULA = (
    "t_ns = intercept + alpha * payload_bytes + beta * mpi_messages"
)
CAUSALITY_STATEMENT = (
    "alpha and beta are descriptive local least-squares fit coefficients, "
    "not causal effects"
)
CONTROLLER_USE_STATEMENT = (
    "The fit may parameterize or sanity-check only a modeled local same-host "
    "process-transport term in an OrbitScale controller; it is not evidence "
    "for end-to-end execution, multi-node scaling, or physical-network cost."
)
TRANSPORT_TEX_IDENTITIES = (
    ("vader_shared_memory", "Vader", "VADER"),
    ("tcp_loopback", "TCPLoopback", "TCP loopback"),
)
SAFE_TEX_NUMBER = re.compile(r"^-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?$")


def _safe_campaign_path(root: Path, value: Any, label: str) -> Path:
    campaign.require(isinstance(value, str) and value, f"{label} path is invalid")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as error:
        raise campaign.CampaignError(f"{label} path escapes campaign") from error
    campaign.require(candidate.is_file(), f"{label} file is missing")
    return candidate


def _verify_file_record(
    root: Path, record: Any, label: str
) -> Path:
    campaign.require(isinstance(record, dict), f"{label} record is invalid")
    path = _safe_campaign_path(root, record.get("path"), label)
    campaign.require(
        isinstance(record.get("bytes"), int)
        and not isinstance(record.get("bytes"), bool)
        and path.stat().st_size == record["bytes"]
        and campaign.sha256_file(path) == record.get("sha256"),
        f"{label} file record differs",
    )
    return path


def _verify_self_digest(
    value: Mapping[str, Any], field: str, label: str
) -> None:
    observed = value.get(field)
    unsigned = dict(value)
    unsigned.pop(field, None)
    campaign.require(
        isinstance(observed, str)
        and observed == campaign.canonical_digest(unsigned),
        f"{label} digest differs",
    )


def _validate_profile(profile: Any, paper_eligible: Any) -> Mapping[str, Any]:
    campaign.require(isinstance(profile, dict), "campaign profile is invalid")
    campaign.require(
        profile.get("semantic_payload_bytes") == campaign.FINAL_PAYLOADS
        and profile.get("semantic_message_counts") == campaign.FINAL_MESSAGES
        and profile.get("rank_count") == 2,
        "campaign factorial grid differs from frozen config",
    )
    name = profile.get("name")
    if name == "final":
        campaign.require(
            profile.get("warmup_repetitions") == campaign.FINAL_WARMUPS
            and profile.get("measured_repetitions")
            == campaign.FINAL_REPETITIONS
            and profile.get("paper_eligible") is True
            and paper_eligible is True,
            "final profile is not paper-eligible frozen evidence",
        )
    elif name == "smoke":
        campaign.require(
            profile.get("warmup_repetitions") == campaign.SMOKE_WARMUPS
            and profile.get("measured_repetitions")
            == campaign.SMOKE_REPETITIONS
            and profile.get("paper_eligible") is False
            and paper_eligible is False,
            "smoke profile eligibility differs",
        )
    else:
        raise campaign.CampaignError(f"unsupported profile: {name}")
    return profile


def verify_campaign(root: Path) -> dict[str, Any]:
    """Fail closed on any manifest, inventory, input, or sample alteration."""
    root = root.resolve()
    manifest_path = root / "manifest.json"
    campaign.require(manifest_path.is_file(), "sealed manifest is missing")
    manifest = campaign.load_json(manifest_path)
    campaign.require(isinstance(manifest, dict), "sealed manifest is invalid")
    _verify_self_digest(manifest, "manifest_digest", "manifest")
    campaign.require(
        manifest.get("schema_version") == campaign.SCHEMA_VERSION
        and manifest.get("experiment") == campaign.EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("claim_scope") == campaign.CLAIM_SCOPE
        and manifest.get("claim_boundary") == campaign.CLAIM_BOUNDARY
        and manifest.get("capabilities") == campaign.CAPABILITIES
        and manifest.get("all_checksums_pass") is True
        and manifest.get("all_samples_pass") is True,
        "sealed campaign identity or claim boundary differs",
    )
    profile = _validate_profile(
        manifest.get("profile"), manifest.get("paper_eligible")
    )

    inventory_record = manifest.get("raw_inventory")
    campaign.require(
        isinstance(inventory_record, dict), "raw inventory seal is missing"
    )
    inventory_path = _safe_campaign_path(
        root, inventory_record.get("path"), "raw inventory"
    )
    campaign.require(
        campaign.sha256_file(inventory_path) == inventory_record.get("sha256"),
        "raw inventory file changed",
    )
    inventory = campaign.load_json(inventory_path)
    campaign.require(isinstance(inventory, dict), "raw inventory is invalid")
    campaign.verify_inventory(root, inventory)
    campaign.require(
        inventory.get("inventory_digest")
        == inventory_record.get("inventory_digest"),
        "manifest/raw inventory digest differs",
    )

    config_record = manifest.get("config")
    campaign.require(isinstance(config_record, dict), "config seal is missing")
    config_path = _verify_file_record(
        root, config_record.get("sealed_copy"), "sealed config"
    )
    config = campaign.validate_config(campaign.load_json(config_path))
    campaign.require(
        config_record.get("canonical_digest")
        == campaign.canonical_digest(config)
        == campaign.FROZEN_CONFIG_DIGEST,
        "config canonical digest differs",
    )

    source_record = manifest.get("source")
    campaign.require(
        isinstance(source_record, dict), "source identity seal is missing"
    )
    source_path = _verify_file_record(
        root, source_record.get("inventory"), "source inventory"
    )
    source_identity = campaign.load_json(source_path)
    campaign.require(
        isinstance(source_identity, dict), "source inventory is invalid"
    )
    _verify_self_digest(
        source_identity, "source_identity_digest", "source identity"
    )
    files = source_identity.get("files")
    campaign.require(
        isinstance(files, list)
        and files
        and source_identity.get("files_digest")
        == campaign.canonical_digest(files)
        and source_record.get("source_identity_digest")
        == source_identity.get("source_identity_digest"),
        "source inventory digest differs",
    )

    runtime = manifest.get("runtime")
    campaign.require(isinstance(runtime, dict), "runtime seal is missing")
    environment_path = _verify_file_record(
        root, runtime.get("environment"), "environment"
    )
    environment = campaign.load_json(environment_path)
    campaign.require(isinstance(environment, dict), "environment is invalid")
    _verify_self_digest(environment, "environment_digest", "environment")
    campaign.require(
        runtime.get("environment_digest")
        == environment.get("environment_digest"),
        "manifest/environment digest differs",
    )
    build = manifest.get("build")
    campaign.require(
        isinstance(build, dict)
        and build.get("binary_name") == "orbitscale_mpi_transport_bench"
        and isinstance(build.get("binary_sha256"), str)
        and len(build["binary_sha256"]) == 64
        and isinstance(runtime.get("mpirun_sha256"), str)
        and len(runtime["mpirun_sha256"]) == 64,
        "binary or mpirun identity seal is invalid",
    )

    runs = manifest.get("transport_runs")
    campaign.require(
        isinstance(runs, list) and len(runs) == 2,
        "exactly two transport runs are required",
    )
    observed_transports: set[str] = set()
    verified_runs: list[dict[str, Any]] = []
    common_identity: Mapping[str, Any] | None = None
    for run in runs:
        campaign.require(isinstance(run, dict), "transport run is invalid")
        transport = run.get("transport")
        campaign.require(
            isinstance(transport, str)
            and transport in campaign.TRANSPORTS
            and transport not in observed_transports,
            "transport run name is invalid or duplicated",
        )
        observed_transports.add(transport)
        command = run.get("command")
        campaign.require(
            isinstance(command, list)
            and all(isinstance(part, str) and part for part in command)
            and run.get("command_digest") == campaign.canonical_digest(command)
            and run.get("returncode") == 0
            and run.get("transport_label")
            == campaign.TRANSPORTS[transport]["transport_label"],
            f"{transport}: command seal differs",
        )
        expected_command_tail = campaign.build_command(
            Path(command[0]),
            Path(manifest["build"]["binary_path"]),
            transport,
            profile,
        )[1:]
        campaign.require(
            command[1:] == expected_command_tail,
            f"{transport}: command is not the frozen transport selection",
        )
        stdout_path = _verify_file_record(
            root, run.get("stdout"), f"{transport} stdout"
        )
        _verify_file_record(root, run.get("stderr"), f"{transport} stderr")
        try:
            stdout = stdout_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            raise campaign.CampaignError(
                f"cannot read {transport} JSONL: {error}"
            ) from error
        rows = campaign.parse_jsonl(stdout, transport)
        validation = campaign.validate_rows(rows, transport, profile)
        campaign.require(
            run.get("validation") == validation,
            f"{transport}: recorded validation differs",
        )
        identity = {
            key: validation[key]
            for key in (
                "host",
                "mpi_library_version",
                "benchmark_build_fingerprint",
                "git_revision",
            )
        }
        if common_identity is None:
            common_identity = identity
        else:
            campaign.require(
                common_identity == identity,
                "transport runtime/build identities differ",
            )
        verified_runs.append(
            {"transport": transport, "rows": rows, "validation": validation}
        )
    campaign.require(
        observed_transports == set(campaign.TRANSPORTS),
        "VADER and forced TCP-loopback are both required",
    )
    campaign.require(
        runtime.get("common_identity") == common_identity,
        "manifest common runtime identity differs",
    )
    return {
        "root": root,
        "manifest": manifest,
        "inventory": inventory,
        "config": config,
        "source_identity": source_identity,
        "environment": environment,
        "runs": verified_runs,
    }


def percentile_type7(values: Sequence[float], probability: float) -> float:
    campaign.require(values, "percentile requires at least one value")
    campaign.require(
        math.isfinite(probability) and 0.0 <= probability <= 1.0,
        "percentile probability is invalid",
    )
    ordered = sorted(float(value) for value in values)
    campaign.require(
        all(math.isfinite(value) for value in ordered),
        "percentile input contains a non-finite value",
    )
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def fit_local_least_squares(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit an unconstrained descriptive OLS model with centered predictors."""
    campaign.require(len(rows) >= 3, "least-squares fit needs three samples")
    payloads = [
        float(row["semantic_payload_bytes_per_direction"]) for row in rows
    ]
    messages = [
        float(row["semantic_message_count_per_direction"]) for row in rows
    ]
    responses = [
        float(row["sample_one_way_equivalent_ns"]) for row in rows
    ]
    campaign.require(
        all(
            math.isfinite(value)
            for values in (payloads, messages, responses)
            for value in values
        ),
        "least-squares input contains a non-finite value",
    )
    count = len(rows)
    mean_payload = math.fsum(payloads) / count
    mean_messages = math.fsum(messages) / count
    mean_response = math.fsum(responses) / count
    centered_payloads = [value - mean_payload for value in payloads]
    centered_messages = [value - mean_messages for value in messages]
    centered_responses = [value - mean_response for value in responses]
    spp = math.fsum(value * value for value in centered_payloads)
    smm = math.fsum(value * value for value in centered_messages)
    spm = math.fsum(
        payload * message
        for payload, message in zip(
            centered_payloads, centered_messages, strict=True
        )
    )
    spy = math.fsum(
        payload * response
        for payload, response in zip(
            centered_payloads, centered_responses, strict=True
        )
    )
    smy = math.fsum(
        message * response
        for message, response in zip(
            centered_messages, centered_responses, strict=True
        )
    )
    determinant = spp * smm - spm * spm
    campaign.require(
        math.isfinite(determinant)
        and determinant > 0.0
        and spp > 0.0
        and smm > 0.0,
        "least-squares design matrix is singular",
    )
    alpha = (spy * smm - smy * spm) / determinant
    beta = (smy * spp - spy * spm) / determinant
    intercept = mean_response - alpha * mean_payload - beta * mean_messages
    predictions = [
        intercept + alpha * payload + beta * message
        for payload, message in zip(payloads, messages, strict=True)
    ]
    residual_sum_squares = math.fsum(
        (response - prediction) ** 2
        for response, prediction in zip(
            responses, predictions, strict=True
        )
    )
    total_sum_squares = math.fsum(
        (response - mean_response) ** 2 for response in responses
    )
    if total_sum_squares == 0.0:
        r_squared = 1.0 if residual_sum_squares == 0.0 else 0.0
    else:
        r_squared = 1.0 - residual_sum_squares / total_sum_squares
    rmse = math.sqrt(residual_sum_squares / count)
    campaign.require(
        all(
            math.isfinite(value)
            for value in (
                intercept,
                alpha,
                beta,
                residual_sum_squares,
                r_squared,
                rmse,
            )
        ),
        "least-squares result is non-finite",
    )
    return {
        "formula": FIT_FORMULA,
        "response": "sample_one_way_equivalent_ns",
        "predictors": {
            "payload_bytes": "semantic_payload_bytes_per_direction",
            "mpi_messages": "semantic_message_count_per_direction",
        },
        "sample_count": count,
        "intercept_ns": intercept,
        "alpha_ns_per_payload_byte": alpha,
        "beta_ns_per_mpi_message": beta,
        "r_squared": r_squared,
        "residual_sum_squares_ns2": residual_sum_squares,
        "rmse_ns": rmse,
        "fit_method": "ordinary_least_squares_with_centered_predictors",
        "fit_interpretation": CAUSALITY_STATEMENT,
        "unconstrained_coefficients": True,
    }


def summarize_verified(bundle: Mapping[str, Any]) -> dict[str, Any]:
    manifest = bundle["manifest"]
    transport_summaries: list[dict[str, Any]] = []
    for run in sorted(bundle["runs"], key=lambda item: item["transport"]):
        cells: dict[tuple[int, int], list[float]] = defaultdict(list)
        for row in run["rows"]:
            key = (
                row["semantic_payload_bytes_per_direction"],
                row["semantic_message_count_per_direction"],
            )
            cells[key].append(row["sample_one_way_equivalent_ns"])
        cell_summaries: list[dict[str, Any]] = []
        for (payload, messages), values in sorted(cells.items()):
            p50_ns = percentile_type7(values, 0.50)
            p99_ns = percentile_type7(values, 0.99)
            cell_summaries.append(
                {
                    "semantic_payload_bytes_per_direction": payload,
                    "semantic_message_count_per_direction": messages,
                    "sample_count": len(values),
                    "p50_one_way_equivalent_ns": p50_ns,
                    "p99_one_way_equivalent_ns": p99_ns,
                    "p50_one_way_equivalent_us": p50_ns / 1000.0,
                    "p99_one_way_equivalent_us": p99_ns / 1000.0,
                }
            )
        transport_summaries.append(
            {
                "transport": run["transport"],
                "sample_count": len(run["rows"]),
                "cells": cell_summaries,
                "local_linear_fit": fit_local_least_squares(run["rows"]),
            }
        )
    summary: dict[str, Any] = {
        "schema_name": SUMMARY_SCHEMA,
        "schema_version": 1,
        "experiment": campaign.EXPERIMENT,
        "source_manifest_digest": manifest["manifest_digest"],
        "source_raw_inventory_digest": manifest["raw_inventory"][
            "inventory_digest"
        ],
        "profile": manifest["profile"]["name"],
        "paper_eligible": manifest["paper_eligible"],
        "all_checksums_pass": True,
        "all_samples_pass": True,
        "claim_scope": campaign.CLAIM_SCOPE,
        "claim_boundary": campaign.CLAIM_BOUNDARY,
        "latency_definition": (
            "one-way-equivalent latency is measured MPI ping-pong RTT divided "
            "by two"
        ),
        "capabilities": campaign.CAPABILITIES,
        "transport_summaries": transport_summaries,
        "modeled_orbitscale_controller_cost_use": {
            "scope": campaign.CLAIM_SCOPE,
            "allowed_use": CONTROLLER_USE_STATEMENT,
            "forbidden_inferences": [
                "OrbitScale end-to-end performance",
                "multi-node scaling or speedup",
                "physical-network latency or bandwidth",
                "CUDA-aware MPI, NCCL, or NVLink performance",
            ],
        },
        "coefficient_interpretation": CAUSALITY_STATEMENT,
    }
    summary["summary_digest"] = campaign.canonical_digest(summary)
    return summary


def summarize_campaign(root: Path) -> dict[str, Any]:
    return summarize_verified(verify_campaign(root))


def _tex_number(value: Any, label: str, *, integer: bool = False) -> str:
    if integer:
        campaign.require(
            isinstance(value, int) and not isinstance(value, bool),
            f"{label} must be an integer",
        )
        rendered = str(value)
    else:
        campaign.require(
            isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{label} must be numeric",
        )
        numeric = float(value)
        campaign.require(math.isfinite(numeric), f"{label} must be finite")
        rendered = "0" if numeric == 0.0 else format(numeric, ".12g")
        rendered = rendered.replace("E", "e")
    campaign.require(
        SAFE_TEX_NUMBER.fullmatch(rendered) is not None,
        f"{label} is not safe numeric TeX",
    )
    return rendered


_TEX_DIGIT_NAMES = {
    "0": "Zero",
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "5": "Five",
    "6": "Six",
    "7": "Seven",
    "8": "Eight",
    "9": "Nine",
}


def _tex_integer_identifier(value: int) -> str:
    campaign.require(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0,
        "TeX identifier component must be a non-negative integer",
    )
    return "".join(_TEX_DIGIT_NAMES[digit] for digit in str(value))


def _validate_summary_for_tex(
    summary: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    _verify_self_digest(summary, "summary_digest", "summary")
    campaign.require(
        summary.get("schema_name") == SUMMARY_SCHEMA
        and summary.get("schema_version") == 1
        and summary.get("experiment") == campaign.EXPERIMENT
        and summary.get("claim_scope") == campaign.CLAIM_SCOPE
        and summary.get("claim_boundary") == campaign.CLAIM_BOUNDARY
        and summary.get("capabilities") == campaign.CAPABILITIES
        and summary.get("all_checksums_pass") is True
        and summary.get("all_samples_pass") is True
        and summary.get("coefficient_interpretation") == CAUSALITY_STATEMENT,
        "summary identity or fixed claim scope differs",
    )
    manifest_digest = summary.get("source_manifest_digest")
    campaign.require(
        isinstance(manifest_digest, str)
        and re.fullmatch(r"[0-9a-f]{64}", manifest_digest) is not None,
        "summary source manifest digest is invalid",
    )
    profile = summary.get("profile")
    paper_eligible = summary.get("paper_eligible")
    if profile == "final":
        campaign.require(
            paper_eligible is True,
            "only paper-eligible final evidence may use the final profile",
        )
        samples_per_cell = campaign.FINAL_REPETITIONS
    elif profile == "smoke":
        campaign.require(
            paper_eligible is False,
            "smoke evidence must remain paper-ineligible",
        )
        samples_per_cell = campaign.SMOKE_REPETITIONS
    else:
        raise campaign.CampaignError(f"unsupported summary profile: {profile}")
    controller_use = summary.get("modeled_orbitscale_controller_cost_use")
    campaign.require(
        isinstance(controller_use, dict)
        and controller_use.get("scope") == campaign.CLAIM_SCOPE,
        "summary controller-use scope differs",
    )

    values = summary.get("transport_summaries")
    campaign.require(
        isinstance(values, list) and len(values) == 2,
        "summary must contain exactly two transports",
    )
    transports: dict[str, dict[str, Any]] = {}
    expected_cells = {
        (payload, messages)
        for payload in campaign.FINAL_PAYLOADS
        for messages in campaign.FINAL_MESSAGES
    }
    for value in values:
        campaign.require(isinstance(value, dict), "transport summary is invalid")
        transport = value.get("transport")
        campaign.require(
            isinstance(transport, str)
            and transport in campaign.TRANSPORTS
            and transport not in transports,
            "transport summary is unknown or duplicated",
        )
        cells = value.get("cells")
        campaign.require(
            isinstance(cells, list) and len(cells) == len(expected_cells),
            f"{transport}: incomplete p50/p99 cell table",
        )
        observed_cells: set[tuple[int, int]] = set()
        for cell in cells:
            campaign.require(
                isinstance(cell, dict), f"{transport}: invalid cell summary"
            )
            payload = cell.get("semantic_payload_bytes_per_direction")
            messages = cell.get("semantic_message_count_per_direction")
            campaign.require(
                isinstance(payload, int)
                and not isinstance(payload, bool)
                and isinstance(messages, int)
                and not isinstance(messages, bool)
                and (payload, messages) in expected_cells
                and (payload, messages) not in observed_cells
                and cell.get("sample_count") == samples_per_cell,
                f"{transport}: cell identity/sample count differs",
            )
            p50_value = cell.get("p50_one_way_equivalent_ns")
            p99_value = cell.get("p99_one_way_equivalent_ns")
            campaign.require(
                isinstance(p50_value, (int, float))
                and not isinstance(p50_value, bool)
                and isinstance(p99_value, (int, float))
                and not isinstance(p99_value, bool),
                f"{transport}: p50/p99 latency must be numeric",
            )
            p50 = float(p50_value)
            p99 = float(p99_value)
            campaign.require(
                math.isfinite(p50)
                and math.isfinite(p99)
                and p50 > 0.0
                and p99 >= p50,
                f"{transport}: invalid p50/p99 latency",
            )
            _tex_number(p50, f"{transport} p50")
            _tex_number(p99, f"{transport} p99")
            observed_cells.add((payload, messages))
        expected_samples = len(expected_cells) * samples_per_cell
        fit = value.get("local_linear_fit")
        campaign.require(
            observed_cells == expected_cells
            and value.get("sample_count") == expected_samples
            and isinstance(fit, dict)
            and fit.get("sample_count") == expected_samples
            and fit.get("formula") == FIT_FORMULA
            and fit.get("fit_interpretation") == CAUSALITY_STATEMENT,
            f"{transport}: fit/sample contract differs",
        )
        for key in (
            "intercept_ns",
            "alpha_ns_per_payload_byte",
            "beta_ns_per_mpi_message",
            "r_squared",
        ):
            _tex_number(fit.get(key), f"{transport} {key}")
        transports[transport] = value
    campaign.require(
        set(transports) == set(campaign.TRANSPORTS),
        "VADER and forced TCP-loopback summaries are both required",
    )
    return transports


def render_tex(summary: Mapping[str, Any]) -> str:
    """Render deterministic TeX macros from a hash-verified summary only."""
    transports = _validate_summary_for_tex(summary)
    eligible = summary["paper_eligible"]
    profile = summary["profile"]
    eligibility_text = "true" if eligible else "false"
    lines = [
        "% Generated by summarize_orbitscale_mpi_transport.py; DO NOT EDIT.",
        (
            "% Source manifest SHA-256: "
            f"{summary['source_manifest_digest']}"
        ),
        (
            "\\newcommand{\\OrbitScaleMPITransportManifestDigest}{"
            f"{summary['source_manifest_digest']}}}"
        ),
        (
            "\\newcommand{\\OrbitScaleMPITransportProfile}{"
            f"{profile}}}"
        ),
        (
            "\\newcommand{\\OrbitScaleMPITransportPaperEligibility}{"
            f"{eligibility_text}}}"
        ),
        (
            "\\newcommand{\\OrbitScaleMPITransportScope}{\\detokenize{"
            f"{campaign.CLAIM_SCOPE}}}}}"
        ),
        "\\newif\\ifOrbitScaleMPITransportPaperEligible",
        (
            "\\OrbitScaleMPITransportPaperEligibletrue"
            if eligible
            else "\\OrbitScaleMPITransportPaperEligiblefalse"
        ),
    ]
    if not eligible:
        lines.extend(
            [
                "\\PackageError{orbitSparse}{OrbitScale MPI transport "
                "evidence is a paper-ineligible smoke run}{Run the frozen "
                "final profile before including this file in the paper.}",
            ]
        )

    table_rows: list[str] = []
    for transport, macro_name, display_name in TRANSPORT_TEX_IDENTITIES:
        value = transports[transport]
        fit = value["local_linear_fit"]
        lines.extend(
            [
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}SampleCount}}"
                    f"{{{_tex_number(value['sample_count'], transport, integer=True)}}}"
                ),
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}InterceptNs}}"
                    f"{{{_tex_number(fit['intercept_ns'], transport)}}}"
                ),
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}AlphaNsPerByte}}"
                    f"{{{_tex_number(fit['alpha_ns_per_payload_byte'], transport)}}}"
                ),
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}BetaNsPerMessage}}"
                    f"{{{_tex_number(fit['beta_ns_per_mpi_message'], transport)}}}"
                ),
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}RSquared}}"
                    f"{{{_tex_number(fit['r_squared'], transport)}}}"
                ),
            ]
        )
        cells = {
            (
                cell["semantic_payload_bytes_per_direction"],
                cell["semantic_message_count_per_direction"],
            ): cell
            for cell in value["cells"]
        }
        p50_coordinates: list[str] = []
        p99_coordinates: list[str] = []
        for payload in campaign.FINAL_PAYLOADS:
            for messages in campaign.FINAL_MESSAGES:
                cell = cells[(payload, messages)]
                p50 = _tex_number(
                    cell["p50_one_way_equivalent_ns"],
                    f"{transport} P{payload} M{messages} p50",
                )
                p99 = _tex_number(
                    cell["p99_one_way_equivalent_ns"],
                    f"{transport} P{payload} M{messages} p99",
                )
                lines.extend(
                    [
                        (
                            f"\\newcommand{{\\OrbitScaleMPI{macro_name}"
                            f"P{_tex_integer_identifier(payload)}"
                            f"M{_tex_integer_identifier(messages)}"
                            f"PFiveZeroNs}}{{{p50}}}"
                        ),
                        (
                            f"\\newcommand{{\\OrbitScaleMPI{macro_name}"
                            f"P{_tex_integer_identifier(payload)}"
                            f"M{_tex_integer_identifier(messages)}"
                            f"PNineNineNs}}{{{p99}}}"
                        ),
                    ]
                )
                table_rows.append(
                    f"{display_name} & {payload} & {messages} & "
                    f"{p50} & {p99} \\\\%"
                )
                if messages == 1:
                    p50_coordinates.append(f"({payload},{p50})")
                    p99_coordinates.append(f"({payload},{p99})")
        lines.extend(
            [
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}"
                    "MOnePFiveZeroCoordinates}{"
                    f"{' '.join(p50_coordinates)}}}"
                ),
                (
                    f"\\newcommand{{\\OrbitScaleMPI{macro_name}"
                    "MOnePNineNineCoordinates}{"
                    f"{' '.join(p99_coordinates)}}}"
                ),
            ]
        )
    lines.append("\\newcommand{\\OrbitScaleMPITransportTableRows}{%")
    lines.extend(table_rows)
    lines.append("}")
    return "\n".join(lines) + "\n"


def _validate_derived_output_path(
    root: Path, output: Path, allowed_inside_name: str
) -> None:
    if output.is_relative_to(root):
        campaign.require(
            output.relative_to(root) == Path(allowed_inside_name),
            f"derived output inside campaign must be {allowed_inside_name}",
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a sealed MPI campaign, emit transport-specific p50/p99 "
            "one-way-equivalent latency and a descriptive local OLS fit. "
            f"Scope: {campaign.CLAIM_SCOPE}."
        )
    )
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="derived summary path (default: CAMPAIGN_DIR/summary.json)",
    )
    parser.add_argument(
        "--tex-output",
        type=Path,
        help=(
            "optional atomic TeX macro output generated only after all "
            "campaign hashes and summary fields verify"
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help=(
            "replace derived JSON/TeX outputs only, never sealed raw evidence"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_args(argv)
    try:
        root = arguments.campaign_dir.resolve()
        summary = summarize_campaign(root)
        output = (
            arguments.output.resolve()
            if arguments.output is not None
            else root / "summary.json"
        )
        _validate_derived_output_path(root, output, "summary.json")
        tex_output = (
            arguments.tex_output.resolve()
            if arguments.tex_output is not None
            else None
        )
        if tex_output is not None:
            _validate_derived_output_path(root, tex_output, "summary.tex")
            campaign.require(
                tex_output != output,
                "JSON summary and TeX output paths must differ",
            )
        tex_content = render_tex(summary) if tex_output is not None else None
        derived_outputs = [output]
        if tex_output is not None:
            derived_outputs.append(tex_output)
        for path in derived_outputs:
            campaign.require(
                arguments.replace or not path.exists(),
                f"refusing to overwrite {path}",
            )
        campaign.atomic_json(output, summary, replace=arguments.replace)
        if tex_output is not None:
            campaign.atomic_bytes(
                tex_output,
                tex_content.encode("utf-8"),
                replace=arguments.replace,
            )
    except campaign.CampaignError as error:
        print(
            f"summarize_orbitscale_mpi_transport.py: ERROR: {error}",
            file=sys.stderr,
        )
        return 2
    print(
        "OrbitScale MPI transport summary verified: "
        f"{summary['summary_digest']}; "
        f"paper_eligible={str(summary['paper_eligible']).lower()}; "
        f"scope={campaign.CLAIM_SCOPE}"
    )
    for transport in summary["transport_summaries"]:
        fit = transport["local_linear_fit"]
        print(
            f"{transport['transport']}: "
            f"intercept_ns={fit['intercept_ns']:.6f}, "
            f"alpha_ns_per_byte={fit['alpha_ns_per_payload_byte']:.9f}, "
            f"beta_ns_per_message={fit['beta_ns_per_mpi_message']:.6f}, "
            f"R2={fit['r_squared']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
