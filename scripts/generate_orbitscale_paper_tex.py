#!/usr/bin/env python3
"""Generate paper macros from the sealed OrbitScale v2 Jetson evidence.

The generated file is intentionally small: figures remain hand-designed
TikZ/PGFPlots, while every numerical value they consume is validated here
against the canonical processed summary and manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any


EXPECTED_SUMMARY_SHA256 = (
    "5f51834e33ae8e132064701575adf8800bce8e4dd4349c4acfaba93691b392c9"
)
EXPECTED_MANIFEST_SHA256 = (
    "d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a"
)
EXPECTED_PROCESSED_DIGEST = (
    "sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d"
)
EXPECTED_RAW_DIGEST = (
    "sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d"
)
EXPECTED_RAW_MANIFEST_SHA256 = (
    "25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b"
)
EXPECTED_RAW_INVENTORY_SHA256 = (
    "f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d"
)
EXPECTED_RAW_INVENTORY_DIGEST = (
    "sha256:3fab6d5466e13ef1e35e49a83d7d0a4837dff716181e067428aaf01f126383c2"
)
EXPECTED_SUMMARY_ARTIFACT_SHA256 = EXPECTED_SUMMARY_SHA256

SEEDS = {211, 223, 227, 229, 233}
RANKS = {2, 4, 8}
TOPOLOGIES = {"ring", "two_group_hierarchical"}
HORIZONS = {1, 4, 8}
SUSTAINED = {
    "affine-reversible": "Affine",
    "monomial-local-mixing-hybrid": "Hybrid",
    "phase-heavy": "Phase",
}
ADVERSE = {
    "hadamard-prefix",
    "qaoa-ring",
    "qft-seeded",
    "random",
}
EXPECTED_FOOTPRINT_BYTES = {
    "hadamard-prefix": Counter({4_243_456: 72, 4_259_840: 18}),
    "qaoa-ring": Counter({4_259_840: 90}),
    "qft-seeded": Counter({4_243_456: 90}),
    "random": Counter({4_243_456: 90}),
}
EXPECTED_DENSE_FOOTPRINT_BYTES = 4_194_304
EXPECTED_CONVERSION_BYTES = 8_388_608
EXPECTED_RAW_ARTIFACT_COUNT = 462


@dataclasses.dataclass(frozen=True)
class RawFallbackEvidence:
    """Raw conversion-row facts used by the paper figures."""

    footprint_bytes: dict[str, Counter[int]]
    conversion_epochs: dict[str, Counter[int]]
    dense_footprint_bytes: int
    conversion_bytes: int
    artifact_count: int


@dataclasses.dataclass(frozen=True)
class ValidatedEvidence:
    """Processed aggregates plus their verified raw campaign."""

    summary: dict[str, Any]
    raw_fallback: RawFallbackEvidence


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    encoded = (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def load_object(path: Path, label: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{label} root must be an object")
    return value


def safe_relative(root: Path, value: Any, label: str) -> Path:
    require(
        isinstance(value, str)
        and value
        and not value.startswith("/")
        and ".." not in Path(value).parts,
        f"{label} has an unsafe path",
    )
    path = root / value
    require(path.is_file(), f"{label} is missing: {value}")
    return path


def validate_file_record(root: Path, record: Any, label: str) -> Path:
    require(isinstance(record, dict), f"{label} record is invalid")
    path = safe_relative(root, record.get("path"), label)
    require(
        record.get("bytes") == path.stat().st_size
        and record.get("sha256") == sha256(path),
        f"{label} content differs: {record.get('path')}",
    )
    return path


def validate_inventory_files(
    raw_root: Path, inventory: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    require(
        inventory.get("schema_version") == 2
        and inventory.get("experiment") == "orbitscale-jetson-v2",
        "raw inventory identity differs",
    )
    files = inventory.get("files")
    require(
        isinstance(files, list) and len(files) == EXPECTED_RAW_ARTIFACT_COUNT,
        "raw inventory artifact count differs",
    )
    require(
        inventory.get("inventory_digest") == canonical_digest(files)
        == EXPECTED_RAW_INVENTORY_DIGEST,
        "raw inventory logical digest differs",
    )
    records: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(files):
        path = validate_file_record(
            raw_root, record, f"raw inventory artifact {index}"
        )
        relative = path.relative_to(raw_root).as_posix()
        require(relative not in records, "raw inventory path is duplicated")
        records[relative] = record
    actual = {
        path.relative_to(raw_root).as_posix()
        for path in (raw_root / "raw").rglob("*")
        if path.is_file() and ".staging" not in path.parts
    }
    require(
        set(records) == actual,
        "raw inventory does not exhaust the semantic artifact tree",
    )
    return records


def read_conversion_rows(
    raw_root: Path,
    cell: dict[str, Any],
) -> list[dict[str, Any]]:
    task = cell.get("task")
    evidence = cell.get("evidence")
    require(
        isinstance(task, dict) and isinstance(evidence, dict),
        "raw semantic cell is malformed",
    )
    workload = task.get("workload")
    expected_identities = {
        (topology, horizon)
        for topology in task.get("topologies", [])
        for horizon in task.get("controller_horizons", [])
    }
    require(
        workload in ADVERSE and len(expected_identities) == 6,
        f"{workload} raw conversion matrix differs",
    )
    path = safe_relative(
        raw_root, evidence.get("path"), f"{workload} semantic artifact"
    )
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            for text in source:
                if '"converted_to_dense":true' not in text:
                    continue
                row = json.loads(text)
                require(
                    isinstance(row, dict)
                    and row.get("policy") == "sparse_to_dense_fallback",
                    f"{workload} has a non-fallback conversion row",
                )
                identity = (
                    row.get("topology_digest"),
                    row.get("controller_horizon"),
                )
                require(
                    identity in expected_identities and identity not in rows,
                    f"{workload} conversion matrix identity differs",
                )
                require(
                    isinstance(row.get("run_id"), str)
                    and row["run_id"].startswith(
                        "fnv1a64-orbitscale-matrix-cell-v2:"
                    )
                    and row.get("workload_name") == workload
                    and row.get("seed") == task.get("seed")
                    and row.get("virtual_rank_count") == task.get("ranks")
                    and row.get("converted_to_dense") is True
                    and row.get("dense_before") is False
                    and row.get("dense_after") is True
                    and row.get("controller_decision")
                    == "convert_sparse_to_dense"
                    and row.get("fallback_reason")
                    == "sparse_representation_not_smaller"
                    and row.get("fallback_epoch") == row.get("epoch_index")
                    and row.get("exactness_pass") is True
                    and row.get("support_mismatch_count") == 0,
                    f"{workload} conversion row semantics differ",
                )
                sparse_bytes = row.get("fallback_sparse_representation_bytes")
                dense_bytes = row.get("fallback_dense_representation_bytes")
                conversion_bytes = row.get("sparse_to_dense_conversion_bytes")
                require(
                    isinstance(sparse_bytes, int)
                    and sparse_bytes > EXPECTED_DENSE_FOOTPRINT_BYTES
                    and dense_bytes == EXPECTED_DENSE_FOOTPRINT_BYTES
                    and conversion_bytes == EXPECTED_CONVERSION_BYTES,
                    f"{workload} conversion footprint differs",
                )
                rows[identity] = row
                if len(rows) == len(expected_identities):
                    break
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"cannot read {workload} semantic conversion artifact: {error}"
        ) from error
    require(
        set(rows) == expected_identities,
        f"{workload} conversion rows are incomplete",
    )
    return [rows[identity] for identity in sorted(rows)]


def validate_raw_campaign(
    processed_manifest: dict[str, Any],
    raw_manifest_path: Path,
    raw_inventory_path: Path,
) -> RawFallbackEvidence:
    raw_campaign = processed_manifest.get("raw_campaign")
    require(isinstance(raw_campaign, dict), "processed raw campaign seal missing")
    require(
        raw_campaign.get("manifest_digest") == EXPECTED_RAW_DIGEST
        and raw_campaign.get("sha256") == EXPECTED_RAW_MANIFEST_SHA256,
        "processed raw manifest seal differs",
    )
    raw_inventory_seal = raw_campaign.get("raw_inventory")
    require(
        isinstance(raw_inventory_seal, dict)
        and raw_inventory_seal.get("sha256")
        == EXPECTED_RAW_INVENTORY_SHA256
        and raw_inventory_seal.get("inventory_digest")
        == EXPECTED_RAW_INVENTORY_DIGEST,
        "processed raw inventory seal differs",
    )
    require(
        sha256(raw_manifest_path) == EXPECTED_RAW_MANIFEST_SHA256,
        "raw campaign manifest SHA-256 differs",
    )
    require(
        sha256(raw_inventory_path) == EXPECTED_RAW_INVENTORY_SHA256,
        "raw inventory SHA-256 differs",
    )

    raw_manifest = load_object(raw_manifest_path, "raw campaign manifest")
    unsigned_manifest = dict(raw_manifest)
    observed_digest = unsigned_manifest.pop("manifest_digest", None)
    require(
        observed_digest == canonical_digest(unsigned_manifest)
        == EXPECTED_RAW_DIGEST,
        "raw campaign logical digest differs",
    )
    require(
        raw_manifest.get("schema_version") == 2
        and raw_manifest.get("experiment") == "orbitscale-jetson-v2"
        and raw_manifest.get("status") == "sealed"
        and raw_manifest.get("profile") == "evidence-primary"
        and raw_manifest.get("promotable_profile") is True,
        "raw campaign identity or status differs",
    )
    execution = raw_manifest.get("execution", {})
    require(
        execution.get("semantic_tasks") == 135
        and execution.get("expected_policy_cells") == 810
        and execution.get("expected_policy_rows") == 3_624_264
        and execution.get("network_time_scope") == "not_measured"
        and execution.get("traffic_scope")
        == "emulated_semantic_state_bytes_and_messages",
        "raw campaign coverage or scope differs",
    )
    calibration = raw_manifest.get("local_calibration", {})
    require(
        calibration.get("status") == "complete"
        and calibration.get("power_profile") == "MAXN"
        and calibration.get("power_profile_explicit") is True
        and len(calibration.get("cases", [])) == 24,
        "raw campaign calibration boundary differs",
    )
    raw_manifest_inventory = raw_manifest.get("raw_inventory")
    require(
        isinstance(raw_manifest_inventory, dict)
        and raw_manifest_inventory.get("sha256")
        == EXPECTED_RAW_INVENTORY_SHA256
        and raw_manifest_inventory.get("inventory_digest")
        == EXPECTED_RAW_INVENTORY_DIGEST,
        "raw manifest inventory seal differs",
    )
    inventory = load_object(raw_inventory_path, "raw inventory")
    raw_root = raw_manifest_path.resolve().parent
    inventory_records = validate_inventory_files(raw_root, inventory)

    cells = raw_manifest.get("cells")
    require(
        isinstance(cells, list) and len(cells) == 135,
        "raw semantic cell coverage differs",
    )
    task_ids: set[str] = set()
    for cell in cells:
        require(isinstance(cell, dict), "raw semantic cell is invalid")
        task = cell.get("task", {})
        evidence = cell.get("evidence", {})
        task_id = task.get("task_id")
        path = evidence.get("path")
        require(
            isinstance(task_id, str)
            and task_id not in task_ids
            and cell.get("status") == "pass"
            and cell.get("returncode") == 0
            and cell.get("timed_out") is False
            and cell.get("semantic_execution_count") == 1
            and cell.get("network_time_scope") == "not_measured"
            and isinstance(path, str)
            and inventory_records.get(path) == {
                "path": path,
                "bytes": evidence.get("bytes"),
                "sha256": evidence.get("sha256"),
            },
            "raw semantic cell receipt differs",
        )
        task_ids.add(task_id)

    footprint_bytes = {workload: Counter() for workload in ADVERSE}
    conversion_epochs = {workload: Counter() for workload in ADVERSE}
    for cell in cells:
        workload = cell.get("task", {}).get("workload")
        if workload not in ADVERSE:
            continue
        for row in read_conversion_rows(raw_root, cell):
            footprint_bytes[workload][
                row["fallback_sparse_representation_bytes"]
            ] += 1
            conversion_epochs[workload][row["epoch_index"]] += 1
    require(
        footprint_bytes == EXPECTED_FOOTPRINT_BYTES,
        "raw fallback footprint distributions differ",
    )
    expected_epochs = {
        "hadamard-prefix": Counter({18: 90}),
        "qaoa-ring": Counter({18: 90}),
        "qft-seeded": Counter({176: 72, 178: 18}),
        "random": Counter({85: 18, 123: 18, 180: 18, 231: 18, 341: 18}),
    }
    require(
        conversion_epochs == expected_epochs,
        "raw fallback conversion epochs differ",
    )
    return RawFallbackEvidence(
        footprint_bytes=footprint_bytes,
        conversion_epochs=conversion_epochs,
        dense_footprint_bytes=EXPECTED_DENSE_FOOTPRINT_BYTES,
        conversion_bytes=EXPECTED_CONVERSION_BYTES,
        artifact_count=len(inventory_records),
    )


def command(name: str, value: str) -> str:
    require(name.isalpha(), f"TeX command name is not alphabetic: {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def validate_matrix(cells: list[dict[str, Any]], label: str) -> None:
    require(len(cells) == 90, f"{label} must contain 90 replay cells")
    identities = {
        (
            cell.get("seed"),
            cell.get("virtual_ranks"),
            cell.get("topology"),
            cell.get("controller_horizon"),
        )
        for cell in cells
    }
    expected = {
        (seed, rank, topology, horizon)
        for seed in SEEDS
        for rank in RANKS
        for topology in TOPOLOGIES
        for horizon in HORIZONS
    }
    require(identities == expected, f"{label} replay matrix differs")
    require(
        all(
            cell.get("audit_complete") is True
            and cell.get("pass") is True
            and cell.get("reasons") == []
            for cell in cells
        ),
        f"{label} contains an incomplete or failing replay cell",
    )


def validate_and_load(
    summary_path: Path,
    manifest_path: Path,
    raw_manifest_path: Path,
    raw_inventory_path: Path,
) -> ValidatedEvidence:
    require(
        sha256(summary_path) == EXPECTED_SUMMARY_SHA256,
        "OrbitScale v2 processed summary SHA-256 differs",
    )
    require(
        sha256(manifest_path) == EXPECTED_MANIFEST_SHA256,
        "OrbitScale v2 processed manifest SHA-256 differs",
    )
    summary = load_object(summary_path, "OrbitScale v2 processed summary")
    manifest = load_object(manifest_path, "OrbitScale v2 processed manifest")

    require(
        summary.get("analysis") == "orbitscale-jetson-summary-v2"
        and summary.get("experiment") == "orbitscale-jetson-v2"
        and summary.get("schema_version") == 2
        and summary.get("verdict") == "PASS",
        "OrbitScale v2 summary identity or verdict differs",
    )
    require(
        manifest.get("manifest_kind") == "orbitscale-jetson-processed-v2"
        and manifest.get("schema_version") == 2
        and manifest.get("verdict") == "PASS"
        and manifest.get("manifest_digest") == EXPECTED_PROCESSED_DIGEST,
        "OrbitScale v2 processed manifest identity or verdict differs",
    )
    unsigned_manifest = dict(manifest)
    unsigned_manifest.pop("manifest_digest", None)
    require(
        canonical_digest(unsigned_manifest) == EXPECTED_PROCESSED_DIGEST,
        "OrbitScale v2 processed manifest logical digest differs",
    )
    artifacts = {
        item.get("path"): item
        for item in manifest.get("artifacts", [])
        if isinstance(item, dict)
    }
    require(
        artifacts.get("summary.json", {}).get("sha256")
        == EXPECTED_SUMMARY_ARTIFACT_SHA256,
        "processed manifest does not bind the canonical summary",
    )
    require(
        summary.get("manifest_digest") == EXPECTED_RAW_DIGEST
        and manifest.get("raw_campaign", {}).get("manifest_digest")
        == EXPECTED_RAW_DIGEST,
        "processed evidence does not bind the expected raw campaign",
    )
    require(
        summary.get("predecessor_evidence", {}).get(
            "included_in_v2_aggregates"
        )
        is False
        and manifest.get("predecessor_evidence", {}).get(
            "included_in_v2_aggregates"
        )
        is False,
        "historical v1 evidence was unexpectedly included",
    )

    coverage = summary.get("coverage", {})
    require(
        coverage.get("semantic_tasks") == 135
        and coverage.get("replay_cells") == 810
        and coverage.get("policy_rows") == 3_624_264
        and coverage.get("workloads") == 9
        and len(coverage.get("policies", [])) == 6,
        "OrbitScale v2 campaign coverage differs",
    )
    correctness = summary.get("correctness", {})
    require(
        correctness.get("pass") is True
        and correctness.get("rows") == coverage["policy_rows"]
        and correctness.get("exactness_failures") == 0
        and correctness.get("support_mismatch_total") == 0
        and correctness.get("zero_counter_failures") == 0
        and len(correctness.get("zero_counter_totals", {})) == 26
        and set(correctness.get("zero_counter_totals", {}).values()) == {0},
        "OrbitScale v2 correctness gate differs",
    )

    families = summary.get("family_summaries")
    require(
        isinstance(families, list) and len(families) == 9,
        "OrbitScale v2 family summaries differ",
    )
    family_index = {row.get("workload"): row for row in families}
    require(len(family_index) == 9, "workload family is missing or duplicated")
    for workload in SUSTAINED:
        row = family_index.get(workload, {})
        require(
            row.get("role") == "sustained_sparse"
            and row.get("cell_count") == 90
            and row.get("certified_policy_state_traffic_bytes") == 0,
            f"{workload} sustained-family evidence differs",
        )
        ratios = row.get("paired_cell_ratio_statistics", {})
        replica = ratios.get("ratio_to_full_replica", {})
        dense = ratios.get("ratio_to_dense_static", {})
        require(
            replica.get("defined_cell_count") == 90
            and replica.get("undefined_cell_count") == 0
            and replica.get("median") == 0
            and dense.get("total_cell_count") == 90
            and dense.get("median") == 0,
            f"{workload} traffic-ratio evidence differs",
        )
    for workload in (
        "affine-reversible",
        "monomial-local-mixing-hybrid",
    ):
        dense = family_index[workload]["paired_cell_ratio_statistics"][
            "ratio_to_dense_static"
        ]
        require(
            dense.get("defined_cell_count") == 90
            and dense.get("undefined_cell_count") == 0
            and dense.get("status") == "defined",
            f"{workload} dense denominator coverage differs",
        )
    require(
        family_index["affine-reversible"]["traffic_gate_pass"] is True
        and family_index["monomial-local-mixing-hybrid"][
            "traffic_gate_pass"
        ]
        is True
        and family_index["phase-heavy"]["traffic_gate_pass"] is False,
        "sustained-family traffic decisions differ",
    )
    phase_dense = family_index["phase-heavy"][
        "paired_cell_ratio_statistics"
    ]["ratio_to_dense_static"]
    require(
        phase_dense.get("defined_cell_count") == 24
        and phase_dense.get("undefined_cell_count") == 66
        and phase_dense.get("status") == "partially_defined",
        "phase-heavy denominator coverage differs",
    )

    fallback = summary.get("fallback_audit")
    require(
        isinstance(fallback, dict) and set(fallback) == ADVERSE,
        "fallback audit family set differs",
    )
    expected_epoch_counts = {
        "hadamard-prefix": Counter({18: 90}),
        "qaoa-ring": Counter({18: 90}),
        "qft-seeded": Counter({176: 72, 178: 18}),
        "random": Counter({85: 18, 123: 18, 180: 18, 231: 18, 341: 18}),
    }
    for workload in sorted(ADVERSE):
        audit = fallback[workload]
        require(
            audit.get("audit_complete") is True
            and audit.get("pass") is True
            and audit.get("passing_cells") == 90,
            f"{workload} fallback audit differs",
        )
        cells = audit.get("cells")
        require(isinstance(cells, list), f"{workload} fallback cells missing")
        validate_matrix(cells, f"{workload} fallback")
        observed = Counter(cell.get("conversion_epoch") for cell in cells)
        require(
            observed == expected_epoch_counts[workload],
            f"{workload} fallback epochs differ",
        )

    false_positive = summary.get("fallback_false_positive_audit")
    require(
        isinstance(false_positive, dict)
        and set(false_positive) == set(SUSTAINED),
        "fallback false-positive family set differs",
    )
    for workload, audit in false_positive.items():
        require(
            audit.get("audit_complete") is True
            and audit.get("pass") is True
            and audit.get("passing_cells") == 90,
            f"{workload} false-positive audit differs",
        )
        cells = audit.get("cells")
        require(
            isinstance(cells, list),
            f"{workload} false-positive cells missing",
        )
        validate_matrix(cells, f"{workload} false-positive")
        require(
            all(cell.get("conversion_count") == 0 for cell in cells),
            f"{workload} has an unexpected fallback conversion",
        )

    decision = summary.get("decision", {})
    require(
        decision.get("verdict") == "PASS"
        and decision.get("gate_failures") == []
        and decision.get("maximum_traffic_ratio") == 0.5
        and decision.get("minimum_passing_sustained_sparse_families") == 2
        and decision.get("passing_sustained_sparse_family_count") == 2
        and decision.get("passing_sustained_sparse_families")
        == ["affine-reversible", "monomial-local-mixing-hybrid"],
        "OrbitScale v2 promotion decision differs",
    )
    calibration = summary.get("local_cost_evidence", {})
    require(
        calibration.get("status") == "complete"
        and calibration.get("gate_pass") is True
        and calibration.get("expected_case_count") == 24
        and calibration.get("executed_case_count") == 24
        and calibration.get("passing_cases") == 24
        and calibration.get("failed_cases") == 0
        and calibration.get("power_profile") == "MAXN"
        and calibration.get("power_profile_explicit") is True
        and calibration.get("network_time_scope") == "not_measured",
        "OrbitScale v2 local calibration differs",
    )
    require(
        summary.get("traffic_accounting", {}).get("network_time_scope")
        == "not_measured"
        and manifest.get("network_time_scope") == "not_measured",
        "OrbitScale v2 network-timing boundary differs",
    )
    full_replica = summary.get("policy_definitions", {}).get(
        "full_replica_sparse", {}
    )
    require(
        full_replica.get("evidence_scope")
        == "canonical_executor_traffic_upper_bound"
        and full_replica.get("independent_replica_execution")
        == "not_implemented",
        "full-replica comparator boundary differs",
    )
    raw_fallback = validate_raw_campaign(
        manifest, raw_manifest_path, raw_inventory_path
    )
    return ValidatedEvidence(summary=summary, raw_fallback=raw_fallback)


def render(evidence: ValidatedEvidence) -> str:
    summary = evidence.summary
    raw_fallback = evidence.raw_fallback
    coverage = summary["coverage"]
    correctness = summary["correctness"]
    decision = summary["decision"]
    calibration = summary["local_cost_evidence"]
    family_index = {
        row["workload"]: row for row in summary["family_summaries"]
    }
    fallback = summary["fallback_audit"]
    phase_dense = family_index["phase-heavy"][
        "paired_cell_ratio_statistics"
    ]["ratio_to_dense_static"]

    random_cells = fallback["random"]["cells"]
    random_seed_epochs: dict[int, int] = {}
    for seed in sorted(SEEDS):
        epochs = {
            cell["conversion_epoch"]
            for cell in random_cells
            if cell["seed"] == seed
        }
        require(len(epochs) == 1, f"random seed {seed} epoch is ambiguous")
        random_seed_epochs[seed] = epochs.pop()
    qft_epochs = Counter(
        cell["conversion_epoch"] for cell in fallback["qft-seeded"]["cells"]
    )
    workload_order = [
        "hadamard-prefix",
        "qaoa-ring",
        "qft-seeded",
        "random",
    ]
    footprint_coordinates = " ".join(
        f"({index},{sparse_bytes / raw_fallback.dense_footprint_bytes:.8f})"
        for index, workload in enumerate(workload_order, start=1)
        for sparse_bytes in sorted(raw_fallback.footprint_bytes[workload])
    )
    all_footprint_bytes = [
        sparse_bytes
        for workload in workload_order
        for sparse_bytes in raw_fallback.footprint_bytes[workload]
    ]
    hadamard_footprints = raw_fallback.footprint_bytes["hadamard-prefix"]
    hadamard_low, hadamard_high = sorted(hadamard_footprints)
    false_positive = summary["fallback_false_positive_audit"]

    def reduction_percent(workload: str) -> str:
        dense = family_index[workload]["paired_cell_ratio_statistics"][
            "ratio_to_dense_static"
        ]
        return f"{100 * (1 - dense['median']):.0f}"

    lines = [
        "% Generated by scripts/generate_orbitscale_paper_tex.py.",
        "% Canonical OrbitScale v2 Jetson entry-gate evidence; do not edit.",
        command("OrbitScaleSummaryHash", EXPECTED_SUMMARY_SHA256),
        command("OrbitScaleManifestHash", EXPECTED_MANIFEST_SHA256),
        command(
            "OrbitScaleProcessedDigest",
            EXPECTED_PROCESSED_DIGEST.removeprefix("sha256:"),
        ),
        command(
            "OrbitScaleRawDigest",
            EXPECTED_RAW_DIGEST.removeprefix("sha256:"),
        ),
        command(
            "OrbitScaleRawManifestHash", EXPECTED_RAW_MANIFEST_SHA256
        ),
        command(
            "OrbitScaleRawInventoryHash", EXPECTED_RAW_INVENTORY_SHA256
        ),
        command(
            "OrbitScaleRawInventoryDigest",
            EXPECTED_RAW_INVENTORY_DIGEST.removeprefix("sha256:"),
        ),
        command(
            "OrbitScaleRawArtifactCount", str(raw_fallback.artifact_count)
        ),
        command("OrbitScaleSemanticTasks", str(coverage["semantic_tasks"])),
        command("OrbitScaleReplayCells", str(coverage["replay_cells"])),
        command("OrbitScalePolicyRows", f"{coverage['policy_rows']:,}"),
        command("OrbitScalePolicyCount", str(len(coverage["policies"]))),
        command("OrbitScaleWorkloadCount", str(coverage["workloads"])),
        command(
            "OrbitScaleExactnessFailures",
            str(correctness["exactness_failures"]),
        ),
        command(
            "OrbitScaleSupportMismatches",
            str(correctness["support_mismatch_total"]),
        ),
        command(
            "OrbitScaleZeroCounterFailures",
            str(correctness["zero_counter_failures"]),
        ),
        command(
            "OrbitScaleAuditedCounterCount",
            str(len(correctness["zero_counter_totals"])),
        ),
        command(
            "OrbitScaleRequiredSustained",
            str(decision["minimum_passing_sustained_sparse_families"]),
        ),
        command(
            "OrbitScalePassingSustained",
            str(decision["passing_sustained_sparse_family_count"]),
        ),
        command(
            "OrbitScaleTrafficThresholdPercent",
            f"{100 * decision['maximum_traffic_ratio']:.0f}",
        ),
        command(
            "OrbitScaleAffineReductionPercent",
            reduction_percent("affine-reversible"),
        ),
        command(
            "OrbitScaleHybridReductionPercent",
            reduction_percent("monomial-local-mixing-hybrid"),
        ),
        command(
            "OrbitScalePhaseReductionPercent",
            reduction_percent("phase-heavy"),
        ),
        command(
            "OrbitScaleAffineDenseDefined",
            str(
                family_index["affine-reversible"][
                    "paired_cell_ratio_statistics"
                ]["ratio_to_dense_static"]["defined_cell_count"]
            ),
        ),
        command(
            "OrbitScaleHybridDenseDefined",
            str(
                family_index["monomial-local-mixing-hybrid"][
                    "paired_cell_ratio_statistics"
                ]["ratio_to_dense_static"]["defined_cell_count"]
            ),
        ),
        command(
            "OrbitScalePhaseDenseDefined",
            str(phase_dense["defined_cell_count"]),
        ),
        command(
            "OrbitScalePhaseDenseUndefined",
            str(phase_dense["undefined_cell_count"]),
        ),
        command(
            "OrbitScaleTrafficCellCount",
            str(family_index["affine-reversible"]["cell_count"]),
        ),
        command(
            "OrbitScaleFallbackCells",
            str(sum(len(audit["cells"]) for audit in fallback.values())),
        ),
        command("OrbitScaleFallbackFamilies", str(len(ADVERSE))),
        command(
            "OrbitScaleFalsePositiveCells",
            str(sum(len(audit["cells"]) for audit in false_positive.values())),
        ),
        command(
            "OrbitScaleFalsePositiveConversions",
            str(
                sum(
                    cell["conversion_count"]
                    for audit in false_positive.values()
                    for cell in audit["cells"]
                )
            ),
        ),
        command(
            "OrbitScaleHadamardEpoch",
            str(min(raw_fallback.conversion_epochs["hadamard-prefix"])),
        ),
        command(
            "OrbitScaleQaoaEpoch",
            str(min(raw_fallback.conversion_epochs["qaoa-ring"])),
        ),
        command("OrbitScaleQftEpochLow", str(min(qft_epochs))),
        command("OrbitScaleQftEpochHigh", str(max(qft_epochs))),
        command(
            "OrbitScaleFallbackEpochCoordinates",
            " ".join(
                [
                    "(1,18)",
                    "(2,18)",
                    "(3,176)",
                    "(3,176)",
                    "(3,176)",
                    "(3,176)",
                    "(3,178)",
                    *[
                        f"(4,{random_seed_epochs[seed]})"
                        for seed in sorted(SEEDS)
                    ],
                ]
            ),
        ),
        command(
            "OrbitScaleFallbackFootprintCoordinates",
            footprint_coordinates,
        ),
        command(
            "OrbitScaleHadamardFootprintLowCells",
            str(hadamard_footprints[hadamard_low]),
        ),
        command(
            "OrbitScaleHadamardFootprintHighCells",
            str(hadamard_footprints[hadamard_high]),
        ),
        command(
            "OrbitScaleDenseFootprintMiB",
            f"{raw_fallback.dense_footprint_bytes / (1 << 20):.3f}",
        ),
        command(
            "OrbitScaleConversionMiB",
            f"{raw_fallback.conversion_bytes / (1 << 20):.3f}",
        ),
        command(
            "OrbitScaleFootprintRatioLow",
            f"{min(all_footprint_bytes) / raw_fallback.dense_footprint_bytes:.8f}",
        ),
        command(
            "OrbitScaleFootprintRatioHigh",
            f"{max(all_footprint_bytes) / raw_fallback.dense_footprint_bytes:.8f}",
        ),
        command(
            "OrbitScaleCalibrationCases",
            str(calibration["expected_case_count"]),
        ),
        command(
            "OrbitScaleCalibrationPassing",
            str(calibration["passing_cases"]),
        ),
        command("OrbitScalePowerProfile", calibration["power_profile"]),
        command("OrbitScaleNetworkScope", "not measured"),
        command("OrbitScaleVerdict", summary["verdict"]),
    ]
    return "\n".join(lines) + "\n"


def write_atomic(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    evidence = validate_and_load(
        arguments.summary,
        arguments.manifest,
        arguments.raw_manifest,
        arguments.raw_inventory,
    )
    write_atomic(arguments.output, render(evidence))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
