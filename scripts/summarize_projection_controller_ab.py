#!/usr/bin/env python3
"""Compare the three retained-mass projection-controller campaigns.

This tool deliberately requires repeat-level raw evidence.  The regular
fidelity-frontier summary contains distributions, not observations, so ratios
between controller modes cannot be paired from processed summaries alone.
Processed summaries may be supplied in addition to raw directories; when
present, they are hash-bound to the raw manifest and checked against metrics
recomputed here.

Every mode comparison joins the same pair ID, workload, fidelity tier,
repetition, instance seed, thermal block, effective circuit seed, and block
geometry.  Negative time and memory results remain in the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


CONTROLLER_MODES = (
    "legacy_fixed_retain",
    "fixed_scoped",
    "mass_epoch_scoped",
)
DENSE_VARIANT = "vendor_dense"
DENSE_BACKEND = "dense_cuquantum"
EXACT_SPARSE_BACKEND = "block_sparse_cuda"
BUDGETED_BACKEND = "block_sparse_budgeted_cuda"
EXACT_BACKENDS = frozenset({DENSE_BACKEND, EXACT_SPARSE_BACKEND})

ATTEMPT_COMMIT_COUNTERS = (
    "projection_points",
    "mass_measurements",
    "approximation_commits",
    "approximately_deleted_blocks",
    "exact_commits",
    "exact_contract_commits",
    "interval_exact_commits",
    "no_prune_exact_commits",
    "pruning_bypassed_gates",
)
CONTROLLER_COUNTERS = (
    "mass_epoch_opportunities",
    "mass_epoch_schedule_ood_fallbacks",
    "roi_preflight_vetoes",
    "roi_evaluations",
    "roi_admissions",
    "roi_vetoes",
    "roi_predicted_avoided_block_gate_uses",
    "roi_proposed_approximately_deleted_blocks",
    "logical_publication_spare_bytes_retired",
    "projection_workspace_retirements",
    "projection_workspace_peak_bytes",
)
WITNESS_AND_DATA_COUNTERS = (
    "support_only_scans",
    "structural_zero_witnessed_decisions",
    "structural_false_zero_vetoes",
    "structural_zero_witness_payload_bytes_read",
    "pruning_payload_bytes_read",
    "pruning_payload_bytes_written",
    "device_compactions",
    "device_radix_sorts",
    "device_renormalizations",
)
ALL_COUNTERS = (
    ATTEMPT_COMMIT_COUNTERS
    + CONTROLLER_COUNTERS
    + WITNESS_AND_DATA_COUNTERS
)

TIMED_IDENTITY_FIELDS = (
    "pair_id",
    "workload",
    "variant",
    "repetition",
    "instance_seed",
    "thermal_block",
    "effective_seed",
    "block_bits",
)
RECORD_STATIC_FIELDS = (
    "benchmark",
    "precision",
    "qubits",
    "block_bits",
    "seed",
    "wire_layout",
    "gate_schedule",
    "numerical_contract",
    "accuracy_contract_id",
    "accuracy_contract_target_squared_fidelity",
    "circuit_semantic_digest",
    "execution_circuit_semantic_digest",
    "scheduled_logical_circuit_digest",
    "gates_applied",
    "certified_support_fast_path",
    "deferred_monomial_epoch",
    "affine_phase_compiler",
    "block_phase_frame",
    "active_id_orbit_planner",
    "sorted_inverse_publication_fast_path",
    "internal_all_active_direct_commit",
    "external_all_active_direct_commit",
    "gate_scratch_reuse",
)
POLICY_MODE_FIELDS = frozenset(
    {
        "budgeted_projection_mode",
        "minimum_avoided_block_gate_uses",
        "projection_opportunities",
    }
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


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_json(path: Path, label: str) -> dict[str, Any]:
    require(path.is_file(), f"{label} is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is unreadable: {path}: {error}") from error
    require(isinstance(value, dict), f"{label} is not a JSON object")
    return value


def finite(
    value: Any,
    label: str,
    *,
    minimum: float | None = 0.0,
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and (minimum is None or float(value) >= minimum),
        f"{label} is invalid",
    )
    return float(value)


def integer(value: Any, label: str, *, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label} is invalid",
    )
    return int(value)


def percentile(values: Sequence[float], fraction: float) -> float:
    require(values, "percentile input is empty")
    require(0.0 <= fraction <= 1.0, "percentile fraction is invalid")
    ordered = sorted(float(value) for value in values)
    require(
        all(math.isfinite(value) for value in ordered),
        "percentile input is non-finite",
    )
    position = (len(ordered) - 1) * fraction
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def geometric_mean(values: Iterable[float]) -> float:
    checked = [float(value) for value in values]
    require(
        checked
        and all(math.isfinite(value) and value > 0.0 for value in checked),
        "geometric mean needs positive finite values",
    )
    return math.exp(
        math.fsum(math.log(value) for value in checked) / len(checked)
    )


def distribution(values: Iterable[float]) -> dict[str, float | int]:
    checked = [float(value) for value in values]
    require(checked, "distribution input is empty")
    require(
        all(math.isfinite(value) for value in checked),
        "distribution input is non-finite",
    )
    return {
        "samples": len(checked),
        "minimum": min(checked),
        "mean": math.fsum(checked) / len(checked),
        "geometric_mean": geometric_mean(checked)
        if all(value > 0.0 for value in checked)
        else None,
        "p50": percentile(checked, 0.50),
        "p99": percentile(checked, 0.99),
        "p99_9": percentile(checked, 0.999),
        "maximum": max(checked),
    }


def _close(left: Any, right: Any, label: str) -> None:
    lhs = finite(left, f"{label} left", minimum=None)
    rhs = finite(right, f"{label} right", minimum=None)
    require(
        math.isclose(lhs, rhs, rel_tol=1.0e-12, abs_tol=1.0e-12),
        f"{label} differs: {lhs} != {rhs}",
    )


def verify_raw_hash_manifest(raw_dir: Path) -> dict[str, Any]:
    envelope = load_json(
        raw_dir / "raw-hash-manifest.json", "raw hash manifest"
    )
    require(
        envelope.get("schema_version") == 1
        and envelope.get("algorithm") == "sha256",
        "raw hash manifest schema differs",
    )
    entries = envelope.get("files")
    require(isinstance(entries, list), "raw hash manifest files are missing")
    expected = {
        path.relative_to(raw_dir).as_posix()
        for path in raw_dir.rglob("*")
        if path.is_file()
        and path.name != "raw-hash-manifest.json"
        and not path.name.endswith(".tmp")
    }
    observed: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        require(isinstance(entry, dict), "raw hash entry is invalid")
        relative = entry.get("path")
        require(
            isinstance(relative, str)
            and relative
            and not Path(relative).is_absolute()
            and ".." not in Path(relative).parts
            and relative not in observed,
            "raw hash path is unsafe or duplicated",
        )
        target = raw_dir / relative
        require(
            target.is_file() and not target.is_symlink(),
            f"raw file is missing or symbolic: {relative}",
        )
        size = entry.get("bytes")
        digest = entry.get("sha256")
        require(
            isinstance(size, int)
            and not isinstance(size, bool)
            and size >= 0
            and size == target.stat().st_size
            and isinstance(digest, str)
            and digest == sha256(target),
            f"raw hash mismatch: {relative}",
        )
        observed.add(relative)
        normalized.append(
            {"path": relative, "bytes": size, "sha256": digest}
        )
    require(observed == expected, "raw hash manifest file set differs")
    require(
        envelope.get("aggregate_sha256")
        == hashlib.sha256(canonical_bytes(normalized)).hexdigest(),
        "raw hash aggregate differs",
    )
    return envelope


@dataclass(frozen=True)
class Variant:
    identifier: str
    backend: str
    accuracy_contract: str
    target_squared_fidelity: float


@dataclass
class Campaign:
    label: str
    mode: str
    threshold: int
    raw_dir: Path
    raw_hash_aggregate: str
    manifest: dict[str, Any]
    effective_config: dict[str, Any]
    provenance: dict[str, Any]
    build_identity: dict[str, Any]
    timed: list[dict[str, Any]]
    correctness: list[dict[str, Any]]
    timed_by_key: dict[tuple[Any, ...], dict[str, Any]]
    pairs: dict[str, dict[str, dict[str, Any]]]
    correctness_by_key: dict[tuple[Any, ...], dict[str, Any]]
    failures: list[dict[str, Any]]
    processed_path: Path | None = None
    processed_sha256: str | None = None
    processed: dict[str, Any] | None = None


def load_source_config(
    path: Path,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
    dict[str, Variant],
]:
    config = load_json(path, "fidelity-frontier source config")
    require(
        config.get("schema_version") == 1
        and config.get("experiment") == "jetson-fidelity-frontier",
        "source config schema or experiment differs",
    )
    raw_workloads = config.get("workloads")
    raw_variants = config.get("variants")
    require(
        isinstance(raw_workloads, list)
        and raw_workloads
        and isinstance(raw_variants, list)
        and raw_variants,
        "source config workloads or variants are missing",
    )
    workloads: dict[str, dict[str, Any]] = {}
    for workload in raw_workloads:
        require(isinstance(workload, dict), "workload config is invalid")
        identifier = workload.get("id")
        regime = workload.get("sparsity_regime")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in workloads
            and isinstance(regime, str)
            and regime,
            "workload identity or sparsity regime is invalid",
        )
        workloads[identifier] = workload
    variants: dict[str, Variant] = {}
    for raw_variant in raw_variants:
        require(isinstance(raw_variant, dict), "variant config is invalid")
        identifier = raw_variant.get("id")
        backend = raw_variant.get("backend")
        contract = raw_variant.get("accuracy_contract")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in variants
            and isinstance(backend, str)
            and backend
            and isinstance(contract, str)
            and contract,
            "variant identity or contract is invalid",
        )
        variants[identifier] = Variant(
            identifier=identifier,
            backend=backend,
            accuracy_contract=contract,
            target_squared_fidelity=finite(
                raw_variant.get("target_squared_fidelity"),
                f"{identifier} target squared fidelity",
            ),
        )
    require(
        DENSE_VARIANT in variants
        and variants[DENSE_VARIANT].backend == DENSE_BACKEND,
        "vendor_dense cuQuantum denominator is missing",
    )
    require(
        any(value.backend == BUDGETED_BACKEND for value in variants.values()),
        "budgeted fidelity tiers are missing",
    )
    return config, workloads, variants


def _validate_mode_threshold(mode: str, threshold: Any) -> int:
    require(
        mode in CONTROLLER_MODES,
        f"unexpected projection-controller mode: {mode}",
    )
    checked = integer(
        threshold, f"{mode} minimum avoided block-gate uses"
    )
    require(
        mode == "mass_epoch_scoped" or checked == 0,
        f"{mode} must bind minimum_avoided_block_gate_uses to zero",
    )
    return checked


def _timed_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(item.get(field) for field in TIMED_IDENTITY_FIELDS)


def _correctness_key(item: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        item.get("workload"),
        item.get("variant"),
        item.get("instance_seed"),
        item.get("effective_seed"),
        item.get("block_bits"),
    )


def _record(item: Mapping[str, Any], label: str) -> dict[str, Any]:
    record = item.get("record")
    metrics = item.get("metrics")
    require(isinstance(record, dict), f"{label}: run record is missing")
    require(isinstance(metrics, dict), f"{label}: metrics are missing")
    require(record.get("status") == "PASS", f"{label}: run did not pass")
    require(
        integer(
            record.get("structural_false_zero_events"),
            f"{label}: structural false-zero events",
        )
        == 0,
        f"{label}: structural false-zero event observed",
    )
    return record


def _normalized_policy_config(
    item: Mapping[str, Any],
    *,
    mode: str,
    threshold: int,
    label: str,
) -> tuple[dict[str, Any], str]:
    record = _record(item, label)
    policy = record.get("approximation_policy_config")
    require(isinstance(policy, dict), f"{label}: policy config is missing")
    require(
        record.get("approximation_policy_name") == "retained-mass",
        f"{label}: approximation policy differs",
    )
    require(
        policy.get("budgeted_projection_mode") == mode,
        f"{label}: projection mode is not bound into the run record",
    )
    require(
        policy.get("minimum_avoided_block_gate_uses") == threshold,
        f"{label}: ROI threshold is not bound into the run record",
    )
    opportunities = policy.get("projection_opportunities")
    require(
        isinstance(opportunities, list),
        f"{label}: projection opportunities are not a list",
    )
    require(
        mode == "mass_epoch_scoped" or not opportunities,
        f"{label}: fixed controller fabricated mass-epoch opportunities",
    )
    digest = record.get("approximation_policy_digest")
    require(
        isinstance(digest, str) and digest,
        f"{label}: approximation policy digest is missing",
    )
    normalized = {
        key: value
        for key, value in policy.items()
        if key not in POLICY_MODE_FIELDS
    }
    return normalized, digest


def _validate_counters(
    item: Mapping[str, Any], *, mode: str, label: str
) -> dict[str, int]:
    record = _record(item, label)
    counters = record.get("cuda_budgeted_pruning_counters")
    require(isinstance(counters, dict), f"{label}: CUDA counters are missing")
    checked = {
        name: integer(counters.get(name), f"{label}: {name}")
        for name in ALL_COUNTERS
    }
    metrics = item["metrics"]
    require(
        checked["approximately_deleted_blocks"]
        == integer(
            metrics.get("approximately_deleted_blocks"),
            f"{label}: metric approximately deleted blocks",
        ),
        f"{label}: deletion metric and counter differ",
    )
    if mode == "legacy_fixed_retain":
        for name in (
            "mass_epoch_opportunities",
            "mass_epoch_schedule_ood_fallbacks",
            "roi_preflight_vetoes",
            "roi_evaluations",
            "roi_admissions",
            "roi_vetoes",
            "roi_predicted_avoided_block_gate_uses",
            "roi_proposed_approximately_deleted_blocks",
            "logical_publication_spare_bytes_retired",
            "projection_workspace_retirements",
        ):
            require(
                checked[name] == 0,
                f"{label}: legacy controller emitted {name}",
            )
    elif mode == "fixed_scoped":
        for name in (
            "mass_epoch_opportunities",
            "mass_epoch_schedule_ood_fallbacks",
            "roi_preflight_vetoes",
            "roi_evaluations",
            "roi_admissions",
            "roi_vetoes",
            "roi_predicted_avoided_block_gate_uses",
            "roi_proposed_approximately_deleted_blocks",
        ):
            require(
                checked[name] == 0,
                f"{label}: fixed-scoped controller emitted {name}",
            )
    return checked


def _validate_accuracy(
    item: Mapping[str, Any],
    variant: Variant,
    *,
    label: str,
) -> None:
    record = _record(item, label)
    metrics = item["metrics"]
    achieved = finite(
        metrics.get("achieved_squared_fidelity"),
        f"{label}: achieved squared fidelity",
    )
    require(
        achieved + 1.0e-12 >= variant.target_squared_fidelity,
        f"{label}: fidelity contract was violated",
    )
    require(
        record.get("accuracy_validated") is True,
        f"{label}: accuracy replay was not validated",
    )
    if variant.backend in EXACT_BACKENDS:
        require(
            variant.accuracy_contract == "exact"
            and math.isclose(achieved, 1.0, rel_tol=0.0, abs_tol=1.0e-12),
            f"{label}: exact backend did not achieve unit fidelity",
        )
        relative_l2 = finite(
            metrics.get("relative_l2"), f"{label}: relative L2"
        )
        norm_drift = finite(
            metrics.get("norm_drift"), f"{label}: norm drift"
        )
        relative_tolerance = finite(
            record.get("relative_l2_tolerance"),
            f"{label}: relative L2 tolerance",
        )
        norm_tolerance = finite(
            record.get("norm_drift_tolerance"),
            f"{label}: norm tolerance",
        )
        require(
            relative_l2 <= relative_tolerance + 1.0e-18
            and norm_drift <= norm_tolerance + 1.0e-18,
            f"{label}: exact numerical tolerance was violated",
        )
        final_digest = metrics.get("final_state_semantic_digest")
        require(
            isinstance(final_digest, str) and final_digest,
            f"{label}: exact final-state semantic digest is missing",
        )


def _load_failures(raw_dir: Path) -> list[dict[str, Any]]:
    path = raw_dir / "failure-checkpoint.json"
    if not path.is_file():
        return []
    envelope = load_json(path, "failure checkpoint")
    records = envelope.get("records")
    require(isinstance(records, list), "failure checkpoint records differ")
    require(
        all(isinstance(record, dict) for record in records),
        "failure checkpoint entry is invalid",
    )
    return records


def _campaign_build_identity(
    items: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    fields = (
        "git_sha",
        "build_flags",
        "compiled_cuda_architectures",
        "cuda_runtime_version",
        "cuquantum_version",
    )
    require(items, f"{label}: build-identity records are empty")
    identity: dict[str, Any] = {}
    for field in fields:
        values = {
            item["record"].get(field)
            for item in items
            if isinstance(item.get("record"), dict)
        }
        require(
            len(values) == 1 and next(iter(values)) is not None,
            f"{label}: campaign changed build field {field}",
        )
        identity[field] = next(iter(values))
    runner_digest = provenance.get("runner_sha256")
    require(
        isinstance(runner_digest, str)
        and len(runner_digest) == 64
        and all(character in "0123456789abcdef" for character in runner_digest),
        f"{label}: runner SHA-256 is invalid",
    )
    identity["runner_sha256"] = runner_digest
    identity["identity_sha256"] = hashlib.sha256(
        canonical_bytes(identity)
    ).hexdigest()
    return identity


def load_campaign(
    *,
    campaign_label: str,
    expected_mode: str,
    raw_dir: Path,
    processed_path: Path | None,
    config_path: Path,
    workloads: Mapping[str, dict[str, Any]],
    variants: Mapping[str, Variant],
) -> Campaign:
    raw_dir = raw_dir.resolve()
    require(raw_dir.is_dir(), f"{campaign_label}: raw directory is missing")
    raw_hash = verify_raw_hash_manifest(raw_dir)
    effective = load_json(raw_dir / "effective-config.json", "effective config")
    manifest = load_json(raw_dir / "manifest.json", "campaign manifest")
    provenance = load_json(raw_dir / "provenance.json", "campaign provenance")
    source_hash = sha256(config_path)
    require(
        effective.get("schema_version") == 1
        and effective.get("source_config_sha256") == source_hash,
        f"{campaign_label}: effective config source hash differs",
    )
    mode = effective.get("budgeted_projection_mode")
    require(
        mode == expected_mode,
        f"{campaign_label}: effective mode says {mode}, expected {expected_mode}",
    )
    threshold = _validate_mode_threshold(
        expected_mode, effective.get("minimum_avoided_block_gate_uses")
    )
    require(
        manifest.get("schema_version") == 1
        and manifest.get("experiment") == "jetson-fidelity-frontier"
        and manifest.get("status") == "complete"
        and manifest.get("source_config_sha256") == source_hash
        and manifest.get("budgeted_projection_mode") == expected_mode
        and manifest.get("minimum_avoided_block_gate_uses") == threshold,
        f"{campaign_label}: manifest campaign binding differs",
    )
    require(
        provenance.get("schema_version") == 1
        and provenance.get("experiment") == "jetson-fidelity-frontier"
        and provenance.get("source_config_sha256") == source_hash,
        f"{campaign_label}: provenance source binding differs",
    )
    require(
        manifest.get("effective_config_sha256")
        == sha256(raw_dir / "effective-config.json"),
        f"{campaign_label}: effective config hash differs",
    )
    records = load_json(raw_dir / "records.json", "combined records")
    timed = records.get("timed")
    correctness = records.get("correctness_replay")
    require(
        records.get("schema_version") == 1
        and isinstance(timed, list)
        and timed
        and isinstance(correctness, list)
        and correctness,
        f"{campaign_label}: repeat-level records are missing",
    )

    timed_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for index, item in enumerate(timed):
        label = f"{campaign_label}: timed[{index}]"
        require(isinstance(item, dict), f"{label}: item is invalid")
        require(
            item.get("phase") == "measured"
            and item.get("role") == "timed",
            f"{label}: non-measured record entered timed evidence",
        )
        workload = item.get("workload")
        variant_id = item.get("variant")
        require(
            workload in workloads and variant_id in variants,
            f"{label}: workload or variant is unknown",
        )
        variant = variants[str(variant_id)]
        record = _record(item, label)
        require(
            record.get("backend") == variant.backend,
            f"{label}: backend differs from source config",
        )
        key = _timed_key(item)
        require(
            all(value is not None for value in key)
            and key not in timed_by_key,
            f"{label}: timed identity is missing or duplicated",
        )
        timed_by_key[key] = item
        pair_id = str(item["pair_id"])
        require(
            str(variant_id) not in pairs[pair_id],
            f"{label}: pair variant is duplicated",
        )
        pairs[pair_id][str(variant_id)] = item
        if variant.backend == BUDGETED_BACKEND:
            _normalized_policy_config(
                item,
                mode=expected_mode,
                threshold=threshold,
                label=label,
            )
            _validate_counters(item, mode=expected_mode, label=label)
        else:
            require(
                record.get("approximation_policy_config") is None,
                f"{label}: exact backend fabricated approximation policy",
            )
    expected_variants = set(variants)
    for pair_id, members in pairs.items():
        require(
            set(members) == expected_variants,
            f"{campaign_label}: pair {pair_id} omits a variant",
        )
        dense = members[DENSE_VARIANT]
        for item in members.values():
            for field in (
                "workload",
                "repetition",
                "instance_seed",
                "thermal_block",
                "effective_seed",
                "block_bits",
            ):
                require(
                    item.get(field) == dense.get(field),
                    f"{campaign_label}: pair {pair_id} differs in {field}",
                )
            require(
                item["record"].get("circuit_semantic_digest")
                == dense["record"].get("circuit_semantic_digest"),
                f"{campaign_label}: pair {pair_id} changed circuit semantics",
            )

    correctness_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    correctness_by_cell: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(correctness):
        label = f"{campaign_label}: correctness[{index}]"
        require(isinstance(item, dict), f"{label}: item is invalid")
        require(
            item.get("role") == "correctness_replay",
            f"{label}: role differs",
        )
        workload = item.get("workload")
        variant_id = item.get("variant")
        require(
            workload in workloads and variant_id in variants,
            f"{label}: workload or variant is unknown",
        )
        variant = variants[str(variant_id)]
        record = _record(item, label)
        require(
            record.get("backend") == variant.backend,
            f"{label}: backend differs from source config",
        )
        key = _correctness_key(item)
        require(
            all(value is not None for value in key)
            and key not in correctness_by_key,
            f"{label}: correctness identity is missing or duplicated",
        )
        correctness_by_key[key] = item
        cell_id = item.get("accuracy_cell_id")
        require(
            isinstance(cell_id, str)
            and cell_id
            and cell_id not in correctness_by_cell,
            f"{label}: accuracy cell is invalid or duplicated",
        )
        correctness_by_cell[cell_id] = item
        if variant.backend == BUDGETED_BACKEND:
            _normalized_policy_config(
                item,
                mode=expected_mode,
                threshold=threshold,
                label=label,
            )
            _validate_counters(item, mode=expected_mode, label=label)
        _validate_accuracy(item, variant, label=label)

    for index, item in enumerate(timed):
        replay = correctness_by_cell.get(str(item.get("accuracy_cell_id")))
        require(
            replay is not None,
            f"{campaign_label}: timed[{index}] lacks correctness replay",
        )
        require(
            replay.get("workload") == item.get("workload")
            and replay.get("variant") == item.get("variant")
            and replay.get("instance_seed") == item.get("instance_seed")
            and replay.get("effective_seed") == item.get("effective_seed")
            and replay.get("block_bits") == item.get("block_bits")
            and replay["record"].get("circuit_semantic_digest")
            == item["record"].get("circuit_semantic_digest"),
            f"{campaign_label}: timed/correctness join differs",
        )

    failures = _load_failures(raw_dir)
    require(
        len(timed) == integer(manifest.get("timed_records"), "timed records")
        and len(correctness)
        == integer(manifest.get("correctness_records"), "correctness records")
        and len(failures)
        == integer(manifest.get("failure_records"), "failure records"),
        f"{campaign_label}: manifest record cardinality differs",
    )
    expected_pairs = (
        len(workloads)
        * len(set(manifest.get("instance_seeds", [])))
        * integer(
            manifest.get("measured_repetitions"),
            "measured repetitions",
            minimum=1,
        )
    )
    require(
        len(pairs) == expected_pairs,
        f"{campaign_label}: pair cardinality differs from campaign axes",
    )
    expected_correctness = (
        len(workloads)
        * len(variants)
        * len(set(manifest.get("instance_seeds", [])))
    )
    require(
        len(correctness_by_key) == expected_correctness,
        f"{campaign_label}: correctness cardinality differs from axes",
    )
    build_identity = _campaign_build_identity(
        [*timed, *correctness],
        provenance,
        label=campaign_label,
    )

    campaign = Campaign(
        label=campaign_label,
        mode=expected_mode,
        threshold=threshold,
        raw_dir=raw_dir,
        raw_hash_aggregate=str(raw_hash["aggregate_sha256"]),
        manifest=manifest,
        effective_config=effective,
        provenance=provenance,
        build_identity=build_identity,
        timed=timed,
        correctness=correctness,
        timed_by_key=timed_by_key,
        pairs=dict(pairs),
        correctness_by_key=correctness_by_key,
        failures=failures,
    )
    if processed_path is not None:
        checked_path = processed_path.resolve()
        campaign.processed_path = checked_path
        campaign.processed_sha256 = sha256(checked_path)
        campaign.processed = load_json(
            checked_path, f"{campaign_label} processed summary"
        )
    return campaign


def _compare_campaigns(
    campaigns: Mapping[str, Campaign],
    variants: Mapping[str, Variant],
) -> None:
    labels = tuple(campaigns)
    require(
        len(labels) >= 3
        and len(set(labels)) == len(labels)
        and {campaign.mode for campaign in campaigns.values()}
        == set(CONTROLLER_MODES),
        "all three controller modes are required; labels must be unique",
    )
    reference = campaigns[labels[0]]
    reference_keys = set(reference.timed_by_key)
    reference_correctness = set(reference.correctness_by_key)
    for label in labels[1:]:
        campaign = campaigns[label]
        require(
            set(campaign.timed_by_key) == reference_keys,
            f"{label}: timed cell set differs; negative cells may be missing",
        )
        require(
            set(campaign.correctness_by_key) == reference_correctness,
            f"{label}: correctness cell set differs",
        )
        require(
            campaign.manifest.get("instance_seeds")
            == reference.manifest.get("instance_seeds")
            and campaign.manifest.get("thermal_blocks")
            == reference.manifest.get("thermal_blocks")
            and campaign.manifest.get("measured_repetitions")
            == reference.manifest.get("measured_repetitions")
            and campaign.manifest.get("production")
            == reference.manifest.get("production"),
            f"{label}: campaign axes differ",
        )

    def verify_policy_bindings(
        items: Mapping[str, dict[str, Any]], *, label: str
    ) -> None:
        normalized: list[dict[str, Any]] = []
        digests: dict[str, str] = {}
        signatures: dict[str, bytes] = {}
        for campaign_label, item in items.items():
            campaign = campaigns[campaign_label]
            policy, digest = _normalized_policy_config(
                item,
                mode=campaign.mode,
                threshold=campaign.threshold,
                label=f"{label}: {campaign_label}",
            )
            normalized.append(policy)
            digests[campaign_label] = digest
            raw_policy = item["record"]["approximation_policy_config"]
            signatures[campaign_label] = canonical_bytes(
                {
                    "budgeted_projection_mode": campaign.mode,
                    "minimum_avoided_block_gate_uses": campaign.threshold,
                    "projection_opportunities": raw_policy[
                        "projection_opportunities"
                    ],
                }
            )
        require(
            normalized[1:] == normalized[:-1],
            f"{label}: non-controller policy fields differ across campaigns",
        )
        for left_index, left in enumerate(labels):
            for right in labels[left_index + 1 :]:
                if signatures[left] != signatures[right]:
                    require(
                        digests[left] != digests[right],
                        (
                            f"{label}: changed controller policy is not "
                            "bound into policy digest"
                        ),
                    )

    for key in sorted(reference_keys, key=str):
        items = {
            label: campaigns[label].timed_by_key[key] for label in labels
        }
        base = items[labels[0]]
        variant = variants[str(base["variant"])]
        for campaign_label in labels[1:]:
            item = items[campaign_label]
            require(
                item.get("task_id") == base.get("task_id")
                and item.get("accuracy_cell_id")
                == base.get("accuracy_cell_id")
                and item.get("semantic_cell_id")
                == base.get("semantic_cell_id"),
                f"{key}: cross-mode task identity differs",
            )
            for field in RECORD_STATIC_FIELDS:
                require(
                    item["record"].get(field)
                    == base["record"].get(field),
                    f"{key}: controller changed static field {field}",
                )
        if variant.backend == BUDGETED_BACKEND:
            verify_policy_bindings(items, label=str(key))

    for key in sorted(reference_correctness, key=str):
        items = {
            label: campaigns[label].correctness_by_key[key]
            for label in labels
        }
        base = items[labels[0]]
        variant = variants[str(base["variant"])]
        for campaign_label in labels[1:]:
            item = items[campaign_label]
            require(
                item.get("replay_id") == base.get("replay_id")
                and item.get("accuracy_cell_id")
                == base.get("accuracy_cell_id"),
                f"{key}: cross-mode replay identity differs",
            )
            for field in RECORD_STATIC_FIELDS:
                require(
                    item["record"].get(field)
                    == base["record"].get(field),
                    f"{key}: controller changed replay field {field}",
                )
        if variant.backend in EXACT_BACKENDS:
            digests = {
                str(item["metrics"]["final_state_semantic_digest"])
                for item in items.values()
            }
            require(
                len(digests) == 1,
                f"{key}: controller changed an exact final state",
            )
        elif variant.backend == BUDGETED_BACKEND:
            verify_policy_bindings(items, label=f"{key}: replay")


def _metric(
    item: Mapping[str, Any], name: str, label: str
) -> float:
    metrics = item.get("metrics")
    require(isinstance(metrics, dict), f"{label}: metrics are missing")
    value = finite(metrics.get(name), f"{label}: {name}")
    if name in (
        "elapsed_ns",
        "peak_allocated_bytes",
        "persistent_allocated_bytes",
    ):
        require(value > 0.0, f"{label}: {name} must be positive")
    return value


def _ratio_observation(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, float]:
    return {
        "candidate_speedup_vs_baseline": (
            _metric(baseline, "elapsed_ns", label)
            / _metric(candidate, "elapsed_ns", label)
        ),
        "candidate_peak_memory_reduction_vs_baseline": (
            _metric(baseline, "peak_allocated_bytes", label)
            / _metric(candidate, "peak_allocated_bytes", label)
        ),
        "candidate_persistent_memory_reduction_vs_baseline": (
            _metric(baseline, "persistent_allocated_bytes", label)
            / _metric(candidate, "persistent_allocated_bytes", label)
        ),
    }


def _summarize_ratios(
    observations: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float | int]]:
    require(observations, "paired ratio observations are empty")
    return {
        name: distribution(float(item[name]) for item in observations)
        for name in (
            "candidate_speedup_vs_baseline",
            "candidate_peak_memory_reduction_vs_baseline",
            "candidate_persistent_memory_reduction_vs_baseline",
        )
    }


def _counter_summary(
    items: Sequence[Mapping[str, Any]], *, mode: str
) -> dict[str, Any]:
    values: dict[str, list[int]] = {name: [] for name in ALL_COUNTERS}
    for index, item in enumerate(items):
        counters = _validate_counters(
            item, mode=mode, label=f"{mode}: counter sample {index}"
        )
        for name, value in counters.items():
            values[name].append(value)
    result = {
        name: {
            "sum": sum(samples),
            "per_run": distribution(samples),
        }
        for name, samples in values.items()
    }
    attempts = int(result["projection_points"]["sum"])
    commits = int(result["approximation_commits"]["sum"])
    evaluations = int(result["roi_evaluations"]["sum"])
    admissions = int(result["roi_admissions"]["sum"])
    result["derived"] = {
        "approximation_commit_rate_per_projection_point": (
            commits / attempts if attempts else 0.0
        ),
        "roi_admission_rate_per_evaluation": (
            admissions / evaluations if evaluations else 0.0
        ),
        "roi_evaluation_accounting_balanced": (
            admissions + int(result["roi_vetoes"]["sum"])
            == evaluations
        ),
    }
    return result


def _regime_class(regime: str) -> str:
    return (
        "adverse"
        if regime == "mixed_to_dense" or regime.startswith("adverse")
        else "favorable"
    )


def _mode_dense_observations(
    campaign: Campaign,
    items: Sequence[Mapping[str, Any]],
) -> list[dict[str, float]]:
    observations: list[dict[str, float]] = []
    for item in items:
        pair = campaign.pairs[str(item["pair_id"])]
        observations.append(
            _ratio_observation(
                pair[DENSE_VARIANT],
                item,
                label=f"{campaign.label}: {item['pair_id']}",
            )
        )
    return observations


def _cell_correctness(
    campaign: Campaign,
    workload: str,
    variant_id: str,
) -> list[dict[str, Any]]:
    return [
        item
        for key, item in campaign.correctness_by_key.items()
        if key[0] == workload and key[1] == variant_id
    ]


def _negative_sets(
    raw_group_metrics: Mapping[
        tuple[str, str], Mapping[str, Mapping[str, float]]
    ],
    raw_group_deletions: Mapping[tuple[str, str], int],
    variants: Mapping[str, Variant],
) -> dict[str, set[tuple[str, str]]]:
    negatives: dict[str, set[tuple[str, str]]] = {
        "slowdowns": set(),
        "peak_memory_regressions": set(),
        "persistent_memory_regressions": set(),
        "no_approximate_deletion": set(),
    }
    for key, metrics in raw_group_metrics.items():
        if metrics["speed"]["geometric_mean"] < 1.0:
            negatives["slowdowns"].add(key)
        if metrics["peak"]["geometric_mean"] < 1.0:
            negatives["peak_memory_regressions"].add(key)
        if metrics["persistent"]["geometric_mean"] < 1.0:
            negatives["persistent_memory_regressions"].add(key)
        if (
            variants[key[1]].accuracy_contract != "exact"
            and raw_group_deletions[key] == 0
        ):
            negatives["no_approximate_deletion"].add(key)
    return negatives


def _processed_key_set(value: Any, label: str) -> set[tuple[str, str]]:
    require(isinstance(value, list), f"{label} is not a list")
    keys: set[tuple[str, str]] = set()
    for item in value:
        require(isinstance(item, dict), f"{label} entry is invalid")
        key = (item.get("workload"), item.get("variant"))
        require(
            all(isinstance(part, str) and part for part in key)
            and key not in keys,
            f"{label} entry identity is invalid or duplicated",
        )
        keys.add((str(key[0]), str(key[1])))
    return keys


def _verify_processed(
    campaign: Campaign,
    *,
    config_hash: str,
    variants: Mapping[str, Variant],
    workloads: Mapping[str, dict[str, Any]],
) -> None:
    if campaign.processed is None:
        return
    processed = campaign.processed
    require(
        processed.get("schema_version") == 1
        and processed.get("experiment") == "jetson-fidelity-frontier"
        and processed.get("status") == "PASS"
        and processed.get("budgeted_projection_mode") == campaign.mode
        and processed.get("minimum_avoided_block_gate_uses")
        == campaign.threshold
        and processed.get("raw_hash_aggregate_sha256")
        == campaign.raw_hash_aggregate,
        f"{campaign.label}: processed summary is not bound to raw evidence",
    )
    if "source_config_sha256" in processed:
        require(
            processed["source_config_sha256"] == config_hash,
            f"{campaign.label}: processed source config hash differs",
        )
    require(
        processed.get("timed_records") == len(campaign.timed)
        and processed.get("correctness_records")
        == len(campaign.correctness)
        and processed.get("paired_cells") == len(campaign.pairs),
        f"{campaign.label}: processed cardinality differs",
    )
    groups = processed.get("groups")
    require(
        isinstance(groups, list), f"{campaign.label}: groups are missing"
    )
    group_map: dict[tuple[str, str], dict[str, Any]] = {}
    for group in groups:
        require(isinstance(group, dict), "processed group is invalid")
        key = (group.get("workload"), group.get("variant"))
        require(
            key[0] in workloads
            and key[1] in variants
            and key not in group_map,
            f"{campaign.label}: processed group identity differs",
        )
        group_map[(str(key[0]), str(key[1]))] = group
    require(
        set(group_map)
        == {
            (workload, variant_id)
            for workload in workloads
            for variant_id in variants
        },
        f"{campaign.label}: processed group set is incomplete",
    )

    raw_metrics: dict[
        tuple[str, str], dict[str, dict[str, float]]
    ] = {}
    raw_deletions: dict[tuple[str, str], int] = {}
    for key, group in group_map.items():
        workload, variant_id = key
        items = [
            item
            for item in campaign.timed
            if item["workload"] == workload
            and item["variant"] == variant_id
        ]
        observations = _mode_dense_observations(campaign, items)
        speed = distribution(
            item["candidate_speedup_vs_baseline"] for item in observations
        )
        peak = distribution(
            item["candidate_peak_memory_reduction_vs_baseline"]
            for item in observations
        )
        persistent = distribution(
            item["candidate_persistent_memory_reduction_vs_baseline"]
            for item in observations
        )
        raw_metrics[key] = {
            "speed": speed,
            "peak": peak,
            "persistent": persistent,
        }
        raw_deletions[key] = sum(
            integer(
                item["metrics"].get("approximately_deleted_blocks"),
                f"{campaign.label}: deleted blocks",
            )
            for item in items
        )
        _close(
            group.get("vendor_speedup_geomean"),
            speed["geometric_mean"],
            f"{campaign.label}: {key} processed speedup",
        )
        _close(
            group.get("peak_memory_reduction_geomean"),
            peak["geometric_mean"],
            f"{campaign.label}: {key} processed peak memory",
        )
        _close(
            group.get("persistent_memory_reduction_geomean"),
            persistent["geometric_mean"],
            f"{campaign.label}: {key} processed persistent memory",
        )

    negatives = _negative_sets(raw_metrics, raw_deletions, variants)
    processed_negatives = processed.get("negative_results_preserved")
    require(
        isinstance(processed_negatives, dict),
        f"{campaign.label}: processed negatives are missing",
    )
    for category, expected in negatives.items():
        observed = _processed_key_set(
            processed_negatives.get(category),
            f"{campaign.label}: processed {category}",
        )
        require(
            observed == expected,
            f"{campaign.label}: processed {category} filtered a cell",
        )
    processed_failures = processed.get("failure_records_preserved")
    require(
        isinstance(processed_failures, list)
        and len(processed_failures) == len(campaign.failures),
        f"{campaign.label}: processed failure records differ",
    )


def _source_descriptor(campaign: Campaign) -> dict[str, Any]:
    return {
        "raw_dir": str(campaign.raw_dir),
        "raw_hash_aggregate_sha256": campaign.raw_hash_aggregate,
        "raw_manifest_sha256": sha256(
            campaign.raw_dir / "raw-hash-manifest.json"
        ),
        "manifest_sha256": sha256(campaign.raw_dir / "manifest.json"),
        "records_sha256": sha256(campaign.raw_dir / "records.json"),
        "provenance_sha256": sha256(
            campaign.raw_dir / "provenance.json"
        ),
        "build_identity": campaign.build_identity,
        "processed_summary": (
            {
                "path": str(campaign.processed_path),
                "sha256": campaign.processed_sha256,
            }
            if campaign.processed_path is not None
            else None
        ),
        "budgeted_projection_mode": campaign.mode,
        "campaign_label": campaign.label,
        "minimum_avoided_block_gate_uses": campaign.threshold,
        "claim_qualification": (
            campaign.processed.get("claim_qualification")
            if campaign.processed is not None
            else campaign.manifest.get("qualification")
        ),
    }


def _comparison_key(baseline: str, candidate: str) -> str:
    return f"{candidate}_vs_{baseline}"


def _comparison_evidence_class(
    campaigns: Mapping[str, Campaign],
    baseline: str,
    candidate: str,
) -> dict[str, Any]:
    same_binary = (
        campaigns[baseline].build_identity["identity_sha256"]
        == campaigns[candidate].build_identity["identity_sha256"]
    )
    return {
        "comparison_class": (
            "primary_same_binary"
            if same_binary
            else "secondary_source_change"
        ),
        "same_binary": same_binary,
        "causal_interpretation": (
            "controller-policy comparison on one runner/build identity"
            if same_binary
            else (
                "implementation-generation comparison; timing differences "
                "cannot be attributed to controller policy alone"
            )
        ),
    }


def build_summary(
    campaigns: Mapping[str, Campaign],
    *,
    config_path: Path,
    workloads: Mapping[str, dict[str, Any]],
    variants: Mapping[str, Variant],
) -> dict[str, Any]:
    _compare_campaigns(campaigns, variants)
    labels = tuple(campaigns)
    campaign_comparisons = tuple(
        (baseline, candidate)
        for baseline_index, baseline in enumerate(labels)
        for candidate in labels[baseline_index + 1 :]
    )
    reference_label = labels[0]
    config_hash = sha256(config_path)
    for campaign in campaigns.values():
        _verify_processed(
            campaign,
            config_hash=config_hash,
            variants=variants,
            workloads=workloads,
        )

    budgeted_variants = [
        variant
        for variant in variants.values()
        if variant.backend == BUDGETED_BACKEND
    ]
    require(budgeted_variants, "no budgeted variants are available")
    cells: list[dict[str, Any]] = []
    negative_results: dict[str, list[dict[str, str]]] = {
        "slowdowns_vs_dense": [],
        "peak_memory_regressions_vs_dense": [],
        "persistent_memory_regressions_vs_dense": [],
        "no_approximate_deletion": [],
        "controller_pair_slowdowns": [],
        "controller_pair_peak_memory_regressions": [],
        "controller_pair_persistent_memory_regressions": [],
    }
    regime_observations: dict[
        str, dict[str, list[dict[str, float]]]
    ] = {
        "favorable": {label: [] for label in labels},
        "adverse": {label: [] for label in labels},
    }
    regime_comparisons: dict[
        str, dict[tuple[str, str], list[dict[str, float]]]
    ] = {
        "favorable": {
            comparison: [] for comparison in campaign_comparisons
        },
        "adverse": {
            comparison: [] for comparison in campaign_comparisons
        },
    }

    for workload_id, workload in workloads.items():
        regime = str(workload["sparsity_regime"])
        regime_class = _regime_class(regime)
        for variant in budgeted_variants:
            reference_items = [
                item
                for item in campaigns[reference_label].timed
                if item["workload"] == workload_id
                and item["variant"] == variant.identifier
            ]
            require(reference_items, f"{workload_id}/{variant.identifier} empty")
            keys = [_timed_key(item) for item in reference_items]
            per_mode: dict[str, Any] = {}
            for campaign_label in labels:
                campaign = campaigns[campaign_label]
                items = [campaign.timed_by_key[key] for key in keys]
                dense_observations = _mode_dense_observations(campaign, items)
                regime_observations[regime_class][campaign_label].extend(
                    dense_observations
                )
                ratio_summary = _summarize_ratios(dense_observations)
                correctness = _cell_correctness(
                    campaign, workload_id, variant.identifier
                )
                achieved = [
                    finite(
                        item["metrics"].get("achieved_squared_fidelity"),
                        f"{campaign_label}: achieved fidelity",
                    )
                    for item in correctness
                ]
                counters = _counter_summary(items, mode=campaign.mode)
                per_mode[campaign_label] = {
                    "budgeted_projection_mode": campaign.mode,
                    "minimum_avoided_block_gate_uses": campaign.threshold,
                    "speedup_vs_dense_cuquantum": ratio_summary[
                        "candidate_speedup_vs_baseline"
                    ],
                    "peak_memory_reduction_vs_dense": ratio_summary[
                        "candidate_peak_memory_reduction_vs_baseline"
                    ],
                    "persistent_memory_reduction_vs_dense": ratio_summary[
                        "candidate_persistent_memory_reduction_vs_baseline"
                    ],
                    "minimum_achieved_squared_fidelity": min(achieved),
                    "independent_accuracy_replays": len(correctness),
                    "attempt_commit_counters": {
                        name: counters[name]
                        for name in ATTEMPT_COMMIT_COUNTERS
                    },
                    "controller_counters": {
                        name: counters[name]
                        for name in CONTROLLER_COUNTERS
                    },
                    "witness_and_data_counters": {
                        name: counters[name]
                        for name in WITNESS_AND_DATA_COUNTERS
                    },
                    "counter_derived": counters["derived"],
                }
                descriptor = {
                    "campaign": campaign_label,
                    "mode": campaign.mode,
                    "workload": workload_id,
                    "variant": variant.identifier,
                }
                if (
                    ratio_summary["candidate_speedup_vs_baseline"][
                        "geometric_mean"
                    ]
                    < 1.0
                ):
                    negative_results["slowdowns_vs_dense"].append(descriptor)
                if (
                    ratio_summary[
                        "candidate_peak_memory_reduction_vs_baseline"
                    ]["geometric_mean"]
                    < 1.0
                ):
                    negative_results[
                        "peak_memory_regressions_vs_dense"
                    ].append(descriptor)
                if (
                    ratio_summary[
                        "candidate_persistent_memory_reduction_vs_baseline"
                    ]["geometric_mean"]
                    < 1.0
                ):
                    negative_results[
                        "persistent_memory_regressions_vs_dense"
                    ].append(descriptor)
                if (
                    counters["approximately_deleted_blocks"]["sum"] == 0
                ):
                    negative_results[
                        "no_approximate_deletion"
                    ].append(descriptor)

            comparisons: dict[str, Any] = {}
            for baseline_mode, candidate_mode in campaign_comparisons:
                observations = [
                    _ratio_observation(
                        campaigns[baseline_mode].timed_by_key[key],
                        campaigns[candidate_mode].timed_by_key[key],
                        label=(
                            f"{workload_id}/{variant.identifier}: "
                            f"{candidate_mode} vs {baseline_mode}"
                        ),
                    )
                    for key in keys
                ]
                regime_comparisons[regime_class][
                    (baseline_mode, candidate_mode)
                ].extend(observations)
                comparison = _summarize_ratios(observations)
                comparison_name = _comparison_key(
                    baseline_mode, candidate_mode
                )
                comparisons[comparison_name] = {
                    "baseline_campaign": baseline_mode,
                    "candidate_campaign": candidate_mode,
                    "baseline_mode": campaigns[baseline_mode].mode,
                    "candidate_mode": campaigns[candidate_mode].mode,
                    **_comparison_evidence_class(
                        campaigns, baseline_mode, candidate_mode
                    ),
                    **comparison,
                }
                descriptor = {
                    "comparison": comparison_name,
                    "workload": workload_id,
                    "variant": variant.identifier,
                }
                if (
                    comparison["candidate_speedup_vs_baseline"][
                        "geometric_mean"
                    ]
                    < 1.0
                ):
                    negative_results[
                        "controller_pair_slowdowns"
                    ].append(descriptor)
                if (
                    comparison[
                        "candidate_peak_memory_reduction_vs_baseline"
                    ]["geometric_mean"]
                    < 1.0
                ):
                    negative_results[
                        "controller_pair_peak_memory_regressions"
                    ].append(descriptor)
                if (
                    comparison[
                        "candidate_persistent_memory_reduction_vs_baseline"
                    ]["geometric_mean"]
                    < 1.0
                ):
                    negative_results[
                        "controller_pair_persistent_memory_regressions"
                    ].append(descriptor)

            cells.append(
                {
                    "workload": workload_id,
                    "workload_origin": workload.get("workload_origin"),
                    "sparsity_regime": regime,
                    "regime_class": regime_class,
                    "variant": variant.identifier,
                    "accuracy_contract": variant.accuracy_contract,
                    "target_squared_fidelity": (
                        variant.target_squared_fidelity
                    ),
                    "paired_observations_per_mode": len(keys),
                    "per_mode": per_mode,
                    "paired_mode_comparisons": comparisons,
                }
            )

    overall: dict[str, Any] = {}
    for regime_class in ("favorable", "adverse"):
        mode_summary = {
            mode: {
                "speedup_vs_dense_cuquantum": _summarize_ratios(
                    regime_observations[regime_class][mode]
                )["candidate_speedup_vs_baseline"],
                "peak_memory_reduction_vs_dense": _summarize_ratios(
                    regime_observations[regime_class][mode]
                )["candidate_peak_memory_reduction_vs_baseline"],
                "persistent_memory_reduction_vs_dense": _summarize_ratios(
                    regime_observations[regime_class][mode]
                )[
                    "candidate_persistent_memory_reduction_vs_baseline"
                ],
            }
            for mode in labels
        }
        comparisons = {
            _comparison_key(baseline, candidate): {
                "baseline_campaign": baseline,
                "candidate_campaign": candidate,
                "baseline_mode": campaigns[baseline].mode,
                "candidate_mode": campaigns[candidate].mode,
                **_comparison_evidence_class(
                    campaigns, baseline, candidate
                ),
                **_summarize_ratios(
                    regime_comparisons[regime_class][
                        (baseline, candidate)
                    ]
                ),
            }
            for baseline, candidate in campaign_comparisons
        }
        overall[regime_class] = {
            "classification_rule": (
                "mixed_to_dense or adverse* => adverse; all other "
                "registered regimes => favorable"
            ),
            "workloads": [
                workload_id
                for workload_id, workload in workloads.items()
                if _regime_class(str(workload["sparsity_regime"]))
                == regime_class
            ],
            "per_mode": mode_summary,
            "paired_mode_comparisons": comparisons,
        }

    labels_by_build: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        labels_by_build[
            str(campaigns[label].build_identity["identity_sha256"])
        ].append(label)
    primary_build_groups = [
        group
        for group in labels_by_build.values()
        if {campaigns[label].mode for label in group}
        == set(CONTROLLER_MODES)
    ]
    require(
        len(primary_build_groups) == 1,
        (
            "exactly one same-binary campaign group must cover all three "
            "controller modes"
        ),
    )
    primary_campaigns = primary_build_groups[0]
    comparison_registry = {
        _comparison_key(baseline, candidate): {
            "baseline_campaign": baseline,
            "candidate_campaign": candidate,
            **_comparison_evidence_class(campaigns, baseline, candidate),
        }
        for baseline, candidate in campaign_comparisons
    }

    fixed_labels = [
        label
        for label in labels
        if campaigns[label].mode == "fixed_scoped"
    ]
    mass_labels = [
        label
        for label in labels
        if campaigns[label].mode == "mass_epoch_scoped"
    ]
    require(fixed_labels and mass_labels, "fixed or mass campaign is missing")
    fixed_promotion_label = fixed_labels[-1]
    mass_promotion_label = mass_labels[-1]
    promotion_comparison = _comparison_key(
        fixed_promotion_label, mass_promotion_label
    )
    mass_vs_fixed = overall["favorable"]["paired_mode_comparisons"][
        promotion_comparison
    ]
    adverse_mass_vs_fixed = overall["adverse"][
        "paired_mode_comparisons"
    ][promotion_comparison]
    mass_cells = [
        cell["per_mode"][mass_promotion_label] for cell in cells
    ]
    mass_approximate_commits = sum(
        int(cell["attempt_commit_counters"]["approximation_commits"]["sum"])
        for cell in mass_cells
    )
    mass_deleted_blocks = sum(
        int(
            cell["attempt_commit_counters"][
                "approximately_deleted_blocks"
            ]["sum"]
        )
        for cell in mass_cells
    )
    roi_evaluations = sum(
        int(cell["controller_counters"]["roi_evaluations"]["sum"])
        for cell in mass_cells
    )
    roi_admissions = sum(
        int(cell["controller_counters"]["roi_admissions"]["sum"])
        for cell in mass_cells
    )
    roi_vetoes = sum(
        int(cell["controller_counters"]["roi_vetoes"]["sum"])
        for cell in mass_cells
    )
    all_production_qualified = all(
        campaign.manifest.get("production") is True
        and (
            campaign.processed is None
            or campaign.processed.get("claim_qualification")
            == "claim_qualified"
        )
        and campaign.manifest.get("qualification") == "claim_qualified"
        for campaign in campaigns.values()
    )
    campaign_counter_totals: dict[str, Any] = {}
    for campaign_label, campaign in campaigns.items():
        timed_budgeted = [
            item
            for item in campaign.timed
            if item["record"].get("backend") == BUDGETED_BACKEND
        ]
        replay_budgeted = [
            item
            for item in campaign.correctness
            if item["record"].get("backend") == BUDGETED_BACKEND
        ]
        timed_summary = _counter_summary(
            timed_budgeted, mode=campaign.mode
        )
        replay_summary = _counter_summary(
            replay_budgeted, mode=campaign.mode
        )
        campaign_counter_totals[campaign_label] = {
            "budgeted_projection_mode": campaign.mode,
            "timed_budgeted_records": len(timed_budgeted),
            "correctness_budgeted_records": len(replay_budgeted),
            "timed": {
                name: int(timed_summary[name]["sum"])
                for name in ALL_COUNTERS
            },
            "correctness_replay": {
                name: int(replay_summary[name]["sum"])
                for name in ALL_COUNTERS
            },
            "combined": {
                name: (
                    int(timed_summary[name]["sum"])
                    + int(replay_summary[name]["sum"])
                )
                for name in ALL_COUNTERS
            },
        }
    promotion_checks = {
        "same_source_config_and_complete_cross_mode_cells": True,
        "controller_modes_and_thresholds_hash_bound": True,
        "exact_fidelity_and_false_zero_invariants": True,
        "all_negative_cells_preserved": True,
        "primary_three_way_group_is_same_binary": (
            fixed_promotion_label in primary_campaigns
            and mass_promotion_label in primary_campaigns
        ),
        "mass_epoch_roi_threshold_is_positive": (
            campaigns[mass_promotion_label].threshold > 0
        ),
        "mass_epoch_roi_accounting_balanced": (
            roi_admissions + roi_vetoes == roi_evaluations
        ),
        "mass_epoch_causal_approximate_deletion_observed": (
            mass_approximate_commits > 0 and mass_deleted_blocks > 0
        ),
        "favorable_speed_nonregression_vs_fixed_scoped": (
            mass_vs_fixed["candidate_speedup_vs_baseline"][
                "geometric_mean"
            ]
            >= 1.0
        ),
        "favorable_peak_memory_nonregression_vs_fixed_scoped": (
            mass_vs_fixed[
                "candidate_peak_memory_reduction_vs_baseline"
            ]["geometric_mean"]
            >= 1.0
        ),
        "favorable_persistent_memory_nonregression_vs_fixed_scoped": (
            mass_vs_fixed[
                "candidate_persistent_memory_reduction_vs_baseline"
            ]["geometric_mean"]
            >= 1.0
        ),
        "adverse_runtime_overhead_at_most_10_percent_vs_fixed_scoped": (
            adverse_mass_vs_fixed["candidate_speedup_vs_baseline"][
                "geometric_mean"
            ]
            >= (1.0 / 1.10)
        ),
        "production_thermal_evidence_qualified": all_production_qualified,
    }
    promotion_ready = all(promotion_checks.values())
    hold_reasons = [
        name for name, passed in promotion_checks.items() if not passed
    ]
    negative_count = sum(len(values) for values in negative_results.values())
    expected_cells = len(workloads) * len(budgeted_variants)
    require(
        len(cells) == expected_cells,
        "controller summary filtered a workload/tier cell",
    )
    return {
        "schema_version": 1,
        "experiment": "jetson-projection-controller-ab",
        "status": "PASS",
        "claim_qualification": (
            "claim_qualified" if all_production_qualified else "exploratory_only"
        ),
        "source_config": {
            "path": str(config_path),
            "sha256": config_hash,
        },
        "pairing_contract": (
            "same pair_id/workload/variant/repetition/instance_seed/"
            "thermal_block/effective_seed/block_bits; processed-only "
            "summaries are never used to synthesize pairs"
        ),
        "ratio_orientation": (
            "baseline metric divided by candidate metric; values above one "
            "mean the candidate is faster or uses less memory"
        ),
        "comparison_registry": {
            "primary_same_binary_campaigns": primary_campaigns,
            "primary_build_identity_sha256": campaigns[
                primary_campaigns[0]
            ].build_identity["identity_sha256"],
            "comparisons": comparison_registry,
        },
        "campaigns": {
            label: _source_descriptor(campaigns[label]) for label in labels
        },
        "repeat_level_keys_per_campaign": len(
            campaigns[reference_label].timed_by_key
        ),
        "budgeted_cells": expected_cells,
        "cells": cells,
        "overall_geometric_means": overall,
        "campaign_counter_totals": campaign_counter_totals,
        "negative_results_preserved": {
            "total_annotations": negative_count,
            "complete_budgeted_cell_count": len(cells),
            **negative_results,
        },
        "promotion_gates": {
            "decision": "PROMOTE" if promotion_ready else "HOLD",
            "all_passed": promotion_ready,
            "hold_reasons": hold_reasons,
            "fixed_baseline_campaign": fixed_promotion_label,
            "mass_candidate_campaign": mass_promotion_label,
            "checks": promotion_checks,
            "mass_epoch_totals": {
                "approximation_commits": mass_approximate_commits,
                "approximately_deleted_blocks": mass_deleted_blocks,
                "roi_evaluations": roi_evaluations,
                "roi_admissions": roi_admissions,
                "roi_vetoes": roi_vetoes,
            },
        },
    }


def _classify_mode_paths(
    campaign_label: str, paths: Sequence[Path]
) -> tuple[Path, Path | None]:
    require(
        1 <= len(paths) <= 2,
        (
            f"{campaign_label}: provide one raw directory and at most one "
            "processed summary"
        ),
    )
    raw_dirs = [path for path in paths if path.is_dir()]
    processed = [path for path in paths if path.is_file()]
    require(
        len(raw_dirs) == 1,
        (
            f"{campaign_label}: repeat-level raw directory is required; processed "
            "fidelity summaries do not contain pair observations"
        ),
    )
    require(
        len(processed) <= 1 and len(raw_dirs) + len(processed) == len(paths),
        f"{campaign_label}: input paths are missing or ambiguous",
    )
    return raw_dirs[0], processed[0] if processed else None


def _mode_for_label(label: str) -> str:
    if label in CONTROLLER_MODES:
        return label
    for mode in CONTROLLER_MODES:
        if label.startswith(mode + "_"):
            return mode
    raise ValueError(f"campaign label does not encode a controller mode: {label}")


def summarize(
    *,
    mode_paths: Mapping[str, Sequence[Path]],
    config_path: Path,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    _, workloads, variants = load_source_config(config_path)
    require(
        len(mode_paths) >= 3
        and {
            _mode_for_label(label) for label in mode_paths
        }
        == set(CONTROLLER_MODES),
        "inputs must cover all three controller modes",
    )
    campaigns: dict[str, Campaign] = {}
    for campaign_label, paths in mode_paths.items():
        expected_mode = _mode_for_label(campaign_label)
        raw_dir, processed = _classify_mode_paths(campaign_label, paths)
        campaigns[campaign_label] = load_campaign(
            campaign_label=campaign_label,
            expected_mode=expected_mode,
            raw_dir=raw_dir,
            processed_path=processed,
            config_path=config_path,
            workloads=workloads,
            variants=variants,
        )
    return build_summary(
        campaigns,
        config_path=config_path,
        workloads=workloads,
        variants=variants,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Pair and summarize legacy_fixed_retain, fixed_scoped, and "
            "one or two mass_epoch_scoped fidelity-frontier generations."
        )
    )
    parser.add_argument(
        "--legacy-fixed-retain",
        nargs="+",
        type=Path,
        required=True,
        metavar="PATH",
        help="raw directory, optionally followed by its processed summary",
    )
    parser.add_argument(
        "--fixed-scoped",
        nargs="+",
        type=Path,
        required=True,
        metavar="PATH",
        help="raw directory, optionally followed by its processed summary",
    )
    parser.add_argument(
        "--mass-epoch-scoped",
        nargs="+",
        type=Path,
        required=True,
        metavar="PATH",
        help="raw directory, optionally followed by its processed summary",
    )
    parser.add_argument(
        "--mass-epoch-scoped-v2",
        nargs="+",
        type=Path,
        metavar="PATH",
        help=(
            "optional second mass-epoch generation; enables paired v2-v1 "
            "and v2-baseline comparisons"
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-fidelity-frontier.json"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    mass_v2 = arguments.mass_epoch_scoped_v2
    mode_paths: dict[str, Sequence[Path]] = {
        "legacy_fixed_retain": arguments.legacy_fixed_retain,
        "fixed_scoped": arguments.fixed_scoped,
    }
    if mass_v2 is None:
        mode_paths["mass_epoch_scoped"] = arguments.mass_epoch_scoped
    else:
        mode_paths["mass_epoch_scoped_v1"] = arguments.mass_epoch_scoped
        mode_paths["mass_epoch_scoped_v2"] = mass_v2
    result = summarize(
        mode_paths=mode_paths,
        config_path=arguments.config,
    )
    atomic_write_json(arguments.output.resolve(), result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "claim_qualification": result["claim_qualification"],
                "promotion_decision": result["promotion_gates"]["decision"],
                "budgeted_cells": result["budgeted_cells"],
                "output": str(arguments.output.resolve()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(
            f"summarize_projection_controller_ab: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
