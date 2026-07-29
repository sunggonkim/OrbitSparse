#!/usr/bin/env python3
"""Run and seal the bounded OrbitScale coefficient-boundary supplement."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile
from typing import Any, Mapping, Sequence

import run_orbitscale_jetson as campaign
import run_orbitscale_robustness as robustness


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = (
    REPOSITORY_ROOT
    / "configs/experiments/orbitscale-coefficient-boundary.json"
)
DEFAULT_BINARY = REPOSITORY_ROOT / "build/jetson-thor/orbitscale-run"
DEFAULT_BUILD_DIR = REPOSITORY_ROOT / "build/jetson-thor"

SCHEMA_VERSION = 1
EXPERIMENT = "orbitscale-coefficient-boundary-v1"
CONTROLLER_VERSION = "orbitscale-certified-owner-controller-v3"
ROBUSTNESS_CONFIG_SHA256 = (
    "5c60a5a2804801676a4cef99c89c90aaea5a232fd43c276f783ffd3941e7d5cd"
)
SEEDS = (211, 233)
METADATA_WEIGHTS = (1, 23, 24, 26, 27)
TOPOLOGIES = ("ring", "two_group_hierarchical")
HORIZONS = (4,)
BOUNDARY_COMPARISONS = (
    {"seed": 211, "lower_weight": 26, "upper_weight": 27},
    {"seed": 233, "lower_weight": 23, "upper_weight": 24},
)


class BoundaryError(RuntimeError):
    """A fail-closed boundary campaign error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise BoundaryError(message)


def canonical_bytes(value: Any) -> bytes:
    return campaign.canonical_bytes(value)


def canonical_digest(value: Any) -> str:
    return campaign.canonical_digest(value)


def sha256_file(path: Path) -> str:
    return campaign.sha256_file(path)


def load_json(path: Path) -> Any:
    try:
        return campaign.load_json(path)
    except campaign.CampaignError as error:
        raise BoundaryError(str(error)) from error


def atomic_json(path: Path, value: Any, *, replace: bool = False) -> None:
    try:
        campaign.atomic_json(path, value, replace=replace)
    except campaign.CampaignError as error:
        raise BoundaryError(str(error)) from error


def write_once_or_verify(
    path: Path, content: bytes, *, resume: bool
) -> None:
    try:
        campaign.write_once_or_verify(path, content, resume=resume)
    except campaign.CampaignError as error:
        raise BoundaryError(str(error)) from error


def _mapping(value: Any, label: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{label} must be an object")
    return dict(value)


def validate_config(config: Mapping[str, Any]) -> None:
    """Validate the complete adjacent-integer boundary preregistration."""
    require(
        config.get("schema_version") == SCHEMA_VERSION
        and config.get("experiment") == EXPERIMENT,
        "coefficient-boundary config identity differs",
    )
    require(
        config.get("network_time_scope") == "not_measured"
        and config.get("traffic_scope")
        == "emulated_semantic_state_bytes_and_messages"
        and config.get("timing_scope")
        == "measured_local_virtual_rank_orbit_kernel_steady_clock_only",
        "coefficient-boundary measurement scope differs",
    )
    anchor = _mapping(
        config.get("robustness_anchor"), "robustness anchor"
    )
    anchor_path = REPOSITORY_ROOT / str(anchor.get("config_path", ""))
    require(
        anchor.get("experiment") == robustness.EXPERIMENT
        and anchor.get("config_sha256") == ROBUSTNESS_CONFIG_SHA256
        and anchor.get("excluded_random_reason")
        == robustness.EXCLUDED_RANDOM_REASON
        and anchor_path.is_file()
        and sha256_file(anchor_path) == ROBUSTNESS_CONFIG_SHA256,
        "robustness config anchor differs",
    )

    runner = _mapping(config.get("runner"), "runner")
    require(
        runner.get("binary_name") == "orbitscale-run"
        and runner.get("controller_version") == CONTROLLER_VERSION
        and runner.get("environment") == campaign.ENVIRONMENT,
        "boundary runner identity/environment differs",
    )
    timeout = runner.get("subprocess_timeout_seconds")
    require(
        isinstance(timeout, int)
        and not isinstance(timeout, bool)
        and timeout > 0,
        "boundary timeout must be a positive integer",
    )
    base = _mapping(
        runner.get("base_policy_coefficients"),
        "base policy coefficients",
    )
    require(
        base == campaign.POLICY_COEFFICIENTS,
        "boundary base coefficients differ from the primary controller",
    )

    matrix = _mapping(config.get("matrix"), "boundary matrix")
    require(
        matrix.get("workload") == "hadamard-prefix"
        and matrix.get("role") == "sparse_to_dense"
        and matrix.get("expected_conversion") is True
        and matrix.get("qubits") == 18
        and matrix.get("precision") == "fp64"
        and matrix.get("block_bits") == 8
        and matrix.get("virtual_ranks") == 4
        and matrix.get("active_qubits") == 18
        and matrix.get("epochs") == 16
        and matrix.get("requested_depth") == 18
        and matrix.get("generator_rule")
        == campaign.GENERATOR_RULES["hadamard-prefix"]
        and matrix.get("timing_mode") == "measured"
        and matrix.get("seeds") == list(SEEDS)
        and matrix.get("fallback_metadata_byte_weights")
        == list(METADATA_WEIGHTS)
        and matrix.get("topologies") == list(TOPOLOGIES)
        and matrix.get("controller_horizons") == list(HORIZONS),
        "coefficient-boundary matrix differs",
    )
    require(
        config.get("boundary_comparisons")
        == [dict(value) for value in BOUNDARY_COMPARISONS],
        "adjacent-integer boundary comparisons differ",
    )
    contract = _mapping(
        config.get("execution_contract"), "execution contract"
    )
    require(
        contract.get("semantic_tasks") == 10
        and contract.get("policy_cells") == 20
        and contract.get(
            "boundary_outcomes_are_observed_not_preregistered"
        )
        is True,
        "boundary execution cardinality/observation contract differs",
    )


def load_config(path: Path) -> dict[str, Any]:
    value = load_json(path)
    require(isinstance(value, dict), "boundary config must be an object")
    validate_config(value)
    return value


def coefficients(
    config: Mapping[str, Any], metadata_weight: int
) -> dict[str, Any]:
    require(
        metadata_weight in METADATA_WEIGHTS,
        "metadata weight is outside the frozen matrix",
    )
    value = dict(config["runner"]["base_policy_coefficients"])
    value["fallback_metadata_byte_weight"] = metadata_weight
    return value


def _make_task(
    config: Mapping[str, Any],
    *,
    seed: int,
    metadata_weight: int,
) -> robustness.RobustnessTask:
    matrix = config["matrix"]
    geometry = campaign.generator_geometry(
        matrix["workload"],
        matrix["qubits"],
        matrix["requested_depth"],
        seed,
        active_qubits=matrix["active_qubits"],
        epochs=matrix["epochs"],
        definition=matrix,
    )
    coordinate = {
        "experiment": EXPERIMENT,
        "seed": seed,
        "fallback_metadata_byte_weight": metadata_weight,
        "matrix": matrix,
    }
    digest = hashlib.sha256(canonical_bytes(coordinate)).hexdigest()[:24]
    return robustness.RobustnessTask(
        phase="coefficient_boundary",
        coefficient_profile=f"metadata-w{metadata_weight}",
        workload=matrix["workload"],
        role=matrix["role"],
        expected_conversion=matrix["expected_conversion"],
        qubits=matrix["qubits"],
        depth=matrix["requested_depth"],
        generator_rule=geometry["generator_rule"],
        generator_depth_argument=geometry["generator_depth_argument"],
        generator_layers=geometry["generator_layers"],
        generator_epoch_length=geometry["generator_epoch_length"],
        generator_gate_count=geometry["generator_gate_count"],
        generator_gate_count_minimum=geometry[
            "generator_gate_count_minimum"
        ],
        generator_gate_count_maximum=geometry[
            "generator_gate_count_maximum"
        ],
        seed=seed,
        precision=matrix["precision"],
        block_bits=matrix["block_bits"],
        ranks=matrix["virtual_ranks"],
        active_qubits=matrix["active_qubits"],
        epochs=matrix["epochs"],
        topologies=tuple(matrix["topologies"]),
        controller_horizons=tuple(matrix["controller_horizons"]),
        timing_mode=matrix["timing_mode"],
        task_id=f"boundary-{digest}",
    )


def expand_schedule(
    config: Mapping[str, Any],
) -> list[robustness.RobustnessTask]:
    tasks = [
        _make_task(config, seed=seed, metadata_weight=weight)
        for seed in SEEDS
        for weight in METADATA_WEIGHTS
    ]
    require(
        len(tasks) == 10
        and len({task.task_id for task in tasks}) == 10,
        "boundary schedule must contain 10 unique tasks",
    )
    require(
        sum(
            len(task.topologies) * len(task.controller_horizons)
            for task in tasks
        )
        == 20,
        "boundary schedule must contain 20 policy cells",
    )
    return tasks


def task_metadata_weight(task: robustness.RobustnessTask) -> int:
    prefix = "metadata-w"
    require(
        task.coefficient_profile.startswith(prefix),
        f"{task.task_id}: invalid coefficient profile",
    )
    try:
        value = int(task.coefficient_profile[len(prefix) :])
    except ValueError as error:
        raise BoundaryError(
            f"{task.task_id}: invalid metadata weight"
        ) from error
    require(
        value in METADATA_WEIGHTS,
        f"{task.task_id}: metadata weight is not frozen",
    )
    return value


def task_config_digest(
    config_sha256: str, task: robustness.RobustnessTask
) -> str:
    return canonical_digest(
        {
            "campaign_config_sha256": config_sha256,
            "experiment": EXPERIMENT,
            "task": task.identity(),
        }
    )


def task_command(
    task: robustness.RobustnessTask,
    *,
    binary: Path,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    controller_version: str,
    policy_coefficients: Mapping[str, Any],
) -> list[str]:
    return robustness.task_command(
        task,
        binary=binary,
        source_digest=source_digest,
        build_digest=build_digest,
        binary_digest=binary_digest,
        config_digest=config_digest,
        controller_version=controller_version,
        policy_coefficients=policy_coefficients,
    )


def validate_task_output(
    path: Path,
    task: robustness.RobustnessTask,
    *,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    policy_coefficients: Mapping[str, Any],
    controller_version: str,
) -> dict[str, Any]:
    try:
        return robustness.validate_task_output(
            path,
            task,
            source_digest=source_digest,
            build_digest=build_digest,
            binary_digest=binary_digest,
            config_digest=config_digest,
            policy_coefficients=policy_coefficients,
            controller_version=controller_version,
        )
    except robustness.RobustnessError as error:
        raise BoundaryError(str(error)) from error


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _safe_record_path(
    root: Path, record: Mapping[str, Any]
) -> Path:
    relative = record.get("path")
    require(
        isinstance(relative, str)
        and relative
        and not Path(relative).is_absolute()
        and ".." not in Path(relative).parts,
        "boundary evidence record path is unsafe",
    )
    path = root / relative
    require(path.is_file(), f"boundary evidence is missing: {relative}")
    require(
        record.get("bytes") == path.stat().st_size
        and record.get("sha256") == sha256_file(path),
        f"boundary evidence changed: {relative}",
    )
    return path


def _next_failure_directory(
    output_dir: Path, task_id: str
) -> Path:
    root = output_dir / "raw/failures" / task_id
    attempt = 1
    while (root / f"attempt-{attempt:04d}").exists():
        attempt += 1
    return root / f"attempt-{attempt:04d}"


def run_task(
    output_dir: Path,
    task: robustness.RobustnessTask,
    *,
    command: Sequence[str],
    environment: Mapping[str, str],
    timeout: int,
    source_digest: str,
    build_digest: str,
    binary_digest: str,
    config_digest: str,
    policy_coefficients: Mapping[str, Any],
    controller_version: str,
    resume: bool,
) -> dict[str, Any]:
    """Execute one semantic trace exactly once or verify its sealed result."""
    target = output_dir / "raw/cells" / task.task_id
    metadata_path = target / "task.json"
    if target.exists():
        require(resume, f"task exists without --resume: {task.task_id}")
        require(
            metadata_path.is_file(),
            f"partial canonical boundary task: {task.task_id}",
        )
        metadata = load_json(metadata_path)
        require(
            isinstance(metadata, dict)
            and metadata.get("experiment") == EXPERIMENT
            and metadata.get("status") == "pass"
            and metadata.get("task") == task.identity()
            and metadata.get("command") == list(command)
            and metadata.get("command_digest")
            == canonical_digest(list(command)),
            f"resume boundary task identity differs: {task.task_id}",
        )
        _safe_record_path(output_dir, metadata["evidence"])
        _safe_record_path(output_dir, metadata["stderr"])
        return metadata

    staging_root = output_dir / "raw/.staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f"{task.task_id}-", dir=staging_root)
    )
    stdout_path = staging / "stdout.jsonl"
    stderr_path = staging / "stderr.txt"
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        result = campaign.run_captured(
            command,
            cwd=REPOSITORY_ROOT,
            environment=environment,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
        )
    status = (
        "timeout"
        if result.timed_out
        else "pass"
        if result.returncode == 0
        else "failed"
    )
    if status != "pass":
        failed_stdout = staging / "stdout.failed.jsonl"
        os.replace(stdout_path, failed_stdout)
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": status,
            "task": task.identity(),
            "command": list(command),
            "command_shell_escaped": shlex.join(command),
            "command_digest": canonical_digest(list(command)),
            "environment": dict(campaign.ENVIRONMENT),
            "returncode": result.returncode,
            "timed_out": result.timed_out,
            "elapsed_ns": result.elapsed_ns,
            "stdout": _file_record(failed_stdout, staging),
            "stderr": _file_record(stderr_path, staging),
        }
        atomic_json(staging / "task.json", metadata)
        failure = _next_failure_directory(output_dir, task.task_id)
        failure.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, failure)
        raise BoundaryError(
            f"{task.task_id}: orbitscale-run {status}; retained at "
            f"{failure.relative_to(output_dir)}"
        )

    validation = validate_task_output(
        stdout_path,
        task,
        source_digest=source_digest,
        build_digest=build_digest,
        binary_digest=binary_digest,
        config_digest=config_digest,
        policy_coefficients=policy_coefficients,
        controller_version=controller_version,
    )
    evidence_path = staging / "evidence.jsonl.gz"
    campaign.deterministic_gzip(stdout_path, evidence_path)
    stdout_path.unlink()
    evidence = {
        "path": f"raw/cells/{task.task_id}/evidence.jsonl.gz",
        "bytes": evidence_path.stat().st_size,
        "sha256": sha256_file(evidence_path),
        "compression": "gzip-mtime-zero",
        **validation,
    }
    stderr_record = {
        "path": f"raw/cells/{task.task_id}/stderr.txt",
        "bytes": stderr_path.stat().st_size,
        "sha256": sha256_file(stderr_path),
    }
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "status": "pass",
        "task": task.identity(),
        "task_digest": canonical_digest(task.identity()),
        "metadata_weight": task_metadata_weight(task),
        "command": list(command),
        "command_shell_escaped": shlex.join(command),
        "command_digest": canonical_digest(list(command)),
        "environment": dict(campaign.ENVIRONMENT),
        "returncode": result.returncode,
        "timed_out": result.timed_out,
        "elapsed_ns": result.elapsed_ns,
        "evidence": evidence,
        "stderr": stderr_record,
        "semantic_execution_count": 1,
        "network_time_scope": "not_measured",
    }
    atomic_json(staging / "task.json", metadata)
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    return metadata


def build_inventory(output_dir: Path) -> dict[str, Any]:
    paths = sorted(
        path
        for path in (output_dir / "raw").rglob("*")
        if path.is_file() and ".staging" not in path.parts
    )
    require(paths, "boundary raw inventory is empty")
    files = [_file_record(path, output_dir) for path in paths]
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "files": files,
        "inventory_digest": canonical_digest(files),
    }


def verify_inventory(
    output_dir: Path, inventory: Mapping[str, Any]
) -> None:
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "boundary inventory identity differs",
    )
    files = inventory.get("files")
    require(
        isinstance(files, list) and files,
        "boundary inventory files are missing",
    )
    observed: set[str] = set()
    for value in files:
        record = _mapping(value, "boundary inventory record")
        _safe_record_path(output_dir, record)
        relative = str(record["path"])
        require(
            relative not in observed,
            "boundary inventory path is duplicated",
        )
        observed.add(relative)
    actual = {
        path.relative_to(output_dir).as_posix()
        for path in (output_dir / "raw").rglob("*")
        if path.is_file() and ".staging" not in path.parts
    }
    require(
        observed == actual,
        "boundary inventory does not exhaust raw evidence",
    )
    require(
        inventory.get("inventory_digest") == canonical_digest(files),
        "boundary inventory digest differs",
    )


def _verify_manifest_digest(manifest: Mapping[str, Any]) -> None:
    unsigned = dict(manifest)
    observed = unsigned.pop("manifest_digest", None)
    require(
        observed == canonical_digest(unsigned),
        "boundary manifest digest differs",
    )


def verify_sealed_manifest(
    output_dir: Path,
    *,
    config_sha256: str,
    binary_sha256: str,
    runner_sha256: str,
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed boundary manifest is missing")
    manifest = load_json(manifest_path)
    require(isinstance(manifest, dict), "boundary manifest is invalid")
    _verify_manifest_digest(manifest)
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("config", {}).get("sha256") == config_sha256
        and manifest.get("build", {}).get("binary_sha256")
        == binary_sha256
        and manifest.get("runner", {}).get("sha256") == runner_sha256,
        "sealed boundary manifest identity differs",
    )
    inventory_path = _safe_record_path(
        output_dir,
        _mapping(manifest.get("raw_inventory"), "raw inventory seal"),
    )
    inventory = load_json(inventory_path)
    require(isinstance(inventory, dict), "boundary inventory is invalid")
    verify_inventory(output_dir, inventory)
    return manifest


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def run_campaign(
    *,
    config_path: Path,
    output_dir: Path,
    binary: Path,
    build_dir: Path,
    resume: bool,
    subprocess_timeout: int | None = None,
) -> dict[str, Any]:
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    binary = binary.resolve()
    build_dir = build_dir.resolve()
    config = load_config(config_path)
    schedule = expand_schedule(config)
    config_sha256 = sha256_file(config_path)
    runner_path = Path(__file__).resolve()
    runner_sha256 = sha256_file(runner_path)
    binary_sha256 = sha256_file(binary)
    if output_dir.exists() and not resume:
        raise BoundaryError(
            f"output directory already exists: {output_dir}"
        )
    if resume and (output_dir / "manifest.json").is_file():
        return verify_sealed_manifest(
            output_dir,
            config_sha256=config_sha256,
            binary_sha256=binary_sha256,
            runner_sha256=runner_sha256,
        )

    source_identity = campaign.capture_source_identity(REPOSITORY_ROOT)
    build_identity = campaign.capture_build_identity(binary, build_dir)
    timeout = (
        subprocess_timeout
        if subprocess_timeout is not None
        else config["runner"]["subprocess_timeout_seconds"]
    )
    require(
        isinstance(timeout, int)
        and not isinstance(timeout, bool)
        and timeout > 0,
        "effective boundary timeout is invalid",
    )
    output_dir.mkdir(parents=True, exist_ok=resume)
    lock = output_dir / ".coefficient-boundary.lock"
    try:
        descriptor = os.open(
            lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
        )
    except FileExistsError as error:
        raise BoundaryError(
            "another coefficient-boundary process holds the output lock"
        ) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(f"pid={os.getpid()}\n")
        before_path = output_dir / "raw/platform-before.json"
        if resume and before_path.is_file():
            platform_before = load_json(before_path)
        else:
            platform_before = campaign.capture_platform_identity()
        identities = {
            "source": source_identity,
            "build": build_identity,
            "runner": {
                "runner_path": str(runner_path),
                "runner_sha256": runner_sha256,
                "campaign_helper_path": str(
                    Path(campaign.__file__).resolve()
                ),
                "campaign_helper_sha256": sha256_file(
                    Path(campaign.__file__).resolve()
                ),
                "robustness_helper_path": str(
                    Path(robustness.__file__).resolve()
                ),
                "robustness_helper_sha256": sha256_file(
                    Path(robustness.__file__).resolve()
                ),
                "config_path": str(config_path),
                "config_sha256": config_sha256,
            },
            "platform-before": platform_before,
        }
        for name, identity in identities.items():
            write_once_or_verify(
                output_dir / f"raw/{name}.json",
                canonical_bytes(identity),
                resume=resume,
            )
        schedule_records = [task.identity() for task in schedule]
        schedule_path = output_dir / "raw/schedule.jsonl"
        write_once_or_verify(
            schedule_path,
            b"".join(canonical_bytes(row) for row in schedule_records),
            resume=resume,
        )

        environment = os.environ.copy()
        environment.update(config["runner"]["environment"])
        source_digest = source_identity["source_tree_digest"]
        build_digest = canonical_digest(build_identity)
        binary_digest = "sha256:" + binary_sha256
        task_metadata: list[dict[str, Any]] = []
        for task in schedule:
            policy_coefficients = coefficients(
                config, task_metadata_weight(task)
            )
            config_digest = task_config_digest(config_sha256, task)
            command = task_command(
                task,
                binary=binary,
                source_digest=source_digest,
                build_digest=build_digest,
                binary_digest=binary_digest,
                config_digest=config_digest,
                controller_version=CONTROLLER_VERSION,
                policy_coefficients=policy_coefficients,
            )
            task_metadata.append(
                run_task(
                    output_dir,
                    task,
                    command=command,
                    environment=environment,
                    timeout=timeout,
                    source_digest=source_digest,
                    build_digest=build_digest,
                    binary_digest=binary_digest,
                    config_digest=config_digest,
                    policy_coefficients=policy_coefficients,
                    controller_version=CONTROLLER_VERSION,
                    resume=resume,
                )
            )

        after_path = output_dir / "raw/platform-after.json"
        if resume and after_path.is_file():
            platform_after = load_json(after_path)
        else:
            platform_after = campaign.capture_platform_identity()
            write_once_or_verify(
                after_path,
                canonical_bytes(platform_after),
                resume=resume,
            )
        inventory = build_inventory(output_dir)
        inventory_path = output_dir / "raw-inventory.json"
        if inventory_path.exists():
            require(
                resume and load_json(inventory_path) == inventory,
                "resume boundary inventory differs",
            )
        else:
            atomic_json(inventory_path, inventory)
        verify_inventory(output_dir, inventory)

        expected_cells = sum(
            len(task.topologies) * len(task.controller_horizons)
            for task in schedule
        )
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": "sealed",
            "created_at_utc": _utc_now(),
            "purpose": config["purpose"],
            "config": {
                "path": str(config_path),
                "sha256": config_sha256,
                "canonical_digest": canonical_digest(config),
            },
            "runner": {
                "path": str(runner_path),
                "sha256": runner_sha256,
                "identity_path": "raw/runner.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/runner.json"
                ),
            },
            "source": {
                "git_commit": source_identity["git_commit"],
                "source_tree_digest": source_digest,
                "identity_path": "raw/source.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/source.json"
                ),
            },
            "build": {
                "binary_path": str(binary),
                "binary_sha256": binary_sha256,
                "binary_digest": binary_digest,
                "build_digest": build_digest,
                "identity_path": "raw/build.json",
                "identity_sha256": sha256_file(
                    output_dir / "raw/build.json"
                ),
            },
            "platform": {
                "observation_scope": "before/after endpoint snapshots only",
                "before": {
                    "identity_path": "raw/platform-before.json",
                    "identity_sha256": sha256_file(before_path),
                    "identity_digest": canonical_digest(platform_before),
                },
                "after": {
                    "identity_path": "raw/platform-after.json",
                    "identity_sha256": sha256_file(after_path),
                    "identity_digest": canonical_digest(platform_after),
                },
            },
            "robustness_anchor": config["robustness_anchor"],
            "boundary_comparisons": config["boundary_comparisons"],
            "execution": {
                "semantic_tasks": len(task_metadata),
                "expected_policy_cells": expected_cells,
                "semantic_execution_count": sum(
                    value["semantic_execution_count"]
                    for value in task_metadata
                ),
                "network_time_scope": "not_measured",
                "traffic_scope":
                    "emulated_semantic_state_bytes_and_messages",
                "timing_scope": config["timing_scope"],
                "subprocess_timeout_seconds": timeout,
                "zero_violation_fields": list(
                    robustness.ZERO_VIOLATION_FIELDS
                ),
            },
            "schedule": {
                **_file_record(schedule_path, output_dir),
                "task_count": len(schedule),
                "schedule_digest": canonical_digest(schedule_records),
            },
            "tasks": task_metadata,
            "raw_inventory": {
                "path": "raw-inventory.json",
                "bytes": inventory_path.stat().st_size,
                "sha256": sha256_file(inventory_path),
                "inventory_digest": inventory["inventory_digest"],
                "files": len(inventory["files"]),
            },
        }
        manifest["manifest_digest"] = canonical_digest(manifest)
        atomic_json(output_dir / "manifest.json", manifest)
        return manifest
    except campaign.CampaignError as error:
        raise BoundaryError(str(error)) from error
    finally:
        if lock.exists():
            lock.unlink()


def parse_arguments(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run and seal the 10-task OrbitScale adjacent-integer "
            "coefficient-boundary supplement."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_DIR)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--print-schedule", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        config = load_config(arguments.config.resolve())
        if arguments.print_schedule:
            for task in expand_schedule(config):
                print(
                    json.dumps(
                        task.identity(),
                        allow_nan=False,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
            print(
                "run_orbitscale_coefficient_boundary: "
                "10 tasks / 20 policy cells",
                file=__import__("sys").stderr,
            )
            return 0
        require(
            arguments.output_dir is not None,
            "--output-dir is required unless --print-schedule is used",
        )
        manifest = run_campaign(
            config_path=arguments.config,
            output_dir=arguments.output_dir,
            binary=arguments.binary,
            build_dir=arguments.build_dir,
            resume=arguments.resume,
            subprocess_timeout=arguments.timeout_seconds,
        )
        print(
            "run_orbitscale_coefficient_boundary: sealed "
            f"{manifest['execution']['semantic_tasks']} tasks / "
            f"{manifest['execution']['expected_policy_cells']} cells",
            file=__import__("sys").stderr,
        )
        return 0
    except (
        BoundaryError,
        robustness.RobustnessError,
        OSError,
        ValueError,
    ) as error:
        print(
            f"run_orbitscale_coefficient_boundary: error: {error}",
            file=__import__("sys").stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
