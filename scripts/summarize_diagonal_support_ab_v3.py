#!/usr/bin/env python3
"""Fail-closed processor for the sealed v3 diagonal-support campaign.

The measurement unit is one crossed process-launch block.  Within each block,
the processor computes latency percentiles over exactly 100 measured gates.
Across the five paired blocks it reports the geometric mean of P50 ratios and
an exhaustive deterministic 5**5 paired bootstrap percentile interval.

This processor is deliberately bound to the v3 exploratory campaign contract.
It replays the frozen runner's validators, independently inventories every raw
file, re-reads every timed and correctness-replay JSONL record, and refuses
promotion-eligible input.  It never writes beneath the raw run directory and
publishes a processed result atomically without clobbering an existing file.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import pathlib
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_diagonal_support_ab as frozen  # noqa: E402


SCHEMA_VERSION = 1
KIND = "sparseq.diagonal-support-ab.v3.paired-block-summary"
EXPERIMENT = "jetson-diagonal-support-runtime-scan-ab-v3"
BLOCK_COUNT = 5
MEASURED_ITERATIONS = 100
WARMUP_ITERATIONS = 10
DENSITIES = frozen.DENSITIES
VARIANTS = frozen.VARIANTS
BACKENDS = frozen.BACKENDS
DENSE_BACKEND = "dense_cuquantum"
SPARSE_BACKEND = "block_sparse_cuda"
EXPECTED_MANIFEST_KEYS = {
    "active_task_id",
    "binary",
    "build_digest",
    "campaign_validation",
    "clock_preflight",
    "completed_at_monotonic_ns",
    "completed_at_utc",
    "config",
    "environment",
    "experiment",
    "failure",
    "launch_timeout_seconds",
    "launches",
    "monotonic_clock",
    "partial_file_inventory",
    "phase",
    "platform_profile",
    "promotion_eligible",
    "qualification",
    "qualification_reasons",
    "raw_inventory",
    "runner",
    "schedule",
    "schedule_sha256",
    "schema_version",
    "started_at_monotonic_ns",
    "started_at_utc",
    "status",
    "updated_at_monotonic_ns",
    "updated_at_utc",
}
PAIR_IDENTITY_FIELDS = (
    "schema_version",
    "record_type",
    "benchmark",
    "case_id",
    "device",
    "hostname",
    "git_sha",
    "version",
    "build_type",
    "build_flags",
    "compiler",
    "cuda_runtime_version",
    "cuda_driver_version",
    "compute_capability",
    "compiled_cuda_architectures",
    "power_profile",
    "precision",
    "qubits",
    "block_bits",
    "gate",
    "gate_semantic_digest",
    "algebra_class",
    "arity",
    "target_signature",
    "control_count",
    "control_signature",
    "requested_block_density",
    "seed",
    "pre_state_digest",
    "warmup_iterations",
    "measured_iterations",
    "iteration",
    "input_active_blocks",
    "active_block_ratio",
)
REPLAY_RANGE_FIELDS = (
    "relative_l2",
    "dense_norm",
    "sparse_norm",
    "dense_norm_drift",
    "sparse_norm_drift",
    "squared_fidelity",
    "infidelity",
)


class ProcessorError(ValueError):
    """The sealed evidence or requested output violates the v3 contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ProcessorError(message)


def _reject_constant(value: str) -> None:
    raise ProcessorError(f"non-finite JSON constant {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def decode_json(value: bytes, label: str) -> Any:
    try:
        return json.loads(
            value.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ProcessorError(f"{label}: invalid JSON: {error}") from error


def decode_jsonl(value: bytes, label: str) -> list[dict[str, Any]]:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProcessorError(f"{label}: invalid UTF-8: {error}") from error
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank JSONL row")
        row = decode_json(line.encode("utf-8"), f"{label}:{line_number}")
        require(
            isinstance(row, dict),
            f"{label}:{line_number}: JSONL row is not an object",
        )
        rows.append(row)
    require(rows, f"{label}: JSONL file is empty")
    return rows


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(value: Any, label: str) -> pathlib.Path:
    require(isinstance(value, str) and value != "", f"{label}: path is absent")
    path = pathlib.Path(value)
    require(
        not path.is_absolute()
        and ".." not in path.parts
        and path.as_posix() == value,
        f"{label}: path is unsafe",
    )
    return path


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label}: expected integer >= {minimum}",
    )
    return int(value)


def _finite(value: Any, label: str, minimum: float = 0.0) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label}: expected finite number >= {minimum}",
    )
    return float(value)


def _density_key(value: Any) -> str:
    density = _finite(value, "requested_block_density")
    require(density in DENSITIES, f"unexpected density {density}")
    return format(density, ".12g")


def percentile_type7(values: Sequence[float], probability: float) -> float:
    require(bool(values), "percentile input is empty")
    require(
        0.0 <= probability <= 1.0,
        "percentile probability lies outside [0,1]",
    )
    ordered = sorted(float(value) for value in values)
    require(
        all(math.isfinite(value) and value >= 0.0 for value in ordered),
        "percentile input must be non-negative and finite",
    )
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (
        ordered[upper] - ordered[lower]
    ) * (position - lower)


def geometric_mean(values: Iterable[float]) -> float:
    checked = [float(value) for value in values]
    require(
        bool(checked)
        and all(math.isfinite(value) and value > 0.0 for value in checked),
        "geometric mean input must be positive and finite",
    )
    return math.exp(
        math.fsum(math.log(value) for value in checked) / len(checked)
    )


def paired_bootstrap_geomean_ci(
    ratios: Sequence[float],
) -> dict[str, Any]:
    checked = [float(value) for value in ratios]
    require(
        len(checked) == BLOCK_COUNT,
        f"paired bootstrap requires exactly {BLOCK_COUNT} blocks",
    )
    require(
        all(math.isfinite(value) and value > 0.0 for value in checked),
        "paired bootstrap ratios must be positive and finite",
    )
    replicates = [
        geometric_mean(checked[index] for index in indices)
        for indices in itertools.product(
            range(BLOCK_COUNT), repeat=BLOCK_COUNT
        )
    ]
    return {
        "confidence_level": 0.95,
        "lower": percentile_type7(replicates, 0.025),
        "upper": percentile_type7(replicates, 0.975),
        "resamples": BLOCK_COUNT**BLOCK_COUNT,
        "method": (
            "exhaustive_paired_nonparametric_n_out_of_n_bootstrap_"
            "percentile_type7"
        ),
        "random_seed": None,
    }


def latency_percentiles(values: Sequence[float]) -> dict[str, float]:
    require(
        len(values) == MEASURED_ITERATIONS,
        f"latency cell requires exactly {MEASURED_ITERATIONS} samples",
    )
    return {
        "p50": percentile_type7(values, 0.50),
        "p99": percentile_type7(values, 0.99),
        "p99_9": percentile_type7(values, 0.999),
    }


def counter_percentiles(values: Sequence[float]) -> dict[str, float]:
    require(bool(values), "counter percentile input is empty")
    checked = [
        _finite(value, "counter percentile value")
        for value in values
    ]
    return {
        "p50": percentile_type7(checked, 0.50),
        "p99": percentile_type7(checked, 0.99),
        "minimum": min(checked),
        "maximum": max(checked),
    }


def validate_exploratory_manifest(manifest: Mapping[str, Any]) -> None:
    require(
        set(manifest) == EXPECTED_MANIFEST_KEYS,
        "manifest: key set differs from the sealed v3 contract",
    )
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("phase") == "complete",
        "manifest: campaign is unsealed, incomplete, or has wrong identity",
    )
    require(
        manifest.get("active_task_id") is None
        and manifest.get("failure") is None
        and manifest.get("partial_file_inventory") == [],
        "manifest: sealed campaign retains failure or partial state",
    )
    require(
        manifest.get("promotion_eligible") is False,
        "manifest: promotion-eligible labeling is forbidden for this campaign",
    )
    require(
        manifest.get("qualification") == "exploratory_only",
        "manifest: v3 campaign must remain exploratory_only",
    )
    reasons = manifest.get("qualification_reasons")
    require(
        reasons == ["runtime_telemetry_not_captured"],
        "manifest: exploratory qualification reasons differ",
    )
    preflight = manifest.get("clock_preflight")
    require(isinstance(preflight, dict), "manifest: clock preflight is absent")
    require(
        preflight.get("status") == "PASS"
        and preflight.get("validation_reasons") == []
        and preflight.get("accepted_type")
        in {
            "jetson_root_clock_preflight",
            "jetson_readonly_clock_preflight",
        },
        "manifest: clock preflight is not PASS",
    )
    validation = manifest.get("campaign_validation")
    require(
        isinstance(validation, dict)
        and validation.get("status") == "PASS"
        and validation.get("validated_timed_launches") == 10
        and validation.get("validated_correctness_replays") == 10,
        "manifest: campaign validation is incomplete",
    )


def _artifact_path(
    manifest: Mapping[str, Any], name: str
) -> pathlib.Path:
    artifact = manifest.get(name)
    require(isinstance(artifact, dict), f"manifest: {name} is absent")
    path = artifact.get("path")
    digest = artifact.get("sha256")
    require(
        isinstance(path, str)
        and pathlib.Path(path).is_absolute()
        and isinstance(digest, str)
        and len(digest) == 64,
        f"manifest: {name} identity is malformed",
    )
    resolved = pathlib.Path(path)
    require(resolved.is_file(), f"manifest: {name} file is missing")
    require(
        sha256_file(resolved) == digest,
        f"manifest: {name} artifact changed after the campaign",
    )
    return resolved


def _expected_inventory_paths(
    manifest: Mapping[str, Any],
) -> set[str]:
    schedule = manifest.get("schedule")
    require(
        isinstance(schedule, list) and len(schedule) == 21,
        "manifest: expected the declared 21-launch schedule",
    )
    expected: set[str] = set()
    for index, task in enumerate(schedule):
        require(isinstance(task, dict), f"schedule[{index}] is not an object")
        for stream in ("stdout_path", "stderr_path"):
            expected.add(
                _safe_relative(task.get(stream), f"schedule[{index}]/{stream}")
                .as_posix()
            )
    environment = manifest.get("environment")
    require(
        isinstance(environment, dict),
        "manifest: environment identity is absent",
    )
    expected.add(
        _safe_relative(
            environment.get("path"), "manifest/environment/path"
        ).as_posix()
    )
    preflight = manifest["clock_preflight"]
    require(
        preflight.get("sealed_copy_sha256") is not None,
        "manifest: PASS preflight lacks its sealed copy",
    )
    expected.add("environment/clock-preflight.json")
    return expected


def load_and_verify_inventory(
    raw_dir: pathlib.Path, manifest: Mapping[str, Any]
) -> tuple[
    dict[str, bytes],
    list[dict[str, Any]],
    bytes,
]:
    inventory_path = raw_dir / "raw-inventory.json"
    require(
        inventory_path.is_file() and not inventory_path.is_symlink(),
        "inventory: raw-inventory.json is missing or a symlink",
    )
    inventory_bytes = inventory_path.read_bytes()
    inventory = decode_json(inventory_bytes, "raw-inventory.json")
    require(isinstance(inventory, dict), "inventory: root is not an object")
    require(
        set(inventory)
        == {"schema_version", "experiment", "files", "inventory_digest"},
        "inventory: top-level key set differs",
    )
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "inventory: schema or campaign identity differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list) and files, "inventory: file list is absent")
    expected_paths = _expected_inventory_paths(manifest)
    payloads: dict[str, bytes] = {}
    seen: set[str] = set()
    for index, entry in enumerate(files):
        label = f"inventory/files/{index}"
        require(isinstance(entry, dict), f"{label}: entry is not an object")
        require(
            set(entry) == {"path", "sha256", "bytes", "records"},
            f"{label}: key set differs",
        )
        relative = _safe_relative(entry.get("path"), f"{label}/path")
        name = relative.as_posix()
        require(name not in seen, f"{label}: duplicate path {name}")
        seen.add(name)
        path = raw_dir / relative
        require(
            path.is_file() and not path.is_symlink(),
            f"{label}: raw file is missing or a symlink: {name}",
        )
        payload = path.read_bytes()
        require(
            entry.get("bytes") == len(payload)
            and entry.get("sha256") == sha256_bytes(payload),
            f"{label}: raw file hash or size differs: {name}",
        )
        if entry.get("records") is not None:
            require(
                _integer(entry["records"], f"{label}/records", 1)
                == len(decode_jsonl(payload, name)),
                f"{label}: JSONL record count differs: {name}",
            )
        payloads[name] = payload
    require(
        seen == expected_paths,
        "inventory: listed file set differs from the sealed schedule",
    )
    observed = {
        path.relative_to(raw_dir).as_posix()
        for root_name in ("raw", "environment")
        for path in (raw_dir / root_name).rglob("*")
        if path.is_file()
    }
    require(
        observed == expected_paths,
        "inventory: on-disk raw/environment file set differs",
    )
    require(
        inventory.get("inventory_digest")
        == sha256_bytes(canonical_bytes(files)),
        "inventory: aggregate digest differs",
    )
    manifest_inventory = manifest.get("raw_inventory")
    require(
        isinstance(manifest_inventory, dict)
        and set(manifest_inventory)
        == {"path", "sha256", "inventory_digest", "files"}
        and manifest_inventory.get("path") == "raw-inventory.json"
        and manifest_inventory.get("sha256")
        == sha256_bytes(inventory_bytes)
        and manifest_inventory.get("inventory_digest")
        == inventory["inventory_digest"]
        and manifest_inventory.get("files") == len(files),
        "inventory: manifest identity does not match raw-inventory.json",
    )
    return payloads, files, inventory_bytes


def validate_preflight(
    manifest: Mapping[str, Any],
    payloads: Mapping[str, bytes],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    payload = payloads.get("environment/clock-preflight.json")
    require(payload is not None, "preflight: sealed payload is missing")
    envelope = decode_json(payload, "environment/clock-preflight.json")
    require(isinstance(envelope, dict), "preflight: envelope is not an object")
    preflight = manifest["clock_preflight"]
    digest = sha256_bytes(payload)
    require(
        preflight.get("status") == "PASS"
        and preflight.get("validation_reasons") == []
        and preflight.get("source_sha256") == digest
        and preflight.get("sealed_copy_sha256") == digest
        and preflight.get("source_bytes") == len(payload),
        "preflight: manifest/hash/status evidence differs",
    )
    require(
        envelope.get("schema_version") == 1
        and envelope.get("record_type") == preflight.get("accepted_type")
        and envelope.get("status") == "PASS"
        and envelope.get("validation_reasons") == [],
        "preflight: sealed envelope is not PASS",
    )
    records = envelope.get("records")
    require(isinstance(records, list), "preflight: records are absent")
    platform_path = frozen.resolve_repo_path(str(config["platform_profile"]))
    platform = decode_json(platform_path.read_bytes(), str(platform_path))
    require(isinstance(platform, dict), "preflight: platform is not an object")
    require(
        envelope.get("platform_profile_sha256")
        == sha256_bytes(canonical_bytes(platform)),
        "preflight: platform profile digest differs",
    )
    launches = manifest.get("launches")
    require(
        isinstance(launches, list) and launches,
        "preflight: launch log is absent",
    )
    first_launch = min(
        _integer(
            launch.get("started_at_monotonic_ns"),
            "preflight/first_launch_monotonic_ns",
        )
        for launch in launches
        if isinstance(launch, dict)
    )
    reasons = frozen.validate_clock_preflight(
        records,
        contract=platform.get("evidence_clock_contract"),
        first_sample_monotonic_ns=first_launch,
    )
    require(reasons == [], f"preflight: validation failed: {reasons}")
    environment_payload = payloads.get("environment/environment.json")
    require(environment_payload is not None, "environment: payload is missing")
    environment = decode_json(
        environment_payload, "environment/environment.json"
    )
    require(isinstance(environment, dict), "environment: root is not an object")
    require(
        environment.get("boot_id_sha256") == envelope.get("boot_id_sha256"),
        "preflight: boot identity differs from campaign environment",
    )
    return {
        "record_type": envelope["record_type"],
        "status": "PASS",
        "sha256": digest,
        "boot_id_sha256": envelope.get("boot_id_sha256"),
        "captured_at_utc": envelope.get("captured_at_utc"),
        "platform_profile_sha256": envelope.get("platform_profile_sha256"),
    }


def _task_maps(
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    schedule = manifest["schedule"]
    launches = manifest["launches"]
    require(
        isinstance(schedule, list)
        and isinstance(launches, list)
        and len(schedule) == len(launches) == 21,
        "launch metadata: schedule/log cardinality differs",
    )
    tasks: dict[str, Mapping[str, Any]] = {}
    logs: dict[str, Mapping[str, Any]] = {}
    for task, launch in zip(schedule, launches, strict=True):
        require(
            isinstance(task, dict) and isinstance(launch, dict),
            "launch metadata: task or launch is not an object",
        )
        task_id = task.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id not in tasks
            and launch.get("task_id") == task_id,
            "launch metadata: task identity is duplicated or drifts",
        )
        require(
            launch.get("status") == "completed"
            and launch.get("return_code") == 0
            and launch.get("schedule_index") == task.get("schedule_index")
            and launch.get("argv") == task.get("argv"),
            f"launch metadata: execution differs for {task_id}",
        )
        tasks[task_id] = task
        logs[task_id] = launch
    return tasks, logs


def launch_order_metadata(
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    tasks, logs = _task_maps(manifest)
    by_role: dict[str, list[dict[str, Any]]] = {}
    for role in ("timed", "correctness_replay"):
        blocks: list[dict[str, Any]] = []
        for block_index in range(BLOCK_COUNT):
            block_tasks = sorted(
                (
                    task
                    for task in tasks.values()
                    if task.get("role") == role
                    and task.get("block_index") == block_index
                ),
                key=lambda task: _integer(
                    task.get("pair_position"), "pair_position"
                ),
            )
            expected_order = config["crossed_variant_order"][block_index]
            require(
                len(block_tasks) == 2
                and [task.get("variant") for task in block_tasks]
                == expected_order
                and [task.get("pair_position") for task in block_tasks]
                == [0, 1],
                f"launch metadata: {role}/block-{block_index:02d} "
                "is not the declared crossed pair",
            )
            launches: list[dict[str, Any]] = []
            previous_completed: int | None = None
            for task in block_tasks:
                task_id = str(task["task_id"])
                launch = logs[task_id]
                started = _integer(
                    launch.get("started_at_monotonic_ns"),
                    f"{task_id}/started_at_monotonic_ns",
                )
                completed = _integer(
                    launch.get("completed_at_monotonic_ns"),
                    f"{task_id}/completed_at_monotonic_ns",
                )
                require(
                    completed >= started
                    and (
                        previous_completed is None
                        or started >= previous_completed
                    ),
                    f"launch metadata: {task_id} overlaps or runs backward",
                )
                previous_completed = completed
                argv = task.get("argv")
                require(isinstance(argv, list), f"{task_id}: argv is absent")
                launches.append(
                    {
                        "task_id": task_id,
                        "schedule_index": task["schedule_index"],
                        "pair_position": task["pair_position"],
                        "variant": task["variant"],
                        "seed": task["seed"],
                        "argv": argv,
                        "argv_sha256": sha256_bytes(canonical_bytes(argv)),
                        "started_at_utc": launch.get("started_at_utc"),
                        "completed_at_utc": launch.get("completed_at_utc"),
                        "started_at_monotonic_ns": started,
                        "completed_at_monotonic_ns": completed,
                        "duration_ns": launch.get("duration_ns"),
                    }
                )
            blocks.append(
                {
                    "block_index": block_index,
                    "pair_id": block_tasks[0].get("pair_id"),
                    "declared_variant_order": expected_order,
                    "launches": launches,
                }
            )
        by_role[role] = blocks
    return {
        "crossing_status": "auditable",
        "timed_on_first_blocks": [0, 2, 4],
        "timed_off_first_blocks": [1, 3],
        "roles": by_role,
    }


def index_timed_rows(
    payloads: Mapping[str, bytes],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[
    dict[tuple[int, str, str, str, int], Mapping[str, Any]],
    dict[str, Any],
]:
    tasks, _logs = _task_maps(manifest)
    timed_tasks = sorted(
        (task for task in tasks.values() if task.get("role") == "timed"),
        key=lambda task: int(task["schedule_index"]),
    )
    require(len(timed_tasks) == 10, "timed data: expected ten launches")
    indexed: dict[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ] = {}
    finalize_count = 0
    false_zero_events = 0
    for task in timed_tasks:
        task_id = str(task["task_id"])
        relative = _safe_relative(
            task.get("stdout_path"), f"{task_id}/stdout_path"
        ).as_posix()
        payload = payloads.get(relative)
        require(payload is not None, f"timed data: missing {relative}")
        frozen.validate_jsonl_output(payload, config, task)
        rows = decode_jsonl(payload, relative)
        require(
            len(rows) == len(DENSITIES) * len(BACKENDS) * 101,
            f"timed data: {task_id} does not contain 808 records",
        )
        block = _integer(task.get("block_index"), f"{task_id}/block_index")
        variant = task.get("variant")
        require(variant in VARIANTS, f"{task_id}: invalid variant")
        for row_number, row in enumerate(rows, start=1):
            label = f"{relative}:{row_number}"
            record_type = row.get("record_type")
            require(
                record_type in {"cuda_gate_raw", "cuda_gate_finalize"},
                f"{label}: timed launch contains unexpected record type",
            )
            require(
                row.get("structural_false_zero_events") == 0,
                f"{label}: structural false-zero event observed",
            )
            false_zero_events += _integer(
                row["structural_false_zero_events"],
                f"{label}/structural_false_zero_events",
            )
            if record_type == "cuda_gate_finalize":
                finalize_count += 1
                continue
            density = _density_key(row.get("requested_block_density"))
            backend = row.get("backend")
            require(backend in BACKENDS, f"{label}: backend differs")
            iteration = _integer(row.get("iteration"), f"{label}/iteration")
            require(
                iteration < MEASURED_ITERATIONS,
                f"{label}: iteration is outside [0,99]",
            )
            _finite(row.get("elapsed_ns"), f"{label}/elapsed_ns", 1.0)
            key = (block, str(variant), density, str(backend), iteration)
            require(key not in indexed, f"{label}: duplicate timed cell")
            indexed[key] = row
    expected_raw = (
        BLOCK_COUNT
        * len(VARIANTS)
        * len(DENSITIES)
        * len(BACKENDS)
        * MEASURED_ITERATIONS
    )
    expected_finalize = (
        BLOCK_COUNT * len(VARIANTS) * len(DENSITIES) * len(BACKENDS)
    )
    require(
        len(indexed) == expected_raw and finalize_count == expected_finalize,
        "timed data: incomplete raw/finalize cell coverage",
    )
    for block in range(BLOCK_COUNT):
        for density in DENSITIES:
            density_id = format(density, ".12g")
            for iteration in range(MEASURED_ITERATIONS):
                reference: dict[str, Any] | None = None
                for variant in VARIANTS:
                    for backend in BACKENDS:
                        key = (block, variant, density_id, backend, iteration)
                        require(key in indexed, f"timed data: missing cell {key}")
                        identity = {
                            field: indexed[key].get(field)
                            for field in PAIR_IDENTITY_FIELDS
                        }
                        if reference is None:
                            reference = identity
                        require(
                            identity == reference,
                            f"timed data: semantic pairing differs at {key}",
                        )
    return indexed, {
        "timed_rows_validated": len(indexed),
        "finalize_rows_validated": finalize_count,
        "structural_false_zero_events": false_zero_events,
    }


def _range(values: Sequence[float]) -> dict[str, float]:
    require(bool(values), "range input is empty")
    checked = [
        _finite(value, "range value")
        for value in values
    ]
    return {"minimum": min(checked), "maximum": max(checked)}


def _unique_values(
    rows: Sequence[Mapping[str, Any]], field: str
) -> list[Any]:
    values = {canonical_bytes(row.get(field)): row.get(field) for row in rows}
    return [values[key] for key in sorted(values)]


def support_evidence(
    indexed: Mapping[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for density in DENSITIES:
        density_id = format(density, ".12g")
        contexts: dict[str, Any] = {}
        for variant in VARIANTS:
            for backend in BACKENDS:
                rows = [
                    indexed[(block, variant, density_id, backend, iteration)]
                    for block in range(BLOCK_COUNT)
                    for iteration in range(MEASURED_ITERATIONS)
                ]
                label = f"{variant}/{backend}"
                contexts[label] = {
                    "timed_rows": len(rows),
                    "input_active_blocks": _unique_values(
                        rows, "input_active_blocks"
                    ),
                    "active_blocks": _unique_values(rows, "active_blocks"),
                    "candidate_blocks": _unique_values(
                        rows, "candidate_blocks"
                    ),
                    "trace_input_active_blocks": _unique_values(
                        rows, "trace_input_active_blocks"
                    ),
                    "active_block_ratio": _unique_values(
                        rows, "active_block_ratio"
                    ),
                    "realized_output_block_density": _unique_values(
                        rows, "realized_output_block_density"
                    ),
                    "representation_block_density": _unique_values(
                        rows, "representation_block_density"
                    ),
                    "support_proof": _unique_values(rows, "support_proof"),
                    "data_motion": _unique_values(rows, "data_motion"),
                    "finiteness_scans": sum(
                        int(
                            row.get("finiteness_certificate_scanned")
                            is True
                        )
                        for row in rows
                    ),
                    "fast_path_commits": sum(
                        _integer(
                            row.get(
                                "external_diagonal_support_fast_path_commits"
                            ),
                            f"{label}/fast_path_commits",
                        )
                        for row in rows
                    ),
                    "structural_zero_decisions": sum(
                        _integer(
                            row.get("structural_zero_decisions"),
                            f"{label}/structural_zero_decisions",
                        )
                        for row in rows
                    ),
                    "structural_false_zero_events": sum(
                        _integer(
                            row.get("structural_false_zero_events"),
                            f"{label}/structural_false_zero_events",
                        )
                        for row in rows
                    ),
                }
        result[density_id] = {
            "requested_block_density": density,
            "logical_blocks": 1 << (22 - 12),
            "amplitudes_per_block": 1 << 12,
            "contexts": contexts,
        }
    return result


def _counter_from_rows(
    rows: Sequence[Mapping[str, Any]], field: str, label: str
) -> dict[str, float]:
    return counter_percentiles(
        [
            float(_integer(row.get(field), f"{label}/{field}"))
            for row in rows
        ]
    )


def _memory_comparison(
    dense: Mapping[str, float], sparse: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for percentile in ("p50", "p99"):
        dense_value = float(dense[percentile])
        sparse_value = float(sparse[percentile])
        require(
            dense_value > 0.0 and sparse_value > 0.0,
            "memory comparison requires positive byte observations",
        )
        result[percentile] = {
            "dense_bytes": dense_value,
            "sparse_bytes": sparse_value,
            "bytes_saved": dense_value - sparse_value,
            "reduction_fraction": 1.0 - sparse_value / dense_value,
            "dense_over_sparse_ratio": dense_value / sparse_value,
        }
    return result


def resource_evidence_for_density(
    indexed: Mapping[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ],
    density_id: str,
) -> dict[str, Any]:
    """Report only raw-observed allocation, work, and byte counters."""

    contexts: dict[str, Any] = {}
    context_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for variant in VARIANTS:
        for backend in BACKENDS:
            rows = [
                indexed[(block, variant, density_id, backend, iteration)]
                for block in range(BLOCK_COUNT)
                for iteration in range(MEASURED_ITERATIONS)
            ]
            context_rows[(variant, backend)] = rows
            label = f"{density_id}/{variant}/{backend}"
            payload_exact_values = _unique_values(
                rows, "payload_traffic_exact"
            )
            require(
                payload_exact_values in ([False], [True]),
                f"{label}: payload exactness flag differs",
            )
            metadata = {
                field: {
                    "availability": "unavailable_for_actual_traffic_claims",
                    **_counter_from_rows(rows, field, label),
                    "reason": (
                        "the v3 raw counter is zero and carries no exactness "
                        "certificate; actual metadata traffic was not measured"
                    ),
                }
                for field in (
                    "metadata_bytes_read",
                    "metadata_bytes_written",
                )
            }
            raw_payload = {
                field: _counter_from_rows(rows, field, label)
                for field in (
                    "payload_bytes_read",
                    "payload_bytes_written",
                )
            }
            contexts[f"{variant}/{backend}"] = {
                "samples": len(rows),
                "allocation_bytes": {
                    "current_allocated_bytes": _counter_from_rows(
                        rows, "current_allocated_bytes", label
                    ),
                    "peak_allocated_bytes": _counter_from_rows(
                        rows, "peak_allocated_bytes", label
                    ),
                },
                "work_counters": {
                    field: _counter_from_rows(rows, field, label)
                    for field in (
                        "candidate_blocks",
                        "candidate_orbits",
                        "eligible_orbits",
                        "skipped_zero_orbits",
                        "structural_zero_decisions",
                    )
                },
                "scan_evidence": {
                    "finiteness_certificate_scans": sum(
                        int(
                            row.get("finiteness_certificate_scanned")
                            is True
                        )
                        for row in rows
                    ),
                    "finiteness_preconditions": _unique_values(
                        rows, "finiteness_precondition"
                    ),
                    "scan_bytes": {
                        "availability": "unavailable",
                        "reason": (
                            "no dedicated finiteness-scan byte counter is "
                            "present in the v3 raw schema"
                        ),
                    },
                    "scan_elapsed_ns": {
                        "availability": "unavailable",
                        "reason": (
                            "the runtime scan is included in elapsed_ns but "
                            "has no separately reported timer"
                        ),
                    },
                },
                "metadata_byte_counters": metadata,
                "payload_byte_counters": {
                    "availability": (
                        "exact"
                        if payload_exact_values == [True]
                        else "unavailable_for_exact_byte_claims"
                    ),
                    "payload_traffic_exact": payload_exact_values[0],
                    "raw_reported_counters": raw_payload,
                    "reason": (
                        None
                        if payload_exact_values == [True]
                        else (
                            "payload_traffic_exact is false; reported zeros "
                            "must not be interpreted as zero data movement"
                        )
                    ),
                },
            }
    reduction: dict[str, Any] = {}
    for variant in VARIANTS:
        dense_memory = contexts[f"{variant}/{DENSE_BACKEND}"][
            "allocation_bytes"
        ]
        sparse_memory = contexts[f"{variant}/{SPARSE_BACKEND}"][
            "allocation_bytes"
        ]
        reduction[variant] = {
            "persistent_current_allocated_bytes": _memory_comparison(
                dense_memory["current_allocated_bytes"],
                sparse_memory["current_allocated_bytes"],
            ),
            "peak_allocated_bytes": _memory_comparison(
                dense_memory["peak_allocated_bytes"],
                sparse_memory["peak_allocated_bytes"],
            ),
            "interpretation": (
                "negative bytes_saved or reduction_fraction means sparse "
                "used more memory than the same-variant dense control"
            ),
        }
    return {
        "contexts": contexts,
        "sparse_memory_reduction_vs_same_variant_dense": reduction,
        "compute_skip_accounting": {
            "available_raw_proxies": [
                "candidate_blocks",
                "candidate_orbits",
                "eligible_orbits",
                "skipped_zero_orbits",
                "structural_zero_decisions",
                "finiteness_certificate_scans",
                "fast_path_commits",
                "support_proof",
            ],
            "exact_skipped_arithmetic_operations": {
                "availability": "unavailable",
                "reason": (
                    "the v3 raw schema has no executed/skipped FLOP or "
                    "amplitude-operation counter"
                ),
            },
            "allocation_scope": (
                "backend-reported current/peak allocated bytes; not process "
                "RSS, CUDA-context memory, or system-wide GPU memory"
            ),
        },
        "no_estimated_byte_metrics": True,
    }


def analyze_replays(
    payloads: Mapping[str, bytes],
    manifest: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    tasks, _logs = _task_maps(manifest)
    replay_tasks = sorted(
        (
            task
            for task in tasks.values()
            if task.get("role") == "correctness_replay"
        ),
        key=lambda task: int(task["schedule_index"]),
    )
    require(len(replay_tasks) == 10, "replay: expected ten launches")
    differential: dict[tuple[int, str, str], Mapping[str, Any]] = {}
    final_digests: dict[tuple[int, str, str, str], str] = {}
    false_zero_events = 0
    structural_records = 0
    for task in replay_tasks:
        task_id = str(task["task_id"])
        relative = _safe_relative(
            task.get("stdout_path"), f"{task_id}/stdout_path"
        ).as_posix()
        payload = payloads.get(relative)
        require(payload is not None, f"replay: missing {relative}")
        frozen.validate_jsonl_output(payload, config, task)
        rows = decode_jsonl(payload, relative)
        require(len(rows) == 20, f"replay: {task_id} must contain 20 rows")
        block = _integer(task.get("block_index"), f"{task_id}/block_index")
        variant = str(task.get("variant"))
        for row_number, row in enumerate(rows, start=1):
            label = f"{relative}:{row_number}"
            record_type = row.get("record_type")
            density = _density_key(row.get("requested_block_density"))
            if record_type in {"cuda_gate_raw", "cuda_gate_finalize"}:
                structural_records += 1
                events = _integer(
                    row.get("structural_false_zero_events"),
                    f"{label}/structural_false_zero_events",
                )
                require(events == 0, f"{label}: false-zero event observed")
                false_zero_events += events
            if record_type == "cuda_gate_finalize":
                backend = row.get("backend")
                require(backend in BACKENDS, f"{label}: backend differs")
                digest = row.get("final_state_digest")
                require(
                    isinstance(digest, str) and digest.startswith("fnv1a64:"),
                    f"{label}: final-state digest is missing",
                )
                key = (block, variant, density, str(backend))
                require(key not in final_digests, f"{label}: duplicate digest")
                final_digests[key] = digest
            elif record_type == "cuda_gate_differential":
                key = (block, variant, density)
                require(
                    key not in differential,
                    f"{label}: duplicate numerical differential",
                )
                require(
                    row.get("accuracy_pass") is True
                    and row.get("finite") is True
                    and row.get("shape_match") is True
                    and row.get("semantic_identity_match") is True,
                    f"{label}: numerical replay contract failed",
                )
                for field in REPLAY_RANGE_FIELDS:
                    _finite(row.get(field), f"{label}/{field}")
                differential[key] = row
    require(
        len(differential) == BLOCK_COUNT * len(VARIANTS) * len(DENSITIES)
        and len(final_digests)
        == BLOCK_COUNT * len(VARIANTS) * len(DENSITIES) * len(BACKENDS),
        "replay: incomplete numerical or digest cell coverage",
    )
    digest_pairs = 0
    for block in range(BLOCK_COUNT):
        for density in DENSITIES:
            density_id = format(density, ".12g")
            for backend in BACKENDS:
                require(
                    final_digests[(block, "on", density_id, backend)]
                    == final_digests[(block, "off", density_id, backend)],
                    "replay: fast-path on/off final-state digest differs",
                )
                digest_pairs += 1
    ranges = {
        field: _range([float(row[field]) for row in differential.values()])
        for field in REPLAY_RANGE_FIELDS
    }
    digest_manifest = {
        (
            f"block-{block:02d}/density-{density_id}/{backend}"
        ): final_digests[(block, "on", density_id, backend)]
        for block in range(BLOCK_COUNT)
        for density_id in (format(value, ".12g") for value in DENSITIES)
        for backend in BACKENDS
    }
    return {
        "status": "PASS",
        "accuracy_contract": "full_state_dense_differential_v1",
        "differential_records": len(differential),
        "metric_ranges": ranges,
        "all_accuracy_pass": True,
        "all_finite_shape_and_semantic_identity_pass": True,
        "fast_on_off_bit_identical_pairs": digest_pairs,
        "fast_on_off_final_state_digest_manifest_sha256": sha256_bytes(
            canonical_bytes(digest_manifest)
        ),
        "structural_records_validated": structural_records,
        "structural_false_zero_events": false_zero_events,
    }


def density_statistics(
    indexed: Mapping[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ]
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for density in DENSITIES:
        density_id = format(density, ".12g")
        blocks: list[dict[str, Any]] = []
        off_over_on: list[float] = []
        dense_over_on: list[float] = []
        for block in range(BLOCK_COUNT):
            latency: dict[str, dict[str, dict[str, float]]] = {}
            for variant in VARIANTS:
                latency[variant] = {}
                for backend in BACKENDS:
                    values = [
                        _finite(
                            indexed[
                                (
                                    block,
                                    variant,
                                    density_id,
                                    backend,
                                    iteration,
                                )
                            ].get("elapsed_ns"),
                            "elapsed_ns",
                            1.0,
                        )
                        for iteration in range(MEASURED_ITERATIONS)
                    ]
                    latency[variant][backend] = latency_percentiles(values)
            on_sparse = latency["on"][SPARSE_BACKEND]["p50"]
            off_sparse = latency["off"][SPARSE_BACKEND]["p50"]
            on_dense = latency["on"][DENSE_BACKEND]["p50"]
            off_on_ratio = off_sparse / on_sparse
            dense_on_ratio = on_dense / on_sparse
            off_over_on.append(off_on_ratio)
            dense_over_on.append(dense_on_ratio)
            blocks.append(
                {
                    "block_index": block,
                    "latency_ns": latency,
                    "sparse_off_over_sparse_on_p50_ratio": off_on_ratio,
                    "dense_cuquantum_on_over_sparse_on_p50_ratio": (
                        dense_on_ratio
                    ),
                }
            )
        results.append(
            {
                "requested_block_density": density,
                "input_active_blocks": int(density * 1024),
                "memory_and_work_evidence": resource_evidence_for_density(
                    indexed, density_id
                ),
                "blocks": blocks,
                "sparse_off_over_sparse_on": {
                    "ratio_direction": (
                        "block_sparse_cuda_off_p50_ns_over_"
                        "block_sparse_cuda_on_p50_ns"
                    ),
                    "geometric_mean": geometric_mean(off_over_on),
                    "bootstrap_95_percent_ci": (
                        paired_bootstrap_geomean_ci(off_over_on)
                    ),
                },
                "dense_cuquantum_on_over_sparse_on": {
                    "ratio_direction": (
                        "dense_cuquantum_on_p50_ns_over_"
                        "block_sparse_cuda_on_p50_ns"
                    ),
                    "geometric_mean": geometric_mean(dense_over_on),
                    "bootstrap_95_percent_ci": (
                        paired_bootstrap_geomean_ci(dense_over_on)
                    ),
                },
            }
        )
    return results


def _source_directory(raw_dir: pathlib.Path) -> str:
    if raw_dir.is_relative_to(ROOT):
        return raw_dir.relative_to(ROOT).as_posix()
    return raw_dir.name


def _guard_unchanged(
    raw_dir: pathlib.Path,
    manifest_bytes: bytes,
    inventory_bytes: bytes,
    inventory_entries: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    processor_sha256: str,
) -> None:
    require(
        (raw_dir / "manifest.json").read_bytes() == manifest_bytes,
        "source guard: manifest changed during processing",
    )
    require(
        (raw_dir / "raw-inventory.json").read_bytes() == inventory_bytes,
        "source guard: inventory changed during processing",
    )
    for entry in inventory_entries:
        relative = _safe_relative(entry.get("path"), "source guard/path")
        require(
            sha256_file(raw_dir / relative) == entry.get("sha256"),
            f"source guard: raw file changed: {relative}",
        )
    for name in ("config", "platform_profile", "runner", "binary"):
        _artifact_path(manifest, name)
    require(
        sha256_file(pathlib.Path(__file__).resolve()) == processor_sha256,
        "source guard: processor changed during processing",
    )


def summarize(raw_dir: pathlib.Path) -> dict[str, Any]:
    supplied = raw_dir
    require(
        supplied.is_dir() and not supplied.is_symlink(),
        f"raw run directory is missing or a symlink: {supplied}",
    )
    raw_dir = supplied.resolve()
    manifest_path = raw_dir / "manifest.json"
    require(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        "manifest.json is missing or a symlink",
    )
    processor_path = pathlib.Path(__file__).resolve()
    processor_sha = sha256_file(processor_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = decode_json(manifest_bytes, "manifest.json")
    require(isinstance(manifest, dict), "manifest: root is not an object")
    validate_exploratory_manifest(manifest)

    # Re-run the frozen runner's complete seal, launch, schema, replay, and
    # artifact validation before performing an independent inventory pass.
    try:
        verified_manifest = frozen.verify_sealed_run(raw_dir)
    except (frozen.CampaignError, OSError, ValueError) as error:
        raise ProcessorError(f"frozen verifier rejected campaign: {error}") from error
    require(
        verified_manifest == manifest,
        "frozen verifier returned a different manifest",
    )

    for name in ("config", "platform_profile", "runner", "binary"):
        _artifact_path(manifest, name)
    config_path = _artifact_path(manifest, "config")
    config = frozen.load_config(config_path)
    payloads, inventory_entries, inventory_bytes = (
        load_and_verify_inventory(raw_dir, manifest)
    )
    preflight = validate_preflight(manifest, payloads, config)
    order = launch_order_metadata(manifest, config)
    indexed, timed_audit = index_timed_rows(payloads, manifest, config)
    replay = analyze_replays(payloads, manifest, config)
    support = support_evidence(indexed)
    densities = density_statistics(indexed)

    environment = decode_json(
        payloads["environment/environment.json"],
        "environment/environment.json",
    )
    require(isinstance(environment, dict), "environment: root differs")
    source = environment.get("source")
    require(isinstance(source, dict), "environment: source identity is absent")
    false_zero_total = (
        timed_audit["structural_false_zero_events"]
        + replay["structural_false_zero_events"]
    )
    require(false_zero_total == 0, "campaign: false-zero event observed")
    processor_relative = processor_path.relative_to(ROOT).as_posix()
    inventory = decode_json(inventory_bytes, "raw-inventory.json")
    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "status": "PASS",
        "qualification": {
            "classification": "exploratory_only",
            "promotion_eligible": False,
            "manifest_reasons": manifest["qualification_reasons"],
            "source_git_dirty": source.get("git_dirty"),
            "caveat": (
                "The clock preflight passed, but no trusted telemetry was "
                "sampled and joined during benchmark launches.  The source "
                "worktree was dirty and the campaign covers one FP32 external "
                "RZ microbenchmark only.  These results are not eligible for "
                "paper-headline, production, or Perlmutter promotion claims."
            ),
        },
        "protocol": {
            "paired_measurement_blocks": BLOCK_COUNT,
            "warmup_iterations_per_context": WARMUP_ITERATIONS,
            "measured_iterations_per_context": MEASURED_ITERATIONS,
            "densities": list(DENSITIES),
            "timing_scope": "host_wall_Backend::ApplyGate",
            "statistical_unit": "crossed_process_launch_block_p50",
            "latency_percentiles": ["p50", "p99", "p99_9"],
            "point_estimator": (
                "geometric_mean_of_five_paired_block_p50_ratios"
            ),
            "interval_estimator": (
                "exhaustive_5_power_5_paired_bootstrap_percentile_type7"
            ),
        },
        "domain": {
            "device": manifest["campaign_validation"]["provenance"]["device"],
            "precision": config["precision"],
            "qubits": config["qubits"],
            "block_bits": config["block_bits"],
            "gate": config["gate"],
            "target": config["target"],
            "target_locality": "external",
            "dense_backend": DENSE_BACKEND,
            "sparse_backend": SPARSE_BACKEND,
        },
        "launch_order": order,
        "timed_mechanism_audit": {
            **timed_audit,
            "active_support_evidence": support,
        },
        "correctness_replay": replay,
        "structural_false_zero_events_total": false_zero_total,
        "densities": densities,
        "source_directory": _source_directory(raw_dir),
        "evidence_hashes": {
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "raw_inventory_file_sha256": sha256_bytes(inventory_bytes),
            "raw_inventory_digest": inventory["inventory_digest"],
            "raw_file_count": len(inventory_entries),
            "clock_preflight_sha256": preflight["sha256"],
            "config_sha256": manifest["config"]["sha256"],
            "platform_profile_sha256": manifest["platform_profile"]["sha256"],
            "frozen_runner_sha256": manifest["runner"]["sha256"],
            "binary_sha256": manifest["binary"]["sha256"],
            "build_digest": manifest["build_digest"],
            "processor_sha256": {processor_relative: processor_sha},
            "processor_aggregate_sha256": sha256_bytes(
                canonical_bytes({processor_relative: processor_sha})
            ),
        },
        "raw_inventory": inventory_entries,
    }
    _guard_unchanged(
        raw_dir,
        manifest_bytes,
        inventory_bytes,
        inventory_entries,
        manifest,
        processor_sha,
    )
    return result


def _fsync_directory(path: pathlib.Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json_new(path: pathlib.Path, value: Any) -> None:
    """Atomically publish canonical JSON without replacing any existing name."""

    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output target: {path}")
    require(not path.exists(), f"refusing to replace output file: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ProcessorError(
                f"refusing to replace output file: {path}"
            ) from error
        temporary.unlink()
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_summary(
    raw_dir: pathlib.Path, output: pathlib.Path
) -> dict[str, Any]:
    require(
        raw_dir.is_dir() and not raw_dir.is_symlink(),
        f"raw run directory is missing or a symlink: {raw_dir}",
    )
    resolved_raw = raw_dir.resolve()
    resolved_output = output.resolve()
    require(
        not resolved_output.is_relative_to(resolved_raw),
        "refusing to write processed output inside the raw run directory",
    )
    result = summarize(raw_dir)
    atomic_write_json_new(resolved_output, result)
    return result


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    output = arguments.output.resolve()
    write_summary(arguments.raw_dir, output)
    print(output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ProcessorError, frozen.CampaignError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
