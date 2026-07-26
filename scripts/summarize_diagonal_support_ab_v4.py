#!/usr/bin/env python3
"""Fail-closed statistical processor for sealed V4 q22 production runs.

The sealed run's own V4 verifier is executed before the processor trusts or
summarizes any manifest field.  The processor then independently rechecks the
exhaustive inventory, crossed launch pairing, timed/replay cardinality,
backend-owned requested-capacity memory scopes, and telemetry coverage.

The statistical unit is one crossed process-launch block.  Each density
reports P50/P99/P99.9 over exactly 100 timed gates per context.  Point
estimates are geometric means of five paired block-P50 ratios, with the same
deterministic exhaustive 5**5 paired percentile interval used by V3.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from typing import Any


sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
KIND = "sparseq.diagonal-support-ab.v4.paired-block-summary"
EXPERIMENT = "jetson-diagonal-support-runtime-scan-ab-v4"
BLOCK_COUNT = 5
MEASURED_ITERATIONS = 100
WARMUP_ITERATIONS = 10
DENSITIES = (1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0)
VARIANTS = ("on", "off")
BACKENDS = ("dense_cuquantum", "block_sparse_cuda")
DENSE_BACKEND = "dense_cuquantum"
SPARSE_BACKEND = "block_sparse_cuda"
MEMORY_SCOPE = (
    "backend_owned_requested_capacity_excluding_cuda_allocator_pool_reservation"
)
MEMPOOL_SCOPE = "process_global_not_backend_attributable"
INVENTORIED_ROOTS = ("artifacts", "environment", "raw", "telemetry", "failed")
EXPECTED_MANIFEST_KEYS = {
    "active_task_id",
    "artifacts",
    "campaign_validation",
    "completed_at_monotonic_ns",
    "completed_at_utc",
    "environment",
    "execution_mode",
    "experiment",
    "failure",
    "hardware_telemetry_qualification",
    "launch_timeout_seconds",
    "launches",
    "monotonic_clock",
    "partial_file_inventory",
    "phase",
    "preflight_input",
    "preflight_validation",
    "promotion_decision",
    "run_inventory",
    "schedule",
    "schedule_sha256",
    "schema_version",
    "source_cleanliness",
    "started_at_monotonic_ns",
    "started_at_utc",
    "state_identity",
    "status",
    "telemetry",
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
REPLAY_METRICS = (
    "relative_l2",
    "dense_norm",
    "sparse_norm",
    "dense_norm_drift",
    "sparse_norm_drift",
    "squared_fidelity",
    "infidelity",
)


class ProcessorError(ValueError):
    """The sealed evidence or requested output violates the V4 contract."""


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
    for number, line in enumerate(text.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{number}: blank JSONL row")
        row = decode_json(line.encode("utf-8"), f"{label}:{number}")
        require(isinstance(row, dict), f"{label}:{number}: row is not an object")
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


def value_digest(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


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
    require(0.0 <= probability <= 1.0, "invalid percentile probability")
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


def distribution(values: Sequence[float], expected: int | None = None) -> dict[str, Any]:
    if expected is not None:
        require(
            len(values) == expected,
            f"distribution requires exactly {expected} observations",
        )
    require(bool(values), "distribution input is empty")
    checked = [_finite(value, "distribution value") for value in values]
    return {
        "samples": len(checked),
        "p50": percentile_type7(checked, 0.50),
        "p99": percentile_type7(checked, 0.99),
        "p99_9": percentile_type7(checked, 0.999),
        "minimum": min(checked),
        "maximum": max(checked),
    }


def geometric_mean(values: Iterable[float]) -> float:
    checked = [float(value) for value in values]
    require(
        bool(checked)
        and all(math.isfinite(value) and value > 0.0 for value in checked),
        "geometric mean requires positive finite values",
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


def invoke_frozen_verifier(run_dir: pathlib.Path) -> dict[str, Any]:
    """Invoke the run-internal verifier before reading the manifest."""

    internal = (
        run_dir / "artifacts/scripts/run_diagonal_support_ab_v4.py"
    )
    repository = ROOT / "scripts/run_diagonal_support_ab_v4.py"
    if internal.is_file() and not internal.is_symlink():
        selected = "run_internal"
        runner = internal
        runner_label = "artifacts/scripts/run_diagonal_support_ab_v4.py"
    else:
        selected = "repository"
        runner = repository
        runner_label = "scripts/run_diagonal_support_ab_v4.py"
    require(
        runner.is_file() and not runner.is_symlink(),
        "V4 verifier source is missing or a symlink",
    )
    runner_sha = sha256_file(runner)
    command = [
        sys.executable,
        "-B",
        str(runner),
        "--verify-run",
        str(run_dir),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=run_dir.parent,
            check=False,
            capture_output=True,
            timeout=300.0,
            env={
                "LC_ALL": "C",
                "LANG": "C",
                "PATH": "/usr/bin:/bin",
                "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1",
            },
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ProcessorError(
            f"frozen V4 verifier could not complete: {type(error).__name__}"
        ) from error
    require(
        completed.returncode == 0,
        "frozen V4 verifier rejected campaign: "
        + completed.stderr.decode("utf-8", errors="replace").strip(),
    )
    return {
        "selection": selected,
        "runner_path": runner_label,
        "runner_sha256": runner_sha,
        "invocation": (
            "python3 -B <frozen-v4-runner> --verify-run <sealed-run-dir>"
        ),
        "return_code": 0,
        "stdout_sha256": sha256_bytes(completed.stdout),
        "stderr_sha256": sha256_bytes(completed.stderr),
    }


def validate_manifest(manifest: Mapping[str, Any]) -> None:
    require(
        set(manifest) == EXPECTED_MANIFEST_KEYS,
        "manifest: key set differs from the sealed V4 contract",
    )
    require(
        manifest.get("schema_version") == 1
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("execution_mode") == "production_q22"
        and manifest.get("status") == "sealed"
        and manifest.get("phase") == "complete",
        "manifest: expected a sealed V4 production_q22 campaign",
    )
    require(
        manifest.get("active_task_id") is None
        and manifest.get("failure") is None
        and manifest.get("partial_file_inventory") == [],
        "manifest: sealed campaign retains incomplete state",
    )
    schedule = manifest.get("schedule")
    launches = manifest.get("launches")
    require(
        isinstance(schedule, list)
        and isinstance(launches, list)
        and len(schedule) == len(launches) == 21
        and manifest.get("schedule_sha256") == value_digest(schedule),
        "manifest: schedule/launch cardinality or digest differs",
    )
    require(
        all(
            isinstance(launch, dict)
            and launch.get("status") == "completed"
            and launch.get("return_code") == 0
            for launch in launches
        ),
        "manifest: launch log is incomplete",
    )
    validation = manifest.get("campaign_validation")
    require(
        isinstance(validation, dict)
        and validation.get("status") == "PASS"
        and validation.get("validated_timed_launches") == 10
        and validation.get("validated_correctness_replays") == 10,
        "manifest: campaign correctness validation is incomplete",
    )
    hardware = manifest.get("hardware_telemetry_qualification")
    source = manifest.get("source_cleanliness")
    promotion = manifest.get("promotion_decision")
    require(
        isinstance(hardware, dict)
        and hardware.get("qualification")
        in {"claim_eligible", "exploratory_only"}
        and hardware.get("final") is True,
        "manifest: derived hardware qualification is malformed",
    )
    require(
        isinstance(source, dict)
        and source.get("status") in {"PASS", "FAIL"}
        and isinstance(source.get("clean"), bool),
        "manifest: source cleanliness is malformed",
    )
    require(
        isinstance(promotion, dict)
        and isinstance(promotion.get("paper_promotion_eligible"), bool),
        "manifest: promotion decision is malformed",
    )


def _verify_inventory(
    run_dir: pathlib.Path,
    manifest: Mapping[str, Any],
) -> tuple[dict[str, bytes], list[dict[str, Any]], bytes]:
    inventory_path = run_dir / "run-inventory.json"
    require(
        inventory_path.is_file() and not inventory_path.is_symlink(),
        "inventory: run-inventory.json is missing or a symlink",
    )
    inventory_bytes = inventory_path.read_bytes()
    inventory = decode_json(inventory_bytes, "run-inventory.json")
    require(isinstance(inventory, dict), "inventory: root is not an object")
    require(
        set(inventory)
        == {
            "schema_version",
            "experiment",
            "files",
            "inventory_digest",
            "inventoried_roots",
        }
        and inventory.get("schema_version") == 1
        and inventory.get("experiment") == EXPERIMENT
        and inventory.get("inventoried_roots") == list(INVENTORIED_ROOTS),
        "inventory: top-level contract differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list) and files, "inventory: file list is missing")
    payloads: dict[str, bytes] = {}
    seen: set[str] = set()
    for index, entry in enumerate(files):
        label = f"inventory/files/{index}"
        require(
            isinstance(entry, dict)
            and set(entry) == {"path", "sha256", "bytes", "records"},
            f"{label}: entry schema differs",
        )
        relative = _safe_relative(entry.get("path"), f"{label}/path")
        name = relative.as_posix()
        require(name not in seen, f"{label}: duplicate path {name}")
        path = run_dir / relative
        require(
            path.is_file() and not path.is_symlink(),
            f"{label}: file is missing or a symlink: {name}",
        )
        payload = path.read_bytes()
        require(
            entry.get("sha256") == sha256_bytes(payload)
            and entry.get("bytes") == len(payload),
            f"{label}: hash or size differs: {name}",
        )
        if entry.get("records") is not None:
            require(
                _integer(entry["records"], f"{label}/records", 1)
                == len(decode_jsonl(payload, name)),
                f"{label}: JSONL record count differs: {name}",
            )
        payloads[name] = payload
        seen.add(name)
    observed: set[str] = set()
    for root_name in INVENTORIED_ROOTS:
        root = run_dir / root_name
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            require(
                not path.is_symlink(),
                "inventory: symlink exists under inventoried roots: "
                + path.relative_to(run_dir).as_posix(),
            )
            if path.is_file():
                observed.add(path.relative_to(run_dir).as_posix())
    require(observed == seen, "inventory: on-disk evidence set differs")
    require(
        inventory.get("inventory_digest") == value_digest(files),
        "inventory: aggregate digest differs",
    )
    record = manifest.get("run_inventory")
    require(
        isinstance(record, dict)
        and set(record)
        == {"path", "sha256", "inventory_digest", "files"}
        and record.get("path") == "run-inventory.json"
        and record.get("sha256") == sha256_bytes(inventory_bytes)
        and record.get("inventory_digest") == inventory["inventory_digest"]
        and record.get("files") == len(files),
        "inventory: manifest binding differs",
    )
    return payloads, copy.deepcopy(files), inventory_bytes


def _bound_manifest_file(
    record: Any,
    payloads: Mapping[str, bytes],
    label: str,
) -> tuple[str, bytes]:
    require(
        isinstance(record, dict)
        and set(record) == {"path", "sha256", "bytes"},
        f"{label}: manifest file record schema differs",
    )
    relative = _safe_relative(record.get("path"), f"{label}/path").as_posix()
    payload = payloads.get(relative)
    require(
        payload is not None
        and record.get("sha256") == sha256_bytes(payload)
        and record.get("bytes") == len(payload),
        f"{label}: manifest file binding differs",
    )
    return relative, payload


def _preflight_binding(
    record: Any,
    payloads: Mapping[str, bytes],
) -> dict[str, Any]:
    require(
        isinstance(record, dict)
        and set(record)
        == {
            "supplied",
            "path",
            "source_path",
            "source_sha256",
            "sealed_sha256",
        }
        and isinstance(record.get("supplied"), bool),
        "preflight input: manifest record schema differs",
    )
    if record["supplied"]:
        relative = _safe_relative(
            record.get("path"), "preflight input/path"
        ).as_posix()
        payload = payloads.get(relative)
        require(
            payload is not None
            and record.get("sealed_sha256") == sha256_bytes(payload)
            and isinstance(record.get("source_path"), str)
            and record.get("source_path") != ""
            and isinstance(record.get("source_sha256"), str)
            and len(record["source_sha256"]) == 64,
            "preflight input: sealed evidence binding differs",
        )
    else:
        require(
            all(
                record.get(field) is None
                for field in (
                    "path",
                    "source_path",
                    "source_sha256",
                    "sealed_sha256",
                )
            ),
            "preflight input: absent evidence record is inconsistent",
        )
    return copy.deepcopy(record)


def _artifact_binding(
    manifest: Mapping[str, Any],
    payloads: Mapping[str, bytes],
) -> dict[str, Any]:
    artifacts = manifest.get("artifacts")
    require(
        isinstance(artifacts, dict)
        and set(artifacts)
        == {
            "config",
            "platform_profile",
            "binary",
            "sources",
            "runtime_dependencies",
        },
        "artifacts: sealed artifact set differs",
    )
    records: list[Mapping[str, Any]] = []
    for name in ("config", "platform_profile", "binary"):
        record = artifacts[name]
        require(isinstance(record, dict), f"artifacts/{name}: invalid record")
        records.append(record)
    sources = artifacts["sources"]
    require(isinstance(sources, list) and sources, "artifacts: sources are absent")
    require(
        all(isinstance(record, dict) for record in sources),
        "artifacts: source record is invalid",
    )
    records.extend(sources)
    dependency = artifacts["runtime_dependencies"]
    require(isinstance(dependency, dict), "artifacts: dependency record is invalid")
    records.append(dependency)
    for record in records:
        relative = _safe_relative(record.get("path"), "artifact/path").as_posix()
        payload = payloads.get(relative)
        require(
            payload is not None
            and record.get("sha256") == sha256_bytes(payload),
            f"artifact binding differs: {relative}",
        )
        if "bytes" in record:
            require(
                record.get("bytes") == len(payload),
                f"artifact byte size differs: {relative}",
            )
    return {
        "records_verbatim": copy.deepcopy(artifacts),
        "records_sha256": value_digest(artifacts),
    }


def _load_config(payloads: Mapping[str, bytes]) -> dict[str, Any]:
    payload = payloads.get("artifacts/config/campaign-v4.json")
    require(payload is not None, "config artifact is missing")
    config = decode_json(payload, "artifacts/config/campaign-v4.json")
    require(isinstance(config, dict), "config: root is not an object")
    require(
        config.get("schema_version") == 1
        and config.get("experiment") == EXPERIMENT
        and config.get("qubits") == 22
        and config.get("block_bits") == 12
        and config.get("target") == 18
        and config.get("gate") == "rz"
        and config.get("precision") == "fp32"
        and config.get("densities") == list(DENSITIES)
        and config.get("timed_protocol")
        == {
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "final_export": False,
        }
        and config.get("correctness_replay_protocol")
        == {
            "warmup_iterations": 0,
            "measured_iterations": 1,
            "final_export": True,
        },
        "config: q22 production timing/replay contract differs",
    )
    return config


def _task_maps(
    manifest: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    tasks: dict[str, Mapping[str, Any]] = {}
    logs: dict[str, Mapping[str, Any]] = {}
    for task, launch in zip(
        manifest["schedule"], manifest["launches"], strict=True
    ):
        require(
            isinstance(task, dict) and isinstance(launch, dict),
            "launch metadata: task or launch is invalid",
        )
        task_id = task.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id not in tasks
            and launch.get("task_id") == task_id
            and launch.get("schedule_index") == task.get("schedule_index")
            and launch.get("argv") == task.get("argv"),
            "launch metadata: task identity differs",
        )
        tasks[task_id] = task
        logs[task_id] = launch
    return tasks, logs


def launch_order(
    manifest: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    tasks, logs = _task_maps(manifest)
    roles: dict[str, Any] = {}
    for role in ("timed", "correctness_replay"):
        blocks: list[dict[str, Any]] = []
        for block in range(BLOCK_COUNT):
            selected = sorted(
                (
                    task
                    for task in tasks.values()
                    if task.get("role") == role
                    and task.get("block_index") == block
                ),
                key=lambda task: _integer(
                    task.get("pair_position"), "pair_position"
                ),
            )
            expected = config["crossed_variant_order"][block]
            require(
                len(selected) == 2
                and [task.get("variant") for task in selected] == expected
                and [task.get("pair_position") for task in selected] == [0, 1],
                f"launch order differs: {role}/block-{block}",
            )
            launches = []
            for task in selected:
                log = logs[str(task["task_id"])]
                launches.append(
                    {
                        "task_id": task["task_id"],
                        "schedule_index": task["schedule_index"],
                        "pair_position": task["pair_position"],
                        "variant": task["variant"],
                        "seed": task["seed"],
                        "argv_sha256": value_digest(task["argv"]),
                        "started_at_monotonic_ns": log[
                            "started_at_monotonic_ns"
                        ],
                        "completed_at_monotonic_ns": log[
                            "completed_at_monotonic_ns"
                        ],
                    }
                )
            blocks.append(
                {
                    "block_index": block,
                    "declared_variant_order": expected,
                    "launches": launches,
                }
            )
        roles[role] = blocks
    return {
        "crossing_status": "auditable",
        "timed_on_first_blocks": [0, 2, 4],
        "timed_off_first_blocks": [1, 3],
        "roles": roles,
    }


def index_timed_rows(
    payloads: Mapping[str, bytes],
    manifest: Mapping[str, Any],
) -> tuple[
    dict[tuple[int, str, str, str, int], Mapping[str, Any]],
    dict[tuple[int, str, str, str], Mapping[str, Any]],
    dict[str, Any],
]:
    tasks, _logs = _task_maps(manifest)
    timed = sorted(
        (task for task in tasks.values() if task.get("role") == "timed"),
        key=lambda task: int(task["schedule_index"]),
    )
    require(len(timed) == 10, "timed evidence must contain ten launches")
    indexed: dict[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ] = {}
    finalizes: dict[
        tuple[int, str, str, str], Mapping[str, Any]
    ] = {}
    false_zero = 0
    for task in timed:
        task_id = str(task["task_id"])
        relative = _safe_relative(
            task.get("stdout_path"), f"{task_id}/stdout_path"
        ).as_posix()
        rows = decode_jsonl(payloads[relative], relative)
        require(len(rows) == 808, f"timed evidence: {task_id} needs 808 rows")
        block = _integer(task.get("block_index"), f"{task_id}/block")
        variant = task.get("variant")
        require(variant in VARIANTS, f"{task_id}: variant differs")
        for number, row in enumerate(rows, start=1):
            label = f"{relative}:{number}"
            require(
                row.get("qubits") == 22
                and row.get("block_bits") == 12
                and row.get("target_signature") == "18"
                and row.get("gate") == "rz"
                and row.get("precision") == "fp32"
                and row.get("warmup_iterations") == WARMUP_ITERATIONS
                and row.get("measured_iterations") == MEASURED_ITERATIONS,
                f"{label}: q22 timing domain differs",
            )
            density = _density_key(row.get("requested_block_density"))
            backend = row.get("backend")
            require(backend in BACKENDS, f"{label}: backend differs")
            events = _integer(
                row.get("structural_false_zero_events"),
                f"{label}/structural_false_zero_events",
            )
            require(events == 0, f"{label}: structural false-zero event")
            false_zero += events
            require(
                row.get("cuda_default_mempool_metrics_emitted") is False
                and row.get("cuda_default_mempool_metrics_scope")
                == MEMPOOL_SCOPE,
                f"{label}: CUDA mempool attribution contract differs",
            )
            record_type = row.get("record_type")
            if record_type == "cuda_gate_finalize":
                require(
                    row.get("peak_allocated_bytes_scope") == MEMORY_SCOPE,
                    f"{label}: peak requested-capacity scope differs",
                )
                key = (block, str(variant), density, str(backend))
                require(key not in finalizes, f"{label}: duplicate finalize")
                finalizes[key] = row
                continue
            require(
                record_type == "cuda_gate_raw"
                and row.get("timing_scope")
                == "host_wall_Backend::ApplyGate"
                and row.get("current_allocated_bytes_scope") == MEMORY_SCOPE,
                f"{label}: raw timing/current memory scope differs",
            )
            iteration = _integer(row.get("iteration"), f"{label}/iteration")
            require(iteration < MEASURED_ITERATIONS, f"{label}: iteration differs")
            _finite(row.get("elapsed_ns"), f"{label}/elapsed_ns", 1.0)
            current = _integer(
                row.get("current_allocated_bytes"), f"{label}/current bytes", 1
            )
            peak = _integer(
                row.get("peak_allocated_bytes"), f"{label}/peak bytes", 1
            )
            require(current <= peak, f"{label}: current bytes exceed peak")
            key = (block, str(variant), density, str(backend), iteration)
            require(key not in indexed, f"{label}: duplicate timed cell")
            indexed[key] = row
    require(
        len(indexed) == 8000 and len(finalizes) == 80,
        "timed evidence: raw/finalize coverage differs",
    )
    for block in range(BLOCK_COUNT):
        for density in DENSITIES:
            density_id = format(density, ".12g")
            for variant in VARIANTS:
                for backend in BACKENDS:
                    rows = [
                        indexed[(block, variant, density_id, backend, iteration)]
                        for iteration in range(MEASURED_ITERATIONS)
                    ]
                    finalize = finalizes[(block, variant, density_id, backend)]
                    require(
                        _integer(
                            finalize.get("peak_allocated_bytes"),
                            "finalize/peak_allocated_bytes",
                            1,
                        )
                        == max(
                            _integer(
                                row.get("peak_allocated_bytes"),
                                "raw/peak_allocated_bytes",
                                1,
                            )
                            for row in rows
                        ),
                        "peak requested-capacity finalize/raw evidence differs",
                    )
            for iteration in range(MEASURED_ITERATIONS):
                reference: dict[str, Any] | None = None
                for variant in VARIANTS:
                    for backend in BACKENDS:
                        key = (block, variant, density_id, backend, iteration)
                        identity = {
                            field: indexed[key].get(field)
                            for field in PAIR_IDENTITY_FIELDS
                        }
                        if reference is None:
                            reference = identity
                        require(
                            identity == reference,
                            f"timed semantic pairing differs: {key}",
                        )
    return indexed, finalizes, {
        "timed_rows_validated": len(indexed),
        "finalize_rows_validated": len(finalizes),
        "structural_false_zero_events": false_zero,
    }


def _memory_comparison(
    dense: Mapping[str, Any], sparse: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for percentile in ("p50", "p99", "p99_9"):
        dense_value = float(dense[percentile])
        sparse_value = float(sparse[percentile])
        require(
            dense_value > 0.0 and sparse_value > 0.0,
            "memory comparison needs positive observations",
        )
        result[percentile] = {
            "dense_bytes": dense_value,
            "sparse_bytes": sparse_value,
            "bytes_saved": dense_value - sparse_value,
            "reduction_fraction": 1.0 - sparse_value / dense_value,
            "dense_over_sparse_ratio": dense_value / sparse_value,
        }
    return result


def resource_evidence(
    indexed: Mapping[
        tuple[int, str, str, str, int], Mapping[str, Any]
    ],
    density_id: str,
) -> dict[str, Any]:
    contexts: dict[str, Any] = {}
    for variant in VARIANTS:
        for backend in BACKENDS:
            rows = [
                indexed[(block, variant, density_id, backend, iteration)]
                for block in range(BLOCK_COUNT)
                for iteration in range(MEASURED_ITERATIONS)
            ]
            current = distribution(
                [float(row["current_allocated_bytes"]) for row in rows]
            )
            peak = distribution(
                [float(row["peak_allocated_bytes"]) for row in rows]
            )
            contexts[f"{variant}/{backend}"] = {
                "samples": len(rows),
                "backend_owned_requested_capacity_bytes": {
                    "current": {
                        "scope": MEMORY_SCOPE,
                        **current,
                    },
                    "peak": {
                        "scope": MEMORY_SCOPE,
                        "scope_certificate": (
                            "per-launch finalize row; value cross-checked "
                            "against all timed raw rows"
                        ),
                        **peak,
                    },
                },
                "cuda_default_mempool_metrics": {
                    "emitted": False,
                    "scope": MEMPOOL_SCOPE,
                    "backend_attributable": False,
                    "excluded_from_backend_memory_comparisons": True,
                    "interpretation": (
                        "CUDA default-pool reserved/used bytes are process "
                        "global and are not assigned to either backend"
                    ),
                },
                "work_counter_distributions": {
                    field: distribution(
                        [float(row[field]) for row in rows]
                    )
                    for field in (
                        "candidate_blocks",
                        "candidate_orbits",
                        "eligible_orbits",
                        "skipped_zero_orbits",
                        "structural_zero_decisions",
                    )
                },
            }
    reductions: dict[str, Any] = {}
    for variant in VARIANTS:
        dense = contexts[f"{variant}/{DENSE_BACKEND}"][
            "backend_owned_requested_capacity_bytes"
        ]
        sparse = contexts[f"{variant}/{SPARSE_BACKEND}"][
            "backend_owned_requested_capacity_bytes"
        ]
        reductions[variant] = {
            "current": _memory_comparison(dense["current"], sparse["current"]),
            "peak": _memory_comparison(dense["peak"], sparse["peak"]),
        }
    return {
        "contexts": contexts,
        "sparse_vs_same_variant_dense": reductions,
        "comparison_scope": MEMORY_SCOPE,
        "cuda_mempool_excluded": True,
        "no_process_global_allocator_metric_is_backend_attributed": True,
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
            latency: dict[str, Any] = {}
            for variant in VARIANTS:
                latency[variant] = {}
                for backend in BACKENDS:
                    latency[variant][backend] = distribution(
                        [
                            float(
                                indexed[
                                    (
                                        block,
                                        variant,
                                        density_id,
                                        backend,
                                        iteration,
                                    )
                                ]["elapsed_ns"]
                            )
                            for iteration in range(MEASURED_ITERATIONS)
                        ],
                        expected=MEASURED_ITERATIONS,
                    )
            on_sparse = latency["on"][SPARSE_BACKEND]["p50"]
            off_sparse = latency["off"][SPARSE_BACKEND]["p50"]
            on_dense = latency["on"][DENSE_BACKEND]["p50"]
            off_ratio = off_sparse / on_sparse
            dense_ratio = on_dense / on_sparse
            off_over_on.append(off_ratio)
            dense_over_on.append(dense_ratio)
            blocks.append(
                {
                    "block_index": block,
                    "latency_ns": latency,
                    "sparse_off_over_sparse_on_p50_ratio": off_ratio,
                    "dense_on_over_sparse_on_p50_ratio": dense_ratio,
                }
            )
        results.append(
            {
                "requested_block_density": density,
                "input_active_blocks": int(density * 1024),
                "blocks": blocks,
                "sparse_off_over_sparse_on": {
                    "ratio_direction": (
                        "block_sparse_cuda_off_p50_ns_over_"
                        "block_sparse_cuda_on_p50_ns"
                    ),
                    "geometric_mean": geometric_mean(off_over_on),
                    "bootstrap_95_percent_ci": paired_bootstrap_geomean_ci(
                        off_over_on
                    ),
                },
                "dense_on_over_sparse_on": {
                    "ratio_direction": (
                        "dense_cuquantum_on_p50_ns_over_"
                        "block_sparse_cuda_on_p50_ns"
                    ),
                    "geometric_mean": geometric_mean(dense_over_on),
                    "bootstrap_95_percent_ci": paired_bootstrap_geomean_ci(
                        dense_over_on
                    ),
                },
                "memory_and_work_evidence": resource_evidence(
                    indexed, density_id
                ),
            }
        )
    return results


def analyze_replays(
    payloads: Mapping[str, bytes],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    tasks, _logs = _task_maps(manifest)
    replay = sorted(
        (
            task
            for task in tasks.values()
            if task.get("role") == "correctness_replay"
        ),
        key=lambda task: int(task["schedule_index"]),
    )
    require(len(replay) == 10, "replay evidence needs ten launches")
    differential: dict[tuple[int, str, str], Mapping[str, Any]] = {}
    final_digests: dict[tuple[int, str, str, str], str] = {}
    false_zero = 0
    for task in replay:
        task_id = str(task["task_id"])
        relative = _safe_relative(
            task.get("stdout_path"), f"{task_id}/stdout_path"
        ).as_posix()
        rows = decode_jsonl(payloads[relative], relative)
        require(len(rows) == 20, f"replay evidence: {task_id} needs 20 rows")
        block = _integer(task.get("block_index"), f"{task_id}/block")
        variant = task.get("variant")
        require(variant in VARIANTS, f"{task_id}: variant differs")
        for number, row in enumerate(rows, start=1):
            label = f"{relative}:{number}"
            density = _density_key(row.get("requested_block_density"))
            record_type = row.get("record_type")
            if record_type in {"cuda_gate_raw", "cuda_gate_finalize"}:
                events = _integer(
                    row.get("structural_false_zero_events"),
                    f"{label}/false-zero",
                )
                require(events == 0, f"{label}: false-zero event")
                false_zero += events
            if record_type == "cuda_gate_finalize":
                backend = row.get("backend")
                require(backend in BACKENDS, f"{label}: backend differs")
                digest = row.get("final_state_digest")
                require(
                    isinstance(digest, str) and digest.startswith("fnv1a64:"),
                    f"{label}: final-state digest is absent",
                )
                key = (block, str(variant), density, str(backend))
                require(key not in final_digests, f"{label}: duplicate digest")
                final_digests[key] = digest
            elif record_type == "cuda_gate_differential":
                key = (block, str(variant), density)
                require(key not in differential, f"{label}: duplicate differential")
                require(
                    row.get("accuracy_pass") is True
                    and row.get("finite") is True
                    and row.get("shape_match") is True
                    and row.get("semantic_identity_match") is True
                    and _finite(row.get("relative_l2"), f"{label}/relative_l2")
                    <= 1e-5,
                    f"{label}: numerical correctness differs",
                )
                for field in REPLAY_METRICS:
                    _finite(row.get(field), f"{label}/{field}")
                differential[key] = row
    require(
        len(differential) == 40 and len(final_digests) == 80,
        "replay evidence coverage differs",
    )
    pairs = 0
    for block in range(BLOCK_COUNT):
        for density in DENSITIES:
            density_id = format(density, ".12g")
            for backend in BACKENDS:
                require(
                    final_digests[(block, "on", density_id, backend)]
                    == final_digests[(block, "off", density_id, backend)],
                    "replay on/off final-state digest differs",
                )
                pairs += 1
    metric_ranges = {
        field: {
            "minimum": min(float(row[field]) for row in differential.values()),
            "maximum": max(float(row[field]) for row in differential.values()),
        }
        for field in REPLAY_METRICS
    }
    return {
        "status": "PASS",
        "accuracy_contract": "full_state_dense_differential_v1",
        "differential_records": len(differential),
        "metric_ranges": metric_ranges,
        "fast_on_off_observed_fnv1a64_equal_pairs": pairs,
        "structural_false_zero_events": false_zero,
        "cryptographic_bit_identity_claim_eligible": False,
    }


def telemetry_summary(
    payloads: Mapping[str, bytes],
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    telemetry_record = manifest["telemetry"]
    require(
        isinstance(telemetry_record, dict)
        and set(telemetry_record)
        == {
            "collector_identity_path",
            "collector_identity_sha256",
            "interval_ms",
            "parsed_path",
            "parsed_sha256",
            "raw_path",
            "raw_sha256",
            "samples",
            "task_intervals_path",
            "task_joins_path",
            "thermal_epoch",
        },
        "telemetry: manifest record schema differs",
    )
    paths = {
        field: _safe_relative(
            telemetry_record.get(field), f"telemetry/{field}"
        ).as_posix()
        for field in (
            "collector_identity_path",
            "parsed_path",
            "raw_path",
            "task_intervals_path",
            "task_joins_path",
        )
    }
    require(
        all(path in payloads for path in paths.values()),
        "telemetry: manifest path is absent from the sealed inventory",
    )
    require(
        telemetry_record.get("collector_identity_sha256")
        == sha256_bytes(payloads[paths["collector_identity_path"]])
        and telemetry_record.get("parsed_sha256")
        == sha256_bytes(payloads[paths["parsed_path"]])
        and telemetry_record.get("raw_sha256")
        == sha256_bytes(payloads[paths["raw_path"]]),
        "telemetry: manifest hash binding differs",
    )
    _integer(telemetry_record.get("interval_ms"), "telemetry/interval_ms", 1)
    _integer(telemetry_record.get("thermal_epoch"), "telemetry/thermal_epoch")
    declared_samples = _integer(
        telemetry_record.get("samples"), "telemetry/samples", 2
    )
    samples_path = paths["parsed_path"]
    joins_path = paths["task_joins_path"]
    intervals_path = paths["task_intervals_path"]
    samples = decode_jsonl(payloads[samples_path], samples_path)
    joins = decode_jsonl(payloads[joins_path], joins_path)
    intervals = decode_jsonl(payloads[intervals_path], intervals_path)
    require(
        len(samples) == declared_samples
        and all(row.get("record_type") == "tegrastats_sample" for row in samples),
        "telemetry sample count/type differs",
    )
    require(
        [row.get("sample_index") for row in samples]
        == list(range(len(samples)))
        and all(
            row.get("thermal_epoch") == telemetry_record["thermal_epoch"]
            for row in samples
        ),
        "telemetry sample identity/epoch differs",
    )
    expected_intervals = {
        str(task["task_id"]): (
            launch["started_at_monotonic_ns"],
            launch["completed_at_monotonic_ns"],
        )
        for task, launch in zip(
            manifest["schedule"], manifest["launches"], strict=True
        )
        if task.get("role") in {"timed", "correctness_replay"}
    }
    observed_intervals: dict[str, tuple[Any, Any]] = {}
    for row in intervals:
        task_id = row.get("task_id")
        require(
            isinstance(task_id, str) and task_id not in observed_intervals,
            "telemetry task interval identity differs",
        )
        observed_intervals[task_id] = (
            row.get("started_at_monotonic_ns"),
            row.get("completed_at_monotonic_ns"),
        )
    require(
        observed_intervals == expected_intervals,
        "telemetry task interval evidence differs from the launch log",
    )
    join_task_ids = [row.get("task_id") for row in joins]
    require(
        len(joins) == 20
        and len(set(join_task_ids)) == len(join_task_ids)
        and set(join_task_ids) == set(expected_intervals)
        and all(
            row.get("telemetry_join_status") == "covered"
            and row.get("nearest_sample_before_index") is not None
            and row.get("nearest_sample_after_index") is not None
            for row in joins
        ),
        "telemetry task coverage/bracketing differs",
    )
    timestamps = [
        _integer(
            row.get("captured_at_monotonic_ns"),
            "telemetry/captured_at_monotonic_ns",
        )
        for row in samples
    ]
    require(
        timestamps == sorted(timestamps)
        and len(timestamps) == len(set(timestamps)),
        "telemetry timestamps are not strictly increasing",
    )
    gaps_ms = [
        (right - left) / 1_000_000.0
        for left, right in zip(timestamps, timestamps[1:])
    ]
    temperatures: dict[str, list[float]] = {}
    clocks: dict[str, list[float]] = {}
    for sample in samples:
        raw_temperatures = sample.get("temperatures_celsius")
        require(isinstance(raw_temperatures, dict), "telemetry temperatures differ")
        for name, value in raw_temperatures.items():
            temperatures.setdefault(str(name), []).append(
                _finite(value, f"telemetry/temperature/{name}")
            )
        raw_clocks = sample.get("clock_observations_mhz")
        require(isinstance(raw_clocks, dict), "telemetry clocks differ")
        for domain, values in raw_clocks.items():
            require(
                isinstance(values, list) and values,
                f"telemetry clock vector differs: {domain}",
            )
            clocks.setdefault(str(domain), []).extend(
                _finite(value, f"telemetry/clock/{domain}")
                for value in values
            )
    throttle_statuses = [
        (
            sample.get("throttle_observation", {}).get("status")
            if isinstance(sample.get("throttle_observation"), dict)
            else None
        )
        for sample in samples
    ]
    hardware = manifest["hardware_telemetry_qualification"]
    engine = hardware["evaluate_claim_qualification_result"]
    return {
        "samples": len(samples),
        "interval_ms": telemetry_record["interval_ms"],
        "thermal_epoch": telemetry_record["thermal_epoch"],
        "capture_bounds_monotonic_ns": {
            "first": timestamps[0],
            "last": timestamps[-1],
        },
        "sample_gap_ms": distribution(gaps_ms),
        "task_joins": {
            "tasks": len(joins),
            "task_intervals": len(intervals),
            "covered": sum(
                row["telemetry_join_status"] == "covered" for row in joins
            ),
            "strictly_pre_and_post_bracketed": len(joins),
            "nearest_before_gap_ms": distribution(
                [
                    float(row["nearest_sample_before_gap_ns"]) / 1_000_000.0
                    for row in joins
                ]
            ),
            "nearest_after_gap_ms": distribution(
                [
                    float(row["nearest_sample_after_gap_ns"]) / 1_000_000.0
                    for row in joins
                ]
            ),
        },
        "clock_mhz": {
            domain: distribution(values)
            for domain, values in sorted(clocks.items())
        },
        "temperature_celsius": {
            name: distribution(values)
            for name, values in sorted(temperatures.items())
        },
        "throttle_observations": {
            "asserted_samples": throttle_statuses.count("asserted"),
            "clear_samples": throttle_statuses.count("clear"),
            "not_reported_samples": throttle_statuses.count("not_reported"),
        },
        "derived_coverage_observations_verbatim": copy.deepcopy(
            engine["observations"]
        ),
        "minimum_thermal_trip_margin_celsius": engine["observations"][
            "minimum_thermal_trip_margin_celsius"
        ],
    }


def _source_directory(run_dir: pathlib.Path) -> str:
    if run_dir.is_relative_to(ROOT):
        return run_dir.relative_to(ROOT).as_posix()
    return run_dir.name


def _guard_unchanged(
    run_dir: pathlib.Path,
    manifest_bytes: bytes,
    inventory_bytes: bytes,
    entries: Sequence[Mapping[str, Any]],
    processor_sha: str,
    verifier: Mapping[str, Any],
) -> None:
    require(
        (run_dir / "manifest.json").read_bytes() == manifest_bytes,
        "source guard: manifest changed during processing",
    )
    require(
        (run_dir / "run-inventory.json").read_bytes() == inventory_bytes,
        "source guard: inventory changed during processing",
    )
    for entry in entries:
        relative = _safe_relative(entry.get("path"), "source guard/path")
        require(
            sha256_file(run_dir / relative) == entry.get("sha256"),
            f"source guard: evidence changed: {relative}",
        )
    require(
        sha256_file(pathlib.Path(__file__).resolve()) == processor_sha,
        "source guard: processor changed during processing",
    )
    verifier_path = (
        run_dir / verifier["runner_path"]
        if verifier["selection"] == "run_internal"
        else ROOT / verifier["runner_path"]
    )
    require(
        sha256_file(verifier_path) == verifier["runner_sha256"],
        "source guard: frozen verifier changed during processing",
    )


def summarize(run_dir: pathlib.Path) -> dict[str, Any]:
    supplied = run_dir
    require(
        supplied.is_dir() and not supplied.is_symlink(),
        f"sealed run directory is missing or a symlink: {supplied}",
    )
    run_dir = supplied.resolve()

    # This must remain the first operation that interprets campaign evidence.
    verifier = invoke_frozen_verifier(run_dir)

    manifest_path = run_dir / "manifest.json"
    require(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        "manifest.json is missing or a symlink",
    )
    processor_path = pathlib.Path(__file__).resolve()
    processor_sha = sha256_file(processor_path)
    manifest_bytes = manifest_path.read_bytes()
    manifest = decode_json(manifest_bytes, "manifest.json")
    require(isinstance(manifest, dict), "manifest: root is not an object")
    validate_manifest(manifest)
    payloads, inventory_entries, inventory_bytes = _verify_inventory(
        run_dir, manifest
    )
    environment_path, environment_payload = _bound_manifest_file(
        manifest["environment"], payloads, "environment"
    )
    preflight_input = _preflight_binding(
        manifest["preflight_input"], payloads
    )
    artifacts = _artifact_binding(manifest, payloads)
    config = _load_config(payloads)
    order = launch_order(manifest, config)
    indexed, _finalizes, timed_audit = index_timed_rows(payloads, manifest)
    densities = density_statistics(indexed)
    replay = analyze_replays(payloads, manifest)
    telemetry = telemetry_summary(payloads, manifest)
    state_path, state_payload = _bound_manifest_file(
        manifest["state_identity"], payloads, "state identity"
    )
    state_identity = decode_json(state_payload, state_path)
    require(
        isinstance(state_identity, dict)
        and state_identity.get("status") == "PASS"
        and state_identity.get("cryptographic_full_state_digest_available")
        is False,
        "state identity evidence contract differs",
    )
    false_zero_total = (
        timed_audit["structural_false_zero_events"]
        + replay["structural_false_zero_events"]
    )
    require(false_zero_total == 0, "campaign contains a false-zero event")
    inventory = decode_json(inventory_bytes, "run-inventory.json")
    qualification_verbatim = {
        "hardware_telemetry_qualification": copy.deepcopy(
            manifest["hardware_telemetry_qualification"]
        ),
        "source_cleanliness": copy.deepcopy(manifest["source_cleanliness"]),
        "promotion_decision": copy.deepcopy(manifest["promotion_decision"]),
        "preflight_validation": copy.deepcopy(manifest["preflight_validation"]),
    }
    processor_relative = processor_path.relative_to(ROOT).as_posix()
    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "status": "PASS",
        "processor_acceptance": {
            "input_contract": "sealed_v4_production_q22",
            "promotion_state_policy": (
                "accept_claim_eligible_or_exploratory_without_relabeling"
            ),
            "qualification_preserved_verbatim": True,
        },
        "qualification": qualification_verbatim,
        "protocol": {
            "paired_measurement_blocks": BLOCK_COUNT,
            "warmup_iterations_per_context": WARMUP_ITERATIONS,
            "measured_iterations_per_context": MEASURED_ITERATIONS,
            "densities": list(DENSITIES),
            "timing_scope": "host_wall_Backend::ApplyGate",
            "statistical_unit": "crossed_process_launch_block_p50",
            "reported_latency_percentiles": ["p50", "p99", "p99_9"],
            "point_estimator": (
                "geometric_mean_of_five_paired_block_p50_ratios"
            ),
            "interval_estimator": (
                "exhaustive_5_power_5_paired_bootstrap_percentile_type7"
            ),
        },
        "domain": {
            "device": manifest["campaign_validation"]["provenance"]["device"],
            "precision": "fp32",
            "qubits": 22,
            "block_bits": 12,
            "gate": "rz",
            "target": 18,
            "target_locality": "external",
            "dense_backend": DENSE_BACKEND,
            "sparse_backend": SPARSE_BACKEND,
        },
        "launch_order": order,
        "timed_audit": timed_audit,
        "densities": densities,
        "correctness": {
            "independent_replay_audit": replay,
            "manifest_campaign_validation_verbatim": copy.deepcopy(
                manifest["campaign_validation"]
            ),
            "state_identity_evidence_verbatim": state_identity,
            "state_identity_evidence_sha256": sha256_bytes(state_payload),
        },
        "telemetry": telemetry,
        "structural_false_zero_events_total": false_zero_total,
        "source_directory": _source_directory(run_dir),
        "evidence_binding": {
            "manifest_sha256": sha256_bytes(manifest_bytes),
            "run_inventory_file_sha256": sha256_bytes(inventory_bytes),
            "run_inventory_digest": inventory["inventory_digest"],
            "run_inventory_file_count": len(inventory_entries),
            "run_inventory_entries_verbatim": inventory_entries,
            "run_inventory_entries_sha256": value_digest(inventory_entries),
            "artifacts": artifacts,
            "environment": {
                "record_verbatim": copy.deepcopy(manifest["environment"]),
                "record_sha256": value_digest(manifest["environment"]),
                "payload_path": environment_path,
                "payload_sha256": sha256_bytes(environment_payload),
            },
            "preflight_input_record_verbatim": preflight_input,
            "preflight_input_record_sha256": value_digest(preflight_input),
            "telemetry_record_verbatim": copy.deepcopy(manifest["telemetry"]),
            "telemetry_record_sha256": value_digest(manifest["telemetry"]),
            "frozen_verifier": verifier,
            "qualification_verbatim_sha256": value_digest(
                qualification_verbatim
            ),
            "processor_sha256": {processor_relative: processor_sha},
            "processor_aggregate_sha256": value_digest(
                {processor_relative: processor_sha}
            ),
        },
    }
    _guard_unchanged(
        run_dir,
        manifest_bytes,
        inventory_bytes,
        inventory_entries,
        processor_sha,
        verifier,
    )
    return result


def _fsync_directory(path: pathlib.Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json_new(path: pathlib.Path, value: Any) -> None:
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
    run_dir: pathlib.Path, output: pathlib.Path
) -> dict[str, Any]:
    require(
        run_dir.is_dir() and not run_dir.is_symlink(),
        f"sealed run directory is missing or a symlink: {run_dir}",
    )
    resolved_run = run_dir.resolve()
    resolved_output = output.resolve()
    require(
        not resolved_output.is_relative_to(resolved_run),
        "refusing to write processed output inside the sealed run directory",
    )
    result = summarize(run_dir)
    atomic_write_json_new(resolved_output, result)
    return result


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=pathlib.Path)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    output = arguments.output.resolve()
    write_summary(arguments.run_dir, output)
    print(output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ProcessorError, OSError, subprocess.SubprocessError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
