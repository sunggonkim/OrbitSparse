#!/usr/bin/env python3
"""Run and verify the telemetry-qualified diagonal-support A/B campaign.

V4 is deliberately separate from the frozen V3 runner.  It snapshots the
runner, validation modules, configuration, platform profile, and benchmark
binary before declaring a schedule.  One trusted ``/usr/bin/tegrastats``
capture begins before the first timed launch and remains active until every
timed and correctness-replay launch has completed.  Each sample merges
read-only sysfs observations, so Thor GPU and EMC clocks are evidenced even
when the tegrastats text omits them.

Qualification is derived rather than asserted.  Hardware/telemetry
qualification, source-tree cleanliness, numerical correctness, and paper
promotion are distinct fields.  The verifier reconstructs all four from the
sealed files; changing a manifest label cannot turn missing preflight evidence
or a dirty source tree into a paper-eligible result.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


# A sealed verifier must not mutate its own inventoried source directory.
sys.dont_write_bytecode = True

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import jetson_telemetry as telemetry  # noqa: E402
import run_diagonal_support_ab as v3  # noqa: E402


SCHEMA_VERSION = 1
EXPERIMENT = "jetson-diagonal-support-runtime-scan-ab-v4"
DEFAULT_CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "jetson-diagonal-support-runtime-scan-ab-v4.json"
)
TRUSTED_TEGRSTATS = pathlib.Path("/usr/bin/tegrastats")
TELEMETRY_INTERVAL_MS = 200
THERMAL_EPOCH = 0
CAMPAIGN_ROLES = frozenset({"timed", "correctness_replay"})
SOURCE_FILES = (
    "scripts/run_diagonal_support_ab_v4.py",
    "scripts/run_diagonal_support_ab.py",
    "scripts/jetson_telemetry.py",
    "scripts/capture_jetson_readonly_preflight.py",
    "scripts/capture_jetson_preflight.py",
)
INVENTORIED_ROOTS = ("artifacts", "environment", "raw", "telemetry", "failed")
V4_SCHEMA_ADDITIONS = {
    "cuda_gate_raw": frozenset(
        {
            "cuda_default_mempool_metrics_emitted",
            "cuda_default_mempool_metrics_scope",
            "current_allocated_bytes_scope",
        }
    ),
    "cuda_gate_finalize": frozenset(
        {
            "cuda_default_mempool_metrics_emitted",
            "cuda_default_mempool_metrics_scope",
            "gate_scratch_reuse",
            "peak_allocated_bytes_scope",
        }
    ),
    "cuda_gate_differential": frozenset(),
}
V4_SCHEMA_FIELDS_BY_RECORD_TYPE = {
    record_type: frozenset(fields) | V4_SCHEMA_ADDITIONS[record_type]
    for record_type, fields in v3.SCHEMA_FIELDS_BY_RECORD_TYPE.items()
}

CampaignError = v3.CampaignError
CampaignTermination = v3.CampaignTermination
require = v3.require
canonical_bytes = v3.canonical_bytes
value_digest = v3.value_digest
sha256_bytes = v3.sha256_bytes
sha256_file = v3.sha256_file
atomic_bytes = v3.atomic_bytes
atomic_json = v3.atomic_json
publish_new_file = v3.publish_new_file
read_json = v3.read_json
decode_json_bytes = v3.decode_json_bytes
decode_jsonl_bytes = v3.decode_jsonl_bytes
utc_now = v3.utc_now
parse_utc = v3.parse_utc


def termination_signal_handler(signal_number: int, _frame: Any) -> None:
    raise CampaignTermination(signal_number)


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    require(
        actual == expected,
        f"{label}: keys differ; missing={sorted(expected - actual)}, "
        f"extra={sorted(actual - expected)}",
    )


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum,
        f"{label}: expected integer >= {minimum}",
    )
    return int(value)


def _safe_relative(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    require(
        not path.is_absolute() and ".." not in path.parts,
        f"unsafe run-relative path: {value}",
    )
    return path


def resolve_repo_path(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_config(path: pathlib.Path) -> dict[str, Any]:
    """Load the exact V4 campaign contract; no undeclared knobs are accepted."""

    value = read_json(path)
    require(isinstance(value, dict), "config: root must be an object")
    _exact_keys(
        value,
        {
            "schema_version",
            "experiment",
            "platform_profile",
            "binary",
            "workload",
            "qubits",
            "block_bits",
            "target",
            "gate",
            "precision",
            "seed_base",
            "densities",
            "calibration_blocks",
            "crossed_variant_order",
            "timed_protocol",
            "correctness_replay_protocol",
            "policy",
            "telemetry",
            "preflight_contract",
            "artifact_contract",
            "evidence_contract",
            "power_profile_label",
            "qualification",
            "claim_scope",
        },
        "config",
    )
    fixed = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "workload": "single-external-rz",
        "qubits": 22,
        "block_bits": 12,
        "target": 18,
        "gate": "rz",
        "precision": "fp32",
        "calibration_blocks": 5,
        "qualification": "derived_hardware_and_source_qualification_v4",
        "claim_scope": (
            "paired_same_binary_external_diagonal_runtime_scan_"
            "microbenchmark"
        ),
    }
    require(
        all(value.get(key) == expected for key, expected in fixed.items()),
        "config: sealed V4 experiment identity differs",
    )
    require(
        isinstance(value["platform_profile"], str)
        and bool(value["platform_profile"]),
        "config: platform profile is missing",
    )
    require(
        isinstance(value["binary"], str) and bool(value["binary"]),
        "config: binary is missing",
    )
    _integer(value["seed_base"], "config.seed_base")
    require(
        tuple(float(item) for item in value["densities"]) == v3.DENSITIES,
        "config: density set or order differs",
    )
    require(
        value["crossed_variant_order"]
        == [
            ["on", "off"],
            ["off", "on"],
            ["on", "off"],
            ["off", "on"],
            ["on", "off"],
        ],
        "config: crossed five-block order differs",
    )
    require(
        value["timed_protocol"]
        == {
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "final_export": False,
        },
        "config: production timing protocol differs",
    )
    require(
        value["correctness_replay_protocol"]
        == {
            "warmup_iterations": 0,
            "measured_iterations": 1,
            "final_export": True,
        },
        "config: correctness replay protocol differs",
    )
    expected_policy = {
        "dense_backend": "dense_cuquantum",
        "certified_support": False,
        "trace_orbit_activity": False,
        "deferred_monomial_epoch": False,
        "affine_phase_compiler": False,
        "block_phase_frame": True,
        "active_id_orbit_planner": False,
        "sorted_inverse_publication_fast_path": True,
        "zero_estimator_shadow": False,
        "internal_all_active_direct_commit": True,
        "external_all_active_direct_commit": False,
        "gate_scratch_reuse": True,
        "max_deferred_actions": 1024,
        "finiteness_mode": "runtime-scan",
    }
    require(value["policy"] == expected_policy, "config: policy differs")

    telemetry_contract = value["telemetry"]
    require(isinstance(telemetry_contract, dict), "config.telemetry: object required")
    expected_telemetry = {
        "collector_executable": str(TRUSTED_TEGRSTATS),
        "interval_ms": TELEMETRY_INTERVAL_MS,
        "thermal_epoch": THERMAL_EPOCH,
        "pre_task_settle_samples": 2,
        "post_task_settle_samples": 2,
        "covered_roles": ["timed", "correctness_replay"],
        "sysfs_root": "/sys",
        "require_absolute_root_owned_nonwritable_collector": True,
        "require_identity_stable_before_after_capture": True,
        "require_pre_and_post_task_brackets": True,
    }
    require(
        telemetry_contract == expected_telemetry,
        "config: V4 telemetry contract differs",
    )
    preflight = value["preflight_contract"]
    require(isinstance(preflight, dict), "config.preflight_contract: object required")
    expected_preflight = {
        "argument_name": "--clock-preflight",
        "accepted_record_types": [
            "jetson_readonly_clock_preflight",
            "jetson_root_clock_preflight",
        ],
        "preferred_record_type": "jetson_readonly_clock_preflight",
        "require_envelope_status_pass": True,
        "require_empty_envelope_validation_reasons": True,
        "require_platform_profile_digest_match": True,
        "require_boot_bound_records": True,
        "missing_or_invalid_is_exploratory": True,
        "never_trust_manifest_status_without_revalidation": True,
    }
    require(preflight == expected_preflight, "config: preflight contract differs")
    artifacts = value["artifact_contract"]
    require(
        isinstance(artifacts, dict)
        and artifacts
        and all(item is True for item in artifacts.values()),
        "config: every artifact-contract clause must be true",
    )
    _exact_keys(
        artifacts,
        {
            "copy_config",
            "copy_platform_profile",
            "copy_benchmark_binary",
            "copy_runner_and_validation_sources",
            "hash_bind_dynamic_dependencies",
            "require_exact_jsonl_schema",
            "atomic_no_clobber_publication",
            "retain_interrupted_partial_evidence",
        },
        "config.artifact_contract",
    )
    evidence = value["evidence_contract"]
    require(isinstance(evidence, dict), "config.evidence_contract: object required")
    _exact_keys(
        evidence,
        {
            "require_final_export_capability_probe",
            "require_runtime_scan_inside_sparse_timing",
            "require_observed_fast_on_off_replay_digest_match",
            "state_digest_algorithm",
            "cryptographic_full_state_digest_available",
            "state_identity_limitation",
            "dense_sparse_numerical_replay_contract",
            "require_zero_structural_false_zero_events",
            "require_raw_file_sha256_inventory",
            "require_telemetry_for_every_timed_and_replay_launch",
            "derive_hardware_qualification_with_evaluate_claim_qualification",
            "derive_source_cleanliness_from_sealed_environment",
            "paper_promotion_requires_hardware_and_source_and_correctness",
            "preserve_failed_launch_output",
            "never_overwrite_run_directory",
        },
        "config.evidence_contract",
    )
    require(
        evidence["state_digest_algorithm"] == "fnv1a64-noncryptographic"
        and evidence["cryptographic_full_state_digest_available"] is False
        and isinstance(evidence["state_identity_limitation"], str)
        and bool(evidence["state_identity_limitation"]),
        "config: state-digest limitation is not explicit",
    )
    numerical = evidence["dense_sparse_numerical_replay_contract"]
    require(
        numerical
        == {
            "record_type": "cuda_gate_differential",
            "records_per_replay": 4,
            "accuracy_contract": "full_state_dense_differential_v1",
            "required_metric": "relative_l2",
            "maximum_fp32_relative_l2": 1e-5,
            "require_norm_fidelity_finite": True,
            "require_shape_and_semantic_identity": True,
            "require_accuracy_pass": True,
        },
        "config: numerical replay contract differs",
    )
    boolean_evidence = {
        key: item
        for key, item in evidence.items()
        if key
        not in {
            "state_digest_algorithm",
            "cryptographic_full_state_digest_available",
            "state_identity_limitation",
            "dense_sparse_numerical_replay_contract",
        }
    }
    require(
        all(item is True for item in boolean_evidence.values()),
        "config: every boolean evidence clause must be true",
    )
    require(
        isinstance(value["power_profile_label"], str)
        and bool(value["power_profile_label"]),
        "config: power-profile label is missing",
    )
    return value


def effective_config(base: Mapping[str, Any], execution_mode: str) -> dict[str, Any]:
    value = copy.deepcopy(dict(base))
    require(
        execution_mode in {"production_q22", "smoke_q8"},
        "execution mode is invalid",
    )
    if execution_mode == "smoke_q8":
        value.update({"qubits": 8, "block_bits": 4, "target": 6})
        value["timed_protocol"] = {
            "warmup_iterations": 1,
            "measured_iterations": 2,
            "final_export": False,
        }
    return value


def build_schedule(
    binary: pathlib.Path, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    schedule = v3.build_schedule(binary, config)
    for task in schedule:
        task["thermal_epoch"] = (
            THERMAL_EPOCH if task["role"] in CAMPAIGN_ROLES else None
        )
    return schedule


def trusted_executable_identity(path: pathlib.Path) -> dict[str, Any]:
    """Return a stable identity only for the fixed trusted tegrastats path."""

    require(path == TRUSTED_TEGRSTATS, "collector path is not /usr/bin/tegrastats")
    identity = telemetry._executable_identity(str(path))
    require(
        identity.get("requested_path") == str(path)
        and identity.get("resolved_path") == str(path)
        and identity.get("root_owned") is True
        and identity.get("group_or_world_writable") is False
        and identity.get("uid") == 0
        and stat.S_IMODE(int(identity.get("mode", 0))) & 0o022 == 0
        and re.fullmatch(r"[0-9a-f]{64}", str(identity.get("sha256"))) is not None,
        "collector executable identity is untrusted",
    )
    return identity


def _copy_stable_file(
    source: pathlib.Path,
    destination: pathlib.Path,
    *,
    executable: bool = False,
) -> dict[str, Any]:
    source = source.resolve(strict=True)
    before = source.stat()
    before_fingerprint = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_mode,
    )
    payload = source.read_bytes()
    source_digest = sha256_bytes(payload)
    after = source.stat()
    after_fingerprint = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_mode,
    )
    require(
        before_fingerprint == after_fingerprint
        and source_digest == sha256_file(source),
        f"artifact changed while reading: {source}",
    )
    atomic_bytes(destination, payload, replace=False)
    os.chmod(destination, 0o755 if executable else 0o644)
    require(
        sha256_file(destination) == source_digest,
        f"artifact changed while copying: {source}",
    )
    return {
        "source_path": str(source),
        "path": destination.as_posix(),
        "sha256": source_digest,
        "bytes": len(payload),
        "source_device": before.st_dev,
        "source_inode": before.st_ino,
        "source_mtime_ns": before.st_mtime_ns,
        "executable": executable,
    }


def _artifact_record(
    record: Mapping[str, Any], output_dir: pathlib.Path
) -> dict[str, Any]:
    value = dict(record)
    path = pathlib.Path(str(value["path"]))
    value["path"] = path.relative_to(output_dir).as_posix()
    return value


def _file_identity(path: pathlib.Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    metadata = resolved.stat()
    require(stat.S_ISREG(metadata.st_mode), f"dependency is not a file: {path}")
    return {
        "requested_path": str(path),
        "resolved_path": str(resolved),
        "sha256": sha256_file(resolved),
        "bytes": metadata.st_size,
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "mode": stat.S_IMODE(metadata.st_mode),
        "uid": metadata.st_uid,
        "gid": metadata.st_gid,
        "mtime_ns": metadata.st_mtime_ns,
    }


def capture_runtime_dependencies(
    binary: pathlib.Path, output_dir: pathlib.Path
) -> dict[str, Any]:
    """Hash-bind dynamic dependencies; copying CUDA libraries is unnecessary."""

    destination = output_dir / "artifacts" / "dependencies"
    destination.mkdir(parents=True, exist_ok=True)
    if binary.read_bytes()[:4] != b"\x7fELF":
        result = {
            "schema_version": 1,
            "record_type": "runtime_dependency_identity_v4",
            "status": "not_applicable_non_elf_test_binary",
            "binary_sha256": sha256_file(binary),
            "ldd": None,
            "libraries": [],
        }
        path = destination / "runtime-dependencies.json"
        atomic_json(path, result, replace=False)
        return {
            "path": path.relative_to(output_dir).as_posix(),
            "sha256": sha256_file(path),
            "status": result["status"],
            "libraries": 0,
        }

    ldd = pathlib.Path("/usr/bin/ldd")
    ldd_identity = _file_identity(ldd)
    completed = subprocess.run(
        [str(ldd), str(binary)],
        check=False,
        capture_output=True,
        timeout=60,
        env={
            "LC_ALL": "C",
            "LANG": "C",
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        },
    )
    raw = completed.stdout + completed.stderr
    raw_path = destination / "ldd.txt"
    atomic_bytes(raw_path, raw, replace=False)
    require(completed.returncode == 0, "ldd dependency scan failed")
    text = raw.decode("utf-8", errors="strict")
    require("not found" not in text, "runtime dependency is unresolved")
    paths: set[pathlib.Path] = set()
    for line in text.splitlines():
        match = re.search(r"=>\s+(/[^\s]+)\s+\(", line)
        if match is None:
            match = re.match(r"\s*(/[^\s]+)\s+\(", line)
        if match is not None:
            paths.add(pathlib.Path(match.group(1)))
    require(paths, "ldd returned no absolute runtime dependencies")
    libraries = [_file_identity(path) for path in sorted(paths)]
    result = {
        "schema_version": 1,
        "record_type": "runtime_dependency_identity_v4",
        "status": "hash_bound_external_runtime_libraries",
        "binary_sha256": sha256_file(binary),
        "ldd": ldd_identity,
        "ldd_output": {
            "path": raw_path.relative_to(output_dir).as_posix(),
            "sha256": sha256_file(raw_path),
            "bytes": raw_path.stat().st_size,
        },
        "libraries": libraries,
        "audit_scope": (
            "The benchmark and runner sources are copied into the run; large "
            "CUDA/cuQuantum/system libraries remain external but every "
            "resolved file is path, metadata, and SHA-256 bound."
        ),
    }
    path = destination / "runtime-dependencies.json"
    atomic_json(path, result, replace=False)
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256_file(path),
        "status": result["status"],
        "libraries": len(libraries),
        "ldd_output_path": raw_path.relative_to(output_dir).as_posix(),
    }


def seal_artifacts(
    *,
    output_dir: pathlib.Path,
    config_path: pathlib.Path,
    platform_path: pathlib.Path,
    binary_path: pathlib.Path,
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    records["config"] = _artifact_record(
        _copy_stable_file(
            config_path, output_dir / "artifacts/config/campaign-v4.json"
        ),
        output_dir,
    )
    records["platform_profile"] = _artifact_record(
        _copy_stable_file(
            platform_path, output_dir / "artifacts/config/platform.json"
        ),
        output_dir,
    )
    records["binary"] = _artifact_record(
        _copy_stable_file(
            binary_path,
            output_dir / "artifacts/bin/cuda_gate_bench",
            executable=True,
        ),
        output_dir,
    )
    sources: list[dict[str, Any]] = []
    for relative in SOURCE_FILES:
        source = resolve_repo_path(relative)
        record = _copy_stable_file(
            source,
            output_dir / "artifacts" / relative,
            executable=relative.endswith(".py"),
        )
        sources.append(_artifact_record(record, output_dir))
    records["sources"] = sources
    sealed_binary = output_dir / records["binary"]["path"]
    records["runtime_dependencies"] = capture_runtime_dependencies(
        sealed_binary, output_dir
    )
    return records


def capture_environment() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "record_type": "sparseq_diagonal_campaign_environment_v4",
        "captured_at_utc": utc_now(),
        "captured_at_monotonic_ns": time.monotonic_ns(),
        "monotonic_clock": "CLOCK_MONOTONIC",
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "kernel_release": platform.release(),
        "python_version": platform.python_version(),
        "python_executable": _file_identity(pathlib.Path(sys.executable)),
        "capture_euid": os.geteuid(),
        "boot_id_sha256": v3.boot_id_sha256(),
        "source": v3.source_identity(),
        "operator_clock_lock_asserted": (
            os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
        ),
        "ambient_environment_policy": (
            "Only SPARSEQ_CLOCKS_VERIFIED is interpreted; no password, token, "
            "or general environment value is serialized."
        ),
    }


def seal_preflight_input(
    path: pathlib.Path | None, output_dir: pathlib.Path
) -> dict[str, Any]:
    if path is None:
        return {
            "supplied": False,
            "path": None,
            "source_path": None,
            "source_sha256": None,
            "sealed_sha256": None,
        }
    source = path.resolve()
    require(source.is_file(), "clock preflight input is not a file")
    record = _copy_stable_file(
        source, output_dir / "environment/clock-preflight.json"
    )
    return {
        "supplied": True,
        "path": pathlib.Path(record["path"]).relative_to(output_dir).as_posix(),
        "source_path": str(source),
        "source_sha256": record["sha256"],
        "sealed_sha256": record["sha256"],
    }


def derive_preflight_status(
    sealed: Mapping[str, Any],
    *,
    output_dir: pathlib.Path,
    platform_profile: Mapping[str, Any],
    first_sample_monotonic_ns: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Revalidate the sealed envelope; manifest status fields are ignored."""

    if sealed.get("supplied") is not True:
        return (
            {
                "status": "missing",
                "accepted_type": None,
                "validation_reasons": ["clock_preflight_not_supplied"],
                "records_sha256": value_digest([]),
            },
            [],
        )
    reasons: list[str] = []
    records: list[dict[str, Any]] = []
    accepted_type: str | None = None
    try:
        relative = _safe_relative(str(sealed.get("path")))
        path = output_dir / relative
        require(path.is_file(), "sealed clock preflight is missing")
        require(
            sha256_file(path) == sealed.get("sealed_sha256"),
            "sealed clock preflight hash differs",
        )
        envelope = read_json(path)
        require(isinstance(envelope, dict), "clock preflight is not an object")
        accepted_type = envelope.get("record_type")
        require(
            accepted_type
            in {
                "jetson_readonly_clock_preflight",
                "jetson_root_clock_preflight",
            },
            "clock preflight record type differs",
        )
        require(envelope.get("schema_version") == 1, "preflight schema differs")
        require(envelope.get("status") == "PASS", "preflight envelope is not PASS")
        require(
            envelope.get("validation_reasons") == [],
            "preflight envelope contains validation reasons",
        )
        require(
            envelope.get("platform_profile_sha256")
            == value_digest(platform_profile),
            "preflight platform profile digest differs",
        )
        raw_records = envelope.get("records")
        require(isinstance(raw_records, list), "preflight records are missing")
        require(
            all(isinstance(item, dict) for item in raw_records),
            "preflight record is not an object",
        )
        records = list(raw_records)
        reasons.extend(
            telemetry.validate_clock_preflight(
                records,
                contract=platform_profile.get("evidence_clock_contract"),
                first_sample_monotonic_ns=first_sample_monotonic_ns,
            )
        )
        require(
            envelope.get("boot_id_sha256") == v3.boot_id_sha256(),
            "preflight boot ID differs",
        )
    except (CampaignError, OSError, TypeError, ValueError) as error:
        reasons.append(str(error))
    reasons = list(dict.fromkeys(reasons))
    return (
        {
            "status": "PASS" if not reasons else "invalid",
            "accepted_type": accepted_type,
            "validation_reasons": reasons,
            "records_sha256": value_digest(records),
        },
        records,
    )


def validate_exact_jsonl_output(
    payload: bytes,
    config: Mapping[str, Any],
    task: Mapping[str, Any],
) -> dict[str, Any]:
    rows = decode_jsonl_bytes(payload, str(task["task_id"]))
    for index, row in enumerate(rows):
        record_type = row.get("record_type")
        require(
            record_type in V4_SCHEMA_FIELDS_BY_RECORD_TYPE,
            f"{task['task_id']}: row {index} has unknown record type",
        )
        expected = set(V4_SCHEMA_FIELDS_BY_RECORD_TYPE[str(record_type)])
        actual = set(row)
        require(
            actual == expected,
            f"{task['task_id']}: row {index} exact schema differs; "
            f"missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}",
        )
    legacy_rows = []
    for row in rows:
        additions = V4_SCHEMA_ADDITIONS[str(row["record_type"])]
        legacy_rows.append(
            {key: value for key, value in row.items() if key not in additions}
        )
    legacy_payload = b"".join(
        canonical_bytes(row) + b"\n" for row in legacy_rows
    )
    return v3.validate_jsonl_output(legacy_payload, config, task)


def _file_evidence(path: pathlib.Path, output_dir: pathlib.Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _terminate_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5.0)


def execute_task(
    task: Mapping[str, Any],
    *,
    output_dir: pathlib.Path,
    config: Mapping[str, Any],
    timeout_seconds: float,
    manifest: dict[str, Any],
    manifest_path: pathlib.Path,
) -> dict[str, Any] | None:
    """Execute one declared argv in its own process group and retain failures."""

    task_id = str(task["task_id"])
    stdout_path = output_dir / _safe_relative(str(task["stdout_path"]))
    stderr_path = output_dir / _safe_relative(str(task["stderr_path"]))
    require(
        not stdout_path.exists() and not stderr_path.exists(),
        f"{task_id}: refusing to overwrite task output",
    )
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_fd, stdout_temp_name = tempfile.mkstemp(
        dir=stdout_path.parent, prefix=f".{stdout_path.name}.", suffix=".tmp"
    )
    stderr_fd, stderr_temp_name = tempfile.mkstemp(
        dir=stderr_path.parent, prefix=f".{stderr_path.name}.", suffix=".tmp"
    )
    stdout_temp = pathlib.Path(stdout_temp_name)
    stderr_temp = pathlib.Path(stderr_temp_name)
    started_utc = utc_now()
    started_ns = time.monotonic_ns()
    manifest.update(
        {
            "phase": "running",
            "active_task_id": task_id,
            "updated_at_utc": started_utc,
            "updated_at_monotonic_ns": started_ns,
        }
    )
    atomic_json(manifest_path, manifest, replace=True)
    process: subprocess.Popen[bytes] | None = None
    return_code: int | None = None
    task_error: BaseException | None = None
    try:
        environment = os.environ.copy()
        environment["SPARSEQ_POWER_PROFILE"] = str(config["power_profile_label"])
        with os.fdopen(stdout_fd, "wb", closefd=True) as stdout_stream:
            with os.fdopen(stderr_fd, "wb", closefd=True) as stderr_stream:
                try:
                    process = subprocess.Popen(
                        list(task["argv"]),
                        cwd=ROOT,
                        env=environment,
                        stdout=stdout_stream,
                        stderr=stderr_stream,
                        start_new_session=True,
                    )
                    try:
                        return_code = process.wait(timeout=timeout_seconds)
                    except BaseException:
                        _terminate_group(process)
                        raise
                except BaseException as error:
                    task_error = error
                stdout_stream.flush()
                os.fsync(stdout_stream.fileno())
                stderr_stream.flush()
                os.fsync(stderr_stream.fileno())
        stdout_payload = stdout_temp.read_bytes()
        audit: dict[str, Any] | None = None
        if task_error is None and return_code == 0:
            try:
                audit = (
                    v3.validate_capability_output(stdout_payload)
                    if task["role"] == "capability_probe"
                    else validate_exact_jsonl_output(stdout_payload, config, task)
                )
            except BaseException as error:
                task_error = error
        if task_error is None and return_code == 0:
            publish_new_file(stdout_temp, stdout_path)
            publish_new_file(stderr_temp, stderr_path)
            status = "completed"
            stdout_evidence = _file_evidence(stdout_path, output_dir)
            stderr_evidence = _file_evidence(stderr_path, output_dir)
            error_summary = None
        else:
            failed_root = output_dir / "failed"
            failed_root.mkdir(parents=True, exist_ok=True)
            stem = task_id.replace(":", "_")
            failed_stdout = failed_root / f"{stem}.stdout.partial"
            failed_stderr = failed_root / f"{stem}.stderr.partial"
            publish_new_file(stdout_temp, failed_stdout)
            publish_new_file(stderr_temp, failed_stderr)
            status = (
                "timeout"
                if isinstance(task_error, subprocess.TimeoutExpired)
                else "failed"
            )
            stdout_evidence = _file_evidence(failed_stdout, output_dir)
            stderr_evidence = _file_evidence(failed_stderr, output_dir)
            error_summary = {
                "type": (
                    type(task_error).__name__
                    if task_error is not None
                    else "ProcessExitError"
                ),
                "message": (
                    str(task_error)
                    if task_error is not None
                    else f"benchmark exited with code {return_code}"
                ),
            }
        completed_ns = time.monotonic_ns()
        completed_utc = utc_now()
        launch = {
            "schema_version": 1,
            "schedule_index": task["schedule_index"],
            "task_id": task_id,
            "role": task["role"],
            "block_index": task["block_index"],
            "variant": task["variant"],
            "thermal_epoch": task["thermal_epoch"],
            "argv": list(task["argv"]),
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "started_at_monotonic_ns": started_ns,
            "completed_at_monotonic_ns": completed_ns,
            "duration_ns": completed_ns - started_ns,
            "monotonic_clock": "CLOCK_MONOTONIC",
            "process_group_isolated": True,
            "return_code": return_code,
            "status": status,
            "stdout": stdout_evidence,
            "stderr": stderr_evidence,
            "audit_sha256": value_digest(audit) if audit is not None else None,
            "error": error_summary,
        }
        manifest["launches"].append(launch)
        manifest.update(
            {
                "active_task_id": None,
                "updated_at_utc": completed_utc,
                "updated_at_monotonic_ns": completed_ns,
            }
        )
        atomic_json(manifest_path, manifest, replace=True)
        if status != "completed":
            if isinstance(task_error, (CampaignTermination, KeyboardInterrupt)):
                raise task_error
            if task_error is not None:
                raise CampaignError(
                    f"{task_id}: {type(task_error).__name__}: {task_error}"
                ) from task_error
            raise CampaignError(f"{task_id}: benchmark exited with {return_code}")
        return audit
    except BaseException:
        if process is not None:
            _terminate_group(process)
        stdout_temp.unlink(missing_ok=True)
        stderr_temp.unlink(missing_ok=True)
        raise


def load_telemetry_samples(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = decode_jsonl_bytes(path.read_bytes(), str(path))
    require(
        all(row.get("record_type") == "tegrastats_sample" for row in rows),
        "telemetry capture contains a non-sample record",
    )
    return rows


def derive_source_cleanliness(environment: Mapping[str, Any]) -> dict[str, Any]:
    source = environment.get("source")
    reasons: list[str] = []
    if not isinstance(source, dict) or source.get("git_repository") is not True:
        reasons.append("source_git_repository_unavailable")
    else:
        if source.get("git_dirty") is not False:
            reasons.append("source_worktree_dirty_or_unknown")
        if not isinstance(source.get("git_sha"), str) or not source["git_sha"]:
            reasons.append("source_git_sha_unavailable")
        for field in (
            "working_tree_status_sha256",
            "tracked_worktree_sha256",
        ):
            if re.fullmatch(r"[0-9a-f]{64}", str(source.get(field))) is None:
                reasons.append(f"source_{field}_unavailable")
    return {
        "status": "PASS" if not reasons else "FAIL",
        "clean": not reasons,
        "reasons": reasons,
        "git_sha": source.get("git_sha") if isinstance(source, dict) else None,
        "git_dirty": source.get("git_dirty") if isinstance(source, dict) else None,
        "source_identity_sha256": value_digest(source),
    }


def derive_hardware_qualification(
    *,
    platform_profile: dict[str, Any],
    environment: Mapping[str, Any],
    samples: Sequence[dict[str, Any]],
    joins: Sequence[dict[str, Any]],
    preflight: Mapping[str, Any],
    preflight_records: Sequence[dict[str, Any]],
    collector_identity: Mapping[str, Any],
) -> dict[str, Any]:
    engine = telemetry.evaluate_claim_qualification(
        platform_profile,
        operator_lock_asserted=(
            environment.get("operator_clock_lock_asserted") is True
        ),
        samples=samples,
        task_joins=joins,
        clock_preflight_records=preflight_records,
    )
    strict_brackets = all(
        item.get("nearest_sample_before_index") is not None
        and item.get("nearest_sample_after_index") is not None
        and isinstance(item.get("nearest_sample_before_gap_ns"), int)
        and isinstance(item.get("nearest_sample_after_gap_ns"), int)
        and int(item["nearest_sample_before_gap_ns"])
        <= 2 * TELEMETRY_INTERVAL_MS * 1_000_000
        and int(item["nearest_sample_after_gap_ns"])
        <= 2 * TELEMETRY_INTERVAL_MS * 1_000_000
        for item in joins
    )
    wrapper_reasons: list[str] = []
    if preflight.get("status") != "PASS":
        wrapper_reasons.append("sealed_preflight_missing_or_invalid")
    if collector_identity.get("stable") is not True:
        wrapper_reasons.append("tegrastats_identity_unstable")
    if collector_identity.get("trusted_absolute_identity") is not True:
        wrapper_reasons.append("tegrastats_identity_untrusted")
    if len(joins) != 20 or not strict_brackets:
        wrapper_reasons.append("timed_or_replay_launch_not_strictly_bracketed")
    reasons = list(dict.fromkeys([*engine["reasons"], *wrapper_reasons]))
    return {
        "qualification": "claim_eligible" if not reasons else "exploratory_only",
        "final": True,
        "reasons": reasons,
        "evaluate_claim_qualification_result": engine,
        "operator_assertion_role": (
            "supplementary sealed assertion only; it cannot override missing "
            "or failed preflight, clock/sysfs coverage, throttling, thermal, "
            "collector-identity, or task-bracketing evidence"
        ),
        "preflight_status": preflight.get("status"),
        "preflight_records_sha256": preflight.get("records_sha256"),
        "collector_identity_sha256": value_digest(collector_identity),
        "timed_and_replay_launches": len(joins),
        "all_launches_covered": (
            len(joins) == 20
            and all(item.get("telemetry_join_status") == "covered" for item in joins)
        ),
        "all_launches_strictly_bracketed": len(joins) == 20 and strict_brackets,
    }


def derive_state_identity_evidence(
    audits: Mapping[str, Mapping[str, Any]],
    schedule: Sequence[Mapping[str, Any]],
    launches: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    tasks = {
        (str(item["role"]), int(item["block_index"]), str(item["variant"])): item
        for item in schedule
        if item["role"] in CAMPAIGN_ROLES
    }
    launch_by_id = {str(item["task_id"]): item for item in launches}
    observations: list[dict[str, Any]] = []
    for block_index in range(5):
        on_task = tasks[("correctness_replay", block_index, "on")]
        off_task = tasks[("correctness_replay", block_index, "off")]
        on_audit = audits[str(on_task["task_id"])]
        off_audit = audits[str(off_task["task_id"])]
        for density in v3.DENSITIES:
            density_id = format(density, ".12g")
            on_cell = on_audit["cells"][density_id]
            off_cell = off_audit["cells"][density_id]
            observations.append(
                {
                    "block_index": block_index,
                    "density": density,
                    "case_id": on_cell["case_id"],
                    "pre_state_digest": on_cell["pre_state_digest"],
                    "gate_semantic_digest": on_cell["gate_semantic_digest"],
                    "on_final_state_digests": on_cell["final_state_digests"],
                    "off_final_state_digests": off_cell["final_state_digests"],
                    "on_numerical_differential": on_cell[
                        "numerical_differential"
                    ],
                    "off_numerical_differential": off_cell[
                        "numerical_differential"
                    ],
                    "on_raw_file_sha256": launch_by_id[
                        str(on_task["task_id"])
                    ]["stdout"]["sha256"],
                    "off_raw_file_sha256": launch_by_id[
                        str(off_task["task_id"])
                    ]["stdout"]["sha256"],
                }
            )
    matches = all(
        item["on_final_state_digests"] == item["off_final_state_digests"]
        for item in observations
    )
    return {
        "schema_version": 1,
        "record_type": "state_identity_evidence_v4",
        "status": "PASS" if matches else "FAIL",
        "observations": observations,
        "observations_sha256": value_digest(observations),
        "observed_on_off_fnv1a64_match": matches,
        "state_digest_algorithm": "fnv1a64-noncryptographic",
        "cryptographic_full_state_digest_available": False,
        "sha256_binding_scope": (
            "SHA-256 binds each complete on/off JSONL file and this canonical "
            "comparison record; it is not a SHA-256 digest of amplitudes."
        ),
        "limitation": config["evidence_contract"]["state_identity_limitation"],
        "eligible_claim": (
            "observed FNV-1a-64 equality plus full-state numerical "
            "dense/sparse differential within the declared tolerance"
        ),
        "ineligible_claim": "cryptographic proof of bit-identical amplitudes",
    }


def derive_promotion_decision(
    *,
    execution_mode: str,
    hardware: Mapping[str, Any],
    source: Mapping[str, Any],
    campaign_validation: Mapping[str, Any],
    state_identity: Mapping[str, Any],
) -> dict[str, Any]:
    checks = {
        "production_execution_mode": execution_mode == "production_q22",
        "hardware_telemetry_claim_eligible": (
            hardware.get("qualification") == "claim_eligible"
        ),
        "source_clean": source.get("clean") is True,
        "campaign_correctness_pass": campaign_validation.get("status") == "PASS",
        "state_identity_observation_pass": state_identity.get("status") == "PASS",
    }
    reasons = [key for key, passed in checks.items() if not passed]
    return {
        "paper_promotion_eligible": not reasons,
        "checks": checks,
        "reasons": reasons,
        "hardware_qualification_is_independent": True,
        "dirty_source_never_relabels_hardware_telemetry": True,
        "state_identity_claim_scope": state_identity.get("eligible_claim"),
        "cryptographic_bit_identity_claim_eligible": False,
    }


def build_inventory(output_dir: pathlib.Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for root_name in INVENTORIED_ROOTS:
        root = output_dir / root_name
        if not root.is_dir():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            relative = path.relative_to(output_dir).as_posix()
            entry = _file_evidence(path, output_dir)
            entry["records"] = None
            if path.suffix == ".jsonl":
                entry["records"] = len(
                    decode_jsonl_bytes(path.read_bytes(), relative)
                )
            entries.append(entry)
    paths = [str(item["path"]) for item in entries]
    require(len(paths) == len(set(paths)), "inventory paths are duplicated")
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "files": entries,
        "inventory_digest": value_digest(entries),
        "inventoried_roots": list(INVENTORIED_ROOTS),
    }


def verify_inventory(output_dir: pathlib.Path, inventory: Mapping[str, Any]) -> None:
    require(
        inventory.get("schema_version") == 1
        and inventory.get("experiment") == EXPERIMENT
        and inventory.get("inventoried_roots") == list(INVENTORIED_ROOTS),
        "inventory identity differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list), "inventory file list is missing")
    observed: set[str] = set()
    for entry in files:
        require(isinstance(entry, dict), "inventory entry is invalid")
        relative = str(entry.get("path"))
        require(relative not in observed, "inventory path is duplicated")
        path = output_dir / _safe_relative(relative)
        require(
            path.is_file()
            and entry.get("sha256") == sha256_file(path)
            and entry.get("bytes") == path.stat().st_size,
            f"inventory evidence differs: {relative}",
        )
        if entry.get("records") is not None:
            require(
                entry["records"]
                == len(decode_jsonl_bytes(path.read_bytes(), relative)),
                f"inventory JSONL record count differs: {relative}",
            )
        observed.add(relative)
    actual = {
        path.relative_to(output_dir).as_posix()
        for root_name in INVENTORIED_ROOTS
        for root in (output_dir / root_name,)
        if root.is_dir()
        for path in root.rglob("*")
        if path.is_file()
    }
    require(observed == actual, "inventory does not exhaust on-disk evidence")
    require(
        inventory.get("inventory_digest") == value_digest(files),
        "inventory aggregate digest differs",
    )
    failed = output_dir / "failed"
    require(
        not failed.is_dir()
        or not any(path.is_file() for path in failed.rglob("*")),
        "sealed campaign contains failed/partial evidence",
    )


def partial_inventory(output_dir: pathlib.Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for root_name in INVENTORIED_ROOTS:
        root = output_dir / root_name
        if root.is_dir():
            entries.extend(
                _file_evidence(path, output_dir)
                for path in sorted(item for item in root.rglob("*") if item.is_file())
            )
    inventory = output_dir / "run-inventory.json"
    if inventory.is_file():
        entries.append(_file_evidence(inventory, output_dir))
    return sorted(entries, key=lambda item: str(item["path"]))


def _load_environment(output_dir: pathlib.Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    evidence = manifest.get("environment")
    require(isinstance(evidence, dict), "environment evidence is missing")
    path = output_dir / _safe_relative(str(evidence.get("path")))
    require(
        path.is_file() and evidence.get("sha256") == sha256_file(path),
        "environment evidence hash differs",
    )
    value = read_json(path)
    require(isinstance(value, dict), "environment evidence is invalid")
    return value


def _verify_artifacts(
    output_dir: pathlib.Path, artifacts: Mapping[str, Any]
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    for key in ("config", "platform_profile", "binary"):
        record = artifacts.get(key)
        require(isinstance(record, dict), f"artifact {key} is missing")
        path = output_dir / _safe_relative(str(record.get("path")))
        require(
            path.is_file()
            and record.get("sha256") == sha256_file(path)
            and record.get("bytes") == path.stat().st_size,
            f"artifact {key} changed",
        )
    sources = artifacts.get("sources")
    require(
        isinstance(sources, list) and len(sources) == len(SOURCE_FILES),
        "runner source artifact set differs",
    )
    source_paths = {str(item.get("path")) for item in sources if isinstance(item, dict)}
    expected_sources = {f"artifacts/{relative}" for relative in SOURCE_FILES}
    require(source_paths == expected_sources, "runner source snapshot set differs")
    for record in sources:
        path = output_dir / _safe_relative(str(record["path"]))
        require(
            path.is_file()
            and record.get("sha256") == sha256_file(path)
            and record.get("bytes") == path.stat().st_size,
            f"runner source artifact changed: {record.get('path')}",
        )
        relative_source = str(record["path"]).removeprefix("artifacts/")
        current_source = resolve_repo_path(relative_source)
        require(
            current_source.is_file()
            and sha256_file(current_source) == record.get("sha256"),
            f"active verifier source differs from sealed source: "
            f"{relative_source}",
        )
    dependencies = artifacts.get("runtime_dependencies")
    require(isinstance(dependencies, dict), "runtime dependency artifact is missing")
    dependency_path = output_dir / _safe_relative(str(dependencies.get("path")))
    require(
        dependency_path.is_file()
        and dependencies.get("sha256") == sha256_file(dependency_path),
        "runtime dependency artifact changed",
    )
    dependency_payload = read_json(dependency_path)
    require(
        isinstance(dependency_payload, dict)
        and dependency_payload.get("schema_version") == 1
        and dependency_payload.get("record_type")
        == "runtime_dependency_identity_v4"
        and dependency_payload.get("binary_sha256")
        == artifacts["binary"]["sha256"],
        "runtime dependency payload identity differs",
    )
    status = dependency_payload.get("status")
    if status == "not_applicable_non_elf_test_binary":
        require(
            (output_dir / _safe_relative(str(artifacts["binary"]["path"])))
            .read_bytes()[:4]
            != b"\x7fELF"
            and dependency_payload.get("ldd") is None
            and dependency_payload.get("libraries") == [],
            "non-ELF dependency declaration differs",
        )
    else:
        require(
            status == "hash_bound_external_runtime_libraries",
            "runtime dependency status differs",
        )
        ldd_identity = dependency_payload.get("ldd")
        require(
            isinstance(ldd_identity, dict)
            and _file_identity(pathlib.Path("/usr/bin/ldd")) == ldd_identity,
            "ldd executable identity changed",
        )
        ldd_output = dependency_payload.get("ldd_output")
        require(isinstance(ldd_output, dict), "ldd output identity is missing")
        ldd_path = output_dir / _safe_relative(str(ldd_output.get("path")))
        require(
            ldd_path.is_file()
            and ldd_output.get("sha256") == sha256_file(ldd_path)
            and ldd_output.get("bytes") == ldd_path.stat().st_size,
            "ldd output changed",
        )
        libraries = dependency_payload.get("libraries")
        require(
            isinstance(libraries, list) and bool(libraries),
            "runtime library identity set is missing",
        )
        requested_paths: set[str] = set()
        for identity in libraries:
            require(
                isinstance(identity, dict)
                and isinstance(identity.get("requested_path"), str)
                and identity["requested_path"] not in requested_paths,
                "runtime library identity is invalid or duplicated",
            )
            requested_paths.add(identity["requested_path"])
            require(
                _file_identity(pathlib.Path(identity["requested_path"]))
                == identity,
                f"runtime library changed: {identity['requested_path']}",
            )
    return (
        output_dir / _safe_relative(str(artifacts["config"]["path"])),
        output_dir / _safe_relative(str(artifacts["platform_profile"]["path"])),
        output_dir / _safe_relative(str(artifacts["binary"]["path"])),
    )


def _validate_launches(
    launches: Sequence[Mapping[str, Any]],
    schedule: Sequence[Mapping[str, Any]],
) -> None:
    v3.validate_launch_log(launches, schedule)
    for launch, task in zip(launches, schedule, strict=True):
        require(
            launch.get("thermal_epoch") == task.get("thermal_epoch")
            and launch.get("process_group_isolated") is True,
            "launch thermal epoch or process-group contract differs",
        )


def verify_sealed_run(
    output_dir: pathlib.Path,
    *,
    collector_identity_factory: Callable[[pathlib.Path], dict[str, Any]]
    | None = None,
) -> dict[str, Any]:
    """Recompute raw audits, telemetry joins, qualification, and promotion."""

    output_dir = output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed run manifest is missing")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), "sealed run manifest is invalid")
    require(
        manifest.get("schema_version") == 1
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("phase") == "complete",
        "sealed run identity/status differs",
    )
    inventory_record = manifest.get("run_inventory")
    require(isinstance(inventory_record, dict), "run inventory identity is missing")
    inventory_path = output_dir / _safe_relative(str(inventory_record.get("path")))
    require(
        inventory_path.is_file()
        and inventory_record.get("sha256") == sha256_file(inventory_path),
        "run inventory file changed",
    )
    inventory = read_json(inventory_path)
    require(isinstance(inventory, dict), "run inventory is invalid")
    verify_inventory(output_dir, inventory)
    require(
        inventory_record.get("inventory_digest")
        == inventory.get("inventory_digest"),
        "manifest/inventory digest differs",
    )
    artifacts = manifest.get("artifacts")
    require(isinstance(artifacts, dict), "artifact map is missing")
    config_path, platform_path, binary_path = _verify_artifacts(output_dir, artifacts)
    base_config = load_config(config_path)
    execution_mode = str(manifest.get("execution_mode"))
    config = effective_config(base_config, execution_mode)
    platform_profile = read_json(platform_path)
    require(isinstance(platform_profile, dict), "platform profile is invalid")
    schedule = manifest.get("schedule")
    launches = manifest.get("launches")
    require(
        isinstance(schedule, list)
        and isinstance(launches, list)
        and manifest.get("schedule_sha256") == value_digest(schedule),
        "declared schedule or digest differs",
    )
    require(
        schedule == build_schedule(binary_path, config),
        "declared schedule differs from sealed config/binary",
    )
    _validate_launches(launches, schedule)

    audits: dict[str, dict[str, Any]] = {}
    for task, launch in zip(schedule, launches, strict=True):
        stdout = output_dir / _safe_relative(str(launch["stdout"]["path"]))
        stderr = output_dir / _safe_relative(str(launch["stderr"]["path"]))
        for path, evidence, label in (
            (stdout, launch["stdout"], "stdout"),
            (stderr, launch["stderr"], "stderr"),
        ):
            require(
                path.is_file()
                and evidence.get("sha256") == sha256_file(path)
                and evidence.get("bytes") == path.stat().st_size,
                f"launch {task['task_id']} {label} changed",
            )
        audit = (
            v3.validate_capability_output(stdout.read_bytes())
            if task["role"] == "capability_probe"
            else validate_exact_jsonl_output(stdout.read_bytes(), config, task)
        )
        require(
            launch.get("audit_sha256") == value_digest(audit),
            f"launch audit differs: {task['task_id']}",
        )
        if task["role"] in CAMPAIGN_ROLES:
            audits[str(task["task_id"])] = audit
    campaign_validation = v3.validate_campaign_results(audits, schedule)
    require(
        manifest.get("campaign_validation") == campaign_validation,
        "campaign validation does not reproduce",
    )
    state_identity = derive_state_identity_evidence(
        audits, schedule, launches, config
    )
    state_record = manifest.get("state_identity")
    require(isinstance(state_record, dict), "state identity record is missing")
    state_path = output_dir / _safe_relative(str(state_record.get("path")))
    require(
        state_path.is_file()
        and state_record.get("sha256") == sha256_file(state_path)
        and read_json(state_path) == state_identity,
        "state identity evidence does not reproduce",
    )

    telemetry_record = manifest.get("telemetry")
    require(isinstance(telemetry_record, dict), "telemetry identity is missing")
    parsed_path = output_dir / _safe_relative(
        str(telemetry_record.get("parsed_path"))
    )
    raw_path = output_dir / _safe_relative(str(telemetry_record.get("raw_path")))
    identity_path = output_dir / _safe_relative(
        str(telemetry_record.get("collector_identity_path"))
    )
    for path, digest, label in (
        (parsed_path, telemetry_record.get("parsed_sha256"), "parsed telemetry"),
        (raw_path, telemetry_record.get("raw_sha256"), "raw telemetry"),
        (
            identity_path,
            telemetry_record.get("collector_identity_sha256"),
            "collector identity",
        ),
    ):
        require(path.is_file() and digest == sha256_file(path), f"{label} changed")
    samples = load_telemetry_samples(parsed_path)
    collector_identity = read_json(identity_path)
    require(isinstance(collector_identity, dict), "collector identity is invalid")
    live_identity = (
        collector_identity_factory or trusted_executable_identity
    )(TRUSTED_TEGRSTATS)
    require(
        collector_identity.get("before") == live_identity
        and collector_identity.get("after") == live_identity
        and collector_identity.get("stable") is True
        and collector_identity.get("trusted_absolute_identity") is True,
        "sealed collector identity differs from trusted live executable",
    )
    task_intervals = [
        {
            "task_id": launch["task_id"],
            "thermal_epoch": launch["thermal_epoch"],
            "started_at_utc": launch["started_at_utc"],
            "completed_at_utc": launch["completed_at_utc"],
            "started_at_monotonic_ns": launch["started_at_monotonic_ns"],
            "completed_at_monotonic_ns": launch["completed_at_monotonic_ns"],
        }
        for launch in launches
        if launch["role"] in CAMPAIGN_ROLES
    ]
    require(len(task_intervals) == 20, "telemetry task interval set differs")
    intervals_path = output_dir / "telemetry/task-intervals-v4.jsonl"
    joins_path = output_dir / "telemetry/task-sample-joins-v4.jsonl"
    sealed_intervals = decode_jsonl_bytes(
        intervals_path.read_bytes(), str(intervals_path)
    )
    require(sealed_intervals == task_intervals, "task interval evidence differs")
    joins = telemetry.join_tasks_to_samples(
        task_intervals, samples, sampling_interval_ms=TELEMETRY_INTERVAL_MS
    )
    sealed_joins = decode_jsonl_bytes(joins_path.read_bytes(), str(joins_path))
    require(sealed_joins == joins, "task/sample joins do not reproduce")
    environment = _load_environment(output_dir, manifest)
    preflight, records = derive_preflight_status(
        manifest["preflight_input"],
        output_dir=output_dir,
        platform_profile=platform_profile,
        first_sample_monotonic_ns=min(
            int(item["captured_at_monotonic_ns"]) for item in samples
        ),
    )
    require(
        manifest.get("preflight_validation") == preflight,
        "preflight status does not reproduce from the sealed envelope",
    )
    hardware = derive_hardware_qualification(
        platform_profile=platform_profile,
        environment=environment,
        samples=samples,
        joins=joins,
        preflight=preflight,
        preflight_records=records,
        collector_identity=collector_identity,
    )
    source = derive_source_cleanliness(environment)
    promotion = derive_promotion_decision(
        execution_mode=execution_mode,
        hardware=hardware,
        source=source,
        campaign_validation=campaign_validation,
        state_identity=state_identity,
    )
    require(
        manifest.get("hardware_telemetry_qualification") == hardware,
        "hardware/telemetry qualification does not reproduce",
    )
    require(
        manifest.get("source_cleanliness") == source,
        "source cleanliness does not reproduce",
    )
    require(
        manifest.get("promotion_decision") == promotion,
        "paper promotion decision does not reproduce",
    )
    require(
        not (
            source.get("clean") is not True
            and promotion.get("paper_promotion_eligible") is True
        ),
        "dirty source was relabeled paper-promotion eligible",
    )
    require(
        not (
            preflight.get("status") != "PASS"
            and hardware.get("qualification") == "claim_eligible"
        ),
        "missing/invalid preflight was relabeled hardware PASS",
    )
    return manifest


def create_initial_manifest(
    *,
    execution_mode: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    timestamp = utc_now()
    monotonic_ns = time.monotonic_ns()
    return {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "execution_mode": execution_mode,
        "status": "incomplete",
        "phase": "initialized",
        "started_at_utc": timestamp,
        "started_at_monotonic_ns": monotonic_ns,
        "updated_at_utc": timestamp,
        "updated_at_monotonic_ns": monotonic_ns,
        "monotonic_clock": "CLOCK_MONOTONIC",
        "active_task_id": None,
        "failure": None,
        "artifacts": None,
        "environment": None,
        "preflight_input": None,
        "preflight_validation": None,
        "schedule": None,
        "schedule_sha256": None,
        "launch_timeout_seconds": timeout_seconds,
        "launches": [],
        "telemetry": None,
        "campaign_validation": None,
        "state_identity": None,
        "hardware_telemetry_qualification": None,
        "source_cleanliness": None,
        "promotion_decision": {
            "paper_promotion_eligible": False,
            "checks": {},
            "reasons": ["campaign_incomplete"],
        },
        "run_inventory": None,
        "partial_file_inventory": [],
    }


def _write_jsonl_new(path: pathlib.Path, rows: Iterable[Mapping[str, Any]]) -> None:
    payload = b"".join(canonical_bytes(dict(row)) + b"\n" for row in rows)
    atomic_bytes(path, payload, replace=False)


def run_campaign(
    *,
    config_path: pathlib.Path,
    binary_override: pathlib.Path | None,
    output_dir: pathlib.Path,
    clock_preflight: pathlib.Path | None,
    timeout_seconds: float,
    dry_run: bool,
    smoke_q8: bool,
    capture_factory: Callable[..., Any] | None = None,
    collector_identity_factory: Callable[[pathlib.Path], dict[str, Any]]
    | None = None,
) -> dict[str, Any]:
    require(
        math.isfinite(timeout_seconds) and timeout_seconds > 0.0,
        "timeout must be positive and finite",
    )
    execution_mode = "smoke_q8" if smoke_q8 else "production_q22"
    config_path = config_path.resolve(strict=True)
    base_config = load_config(config_path)
    config = effective_config(base_config, execution_mode)
    platform_path = resolve_repo_path(str(base_config["platform_profile"]))
    require(platform_path.is_file(), "platform profile is missing")
    binary_path = (
        binary_override.resolve()
        if binary_override is not None
        else resolve_repo_path(str(base_config["binary"]))
    )
    require(
        binary_path.is_file() and os.access(binary_path, os.X_OK),
        "cuda_gate_bench is missing or not executable",
    )
    output_dir = output_dir.absolute()
    if output_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing run directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    v3._fsync_directory(output_dir.parent)
    manifest_path = output_dir / "manifest.json"
    manifest = create_initial_manifest(
        execution_mode=execution_mode, timeout_seconds=timeout_seconds
    )
    atomic_json(manifest_path, manifest, replace=False)
    capture: Any | None = None
    telemetry_temps: tuple[pathlib.Path, pathlib.Path] | None = None
    try:
        artifacts = seal_artifacts(
            output_dir=output_dir,
            config_path=config_path,
            platform_path=platform_path,
            binary_path=binary_path,
        )
        manifest["artifacts"] = artifacts
        sealed_config_path = output_dir / artifacts["config"]["path"]
        sealed_platform_path = output_dir / artifacts["platform_profile"]["path"]
        sealed_binary_path = output_dir / artifacts["binary"]["path"]
        require(load_config(sealed_config_path) == base_config, "sealed config differs")
        platform_profile = read_json(sealed_platform_path)
        require(isinstance(platform_profile, dict), "platform profile is invalid")
        environment_path = output_dir / "environment/environment-v4.json"
        atomic_json(environment_path, capture_environment(), replace=False)
        manifest["environment"] = _file_evidence(environment_path, output_dir)
        manifest["preflight_input"] = seal_preflight_input(
            clock_preflight, output_dir
        )
        schedule = build_schedule(sealed_binary_path, config)
        manifest["schedule"] = schedule
        manifest["schedule_sha256"] = value_digest(schedule)
        manifest["phase"] = "schedule_declared"
        manifest["updated_at_utc"] = utc_now()
        manifest["updated_at_monotonic_ns"] = time.monotonic_ns()
        atomic_json(manifest_path, manifest, replace=True)

        if dry_run:
            manifest["status"] = "dry_run"
            manifest["phase"] = "complete"
            manifest["failure"] = None
            manifest["promotion_decision"] = {
                "paper_promotion_eligible": False,
                "checks": {"dry_run": False},
                "reasons": ["dry_run"],
            }
            manifest["completed_at_utc"] = utc_now()
            manifest["completed_at_monotonic_ns"] = time.monotonic_ns()
            atomic_json(manifest_path, manifest, replace=True)
            return manifest

        audits: dict[str, dict[str, Any]] = {}
        capability = schedule[0]
        capability_audit = execute_task(
            capability,
            output_dir=output_dir,
            config=config,
            timeout_seconds=timeout_seconds,
            manifest=manifest,
            manifest_path=manifest_path,
        )
        require(capability_audit is not None, "capability audit is missing")

        identity_function = (
            collector_identity_factory or trusted_executable_identity
        )
        collector_before = identity_function(TRUSTED_TEGRSTATS)
        telemetry_dir = output_dir / "telemetry"
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        raw_fd, raw_temp_name = tempfile.mkstemp(
            dir=telemetry_dir, prefix=".tegrastats-v4.", suffix=".log.tmp"
        )
        parsed_fd, parsed_temp_name = tempfile.mkstemp(
            dir=telemetry_dir, prefix=".samples-v4.", suffix=".jsonl.tmp"
        )
        os.close(raw_fd)
        os.close(parsed_fd)
        raw_temp = pathlib.Path(raw_temp_name)
        parsed_temp = pathlib.Path(parsed_temp_name)
        telemetry_temps = (raw_temp, parsed_temp)
        start_capture = capture_factory or telemetry.TegrastatsCapture.start
        capture = start_capture(
            raw_path=raw_temp,
            parsed_path=parsed_temp,
            interval_ms=TELEMETRY_INTERVAL_MS,
            thermal_epoch=THERMAL_EPOCH,
            executable=str(TRUSTED_TEGRSTATS),
            sysfs_root=pathlib.Path("/sys"),
        )
        require(
            getattr(capture, "unavailable", False) is False,
            "tegrastats collector is unavailable",
        )
        telemetry_complete = False
        try:
            time.sleep(2 * TELEMETRY_INTERVAL_MS / 1_000.0)
            for task in schedule[1:]:
                audit = execute_task(
                    task,
                    output_dir=output_dir,
                    config=config,
                    timeout_seconds=timeout_seconds,
                    manifest=manifest,
                    manifest_path=manifest_path,
                )
                require(audit is not None, "benchmark audit is missing")
                audits[str(task["task_id"])] = audit
            telemetry_complete = True
        finally:
            if telemetry_complete:
                time.sleep(2 * TELEMETRY_INTERVAL_MS / 1_000.0)
            if capture is not None:
                capture.stop()
                capture = None
        collector_after = identity_function(TRUSTED_TEGRSTATS)
        collector_identity = {
            "schema_version": 1,
            "record_type": "trusted_tegrastats_identity_v4",
            "required_path": str(TRUSTED_TEGRSTATS),
            "interval_ms": TELEMETRY_INTERVAL_MS,
            "sysfs_merge_required": True,
            "before": collector_before,
            "after": collector_after,
            "stable": collector_before == collector_after,
            "trusted_absolute_identity": (
                collector_before.get("requested_path") == str(TRUSTED_TEGRSTATS)
                and collector_before.get("resolved_path") == str(TRUSTED_TEGRSTATS)
                and collector_before.get("root_owned") is True
                and collector_before.get("group_or_world_writable") is False
            ),
        }
        require(
            collector_identity["stable"]
            and collector_identity["trusted_absolute_identity"],
            "tegrastats identity changed or became untrusted",
        )
        raw_path = telemetry_dir / "tegrastats-v4.log"
        parsed_path = telemetry_dir / "samples-v4.jsonl"
        publish_new_file(raw_temp, raw_path)
        publish_new_file(parsed_temp, parsed_path)
        telemetry_temps = None
        identity_path = telemetry_dir / "collector-identity-v4.json"
        atomic_json(identity_path, collector_identity, replace=False)
        samples = load_telemetry_samples(parsed_path)

        _validate_launches(manifest["launches"], schedule)
        campaign_validation = v3.validate_campaign_results(audits, schedule)
        manifest["campaign_validation"] = campaign_validation
        state_identity = derive_state_identity_evidence(
            audits, schedule, manifest["launches"], config
        )
        state_path = output_dir / "environment/state-identity-v4.json"
        atomic_json(state_path, state_identity, replace=False)
        manifest["state_identity"] = _file_evidence(state_path, output_dir)
        task_intervals = [
            {
                "task_id": launch["task_id"],
                "thermal_epoch": launch["thermal_epoch"],
                "started_at_utc": launch["started_at_utc"],
                "completed_at_utc": launch["completed_at_utc"],
                "started_at_monotonic_ns": launch["started_at_monotonic_ns"],
                "completed_at_monotonic_ns": launch["completed_at_monotonic_ns"],
            }
            for launch in manifest["launches"]
            if launch["role"] in CAMPAIGN_ROLES
        ]
        require(len(task_intervals) == 20, "expected twenty telemetry task intervals")
        intervals_path = telemetry_dir / "task-intervals-v4.jsonl"
        _write_jsonl_new(intervals_path, task_intervals)
        joins = telemetry.join_tasks_to_samples(
            task_intervals,
            samples,
            sampling_interval_ms=TELEMETRY_INTERVAL_MS,
        )
        joins_path = telemetry_dir / "task-sample-joins-v4.jsonl"
        _write_jsonl_new(joins_path, joins)
        first_sample = min(
            int(item["captured_at_monotonic_ns"]) for item in samples
        )
        preflight, preflight_records = derive_preflight_status(
            manifest["preflight_input"],
            output_dir=output_dir,
            platform_profile=platform_profile,
            first_sample_monotonic_ns=first_sample,
        )
        manifest["preflight_validation"] = preflight
        environment = _load_environment(output_dir, manifest)
        hardware = derive_hardware_qualification(
            platform_profile=platform_profile,
            environment=environment,
            samples=samples,
            joins=joins,
            preflight=preflight,
            preflight_records=preflight_records,
            collector_identity=collector_identity,
        )
        source = derive_source_cleanliness(environment)
        promotion = derive_promotion_decision(
            execution_mode=execution_mode,
            hardware=hardware,
            source=source,
            campaign_validation=campaign_validation,
            state_identity=state_identity,
        )
        manifest["hardware_telemetry_qualification"] = hardware
        manifest["source_cleanliness"] = source
        manifest["promotion_decision"] = promotion
        manifest["telemetry"] = {
            "raw_path": raw_path.relative_to(output_dir).as_posix(),
            "raw_sha256": sha256_file(raw_path),
            "parsed_path": parsed_path.relative_to(output_dir).as_posix(),
            "parsed_sha256": sha256_file(parsed_path),
            "samples": len(samples),
            "collector_identity_path": identity_path.relative_to(
                output_dir
            ).as_posix(),
            "collector_identity_sha256": sha256_file(identity_path),
            "task_intervals_path": intervals_path.relative_to(
                output_dir
            ).as_posix(),
            "task_joins_path": joins_path.relative_to(output_dir).as_posix(),
            "interval_ms": TELEMETRY_INTERVAL_MS,
            "thermal_epoch": THERMAL_EPOCH,
        }
        inventory = build_inventory(output_dir)
        inventory_path = output_dir / "run-inventory.json"
        atomic_json(inventory_path, inventory, replace=False)
        manifest["run_inventory"] = {
            "path": inventory_path.relative_to(output_dir).as_posix(),
            "sha256": sha256_file(inventory_path),
            "inventory_digest": inventory["inventory_digest"],
            "files": len(inventory["files"]),
        }
        manifest.update(
            {
                "status": "sealed",
                "phase": "complete",
                "active_task_id": None,
                "failure": None,
                "partial_file_inventory": [],
                "completed_at_utc": utc_now(),
                "completed_at_monotonic_ns": time.monotonic_ns(),
            }
        )
        atomic_json(manifest_path, manifest, replace=True)
        verify_sealed_run(
            output_dir,
            collector_identity_factory=collector_identity_factory,
        )
        return manifest
    except BaseException as error:
        if capture is not None:
            try:
                capture.stop()
            except BaseException:
                pass
        if telemetry_temps is not None:
            failed_root = output_dir / "failed"
            failed_root.mkdir(parents=True, exist_ok=True)
            for temporary, name in zip(
                telemetry_temps,
                ("tegrastats-v4.log.partial", "samples-v4.jsonl.partial"),
                strict=True,
            ):
                if temporary.exists():
                    try:
                        publish_new_file(temporary, failed_root / name)
                    except BaseException:
                        pass
        manifest.update(
            {
                "status": "incomplete",
                "phase": "aborted",
                "aborted_at_utc": utc_now(),
                "aborted_at_monotonic_ns": time.monotonic_ns(),
                "failure": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
                "promotion_decision": {
                    "paper_promotion_eligible": False,
                    "checks": {},
                    "reasons": ["campaign_incomplete"],
                },
            }
        )
        try:
            manifest["partial_file_inventory"] = partial_inventory(output_dir)
            atomic_json(manifest_path, manifest, replace=True)
        except BaseException as manifest_error:
            print(
                f"ERROR: failed to checkpoint incomplete manifest: {manifest_error}",
                file=sys.stderr,
            )
        raise


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run or verify the auditable V4 Jetson diagonal-support A/B campaign."
        )
    )
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--clock-preflight", type=pathlib.Path)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke-q8",
        action="store_true",
        help=(
            "Run the complete auditable schedule at q8 with 1/2 timing "
            "iterations. Smoke evidence is never paper-promotion eligible."
        ),
    )
    parser.add_argument(
        "--verify-run",
        type=pathlib.Path,
        help="recompute a completed run from its sealed artifacts",
    )
    arguments = parser.parse_args(argv)
    if arguments.verify_run is None and arguments.output_dir is None:
        parser.error("--output-dir is required unless --verify-run is used")
    if arguments.verify_run is not None and any(
        (
            arguments.output_dir is not None,
            arguments.binary is not None,
            arguments.clock_preflight is not None,
            arguments.dry_run,
            arguments.smoke_q8,
        )
    ):
        parser.error("--verify-run cannot be combined with run options")
    return arguments


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    if arguments.verify_run is not None:
        result = verify_sealed_run(arguments.verify_run)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "experiment": result["experiment"],
                    "output_dir": str(arguments.verify_run.resolve()),
                    "paper_promotion_eligible": result["promotion_decision"][
                        "paper_promotion_eligible"
                    ],
                },
                sort_keys=True,
            )
        )
        return 0
    assert arguments.output_dir is not None
    result = run_campaign(
        config_path=arguments.config,
        binary_override=arguments.binary,
        output_dir=arguments.output_dir,
        clock_preflight=arguments.clock_preflight,
        timeout_seconds=arguments.timeout_seconds,
        dry_run=arguments.dry_run,
        smoke_q8=arguments.smoke_q8,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "experiment": result["experiment"],
                "execution_mode": result["execution_mode"],
                "output_dir": str(arguments.output_dir.absolute()),
                "declared_launches": len(result["schedule"]),
                "completed_launches": len(result["launches"]),
                "hardware_qualification": (
                    result["hardware_telemetry_qualification"]["qualification"]
                    if result["hardware_telemetry_qualification"] is not None
                    else "not_evaluated"
                ),
                "paper_promotion_eligible": result["promotion_decision"][
                    "paper_promotion_eligible"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    handled_signals = [
        signal.SIGTERM,
        *([signal.SIGHUP] if hasattr(signal, "SIGHUP") else []),
    ]
    previous_handlers = {
        item: signal.signal(item, termination_signal_handler)
        for item in handled_signals
    }
    try:
        raise SystemExit(main())
    except CampaignTermination as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(128 + error.signal_number)
    except KeyboardInterrupt:
        print("ERROR: campaign interrupted", file=sys.stderr)
        raise SystemExit(130)
    except (
        CampaignError,
        FileExistsError,
        OSError,
        subprocess.SubprocessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    finally:
        for item, handler in previous_handlers.items():
            signal.signal(item, handler)
