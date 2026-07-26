#!/usr/bin/env python3
"""Run an auditable, crossed Jetson diagonal-support calibration campaign.

The runner deliberately separates performance timing from correctness replay.
The timed launches use the benchmark's production 10/100 protocol with state
export disabled.  A second crossed pass enables final export and requires
bit-identical fast-path-on/off final-state digests per backend.  The current
benchmark also emits timer-external full-state dense/sparse differential rows;
the runner requires the FP32 relative-L2, norm, fidelity, shape, finiteness,
and semantic-identity contract to pass.  Every benchmark launch is declared
in the initial manifest before execution and is timestamped with UTC and
CLOCK_MONOTONIC observations.

Run directories are single-use.  A failed or interrupted campaign retains an
atomically updated ``status: incomplete`` manifest and hashes any partial
output; it is never resumed or overwritten.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable, Mapping, Sequence


ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from jetson_telemetry import validate_clock_preflight  # noqa: E402


SCHEMA_VERSION = 1
EXPERIMENT = "jetson-diagonal-support-runtime-scan-ab-v3"
DENSITIES = (1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0)
VARIANTS = ("on", "off")
BACKENDS = ("dense_cuquantum", "block_sparse_cuda")
PROVENANCE_FIELDS = (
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
)
RAW_SCHEMA_FIELDS = frozenset(
    """
    active_block_ratio active_blocks active_id_orbit_planner
    affine_phase_compiler algebra_class arity backend benchmark block_bits
    block_phase_frame build_flags build_type candidate_blocks
    candidate_orbits case_id certified_support_fast_path
    compiled_cuda_architectures compiler compute_capability control_count
    control_locality control_signature cuda_driver_version
    cuda_event_region_ns cuda_runtime_version current_allocated_bytes
    data_motion deferred_monomial_epoch density device
    directory_materialized elapsed_ns eligible_orbits estimator_authority
    estimator_model_maturity external_all_active_direct_commit
    external_all_active_direct_commits
    external_diagonal_support_fast_path
    external_diagonal_support_fast_path_commits
    finiteness_certificate_scanned finiteness_precondition gate
    gate_scratch_reuse gate_semantic_digest gate_trace_reserve git_sha
    hostname implementation_variant input_active_blocks
    internal_all_active_direct_commit iteration iterations
    max_deferred_monomial_actions measured_iterations metadata_bytes_read
    metadata_bytes_written metadata_epoch_depth
    metadata_program_actions_flushed metadata_program_actions_pending
    metadata_program_append_ns metadata_program_boundary_ns
    metadata_program_flushed observed_candidate_zero_block_ratio
    orbit_activity_traced payload_bytes_read payload_bytes_written
    payload_stationary payload_traffic_exact peak_allocated_bytes
    phase_frame_materialized power_profile pre_state_digest
    pre_state_policy precision predicted_candidate_zero_block_ratio qubits
    realized_output_block_density record_type
    representation_block_density requested_block_density schema_version
    seed skipped_zero_orbits sorted_inverse_publication_fast_path
    sparse_inverse_radix_sort_builds
    sparse_inverse_sorted_validation_builds structural_false_zero_events
    structural_zero_authority structural_zero_decisions support_proof
    target target2 target_class target_locality target_signature
    target_stride timing_scope trace_input_active_blocks
    trace_orbit_activity version warmup_iterations warmups
    zero_estimator_elapsed_ns zero_estimator_observation_valid
    zero_estimator_observations zero_estimator_prediction_valid
    zero_estimator_shadow
    """.split()
)
FINALIZE_SCHEMA_FIELDS = frozenset(
    """
    active_id_orbit_planner affine_phase_compiler algebra_class arity
    backend benchmark block_bits block_phase_frame build_flags build_type
    case_id certified_support_fast_path compiled_cuda_architectures
    compiler compute_capability control_count control_signature
    cuda_driver_version cuda_runtime_version deferred_monomial_epoch
    device elapsed_ns external_all_active_direct_commit
    external_all_active_direct_commits
    external_diagonal_support_fast_path
    external_diagonal_support_fast_path_commits final_export_enabled
    final_state_amplitudes final_state_digest finalization_actions
    finalization_metadata_bytes_read finalization_metadata_bytes_written
    finiteness_precondition gate gate_semantic_digest gate_trace_reserve
    git_sha hostname implementation_variant
    internal_all_active_direct_commit max_deferred_monomial_actions
    measured_iterations metadata_finalize_elapsed_ns peak_allocated_bytes
    power_profile pre_state_digest pre_state_policy precision qubits
    record_type requested_block_density schema_version seed
    sorted_inverse_publication_fast_path sparse_inverse_radix_sort_builds
    sparse_inverse_sorted_validation_builds state_export_elapsed_ns
    structural_false_zero_events structural_zero_authority
    structural_zero_decisions target_signature timing_scope
    trace_orbit_activity version warmup_iterations zero_estimator_shadow
    """.split()
)
DIFFERENTIAL_SCHEMA_FIELDS = frozenset(
    """
    accuracy_contract accuracy_pass benchmark bitwise_match block_bits
    build_flags build_type case_id compiled_cuda_architectures compiler
    compute_capability control_signature cuda_driver_version
    cuda_runtime_version dense_backend dense_final_state_digest dense_norm
    dense_norm_drift device final_state_amplitudes finite gate
    gate_semantic_digest git_sha hostname infidelity
    infidelity_tolerance norm_drift_tolerance power_profile
    pre_state_digest precision qubits record_type relative_l2
    relative_l2_tolerance requested_block_density schema_version seed
    semantic_identity_match shape_match sparse_backend
    sparse_final_state_digest sparse_norm sparse_norm_drift
    squared_fidelity target_signature version
    """.split()
)
SCHEMA_FIELDS_BY_RECORD_TYPE = {
    "cuda_gate_raw": RAW_SCHEMA_FIELDS,
    "cuda_gate_finalize": FINALIZE_SCHEMA_FIELDS,
    "cuda_gate_differential": DIFFERENTIAL_SCHEMA_FIELDS,
}


class CampaignError(RuntimeError):
    """A fail-closed campaign validation error."""


class CampaignTermination(CampaignError):
    """A process signal interrupted the campaign."""

    def __init__(self, signal_number: int) -> None:
        self.signal_number = signal_number
        super().__init__(f"campaign received signal {signal_number}")


def termination_signal_handler(
    signal_number: int, _frame: Any
) -> None:
    raise CampaignTermination(signal_number)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CampaignError(message)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def decode_json_bytes(value: bytes, label: str) -> Any:
    try:
        return json.loads(
            value.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise CampaignError(f"{label}: invalid JSON: {error}") from error


def read_json(path: pathlib.Path) -> Any:
    return decode_json_bytes(path.read_bytes(), str(path))


def decode_jsonl_bytes(value: bytes, label: str) -> list[dict[str, Any]]:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CampaignError(f"{label}: invalid UTF-8: {error}") from error
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank JSONL row")
        row = decode_json_bytes(
            line.encode("utf-8"), f"{label}:{line_number}"
        )
        require(
            isinstance(row, dict),
            f"{label}:{line_number}: JSONL row is not an object",
        )
        rows.append(row)
    require(rows, f"{label}: JSONL output is empty")
    return rows


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def value_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def parse_utc(value: str, label: str) -> dt.datetime:
    require(
        isinstance(value, str) and value.endswith("Z"),
        f"{label}: timestamp is not UTC",
    )
    try:
        parsed = dt.datetime.fromisoformat(
            value.removesuffix("Z") + "+00:00"
        )
    except ValueError as error:
        raise CampaignError(f"{label}: malformed UTC timestamp") from error
    require(
        parsed.tzinfo == dt.timezone.utc,
        f"{label}: timestamp lacks UTC timezone",
    )
    return parsed


def _fsync_directory(path: pathlib.Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_new_file(
    temporary: pathlib.Path, destination: pathlib.Path
) -> None:
    """Atomically publish a temporary inode without clobbering a name."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise CampaignError(
            f"refusing symlink output target: {destination}"
        )
    try:
        os.link(temporary, destination, follow_symlinks=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"refusing to replace output file: {destination}"
        ) from error
    temporary.unlink()
    _fsync_directory(destination.parent)


def atomic_bytes(
    path: pathlib.Path, value: bytes, *, replace: bool
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise CampaignError(f"refusing symlink output target: {path}")
    if not replace and path.exists():
        raise FileExistsError(f"refusing to replace output file: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
            _fsync_directory(path.parent)
        else:
            publish_new_file(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_json(
    path: pathlib.Path, value: Any, *, replace: bool
) -> None:
    atomic_bytes(path, canonical_bytes(value) + b"\n", replace=replace)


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


def _finite(value: Any, label: str, minimum: float = 0.0) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label}: expected finite number >= {minimum}",
    )
    return float(value)


def _typed_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, (bool, int)):
        return type(actual) is type(expected) and actual == expected
    return actual == expected


def load_config(path: pathlib.Path) -> dict[str, Any]:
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
            "evidence_contract",
            "power_profile_label",
            "qualification",
            "claim_scope",
        },
        "config",
    )
    fixed = {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "workload": "single-external-rz",
        "qubits": 22,
        "block_bits": 12,
        "target": 18,
        "gate": "rz",
        "precision": "fp32",
        "calibration_blocks": 5,
        "qualification": "exploratory_only_without_runtime_telemetry",
        "claim_scope": (
            "paired_same_binary_external_diagonal_runtime_scan_"
            "microbenchmark"
        ),
    }
    require(
        all(value.get(key) == expected for key, expected in fixed.items()),
        "config: sealed experiment identity differs",
    )
    require(
        isinstance(value["platform_profile"], str)
        and value["platform_profile"],
        "config: platform profile is missing",
    )
    require(
        isinstance(value["binary"], str) and value["binary"],
        "config: binary path is missing",
    )
    _integer(value["seed_base"], "config.seed_base")
    require(
        tuple(float(item) for item in value["densities"]) == DENSITIES,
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
        "config: five-block crossed on/off schedule differs",
    )

    timed = value["timed_protocol"]
    replay = value["correctness_replay_protocol"]
    require(
        isinstance(timed, dict) and isinstance(replay, dict),
        "config: protocol objects are missing",
    )
    protocol_keys = {
        "warmup_iterations",
        "measured_iterations",
        "final_export",
    }
    _exact_keys(timed, protocol_keys, "config.timed_protocol")
    _exact_keys(replay, protocol_keys, "config.correctness_replay_protocol")
    require(
        timed
        == {
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "final_export": False,
        },
        "config: timed protocol must be exactly 10 warmups and 100 samples",
    )
    require(
        replay
        == {
            "warmup_iterations": 0,
            "measured_iterations": 1,
            "final_export": True,
        },
        "config: correctness replay protocol differs",
    )

    policy = value["policy"]
    require(isinstance(policy, dict), "config.policy: expected object")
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
    _exact_keys(policy, set(expected_policy), "config.policy")
    require(policy == expected_policy, "config: execution policy differs")

    evidence = value["evidence_contract"]
    require(
        isinstance(evidence, dict) and evidence,
        "config.evidence_contract: expected object",
    )
    expected_evidence = {
        "require_final_export_capability_probe",
        "require_runtime_scan_inside_sparse_timing",
        "require_bitwise_fast_on_off_replay_digest_match",
        "dense_sparse_numerical_replay_contract",
        "require_zero_structural_false_zero_events",
        "require_raw_file_sha256_inventory",
        "preserve_failed_launch_output",
        "never_overwrite_run_directory",
    }
    _exact_keys(evidence, expected_evidence, "config.evidence_contract")
    numerical_replay = evidence["dense_sparse_numerical_replay_contract"]
    require(
        numerical_replay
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
        "config: dense/sparse numerical replay contract differs",
    )
    require(
        all(
            item is True
            for key, item in evidence.items()
            if key != "dense_sparse_numerical_replay_contract"
        ),
        "config: every boolean evidence-contract clause must be true",
    )
    require(
        isinstance(value["power_profile_label"], str)
        and value["power_profile_label"],
        "config: power profile label is missing",
    )
    return value


def resolve_repo_path(value: str) -> pathlib.Path:
    candidate = pathlib.Path(value)
    return (
        candidate if candidate.is_absolute() else ROOT / candidate
    ).resolve()


def on_off(value: bool) -> str:
    return "on" if value else "off"


def benchmark_argv(
    binary: pathlib.Path,
    config: Mapping[str, Any],
    *,
    variant: str,
    block_index: int,
    role: str,
) -> list[str]:
    require(variant in VARIANTS, "schedule: invalid variant")
    require(role in {"timed", "correctness_replay"}, "schedule: invalid role")
    protocol = (
        config["timed_protocol"]
        if role == "timed"
        else config["correctness_replay_protocol"]
    )
    policy = config["policy"]
    return [
        str(binary),
        "--qubits",
        str(config["qubits"]),
        "--block-bits",
        str(config["block_bits"]),
        "--target",
        str(config["target"]),
        "--gate",
        str(config["gate"]),
        "--precision",
        str(config["precision"]),
        "--seed",
        str(config["seed_base"] + block_index * 100),
        "--warmup",
        str(protocol["warmup_iterations"]),
        "--iterations",
        str(protocol["measured_iterations"]),
        "--dense-backend",
        str(policy["dense_backend"]),
        "--certified-support",
        on_off(policy["certified_support"]),
        "--trace-orbit-activity",
        on_off(policy["trace_orbit_activity"]),
        "--deferred-monomial-epoch",
        on_off(policy["deferred_monomial_epoch"]),
        "--affine-phase-compiler",
        on_off(policy["affine_phase_compiler"]),
        "--block-phase-frame",
        on_off(policy["block_phase_frame"]),
        "--active-id-orbit-planner",
        on_off(policy["active_id_orbit_planner"]),
        "--sorted-inverse-publication-fast-path",
        on_off(policy["sorted_inverse_publication_fast_path"]),
        "--zero-estimator-shadow",
        on_off(policy["zero_estimator_shadow"]),
        "--internal-all-active-direct-commit",
        on_off(policy["internal_all_active_direct_commit"]),
        "--external-all-active-direct-commit",
        on_off(policy["external_all_active_direct_commit"]),
        "--external-diagonal-support-fast-path",
        variant,
        "--finiteness-mode",
        str(policy["finiteness_mode"]),
        "--gate-scratch-reuse",
        on_off(policy["gate_scratch_reuse"]),
        "--max-deferred-actions",
        str(policy["max_deferred_actions"]),
        "--final-export",
        on_off(protocol["final_export"]),
    ]


def build_schedule(
    binary: pathlib.Path, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    schedule: list[dict[str, Any]] = [
        {
            "schema_version": SCHEMA_VERSION,
            "schedule_index": 0,
            "task_id": "capability-probe",
            "role": "capability_probe",
            "block_index": None,
            "pair_id": None,
            "pair_position": None,
            "variant": None,
            "seed": None,
            "argv": [str(binary), "--help"],
            "stdout_path": "raw/capability-probe.stdout.txt",
            "stderr_path": "raw/capability-probe.stderr.txt",
        }
    ]
    schedule_index = 1
    for role in ("timed", "correctness_replay"):
        for block_index, order in enumerate(config["crossed_variant_order"]):
            pair_id = f"{role}:block-{block_index:02d}"
            for pair_position, variant in enumerate(order):
                task_id = f"{pair_id}:{variant}"
                schedule.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "schedule_index": schedule_index,
                        "task_id": task_id,
                        "role": role,
                        "block_index": block_index,
                        "pair_id": pair_id,
                        "pair_position": pair_position,
                        "variant": variant,
                        "seed": config["seed_base"] + block_index * 100,
                        "argv": benchmark_argv(
                            binary,
                            config,
                            variant=variant,
                            block_index=block_index,
                            role=role,
                        ),
                        "stdout_path": (
                            f"raw/{role}/block-{block_index:02d}-"
                            f"{variant}.jsonl"
                        ),
                        "stderr_path": (
                            f"raw/{role}/block-{block_index:02d}-"
                            f"{variant}.stderr.txt"
                        ),
                    }
                )
                schedule_index += 1
    require(len(schedule) == 21, "schedule: expected 21 declared launches")
    require(
        [task["schedule_index"] for task in schedule] == list(range(21)),
        "schedule: indices are not contiguous",
    )
    task_ids = [str(task["task_id"]) for task in schedule]
    require(
        len(task_ids) == len(set(task_ids)),
        "schedule: task identifiers are duplicated",
    )
    validate_crossed_schedule(schedule, config)
    return schedule


def validate_crossed_schedule(
    schedule: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> None:
    for role in ("timed", "correctness_replay"):
        role_tasks = [task for task in schedule if task["role"] == role]
        require(
            len(role_tasks) == 10,
            f"schedule: {role} must contain ten launches",
        )
        for block_index, expected_order in enumerate(
            config["crossed_variant_order"]
        ):
            block_tasks = [
                task
                for task in role_tasks
                if task["block_index"] == block_index
            ]
            require(
                [task["variant"] for task in block_tasks] == expected_order,
                f"schedule: {role} block {block_index} is not crossed",
            )
            require(
                [task["pair_position"] for task in block_tasks] == [0, 1],
                f"schedule: {role} block {block_index} pair positions differ",
            )
            require(
                len({task["seed"] for task in block_tasks}) == 1,
                f"schedule: {role} block {block_index} seed is not paired",
            )


def _git_output(arguments: Sequence[str]) -> bytes | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=ROOT,
            env={
                "LC_ALL": "C",
                "LANG": "C",
                "PATH": os.environ.get("PATH", ""),
            },
            check=False,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def source_identity() -> dict[str, Any]:
    head = _git_output(["rev-parse", "HEAD"])
    status = _git_output(["status", "--porcelain=v1", "-z"])
    tracked = _git_output(["ls-files", "-z"])
    if head is None or status is None or tracked is None:
        return {
            "git_repository": False,
            "git_sha": None,
            "git_dirty": None,
            "working_tree_status_sha256": None,
            "tracked_worktree_sha256": None,
            "tracked_files": None,
        }
    paths = [
        pathlib.Path(item.decode("utf-8", errors="surrogateescape"))
        for item in tracked.split(b"\0")
        if item
    ]
    digest = hashlib.sha256()
    file_count = 0
    for relative in sorted(paths, key=lambda item: item.as_posix()):
        absolute = ROOT / relative
        if not absolute.is_file():
            continue
        encoded = relative.as_posix().encode(
            "utf-8", errors="surrogateescape"
        )
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        with absolute.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        file_count += 1
    return {
        "git_repository": True,
        "git_sha": head.decode("ascii", errors="replace").strip(),
        "git_dirty": bool(status),
        "working_tree_status_sha256": sha256_bytes(status),
        "tracked_worktree_sha256": digest.hexdigest(),
        "tracked_files": file_count,
    }


def boot_id_sha256() -> str | None:
    try:
        value = pathlib.Path(
            "/proc/sys/kernel/random/boot_id"
        ).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return sha256_bytes(value.encode("utf-8"))


def capture_environment() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "sparseq_diagonal_campaign_environment",
        "captured_at_utc": utc_now(),
        "captured_at_monotonic_ns": time.monotonic_ns(),
        "monotonic_clock": "CLOCK_MONOTONIC",
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "kernel_release": platform.release(),
        "python_version": platform.python_version(),
        "capture_euid": os.geteuid(),
        "boot_id_sha256": boot_id_sha256(),
        "source": source_identity(),
        "operator_clock_lock_asserted": (
            os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
        ),
        "environment_capture_policy": (
            "fixed host/source fields plus the boolean "
            "SPARSEQ_CLOCKS_VERIFIED assertion; no ambient values serialized"
        ),
    }


def inspect_clock_preflight(
    path: pathlib.Path | None,
    *,
    platform_profile: Mapping[str, Any],
    first_launch_monotonic_ns: int,
    output_dir: pathlib.Path,
) -> dict[str, Any]:
    if path is None:
        return {
            "status": "missing",
            "accepted_type": None,
            "source_sha256": None,
            "sealed_copy_sha256": None,
            "validation_reasons": ["clock_preflight_not_supplied"],
        }
    resolved = path.resolve()
    if not resolved.is_file():
        return {
            "status": "invalid",
            "accepted_type": None,
            "source_path": str(resolved),
            "source_sha256": None,
            "sealed_copy_sha256": None,
            "validation_reasons": ["clock_preflight_input_not_a_file"],
        }
    try:
        payload = resolved.read_bytes()
    except OSError as error:
        return {
            "status": "invalid",
            "accepted_type": None,
            "source_path": str(resolved),
            "source_sha256": None,
            "sealed_copy_sha256": None,
            "validation_reasons": [
                f"clock_preflight_input_unreadable:{type(error).__name__}"
            ],
        }
    source_hash = sha256_bytes(payload)
    reasons: list[str] = []
    accepted_type: str | None = None
    envelope: Any = None
    try:
        envelope = decode_json_bytes(payload, str(resolved))
        require(
            isinstance(envelope, dict),
            "clock preflight envelope is not an object",
        )
        accepted_type = str(envelope.get("record_type"))
        require(
            accepted_type
            in {
                "jetson_root_clock_preflight",
                "jetson_readonly_clock_preflight",
            },
            "clock preflight type is not currently supported",
        )
        require(
            envelope.get("schema_version") == 1,
            "clock preflight schema differs",
        )
        require(
            envelope.get("status") == "PASS",
            "clock preflight envelope status is not PASS",
        )
        require(
            envelope.get("validation_reasons") == [],
            "clock preflight envelope contains validation reasons",
        )
        envelope_profile_sha256 = envelope.get(
            "platform_profile_sha256"
        )
        expected_profile_sha256 = value_digest(platform_profile)
        if accepted_type == "jetson_readonly_clock_preflight":
            require(
                isinstance(envelope_profile_sha256, str),
                "read-only clock preflight lacks platform profile digest",
            )
        if envelope_profile_sha256 is not None:
            require(
                envelope_profile_sha256 == expected_profile_sha256,
                "clock preflight platform profile digest differs",
            )
        records = envelope.get("records")
        require(
            isinstance(records, list),
            "clock preflight records are missing",
        )
        contract = platform_profile.get("evidence_clock_contract")
        require(
            isinstance(contract, dict),
            "platform clock evidence contract is missing",
        )
        reasons.extend(
            validate_clock_preflight(
                records,
                contract=contract,
                first_sample_monotonic_ns=first_launch_monotonic_ns,
            )
        )
        current_boot = boot_id_sha256()
        envelope_boot = envelope.get("boot_id_sha256")
        if (
            current_boot is None
            or not isinstance(envelope_boot, str)
            or envelope_boot != current_boot
        ):
            reasons.append("clock_preflight_boot_id_mismatch")
    except (CampaignError, TypeError, ValueError) as error:
        reasons.append(str(error))
    reasons = list(dict.fromkeys(reasons))
    sealed_copy_hash: str | None = None
    if not reasons and envelope is not None:
        destination = output_dir / "environment" / "clock-preflight.json"
        atomic_bytes(destination, payload, replace=False)
        sealed_copy_hash = sha256_file(destination)
        require(
            sealed_copy_hash == source_hash,
            "clock preflight copy changed during sealing",
        )
    return {
        "status": "PASS" if not reasons else "invalid",
        "accepted_type": accepted_type,
        "source_path": str(resolved),
        "source_sha256": source_hash,
        "source_bytes": len(payload),
        "sealed_copy_sha256": sealed_copy_hash,
        "validation_reasons": reasons,
    }


def _density_key(value: Any) -> str:
    checked = _finite(value, "row density")
    require(checked in DENSITIES, f"row: unexpected density {checked}")
    return format(checked, ".12g")


def _row_policy(
    row: Mapping[str, Any],
    config: Mapping[str, Any],
    task: Mapping[str, Any],
    label: str,
) -> None:
    policy = config["policy"]
    variant = task["variant"]
    expected_finiteness = (
        "runtime_scan_included" if variant == "on" else "none"
    )
    expected = {
        "schema_version": 1,
        "benchmark": "cuda_gate",
        "precision": config["precision"],
        "qubits": config["qubits"],
        "block_bits": config["block_bits"],
        "gate": config["gate"],
        "target_signature": str(config["target"]),
        "control_count": 0,
        "control_signature": "none",
        "certified_support_fast_path": policy["certified_support"],
        "internal_all_active_direct_commit": (
            policy["internal_all_active_direct_commit"]
        ),
        "external_all_active_direct_commit": (
            policy["external_all_active_direct_commit"]
        ),
        "external_diagonal_support_fast_path": variant == "on",
        "finiteness_precondition": expected_finiteness,
        "trace_orbit_activity": policy["trace_orbit_activity"],
        "deferred_monomial_epoch": policy["deferred_monomial_epoch"],
        "affine_phase_compiler": policy["affine_phase_compiler"],
        "block_phase_frame": policy["block_phase_frame"],
        "active_id_orbit_planner": policy["active_id_orbit_planner"],
        "sorted_inverse_publication_fast_path": (
            policy["sorted_inverse_publication_fast_path"]
        ),
        "zero_estimator_shadow": policy["zero_estimator_shadow"],
        "max_deferred_monomial_actions": policy["max_deferred_actions"],
        "power_profile": config["power_profile_label"],
        "arity": 1,
        "algebra_class": "general_diagonal",
        "target_class": "external",
        "target_locality": "external",
        "target": config["target"],
    }
    for field, expected_value in expected.items():
        if (
            row.get("record_type") == "cuda_gate_finalize"
            and field in {"target_class", "target_locality", "target"}
        ):
            continue
        require(
            _typed_equal(row.get(field), expected_value),
            f"{label}: {field} differs",
        )
    require(
        isinstance(row.get("gate_semantic_digest"), str)
        and str(row["gate_semantic_digest"]).startswith(
            "fnv1a64-gate-v1:"
        ),
        f"{label}: gate semantic digest is unavailable",
    )
    require(
        row.get("pre_state_policy")
        == (
            "fresh_backend_import_then_clear_finiteness_certificate"
            if variant == "on"
            else "fresh_backend_import_per_iteration"
        ),
        f"{label}: fixed pre-state/runtime-scan policy differs",
    )
    if row.get("record_type") == "cuda_gate_raw":
        require(
            row.get("gate_scratch_reuse") is policy["gate_scratch_reuse"],
            f"{label}: gate scratch policy differs",
        )


def validate_jsonl_output(
    value: bytes,
    config: Mapping[str, Any],
    task: Mapping[str, Any],
) -> dict[str, Any]:
    label = str(task["task_id"])
    rows = decode_jsonl_bytes(value, label)
    role = str(task["role"])
    require(
        role in {"timed", "correctness_replay"},
        f"{label}: invalid validation role",
    )
    protocol = (
        config["timed_protocol"]
        if role == "timed"
        else config["correctness_replay_protocol"]
    )
    differential_rows = [
        row
        for row in rows
        if row.get("record_type") == "cuda_gate_differential"
    ]
    expected_differential_rows = (
        len(DENSITIES) if role == "correctness_replay" else 0
    )
    expected_rows = (
        len(DENSITIES)
        * len(BACKENDS)
        * (protocol["measured_iterations"] + 1)
        + expected_differential_rows
    )
    require(
        len(rows) == expected_rows,
        f"{label}: expected {expected_rows} rows, observed {len(rows)}",
    )
    require(
        len(differential_rows) == expected_differential_rows,
        f"{label}: expected {expected_differential_rows} differential rows, "
        f"observed {len(differential_rows)}",
    )
    require(
        {
            row.get("record_type") for row in rows
        }.issubset(SCHEMA_FIELDS_BY_RECORD_TYPE),
        f"{label}: unexpected record type",
    )
    for row_index, row in enumerate(rows):
        record_type = str(row["record_type"])
        unknown_fields = set(row) - SCHEMA_FIELDS_BY_RECORD_TYPE[record_type]
        require(
            not unknown_fields,
            f"{label}: row {row_index} has unknown schema fields "
            f"{sorted(unknown_fields)}",
        )
    provenance: dict[str, Any] | None = None
    cells: dict[str, dict[str, Any]] = {}
    for density_index, density in enumerate(DENSITIES):
        density_id = format(density, ".12g")
        expected_seed = int(task["seed"]) + density_index
        cells[density_id] = {
            "seed": expected_seed,
            "case_id": None,
            "pre_state_digest": None,
            "gate_semantic_digest": None,
            "final_state_digests": {},
            "final_state_amplitudes": {},
        }
        for backend in BACKENDS:
            matching = [
                row
                for row in rows
                if _density_key(row.get("requested_block_density"))
                == density_id
                and row.get("backend") == backend
            ]
            raw_rows = [
                row
                for row in matching
                if row.get("record_type") == "cuda_gate_raw"
            ]
            final_rows = [
                row
                for row in matching
                if row.get("record_type") == "cuda_gate_finalize"
            ]
            require(
                len(raw_rows) == protocol["measured_iterations"]
                and len(final_rows) == 1,
                f"{label}: {density_id}/{backend} row cardinality differs",
            )
            require(
                {row.get("iteration") for row in raw_rows}
                == set(range(protocol["measured_iterations"])),
                f"{label}: {density_id}/{backend} iteration set differs",
            )
            for row_index, row in enumerate(matching):
                row_label = (
                    f"{label}:{density_id}:{backend}:row-{row_index}"
                )
                _row_policy(row, config, task, row_label)
                require(
                    _integer(row.get("seed"), f"{row_label}.seed")
                    == expected_seed,
                    f"{row_label}: seed differs",
                )
                require(
                    _integer(
                        row.get("warmup_iterations"),
                        f"{row_label}.warmup_iterations",
                    )
                    == protocol["warmup_iterations"]
                    and _integer(
                        row.get("measured_iterations"),
                        f"{row_label}.measured_iterations",
                    )
                    == protocol["measured_iterations"],
                    f"{row_label}: warmup/measurement protocol differs",
                )
                require(
                    _integer(
                        row.get("structural_false_zero_events"),
                        f"{row_label}.structural_false_zero_events",
                    )
                    == 0,
                    f"{row_label}: structural false-zero event observed",
                )
                current_provenance = {
                    field: row.get(field) for field in PROVENANCE_FIELDS
                }
                require(
                    all(value is not None for value in current_provenance.values()),
                    f"{row_label}: provenance field is missing",
                )
                if provenance is None:
                    provenance = current_provenance
                else:
                    require(
                        current_provenance == provenance,
                        f"{row_label}: launch provenance drifts",
                    )
                require(
                    row.get("implementation_variant")
                    == (
                        "vendor_custatevec"
                        if backend == "dense_cuquantum"
                        else "sparse_generic"
                    ),
                    f"{row_label}: implementation identity differs",
                )
            case_ids = {row.get("case_id") for row in matching}
            pre_digests = {row.get("pre_state_digest") for row in matching}
            gate_digests = {
                row.get("gate_semantic_digest") for row in matching
            }
            require(
                len(case_ids) == 1 and None not in case_ids,
                f"{label}: {density_id}/{backend} case identity differs",
            )
            require(
                len(pre_digests) == 1 and None not in pre_digests,
                f"{label}: {density_id}/{backend} pre-state digest differs",
            )
            require(
                len(gate_digests) == 1 and None not in gate_digests,
                f"{label}: {density_id}/{backend} gate semantic digest differs",
            )
            case_id = next(iter(case_ids))
            pre_digest = next(iter(pre_digests))
            gate_digest = next(iter(gate_digests))
            if cells[density_id]["case_id"] is None:
                cells[density_id]["case_id"] = case_id
                cells[density_id]["pre_state_digest"] = pre_digest
                cells[density_id]["gate_semantic_digest"] = gate_digest
            else:
                require(
                    cells[density_id]["case_id"] == case_id
                    and cells[density_id]["pre_state_digest"] == pre_digest,
                    f"{label}: {density_id} dense/sparse pairing differs",
                )
                require(
                    cells[density_id]["gate_semantic_digest"]
                    == gate_digest,
                    f"{label}: {density_id} dense/sparse gate semantics differ",
                )

            for raw in raw_rows:
                logical_blocks = 1 << (
                    int(config["qubits"]) - int(config["block_bits"])
                )
                expected_input_blocks = int(
                    math.ceil(
                        float(density) * float(logical_blocks)
                    )
                )
                realized_input_density = (
                    float(expected_input_blocks) / float(logical_blocks)
                )
                sparse_backend = backend == "block_sparse_cuda"
                expected_representation_blocks = (
                    expected_input_blocks
                    if sparse_backend
                    else logical_blocks
                )
                expected_representation_density = (
                    float(expected_representation_blocks)
                    / float(logical_blocks)
                )
                observed_density = _finite(
                    raw.get("density"), f"{label}.density"
                )
                observed_active_ratio = _finite(
                    raw.get("active_block_ratio"),
                    f"{label}.active_block_ratio",
                )
                observed_output_density = _finite(
                    raw.get("realized_output_block_density"),
                    f"{label}.realized_output_block_density",
                )
                observed_representation_density = _finite(
                    raw.get("representation_block_density"),
                    f"{label}.representation_block_density",
                )
                require(
                    observed_density == realized_input_density
                    and observed_active_ratio == realized_input_density
                    and _integer(
                        raw.get("input_active_blocks"),
                        f"{label}.input_active_blocks",
                    )
                    == expected_input_blocks
                    and _integer(
                        raw.get("trace_input_active_blocks"),
                        f"{label}.trace_input_active_blocks",
                    )
                    == expected_representation_blocks
                    and _integer(
                        raw.get("active_blocks"),
                        f"{label}.active_blocks",
                    )
                    == expected_representation_blocks
                    and observed_output_density
                    == expected_representation_density
                    and observed_representation_density
                    == expected_representation_density,
                    f"{label}: realized input/output support evidence differs",
                )
                require(
                    _integer(raw.get("warmups"), f"{label}.warmups")
                    == protocol["warmup_iterations"]
                    and _integer(
                        raw.get("iterations"), f"{label}.iterations"
                    )
                    == protocol["measured_iterations"],
                    f"{label}: raw 10/100 protocol aliases differ",
                )
                elapsed = _finite(
                    raw.get("elapsed_ns"),
                    f"{label}: elapsed_ns",
                    minimum=0.0,
                )
                require(elapsed > 0.0, f"{label}: elapsed_ns is not positive")
                require(
                    raw.get("timing_scope")
                    == "host_wall_Backend::ApplyGate",
                    f"{label}: raw timing scope differs",
                )
                scan_expected = (
                    task["variant"] == "on"
                    and backend == "block_sparse_cuda"
                )
                require(
                    raw.get("finiteness_certificate_scanned")
                    is scan_expected,
                    f"{label}: runtime finiteness scan evidence differs",
                )
                commit_expected = 1 if scan_expected else 0
                require(
                    _integer(
                        raw.get(
                            "external_diagonal_support_fast_path_commits"
                        ),
                        f"{label}.fast_path_commits",
                    )
                    == commit_expected,
                    f"{label}: diagonal fast-path commit differs",
                )
                if scan_expected:
                    require(
                        raw.get("support_proof")
                        == "diagonal_support_nonexpanding"
                        and raw.get("data_motion")
                        == "sparse_payload_support_nonexpanding",
                        f"{label}: diagonal support mechanism evidence differs",
                    )
                elif sparse_backend:
                    require(
                        raw.get("support_proof")
                        == "post_gate_exact_reduction"
                        and raw.get("data_motion")
                        == "sparse_payload_kernel",
                        f"{label}: generic sparse control mechanism differs",
                    )
                else:
                    require(
                        raw.get("support_proof") == "none"
                        and raw.get("data_motion")
                        == "dense_payload_kernel",
                        f"{label}: dense control mechanism differs",
                    )
            final = final_rows[0]
            require(
                final.get("timing_scope")
                == "host_wall_Finalize_plus_optional_ExportState",
                f"{label}: finalize timing scope differs",
            )
            require(
                final.get("final_export_enabled")
                is protocol["final_export"],
                f"{label}: final-export policy differs",
            )
            expected_commit = (
                1
                if task["variant"] == "on"
                and backend == "block_sparse_cuda"
                else 0
            )
            require(
                _integer(
                    final.get(
                        "external_diagonal_support_fast_path_commits"
                    ),
                    f"{label}.finalize_fast_path_commits",
                )
                == expected_commit,
                f"{label}: finalize fast-path commit differs",
            )
            if protocol["final_export"]:
                digest = final.get("final_state_digest")
                amplitudes = final.get("final_state_amplitudes")
                require(
                    isinstance(digest, str)
                    and digest.startswith("fnv1a64:")
                    and len(digest) == 24,
                    f"{label}: final-state digest is unavailable",
                )
                require(
                    _integer(amplitudes, f"{label}.final_state_amplitudes")
                    == 1 << int(config["qubits"]),
                    f"{label}: final-state export is incomplete",
                )
                cells[density_id]["final_state_digests"][backend] = digest
                cells[density_id]["final_state_amplitudes"][
                    backend
                ] = amplitudes
            else:
                require(
                    final.get("final_state_digest") is None
                    and final.get("final_state_amplitudes") == 0,
                    f"{label}: timed launch exported final state",
                )
    require(provenance is not None, f"{label}: provenance is unavailable")
    if role == "correctness_replay":
        numerical_contract = config["evidence_contract"][
            "dense_sparse_numerical_replay_contract"
        ]
        for density_index, (density_id, cell) in enumerate(cells.items()):
            require(
                set(cell["final_state_digests"]) == set(BACKENDS),
                f"{label}: {density_id} final-state digest set is incomplete",
            )
            matching_differential = [
                row
                for row in differential_rows
                if _density_key(row.get("requested_block_density"))
                == density_id
            ]
            require(
                len(matching_differential) == 1,
                f"{label}: {density_id} differential cardinality differs",
            )
            differential = matching_differential[0]
            differential_label = f"{label}:{density_id}:differential"
            expected_differential = {
                "schema_version": 1,
                "record_type": numerical_contract["record_type"],
                "benchmark": "cuda_gate",
                "case_id": cell["case_id"],
                "dense_backend": "dense_cuquantum",
                "sparse_backend": "block_sparse_cuda",
                "precision": config["precision"],
                "qubits": config["qubits"],
                "block_bits": config["block_bits"],
                "gate": config["gate"],
                "target_signature": str(config["target"]),
                "control_signature": "none",
                "seed": int(task["seed"]) + density_index,
                "pre_state_digest": cell["pre_state_digest"],
                "semantic_identity_match": True,
                "final_state_amplitudes": 1 << int(config["qubits"]),
                "dense_final_state_digest": cell[
                    "final_state_digests"
                ]["dense_cuquantum"],
                "sparse_final_state_digest": cell[
                    "final_state_digests"
                ]["block_sparse_cuda"],
                "finite": True,
                "shape_match": True,
                "accuracy_contract": numerical_contract[
                    "accuracy_contract"
                ],
                "accuracy_pass": True,
                "power_profile": config["power_profile_label"],
            }
            for field, expected_value in expected_differential.items():
                require(
                    _typed_equal(
                        differential.get(field), expected_value
                    ),
                    f"{differential_label}: {field} differs",
                )
            require(
                differential.get("bitwise_match")
                is (
                    cell["final_state_digests"]["dense_cuquantum"]
                    == cell["final_state_digests"]["block_sparse_cuda"]
                ),
                f"{differential_label}: bitwise-match evidence differs",
            )
            require(
                differential.get("gate_semantic_digest")
                == cell["gate_semantic_digest"],
                f"{differential_label}: gate semantic identity differs",
            )
            differential_provenance = {
                field: differential.get(field)
                for field in PROVENANCE_FIELDS
            }
            require(
                differential_provenance == provenance,
                f"{differential_label}: provenance differs",
            )
            relative_l2 = _finite(
                differential.get("relative_l2"),
                f"{differential_label}.relative_l2",
            )
            relative_l2_tolerance = _finite(
                differential.get("relative_l2_tolerance"),
                f"{differential_label}.relative_l2_tolerance",
            )
            required_relative_l2 = float(
                numerical_contract["maximum_fp32_relative_l2"]
            )
            require(
                relative_l2_tolerance == required_relative_l2
                and relative_l2 <= required_relative_l2,
                f"{differential_label}: relative-L2 contract failed",
            )
            dense_norm = _finite(
                differential.get("dense_norm"),
                f"{differential_label}.dense_norm",
            )
            sparse_norm = _finite(
                differential.get("sparse_norm"),
                f"{differential_label}.sparse_norm",
            )
            dense_norm_drift = _finite(
                differential.get("dense_norm_drift"),
                f"{differential_label}.dense_norm_drift",
            )
            sparse_norm_drift = _finite(
                differential.get("sparse_norm_drift"),
                f"{differential_label}.sparse_norm_drift",
            )
            norm_tolerance = _finite(
                differential.get("norm_drift_tolerance"),
                f"{differential_label}.norm_drift_tolerance",
            )
            squared_fidelity = _finite(
                differential.get("squared_fidelity"),
                f"{differential_label}.squared_fidelity",
            )
            infidelity = _finite(
                differential.get("infidelity"),
                f"{differential_label}.infidelity",
            )
            infidelity_tolerance = _finite(
                differential.get("infidelity_tolerance"),
                f"{differential_label}.infidelity_tolerance",
            )
            require(
                dense_norm > 0.0
                and sparse_norm > 0.0
                and math.isclose(
                    dense_norm_drift,
                    abs(dense_norm - 1.0),
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
                and math.isclose(
                    sparse_norm_drift,
                    abs(sparse_norm - 1.0),
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
                and dense_norm_drift <= norm_tolerance
                and sparse_norm_drift <= norm_tolerance
                and 0.0 <= squared_fidelity <= 1.0
                and math.isclose(
                    infidelity,
                    1.0 - squared_fidelity,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
                and infidelity <= infidelity_tolerance
                and norm_tolerance == 4.0 * required_relative_l2
                and infidelity_tolerance == 4.0 * required_relative_l2,
                f"{differential_label}: norm/fidelity contract failed",
            )
            cell["numerical_differential"] = {
                "relative_l2": relative_l2,
                "dense_norm": dense_norm,
                "sparse_norm": sparse_norm,
                "dense_norm_drift": dense_norm_drift,
                "sparse_norm_drift": sparse_norm_drift,
                "squared_fidelity": squared_fidelity,
                "infidelity": infidelity,
                "bitwise_match": differential["bitwise_match"],
                "accuracy_pass": True,
            }
    return {
        "rows": len(rows),
        "raw_rows": sum(
            row.get("record_type") == "cuda_gate_raw" for row in rows
        ),
        "finalize_rows": sum(
            row.get("record_type") == "cuda_gate_finalize" for row in rows
        ),
        "differential_rows": len(differential_rows),
        "provenance": provenance,
        "provenance_sha256": value_digest(provenance),
        "cells": cells,
    }


def validate_capability_output(value: bytes) -> dict[str, Any]:
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as error:
        raise CampaignError(
            f"capability probe output is not UTF-8: {error}"
        ) from error
    required = (
        "--final-export on|off",
        "--finiteness-mode known-finite|runtime-scan",
        "--external-diagonal-support-fast-path on|off",
    )
    missing = [item for item in required if item not in text]
    require(
        not missing,
        "benchmark lacks required final-export/runtime-scan capability: "
        + ", ".join(missing),
    )
    return {"required_help_fragments": list(required), "status": "PASS"}


def validate_campaign_results(
    audits: Mapping[str, Mapping[str, Any]],
    schedule: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    benchmark_tasks = [
        task for task in schedule if task["role"] != "capability_probe"
    ]
    require(
        set(audits) == {str(task["task_id"]) for task in benchmark_tasks},
        "campaign: validated task set is incomplete",
    )
    provenance_digests = {
        str(audits[str(task["task_id"])]["provenance_sha256"])
        for task in benchmark_tasks
    }
    require(
        len(provenance_digests) == 1,
        "campaign: build/device provenance changed between launches",
    )
    by_key = {
        (
            str(task["role"]),
            int(task["block_index"]),
            str(task["variant"]),
        ): audits[str(task["task_id"])]
        for task in benchmark_tasks
    }
    replay_digests: dict[str, dict[str, str]] = {}
    numerical_observations: list[Mapping[str, Any]] = []
    for block_index in range(5):
        for density in DENSITIES:
            density_id = format(density, ".12g")
            timed_on = by_key[("timed", block_index, "on")]["cells"][
                density_id
            ]
            timed_off = by_key[("timed", block_index, "off")]["cells"][
                density_id
            ]
            replay_on = by_key[
                ("correctness_replay", block_index, "on")
            ]["cells"][density_id]
            replay_off = by_key[
                ("correctness_replay", block_index, "off")
            ]["cells"][density_id]
            identities = (
                timed_on,
                timed_off,
                replay_on,
                replay_off,
            )
            require(
                len({cell["case_id"] for cell in identities}) == 1
                and len(
                    {cell["pre_state_digest"] for cell in identities}
                )
                == 1,
                f"campaign: block {block_index}/{density_id} "
                "timing/replay pre-state pairing differs",
            )
            require(
                len(
                    {
                        cell["gate_semantic_digest"]
                        for cell in identities
                    }
                )
                == 1,
                f"campaign: block {block_index}/{density_id} "
                "gate semantic identity differs",
            )
            for backend in BACKENDS:
                require(
                    replay_on["final_state_digests"][backend]
                    == replay_off["final_state_digests"][backend],
                    f"campaign: block {block_index}/{density_id}/{backend} "
                    "fast-path on/off final digest differs",
                )
            numerical_observations.extend(
                (
                    replay_on["numerical_differential"],
                    replay_off["numerical_differential"],
                )
            )
            replay_digests[
                f"block-{block_index:02d}/density-{density_id}"
            ] = dict(replay_on["final_state_digests"])
    provenance = next(
        iter(
            audits[str(task["task_id"])]["provenance"]
            for task in benchmark_tasks
        )
    )
    return {
        "status": "PASS",
        "validated_timed_launches": 10,
        "validated_correctness_replays": 10,
        "validated_densities_per_launch": len(DENSITIES),
        "runtime_scan_contract": "runtime_scan_included",
        "fast_on_off_final_state_contract": (
            "bit_identical_per_backend"
        ),
        "dense_sparse_numerical_correctness": {
            "status": "validated",
            "accuracy_contract": "full_state_dense_differential_v1",
            "required_metric": "relative_l2",
            "maximum_fp32_relative_l2": 1e-5,
            "validated_differential_records": len(
                numerical_observations
            ),
            "maximum_observed_relative_l2": max(
                float(item["relative_l2"])
                for item in numerical_observations
            ),
            "maximum_observed_dense_norm_drift": max(
                float(item["dense_norm_drift"])
                for item in numerical_observations
            ),
            "maximum_observed_sparse_norm_drift": max(
                float(item["sparse_norm_drift"])
                for item in numerical_observations
            ),
            "minimum_observed_squared_fidelity": min(
                float(item["squared_fidelity"])
                for item in numerical_observations
            ),
            "maximum_observed_infidelity": max(
                float(item["infidelity"])
                for item in numerical_observations
            ),
            "all_accuracy_pass": all(
                item["accuracy_pass"] is True
                for item in numerical_observations
            ),
            "promotion_blocked": False,
        },
        "provenance": provenance,
        "provenance_sha256": next(iter(provenance_digests)),
        "replay_final_state_digests": replay_digests,
    }


def _safe_relative(path: str) -> pathlib.Path:
    relative = pathlib.Path(path)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        f"unsafe output-relative path: {path}",
    )
    return relative


def _preserve_failed_file(
    temporary: pathlib.Path,
    output_dir: pathlib.Path,
    task_id: str,
    stream: str,
) -> pathlib.Path:
    destination = (
        output_dir
        / "failed"
        / f"{task_id.replace(':', '_')}.{stream}.partial"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    publish_new_file(temporary, destination)
    return destination


def _file_evidence(path: pathlib.Path, output_dir: pathlib.Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def execute_task(
    task: Mapping[str, Any],
    *,
    output_dir: pathlib.Path,
    config: Mapping[str, Any],
    timeout_seconds: float,
    manifest: dict[str, Any],
    manifest_path: pathlib.Path,
) -> dict[str, Any] | None:
    task_id = str(task["task_id"])
    stdout_path = output_dir / _safe_relative(str(task["stdout_path"]))
    stderr_path = output_dir / _safe_relative(str(task["stderr_path"]))
    require(
        not stdout_path.exists() and not stderr_path.exists(),
        f"{task_id}: refusing to overwrite task output",
    )
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_descriptor, stdout_temporary_name = tempfile.mkstemp(
        dir=stdout_path.parent,
        prefix=f".{stdout_path.name}.",
        suffix=".tmp",
    )
    stderr_descriptor, stderr_temporary_name = tempfile.mkstemp(
        dir=stderr_path.parent,
        prefix=f".{stderr_path.name}.",
        suffix=".tmp",
    )
    stdout_temporary = pathlib.Path(stdout_temporary_name)
    stderr_temporary = pathlib.Path(stderr_temporary_name)
    started_utc = utc_now()
    started_monotonic_ns = time.monotonic_ns()
    manifest["phase"] = "running"
    manifest["active_task_id"] = task_id
    manifest["updated_at_utc"] = started_utc
    manifest["updated_at_monotonic_ns"] = started_monotonic_ns
    atomic_json(manifest_path, manifest, replace=True)
    return_code: int | None = None
    task_error: BaseException | None = None
    try:
        environment = os.environ.copy()
        environment["SPARSEQ_POWER_PROFILE"] = str(
            config["power_profile_label"]
        )
        with os.fdopen(stdout_descriptor, "wb", closefd=True) as stdout_stream:
            with os.fdopen(
                stderr_descriptor, "wb", closefd=True
            ) as stderr_stream:
                try:
                    process = subprocess.Popen(
                        list(task["argv"]),
                        cwd=ROOT,
                        env=environment,
                        stdout=stdout_stream,
                        stderr=stderr_stream,
                    )
                    try:
                        return_code = process.wait(
                            timeout=timeout_seconds
                        )
                    except BaseException:
                        process.terminate()
                        try:
                            process.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise
                except BaseException as error:
                    task_error = error
                stdout_stream.flush()
                os.fsync(stdout_stream.fileno())
                stderr_stream.flush()
                os.fsync(stderr_stream.fileno())
        stdout_value = stdout_temporary.read_bytes()
        stderr_value = stderr_temporary.read_bytes()
        audit: dict[str, Any] | None = None
        if task_error is None and return_code == 0:
            try:
                if task["role"] == "capability_probe":
                    audit = validate_capability_output(stdout_value)
                else:
                    audit = validate_jsonl_output(
                        stdout_value, config, task
                    )
            except BaseException as error:
                task_error = error
        if task_error is None and return_code == 0:
            publish_new_file(stdout_temporary, stdout_path)
            publish_new_file(stderr_temporary, stderr_path)
            status = "completed"
            stdout_evidence = _file_evidence(stdout_path, output_dir)
            stderr_evidence = _file_evidence(stderr_path, output_dir)
            error_summary = None
        else:
            failed_stdout = _preserve_failed_file(
                stdout_temporary, output_dir, task_id, "stdout"
            )
            failed_stderr = _preserve_failed_file(
                stderr_temporary, output_dir, task_id, "stderr"
            )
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
        completed_monotonic_ns = time.monotonic_ns()
        completed_utc = utc_now()
        launch = {
            "schema_version": SCHEMA_VERSION,
            "schedule_index": task["schedule_index"],
            "task_id": task_id,
            "role": task["role"],
            "block_index": task["block_index"],
            "variant": task["variant"],
            "argv": list(task["argv"]),
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "started_at_monotonic_ns": started_monotonic_ns,
            "completed_at_monotonic_ns": completed_monotonic_ns,
            "duration_ns": completed_monotonic_ns - started_monotonic_ns,
            "monotonic_clock": "CLOCK_MONOTONIC",
            "return_code": return_code,
            "status": status,
            "stdout": stdout_evidence,
            "stderr": stderr_evidence,
            "audit_sha256": value_digest(audit) if audit is not None else None,
            "error": error_summary,
        }
        require(
            parse_utc(completed_utc, f"{task_id}.completed_at")
            >= parse_utc(started_utc, f"{task_id}.started_at"),
            f"{task_id}: UTC timestamps run backward",
        )
        require(
            completed_monotonic_ns >= started_monotonic_ns,
            f"{task_id}: monotonic timestamps run backward",
        )
        manifest["launches"].append(launch)
        manifest["active_task_id"] = None
        manifest["updated_at_utc"] = completed_utc
        manifest["updated_at_monotonic_ns"] = completed_monotonic_ns
        atomic_json(manifest_path, manifest, replace=True)
        if status != "completed":
            if isinstance(task_error, CampaignTermination):
                raise task_error
            if isinstance(task_error, KeyboardInterrupt):
                raise task_error
            if task_error is not None:
                raise CampaignError(
                    f"{task_id}: {type(task_error).__name__}: {task_error}"
                ) from task_error
            raise CampaignError(
                f"{task_id}: benchmark exited with code {return_code}"
            )
        return audit
    except BaseException:
        if stdout_temporary.exists():
            stdout_temporary.unlink(missing_ok=True)
        if stderr_temporary.exists():
            stderr_temporary.unlink(missing_ok=True)
        raise


def build_file_inventory(
    output_dir: pathlib.Path,
    relative_paths: Iterable[pathlib.Path],
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for relative in sorted(relative_paths, key=lambda item: item.as_posix()):
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "inventory: unsafe relative path",
        )
        key = relative.as_posix()
        require(key not in seen, f"inventory: duplicate path {key}")
        seen.add(key)
        absolute = output_dir / relative
        require(absolute.is_file(), f"inventory: missing file {key}")
        entry = {
            "path": key,
            "sha256": sha256_file(absolute),
            "bytes": absolute.stat().st_size,
            "records": None,
        }
        if absolute.suffix == ".jsonl":
            entry["records"] = len(
                decode_jsonl_bytes(absolute.read_bytes(), key)
            )
        entries.append(entry)
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "files": entries,
        "inventory_digest": value_digest(entries),
    }


def verify_raw_inventory(
    output_dir: pathlib.Path,
    inventory: Mapping[str, Any],
    *,
    expected_paths: set[str] | None = None,
) -> None:
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "inventory: schema or experiment differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list) and files, "inventory: files are missing")
    paths: set[str] = set()
    for entry in files:
        require(isinstance(entry, dict), "inventory: entry is not an object")
        relative = entry.get("path")
        require(
            isinstance(relative, str)
            and relative not in paths
            and not pathlib.Path(relative).is_absolute()
            and ".." not in pathlib.Path(relative).parts,
            "inventory: unsafe or duplicate path",
        )
        paths.add(relative)
        absolute = output_dir / relative
        require(absolute.is_file(), f"inventory: file disappeared: {relative}")
        require(
            entry.get("sha256") == sha256_file(absolute)
            and entry.get("bytes") == absolute.stat().st_size,
            f"inventory: hash or size differs: {relative}",
        )
        if entry.get("records") is not None:
            require(
                entry["records"]
                == len(decode_jsonl_bytes(absolute.read_bytes(), relative)),
                f"inventory: record count differs: {relative}",
            )
    require(
        inventory.get("inventory_digest") == value_digest(files),
        "inventory: aggregate digest differs",
    )
    if expected_paths is not None:
        require(
            paths == expected_paths,
            "inventory: listed paths are not the complete expected set",
        )
        observed_paths: set[str] = set()
        for root_name in ("raw", "environment"):
            root = output_dir / root_name
            if root.is_dir():
                observed_paths.update(
                    path.relative_to(output_dir).as_posix()
                    for path in root.rglob("*")
                    if path.is_file()
                )
        require(
            observed_paths == expected_paths,
            "inventory: on-disk raw/environment file set differs",
        )
        failed_root = output_dir / "failed"
        require(
            not failed_root.exists()
            or not any(path.is_file() for path in failed_root.rglob("*")),
            "inventory: sealed run retains failed launch output",
        )


def partial_inventory(output_dir: pathlib.Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for root_name in ("raw", "failed", "environment"):
        root = output_dir / root_name
        if not root.is_dir():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            entries.append(_file_evidence(path, output_dir))
    for name in ("raw-inventory.json",):
        path = output_dir / name
        if path.is_file():
            entries.append(_file_evidence(path, output_dir))
    entries.sort(key=lambda item: str(item["path"]))
    return entries


def validate_launch_log(
    launches: Sequence[Mapping[str, Any]],
    schedule: Sequence[Mapping[str, Any]],
) -> None:
    require(
        len(launches) == len(schedule),
        "launch log: declared/executed task count differs",
    )
    previous_completed = -1
    for launch, task in zip(launches, schedule, strict=True):
        require(
            launch.get("schedule_index") == task.get("schedule_index")
            and launch.get("task_id") == task.get("task_id")
            and launch.get("role") == task.get("role")
            and launch.get("block_index") == task.get("block_index")
            and launch.get("variant") == task.get("variant")
            and launch.get("argv") == task.get("argv")
            and launch.get("status") == "completed",
            "launch log: execution differs from declared schedule",
        )
        started = _integer(
            launch.get("started_at_monotonic_ns"),
            "launch.started_at_monotonic_ns",
        )
        completed = _integer(
            launch.get("completed_at_monotonic_ns"),
            "launch.completed_at_monotonic_ns",
        )
        require(
            started >= previous_completed and completed >= started,
            "launch log: monotonic intervals overlap or run backward",
        )
        require(
            launch.get("duration_ns") == completed - started
            and launch.get("monotonic_clock") == "CLOCK_MONOTONIC"
            and type(launch.get("return_code")) is int
            and launch.get("return_code") == 0,
            "launch log: duration, clock, or return code differs",
        )
        for stream in ("stdout", "stderr"):
            evidence = launch.get(stream)
            require(
                isinstance(evidence, dict)
                and evidence.get("path")
                == task.get(f"{stream}_path"),
                f"launch log: {stream} path differs from schedule",
            )
        previous_completed = completed
        require(
            parse_utc(
                str(launch.get("completed_at_utc")),
                "launch.completed_at_utc",
            )
            >= parse_utc(
                str(launch.get("started_at_utc")),
                "launch.started_at_utc",
            ),
            "launch log: UTC interval runs backward",
        )


def verify_sealed_run(output_dir: pathlib.Path) -> dict[str, Any]:
    """Recheck every hash and declared launch of a completed campaign."""

    output_dir = output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    require(manifest_path.is_file(), "sealed run: manifest is missing")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), "sealed run: manifest is not an object")
    require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("experiment") == EXPERIMENT
        and manifest.get("status") == "sealed"
        and manifest.get("phase") == "complete",
        "sealed run: status or identity differs",
    )
    schedule = manifest.get("schedule")
    launches = manifest.get("launches")
    require(
        isinstance(schedule, list)
        and isinstance(launches, list)
        and manifest.get("schedule_sha256") == value_digest(schedule),
        "sealed run: schedule is missing or its digest differs",
    )
    validate_launch_log(launches, schedule)
    for launch in launches:
        for stream in ("stdout", "stderr"):
            evidence = launch.get(stream)
            require(
                isinstance(evidence, dict),
                f"sealed run: {stream} evidence is missing",
            )
            relative = _safe_relative(str(evidence.get("path")))
            absolute = output_dir / relative
            require(
                absolute.is_file()
                and evidence.get("sha256") == sha256_file(absolute)
                and evidence.get("bytes") == absolute.stat().st_size,
                f"sealed run: launch {stream} changed: {relative}",
            )
    for artifact_name in (
        "config",
        "platform_profile",
        "runner",
        "binary",
    ):
        artifact = manifest.get(artifact_name)
        require(
            isinstance(artifact, dict)
            and isinstance(artifact.get("path"), str)
            and isinstance(artifact.get("sha256"), str),
            f"sealed run: {artifact_name} identity is missing",
        )
        artifact_path = pathlib.Path(artifact["path"])
        require(
            artifact_path.is_file()
            and sha256_file(artifact_path) == artifact["sha256"],
            f"sealed run: {artifact_name} changed",
        )
    config_path = pathlib.Path(manifest["config"]["path"])
    binary_path = pathlib.Path(manifest["binary"]["path"])
    config = load_config(config_path)
    expected_schedule = build_schedule(binary_path, config)
    require(
        schedule == expected_schedule,
        "sealed run: declared schedule differs from sealed config/binary",
    )
    recomputed_audits: dict[str, dict[str, Any]] = {}
    for task, launch in zip(schedule, launches, strict=True):
        stdout_evidence = launch["stdout"]
        stdout_path = output_dir / _safe_relative(
            str(stdout_evidence["path"])
        )
        if task["role"] == "capability_probe":
            audit = validate_capability_output(stdout_path.read_bytes())
        else:
            audit = validate_jsonl_output(
                stdout_path.read_bytes(), config, task
            )
            recomputed_audits[str(task["task_id"])] = audit
        require(
            launch.get("audit_sha256") == value_digest(audit),
            f"sealed run: launch audit differs: {task['task_id']}",
        )
    recomputed_validation = validate_campaign_results(
        recomputed_audits, schedule
    )
    require(
        manifest.get("campaign_validation") == recomputed_validation,
        "sealed run: campaign validation does not reproduce from raw JSONL",
    )
    recomputed_build_identity = {
        "binary_sha256": manifest["binary"]["sha256"],
        "benchmark_provenance": recomputed_validation["provenance"],
        "config_sha256": manifest["config"]["sha256"],
        "platform_sha256": manifest["platform_profile"]["sha256"],
        "runner_sha256": manifest["runner"]["sha256"],
    }
    require(
        manifest.get("build_digest")
        == value_digest(recomputed_build_identity),
        "sealed run: build digest does not reproduce",
    )
    environment = manifest.get("environment")
    require(
        isinstance(environment, dict),
        "sealed run: environment identity is missing",
    )
    environment_path = output_dir / _safe_relative(
        str(environment.get("path"))
    )
    require(
        environment_path.is_file()
        and environment.get("sha256") == sha256_file(environment_path),
        "sealed run: environment manifest changed",
    )
    raw_inventory = manifest.get("raw_inventory")
    require(
        isinstance(raw_inventory, dict)
        and raw_inventory.get("path") == "raw-inventory.json",
        "sealed run: raw inventory identity is missing",
    )
    inventory_path = output_dir / "raw-inventory.json"
    require(
        inventory_path.is_file()
        and raw_inventory.get("sha256") == sha256_file(inventory_path),
        "sealed run: raw inventory file changed",
    )
    inventory = read_json(inventory_path)
    require(
        isinstance(inventory, dict),
        "sealed run: raw inventory is not an object",
    )
    expected_inventory_paths = {
        str(task[field])
        for task in schedule
        for field in ("stdout_path", "stderr_path")
    }
    expected_inventory_paths.add(str(environment["path"]))
    clock_preflight = manifest.get("clock_preflight")
    if (
        isinstance(clock_preflight, dict)
        and clock_preflight.get("sealed_copy_sha256") is not None
    ):
        expected_inventory_paths.add(
            "environment/clock-preflight.json"
        )
    verify_raw_inventory(
        output_dir,
        inventory,
        expected_paths=expected_inventory_paths,
    )
    require(
        raw_inventory.get("inventory_digest")
        == inventory.get("inventory_digest"),
        "sealed run: manifest/inventory aggregate digest differs",
    )
    validation = recomputed_validation
    require(
        isinstance(validation, dict)
        and validation.get("status") == "PASS"
        and validation.get("validated_timed_launches") == 10
        and validation.get("validated_correctness_replays") == 10,
        "sealed run: campaign validation is incomplete",
    )
    require(
        isinstance(manifest.get("build_digest"), str)
        and len(manifest["build_digest"]) == 64,
        "sealed run: build digest is missing",
    )
    return manifest


def create_initial_manifest(
    *,
    config_path: pathlib.Path,
    config_sha256: str,
    platform_path: pathlib.Path,
    platform_sha256: str,
    binary_path: pathlib.Path,
    schedule: Sequence[Mapping[str, Any]],
    timeout_seconds: float,
) -> dict[str, Any]:
    started_utc = utc_now()
    started_monotonic_ns = time.monotonic_ns()
    runner_path = pathlib.Path(__file__).resolve()
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "status": "incomplete",
        "phase": "initialized",
        "started_at_utc": started_utc,
        "started_at_monotonic_ns": started_monotonic_ns,
        "updated_at_utc": started_utc,
        "updated_at_monotonic_ns": started_monotonic_ns,
        "monotonic_clock": "CLOCK_MONOTONIC",
        "active_task_id": None,
        "failure": None,
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "qualification_reasons": [
            "runtime_telemetry_not_captured",
        ],
        "config": {
            "path": str(config_path),
            "sha256": config_sha256,
        },
        "platform_profile": {
            "path": str(platform_path),
            "sha256": platform_sha256,
        },
        "runner": {
            "path": str(runner_path),
            "sha256": sha256_file(runner_path),
        },
        "binary": {
            "path": str(binary_path),
            "sha256": None,
            "bytes": None,
        },
        "environment": None,
        "clock_preflight": None,
        "build_digest": None,
        "schedule_sha256": value_digest(schedule),
        "schedule": list(schedule),
        "launch_timeout_seconds": timeout_seconds,
        "launches": [],
        "campaign_validation": None,
        "raw_inventory": None,
        "partial_file_inventory": [],
    }


def run_campaign(
    *,
    config_path: pathlib.Path,
    binary_override: pathlib.Path | None,
    output_dir: pathlib.Path,
    clock_preflight: pathlib.Path | None,
    timeout_seconds: float,
    dry_run: bool,
) -> dict[str, Any]:
    require(
        math.isfinite(timeout_seconds) and timeout_seconds > 0.0,
        "timeout must be positive and finite",
    )
    config_path = config_path.resolve()
    config = load_config(config_path)
    platform_path = resolve_repo_path(str(config["platform_profile"]))
    require(platform_path.is_file(), "platform profile is missing")
    platform_profile = read_json(platform_path)
    require(
        isinstance(platform_profile, dict),
        "platform profile root is not an object",
    )
    binary_path = (
        binary_override.resolve()
        if binary_override is not None
        else resolve_repo_path(str(config["binary"]))
    )
    schedule = build_schedule(binary_path, config)
    output_dir = output_dir.absolute()
    if output_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing run directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=False)
    _fsync_directory(output_dir.parent)
    manifest_path = output_dir / "manifest.json"
    manifest = create_initial_manifest(
        config_path=config_path,
        config_sha256=sha256_file(config_path),
        platform_path=platform_path,
        platform_sha256=sha256_file(platform_path),
        binary_path=binary_path,
        schedule=schedule,
        timeout_seconds=timeout_seconds,
    )
    atomic_json(manifest_path, manifest, replace=False)
    try:
        environment_path = output_dir / "environment" / "environment.json"
        atomic_json(
            environment_path, capture_environment(), replace=False
        )
        manifest["environment"] = {
            "path": environment_path.relative_to(output_dir).as_posix(),
            "sha256": sha256_file(environment_path),
        }
        preflight_start = time.monotonic_ns()
        manifest["clock_preflight"] = inspect_clock_preflight(
            clock_preflight,
            platform_profile=platform_profile,
            first_launch_monotonic_ns=preflight_start,
            output_dir=output_dir,
        )
        if manifest["clock_preflight"]["status"] != "PASS":
            manifest["qualification_reasons"].append(
                "clock_preflight_missing_or_invalid"
            )
        manifest["phase"] = "preflight_complete"
        manifest["updated_at_utc"] = utc_now()
        manifest["updated_at_monotonic_ns"] = time.monotonic_ns()
        atomic_json(manifest_path, manifest, replace=True)

        if dry_run:
            if binary_path.is_file() and os.access(binary_path, os.X_OK):
                manifest["binary"] = {
                    "path": str(binary_path),
                    "sha256": sha256_file(binary_path),
                    "bytes": binary_path.stat().st_size,
                }
            manifest["status"] = "dry_run"
            manifest["phase"] = "complete"
            manifest["completed_at_utc"] = utc_now()
            manifest["completed_at_monotonic_ns"] = time.monotonic_ns()
            manifest["qualification_reasons"].append("dry_run")
            atomic_json(manifest_path, manifest, replace=True)
            return manifest

        require(
            binary_path.is_file() and os.access(binary_path, os.X_OK),
            "cuda_gate_bench is missing or not executable",
        )
        binary_sha256 = sha256_file(binary_path)
        manifest["binary"] = {
            "path": str(binary_path),
            "sha256": binary_sha256,
            "bytes": binary_path.stat().st_size,
        }

        audits: dict[str, dict[str, Any]] = {}
        for task in schedule:
            audit = execute_task(
                task,
                output_dir=output_dir,
                config=config,
                timeout_seconds=timeout_seconds,
                manifest=manifest,
                manifest_path=manifest_path,
            )
            if task["role"] != "capability_probe":
                require(audit is not None, "benchmark audit is missing")
                audits[str(task["task_id"])] = audit

        validate_launch_log(manifest["launches"], schedule)
        campaign_validation = validate_campaign_results(audits, schedule)
        manifest["campaign_validation"] = campaign_validation
        observed_provenance = campaign_validation["provenance"]
        build_identity = {
            "binary_sha256": binary_sha256,
            "benchmark_provenance": observed_provenance,
            "config_sha256": manifest["config"]["sha256"],
            "platform_sha256": manifest["platform_profile"]["sha256"],
            "runner_sha256": manifest["runner"]["sha256"],
        }
        manifest["build_digest"] = value_digest(build_identity)

        inventory_paths = [
            _safe_relative(str(task["stdout_path"])) for task in schedule
        ] + [
            _safe_relative(str(task["stderr_path"])) for task in schedule
        ] + [
            pathlib.Path("environment/environment.json"),
        ]
        if manifest["clock_preflight"]["sealed_copy_sha256"] is not None:
            inventory_paths.append(
                pathlib.Path("environment/clock-preflight.json")
            )
        inventory = build_file_inventory(output_dir, inventory_paths)
        inventory_path = output_dir / "raw-inventory.json"
        atomic_json(inventory_path, inventory, replace=False)
        manifest["raw_inventory"] = {
            "path": "raw-inventory.json",
            "sha256": sha256_file(inventory_path),
            "inventory_digest": inventory["inventory_digest"],
            "files": len(inventory["files"]),
        }
        for label, path, expected in (
            ("config", config_path, manifest["config"]["sha256"]),
            (
                "platform profile",
                platform_path,
                manifest["platform_profile"]["sha256"],
            ),
            ("runner", pathlib.Path(__file__).resolve(), manifest["runner"]["sha256"]),
            ("binary", binary_path, binary_sha256),
        ):
            require(
                sha256_file(path) == expected,
                f"{label} changed during campaign",
            )
        manifest["status"] = "sealed"
        manifest["phase"] = "complete"
        manifest["completed_at_utc"] = utc_now()
        manifest["completed_at_monotonic_ns"] = time.monotonic_ns()
        manifest["active_task_id"] = None
        manifest["failure"] = None
        manifest["partial_file_inventory"] = []
        atomic_json(manifest_path, manifest, replace=True)
        verify_sealed_run(output_dir)
        return manifest
    except BaseException as error:
        manifest["status"] = "incomplete"
        manifest["phase"] = "aborted"
        manifest["aborted_at_utc"] = utc_now()
        manifest["aborted_at_monotonic_ns"] = time.monotonic_ns()
        manifest["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        try:
            manifest["partial_file_inventory"] = partial_inventory(output_dir)
            atomic_json(manifest_path, manifest, replace=True)
        except BaseException as manifest_error:
            print(
                f"ERROR: could not update incomplete manifest: "
                f"{manifest_error}",
                file=sys.stderr,
            )
        raise


def parse_arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the five-block crossed diagonal-support calibration. "
            "Existing output directories are never reused."
        )
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path(
            "configs/experiments/"
            "jetson-diagonal-support-runtime-scan-ab.json"
        ),
    )
    parser.add_argument("--binary", type=pathlib.Path)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--clock-preflight",
        type=pathlib.Path,
        help=(
            "optional sealed root or read-only Jetson clock preflight "
            "envelope; missing or invalid evidence keeps the campaign "
            "exploratory"
        ),
    )
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="seal the declared argv schedule without launching the binary",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    result = run_campaign(
        config_path=arguments.config,
        binary_override=arguments.binary,
        output_dir=arguments.output_dir,
        clock_preflight=arguments.clock_preflight,
        timeout_seconds=arguments.timeout_seconds,
        dry_run=arguments.dry_run,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "experiment": result["experiment"],
                "output_dir": str(arguments.output_dir.absolute()),
                "declared_launches": len(result["schedule"]),
                "completed_launches": len(result["launches"]),
                "promotion_eligible": result["promotion_eligible"],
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
