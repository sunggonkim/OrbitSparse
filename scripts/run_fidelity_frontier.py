#!/usr/bin/env python3
"""Run a sealed Jetson accuracy--speed--memory frontier campaign.

Timed invocations never export or compare the state vector.  Once every timed
thermal block is complete, a distinct, untimed invocation replays each
workload/seed/variant cell, compares every gate with CPU dense, and audits the
final state, computational-basis distribution, and observables.
Checkpoints and the final raw-file inventory are replaced atomically so an
interrupted campaign can resume without silently changing its schedule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform as host_platform
import random
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Iterator


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from jetson_telemetry import (  # noqa: E402
    TegrastatsCapture,
    capture_clock_preflight,
    evaluate_claim_qualification,
    join_tasks_to_samples,
    validate_clock_preflight,
)


TIMED_ROLE = "timed"
CORRECTNESS_ROLE = "correctness_replay"
ROLES = frozenset({TIMED_ROLE, CORRECTNESS_ROLE})
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
POLICY_DIGEST_RE = re.compile(
    r"^(?:sha256|fnv1a64x4-v1):[0-9a-f]{64}$"
)
CONFIG_SCHEMA_VERSION = 3
ARTIFACT_SCHEMA_VERSION = 4
ACCURACY_RECEIPT_SCHEMA_VERSION = 2
ACCURACY_COMPOSITION_RULE = "pure_state_trace_distance_sum_v2"
ACCURACY_ROUNDING_POLICY = (
    "rational_target_budget_down_projection_interval_outward_v2"
)
CAMPAIGN_POLICY_HISTORY = (
    "jetson-fidelity-frontier-execution-policy-v6-publication-charged-time"
)
HARDENED_EVIDENCE_CONTRACT = (
    "jetson-c9-hardened-evidence-v3-publication-charged-time"
)
CORRECTNESS_VERIFICATION_MODE = (
    "per_gate_cpu_dense_and_final_state_differential"
)
CORRECTNESS_MAX_QUBITS = 24
FIDELITY_COMPARISON_SLACK = 1.0e-12
HARDENED_WORKLOAD_SUITES = frozenset(
    {"c9_q22_heavy_tail", "c9_natural_frontier"}
)
TRUSTED_TEGRSTATS = Path("/usr/bin/tegrastats")
TELEMETRY_INTERVAL_MS = 200
REPLAY_THERMAL_EPOCH = 1_000_000
ARTIFACT_SOURCE_FILES = (
    "scripts/run_fidelity_frontier.py",
    "scripts/jetson_telemetry.py",
    "scripts/capture_jetson_readonly_preflight.py",
    "scripts/capture_jetson_preflight.py",
)
EXECUTION_POLICY_DIGEST_SCOPE_V1 = (
    "complete_cli_backend_execution_policy_v1"
)
EXECUTION_POLICY_DIGEST_SCOPE_V2 = (
    "complete_cli_backend_execution_policy_v2"
)
EXECUTION_POLICY_DIGEST_SCOPE = EXECUTION_POLICY_DIGEST_SCOPE_V1
APPROXIMATION_PUBLICATION_COMMIT = "commit"
APPROXIMATION_DELETION_AUTHORITY_COMMIT = "accuracy_ledger_commit"
PRIMARY_CHARGED_TIME_FIELD = (
    "elapsed_ns_including_transformation_preprocessing"
)
EXECUTION_TIME_FIELD = "elapsed_ns"
TRANSFORMATION_PREPROCESSING_TIME_FIELD = (
    "transformation_preprocessing_elapsed_ns"
)
TIMED_EXECUTION_TIMING_SCOPE = (
    "backend gate application loop plus explicit backend finalization; "
    "final validation excluded"
)
CORRECTNESS_EXECUTION_TIMING_SCOPE = (
    "backend gate application plus CPU per-gate differential verification "
    "and explicit backend finalization; exact-reference block-mass "
    "concentration is paused out of this interval; final-state exports, "
    "comparison, distribution, and observable metrics are performed after "
    "and excluded from this timer"
)
BACKEND_TIMED_REGION_SCOPE = (
    "backend_gate_or_cuda_event_regions_exclude_zero_estimator_host_shadow"
)
PRIMARY_CHARGED_TIME_BOUNDARY = (
    "gate_schedule_planning_plus_wire_layout_circuit_transformation_and_"
    "mass_epoch_projection_planning_plus_post_backend_initialization_"
    "execution_through_explicit_finalization"
)
PRIMARY_CHARGED_TIME_EXCLUSIONS = (
    "process_startup_and_input_loading",
    "backend_construction_and_initialization",
    "post_timer_output_and_final_validation",
)
CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2 = (
    "cuda_backend_contract_trigger_retained_mass_precision_"
    "geometry_signed_monomial_support_only_projection_mode_"
    "publication_mode_ordered_epoch_plan_roi_threshold_trace_v2_"
    "rational_budget_outward_rounding"
)
VARIANT_CONTRACT = {
    "vendor_dense": ("dense_cuquantum", "exact", 1.0),
    "exact_sparse": ("block_sparse_cuda", "exact", 1.0),
    "f9999_sparse": ("block_sparse_budgeted_cuda", "f9999", 0.9999),
    "f99_sparse": ("block_sparse_budgeted_cuda", "f99", 0.99),
    "f95_sparse": ("block_sparse_budgeted_cuda", "f95", 0.95),
    "f90_sparse": ("block_sparse_budgeted_cuda", "f90", 0.90),
}
ACCURACY_CONTRACT_AUTHORITY = {
    "exact": (10_000, 10_000, 0.0),
    "f9999": (9_999, 10_000, float.fromhex("0x1.47ae147ae147ap-7")),
    "f99": (9_900, 10_000, float.fromhex("0x1.9999999999999p-4")),
    "f95": (9_500, 10_000, float.fromhex("0x1.c9f25c5bfedd9p-3")),
    "f90": (9_000, 10_000, float.fromhex("0x1.43d136248490ep-2")),
}
REFERENCE_MASS_CONCENTRATION_FIELD = (
    "reference_block_mass_concentration_trace"
)
REFERENCE_MASS_CONCENTRATION_TIERS = (
    ("exact", 10_000, 10_000),
    ("f9999", 9_999, 10_000),
    ("f99", 9_900, 10_000),
    ("f95", 9_500, 10_000),
    ("f90", 9_000, 10_000),
)
REFERENCE_MASS_CONCENTRATION_ROOT_FIELDS = frozenset(
    {
        "schema_version",
        "scope",
        "role",
        "deletion_authority",
        "realized_performance",
        "block_coordinate_system",
        "mass_definition",
        "rho_definition",
        "ranking_and_tie_break",
        "exact_zero_definition",
        "nonfinite_policy",
        "auc_definition",
        "mass_boundary_certificate_semantics",
        "sorted_payload_digest_semantics",
        "long_double_max_digits10",
        "block_bits",
        "block_amplitudes",
        "logical_blocks",
        "gate_count",
        "evidence_elapsed_ns",
        "gates",
        "tier_gate_lifetime_summaries",
    }
)
REFERENCE_MASS_CONCENTRATION_GATE_FIELDS = frozenset(
    {
        "gate_index",
        "reference_norm2",
        "reference_norm2_decimal",
        "sorted_nonzero_block_payload_digest",
        "exact_nonzero_blocks",
        "exact_nonzero_block_ratio",
        "tiers",
    }
)
REFERENCE_MASS_CONCENTRATION_TIER_FIELDS = frozenset(
    {
        "contract_id",
        "target_squared_fidelity_numerator",
        "target_squared_fidelity_denominator",
        "k_f",
        "rho_f",
        "mass_boundary_certificate",
    }
)
REFERENCE_MASS_BOUNDARY_CERTIFICATE_FIELDS = frozenset(
    {
        "numeric_format",
        "retained_mass_decimal",
        "previous_retained_mass_decimal",
        "retained_threshold_lhs_decimal",
        "previous_threshold_lhs_decimal",
        "threshold_rhs_decimal",
    }
)
REFERENCE_MASS_CONCENTRATION_SUMMARY_FIELDS = frozenset(
    {
        "contract_id",
        "target_squared_fidelity_numerator",
        "target_squared_fidelity_denominator",
        "gate_lifetime_k_f_auc_block_gate_steps",
        "gate_lifetime_rho_f_auc_gate_steps",
        "mean_k_f",
        "mean_rho_f",
        "minimum_k_f",
        "maximum_k_f",
    }
)
REFERENCE_MASS_BOUNDARY_CERTIFICATE_SEMANTICS = (
    "approximate_tiers_store_long_double_decimal_boundary_products_"
    "retained_lhs_ge_rhs_previous_lhs_lt_rhs"
)
REFERENCE_MASS_SORTED_PAYLOAD_DIGEST_SEMANTICS = (
    "sha256_over_domain_geometry_and_mass_sorted_nonzero_block_ids_with_"
    "canonical_zero_binary64_payload_bits"
)
REFERENCE_MASS_DECIMAL_FORMAT = (
    "scientific_decimal_long_double_max_digits10"
)
SCIENTIFIC_DECIMAL_RE = re.compile(
    r"^[+-]?[0-9]\.[0-9]+[eE][+-][0-9]+$"
)
EXACT_EXECUTION_FLAGS = (
    (
        "certified_support",
        "certified_support_fast_path",
        "--certified-support",
        "--no-certified-support",
    ),
    (
        "deferred_monomial_epoch",
        "deferred_monomial_epoch",
        "--deferred-monomial-epoch",
        "--no-deferred-monomial-epoch",
    ),
    (
        "affine_phase_compiler",
        "affine_phase_compiler",
        "--affine-phase-compiler",
        "--no-affine-phase-compiler",
    ),
    (
        "block_phase_frame",
        "block_phase_frame",
        "--block-phase-frame",
        "--no-block-phase-frame",
    ),
    (
        "active_id_orbit_planner",
        "active_id_orbit_planner",
        "--active-id-orbit-planner",
        "--no-active-id-orbit-planner",
    ),
    (
        "sorted_inverse_publication_fast_path",
        "sorted_inverse_publication_fast_path",
        "--sorted-inverse-publication-fast-path",
        "--no-sorted-inverse-publication-fast-path",
    ),
    (
        "internal_all_active_direct_commit",
        "internal_all_active_direct_commit",
        "--internal-all-active-direct-commit",
        "--no-internal-all-active-direct-commit",
    ),
    (
        "external_all_active_direct_commit",
        "external_all_active_direct_commit",
        "--external-all-active-direct-commit",
        "--no-external-all-active-direct-commit",
    ),
    (
        "external_diagonal_support_fast_path",
        "external_diagonal_support_fast_path",
        "--external-diagonal-support-fast-path",
        "--no-external-diagonal-support-fast-path",
    ),
)
BUDGETED_SIGNED_MONOMIAL_FLAG = (
    "budgeted_signed_monomial_fast_path",
    "--budgeted-signed-monomial-fast-path",
    "--no-budgeted-signed-monomial-fast-path",
)
BUDGETED_SUPPORT_ONLY_FLAG = (
    "budgeted_support_only_fast_path",
    "--budgeted-support-only-fast-path",
    "--no-budgeted-support-only-fast-path",
)
EXACT_SPARSE_BACKEND = "block_sparse_cuda"
BUDGETED_SPARSE_BACKEND = "block_sparse_budgeted_cuda"
CUDA_PROJECTION_MODES = frozenset(
    {"legacy_fixed_retain", "fixed_scoped", "mass_epoch_scoped"}
)
SPARSE_BACKENDS = frozenset(
    {EXACT_SPARSE_BACKEND, BUDGETED_SPARSE_BACKEND}
)
CHECKPOINT_FORMAT = "append-only-canonical-jsonl-v1"
CHECKPOINT_CHAIN_ALGORITHM = "sha256-length-prefixed-chain-v1"
CHECKPOINT_CHAIN_GENESIS = hashlib.sha256(
    b"sparseq-fidelity-checkpoint-chain-v1"
).hexdigest()
CHECKPOINT_PROJECTION_VERSION = 3
CHECKPOINT_JOIN_FIELDS = (
    "circuit_semantic_digest",
    "seed",
    "qubits",
    "block_bits",
    "precision",
    "backend",
    "accuracy_contract_id",
    "accuracy_receipt_schema_version",
    "accuracy_composition_rule",
    "accuracy_contract_target_squared_fidelity_numerator",
    "accuracy_contract_target_squared_fidelity_denominator",
    "accuracy_contract_rounding_policy",
    "approximation_policy_digest",
    "approximation_policy_digest_algorithm",
    "approximation_policy_config",
    "approximation_experiment_policy_digest",
    "approximation_experiment_policy_digest_algorithm",
    "approximation_policy_digest_scope",
    "approximation_publication_mode",
    "approximation_deletion_authority",
    "shadow_trajectory_role",
    "approximation_shadow_cumulative_debit",
    "approximation_shadow_receipt_count",
    "approximation_shadow_semantic_generation",
    "external_diagonal_support_fast_path",
    "execution_policy_digest_scope",
)
RAW_INVENTORY_SCOPE_LEGACY = (
    "all_regular_files_except_this_manifest_and_temporary_files"
)
RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST = (
    "all_regular_files_except_raw_and_final_manifest_and_temporary_files"
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_projection_controller(config: dict[str, Any]) -> None:
    mode = config.get("budgeted_projection_mode")
    require(
        mode in CUDA_PROJECTION_MODES,
        "budgeted_projection_mode is invalid",
    )
    threshold = integer(
        config.get("minimum_avoided_block_gate_uses"),
        "minimum_avoided_block_gate_uses",
    )
    require(
        mode == "mass_epoch_scoped" or threshold == 0,
        "minimum avoided block-gate uses requires mass_epoch_scoped",
    )


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _strict_json_object(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def decode_json_bytes(value: bytes, label: str) -> Any:
    try:
        return json.loads(
            value.decode("utf-8"),
            object_pairs_hook=_strict_json_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{label}: invalid JSON: {error}") from error


def read_json(path: Path) -> Any:
    return decode_json_bytes(path.read_bytes(), str(path))


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def value_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_bytes_new(
    path: Path, value: bytes, *, executable: bool = False
) -> None:
    """Publish one immutable artifact without replacing an existing name."""

    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output: {path}")
    require(not path.exists(), f"refusing to replace artifact: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o755 if executable else 0o644)
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ValueError(
                f"refusing to replace artifact: {path}"
            ) from error
        temporary.unlink()
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def atomic_write_jsonl(
    path: Path, records: Iterable[dict[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as stream:
            for record in records:
                stream.write(canonical_bytes(record) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    for line_number, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line:
            continue
        value = decode_json_bytes(line, f"{path}:{line_number}")
        require(
            isinstance(value, dict),
            f"{path}:{line_number}: JSONL value must be an object",
        )
        records.append(value)
    return records


def _git_output(arguments: list[str]) -> bytes | None:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=REPOSITORY_ROOT,
            env={
                "LC_ALL": "C",
                "LANG": "C",
                "PATH": "/usr/bin:/bin",
            },
            check=False,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return completed.stdout if completed.returncode == 0 else None


def source_identity() -> dict[str, Any]:
    """Hash-bind Git HEAD, status, and every tracked worktree file."""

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
        Path(item.decode("utf-8", errors="surrogateescape"))
        for item in tracked.split(b"\0")
        if item
    ]
    digest = hashlib.sha256()
    count = 0
    for relative in sorted(paths, key=lambda item: item.as_posix()):
        absolute = REPOSITORY_ROOT / relative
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
        count += 1
    return {
        "git_repository": True,
        "git_sha": head.decode("ascii", errors="replace").strip(),
        "git_dirty": bool(status),
        "working_tree_status_sha256": sha256_bytes(status),
        "tracked_worktree_sha256": digest.hexdigest(),
        "tracked_files": count,
    }


def boot_id_sha256() -> str | None:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(
            encoding="utf-8"
        ).strip()
    except (OSError, UnicodeError):
        return None
    return sha256_bytes(value.encode("utf-8"))


def file_identity(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    metadata = resolved.stat()
    require(
        stat.S_ISREG(metadata.st_mode),
        f"artifact is not a regular file: {path}",
    )
    return {
        "requested_path": str(path),
        "resolved_path": str(resolved),
        "sha256": sha256(resolved),
        "bytes": metadata.st_size,
        "device": metadata.st_dev,
        "inode": metadata.st_ino,
        "mode": stat.S_IMODE(metadata.st_mode),
        "uid": metadata.st_uid,
        "gid": metadata.st_gid,
        "mtime_ns": metadata.st_mtime_ns,
    }


def trusted_tegrastats_identity() -> dict[str, Any]:
    identity = file_identity(TRUSTED_TEGRSTATS)
    require(
        identity["requested_path"] == str(TRUSTED_TEGRSTATS)
        and identity["resolved_path"] == str(TRUSTED_TEGRSTATS)
        and identity["uid"] == 0
        and int(identity["mode"]) & 0o022 == 0
        and re.fullmatch(r"[0-9a-f]{64}", identity["sha256"]) is not None,
        "tegrastats identity is not trusted absolute /usr/bin/tegrastats",
    )
    return identity


def copy_stable_file(
    source: Path,
    destination: Path,
    *,
    executable: bool = False,
) -> dict[str, Any]:
    resolved = source.resolve(strict=True)
    before = resolved.stat()
    fingerprint = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_mode,
    )
    payload = resolved.read_bytes()
    after = resolved.stat()
    require(
        fingerprint
        == (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_mode,
        )
        and sha256_bytes(payload) == sha256(resolved),
        f"artifact changed while being sealed: {source}",
    )
    atomic_write_bytes_new(destination, payload, executable=executable)
    return {
        "source_path": str(resolved),
        "path": destination.as_posix(),
        "sha256": sha256_bytes(payload),
        "bytes": len(payload),
        "source_device": before.st_dev,
        "source_inode": before.st_ino,
        "source_mtime_ns": before.st_mtime_ns,
        "executable": executable,
    }


def _relative_artifact(
    record: dict[str, Any], output_dir: Path
) -> dict[str, Any]:
    result = dict(record)
    result["path"] = (
        Path(str(record["path"])).relative_to(output_dir).as_posix()
    )
    return result


def capture_runtime_dependencies(
    binary: Path, output_dir: Path
) -> dict[str, Any]:
    dependency_dir = output_dir / "artifacts" / "dependencies"
    dependency_dir.mkdir(parents=True, exist_ok=True)
    ldd = Path("/usr/bin/ldd")
    ldd_identity = file_identity(ldd)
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
    output = completed.stdout + completed.stderr
    atomic_write_bytes_new(dependency_dir / "ldd.txt", output)
    require(completed.returncode == 0, "ldd dependency scan failed")
    text = output.decode("utf-8", errors="strict")
    require("not found" not in text, "runtime dependency is unresolved")
    paths: set[Path] = set()
    for line in text.splitlines():
        match = re.search(r"=>\s+(/[^\s]+)\s+\(", line)
        if match is None:
            match = re.match(r"\s*(/[^\s]+)\s+\(", line)
        if match is not None:
            paths.add(Path(match.group(1)))
    require(paths, "ldd returned no absolute runtime dependencies")
    libraries = [file_identity(path) for path in sorted(paths)]
    value = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": "fidelity_runtime_dependencies_v1",
        "binary_sha256": sha256(binary),
        "ldd": ldd_identity,
        "ldd_output": {
            "path": "artifacts/dependencies/ldd.txt",
            "sha256": sha256(dependency_dir / "ldd.txt"),
            "bytes": (dependency_dir / "ldd.txt").stat().st_size,
        },
        "libraries": libraries,
    }
    path = dependency_dir / "runtime-dependencies.json"
    atomic_write_bytes_new(path, canonical_bytes(value) + b"\n")
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "libraries": len(libraries),
    }


def seal_campaign_artifacts(
    *,
    output_dir: Path,
    config_path: Path,
    platform: Path,
    binary: Path,
) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}
    artifacts["config"] = _relative_artifact(
        copy_stable_file(
            config_path, output_dir / "artifacts/config/campaign.json"
        ),
        output_dir,
    )
    artifacts["platform"] = _relative_artifact(
        copy_stable_file(
            platform, output_dir / "artifacts/config/platform.json"
        ),
        output_dir,
    )
    artifacts["binary"] = _relative_artifact(
        copy_stable_file(
            binary,
            output_dir / "artifacts/bin/sparseq-run",
            executable=True,
        ),
        output_dir,
    )
    sources: list[dict[str, Any]] = []
    for relative in ARTIFACT_SOURCE_FILES:
        source = REPOSITORY_ROOT / relative
        sources.append(
            _relative_artifact(
                copy_stable_file(
                    source,
                    output_dir / "artifacts" / relative,
                    executable=relative.endswith(".py"),
                ),
                output_dir,
            )
        )
    artifacts["sources"] = sources
    artifacts["runtime_dependencies"] = capture_runtime_dependencies(
        output_dir / artifacts["binary"]["path"], output_dir
    )
    artifacts["python"] = file_identity(Path(sys.executable))
    artifacts["tegrastats"] = trusted_tegrastats_identity()
    return artifacts


def probe_binary_capabilities(
    binary: Path,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(binary), "--help"],
        check=False,
        capture_output=True,
        timeout=30,
        env={
            "LC_ALL": "C",
            "LANG": "C",
            "PATH": "/usr/bin:/bin",
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        },
    )
    payload = completed.stdout + completed.stderr
    require(completed.returncode == 0, "binary capability probe failed")
    text = payload.decode("utf-8", errors="strict")
    required = {
        str(variant["backend"]) for variant in config["variants"]
    }
    required.add(str(config["correctness_replay"]["verification_backend"]))
    missing = sorted(item for item in required if item not in text)
    require(
        not missing,
        "binary lacks required backend capabilities: "
        + ", ".join(missing),
    )
    path = output_dir / "artifacts" / "binary-capabilities.txt"
    atomic_write_bytes_new(path, payload)
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "required_backend_tokens": sorted(required),
        "status": "PASS",
    }


def verify_external_artifact_drift(
    artifacts: dict[str, Any],
    *,
    output_dir: Path,
    config_path: Path,
    platform: Path,
    binary: Path,
) -> None:
    expected = {
        "config": config_path,
        "platform": platform,
        "binary": binary,
    }
    for name, path in expected.items():
        record = artifacts.get(name)
        require(
            isinstance(record, dict)
            and record.get("source_path") == str(path.resolve())
            and record.get("sha256") == sha256(path.resolve()),
            f"resume {name} source drift detected",
        )
    sources = artifacts.get("sources")
    require(
        isinstance(sources, list)
        and len(sources) == len(ARTIFACT_SOURCE_FILES),
        "resume runner source artifact set differs",
    )
    by_source = {
        str(item.get("source_path")): item
        for item in sources
        if isinstance(item, dict)
    }
    for relative in ARTIFACT_SOURCE_FILES:
        path = (REPOSITORY_ROOT / relative).resolve()
        record = by_source.get(str(path))
        require(
            isinstance(record, dict)
            and record.get("sha256") == sha256(path),
            f"resume source drift detected: {relative}",
        )
    require(
        artifacts.get("tegrastats") == trusted_tegrastats_identity(),
        "resume tegrastats identity drift detected",
    )
    dependency = artifacts.get("runtime_dependencies")
    require(
        isinstance(dependency, dict),
        "resume dependency identity is missing",
    )
    dependency_path = output_dir / Path(str(dependency.get("path")))
    require(
        dependency_path.is_file()
        and dependency.get("sha256") == sha256(dependency_path),
        "resume dependency manifest changed",
    )
    dependency_value = read_json(dependency_path)
    require(
        isinstance(dependency_value, dict),
        "resume dependency manifest is invalid",
    )
    libraries = dependency_value.get("libraries")
    require(
        isinstance(libraries, list),
        "resume dependency library set is missing",
    )
    for item in libraries:
        require(
            isinstance(item, dict)
            and item == file_identity(Path(str(item.get("requested_path")))),
            "resume runtime dependency drift detected",
        )


def capture_environment() -> dict[str, Any]:
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": "sparseq_fidelity_environment_v4",
        "captured_at_utc": utc_now(),
        "captured_at_monotonic_ns": time.monotonic_ns(),
        "monotonic_clock": "CLOCK_MONOTONIC",
        "hostname": socket.gethostname(),
        "machine": host_platform.machine(),
        "kernel_release": host_platform.release(),
        "python_version": host_platform.python_version(),
        "boot_id_sha256": boot_id_sha256(),
        "source": source_identity(),
        "ambient_environment_policy": (
            "No credential or ambient lock assertion is trusted or serialized."
        ),
    }


def derive_source_cleanliness(
    source: dict[str, Any],
) -> dict[str, Any]:
    reasons: list[str] = []
    if source.get("git_repository") is not True:
        reasons.append("source_git_repository_unavailable")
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
        "git_sha": source.get("git_sha"),
        "git_dirty": source.get("git_dirty"),
        "source_identity_sha256": value_digest(source),
    }


def seal_clock_preflight(
    source: Path, output_dir: Path
) -> dict[str, Any]:
    require(source.is_file(), "clock preflight input is missing")
    record = copy_stable_file(
        source,
        output_dir / "thermal" / "clock-preflight-envelope.json",
    )
    return {
        "source_path": record["source_path"],
        "path": (
            Path(record["path"]).relative_to(output_dir).as_posix()
        ),
        "sha256": record["sha256"],
        "bytes": record["bytes"],
    }


def validate_sealed_clock_preflight(
    sealed: dict[str, Any],
    *,
    output_dir: Path,
    profile: dict[str, Any],
    first_sample_monotonic_ns: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    reasons: list[str] = []
    records: list[dict[str, Any]] = []
    accepted_type: str | None = None
    try:
        relative = Path(str(sealed.get("path")))
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "preflight sealed path is unsafe",
        )
        path = output_dir / relative
        require(
            path.is_file()
            and not path.is_symlink()
            and sealed.get("sha256") == sha256(path)
            and sealed.get("bytes") == path.stat().st_size,
            "preflight sealed bytes differ",
        )
        envelope = read_json(path)
        require(isinstance(envelope, dict), "preflight envelope is invalid")
        accepted_type = envelope.get("record_type")
        require(
            accepted_type
            in {
                "jetson_readonly_clock_preflight",
                "jetson_root_clock_preflight",
            },
            "preflight record type is not supported",
        )
        require(
            envelope.get("schema_version") == 1
            and envelope.get("status") == "PASS"
            and envelope.get("validation_reasons") == [],
            "preflight envelope is not PASS",
        )
        profile_digest = envelope.get("platform_profile_sha256")
        if accepted_type == "jetson_readonly_clock_preflight":
            require(
                profile_digest == value_digest(profile),
                "read-only preflight platform digest differs",
            )
            source_hashes = {
                relative: sha256(
                    output_dir / "artifacts" / relative
                )
                for relative in ARTIFACT_SOURCE_FILES
            }
            evidence_modules = envelope.get(
                "evidence_module_sha256"
            )
            python_runtime = envelope.get("python_runtime")
            require(
                envelope.get("capture_script_sha256")
                == source_hashes[
                    "scripts/capture_jetson_readonly_preflight.py"
                ]
                and isinstance(evidence_modules, dict)
                and evidence_modules.get("jetson_telemetry")
                == source_hashes["scripts/jetson_telemetry.py"]
                and evidence_modules.get(
                    "capture_jetson_preflight"
                )
                == source_hashes[
                    "scripts/capture_jetson_preflight.py"
                ]
                and isinstance(python_runtime, dict)
                and python_runtime.get("executable_sha256")
                == file_identity(Path(sys.executable))["sha256"],
                "read-only preflight toolchain identity differs",
            )
        elif profile_digest is not None:
            require(
                profile_digest == value_digest(profile),
                "root preflight platform digest differs",
            )
        require(
            envelope.get("boot_id_sha256") == boot_id_sha256(),
            "preflight boot identity differs",
        )
        raw_records = envelope.get("records")
        require(
            isinstance(raw_records, list)
            and raw_records
            and all(isinstance(item, dict) for item in raw_records),
            "preflight records are absent",
        )
        records = list(raw_records)
        reasons.extend(
            validate_clock_preflight(
                records,
                contract=profile.get("evidence_clock_contract"),
                first_sample_monotonic_ns=first_sample_monotonic_ns,
            )
        )
    except (OSError, TypeError, ValueError) as error:
        reasons.append(str(error))
    reasons = list(dict.fromkeys(reasons))
    return (
        {
            "status": "PASS" if not reasons else "FAIL",
            "accepted_record_type": accepted_type,
            "validation_reasons": reasons,
            "records_sha256": value_digest(records),
            "sealed_sha256": sealed.get("sha256"),
        },
        records,
    )


def integer(
    value: Any,
    label: str,
    *,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
        and (maximum is None or value <= maximum),
        f"{label} is invalid",
    )
    return int(value)


def finite_number(
    value: Any, label: str, *, minimum: float | None = 0.0
) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and (minimum is None or float(value) >= minimum),
        f"{label} is invalid",
    )
    return float(value)


def _unique_nonnegative_integers(value: Any, label: str) -> list[int]:
    require(
        isinstance(value, list)
        and value
        and all(
            isinstance(item, int)
            and not isinstance(item, bool)
            and item >= 0
            for item in value
        )
        and len(set(value)) == len(value),
        f"{label} must be unique non-negative integers",
    )
    return [int(item) for item in value]


def load_config(path: Path) -> dict[str, Any]:
    config = read_json(path)
    require(isinstance(config, dict), "frontier config must be an object")
    require(
        config.get("schema_version") == CONFIG_SCHEMA_VERSION,
        "unsupported frontier schema",
    )
    require(
        config.get("experiment") == "jetson-fidelity-frontier",
        "wrong frontier experiment",
    )
    require(
        config.get("precision") == "fp64",
        "approximate frontier must use fp64",
    )
    require(
        config.get("numerical_contract") in {"strict", "accumulated-v1"},
        "invalid numerical contract",
    )
    require(
        config.get("accuracy_receipt_schema_version")
        == ACCURACY_RECEIPT_SCHEMA_VERSION
        and config.get("accuracy_composition_rule")
        == ACCURACY_COMPOSITION_RULE
        and config.get("accuracy_contract_rounding_policy")
        == ACCURACY_ROUNDING_POLICY,
        "frontier requires the trace-v2 rational accuracy contract",
    )
    block_bits = integer(
        config.get("block_bits"), "block_bits", maximum=62
    )
    require(config.get("wire_layout") == "identity", "wire layout differs")
    require(config.get("gate_schedule") == "identity", "gate schedule differs")
    require(
        config.get("approximation_policy") == "retained-mass",
        "frontier policy must be retained-mass",
    )
    config.setdefault(
        "budgeted_projection_mode", "legacy_fixed_retain"
    )
    config.setdefault("minimum_avoided_block_gate_uses", 0)
    config.setdefault(
        "repetition_scope", "distributed_across_thermal_blocks"
    )
    config.setdefault("workload_suite", "broad_frontier")
    require(
        config["repetition_scope"]
        in {
            "distributed_across_thermal_blocks",
            "per_seed_thermal_block",
        },
        "repetition_scope is invalid",
    )
    require(
        config["workload_suite"]
        in {
            "broad_frontier",
            "c9_q22_heavy_tail",
            "c9_natural_frontier",
        },
        "workload_suite is invalid",
    )
    validate_projection_controller(config)
    retained = finite_number(
        config.get("minimum_retained_mass"),
        "minimum_retained_mass",
    )
    require(retained <= 1.0, "minimum_retained_mass exceeds one")
    integer(
        config.get("approximation_interval"),
        "approximation_interval",
        minimum=1,
    )
    seeds = _unique_nonnegative_integers(
        config.get("instance_seeds"), "instance_seeds"
    )
    blocks = _unique_nonnegative_integers(
        config.get("thermal_blocks"), "thermal_blocks"
    )
    require(
        len(seeds) >= 5 and len(blocks) >= 5,
        "production config needs at least five seeds and thermal blocks",
    )
    integer(
        config.get("warmup_iterations"),
        "warmup_iterations",
        minimum=10,
    )
    integer(
        config.get("measured_repetitions"),
        "measured_repetitions",
        minimum=100,
    )
    smoke = config.get("smoke")
    require(isinstance(smoke, dict), "smoke config is missing")
    _unique_nonnegative_integers(smoke.get("instance_seeds"), "smoke seeds")
    _unique_nonnegative_integers(
        smoke.get("thermal_blocks"), "smoke thermal blocks"
    )
    integer(smoke.get("warmup_iterations"), "smoke warmups")
    integer(
        smoke.get("measured_repetitions"),
        "smoke repetitions",
        minimum=1,
    )
    workload_overrides = smoke.get("workload_overrides", {})
    require(
        isinstance(workload_overrides, dict),
        "smoke workload_overrides must be an object",
    )
    for workload_id, override in workload_overrides.items():
        require(
            isinstance(workload_id, str)
            and isinstance(override, dict)
            and set(override)
            <= {"qubits", "depth", "active_qubits", "epochs"},
            "smoke workload override is invalid",
        )
        for key, value in override.items():
            integer(
                value,
                f"smoke workload override {workload_id}/{key}",
                minimum=1 if key == "qubits" else 0,
                maximum=62 if key == "qubits" else None,
            )
    thermal = config.get("thermal")
    require(isinstance(thermal, dict), "thermal config is missing")
    integer(
        thermal.get("tegrastats_interval_ms"),
        "tegrastats_interval_ms",
        minimum=100,
        maximum=200,
    )
    for key in ("pre_block_settle_samples", "post_block_settle_samples"):
        integer(thermal.get(key), key, minimum=1, maximum=20)
    replay = config.get("correctness_replay")
    require(
        isinstance(replay, dict)
        and replay.get("verification_backend") == "cpu_reference"
        and replay.get("verification_mode")
        == CORRECTNESS_VERIFICATION_MODE
        and replay.get("verify_each_gate") is True
        and replay.get("verify_final_state") is True
        and replay.get("maximum_qubits") == CORRECTNESS_MAX_QUBITS
        and replay.get("final_state_evidence") is True
        and replay.get("frequency")
        == "once_per_workload_seed_variant_after_all_timed_tasks",
        "correctness replay contract differs",
    )
    bootstrap = config.get("bootstrap")
    require(isinstance(bootstrap, dict), "bootstrap config is missing")
    confidence = finite_number(
        bootstrap.get("confidence_level"), "bootstrap confidence"
    )
    require(0.0 < confidence < 1.0, "bootstrap confidence is invalid")
    integer(bootstrap.get("resamples"), "bootstrap resamples", minimum=1000)
    require(
        bootstrap.get("unit") == "crossed_instance_seed_and_thermal_block",
        "bootstrap unit differs",
    )

    workloads = config.get("workloads")
    require(isinstance(workloads, list) and workloads, "workloads are empty")
    workload_ids: set[str] = set()
    origins: set[str] = set()
    regimes: set[str] = set()
    for workload in workloads:
        require(isinstance(workload, dict), "workload must be an object")
        identifier = workload.get("id")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in workload_ids,
            "workload identifiers must be unique",
        )
        workload_ids.add(identifier)
        require(
            isinstance(workload.get("builtin"), str)
            and workload["builtin"],
            f"{identifier}: builtin is invalid",
        )
        origin = workload.get("workload_origin")
        regime = workload.get("sparsity_regime")
        seed_policy = workload.get("seed_policy")
        require(
            isinstance(origin, str)
            and origin
            and isinstance(regime, str)
            and regime,
            f"{identifier}: workload classification is missing",
        )
        require(
            seed_policy in {"instance", "fixed_zero"},
            f"{identifier}: seed policy is invalid",
        )
        origins.add(origin)
        regimes.add(regime)
        qubits = integer(
            workload.get("qubits"), f"{identifier}: qubits", minimum=1, maximum=62
        )
        require(
            qubits <= CORRECTNESS_MAX_QUBITS,
            f"{identifier}: per-gate CPU replay is limited to "
            f"{CORRECTNESS_MAX_QUBITS} qubits",
        )
        require(block_bits <= qubits, f"{identifier}: block_bits exceeds qubits")
        for key in ("depth", "active_qubits", "epochs"):
            integer(workload.get(key), f"{identifier}: {key}")
    if config["workload_suite"] == "broad_frontier":
        require(
            "heavy_tail_monomial" in workload_ids
            and any(origin.startswith("natural_") for origin in origins)
            and any("favorable" in regime for regime in regimes)
            and any("adverse" in regime for regime in regimes),
            "workloads omit heavy-tail, natural, favorable, or adverse coverage",
        )
    elif config["workload_suite"] == "c9_q22_heavy_tail":
        require(
            workload_ids == {"heavy_tail_monomial"}
            and config["repetition_scope"] == "per_seed_thermal_block",
            "C9 workload suite must contain only the crossed heavy tail case",
        )
        heavy = workloads[0]
        require(
            heavy.get("builtin") == "heavy-tail-monomial"
            and heavy.get("workload_origin") == "synthetic"
            and heavy.get("qubits") == 22
            and heavy.get("depth") == 192
            and heavy.get("active_qubits") == 14,
            "C9 heavy-tail production geometry differs",
        )
    else:
        require(
            workload_ids == {"fixed_hamming", "qaoa_ring", "qft"}
            and config["repetition_scope"] == "per_seed_thermal_block",
            "C9 natural suite or crossed repetition scope differs",
        )
        expected_natural = {
            "fixed_hamming": {
                "builtin": "fixed-hamming",
                "workload_origin": "natural_quantum_kernel",
                "sparsity_regime": "favorable_structured",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 128,
                "active_qubits": 0,
                "epochs": 0,
            },
            "qaoa_ring": {
                "builtin": "qaoa-ring",
                "workload_origin": "natural_quantum_algorithm",
                "sparsity_regime": "transitional_mixed_to_dense",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 2,
                "active_qubits": 0,
                "epochs": 0,
            },
            "qft": {
                "builtin": "qft-seeded",
                "workload_origin": "natural_quantum_algorithm",
                "sparsity_regime": "adverse_dense",
                "seed_policy": "instance",
                "qubits": 18,
                "depth": 0,
                "active_qubits": 0,
                "epochs": 0,
            },
        }
        natural_by_id = {
            str(workload["id"]): workload for workload in workloads
        }
        for identifier, expected in expected_natural.items():
            require(
                all(
                    natural_by_id[identifier].get(key) == value
                    for key, value in expected.items()
                ),
                f"{identifier}: C9 natural workload geometry differs",
            )

    variants = config.get("variants")
    require(isinstance(variants, list), "variants must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for variant in variants:
        require(isinstance(variant, dict), "variant must be an object")
        identifier = variant.get("id")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in by_id,
            "variant identifiers must be unique",
        )
        by_id[identifier] = variant
    require(
        set(by_id) == set(VARIANT_CONTRACT),
        "frontier variants differ from the six mandatory schemes",
    )
    for identifier, expected in VARIANT_CONTRACT.items():
        backend, contract, target = expected
        variant = by_id[identifier]
        require(
            variant.get("backend") == backend
            and variant.get("accuracy_contract") == contract
            and isinstance(
                variant.get("target_squared_fidelity"), (int, float)
            )
            and not isinstance(
                variant.get("target_squared_fidelity"), bool
            )
            and math.isclose(
                float(variant["target_squared_fidelity"]),
                target,
                rel_tol=0.0,
                abs_tol=1.0e-15,
            ),
            f"{identifier}: backend/contract/target differs",
        )
        if backend == BUDGETED_SPARSE_BACKEND:
            require(
                variant.get("approximation_publication")
                == APPROXIMATION_PUBLICATION_COMMIT,
                f"{identifier}: approximation publication must be "
                "explicitly locked to commit",
            )
            require(
                variant.get(BUDGETED_SIGNED_MONOMIAL_FLAG[0]) is True,
                f"{identifier}: signed-monomial fast path must be "
                "explicitly locked true",
            )
            require(
                variant.get(BUDGETED_SUPPORT_ONLY_FLAG[0]) is True,
                f"{identifier}: support-only fast path must be "
                "explicitly locked true",
            )
        else:
            require(
                "approximation_publication" not in variant,
                f"{identifier}: nonbudgeted variant cannot set "
                "approximation publication",
            )
    exact_variant = by_id["exact_sparse"]
    for key, _record_key, _enabled, _disabled in EXACT_EXECUTION_FLAGS:
        require(
            isinstance(exact_variant.get(key), bool),
            f"exact_sparse: {key} must be explicit",
        )
    require(
        all(
            bool(exact_variant[key])
            for key, _record_key, _enabled, _disabled
            in EXACT_EXECUTION_FLAGS
            if key != "external_diagonal_support_fast_path"
        )
        and exact_variant["external_diagonal_support_fast_path"] is False,
        "exact_sparse must use the planner-on lane with the diagonal "
        "fast path explicitly disabled for tier fairness",
    )
    policy = config.get("evidence_policy")
    require(isinstance(policy, dict), "evidence policy is missing")
    for key in (
        "same_circuit_digest_seed_and_block_geometry_across_variants",
        "timed_runs_disable_state_export_and_correctness",
        "correctness_replay_is_timer_external",
        "correctness_replay_verifies_every_gate_against_cpu_dense",
        "correctness_replay_reports_final_distribution_and_observables",
        "preserve_all_negative_and_dominated_results",
    ):
        require(policy.get(key) is True, f"{key} must be true")
    require(
        policy.get("require_structural_false_zero_events") == 0,
        "false-zero contract differs",
    )
    hardened = config.get("hardened_evidence")
    if config["workload_suite"] in HARDENED_WORKLOAD_SUITES:
        require(
            hardened
            == {
                "contract": HARDENED_EVIDENCE_CONTRACT,
                "collector_executable": str(TRUSTED_TEGRSTATS),
                "telemetry_interval_ms": TELEMETRY_INTERVAL_MS,
                "sysfs_root": "/sys",
                "covered_roles": [
                    TIMED_ROLE,
                    CORRECTNESS_ROLE,
                ],
                "require_pass_preflight_before_launch": True,
                "require_hardware_qualification_pass": True,
                "paper_promotion_requires_clean_source": True,
                "preserve_failed_cells": True,
                "resume_rejects_all_identity_drift": True,
            },
            "C9 hardened evidence contract differs",
        )
        require(
            thermal.get("tegrastats_interval_ms")
            == TELEMETRY_INTERVAL_MS,
            "C9 telemetry interval must be exactly 200 ms",
        )
        require(
            config["budgeted_projection_mode"] == "mass_epoch_scoped"
            and config["minimum_avoided_block_gate_uses"] == 256,
            "C9 mass-epoch ROI policy must be exactly 256",
        )
        require(
            replay.get("verification_backend") == "cpu_reference"
            and replay.get("verification_mode")
            == CORRECTNESS_VERIFICATION_MODE,
            "C9 correctness must use per-gate CPU dense replay",
        )
    return config


def effective_axes(
    config: dict[str, Any], *, production: bool
) -> dict[str, Any]:
    source = config if production else config["smoke"]
    return {
        "instance_seeds": [int(value) for value in source["instance_seeds"]],
        "thermal_blocks": [
            int(value) for value in source["thermal_blocks"]
        ],
        "warmup_iterations": int(source["warmup_iterations"]),
        "measured_repetitions": int(source["measured_repetitions"]),
        "budgeted_projection_mode": str(
            config["budgeted_projection_mode"]
        ),
        "minimum_avoided_block_gate_uses": int(
            config["minimum_avoided_block_gate_uses"]
        ),
        "minimum_retained_mass": float(
            config["minimum_retained_mass"]
        ),
        "approximation_interval": int(
            config["approximation_interval"]
        ),
        "budgeted_approximation_publication": {
            str(variant["id"]): str(
                variant["approximation_publication"]
            )
            for variant in config["variants"]
            if variant["backend"] == BUDGETED_SPARSE_BACKEND
        },
        "primary_charged_time_field": PRIMARY_CHARGED_TIME_FIELD,
        "repetition_scope": str(config["repetition_scope"]),
    }


def effective_workloads(
    config: dict[str, Any], *, production: bool
) -> list[dict[str, Any]]:
    workloads = [dict(value) for value in config["workloads"]]
    if production:
        return workloads
    overrides = config["smoke"].get("workload_overrides", {})
    by_id = {str(value["id"]): value for value in workloads}
    require(
        set(overrides).issubset(by_id),
        "smoke workload override names an unknown workload",
    )
    for identifier, values in overrides.items():
        by_id[identifier].update(values)
        require(
            int(by_id[identifier]["qubits"]) >= int(config["block_bits"]),
            f"smoke workload {identifier}: block_bits exceeds qubits",
        )
        require(
            int(by_id[identifier]["active_qubits"])
            <= int(by_id[identifier]["qubits"]),
            f"smoke workload {identifier}: active_qubits exceeds qubits",
        )
        require(
            int(by_id[identifier]["qubits"])
            <= CORRECTNESS_MAX_QUBITS,
            f"smoke workload {identifier}: per-gate CPU replay exceeds "
            f"{CORRECTNESS_MAX_QUBITS} qubits",
        )
    return workloads


def effective_seed(workload_id: str, instance_seed: int) -> int:
    digest = hashlib.sha256(
        canonical_bytes(
            {
                "schema": "sparseq-fidelity-circuit-seed-v1",
                "workload": workload_id,
                "instance_seed": instance_seed,
            }
        )
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def short_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()[:24]


def campaign_policy_digest(
    config: dict[str, Any], *, production: bool
) -> str:
    """Bind the effective config, axis mode, and policy history."""

    envelope = {
        "history": CAMPAIGN_POLICY_HISTORY,
        "production": production,
        "config": config,
    }
    return "sha256:" + hashlib.sha256(canonical_bytes(envelope)).hexdigest()


def build_schedule(
    config: dict[str, Any], *, production: bool = False
) -> list[dict[str, Any]]:
    """Return a sealed pair-contiguous schedule randomized per thermal block."""

    axes = effective_axes(config, production=production)
    thermal_blocks = axes["thermal_blocks"]
    schedule: list[dict[str, Any]] = []
    global_order = 0
    phases = (
        ("warmup", int(axes["warmup_iterations"]), 0xA17E),
        ("measured", int(axes["measured_repetitions"]), 0x5EA1),
    )
    for phase, repetitions, phase_salt in phases:
        by_block: dict[int, list[list[dict[str, Any]]]] = {
            block: [] for block in thermal_blocks
        }
        for repetition in range(repetitions):
            selected_blocks = (
                thermal_blocks
                if axes["repetition_scope"] == "per_seed_thermal_block"
                else [
                    thermal_blocks[repetition % len(thermal_blocks)]
                ]
            )
            for thermal_block in selected_blocks:
                for instance_seed in axes["instance_seeds"]:
                    for workload in config["workloads"]:
                        pair_context = {
                            "phase": phase,
                            "repetition": repetition,
                            "thermal_block": thermal_block,
                            "workload": workload["id"],
                            "instance_seed": instance_seed,
                            "block_bits": config["block_bits"],
                        }
                        pair_id = short_digest(pair_context)
                        variants = list(config["variants"])
                        random.Random(
                            int(config["campaign_seed"])
                            ^ int(pair_id[:16], 16)
                        ).shuffle(variants)
                        pair_tasks: list[dict[str, Any]] = []
                        for variant in variants:
                            identity = {
                                **pair_context,
                                "variant": variant["id"],
                            }
                            pair_tasks.append(
                                {
                                    **identity,
                                    "pair_id": pair_id,
                                    "semantic_cell_id": short_digest(
                                        {
                                            "workload": workload["id"],
                                            "instance_seed": instance_seed,
                                        }
                                    ),
                                    "accuracy_cell_id": short_digest(
                                        {
                                            "workload": workload["id"],
                                            "instance_seed": instance_seed,
                                            "variant": variant["id"],
                                            "block_bits": config["block_bits"],
                                        }
                                    ),
                                    "effective_seed": effective_seed(
                                        str(workload["id"]),
                                        int(instance_seed),
                                    ),
                                    "task_id": short_digest(identity),
                                }
                            )
                        by_block[thermal_block].append(pair_tasks)
        for block_index, thermal_block in enumerate(thermal_blocks):
            pairs = by_block[thermal_block]
            random.Random(
                int(config["campaign_seed"])
                ^ phase_salt
                ^ (thermal_block << 19)
                ^ (block_index << 11)
            ).shuffle(pairs)
            block_order = 0
            for pair_tasks in pairs:
                for within_pair_order, task in enumerate(pair_tasks):
                    schedule.append(
                        {
                            **task,
                            "within_pair_randomized_order": within_pair_order,
                            "thermal_block_phase_randomized_order": block_order,
                            "global_randomized_order": global_order,
                        }
                    )
                    block_order += 1
                    global_order += 1
    require(
        len({task["task_id"] for task in schedule}) == len(schedule),
        "timed schedule task identifiers collide",
    )
    return schedule


def build_correctness_schedule(
    config: dict[str, Any], *, production: bool = False
) -> list[dict[str, Any]]:
    axes = effective_axes(config, production=production)
    tasks: list[dict[str, Any]] = []
    for instance_seed in axes["instance_seeds"]:
        for workload in config["workloads"]:
            for variant in config["variants"]:
                accuracy_identity = {
                    "workload": workload["id"],
                    "instance_seed": instance_seed,
                    "variant": variant["id"],
                    "block_bits": config["block_bits"],
                }
                identity = {
                    **accuracy_identity,
                    "verification_mode": config[
                        "correctness_replay"
                    ]["verification_mode"],
                }
                tasks.append(
                    {
                        **identity,
                        "accuracy_cell_id": short_digest(
                            accuracy_identity
                        ),
                        "effective_seed": effective_seed(
                            str(workload["id"]), int(instance_seed)
                        ),
                        "replay_id": short_digest(
                            {"role": CORRECTNESS_ROLE, **identity}
                        ),
                    }
                )
    random.Random(int(config["campaign_seed"]) ^ 0xC011EC7).shuffle(tasks)
    for order, task in enumerate(tasks):
        task["correctness_randomized_order"] = order
    require(
        len({task["replay_id"] for task in tasks}) == len(tasks),
        "correctness replay identifiers collide",
    )
    return tasks


def platform_path(config: dict[str, Any]) -> Path:
    path = Path(str(config["platform_profile"]))
    return (path if path.is_absolute() else REPOSITORY_ROOT / path).resolve()


def command_for(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
    output: Path,
) -> list[str]:
    require(role in ROLES, "invalid invocation role")
    command = [
        str(runner),
        "--builtin",
        str(workload["builtin"]),
        "--qubits",
        str(workload["qubits"]),
        "--depth",
        str(workload["depth"]),
        "--active-qubits",
        str(workload["active_qubits"]),
        "--epochs",
        str(workload["epochs"]),
        "--seed",
        str(task["effective_seed"]),
        "--backend",
        str(variant["backend"]),
        "--precision",
        str(config["precision"]),
        "--block-bits",
        str(config["block_bits"]),
        "--wire-layout",
        str(config["wire_layout"]),
        "--gate-schedule",
        str(config["gate_schedule"]),
        "--platform",
        str(platform),
        "--numerical-contract",
        str(config["numerical_contract"]),
    ]
    if variant["backend"] == BUDGETED_SPARSE_BACKEND:
        signed_monomial_enabled = variant.get(
            BUDGETED_SIGNED_MONOMIAL_FLAG[0]
        )
        require(
            isinstance(signed_monomial_enabled, bool),
            f"{variant['id']}: signed-monomial fast path is not boolean",
        )
        command.extend(
            [
                "--accuracy-contract",
                str(variant["accuracy_contract"]),
                "--approximation-policy",
                str(config["approximation_policy"]),
                "--minimum-retained-mass",
                str(config["minimum_retained_mass"]),
                "--approximation-interval",
                str(config["approximation_interval"]),
                "--approximation-publication",
                str(variant["approximation_publication"]),
                "--budgeted-projection-mode",
                str(config["budgeted_projection_mode"]),
                (
                    BUDGETED_SIGNED_MONOMIAL_FLAG[1]
                    if signed_monomial_enabled
                    else BUDGETED_SIGNED_MONOMIAL_FLAG[2]
                ),
            ]
        )
        if config["budgeted_projection_mode"] == "mass_epoch_scoped":
            command.extend(
                [
                    "--minimum-avoided-block-gate-uses",
                    str(config["minimum_avoided_block_gate_uses"]),
                ]
            )
        support_only_enabled = variant.get(
            BUDGETED_SUPPORT_ONLY_FLAG[0]
        )
        require(
            isinstance(support_only_enabled, bool),
            f"{variant['id']}: support-only fast path is not boolean",
        )
        command.append(
            BUDGETED_SUPPORT_ONLY_FLAG[1]
            if support_only_enabled
            else BUDGETED_SUPPORT_ONLY_FLAG[2]
        )
    for key, _record_key, enabled, disabled in EXACT_EXECUTION_FLAGS:
        if key in variant:
            require(
                isinstance(variant[key], bool),
                f"{variant['id']}: {key} is not boolean",
            )
            command.append(enabled if variant[key] else disabled)
    if role == TIMED_ROLE:
        command.extend(
            [
                "--no-verify-each-gate",
                "--no-verify-final-state",
                "--no-final-state-evidence",
                "--no-trace-orbit-activity",
                "--no-trace-nonzero-amplitudes",
            ]
        )
    else:
        command.extend(
            [
                "--verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                str(config["correctness_replay"]["verification_backend"]),
                "--final-state-evidence",
                "--trace-orbit-activity",
                "--trace-nonzero-amplitudes",
            ]
        )
    command.extend(["--output", str(output)])
    return command


def _validate_trace(
    record: dict[str, Any], *, logical_blocks: int, context: str
) -> dict[str, Any]:
    traces = record.get("gate_traces")
    gates = integer(record.get("gates_applied"), f"{context}: gates")
    require(
        isinstance(traces, list) and len(traces) == gates and traces,
        f"{context}: gate traces are incomplete",
    )
    false_zeros = integer(
        record.get("structural_false_zero_events"),
        f"{context}: structural false zeros",
    )
    require(false_zeros == 0, f"{context}: structural false zero observed")
    trace_false_zeros = 0
    trace_inverse_radix_builds = 0
    trace_inverse_sorted_builds = 0
    trace_external_direct_commits = 0
    trace_external_diagonal_commits = 0
    peak_density = 0.0
    for index, trace in enumerate(traces):
        require(isinstance(trace, dict), f"{context}: trace is invalid")
        require(
            trace.get("gate_index") == index,
            f"{context}: trace index differs",
        )
        active = integer(
            trace.get("active_blocks"), f"{context}: active blocks"
        )
        integer(
            trace.get("allocated_bytes"), f"{context}: allocated bytes"
        )
        require(active <= logical_blocks, f"{context}: active blocks overflow")
        peak_density = max(peak_density, active / logical_blocks)
        trace_false_zeros += integer(
            trace.get("structural_false_zero_events"),
            f"{context}: trace false zeros",
        )
        trace_inverse_radix_builds += integer(
            trace.get("sparse_inverse_radix_sort_builds"),
            f"{context}: trace inverse radix builds",
        )
        trace_inverse_sorted_builds += integer(
            trace.get("sparse_inverse_sorted_validation_builds"),
            f"{context}: trace inverse sorted builds",
        )
        gate_external_direct_commits = integer(
            trace.get("external_all_active_direct_commits"),
            f"{context}: trace external direct commits",
            maximum=1,
        )
        gate_external_diagonal_commits = integer(
            trace.get("external_diagonal_support_fast_path_commits"),
            f"{context}: trace external diagonal commits",
            maximum=1,
        )
        require(
            gate_external_direct_commits
            + gate_external_diagonal_commits
            <= 1,
            f"{context}: mutually exclusive external fast paths overlap",
        )
        trace_external_direct_commits += gate_external_direct_commits
        trace_external_diagonal_commits += gate_external_diagonal_commits
    root_inverse_radix_builds = integer(
        record.get("sparse_inverse_radix_sort_builds"),
        f"{context}: inverse radix builds",
    )
    root_inverse_sorted_builds = integer(
        record.get("sparse_inverse_sorted_validation_builds"),
        f"{context}: inverse sorted builds",
    )
    root_external_direct_commits = integer(
        record.get("external_all_active_direct_commits"),
        f"{context}: external direct commits",
    )
    root_external_diagonal_commits = integer(
        record.get("external_diagonal_support_fast_path_commits"),
        f"{context}: external diagonal commits",
    )
    finalization_actions = integer(
        record.get("finalization_actions"),
        f"{context}: finalization actions",
    )
    finalization_inverse_builds = (
        root_inverse_radix_builds
        - trace_inverse_radix_builds
        + root_inverse_sorted_builds
        - trace_inverse_sorted_builds
    )
    require(
        trace_false_zeros == false_zeros == 0
        and trace_inverse_radix_builds <= root_inverse_radix_builds
        and trace_inverse_sorted_builds <= root_inverse_sorted_builds
        and 0 <= finalization_inverse_builds <= finalization_actions
        and trace_external_direct_commits == root_external_direct_commits
        and root_external_direct_commits <= gates
        and trace_external_diagonal_commits
        == root_external_diagonal_commits
        and root_external_diagonal_commits <= gates
        and root_external_direct_commits
        + root_external_diagonal_commits
        <= gates
        and (
            record.get("external_diagonal_support_fast_path") is True
            or root_external_diagonal_commits == 0
        ),
        f"{context}: trace/root exact-publication totals differ",
    )
    final_trace = traces[-1]
    final_active = int(final_trace["active_blocks"])
    return {
        "post_prune_active_blocks": final_active,
        "logical_blocks": logical_blocks,
        "post_prune_block_density": final_active / logical_blocks,
        "peak_block_density": peak_density,
        "persistent_allocated_bytes": int(final_trace["allocated_bytes"]),
        "sparse_inverse_radix_sort_builds": root_inverse_radix_builds,
        "sparse_inverse_sorted_validation_builds":
            root_inverse_sorted_builds,
        "external_all_active_direct_commits":
            root_external_direct_commits,
        "external_diagonal_support_fast_path_commits":
            root_external_diagonal_commits,
        "finalization_sparse_inverse_builds":
            finalization_inverse_builds,
    }


def _validate_accuracy_authority(
    record: dict[str, Any],
    variant: dict[str, Any],
    *,
    context: str,
) -> tuple[float, float]:
    contract_id = str(variant["accuracy_contract"])
    numerator, denominator, budget_lower = (
        ACCURACY_CONTRACT_AUTHORITY[contract_id]
    )
    target = numerator / denominator
    record_numerator = integer(
        record.get(
            "accuracy_contract_target_squared_fidelity_numerator"
        ),
        f"{context}: target squared-fidelity numerator",
        minimum=1,
    )
    record_denominator = integer(
        record.get(
            "accuracy_contract_target_squared_fidelity_denominator"
        ),
        f"{context}: target squared-fidelity denominator",
        minimum=1,
    )
    display_target = finite_number(
        record.get("accuracy_contract_target_squared_fidelity"),
        f"{context}: target squared fidelity",
    )
    record_budget = finite_number(
        record.get("accuracy_contract_trace_distance_budget"),
        f"{context}: trace-distance budget",
    )
    require(
        record.get("accuracy_contract_id") == contract_id
        and record.get("accuracy_receipt_schema_version")
        == ACCURACY_RECEIPT_SCHEMA_VERSION
        and record.get("accuracy_composition_rule")
        == ACCURACY_COMPOSITION_RULE
        and record.get("accuracy_contract_rounding_policy")
        == ACCURACY_ROUNDING_POLICY
        and (record_numerator, record_denominator)
        == (numerator, denominator)
        and display_target == target
        and record_budget == budget_lower,
        f"{context}: trace-v2 accuracy authority differs",
    )
    return target, budget_lower


def _validate_ledger(
    record: dict[str, Any],
    config: dict[str, Any],
    variant: dict[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    budgeted = variant["backend"] == BUDGETED_SPARSE_BACKEND
    if not budgeted:
        null_approximation_fields = (
            "approximation_policy_name",
            "approximation_publication_mode",
            "approximation_deletion_authority",
            "shadow_trajectory_role",
            "approximation_shadow_cumulative_debit",
            "approximation_shadow_receipt_count",
            "approximation_shadow_semantic_generation",
            "approximation_shadow_receipts",
            "approximation_semantic_generation",
            "approximation_policy_config",
            "approximation_receipts",
        )
        require(
            all(
                field in record and record[field] is None
                for field in null_approximation_fields
            ),
            f"{context}: nonbudgeted backend fabricated approximation "
            "publication evidence or omitted required null fields",
        )
        return {
            "cumulative_debit": 0.0,
            "receipt_count": 0,
            "pruning_elapsed_ns": 0.0,
            "approximately_deleted_blocks": 0,
            "exact_zero_blocks_deleted": 0,
        }
    require(
        record.get("approximation_policy_name") == "retained-mass",
        f"{context}: approximation policy differs",
    )
    expected_publication = str(variant["approximation_publication"])
    expected_deletion_authority = (
        "none_exact_contract"
        if variant["accuracy_contract"] == "exact"
        else APPROXIMATION_DELETION_AUTHORITY_COMMIT
    )
    require(
        record.get("approximation_publication_mode")
        == expected_publication
        and record.get("approximation_deletion_authority")
        == expected_deletion_authority
        and record.get("shadow_trajectory_role") is None,
        f"{context}: approximation publication/deletion authority differs",
    )
    policy_config = record.get("approximation_policy_config")
    minimum_retained_mass = finite_number(
        policy_config.get("minimum_retained_mass")
        if isinstance(policy_config, dict)
        else None,
        f"{context}: emitted minimum retained mass",
    )
    approximation_interval = integer(
        policy_config.get("approximation_interval")
        if isinstance(policy_config, dict)
        else None,
        f"{context}: emitted approximation interval",
        minimum=1,
    )
    require(
        isinstance(policy_config, dict)
        and policy_config.get("accuracy_receipt_schema_version")
        == ACCURACY_RECEIPT_SCHEMA_VERSION
        and policy_config.get("accuracy_composition_rule")
        == ACCURACY_COMPOSITION_RULE
        and policy_config.get("accuracy_contract_rounding_policy")
        == ACCURACY_ROUNDING_POLICY
        and policy_config.get(
            "accuracy_contract_target_squared_fidelity_numerator"
        )
        == ACCURACY_CONTRACT_AUTHORITY[
            str(variant["accuracy_contract"])
        ][0]
        and policy_config.get(
            "accuracy_contract_target_squared_fidelity_denominator"
        )
        == ACCURACY_CONTRACT_AUTHORITY[
            str(variant["accuracy_contract"])
        ][1]
        and minimum_retained_mass
        == finite_number(
            config["minimum_retained_mass"],
            f"{context}: configured minimum retained mass",
        )
        and approximation_interval
        == integer(
            config["approximation_interval"],
            f"{context}: configured approximation interval",
            minimum=1,
        )
        and policy_config.get("approximation_publication_mode")
        == expected_publication
        and policy_config.get("block_bits") == config["block_bits"]
        and policy_config.get("precision") == config["precision"]
        and policy_config.get("wire_layout") == config["wire_layout"]
        and policy_config.get("numerical_contract")
        == config["numerical_contract"]
        and policy_config.get(
            BUDGETED_SIGNED_MONOMIAL_FLAG[0]
        )
        is variant[BUDGETED_SIGNED_MONOMIAL_FLAG[0]]
        and policy_config.get(BUDGETED_SUPPORT_ONLY_FLAG[0])
        is variant[BUDGETED_SUPPORT_ONLY_FLAG[0]]
        and policy_config.get("budgeted_projection_mode")
        == config["budgeted_projection_mode"]
        and policy_config.get("minimum_avoided_block_gate_uses")
        == config["minimum_avoided_block_gate_uses"]
        and isinstance(policy_config.get("projection_opportunities"), list),
        f"{context}: budgeted CUDA publication/execution policy differs",
    )
    digest = record.get("approximation_policy_digest")
    require(
        isinstance(digest, str)
        and POLICY_DIGEST_RE.fullmatch(digest) is not None,
        f"{context}: approximation policy digest is invalid",
    )
    expected_algorithm = (
        "fnv1a64x4-v1"
        if variant["backend"] == BUDGETED_SPARSE_BACKEND
        else "sha256"
    )
    require(
        record.get("approximation_policy_digest_algorithm")
        == expected_algorithm
        and digest.startswith(expected_algorithm + ":"),
        f"{context}: approximation policy digest algorithm differs",
    )
    experiment_digest = record.get(
        "approximation_experiment_policy_digest"
    )
    require(
        isinstance(experiment_digest, str)
        and SHA256_RE.fullmatch(experiment_digest) is not None
        and record.get(
            "approximation_experiment_policy_digest_algorithm"
        )
        == "sha256",
        f"{context}: experiment policy digest is invalid",
    )
    scope = record.get("approximation_policy_digest_scope")
    require(
        scope == CUDA_BUDGETED_POLICY_DIGEST_SCOPE_V2,
        f"{context}: CUDA policy digest scope differs",
    )
    debit = finite_number(
        record.get("approximation_cumulative_debit"),
        f"{context}: cumulative debit",
    )
    budget = finite_number(
        record.get("accuracy_contract_trace_distance_budget"),
        f"{context}: trace-distance budget",
    )
    require(
        debit <= budget,
        f"{context}: cumulative ledger debit exceeds contract",
    )
    receipts = record.get("approximation_receipts")
    count = integer(
        record.get("approximation_receipt_count"),
        f"{context}: receipt count",
    )
    require(
        isinstance(receipts, list) and len(receipts) == count,
        f"{context}: receipt count differs",
    )
    gates_applied = integer(
        record.get("gates_applied"),
        f"{context}: gates applied",
        minimum=1,
    )
    semantic_generation = integer(
        record.get("approximation_semantic_generation"),
        f"{context}: approximation semantic generation",
    )
    require(
        semantic_generation == gates_applied,
        f"{context}: actual ledger semantic generation differs from "
        "applied gates",
    )
    previous = 0.0
    previous_gate_index = -1
    previous_operation_index = -1
    previous_semantic_generation = -1
    for index, receipt in enumerate(receipts):
        require(isinstance(receipt, dict), f"{context}: receipt is invalid")
        gate_index = integer(
            receipt.get("gate_index"),
            f"{context}: receipt gate index",
            maximum=gates_applied - 1,
        )
        operation_index = integer(
            receipt.get("operation_index"),
            f"{context}: receipt operation index",
            maximum=gates_applied - 1,
        )
        pre_semantic_generation = integer(
            receipt.get("pre_semantic_generation"),
            f"{context}: receipt pre-semantic generation",
            maximum=gates_applied - 1,
        )
        post_semantic_generation = integer(
            receipt.get("post_semantic_generation"),
            f"{context}: receipt post-semantic generation",
            minimum=1,
            maximum=gates_applied,
        )
        require(
            receipt.get("schema_version")
            == ACCURACY_RECEIPT_SCHEMA_VERSION
            and receipt.get("receipt_id") == index + 1
            and receipt.get("contract_id") == variant["accuracy_contract"]
            and receipt.get("method") == "block_retained_mass"
            and gate_index > previous_gate_index
            and operation_index > previous_operation_index
            and gate_index == pre_semantic_generation
            and pre_semantic_generation > previous_semantic_generation
            and post_semantic_generation
            == pre_semantic_generation + 1
            and receipt.get("policy_digest") == digest,
            f"{context}: trace-v2 receipt identity differs",
        )
        require(
            receipt.get("policy_digest_algorithm")
            == expected_algorithm,
            f"{context}: receipt digest algorithm differs",
        )
        before = finite_number(
            receipt.get("cumulative_debit_before"),
            f"{context}: receipt debit before",
        )
        after = finite_number(
            receipt.get("cumulative_debit_after"),
            f"{context}: receipt debit after",
        )
        candidate_lower = finite_number(
            receipt.get("candidate_pre_norm2_lower"),
            f"{context}: candidate norm lower",
        )
        removed_upper = finite_number(
            receipt.get("removed_norm2_upper"),
            f"{context}: removed norm upper",
        )
        removed_fraction_upper = finite_number(
            receipt.get("removed_mass_fraction_upper"),
            f"{context}: removed mass fraction upper",
        )
        overlap_lower = finite_number(
            receipt.get("local_overlap_abs_lower"),
            f"{context}: local overlap lower",
        )
        fidelity_lower = finite_number(
            receipt.get("local_fidelity_squared_lower"),
            f"{context}: local squared fidelity lower",
        )
        debit_upper = finite_number(
            receipt.get("trace_distance_debit_upper"),
            f"{context}: trace-distance debit upper",
        )
        require(
            candidate_lower > 0.0
            and 0.0 < removed_upper < candidate_lower
            and 0.0 < removed_fraction_upper < 1.0
            and 0.0 < overlap_lower <= 1.0
            and 0.0 < fidelity_lower <= 1.0
            and debit_upper > 0.0,
            f"{context}: receipt directed interval is invalid",
        )
        # Interpret each serialized binary64 endpoint as its exact rational
        # value. These inequalities prove the advertised interval directions
        # without assuming that Python reproduces CUDA/C++ directed rounding
        # or its exact one-ULP choices.
        candidate_rational = Fraction.from_float(candidate_lower)
        removed_rational = Fraction.from_float(removed_upper)
        fraction_rational = Fraction.from_float(removed_fraction_upper)
        overlap_rational = Fraction.from_float(overlap_lower)
        fidelity_rational = Fraction.from_float(fidelity_lower)
        debit_rational = Fraction.from_float(debit_upper)
        require(
            fraction_rational
            >= removed_rational / candidate_rational
            and debit_rational * debit_rational >= fraction_rational
            and fidelity_rational <= 1 - fraction_rational
            and overlap_rational * overlap_rational
            <= fidelity_rational,
            f"{context}: receipt directed bounds are not conservative",
        )
        require(
            before == previous
            and before <= after <= debit
            and Fraction.from_float(after)
            >= Fraction.from_float(before) + debit_rational,
            f"{context}: receipt debit chain is invalid",
        )
        previous = after
        previous_gate_index = gate_index
        previous_operation_index = operation_index
        previous_semantic_generation = pre_semantic_generation
    if receipts:
        require(
            previous == debit,
            f"{context}: final receipt does not bind cumulative debit",
        )
    else:
        require(
            debit == 0.0,
            f"{context}: empty receipt ledger has nonzero cumulative debit",
        )
    if variant["accuracy_contract"] == "exact":
        require(
            count == 0 and debit == 0.0,
            f"{context}: exact contract deliberately deleted state",
        )
    counters = record.get("cuda_budgeted_pruning_counters")
    require(
        isinstance(counters, dict),
        f"{context}: CUDA pruning counters are missing",
    )
    approximation_commits = integer(
        counters.get("approximation_commits"),
        f"{context}: approximation commits",
    )
    device_renormalizations = integer(
        counters.get("device_renormalizations"),
        f"{context}: device renormalizations",
    )
    approximately_deleted_blocks = integer(
        counters.get("approximately_deleted_blocks"),
        f"{context}: approximately deleted blocks",
    )
    exact_contract_commits = integer(
        counters.get("exact_contract_commits"),
        f"{context}: exact-contract commits",
    )
    shadow_counter_fields = (
        "shadow_projection_attempts",
        "shadow_admissions",
        "shadow_publication_vetoes",
        "shadow_proposed_approximately_deleted_blocks",
        "shadow_no_delete_exact_commits",
        "shadow_restore_passes",
        "shadow_restore_device_kernel_launches",
        "shadow_restore_host_scalar_bytes",
    )
    shadow_root_fields = (
        "shadow_trajectory_role",
        "approximation_shadow_cumulative_debit",
        "approximation_shadow_receipt_count",
        "approximation_shadow_semantic_generation",
        "approximation_shadow_receipts",
    )
    require(
        all(
            field in record and record[field] is None
            for field in shadow_root_fields
        )
        and all(
            integer(
                counters.get(field),
                f"{context}: {field}",
            )
            == 0
            for field in shadow_counter_fields
        )
        and finite_number(
            counters.get("shadow_restore_elapsed_ns"),
            f"{context}: shadow restore elapsed",
        )
        == 0.0,
        f"{context}: commit publication contains shadow-only evidence",
    )
    require(
        count == approximation_commits == device_renormalizations
        and (
            (
                count == 0
                and approximately_deleted_blocks == 0
            )
            or (
                count > 0
                and approximately_deleted_blocks >= count
            )
        ),
        f"{context}: receipt, approximate-deletion, commit, and "
        "renormalization accounting differs",
    )
    if variant["accuracy_contract"] == "exact":
        require(
            exact_contract_commits == gates_applied,
            f"{context}: exact contract does not account for every "
            "semantic commit",
        )
    else:
        require(
            exact_contract_commits == 0,
            f"{context}: approximate contract fabricated exact-contract "
            "commits",
        )
    structural_zero_decisions = integer(
        record.get("structural_zero_decisions"),
        f"{context}: structural-zero decisions",
    )
    structural_false_zeros = integer(
        record.get("structural_false_zero_events"),
        f"{context}: structural false zeros",
    )
    witnessed_decisions = integer(
        counters.get("structural_zero_witnessed_decisions"),
        f"{context}: witnessed structural-zero decisions",
    )
    false_zero_vetoes = integer(
        counters.get("structural_false_zero_vetoes"),
        f"{context}: structural false-zero vetoes",
    )
    witness_bytes = integer(
        counters.get("structural_zero_witness_payload_bytes_read"),
        f"{context}: structural-zero witness bytes",
    )
    require(
        record.get("structural_zero_authority")
        == "exact_candidate_payload_witness"
        and record.get("structural_false_zero_measurement")
        == (
            "backend_internal_prepublication_exact_candidate_payload_"
            "witness"
        ),
        f"{context}: independent structural-zero witness is not authoritative",
    )
    require(
        witnessed_decisions == structural_zero_decisions
        and false_zero_vetoes == structural_false_zeros
        and (witness_bytes > 0 or witnessed_decisions == 0),
        f"{context}: structural-zero witness counters differ",
    )
    return {
        "cumulative_debit": debit,
        "receipt_count": count,
        "pruning_elapsed_ns": finite_number(
            counters.get("total_pruning_elapsed_ns"),
            f"{context}: pruning elapsed",
        ),
        "approximately_deleted_blocks": integer(
            approximately_deleted_blocks,
            f"{context}: approximately deleted blocks",
        ),
        "exact_zero_blocks_deleted": integer(
            counters.get("exact_zero_blocks_deleted"),
            f"{context}: exact-zero deleted blocks",
        ),
    }


def _reference_mass_close(
    observed: float,
    expected: float,
) -> bool:
    return math.isclose(
        observed,
        expected,
        rel_tol=1.0e-12,
        abs_tol=1.0e-12,
    )


def _parse_reference_mass_decimal(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    max_digits10: int | None = None,
) -> Decimal:
    require(
        isinstance(value, str)
        and len(value) <= 128
        and SCIENTIFIC_DECIMAL_RE.fullmatch(value) is not None,
        f"{label}: scientific decimal encoding is invalid",
    )
    if max_digits10 is not None:
        mantissa = re.split(r"[eE]", value, maxsplit=1)[0]
        require(
            len(mantissa.split(".", maxsplit=1)[1]) == max_digits10,
            f"{label}: scientific decimal precision differs",
        )
    try:
        parsed = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"{label}: decimal value is invalid") from error
    require(
        parsed.is_finite()
        and parsed >= 0
        and (not positive or parsed > 0)
        and (parsed.is_zero() or abs(parsed.adjusted()) <= 20_000),
        f"{label}: decimal value is not finite and "
        f"{'positive' if positive else 'nonnegative'}",
    )
    return parsed


def _reference_mass_decimal_ulp(
    value: Decimal,
    max_digits10: int,
) -> Decimal:
    if value.is_zero():
        return Decimal(0)
    return Decimal(1).scaleb(value.adjusted() - max_digits10 + 1)


def _require_reference_mass_product(
    observed: Decimal,
    operand: Decimal,
    multiplier: int,
    *,
    max_digits10: int,
    label: str,
) -> None:
    with localcontext() as context:
        context.prec = max(128, 4 * max_digits10)
        expected = operand * Decimal(multiplier)
        if expected.is_zero():
            require(
                observed.is_zero(),
                f"{label}: zero product differs",
            )
            return
        tolerance = Decimal(8) * (
            Decimal(multiplier)
            * _reference_mass_decimal_ulp(
                operand, max_digits10
            )
            + _reference_mass_decimal_ulp(
                expected, max_digits10
            )
            + _reference_mass_decimal_ulp(
                observed, max_digits10
            )
        )
        conservative_serialization_tolerance = (
            Decimal(10) ** Decimal(-(max_digits10 - 3))
        ) * max(abs(observed), abs(expected), Decimal(1))
        require(
            abs(observed - expected)
            <= max(tolerance, conservative_serialization_tolerance),
            f"{label}: decimal product differs",
        )


def _validate_reference_mass_boundary_certificate(
    value: Any,
    *,
    contract_id: str,
    target_numerator: int,
    target_denominator: int,
    reference_norm2: Decimal,
    retained_blocks: int,
    max_digits10: int,
    context: str,
) -> dict[str, Any] | None:
    if contract_id == "exact":
        require(
            value is None,
            f"{context}: exact tier has a mass boundary certificate",
        )
        return None
    require(
        isinstance(value, dict)
        and set(value) == REFERENCE_MASS_BOUNDARY_CERTIFICATE_FIELDS
        and value.get("numeric_format")
        == REFERENCE_MASS_DECIMAL_FORMAT,
        f"{context}: mass boundary certificate schema differs",
    )
    retained_mass = _parse_reference_mass_decimal(
        value.get("retained_mass_decimal"),
        f"{context}: retained mass",
        max_digits10=max_digits10,
    )
    previous_retained_mass = _parse_reference_mass_decimal(
        value.get("previous_retained_mass_decimal"),
        f"{context}: previous retained mass",
        max_digits10=max_digits10,
    )
    retained_lhs = _parse_reference_mass_decimal(
        value.get("retained_threshold_lhs_decimal"),
        f"{context}: retained threshold lhs",
        max_digits10=max_digits10,
    )
    previous_lhs = _parse_reference_mass_decimal(
        value.get("previous_threshold_lhs_decimal"),
        f"{context}: previous threshold lhs",
        max_digits10=max_digits10,
    )
    threshold_rhs = _parse_reference_mass_decimal(
        value.get("threshold_rhs_decimal"),
        f"{context}: threshold rhs",
        positive=True,
        max_digits10=max_digits10,
    )
    _require_reference_mass_product(
        retained_lhs,
        retained_mass,
        target_denominator,
        max_digits10=max_digits10,
        label=f"{context}: retained threshold lhs",
    )
    _require_reference_mass_product(
        previous_lhs,
        previous_retained_mass,
        target_denominator,
        max_digits10=max_digits10,
        label=f"{context}: previous threshold lhs",
    )
    _require_reference_mass_product(
        threshold_rhs,
        reference_norm2,
        target_numerator,
        max_digits10=max_digits10,
        label=f"{context}: threshold rhs",
    )
    require(
        retained_lhs >= threshold_rhs
        and previous_lhs < threshold_rhs
        and retained_mass >= previous_retained_mass
        and (
            retained_blocks != 1
            or (
                previous_retained_mass.is_zero()
                and previous_lhs.is_zero()
            )
        ),
        f"{context}: mass boundary certificate inequality differs",
    )
    return {
        field: value[field]
        for field in (
            "numeric_format",
            "retained_mass_decimal",
            "previous_retained_mass_decimal",
            "retained_threshold_lhs_decimal",
            "previous_threshold_lhs_decimal",
            "threshold_rhs_decimal",
        )
    }


def _validate_reference_block_mass_concentration(
    record: dict[str, Any],
    *,
    block_bits: int,
    logical_blocks: int,
    gate_count: int,
    context: str,
) -> dict[str, Any]:
    field = REFERENCE_MASS_CONCENTRATION_FIELD
    require(field in record, f"{context}: reference mass trace is absent")
    trace = record[field]
    require(
        isinstance(trace, dict)
        and set(trace) == REFERENCE_MASS_CONCENTRATION_ROOT_FIELDS,
        f"{context}: reference mass trace root schema differs",
    )
    require(
        trace.get("schema_version") == 1
        and trace.get("scope")
        == (
            "timer_external_post_gate_cpu_dense_reference_physical_"
            "block_mass_concentration"
        )
        and trace.get("role")
        == "one_step_exact_reference_descriptive_oracle_headroom_only"
        and trace.get("deletion_authority") == "none"
        and trace.get("realized_performance") is False
        and trace.get("block_coordinate_system")
        == "post_layout_physical_state_index_high_bits"
        and trace.get("mass_definition")
        == "sum_of_binary64_complex_component_squares_in_long_double"
        and trace.get("rho_definition")
        == "minimum_retained_blocks_divided_by_all_logical_blocks"
        and trace.get("ranking_and_tie_break")
        == "descending_block_mass_then_ascending_logical_block_id"
        and trace.get("exact_zero_definition")
        == "both_components_compare_equal_to_zero_signed_zero_is_zero"
        and trace.get("nonfinite_policy") == "fail_closed"
        and trace.get("auc_definition")
        == "right_endpoint_rectangle_over_unit_post_gate_intervals",
        f"{context}: reference mass trace authority or semantics differ",
    )
    require(
        trace.get("mass_boundary_certificate_semantics")
        == REFERENCE_MASS_BOUNDARY_CERTIFICATE_SEMANTICS
        and trace.get("sorted_payload_digest_semantics")
        == REFERENCE_MASS_SORTED_PAYLOAD_DIGEST_SEMANTICS,
        f"{context}: reference mass certificate or digest semantics differ",
    )
    long_double_max_digits10 = integer(
        trace.get("long_double_max_digits10"),
        f"{context}: long double max_digits10",
        # C++ permits long double to have the same radix and precision as
        # binary64, whose max_digits10 is 17.  Current Jetson and Perlmutter
        # toolchains expose wider formats, but the evidence schema must remain
        # valid on conforming C++20 implementations where they are identical.
        minimum=17,
        maximum=40,
    )
    expected_block_amplitudes = 1 << block_bits
    require(
        integer(
            trace.get("block_bits"),
            f"{context}: reference mass block bits",
        )
        == block_bits
        and integer(
            trace.get("block_amplitudes"),
            f"{context}: reference mass block amplitudes",
            minimum=1,
        )
        == expected_block_amplitudes
        and integer(
            trace.get("logical_blocks"),
            f"{context}: reference mass logical blocks",
            minimum=1,
        )
        == logical_blocks
        and integer(
            trace.get("gate_count"),
            f"{context}: reference mass gate count",
            minimum=1,
        )
        == gate_count,
        f"{context}: reference mass trace geometry differs",
    )
    evidence_elapsed_ns = finite_number(
        trace.get("evidence_elapsed_ns"),
        f"{context}: reference mass evidence elapsed",
    )
    require(
        evidence_elapsed_ns > 0.0,
        f"{context}: reference mass evidence elapsed is not positive",
    )
    gates = trace.get("gates")
    require(
        isinstance(gates, list) and len(gates) == gate_count,
        f"{context}: reference mass gate trace is incomplete",
    )

    exact_nonzero_blocks_by_gate: list[int] = []
    exact_nonzero_block_ratio_by_gate: list[float] = []
    reference_norm2_by_gate: list[float] = []
    reference_norm2_decimal_by_gate: list[str] = []
    sorted_payload_digest_by_gate: list[str] = []
    tier_k_by_gate: list[list[int]] = [
        [] for _contract in REFERENCE_MASS_CONCENTRATION_TIERS
    ]
    tier_rho_by_gate: list[list[float]] = [
        [] for _contract in REFERENCE_MASS_CONCENTRATION_TIERS
    ]
    tier_certificates_by_gate: list[list[dict[str, Any] | None]] = [
        [] for _contract in REFERENCE_MASS_CONCENTRATION_TIERS
    ]
    for expected_gate_index, gate in enumerate(gates):
        gate_context = (
            f"{context}: reference mass gate {expected_gate_index}"
        )
        require(
            isinstance(gate, dict)
            and set(gate) == REFERENCE_MASS_CONCENTRATION_GATE_FIELDS,
            f"{gate_context}: schema differs",
        )
        require(
            integer(gate.get("gate_index"), f"{gate_context}: index")
            == expected_gate_index,
            f"{gate_context}: gate order differs",
        )
        reference_norm2 = finite_number(
            gate.get("reference_norm2"),
            f"{gate_context}: reference norm2",
        )
        require(
            reference_norm2 > 0.0,
            f"{gate_context}: reference norm2 is not positive",
        )
        reference_norm2_decimal_text = gate.get(
            "reference_norm2_decimal"
        )
        reference_norm2_decimal = _parse_reference_mass_decimal(
            reference_norm2_decimal_text,
            f"{gate_context}: reference norm2 decimal",
            positive=True,
            max_digits10=long_double_max_digits10,
        )
        require(
            _reference_mass_close(
                float(reference_norm2_decimal), reference_norm2
            ),
            f"{gate_context}: binary64 and decimal reference norm differ",
        )
        sorted_payload_digest = gate.get(
            "sorted_nonzero_block_payload_digest"
        )
        require(
            isinstance(sorted_payload_digest, str)
            and SHA256_RE.fullmatch(sorted_payload_digest) is not None,
            f"{gate_context}: sorted payload digest is invalid",
        )
        exact_nonzero_blocks = integer(
            gate.get("exact_nonzero_blocks"),
            f"{gate_context}: exact nonzero blocks",
            minimum=1,
            maximum=logical_blocks,
        )
        exact_nonzero_ratio = finite_number(
            gate.get("exact_nonzero_block_ratio"),
            f"{gate_context}: exact nonzero block ratio",
        )
        expected_exact_ratio = exact_nonzero_blocks / logical_blocks
        require(
            exact_nonzero_ratio <= 1.0
            and _reference_mass_close(
                exact_nonzero_ratio, expected_exact_ratio
            ),
            f"{gate_context}: exact support ratio differs",
        )
        tiers = gate.get("tiers")
        require(
            isinstance(tiers, list)
            and len(tiers) == len(REFERENCE_MASS_CONCENTRATION_TIERS),
            f"{gate_context}: tier inventory differs",
        )
        gate_k: list[int] = []
        gate_rho: list[float] = []
        gate_mass_boundaries: dict[
            int, tuple[str, str]
        ] = {}
        for tier_index, (
            contract_id,
            target_numerator,
            target_denominator,
        ) in enumerate(REFERENCE_MASS_CONCENTRATION_TIERS):
            tier_context = f"{gate_context}: {contract_id}"
            tier = tiers[tier_index]
            require(
                isinstance(tier, dict)
                and set(tier) == REFERENCE_MASS_CONCENTRATION_TIER_FIELDS,
                f"{tier_context}: schema differs",
            )
            require(
                tier.get("contract_id") == contract_id
                and integer(
                    tier.get("target_squared_fidelity_numerator"),
                    f"{tier_context}: target numerator",
                    minimum=1,
                )
                == target_numerator
                and integer(
                    tier.get("target_squared_fidelity_denominator"),
                    f"{tier_context}: target denominator",
                    minimum=1,
                )
                == target_denominator,
                f"{tier_context}: rational target differs",
            )
            k_f = integer(
                tier.get("k_f"),
                f"{tier_context}: k_F",
                minimum=1,
                maximum=exact_nonzero_blocks,
            )
            rho_f = finite_number(
                tier.get("rho_f"),
                f"{tier_context}: rho_F",
            )
            require(
                rho_f <= 1.0
                and _reference_mass_close(
                    rho_f, k_f / logical_blocks
                ),
                f"{tier_context}: rho_F differs from k_F geometry",
            )
            gate_k.append(k_f)
            gate_rho.append(rho_f)
            tier_k_by_gate[tier_index].append(k_f)
            tier_rho_by_gate[tier_index].append(rho_f)
            certificate = (
                _validate_reference_mass_boundary_certificate(
                    tier.get("mass_boundary_certificate"),
                    contract_id=contract_id,
                    target_numerator=target_numerator,
                    target_denominator=target_denominator,
                    reference_norm2=reference_norm2_decimal,
                    retained_blocks=k_f,
                    max_digits10=long_double_max_digits10,
                    context=tier_context,
                )
            )
            tier_certificates_by_gate[tier_index].append(
                certificate
            )
            if certificate is not None:
                boundary = (
                    certificate["retained_mass_decimal"],
                    certificate["previous_retained_mass_decimal"],
                )
                prior_boundary = gate_mass_boundaries.setdefault(
                    k_f, boundary
                )
                require(
                    prior_boundary == boundary,
                    f"{tier_context}: equal k_F has a different "
                    "mass boundary",
                )
        require(
            gate_k[0] == exact_nonzero_blocks
            and gate_rho[0] == exact_nonzero_ratio
            and all(
                gate_k[index] >= gate_k[index + 1]
                for index in range(len(gate_k) - 1)
            ),
            f"{gate_context}: k_F tiers are not exact-support anchored "
            "and monotone",
        )
        ordered_mass_boundaries = sorted(gate_mass_boundaries.items())
        for boundary_index in range(
            1, len(ordered_mass_boundaries)
        ):
            previous_k, (previous_mass, _previous_prefix) = (
                ordered_mass_boundaries[boundary_index - 1]
            )
            current_k, (current_mass, _current_prefix) = (
                ordered_mass_boundaries[boundary_index]
            )
            require(
                previous_k < current_k
                and Decimal(previous_mass) <= Decimal(current_mass),
                f"{gate_context}: retained mass is not monotone in k_F",
            )
        reference_norm2_by_gate.append(reference_norm2)
        reference_norm2_decimal_by_gate.append(
            str(reference_norm2_decimal_text)
        )
        sorted_payload_digest_by_gate.append(sorted_payload_digest)
        exact_nonzero_blocks_by_gate.append(exact_nonzero_blocks)
        exact_nonzero_block_ratio_by_gate.append(exact_nonzero_ratio)

    summaries = trace.get("tier_gate_lifetime_summaries")
    require(
        isinstance(summaries, list)
        and len(summaries) == len(REFERENCE_MASS_CONCENTRATION_TIERS),
        f"{context}: reference mass lifetime summary inventory differs",
    )
    normalized_tiers: list[dict[str, Any]] = []
    for tier_index, (
        contract_id,
        target_numerator,
        target_denominator,
    ) in enumerate(REFERENCE_MASS_CONCENTRATION_TIERS):
        tier_context = f"{context}: reference mass summary {contract_id}"
        summary = summaries[tier_index]
        require(
            isinstance(summary, dict)
            and set(summary)
            == REFERENCE_MASS_CONCENTRATION_SUMMARY_FIELDS,
            f"{tier_context}: schema differs",
        )
        require(
            summary.get("contract_id") == contract_id
            and integer(
                summary.get("target_squared_fidelity_numerator"),
                f"{tier_context}: target numerator",
                minimum=1,
            )
            == target_numerator
            and integer(
                summary.get("target_squared_fidelity_denominator"),
                f"{tier_context}: target denominator",
                minimum=1,
            )
            == target_denominator,
            f"{tier_context}: rational target differs",
        )
        expected_k_auc = sum(tier_k_by_gate[tier_index])
        expected_rho_auc = math.fsum(tier_rho_by_gate[tier_index])
        expected_mean_k = expected_k_auc / gate_count
        expected_mean_rho = expected_rho_auc / gate_count
        observed_k_auc = integer(
            summary.get("gate_lifetime_k_f_auc_block_gate_steps"),
            f"{tier_context}: k_F AUC",
            minimum=1,
        )
        observed_rho_auc = finite_number(
            summary.get("gate_lifetime_rho_f_auc_gate_steps"),
            f"{tier_context}: rho_F AUC",
        )
        observed_mean_k = finite_number(
            summary.get("mean_k_f"),
            f"{tier_context}: mean k_F",
        )
        observed_mean_rho = finite_number(
            summary.get("mean_rho_f"),
            f"{tier_context}: mean rho_F",
        )
        observed_minimum_k = integer(
            summary.get("minimum_k_f"),
            f"{tier_context}: minimum k_F",
            minimum=1,
            maximum=logical_blocks,
        )
        observed_maximum_k = integer(
            summary.get("maximum_k_f"),
            f"{tier_context}: maximum k_F",
            minimum=1,
            maximum=logical_blocks,
        )
        require(
            observed_k_auc == expected_k_auc
            and _reference_mass_close(
                observed_rho_auc, expected_rho_auc
            )
            and _reference_mass_close(
                observed_mean_k, expected_mean_k
            )
            and _reference_mass_close(
                observed_mean_rho, expected_mean_rho
            )
            and observed_minimum_k
            == min(tier_k_by_gate[tier_index])
            and observed_maximum_k
            == max(tier_k_by_gate[tier_index]),
            f"{tier_context}: lifetime AUC or extrema differ",
        )
        normalized_tiers.append(
            {
                "contract_id": contract_id,
                "target_squared_fidelity_numerator":
                    target_numerator,
                "target_squared_fidelity_denominator":
                    target_denominator,
                "k_f_by_gate": tier_k_by_gate[tier_index],
                "rho_f_by_gate": tier_rho_by_gate[tier_index],
                "mass_boundary_certificates_by_gate":
                    tier_certificates_by_gate[tier_index],
                "gate_lifetime_k_f_auc_block_gate_steps":
                    observed_k_auc,
                "gate_lifetime_rho_f_auc_gate_steps":
                    observed_rho_auc,
                "mean_k_f": observed_mean_k,
                "mean_rho_f": observed_mean_rho,
                "minimum_k_f": observed_minimum_k,
                "maximum_k_f": observed_maximum_k,
            }
        )
    return {
        "schema_version": 1,
        "scope": trace["scope"],
        "role": trace["role"],
        "deletion_authority": trace["deletion_authority"],
        "realized_performance": trace["realized_performance"],
        "block_coordinate_system": trace["block_coordinate_system"],
        "mass_definition": trace["mass_definition"],
        "rho_definition": trace["rho_definition"],
        "ranking_and_tie_break": trace["ranking_and_tie_break"],
        "exact_zero_definition": trace["exact_zero_definition"],
        "nonfinite_policy": trace["nonfinite_policy"],
        "auc_definition": trace["auc_definition"],
        "mass_boundary_certificate_semantics":
            trace["mass_boundary_certificate_semantics"],
        "sorted_payload_digest_semantics":
            trace["sorted_payload_digest_semantics"],
        "long_double_max_digits10": long_double_max_digits10,
        "block_bits": block_bits,
        "block_amplitudes": expected_block_amplitudes,
        "logical_blocks": logical_blocks,
        "gate_count": gate_count,
        "evidence_elapsed_ns": evidence_elapsed_ns,
        "reference_norm2_by_gate": reference_norm2_by_gate,
        "reference_norm2_decimal_by_gate":
            reference_norm2_decimal_by_gate,
        "sorted_nonzero_block_payload_digest_by_gate":
            sorted_payload_digest_by_gate,
        "exact_nonzero_blocks_by_gate":
            exact_nonzero_blocks_by_gate,
        "exact_nonzero_block_ratio_by_gate":
            exact_nonzero_block_ratio_by_gate,
        "tiers": normalized_tiers,
    }


def validate_execution_record(
    record: dict[str, Any],
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
) -> dict[str, Any]:
    require(role in ROLES, "invalid validation role")
    context = f"{task.get('task_id', task.get('replay_id'))} {role}"
    require(record.get("status") == "PASS", f"{context}: execution failed")
    require(
        record.get("backend") == variant["backend"]
        and record.get("precision") == config["precision"]
        and record.get("qubits") == workload["qubits"]
        and record.get("block_bits") == config["block_bits"]
        and record.get("seed")
        == (
            task["effective_seed"]
            if workload["seed_policy"] == "instance"
            else 0
        ),
        f"{context}: backend/circuit geometry differs",
    )
    require(
        record.get("wire_layout") == config["wire_layout"]
        and record.get("gate_schedule") == config["gate_schedule"]
        and record.get("numerical_contract") == config["numerical_contract"],
        f"{context}: transformation/numerical contract differs",
    )
    for key, record_key, _enabled, _disabled in EXACT_EXECUTION_FLAGS:
        if key in variant:
            require(
                record.get(record_key) is variant[key],
                f"{context}: {key} execution policy differs",
            )
    execution_policy_digest = record.get("execution_policy_digest")
    expected_execution_policy_scope = (
        EXECUTION_POLICY_DIGEST_SCOPE_V2
        if variant["backend"] == BUDGETED_SPARSE_BACKEND
        else EXECUTION_POLICY_DIGEST_SCOPE_V1
    )
    require(
        type(record.get("external_diagonal_support_fast_path")) is bool
        and isinstance(execution_policy_digest, str)
        and SHA256_RE.fullmatch(execution_policy_digest) is not None
        and record.get("execution_policy_digest_algorithm") == "sha256"
        and record.get("execution_policy_digest_scope")
        == expected_execution_policy_scope,
        f"{context}: complete CLI execution policy seal is invalid",
    )
    digest = record.get("circuit_semantic_digest")
    require(
        isinstance(digest, str) and SHA256_RE.fullmatch(digest) is not None,
        f"{context}: circuit semantic digest is invalid",
    )
    expected_contract = variant["accuracy_contract"]
    expected_target, _budget_lower = _validate_accuracy_authority(
        record, variant, context=context
    )
    logical_blocks = 1 << (
        int(workload["qubits"]) - int(config["block_bits"])
    )
    derived = _validate_trace(
        record, logical_blocks=logical_blocks, context=context
    )
    ledger = _validate_ledger(
        record, config, variant, context=context
    )
    elapsed = finite_number(record.get("elapsed_ns"), f"{context}: elapsed")
    layout_preprocessing = finite_number(
        record.get("wire_layout_preprocessing_elapsed_ns"),
        f"{context}: wire-layout and execution-plan preprocessing",
    )
    schedule_preprocessing = finite_number(
        record.get("gate_schedule_preprocessing_elapsed_ns"),
        f"{context}: gate-schedule preprocessing",
    )
    transform = finite_number(
        record.get("transformation_preprocessing_elapsed_ns"),
        f"{context}: transformation preprocessing",
    )
    end_to_end = finite_number(
        record.get("elapsed_ns_including_transformation_preprocessing"),
        f"{context}: end-to-end elapsed",
    )
    expected_timing_scope = (
        CORRECTNESS_EXECUTION_TIMING_SCOPE
        if role == CORRECTNESS_ROLE
        else TIMED_EXECUTION_TIMING_SCOPE
    )
    backend_timed_region_scope = record.get(
        "backend_timed_region_scope"
    )
    finalization_actions = integer(
        record.get("finalization_actions"),
        f"{context}: finalization actions",
    )
    finalization_elapsed = finite_number(
        record.get("finalization_elapsed_ns"),
        f"{context}: finalization elapsed",
    )
    backend_timed_region = finite_number(
        record.get("backend_timed_region_ns"),
        f"{context}: backend elapsed",
    )
    require(
        math.isclose(
            transform,
            layout_preprocessing + schedule_preprocessing,
            rel_tol=1.0e-12,
            abs_tol=1.0,
        )
        and math.isclose(
            end_to_end, elapsed + transform, rel_tol=1.0e-12, abs_tol=1.0
        )
        and record.get("timing_scope") == expected_timing_scope
        and backend_timed_region_scope == BACKEND_TIMED_REGION_SCOPE,
        f"{context}: charged end-to-end timing omits layout, schedule, or "
        "execution-plan preprocessing, or timing scope differs",
    )
    if variant["backend"] == BUDGETED_SPARSE_BACKEND:
        require(
            integer(
                record.get("gates_applied"),
                f"{context}: budgeted applied gates",
                minimum=1,
            )
            > 0
            and finalization_actions == 1
            and finalization_elapsed <= backend_timed_region + 1.0
            and backend_timed_region <= elapsed + 1.0,
            f"{context}: nonempty budgeted execution lacks exactly one "
            "charged queued-tail completion fence",
        )
    metrics = {
        **derived,
        **ledger,
        EXECUTION_TIME_FIELD: elapsed,
        TRANSFORMATION_PREPROCESSING_TIME_FIELD: transform,
        PRIMARY_CHARGED_TIME_FIELD: end_to_end,
        "timing_scope": expected_timing_scope,
        "backend_timed_region_scope": backend_timed_region_scope,
        "finalization_actions": finalization_actions,
        "finalization_elapsed_ns": finalization_elapsed,
        "backend_timed_region_ns": backend_timed_region,
        "peak_allocated_bytes": integer(
            record.get("peak_allocated_bytes"),
            f"{context}: peak allocated bytes",
        ),
    }
    verified = role == CORRECTNESS_ROLE
    require(
        record.get("verification_requested") is verified
        and record.get("final_state_evidence_requested") is verified,
        f"{context}: timed/correctness role boundary differs",
    )
    if not verified:
        require(
            record.get("verification_mode") == "none"
            and record.get("verified_each_gate") is False
            and record.get("verified_gate_count") == 0
            and record.get("verified_final_state") is False
            and record.get("accuracy_validated") is False
            and record.get("final_state_observables_validated") is False
            and record.get("final_state_observable_comparison_scope")
            == "not_computed"
            and record.get("achieved_final_fidelity_squared") is None
            and record.get("relative_l2") is None
            and record.get("final_state_digest") is None,
            f"{context}: timed execution exported correctness evidence",
        )
        require(
            REFERENCE_MASS_CONCENTRATION_FIELD not in record,
            f"{context}: timed execution exported timer-external "
            "reference mass evidence",
        )
        return metrics

    require(
        record.get("verification_backend")
        == config["correctness_replay"]["verification_backend"]
        and record.get("verification_mode")
        == config["correctness_replay"]["verification_mode"]
        and record.get("accuracy_scope")
        == "per_gate_cpu_dense_differential"
        and record.get("verified_each_gate") is True
        and record.get("verified_gate_count")
        == record.get("gates_applied")
        and integer(
            record.get("verified_gate_count"),
            f"{context}: verified gate count",
            minimum=1,
        )
        == record.get("gates_applied")
        and record.get("accuracy_validated") is True
        and record.get("verified_final_state") is True
        and record.get("final_state_verification_requested") is True
        and record.get("final_state_finite") is True
        and record.get("fidelity_definition")
        == "normalized_squared_state_overlap",
        f"{context}: per-gate CPU/full-state differential evidence "
        "is incomplete",
    )
    require(
        record.get("final_state_observables_validated") is True
        and record.get("final_state_observable_comparison_scope")
        == "post_timer_normalized_computational_basis_probabilities"
        and "exact-reference block-mass concentration is paused out"
        in str(record.get("timing_scope"))
        and "distribution, and observable metrics are performed after"
        in str(record.get("timing_scope")),
        f"{context}: timer-external distribution/observable evidence "
        "is incomplete",
    )
    reference_mass_concentration = (
        _validate_reference_block_mass_concentration(
            record,
            block_bits=int(config["block_bits"]),
            logical_blocks=logical_blocks,
            gate_count=integer(
                record.get("gates_applied"),
                f"{context}: applied gate count",
                minimum=1,
            ),
            context=context,
        )
    )
    for field in (
        "final_state_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
    ):
        value = record.get(field)
        require(
            isinstance(value, str) and SHA256_RE.fullmatch(value) is not None,
            f"{context}: {field} is invalid",
        )
    achieved = finite_number(
        record.get("achieved_final_fidelity_squared"),
        f"{context}: achieved squared fidelity",
    )
    minimum_per_gate_fidelity = finite_number(
        record.get("fidelity"),
        f"{context}: minimum per-gate squared fidelity",
    )
    relative_l2 = finite_number(
        record.get("relative_l2"), f"{context}: relative L2"
    )
    norm_drift = finite_number(
        record.get("norm_drift"), f"{context}: norm drift"
    )
    norm_tolerance = finite_number(
        record.get("norm_drift_tolerance"),
        f"{context}: norm tolerance",
    )
    probability_tv = finite_number(
        record.get(
            "computational_basis_probability_total_variation_distance"
        ),
        f"{context}: computational-basis probability TV",
    )
    max_z_error = finite_number(
        record.get("max_single_qubit_z_expectation_error"),
        f"{context}: maximum single-qubit Z expectation error",
    )
    hamming_weight_error = finite_number(
        record.get("hamming_weight_expectation_error"),
        f"{context}: Hamming-weight expectation error",
    )
    require(
        achieved <= 1.0 + FIDELITY_COMPARISON_SLACK
        and achieved + FIDELITY_COMPARISON_SLACK >= expected_target
        and minimum_per_gate_fidelity
        <= achieved + FIDELITY_COMPARISON_SLACK
        and minimum_per_gate_fidelity
        + FIDELITY_COMPARISON_SLACK
        >= expected_target,
        f"{context}: achieved squared fidelity violates contract",
    )
    require(
        norm_drift <= norm_tolerance,
        f"{context}: norm drift violates tolerance",
    )
    # These values come from separate long-double accumulation paths. Keep a
    # small explicit fp64 consistency envelope, capped by the registered
    # numerical tolerance so physical approximation error cannot become slack.
    observable_consistency_slack = max(
        FIDELITY_COMPARISON_SLACK,
        10.0 * min(relative_l2, norm_tolerance),
    )
    trace_distance_from_fidelity = math.sqrt(
        max(0.0, 1.0 - min(1.0, achieved))
    )
    require(
        probability_tv <= 1.0 + observable_consistency_slack
        and probability_tv
        <= trace_distance_from_fidelity + observable_consistency_slack
        and max_z_error
        <= 2.0 + (2.0 * observable_consistency_slack)
        and hamming_weight_error
        <= float(workload["qubits"])
        + (
            float(workload["qubits"])
            * observable_consistency_slack
        )
        and max_z_error
        <= (2.0 * probability_tv)
        + (2.0 * observable_consistency_slack)
        and hamming_weight_error
        <= (float(workload["qubits"]) * probability_tv)
        + (
            float(workload["qubits"])
            * observable_consistency_slack
        ),
        f"{context}: distribution/observable metric bounds are invalid",
    )
    if expected_contract == "exact":
        observable_tolerance = max(1.0e-12, 10.0 * relative_l2)
        require(
            achieved >= 1.0 - 1.0e-11
            and relative_l2 <= 1.0e-12
            and probability_tv <= observable_tolerance
            and max_z_error <= 2.0 * observable_tolerance
            and hamming_weight_error
            <= float(workload["qubits"]) * observable_tolerance,
            f"{context}: exact replay is not exact within fp64 tolerance",
        )
    metrics.update(
        {
            "achieved_squared_fidelity": min(1.0, achieved),
            "relative_l2": relative_l2,
            "norm_drift": norm_drift,
            "computational_basis_probability_total_variation_distance":
                probability_tv,
            "max_single_qubit_z_expectation_error": max_z_error,
            "hamming_weight_expectation_error": hamming_weight_error,
            "verification_mode": record["verification_mode"],
            "final_state_semantic_digest": record[
                "final_state_semantic_digest"
            ],
            "reference_block_mass_concentration":
                reference_mass_concentration,
        }
    )
    return metrics


def validate_timed_correctness_join(
    timed: dict[str, Any],
    correctness: dict[str, Any],
    *,
    context: str,
) -> None:
    for field in (
        "circuit_semantic_digest",
        "seed",
        "qubits",
        "block_bits",
        "precision",
        "backend",
        "accuracy_contract_id",
        "accuracy_receipt_schema_version",
        "accuracy_composition_rule",
        "accuracy_contract_target_squared_fidelity_numerator",
        "accuracy_contract_target_squared_fidelity_denominator",
        "accuracy_contract_rounding_policy",
        "approximation_policy_digest",
        "approximation_policy_digest_algorithm",
        "approximation_policy_config",
        "approximation_experiment_policy_digest",
        "approximation_experiment_policy_digest_algorithm",
        "approximation_policy_digest_scope",
        "external_diagonal_support_fast_path",
    ):
        require(
            timed.get(field) == correctness.get(field),
            f"{context}: timed/correctness replay differs in {field}",
        )
    timed_execution_digest = timed.get("execution_policy_digest")
    correctness_execution_digest = correctness.get(
        "execution_policy_digest"
    )
    require(
        isinstance(timed_execution_digest, str)
        and isinstance(correctness_execution_digest, str)
        and timed_execution_digest != correctness_execution_digest,
        f"{context}: trace-on replay did not change execution policy digest",
    )
    require(
        timed.get("verification_mode") == "none"
        and correctness.get("verification_mode")
        == CORRECTNESS_VERIFICATION_MODE
        and timed.get("verified_each_gate") is False
        and timed.get("verified_gate_count") == 0
        and timed.get("verified_final_state") is False
        and correctness.get("verified_each_gate") is True
        and type(correctness.get("verified_gate_count")) is int
        and correctness["verified_gate_count"] > 0
        and correctness.get("verified_final_state") is True,
        f"{context}: timed/replay verification-mode boundary differs",
    )


class InvocationError(RuntimeError):
    def __init__(self, message: str, evidence: dict[str, Any]):
        super().__init__(message)
        self.evidence = evidence


def invoke(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    workload: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="sparseq-fidelity-") as temporary:
        output = Path(temporary) / "result.jsonl"
        command = command_for(
            runner,
            platform,
            config,
            workload,
            variant,
            task,
            role=role,
            output=output,
        )
        started_utc = utc_now()
        started_ns = time.monotonic_ns()
        completed = subprocess.run(
            command, text=True, capture_output=True, check=False
        )
        completed_ns = time.monotonic_ns()
        completed_utc = utc_now()
        invocation = {
            "started_at_utc": started_utc,
            "completed_at_utc": completed_utc,
            "started_at_monotonic_ns": started_ns,
            "completed_at_monotonic_ns": completed_ns,
            "returncode": completed.returncode,
            "command": command,
            "command_sha256": hashlib.sha256(
                canonical_bytes(command)
            ).hexdigest(),
            "stdout_bytes": len(completed.stdout.encode("utf-8")),
            "stderr_bytes": len(completed.stderr.encode("utf-8")),
            "stdout_sha256": hashlib.sha256(
                completed.stdout.encode("utf-8")
            ).hexdigest(),
            "stderr_sha256": hashlib.sha256(
                completed.stderr.encode("utf-8")
            ).hexdigest(),
        }
        if completed.returncode != 0:
            raise InvocationError(
                f"runner failed ({completed.returncode})",
                {
                    **invocation,
                    "stderr": completed.stderr,
                    "stdout": completed.stdout,
                    "partial_result_bytes": (
                        output.read_bytes().decode(
                            "utf-8", errors="replace"
                        )
                        if output.is_file()
                        else None
                    ),
                },
            )
        records = load_jsonl(output)
        if len(records) != 1:
            raise InvocationError(
                "runner did not emit exactly one record", invocation
            )
        metrics = validate_execution_record(
            records[0],
            config,
            workload,
            variant,
            task,
            role=role,
        )
        return records[0], metrics, invocation


def checkpoint_log_path(path: Path) -> Path:
    require(path.name.endswith(".json"), "checkpoint metadata must be JSON")
    return path.with_name(path.name[:-5] + ".records.jsonl")


def checkpoint_compact_log_path(path: Path) -> Path:
    require(path.name.endswith(".json"), "checkpoint metadata must be JSON")
    return path.with_name(path.name[:-5] + ".compact.jsonl")


def checkpoint_journal_path(path: Path) -> Path:
    require(path.name.endswith(".json"), "checkpoint metadata must be JSON")
    return path.with_name(path.name[:-5] + ".journal.json")


def _checkpoint_chain_extend(previous: str, payload: bytes) -> str:
    require(
        re.fullmatch(r"[0-9a-f]{64}", previous) is not None,
        "checkpoint chain state is invalid",
    )
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(previous))
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)
    return digest.hexdigest()


def _checkpoint_metadata(
    *,
    path: Path,
    schedule_sha256: str,
    role: str,
    id_field: str,
    campaign_policy_digest_value: str,
    record_count: int,
    committed_bytes: int,
    records_chain_sha256: str,
    compact_committed_bytes: int,
    compact_chain_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "checkpoint_format": CHECKPOINT_FORMAT,
        "role": role,
        "id_field": id_field,
        "schedule_sha256": schedule_sha256,
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": campaign_policy_digest_value,
        "records_log": checkpoint_log_path(path).name,
        "compact_log": checkpoint_compact_log_path(path).name,
        "record_count": record_count,
        "committed_bytes": committed_bytes,
        "compact_committed_bytes": compact_committed_bytes,
        "records_chain_algorithm": CHECKPOINT_CHAIN_ALGORITHM,
        "records_chain_sha256": records_chain_sha256,
        "compact_chain_sha256": compact_chain_sha256,
    }


def _validate_checkpoint_metadata(
    value: Any,
    *,
    path: Path,
    schedule_sha256: str,
    role: str,
    id_field: str,
    campaign_policy_digest_value: str,
) -> dict[str, Any]:
    require(
        isinstance(value, dict)
        and set(value)
        == {
            "schema_version",
            "checkpoint_format",
            "role",
            "id_field",
            "schedule_sha256",
            "campaign_policy_history",
            "campaign_policy_digest",
            "records_log",
            "compact_log",
            "record_count",
            "committed_bytes",
            "compact_committed_bytes",
            "records_chain_algorithm",
            "records_chain_sha256",
            "compact_chain_sha256",
        }
        and value.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and value.get("checkpoint_format") == CHECKPOINT_FORMAT
        and value.get("role") == role
        and value.get("id_field") == id_field
        and value.get("schedule_sha256") == schedule_sha256
        and value.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and value.get("campaign_policy_digest")
        == campaign_policy_digest_value
        and value.get("records_log") == checkpoint_log_path(path).name
        and value.get("compact_log")
        == checkpoint_compact_log_path(path).name
        and value.get("records_chain_algorithm")
        == CHECKPOINT_CHAIN_ALGORITHM
        and type(value.get("record_count")) is int
        and value["record_count"] >= 0
        and type(value.get("committed_bytes")) is int
        and value["committed_bytes"] >= 0
        and type(value.get("compact_committed_bytes")) is int
        and value["compact_committed_bytes"] >= 0
        and re.fullmatch(
            r"[0-9a-f]{64}", str(value.get("records_chain_sha256"))
        )
        is not None
        and re.fullmatch(
            r"[0-9a-f]{64}", str(value.get("compact_chain_sha256"))
        )
        is not None,
        f"{role}: checkpoint seal differs",
    )
    return value


def _validate_checkpoint_item(
    item: Any,
    *,
    role: str,
    id_field: str,
    valid_ids: set[str],
    campaign_policy_digest_value: str,
    seen: set[str],
) -> dict[str, Any]:
    require(isinstance(item, dict), f"{role}: checkpoint item invalid")
    identifier = item.get(id_field)
    require(
        isinstance(identifier, str)
        and identifier in valid_ids
        and identifier not in seen,
        f"{role}: checkpoint identifier invalid or duplicated",
    )
    require(
        item.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and item.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and item.get("campaign_policy_digest")
        == campaign_policy_digest_value,
        f"{role}: checkpoint item policy differs",
    )
    seen.add(identifier)
    return item


def _checkpoint_join_digest(record: dict[str, Any]) -> str:
    return value_digest(
        {field: record.get(field) for field in CHECKPOINT_JOIN_FIELDS}
    )


def compact_checkpoint_item(item: dict[str, Any]) -> dict[str, Any]:
    """Return the bounded projection retained in memory and records.json."""

    record = item.get("record")
    metrics = item.get("metrics")
    invocation = item.get("invocation")
    require(
        isinstance(record, dict)
        and isinstance(metrics, dict)
        and isinstance(invocation, dict),
        "checkpoint item cannot be compacted",
    )
    traces = record.get("gate_traces")
    require(isinstance(traces, list), "checkpoint gate trace is absent")
    compact_record = {
        "backend": record.get("backend"),
        "block_bits": record.get("block_bits"),
        "circuit_semantic_digest": record.get(
            "circuit_semantic_digest"
        ),
        "execution_policy_digest": record.get(
            "execution_policy_digest"
        ),
        "execution_policy_digest_algorithm": record.get(
            "execution_policy_digest_algorithm"
        ),
        "execution_policy_digest_scope": record.get(
            "execution_policy_digest_scope"
        ),
        "approximation_publication_mode": record.get(
            "approximation_publication_mode"
        ),
        "approximation_deletion_authority": record.get(
            "approximation_deletion_authority"
        ),
        "verification_mode": record.get("verification_mode"),
        "verified_each_gate": record.get("verified_each_gate"),
        "verified_gate_count": record.get("verified_gate_count"),
        "verified_final_state": record.get("verified_final_state"),
        "final_state_observables_validated": record.get(
            "final_state_observables_validated"
        ),
        "computational_basis_probability_total_variation_distance":
            record.get(
                "computational_basis_probability_total_variation_distance"
            ),
        "max_single_qubit_z_expectation_error": record.get(
            "max_single_qubit_z_expectation_error"
        ),
        "hamming_weight_expectation_error": record.get(
            "hamming_weight_expectation_error"
        ),
        "structural_zero_decisions": record.get(
            "structural_zero_decisions"
        ),
        "structural_zero_authority": record.get(
            "structural_zero_authority"
        ),
        "structural_false_zero_events": record.get(
            "structural_false_zero_events"
        ),
        "structural_false_zero_measurement": record.get(
            "structural_false_zero_measurement"
        ),
        "cuda_budgeted_pruning_counters": record.get(
            "cuda_budgeted_pruning_counters"
        ),
        "timed_correctness_join_sha256":
            _checkpoint_join_digest(record),
    }
    compact_invocation = {
        field: invocation.get(field)
        for field in (
            "started_at_utc",
            "completed_at_utc",
            "started_at_monotonic_ns",
            "completed_at_monotonic_ns",
        )
    }
    return {
        **{
            key: value
            for key, value in item.items()
            if key not in {"record", "metrics", "invocation"}
        },
        "record": compact_record,
        "metrics": metrics,
        "invocation": compact_invocation,
        "checkpoint_projection": {
            "version": CHECKPOINT_PROJECTION_VERSION,
            "full_item_sha256": value_digest(item),
            "execution_record_sha256": value_digest(record),
            "gate_traces_sha256": value_digest(traces),
            "gate_trace_count": len(traces),
        },
    }


def validate_checkpoint_projection(item: dict[str, Any]) -> None:
    projection = item.get("checkpoint_projection")
    record = item.get("record")
    require(
        isinstance(projection, dict)
        and set(projection)
        == {
            "version",
            "full_item_sha256",
            "execution_record_sha256",
            "gate_traces_sha256",
            "gate_trace_count",
        }
        and projection.get("version") == CHECKPOINT_PROJECTION_VERSION
        and all(
            re.fullmatch(r"[0-9a-f]{64}", str(projection.get(field)))
            is not None
            for field in (
                "full_item_sha256",
                "execution_record_sha256",
                "gate_traces_sha256",
            )
        )
        and type(projection.get("gate_trace_count")) is int
        and projection["gate_trace_count"] >= 0
        and isinstance(record, dict)
        and set(record)
        == {
            "backend",
            "block_bits",
            "circuit_semantic_digest",
            "execution_policy_digest",
            "execution_policy_digest_algorithm",
            "execution_policy_digest_scope",
            "approximation_publication_mode",
            "approximation_deletion_authority",
            "verification_mode",
            "verified_each_gate",
            "verified_gate_count",
            "verified_final_state",
            "final_state_observables_validated",
            "computational_basis_probability_total_variation_distance",
            "max_single_qubit_z_expectation_error",
            "hamming_weight_expectation_error",
            "structural_zero_decisions",
            "structural_zero_authority",
            "structural_false_zero_events",
            "structural_false_zero_measurement",
            "cuda_budgeted_pruning_counters",
            "timed_correctness_join_sha256",
        }
        and re.fullmatch(
            r"[0-9a-f]{64}",
            str(record.get("timed_correctness_join_sha256")),
        )
        is not None,
        "checkpoint compact projection is invalid",
    )


def validate_compact_timed_correctness_join(
    timed: dict[str, Any],
    correctness: dict[str, Any],
    *,
    context: str,
) -> None:
    require(
        timed.get("timed_correctness_join_sha256")
        == correctness.get("timed_correctness_join_sha256"),
        f"{context}: compact timed/correctness replay seal differs",
    )
    require(
        isinstance(timed.get("execution_policy_digest"), str)
        and isinstance(correctness.get("execution_policy_digest"), str)
        and timed["execution_policy_digest"]
        != correctness["execution_policy_digest"],
        f"{context}: trace-on replay did not change execution policy digest",
    )
    require(
        timed.get("verification_mode") == "none"
        and correctness.get("verification_mode")
        == CORRECTNESS_VERIFICATION_MODE
        and timed.get("verified_each_gate") is False
        and timed.get("verified_gate_count") == 0
        and timed.get("verified_final_state") is False
        and correctness.get("verified_each_gate") is True
        and type(correctness.get("verified_gate_count")) is int
        and correctness["verified_gate_count"] > 0
        and correctness.get("verified_final_state") is True
        and timed.get("final_state_observables_validated") is False
        and correctness.get("final_state_observables_validated") is True,
        f"{context}: compact verification-mode boundary differs",
    )


def _append_checkpoint_payload(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"refusing symlink output: {path}")
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        metadata = os.fstat(descriptor)
        require(
            stat.S_ISREG(metadata.st_mode),
            f"checkpoint log is not a regular file: {path}",
        )
        offset = 0
        while offset != len(payload):
            written = os.write(descriptor, payload[offset:])
            require(written > 0, "checkpoint append made no progress")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _initialize_checkpoint(
    path: Path,
    *,
    schedule_sha256: str,
    role: str,
    id_field: str,
    campaign_policy_digest_value: str,
) -> dict[str, Any]:
    metadata = _checkpoint_metadata(
        path=path,
        schedule_sha256=schedule_sha256,
        role=role,
        id_field=id_field,
        campaign_policy_digest_value=campaign_policy_digest_value,
        record_count=0,
        committed_bytes=0,
        records_chain_sha256=CHECKPOINT_CHAIN_GENESIS,
        compact_committed_bytes=0,
        compact_chain_sha256=CHECKPOINT_CHAIN_GENESIS,
    )
    for log_path in (
        checkpoint_log_path(path),
        checkpoint_compact_log_path(path),
    ):
        require(
            not log_path.exists(),
            f"checkpoint initialization found an orphan log: {log_path}",
        )
        descriptor = os.open(
            log_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
            0o600,
        )
        os.fsync(descriptor)
        os.close(descriptor)
        _fsync_directory(log_path.parent)
    atomic_write_json(path, metadata)
    return metadata


def _migrate_legacy_checkpoint(
    path: Path,
    envelope: dict[str, Any],
    *,
    schedule_sha256: str,
    role: str,
    id_field: str,
    valid_ids: set[str],
    campaign_policy_digest_value: str,
) -> None:
    require(
        envelope.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and envelope.get("role") == role
        and envelope.get("schedule_sha256") == schedule_sha256
        and envelope.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and envelope.get("campaign_policy_digest")
        == campaign_policy_digest_value
        and isinstance(envelope.get("records"), list),
        f"{role}: checkpoint seal differs",
    )
    seen: set[str] = set()
    chain = CHECKPOINT_CHAIN_GENESIS
    compact_chain = CHECKPOINT_CHAIN_GENESIS
    committed_bytes = 0
    compact_committed_bytes = 0
    log_path = checkpoint_log_path(path)
    compact_path = checkpoint_compact_log_path(path)
    records = list(envelope["records"])
    for item in records:
        _validate_checkpoint_item(
            item,
            role=role,
            id_field=id_field,
            valid_ids=valid_ids,
            campaign_policy_digest_value=campaign_policy_digest_value,
            seen=seen,
        )
    compact_records = [compact_checkpoint_item(item) for item in records]
    full_payload = b"".join(
        canonical_bytes(item) + b"\n" for item in records
    )
    compact_payload = b"".join(
        canonical_bytes(item) + b"\n" for item in compact_records
    )
    for migration_path, payload in (
        (log_path, full_payload),
        (compact_path, compact_payload),
    ):
        if migration_path.exists():
            require(
                migration_path.is_file()
                and not migration_path.is_symlink()
                and migration_path.read_bytes() == payload,
                f"{role}: legacy migration retry log differs",
            )
        else:
            atomic_write_bytes_new(migration_path, payload)
    for item, compact_item in zip(records, compact_records, strict=True):
        payload = canonical_bytes(item) + b"\n"
        compact_payload = canonical_bytes(compact_item) + b"\n"
        chain = _checkpoint_chain_extend(chain, payload)
        compact_chain = _checkpoint_chain_extend(
            compact_chain, compact_payload
        )
        committed_bytes += len(payload)
        compact_committed_bytes += len(compact_payload)
    require(
        log_path.stat().st_size == committed_bytes,
        f"{role}: migrated checkpoint byte count differs",
    )
    require(
        compact_path.stat().st_size == compact_committed_bytes,
        f"{role}: migrated compact checkpoint byte count differs",
    )
    atomic_write_json(
        checkpoint_journal_path(path),
        _checkpoint_metadata(
            path=path,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
            record_count=len(records),
            committed_bytes=committed_bytes,
            records_chain_sha256=chain,
            compact_committed_bytes=compact_committed_bytes,
            compact_chain_sha256=compact_chain,
        ),
    )


def _retry_safe_legacy_migration_candidates(
    output_dir: Path, *, campaign_policy_digest_value: str
) -> list[Path]:
    """Validate sidecars left by a killed legacy-to-journal migration."""

    candidates: list[Path] = []
    for role, relative in CHECKPOINT_ROLLBACK_PATHS.items():
        logical = output_dir / relative
        if not logical.is_file() or logical.is_symlink():
            continue
        envelope = read_json(logical)
        if not (isinstance(envelope, dict) and "records" in envelope):
            continue
        log_path = checkpoint_log_path(logical)
        compact_path = checkpoint_compact_log_path(logical)
        journal_path = checkpoint_journal_path(logical)
        if not any(
            path.exists()
            for path in (log_path, compact_path, journal_path)
        ):
            continue
        records = envelope.get("records")
        schedule_sha256 = envelope.get("schedule_sha256")
        require(
            envelope.get("schema_version") == ARTIFACT_SCHEMA_VERSION
            and envelope.get("role") == role
            and isinstance(schedule_sha256, str)
            and envelope.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and envelope.get("campaign_policy_digest")
            == campaign_policy_digest_value
            and isinstance(records, list),
            f"{role}: interrupted legacy migration envelope differs",
        )
        id_field = (
            "replay_id" if role == CORRECTNESS_ROLE else "task_id"
        )
        seen: set[str] = set()
        for item in records:
            identifier = item.get(id_field) if isinstance(item, dict) else None
            require(
                isinstance(item, dict)
                and isinstance(identifier, str)
                and identifier not in seen
                and item.get("schema_version")
                == ARTIFACT_SCHEMA_VERSION
                and item.get("campaign_policy_history")
                == CAMPAIGN_POLICY_HISTORY
                and item.get("campaign_policy_digest")
                == campaign_policy_digest_value,
                f"{role}: interrupted legacy migration record differs",
            )
            seen.add(identifier)
        compact_records = [
            compact_checkpoint_item(item) for item in records
        ]
        full_payloads = [
            canonical_bytes(item) + b"\n" for item in records
        ]
        compact_payloads = [
            canonical_bytes(item) + b"\n"
            for item in compact_records
        ]
        full_bytes = b"".join(full_payloads)
        compact_bytes = b"".join(compact_payloads)
        for path, payload in (
            (log_path, full_bytes),
            (compact_path, compact_bytes),
        ):
            if path.exists():
                require(
                    path.is_file()
                    and not path.is_symlink()
                    and path.read_bytes() == payload,
                    f"{role}: interrupted legacy migration log differs",
                )
        full_chain = CHECKPOINT_CHAIN_GENESIS
        compact_chain = CHECKPOINT_CHAIN_GENESIS
        for payload in full_payloads:
            full_chain = _checkpoint_chain_extend(full_chain, payload)
        for payload in compact_payloads:
            compact_chain = _checkpoint_chain_extend(
                compact_chain, payload
            )
        expected_metadata = _checkpoint_metadata(
            path=logical,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=
                campaign_policy_digest_value,
            record_count=len(records),
            committed_bytes=len(full_bytes),
            records_chain_sha256=full_chain,
            compact_committed_bytes=len(compact_bytes),
            compact_chain_sha256=compact_chain,
        )
        if journal_path.exists():
            require(
                journal_path.is_file()
                and not journal_path.is_symlink()
                and read_json(journal_path) == expected_metadata
                and log_path.is_file()
                and compact_path.is_file(),
                f"{role}: interrupted legacy migration journal differs",
            )
        candidates.append(logical)
    return candidates


def _quarantine_checkpoint_tail(
    path: Path, *, committed_bytes: int, role: str
) -> None:
    size = path.stat().st_size
    require(
        size > committed_bytes,
        f"{role}: checkpoint tail quarantine has no suffix",
    )
    with path.open("rb") as stream:
        stream.seek(committed_bytes)
        suffix = stream.read()
    require(
        len(suffix) == size - committed_bytes,
        f"{role}: checkpoint tail changed while being quarantined",
    )
    digest = sha256_bytes(suffix)
    destination = (
        path.parent
        / "recovery"
        / "checkpoint-tails"
        / f"{path.name}.{committed_bytes}.{digest}.uncommitted"
    )
    if destination.exists():
        require(
            destination.read_bytes() == suffix,
            f"{role}: checkpoint tail quarantine collision",
        )
    else:
        atomic_write_bytes_new(destination, suffix)
    with path.open("r+b", buffering=0) as stream:
        stream.truncate(committed_bytes)
        os.fsync(stream.fileno())
    _fsync_directory(path.parent)


def _quarantine_orphan_checkpoint_log(path: Path, *, role: str) -> None:
    payload = path.read_bytes()
    digest = sha256_bytes(payload)
    destination = (
        path.parent
        / "recovery"
        / "checkpoint-orphans"
        / f"{path.name}.{digest}.orphan"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(
        not destination.exists(),
        f"{role}: checkpoint orphan quarantine collision",
    )
    os.replace(path, destination)
    _fsync_directory(path.parent)
    _fsync_directory(destination.parent)


def iter_checkpoint(
    path: Path,
    *,
    schedule_sha256: str,
    role: str,
    id_field: str,
    valid_ids: set[str],
    campaign_policy_digest_value: str,
    recover_uncommitted_tail: bool = False,
    migrate_legacy: bool = False,
    compact_projection: bool = False,
) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        orphan_logs = [
            candidate
            for candidate in (
                checkpoint_log_path(path),
                checkpoint_compact_log_path(path),
            )
            if candidate.exists()
        ]
        if orphan_logs:
            require(
                recover_uncommitted_tail,
                f"{role}: checkpoint metadata is absent but log exists",
            )
            for candidate in orphan_logs:
                _quarantine_orphan_checkpoint_log(
                    candidate, role=role
                )
        return
    envelope = read_json(path)
    if isinstance(envelope, dict) and "records" in envelope:
        journal_path = checkpoint_journal_path(path)
        if journal_path.is_file():
            envelope = read_json(journal_path)
        elif migrate_legacy:
            _migrate_legacy_checkpoint(
                path,
                envelope,
                schedule_sha256=schedule_sha256,
                role=role,
                id_field=id_field,
                valid_ids=valid_ids,
                campaign_policy_digest_value=
                    campaign_policy_digest_value,
            )
            envelope = read_json(journal_path)
        else:
            require(
                envelope.get("schema_version")
                == ARTIFACT_SCHEMA_VERSION
                and envelope.get("role") == role
                and envelope.get("schedule_sha256") == schedule_sha256
                and envelope.get("campaign_policy_history")
                == CAMPAIGN_POLICY_HISTORY
                and envelope.get("campaign_policy_digest")
                == campaign_policy_digest_value
                and isinstance(envelope.get("records"), list),
                f"{role}: checkpoint seal differs",
            )
            seen: set[str] = set()
            for item in envelope["records"]:
                yield _validate_checkpoint_item(
                    item,
                    role=role,
                    id_field=id_field,
                    valid_ids=valid_ids,
                    campaign_policy_digest_value=
                        campaign_policy_digest_value,
                    seen=seen,
                )
            return
    metadata = _validate_checkpoint_metadata(
        envelope,
        path=path,
        schedule_sha256=schedule_sha256,
        role=role,
        id_field=id_field,
        campaign_policy_digest_value=campaign_policy_digest_value,
    )
    for candidate, committed_key in (
        (checkpoint_log_path(path), "committed_bytes"),
        (
            checkpoint_compact_log_path(path),
            "compact_committed_bytes",
        ),
    ):
        require(
            candidate.is_file() and not candidate.is_symlink(),
            f"{role}: checkpoint log is missing or unsafe",
        )
        candidate_bytes = candidate.stat().st_size
        committed_value = int(metadata[committed_key])
        require(
            candidate_bytes >= committed_value,
            f"{role}: checkpoint log is shorter than committed metadata",
        )
        if candidate_bytes > committed_value:
            require(
                recover_uncommitted_tail,
                f"{role}: checkpoint log has an uncommitted tail",
            )
            _quarantine_checkpoint_tail(
                candidate,
                committed_bytes=committed_value,
                role=role,
            )
    log_path = (
        checkpoint_compact_log_path(path)
        if compact_projection
        else checkpoint_log_path(path)
    )
    committed_key = (
        "compact_committed_bytes"
        if compact_projection
        else "committed_bytes"
    )
    chain_key = (
        "compact_chain_sha256"
        if compact_projection
        else "records_chain_sha256"
    )
    require(
        log_path.is_file() and not log_path.is_symlink(),
        f"{role}: checkpoint log is missing or unsafe",
    )
    committed_bytes = int(metadata[committed_key])
    seen: set[str] = set()
    chain = CHECKPOINT_CHAIN_GENESIS
    consumed = 0
    count = 0
    with log_path.open("rb") as stream:
        while consumed < committed_bytes:
            line = stream.readline(committed_bytes - consumed)
            require(
                line.endswith(b"\n"),
                f"{role}: committed checkpoint record is torn",
            )
            consumed += len(line)
            value = decode_json_bytes(
                line[:-1], f"{log_path}:{count + 1}"
            )
            require(
                canonical_bytes(value) + b"\n" == line,
                f"{role}: checkpoint record is not canonical JSONL",
            )
            item = _validate_checkpoint_item(
                value,
                role=role,
                id_field=id_field,
                valid_ids=valid_ids,
                campaign_policy_digest_value=
                    campaign_policy_digest_value,
                seen=seen,
            )
            chain = _checkpoint_chain_extend(chain, line)
            count += 1
            yield item
        require(
            stream.read(1) == b"",
            f"{role}: checkpoint log exceeds committed prefix",
        )
    require(
        consumed == committed_bytes
        and count == metadata["record_count"]
        and chain == metadata[chain_key],
        f"{role}: checkpoint log digest or cardinality differs",
    )


def load_checkpoint(
    path: Path,
    *,
    schedule_sha256: str,
    role: str,
    id_field: str,
    valid_ids: set[str],
    campaign_policy_digest_value: str,
    compact: bool = False,
    recover_uncommitted_tail: bool = False,
    migrate_legacy: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in iter_checkpoint(
        path,
        schedule_sha256=schedule_sha256,
        role=role,
        id_field=id_field,
        valid_ids=valid_ids,
        campaign_policy_digest_value=campaign_policy_digest_value,
        recover_uncommitted_tail=recover_uncommitted_tail,
        migrate_legacy=migrate_legacy,
        compact_projection=compact,
    ):
        if compact:
            if "checkpoint_projection" in item:
                validate_checkpoint_projection(item)
                records.append(item)
            else:
                records.append(compact_checkpoint_item(item))
        else:
            records.append(item)
    return records


def append_checkpoint(
    path: Path,
    item: dict[str, Any],
    *,
    schedule_sha256: str,
    role: str,
    id_field: str,
    campaign_policy_digest_value: str,
    expected_record_count: int,
) -> None:
    metadata_path = path
    if path.exists():
        existing_value = read_json(path)
        if isinstance(existing_value, dict) and "records" in existing_value:
            metadata_path = checkpoint_journal_path(path)
    if not path.exists():
        metadata = _initialize_checkpoint(
            path,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
        )
    else:
        require(
            metadata_path.is_file(),
            f"{role}: legacy checkpoint journal is absent",
        )
        metadata = _validate_checkpoint_metadata(
            read_json(metadata_path),
            path=path,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
        )
    require(
        metadata["record_count"] == expected_record_count,
        f"{role}: checkpoint append count differs",
    )
    log_path = checkpoint_log_path(path)
    compact_path = checkpoint_compact_log_path(path)
    require(
        log_path.is_file()
        and not log_path.is_symlink()
        and log_path.stat().st_size == metadata["committed_bytes"],
        f"{role}: checkpoint append log seal differs",
    )
    require(
        compact_path.is_file()
        and not compact_path.is_symlink()
        and compact_path.stat().st_size
        == metadata["compact_committed_bytes"],
        f"{role}: compact checkpoint append log seal differs",
    )
    payload = canonical_bytes(item) + b"\n"
    compact_payload = canonical_bytes(compact_checkpoint_item(item)) + b"\n"
    _append_checkpoint_payload(log_path, payload)
    _append_checkpoint_payload(compact_path, compact_payload)
    atomic_write_json(
        metadata_path,
        _checkpoint_metadata(
            path=path,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
            record_count=expected_record_count + 1,
            committed_bytes=metadata["committed_bytes"] + len(payload),
            records_chain_sha256=_checkpoint_chain_extend(
                str(metadata["records_chain_sha256"]), payload
            ),
            compact_committed_bytes=
                metadata["compact_committed_bytes"]
                + len(compact_payload),
            compact_chain_sha256=_checkpoint_chain_extend(
                str(metadata["compact_chain_sha256"]), compact_payload
            ),
        ),
    )


def save_checkpoint(
    path: Path,
    records: list[dict[str, Any]],
    *,
    schedule_sha256: str,
    role: str,
    campaign_policy_digest_value: str,
) -> None:
    """Compatibility helper; production paths append one record directly."""

    id_field = "replay_id" if role == CORRECTNESS_ROLE else "task_id"
    existing = 0
    if path.exists():
        metadata_path = path
        value = read_json(path)
        if isinstance(value, dict) and "records" in value:
            metadata_path = checkpoint_journal_path(path)
        metadata = _validate_checkpoint_metadata(
            read_json(metadata_path),
            path=path,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
        )
        existing = int(metadata["record_count"])
    require(
        existing <= len(records),
        f"{role}: checkpoint save would remove committed records",
    )
    for item in records[existing:]:
        append_checkpoint(
            path,
            item,
            schedule_sha256=schedule_sha256,
            role=role,
            id_field=id_field,
            campaign_policy_digest_value=campaign_policy_digest_value,
            expected_record_count=existing,
        )
        existing += 1


def checkpoint_index(output_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for role, relative in CHECKPOINT_ROLLBACK_PATHS.items():
        logical = output_dir / relative
        metadata_path = _checkpoint_metadata_document(logical)
        metadata = read_json(metadata_path)
        require(
            isinstance(metadata, dict)
            and metadata.get("checkpoint_format") == CHECKPOINT_FORMAT
            and metadata.get("role") == role,
            f"{role}: checkpoint index metadata differs",
        )
        result[role] = {
            "logical_path": logical.relative_to(output_dir).as_posix(),
            "metadata_path":
                metadata_path.relative_to(output_dir).as_posix(),
            "metadata_sha256": sha256(metadata_path),
            "record_count": metadata["record_count"],
            "full_log": {
                "path": checkpoint_log_path(logical).name,
                "bytes": metadata["committed_bytes"],
                "chain_sha256": metadata["records_chain_sha256"],
                "file_sha256": sha256(checkpoint_log_path(logical)),
            },
            "compact_log": {
                "path": checkpoint_compact_log_path(logical).name,
                "bytes": metadata["compact_committed_bytes"],
                "chain_sha256": metadata["compact_chain_sha256"],
                "file_sha256": sha256(
                    checkpoint_compact_log_path(logical)
                ),
            },
        }
    return result


def raw_hash_manifest(output_dir: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        require(
            not path.is_symlink(),
            f"raw artifact inventory refuses symlink: {path}",
        )
        if (
            not path.is_file()
            or path.name.endswith(".tmp")
            or path.name == "raw-hash-manifest.json"
            or (
                path.name == "manifest.json"
                and path.parent == output_dir
            )
        ):
            continue
        files.append(
            {
                "path": path.relative_to(output_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST,
        "files": files,
        "aggregate_sha256": hashlib.sha256(
            canonical_bytes(files)
        ).hexdigest(),
    }


def write_raw_hash_manifest(output_dir: Path) -> None:
    atomic_write_json(
        output_dir / "raw-hash-manifest.json",
        raw_hash_manifest(output_dir),
    )


TELEMETRY_SEGMENT_INTENT = "fidelity-telemetry-segment-intent-v1"
TELEMETRY_SEGMENT_PREFIX_RE = re.compile(
    r"^(?:block-[0-9]{2}-segment-[0-9]{3}|replay-segment-[0-9]{3})$"
)
FINALIZATION_INTENT = "fidelity-finalization-intent-v1"
FINALIZATION_INTENT_NAME = "finalization-recovery-intent.json"
FINALIZATION_DERIVED_PATHS = frozenset(
    {
        "thermal/task-telemetry-intervals.jsonl",
        "thermal/task-telemetry-join.jsonl",
        "thermal/qualification.json",
        "source-cleanliness.json",
        "promotion-decision.json",
        "records.json",
        "run-state.json",
    }
)
CHECKPOINT_ROLLBACK_PATHS = {
    "warmup": "warmup-checkpoint.json",
    TIMED_ROLE: "timed-checkpoint.json",
    CORRECTNESS_ROLE: "correctness-checkpoint.json",
}


def telemetry_segment_intent_path(prefix: Path) -> Path:
    return prefix.with_name(prefix.name + "-recovery-intent.json")


def begin_telemetry_segment_intent(
    *,
    prefix: Path,
    campaign_policy_digest_value: str,
    checkpoint_counts: dict[str, int],
    capture: TegrastatsCapture | None = None,
) -> Path:
    require(
        TELEMETRY_SEGMENT_PREFIX_RE.fullmatch(prefix.name) is not None
        and set(checkpoint_counts) == set(CHECKPOINT_ROLLBACK_PATHS)
        and all(
            type(value) is int and value >= 0
            for value in checkpoint_counts.values()
        ),
        "telemetry recovery intent is invalid",
    )
    process = capture.process if capture is not None else None
    intent = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": TELEMETRY_SEGMENT_INTENT,
        "status": "active",
        "segment_prefix": prefix.name,
        "campaign_policy_digest": campaign_policy_digest_value,
        "checkpoint_counts_before_segment": checkpoint_counts,
        "collector_pid": process.pid if process is not None else None,
        "started_at_utc": utc_now(),
        "started_at_monotonic_ns": time.monotonic_ns(),
    }
    path = telemetry_segment_intent_path(prefix)
    require(not path.exists(), "telemetry recovery intent already exists")
    atomic_write_bytes_new(path, canonical_bytes(intent) + b"\n")
    return path


def bind_telemetry_segment_intent_capture(
    intent_path: Path, *, capture: TegrastatsCapture
) -> None:
    intent = read_json(intent_path)
    require(
        isinstance(intent, dict)
        and intent.get("record_type") == TELEMETRY_SEGMENT_INTENT
        and intent.get("status") == "active",
        "telemetry recovery intent cannot bind a collector",
    )
    process = capture.process
    bound = {
        **intent,
        "collector_pid": process.pid if process is not None else None,
    }
    atomic_write_json(intent_path, bound)


def complete_telemetry_segment_intent(
    intent_path: Path, *, collector_identity_path: Path
) -> None:
    intent = read_json(intent_path)
    require(
        isinstance(intent, dict)
        and intent.get("record_type") == TELEMETRY_SEGMENT_INTENT
        and intent.get("status") == "active"
        and collector_identity_path.is_file(),
        "telemetry recovery intent cannot be completed",
    )
    completed = {
        **intent,
        "status": "complete",
        "completed_at_utc": utc_now(),
        "collector_identity_sha256": sha256(collector_identity_path),
    }
    atomic_write_json(intent_path, completed)


def _file_recovery_identity(path: Path, output_dir: Path) -> dict[str, Any]:
    require(
        path.is_file()
        and not path.is_symlink()
        and path.is_relative_to(output_dir),
        f"recovery identity path is missing or unsafe: {path}",
    )
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def _checkpoint_metadata_document(path: Path) -> Path:
    value = read_json(path)
    if isinstance(value, dict) and "records" in value:
        return checkpoint_journal_path(path)
    return path


def checkpoint_recovery_snapshot(output_dir: Path) -> dict[str, Any]:
    """Hash-bind every checkpoint byte used by a finalization transaction."""

    snapshot: dict[str, Any] = {}
    for role, relative in CHECKPOINT_ROLLBACK_PATHS.items():
        logical = output_dir / relative
        derived = (
            checkpoint_journal_path(logical),
            checkpoint_log_path(logical),
            checkpoint_compact_log_path(logical),
        )
        if not logical.exists():
            require(
                not any(path.exists() for path in derived),
                f"{role}: checkpoint sidecar exists without logical metadata",
            )
            snapshot[role] = {"present": False}
            continue
        require(
            logical.is_file() and not logical.is_symlink(),
            f"{role}: checkpoint logical metadata is unsafe",
        )
        metadata_path = _checkpoint_metadata_document(logical)
        require(
            metadata_path.is_file() and not metadata_path.is_symlink(),
            f"{role}: checkpoint recovery metadata is absent or unsafe",
        )
        metadata = read_json(metadata_path)
        require(
            isinstance(metadata, dict)
            and metadata.get("checkpoint_format") == CHECKPOINT_FORMAT
            and metadata.get("role") == role
            and type(metadata.get("record_count")) is int
            and metadata["record_count"] >= 0,
            f"{role}: checkpoint recovery metadata differs",
        )
        files = {logical, metadata_path}
        for log_path in (
            checkpoint_log_path(logical),
            checkpoint_compact_log_path(logical),
        ):
            require(
                log_path.is_file() and not log_path.is_symlink(),
                f"{role}: checkpoint recovery log is absent or unsafe",
            )
            files.add(log_path)
        snapshot[role] = {
            "present": True,
            "record_count": metadata["record_count"],
            "files": [
                _file_recovery_identity(path, output_dir)
                for path in sorted(
                    files,
                    key=lambda value: value.relative_to(
                        output_dir
                    ).as_posix(),
                )
            ],
        }
    return snapshot


def finalization_intent_path(output_dir: Path) -> Path:
    return output_dir / FINALIZATION_INTENT_NAME


def begin_finalization_intent(
    output_dir: Path, *, campaign_policy_digest_value: str
) -> Path:
    """Publish the undo record before replacing any derived campaign file."""

    require(
        not (output_dir / "manifest.json").exists(),
        "finalization cannot begin after the final manifest",
    )
    path = finalization_intent_path(output_dir)
    require(not path.exists(), "finalization recovery intent already exists")
    inventory = verify_raw_hash_manifest_local(output_dir)
    intent = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": FINALIZATION_INTENT,
        "status": "active",
        "campaign_policy_digest": campaign_policy_digest_value,
        "base_raw_hash_manifest_sha256": sha256(
            output_dir / "raw-hash-manifest.json"
        ),
        "base_raw_inventory_aggregate_sha256":
            inventory["aggregate_sha256"],
        "checkpoint_snapshot": checkpoint_recovery_snapshot(output_dir),
        "derived_paths": sorted(FINALIZATION_DERIVED_PATHS),
        "started_at_utc": utc_now(),
        "started_at_monotonic_ns": time.monotonic_ns(),
    }
    atomic_write_bytes_new(path, canonical_bytes(intent) + b"\n")
    return path


def complete_finalization_intent(intent_path: Path) -> None:
    intent = read_json(intent_path)
    require(
        isinstance(intent, dict)
        and intent.get("record_type") == FINALIZATION_INTENT
        and intent.get("status") == "active",
        "finalization recovery intent cannot be completed",
    )
    atomic_write_json(
        intent_path,
        {
            **intent,
            "status": "complete",
            "completed_at_utc": utc_now(),
        },
    )


def _checkpoint_log_prefix_state(
    path: Path,
    *,
    expected_count: int,
    expected_bytes: int,
    expected_chain: str,
    target_count: int,
    role: str,
) -> tuple[int, str]:
    require(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size >= expected_bytes
        and 0 <= target_count <= expected_count,
        f"{role}: checkpoint rollback log is invalid",
    )
    chain = CHECKPOINT_CHAIN_GENESIS
    consumed = 0
    target_bytes = 0
    target_chain = CHECKPOINT_CHAIN_GENESIS
    with path.open("rb") as stream:
        for index in range(expected_count):
            line = stream.readline(expected_bytes - consumed)
            require(
                line.endswith(b"\n"),
                f"{role}: checkpoint rollback found a torn record",
            )
            value = decode_json_bytes(
                line[:-1], f"{path}:rollback:{index + 1}"
            )
            require(
                canonical_bytes(value) + b"\n" == line,
                f"{role}: checkpoint rollback found noncanonical JSONL",
            )
            consumed += len(line)
            chain = _checkpoint_chain_extend(chain, line)
            if index + 1 == target_count:
                target_bytes = consumed
                target_chain = chain
        require(
            consumed == expected_bytes and chain == expected_chain,
            f"{role}: checkpoint rollback source seal differs",
        )
    return target_bytes, target_chain


def rollback_checkpoint_to_count(
    path: Path, *, target_count: int, role: str
) -> None:
    require(
        path.is_file() and not path.is_symlink(),
        f"{role}: rollback checkpoint is absent",
    )
    metadata_path = _checkpoint_metadata_document(path)
    require(
        metadata_path.is_file(),
        f"{role}: rollback checkpoint journal is absent",
    )
    metadata = read_json(metadata_path)
    require(
        isinstance(metadata, dict)
        and metadata.get("checkpoint_format") == CHECKPOINT_FORMAT
        and metadata.get("role") == role,
        f"{role}: rollback checkpoint metadata differs",
    )
    current_count = integer(
        metadata.get("record_count"), f"{role}: checkpoint count"
    )
    require(
        target_count <= current_count,
        f"{role}: rollback target exceeds checkpoint count",
    )
    if target_count == current_count:
        for log_path, committed_key in (
            (checkpoint_log_path(path), "committed_bytes"),
            (
                checkpoint_compact_log_path(path),
                "compact_committed_bytes",
            ),
        ):
            committed = int(metadata[committed_key])
            if log_path.stat().st_size > committed:
                _quarantine_checkpoint_tail(
                    log_path,
                    committed_bytes=committed,
                    role=role,
                )
        return
    full_bytes, full_chain = _checkpoint_log_prefix_state(
        checkpoint_log_path(path),
        expected_count=current_count,
        expected_bytes=int(metadata["committed_bytes"]),
        expected_chain=str(metadata["records_chain_sha256"]),
        target_count=target_count,
        role=role,
    )
    compact_bytes, compact_chain = _checkpoint_log_prefix_state(
        checkpoint_compact_log_path(path),
        expected_count=current_count,
        expected_bytes=int(metadata["compact_committed_bytes"]),
        expected_chain=str(metadata["compact_chain_sha256"]),
        target_count=target_count,
        role=role,
    )
    reduced = {
        **metadata,
        "record_count": target_count,
        "committed_bytes": full_bytes,
        "records_chain_sha256": full_chain,
        "compact_committed_bytes": compact_bytes,
        "compact_chain_sha256": compact_chain,
    }
    atomic_write_json(metadata_path, reduced)
    for log_path, committed in (
        (checkpoint_log_path(path), full_bytes),
        (checkpoint_compact_log_path(path), compact_bytes),
    ):
        if log_path.stat().st_size > committed:
            _quarantine_checkpoint_tail(
                log_path, committed_bytes=committed, role=role
            )


def _validate_segment_intent(
    path: Path, *, campaign_policy_digest_value: str
) -> dict[str, Any]:
    value = read_json(path)
    counts = value.get("checkpoint_counts_before_segment")
    prefix = value.get("segment_prefix")
    require(
        isinstance(value, dict)
        and value.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and value.get("record_type") == TELEMETRY_SEGMENT_INTENT
        and value.get("status") in {"active", "complete"}
        and isinstance(prefix, str)
        and TELEMETRY_SEGMENT_PREFIX_RE.fullmatch(prefix) is not None
        and path.name == f"{prefix}-recovery-intent.json"
        and value.get("campaign_policy_digest")
        == campaign_policy_digest_value
        and isinstance(counts, dict)
        and set(counts) == set(CHECKPOINT_ROLLBACK_PATHS)
        and all(type(item) is int and item >= 0 for item in counts.values()),
        "telemetry segment recovery intent differs",
    )
    return value


def _raw_inventory_entry_map(output_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = output_dir / "raw-hash-manifest.json"
    require(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        "resume raw inventory is missing or unsafe",
    )
    manifest = read_json(manifest_path)
    entries = manifest.get("files") if isinstance(manifest, dict) else None
    require(
        isinstance(manifest, dict)
        and set(manifest)
        == {
            "schema_version",
            "algorithm",
            "scope",
            "files",
            "aggregate_sha256",
        }
        and manifest.get("schema_version") == 1
        and manifest.get("algorithm") == "sha256"
        and manifest.get("scope")
        in {
            RAW_INVENTORY_SCOPE_LEGACY,
            RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST,
        }
        and isinstance(entries, list)
        and manifest.get("aggregate_sha256")
        == hashlib.sha256(canonical_bytes(entries)).hexdigest(),
        "resume raw inventory is invalid",
    )
    expected: dict[str, dict[str, Any]] = {}
    for item in entries:
        require(
            isinstance(item, dict)
            and set(item) == {"path", "bytes", "sha256"}
            and isinstance(item.get("path"), str)
            and item["path"]
            and item["path"] not in expected
            and type(item.get("bytes")) is int
            and item["bytes"] >= 0
            and re.fullmatch(
                r"[0-9a-f]{64}", str(item.get("sha256"))
            )
            is not None,
            "resume raw inventory entry differs",
        )
        relative = Path(item["path"])
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "resume raw inventory path is unsafe",
        )
        expected[item["path"]] = item
    return expected


def _raw_inventory_binds_file(
    output_dir: Path,
    path: Path,
    *,
    expected: dict[str, dict[str, Any]] | None = None,
) -> bool:
    entries = (
        _raw_inventory_entry_map(output_dir)
        if expected is None
        else expected
    )
    relative = path.relative_to(output_dir).as_posix()
    entry = entries.get(relative)
    return (
        isinstance(entry, dict)
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_size == entry.get("bytes")
        and sha256(path) == entry.get("sha256")
    )


def _validate_finalization_intent(
    path: Path, *, campaign_policy_digest_value: str
) -> dict[str, Any]:
    value = read_json(path)
    require(
        isinstance(value, dict)
        and value.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and value.get("record_type") == FINALIZATION_INTENT
        and value.get("status") in {"active", "complete"}
        and value.get("campaign_policy_digest")
        == campaign_policy_digest_value
        and re.fullmatch(
            r"[0-9a-f]{64}",
            str(value.get("base_raw_hash_manifest_sha256")),
        )
        is not None
        and re.fullmatch(
            r"[0-9a-f]{64}",
            str(value.get("base_raw_inventory_aggregate_sha256")),
        )
        is not None
        and value.get("derived_paths")
        == sorted(FINALIZATION_DERIVED_PATHS)
        and isinstance(value.get("checkpoint_snapshot"), dict)
        and set(value["checkpoint_snapshot"])
        == set(CHECKPOINT_ROLLBACK_PATHS),
        "finalization recovery intent differs",
    )
    return value


def _resume_mutable_path(
    relative: str,
    *,
    active_prefixes: set[str],
    finalization_paths: set[str] | None = None,
    checkpoints_mutable: bool = True,
) -> bool:
    if finalization_paths is not None and relative in finalization_paths:
        return True
    name = Path(relative).name
    if relative in {
        "failure-checkpoint.json",
        "warmup-checkpoint.json",
        "timed-checkpoint.json",
        "correctness-checkpoint.json",
        "warmup-checkpoint.journal.json",
        "timed-checkpoint.journal.json",
        "correctness-checkpoint.journal.json",
        "warmup-checkpoint.records.jsonl",
        "timed-checkpoint.records.jsonl",
        "correctness-checkpoint.records.jsonl",
        "warmup-checkpoint.compact.jsonl",
        "timed-checkpoint.compact.jsonl",
        "correctness-checkpoint.compact.jsonl",
    }:
        return checkpoints_mutable
    if name.startswith(".") and name.endswith(".tmp"):
        return True
    return any(
        relative.startswith(f"thermal/{prefix}-")
        for prefix in active_prefixes
    )


def _verify_resume_immutable_inventory(
    output_dir: Path,
    *,
    active_prefixes: set[str],
    finalization_paths: set[str] | None = None,
    checkpoints_mutable: bool = True,
) -> None:
    expected = _raw_inventory_entry_map(output_dir)
    actual = {
        path.relative_to(output_dir).as_posix(): path
        for path in output_dir.rglob("*")
        if path.is_file() and path.name != "raw-hash-manifest.json"
    }
    for relative in set(expected) | set(actual):
        if _resume_mutable_path(
            relative,
            active_prefixes=active_prefixes,
            finalization_paths=finalization_paths,
            checkpoints_mutable=checkpoints_mutable,
        ):
            continue
        entry = expected.get(relative)
        path = actual.get(relative)
        require(
            isinstance(entry, dict)
            and path is not None
            and path.stat().st_size == entry.get("bytes")
            and sha256(path) == entry.get("sha256"),
            f"resume immutable raw artifact differs: {relative}",
        )


def _quarantine_path(
    source: Path, *, output_dir: Path, category: str
) -> dict[str, Any]:
    relative = source.relative_to(output_dir)
    destination = (
        output_dir
        / "recovery"
        / category
        / relative
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), "recovery quarantine collision")
    identity = {
        "source_path": relative.as_posix(),
        "bytes": source.stat().st_size,
        "sha256": sha256(source),
        "quarantine_path": destination.relative_to(output_dir).as_posix(),
    }
    os.replace(source, destination)
    _fsync_directory(source.parent)
    _fsync_directory(destination.parent)
    return identity


def _stop_orphaned_segment_collector(intent: dict[str, Any]) -> str:
    pid = intent.get("collector_pid")
    if type(pid) is not int or pid <= 0:
        return "no_recorded_process"
    proc = Path("/proc") / str(pid)
    if not proc.exists():
        return "already_exited"
    try:
        command = (proc / "cmdline").read_bytes().split(b"\0")
        owner = (proc / "status").read_text(encoding="utf-8")
        uid_match = re.search(r"^Uid:\s+([0-9]+)", owner, re.MULTILINE)
        trusted = (
            command[:3]
            == [
                str(TRUSTED_TEGRSTATS).encode("utf-8"),
                b"--interval",
                str(TELEMETRY_INTERVAL_MS).encode("ascii"),
            ]
            and uid_match is not None
            and int(uid_match.group(1)) == os.geteuid()
            and os.getpgid(pid) == pid
        )
    except (OSError, UnicodeError, ProcessLookupError):
        return "already_exited"
    if not trusted:
        return "pid_reused_or_identity_mismatch"
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(40):
            if not proc.exists():
                return "terminated"
            time.sleep(0.05)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return "terminated"
    return "killed"


def _remove_published_manifest_hardlink_temporaries(
    output_dir: Path, temporaries: list[Path]
) -> list[Path]:
    """Remove only stale temp names that are the published manifest inode.

    ``atomic_write_bytes_new`` uses a no-clobber hard link before removing its
    private temporary name.  A kill between those two operations leaves a
    complete ``manifest.json`` and a second name for the same inode.  Such a
    name contains no uncommitted bytes and is safe to unlink after an exact
    inode check; every other temporary remains a recovery error.
    """

    manifest = output_dir / "manifest.json"
    require(
        manifest.is_file() and not manifest.is_symlink(),
        "sealed campaign manifest is missing or unsafe",
    )
    manifest_stat = manifest.stat(follow_symlinks=False)
    residual: list[Path] = []
    removed_parent_directories: set[Path] = set()
    for temporary in temporaries:
        expected_name = (
            temporary.parent == output_dir
            and temporary.name.startswith(".manifest.json.")
            and temporary.name.endswith(".tmp")
        )
        if (
            expected_name
            and temporary.is_file()
            and not temporary.is_symlink()
        ):
            temporary_stat = temporary.stat(follow_symlinks=False)
            if (
                temporary_stat.st_dev == manifest_stat.st_dev
                and temporary_stat.st_ino == manifest_stat.st_ino
            ):
                temporary.unlink()
                removed_parent_directories.add(temporary.parent)
                continue
        residual.append(temporary)
    for parent in sorted(removed_parent_directories):
        _fsync_directory(parent)
    return residual


def recover_interrupted_campaign(
    output_dir: Path, *, campaign_policy_digest_value: str
) -> dict[str, Any]:
    raw_manifest_path = output_dir / "raw-hash-manifest.json"
    if not raw_manifest_path.exists():
        regular_files = [
            path
            for path in output_dir.rglob("*")
            if path.is_file()
        ]
        require(
            not regular_files,
            "resume raw inventory is absent from a nonempty campaign",
        )
        write_raw_hash_manifest(output_dir)
        verify_raw_hash_manifest_local(output_dir)
        return {
            "status": "bootstrapped_empty_inventory",
            "recovered_segments": 0,
        }
    inventory_entries = _raw_inventory_entry_map(output_dir)
    intent_paths = sorted(
        (output_dir / "thermal").glob("*-recovery-intent.json")
    )
    intents = [
        (
            path,
            _validate_segment_intent(
                path,
                campaign_policy_digest_value=
                    campaign_policy_digest_value,
            ),
        )
        for path in intent_paths
    ]
    active = [
        (path, value)
        for path, value in intents
        if value["status"] == "active"
    ]
    # A segment becomes durable only when the subsequent raw inventory binds
    # its completed intent.  A kill after intent completion but before that
    # inventory commit is conservatively replayed from the pre-segment counts.
    completed_uncommitted = [
        (path, value)
        for path, value in intents
        if value["status"] == "complete"
        and not _raw_inventory_binds_file(
            output_dir, path, expected=inventory_entries
        )
    ]
    recoverable_segments = [*active, *completed_uncommitted]
    finalization_path = finalization_intent_path(output_dir)
    finalization = (
        _validate_finalization_intent(
            finalization_path,
            campaign_policy_digest_value=
                campaign_policy_digest_value,
        )
        if finalization_path.exists()
        else None
    )
    temporaries = sorted(
        path
        for path in output_dir.rglob("*.tmp")
        if path.is_file()
    )
    if (output_dir / "manifest.json").is_file():
        temporaries = _remove_published_manifest_hardlink_temporaries(
            output_dir, temporaries
        )
        require(
            not recoverable_segments
            and not temporaries
            and (
                finalization is None
                or finalization.get("status") == "complete"
            ),
            "sealed campaign contains an active recovery transaction",
        )
        verify_raw_hash_manifest_local(output_dir)
        return {"status": "clean", "recovered_segments": 0}

    if finalization is not None:
        require(
            not recoverable_segments,
            "finalization and telemetry recovery transactions overlap",
        )
        inventory_is_current = True
        try:
            verify_raw_hash_manifest_local(output_dir)
        except ValueError:
            inventory_is_current = False
        if not inventory_is_current:
            require(
                sha256(raw_manifest_path)
                == finalization["base_raw_hash_manifest_sha256"],
                "finalization base raw inventory differs",
            )
        mutable_finalization = {
            *FINALIZATION_DERIVED_PATHS,
            FINALIZATION_INTENT_NAME,
        }
        _verify_resume_immutable_inventory(
            output_dir,
            active_prefixes=set(),
            finalization_paths=mutable_finalization,
            checkpoints_mutable=False,
        )
        require(
            checkpoint_recovery_snapshot(output_dir)
            == finalization["checkpoint_snapshot"],
            "finalization checkpoint snapshot differs",
        )
        quarantined = []
        finalization_category = (
            f"finalization/{value_digest(finalization)}"
        )
        for relative in sorted(FINALIZATION_DERIVED_PATHS):
            source = output_dir / relative
            if source.is_file():
                quarantined.append(
                    _quarantine_path(
                        source,
                        output_dir=output_dir,
                        category=finalization_category,
                    )
                )
        quarantined.append(
            _quarantine_path(
                finalization_path,
                output_dir=output_dir,
                category=finalization_category,
            )
        )
        for source in temporaries:
            if source.exists():
                quarantined.append(
                    _quarantine_path(
                        source,
                        output_dir=output_dir,
                        category="temporary-files",
                    )
                )
        event = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "record_type": "fidelity-crash-recovery-v1",
            "recovered_at_utc": utc_now(),
            "campaign_policy_digest":
                campaign_policy_digest_value,
            "segments": [],
            "finalization": {
                "status_before_recovery": finalization["status"],
                "quarantined_files": quarantined,
            },
        }
        event_path = (
            output_dir
            / "recovery"
            / "events"
            / f"recovery-{value_digest(event)}.json"
        )
        atomic_write_bytes_new(
            event_path, canonical_bytes(event) + b"\n"
        )
        write_raw_hash_manifest(output_dir)
        verify_raw_hash_manifest_local(output_dir)
        return {
            "status": "recovered",
            "recovered_segments": 0,
            "recovered_finalization": True,
        }

    if not recoverable_segments and not temporaries:
        try:
            verify_raw_hash_manifest_local(output_dir)
        except ValueError:
            migrations = _retry_safe_legacy_migration_candidates(
                output_dir,
                campaign_policy_digest_value=
                    campaign_policy_digest_value,
            )
            require(
                migrations,
                "raw inventory differs without a recoverable transaction",
            )
            mutable_sidecars = {
                path.relative_to(output_dir).as_posix()
                for logical in migrations
                for path in (
                    checkpoint_journal_path(logical),
                    checkpoint_log_path(logical),
                    checkpoint_compact_log_path(logical),
                )
                if path.exists()
            }
            _verify_resume_immutable_inventory(
                output_dir,
                active_prefixes=set(),
                finalization_paths=mutable_sidecars,
                checkpoints_mutable=False,
            )
            for logical in migrations:
                require(
                    _raw_inventory_binds_file(
                        output_dir,
                        logical,
                        expected=inventory_entries,
                    ),
                    "legacy checkpoint envelope is not inventory-bound",
                )
            write_raw_hash_manifest(output_dir)
            verify_raw_hash_manifest_local(output_dir)
            return {
                "status": "recovered",
                "recovered_segments": 0,
                "recovered_legacy_migrations": len(migrations),
            }
        return {"status": "clean", "recovered_segments": 0}

    prefixes = {
        str(value["segment_prefix"])
        for _, value in recoverable_segments
    }
    _verify_resume_immutable_inventory(
        output_dir, active_prefixes=prefixes
    )
    events: list[dict[str, Any]] = []
    for intent_path, intent in recoverable_segments:
        collector_recovery = (
            _stop_orphaned_segment_collector(intent)
            if intent["status"] == "active"
            else "completed_before_inventory_commit"
        )
        counts = intent["checkpoint_counts_before_segment"]
        for role, relative in CHECKPOINT_ROLLBACK_PATHS.items():
            checkpoint = output_dir / relative
            if checkpoint.exists():
                rollback_checkpoint_to_count(
                    checkpoint,
                    target_count=int(counts[role]),
                    role=role,
                )
            else:
                require(
                    counts[role] == 0,
                    f"{role}: absent checkpoint has nonzero rollback target",
                )
        prefix = str(intent["segment_prefix"])
        quarantined = []
        for source in sorted(
            (output_dir / "thermal").glob(f"{prefix}-*")
        ):
            if source.is_file():
                quarantined.append(
                    _quarantine_path(
                        source,
                        output_dir=output_dir,
                        category=f"segments/{prefix}",
                    )
                )
        events.append(
            {
                "segment_prefix": prefix,
                "intent_status_before_recovery": intent["status"],
                "collector_recovery": collector_recovery,
                "checkpoint_counts_restored": counts,
                "quarantined_files": quarantined,
            }
        )
    for source in temporaries:
        if source.exists():
            _quarantine_path(
                source,
                output_dir=output_dir,
                category="temporary-files",
            )
    event = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": "fidelity-crash-recovery-v1",
        "recovered_at_utc": utc_now(),
        "campaign_policy_digest": campaign_policy_digest_value,
        "segments": events,
    }
    event_path = (
        output_dir
        / "recovery"
        / "events"
        / f"recovery-{value_digest(event)}.json"
    )
    atomic_write_bytes_new(event_path, canonical_bytes(event) + b"\n")
    write_raw_hash_manifest(output_dir)
    verify_raw_hash_manifest_local(output_dir)
    return {"status": "recovered", "recovered_segments": len(events)}


def execution_policy_inventory(
    items: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    inventory: set[
        tuple[str, str, int, str, str, str | None, str | None]
    ] = set()
    for item in items:
        variant = item.get("variant")
        role = item.get("role")
        record = item.get("record")
        require(
            isinstance(variant, str)
            and isinstance(role, str)
            and isinstance(record, dict),
            "execution policy inventory item is invalid",
        )
        block_bits = record.get("block_bits")
        digest = record.get("execution_policy_digest")
        scope = record.get("execution_policy_digest_scope")
        publication = record.get("approximation_publication_mode")
        deletion_authority = record.get(
            "approximation_deletion_authority"
        )
        require(
            isinstance(block_bits, int)
            and not isinstance(block_bits, bool)
            and block_bits >= 0
            and isinstance(digest, str)
            and SHA256_RE.fullmatch(digest) is not None
            and scope
            in {
                EXECUTION_POLICY_DIGEST_SCOPE_V1,
                EXECUTION_POLICY_DIGEST_SCOPE_V2,
            }
            and (
                (
                    scope == EXECUTION_POLICY_DIGEST_SCOPE_V2
                    and publication == APPROXIMATION_PUBLICATION_COMMIT
                    and deletion_authority
                    in {
                        APPROXIMATION_DELETION_AUTHORITY_COMMIT,
                        "none_exact_contract",
                    }
                )
                or (
                    scope == EXECUTION_POLICY_DIGEST_SCOPE_V1
                    and publication is None
                    and deletion_authority is None
                )
            ),
            "execution policy inventory record is invalid",
        )
        inventory.add(
            (
                variant,
                role,
                block_bits,
                digest,
                scope,
                publication,
                deletion_authority,
            )
        )
    return [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "execution_policy_digest": digest,
            "execution_policy_digest_scope": scope,
            "approximation_publication_mode": publication,
            "approximation_deletion_authority": deletion_authority,
        }
        for (
            variant,
            role,
            block_bits,
            digest,
            scope,
            publication,
            deletion_authority,
        ) in sorted(
            inventory,
            key=lambda value: tuple(
                "" if item is None else str(item) for item in value
            ),
        )
    ]


def execution_policy_binding_digest(
    policy_digest: str, inventory: list[dict[str, Any]]
) -> str:
    return "sha256:" + hashlib.sha256(
        canonical_bytes(
            {
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "execution_policy_digest_inventory": inventory,
            }
        )
    ).hexdigest()


def _telemetry_segment(output_dir: Path, block: int) -> int:
    indexes: list[int] = []
    pattern = re.compile(
        rf"block-{block:02d}-segment-(\d+)-telemetry\.jsonl$"
    )
    for path in (output_dir / "thermal").glob(
        f"block-{block:02d}-segment-*-telemetry.jsonl"
    ):
        match = pattern.fullmatch(path.name)
        if match is not None:
            indexes.append(int(match.group(1)))
    return 0 if not indexes else max(indexes) + 1


def start_hardened_telemetry_capture(
    *,
    prefix: Path,
    interval_ms: int,
    thermal_epoch: int,
) -> tuple[TegrastatsCapture, dict[str, Any]]:
    require(
        interval_ms == TELEMETRY_INTERVAL_MS,
        "hardened telemetry interval must be exactly 200 ms",
    )
    before = trusted_tegrastats_identity()
    capture = TegrastatsCapture.start(
        raw_path=prefix.with_name(prefix.name + "-tegrastats.log"),
        parsed_path=prefix.with_name(prefix.name + "-telemetry.jsonl"),
        interval_ms=interval_ms,
        thermal_epoch=thermal_epoch,
        executable=str(TRUSTED_TEGRSTATS),
        sysfs_root=Path("/sys"),
    )
    if capture.unavailable:
        capture.stop()
        raise ValueError(
            "trusted /usr/bin/tegrastats collector is unavailable"
        )
    return capture, before


def start_bound_hardened_telemetry_capture(
    *,
    intent_path: Path,
    prefix: Path,
    interval_ms: int,
    thermal_epoch: int,
) -> tuple[TegrastatsCapture, dict[str, Any]]:
    """Start and bind a collector without leaking it on a bind exception."""

    capture: TegrastatsCapture | None = None
    try:
        capture, before = start_hardened_telemetry_capture(
            prefix=prefix,
            interval_ms=interval_ms,
            thermal_epoch=thermal_epoch,
        )
        bind_telemetry_segment_intent_capture(
            intent_path,
            capture=capture,
        )
        return capture, before
    except BaseException as error:
        if capture is not None:
            try:
                capture.stop()
            except BaseException as cleanup_error:
                error.add_note(
                    "collector cleanup after bind failure also failed: "
                    f"{cleanup_error}"
                )
        raise


def stop_hardened_telemetry_capture(
    *,
    capture: TegrastatsCapture,
    before: dict[str, Any],
    prefix: Path,
) -> dict[str, Any]:
    capture.stop()
    after = trusted_tegrastats_identity()
    record = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "record_type": "trusted_tegrastats_identity_v1",
        "before": before,
        "after": after,
        "stable": before == after,
        "trusted_absolute_identity": (
            before.get("requested_path") == str(TRUSTED_TEGRSTATS)
            and before.get("resolved_path") == str(TRUSTED_TEGRSTATS)
            and before.get("uid") == 0
            and int(before.get("mode", 0)) & 0o022 == 0
        ),
    }
    require(
        record["stable"] is True
        and record["trusted_absolute_identity"] is True,
        "tegrastats identity changed during capture",
    )
    path = prefix.with_name(prefix.name + "-collector-identity.json")
    atomic_write_bytes_new(path, canonical_bytes(record) + b"\n")
    return record


def _collector_identity_records(output_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(
        (output_dir / "thermal").glob("*-collector-identity.json")
    ):
        value = read_json(path)
        require(
            isinstance(value, dict)
            and value.get("stable") is True
            and value.get("trusted_absolute_identity") is True,
            f"collector identity is invalid: {path}",
        )
        records.append(value)
    return records


def validate_telemetry_samples(
    samples: list[dict[str, Any]],
) -> None:
    require(samples, "telemetry sample set is empty")
    for index, sample in enumerate(samples):
        require(
            sample.get("record_type") == "tegrastats_sample"
            and sample.get("sample_index") is not None
            and isinstance(
                sample.get("captured_at_monotonic_ns"), int
            )
            and not isinstance(
                sample.get("captured_at_monotonic_ns"), bool
            ),
            f"telemetry sample {index} is malformed",
        )
        sysfs = sample.get("jetson_sysfs_observation")
        require(
            isinstance(sysfs, dict)
            and sysfs.get("source_status") == "complete"
            and sysfs.get("missing_clock_fields") == [],
            f"telemetry sample {index} lacks merged sysfs evidence",
        )


def verify_telemetry_raw_bindings(output_dir: Path) -> None:
    paths = sorted(
        (output_dir / "thermal").glob("*-telemetry.jsonl")
    )
    require(paths, "telemetry segment inventory is empty")
    for parsed_path in paths:
        prefix = parsed_path.name.removesuffix("-telemetry.jsonl")
        raw_path = parsed_path.with_name(prefix + "-tegrastats.log")
        require(
            raw_path.is_file() and not raw_path.is_symlink(),
            f"telemetry raw segment is missing: {prefix}",
        )
        parsed = load_jsonl(parsed_path)
        try:
            raw_lines = raw_path.read_text(
                encoding="utf-8"
            ).splitlines()
        except UnicodeError as error:
            raise ValueError(
                f"telemetry raw segment is not UTF-8: {prefix}"
            ) from error
        require(
            parsed
            and len(parsed) == len(raw_lines),
            f"telemetry raw/parsed cardinality differs: {prefix}",
        )
        for index, (record, raw_envelope) in enumerate(
            zip(parsed, raw_lines)
        ):
            fields = raw_envelope.split("\t", 2)
            require(
                len(fields) == 3,
                f"telemetry raw envelope is malformed: {prefix}",
            )
            timestamp, monotonic_value, raw_line = fields
            try:
                monotonic_ns = int(monotonic_value, 10)
            except ValueError as error:
                raise ValueError(
                    f"telemetry raw monotonic clock is invalid: {prefix}"
                ) from error
            require(
                record.get("record_type") == "tegrastats_sample"
                and record.get("sample_index") == index
                and record.get("captured_at_utc") == timestamp
                and record.get("captured_at_monotonic_ns")
                == monotonic_ns
                and record.get("raw_line_sha256")
                == sha256_bytes(raw_line.encode("utf-8")),
                f"telemetry raw/parsed seal differs: {prefix}/{index}",
            )


def build_task_intervals(
    warmups: list[dict[str, Any]],
    timed: list[dict[str, Any]],
    correctness: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    for role, items, identifier in (
        ("warmup", warmups, "task_id"),
        (TIMED_ROLE, timed, "task_id"),
        (CORRECTNESS_ROLE, correctness, "replay_id"),
    ):
        for item in items:
            invocation = item.get("invocation")
            require(
                isinstance(invocation, dict),
                f"{role}: invocation interval is missing",
            )
            task_id = (
                str(item[identifier])
                if role != CORRECTNESS_ROLE
                else f"replay:{item[identifier]}"
            )
            intervals.append(
                {
                    "task_id": task_id,
                    "role": role,
                    "qualification_required": role
                    in {TIMED_ROLE, CORRECTNESS_ROLE},
                    "thermal_epoch": (
                        int(item["thermal_block"])
                        if role != CORRECTNESS_ROLE
                        else REPLAY_THERMAL_EPOCH
                    ),
                    "started_at_utc": invocation["started_at_utc"],
                    "completed_at_utc": invocation["completed_at_utc"],
                    "started_at_monotonic_ns": invocation[
                        "started_at_monotonic_ns"
                    ],
                    "completed_at_monotonic_ns": invocation[
                        "completed_at_monotonic_ns"
                    ],
                }
            )
    identifiers = [str(item["task_id"]) for item in intervals]
    require(
        len(identifiers) == len(set(identifiers)),
        "task telemetry interval identifiers collide",
    )
    return intervals


def join_intervals_with_roles(
    intervals: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    *,
    interval_ms: int,
    require_complete_roles: bool = True,
) -> list[dict[str, Any]]:
    joined = join_tasks_to_samples(
        intervals,
        samples,
        sampling_interval_ms=interval_ms,
    )
    metadata = {
        str(item["task_id"]): {
            "role": item["role"],
            "qualification_required": item["qualification_required"],
        }
        for item in intervals
    }
    result: list[dict[str, Any]] = []
    for item in joined:
        task = metadata[str(item["task_id"])]
        result.append({**item, **task})
    required = [
        item for item in result if item["qualification_required"] is True
    ]
    if require_complete_roles:
        require(
            required
            and {
                str(item["role"]) for item in required
            }
            == {TIMED_ROLE, CORRECTNESS_ROLE}
            and all(
                item.get("telemetry_join_status") == "covered"
                for item in required
            ),
            "measured/replay telemetry join is incomplete",
        )
    return result


def derive_hardware_qualification(
    *,
    profile: dict[str, Any],
    samples: list[dict[str, Any]],
    joins: list[dict[str, Any]],
    preflight: dict[str, Any],
    preflight_records: list[dict[str, Any]],
    collector_identities: list[dict[str, Any]],
    expected_collector_identity: dict[str, Any] | None = None,
    expected_collector_segments: int | None = None,
) -> dict[str, Any]:
    required_joins = [
        item for item in joins if item["qualification_required"] is True
    ]
    engine = evaluate_claim_qualification(
        profile,
        operator_lock_asserted=preflight.get("status") == "PASS",
        samples=samples,
        task_joins=required_joins,
        clock_preflight_records=preflight_records,
    )
    wrapper_reasons: list[str] = []
    if preflight.get("status") != "PASS":
        wrapper_reasons.append("sealed_preflight_missing_or_invalid")
    if not collector_identities:
        wrapper_reasons.append("collector_identity_missing")
    if any(
        item.get("stable") is not True
        or item.get("trusted_absolute_identity") is not True
        for item in collector_identities
    ):
        wrapper_reasons.append("collector_identity_untrusted_or_unstable")
    if expected_collector_identity is not None and any(
        item.get("before") != expected_collector_identity
        or item.get("after") != expected_collector_identity
        for item in collector_identities
    ):
        wrapper_reasons.append(
            "collector_identity_differs_from_provenance"
        )
    if (
        expected_collector_segments is not None
        and len(collector_identities) != expected_collector_segments
    ):
        wrapper_reasons.append(
            "collector_identity_segment_inventory_incomplete"
        )
    if any(
        item.get("telemetry_join_status") != "covered"
        for item in required_joins
    ):
        wrapper_reasons.append("required_task_telemetry_join_incomplete")
    roles = {str(item["role"]) for item in required_joins}
    if roles != {TIMED_ROLE, CORRECTNESS_ROLE}:
        wrapper_reasons.append("required_telemetry_role_missing")
    reasons = list(dict.fromkeys([*engine["reasons"], *wrapper_reasons]))
    return {
        "status": "PASS" if not reasons else "FAIL",
        "qualification": (
            "claim_qualified" if not reasons else "exploratory_only"
        ),
        "reasons": reasons,
        "engine": engine,
        "required_task_joins": len(required_joins),
        "covered_roles": sorted(roles),
        "collector_segments": len(collector_identities),
        "preflight_status": preflight.get("status"),
        "hardware_qualification_independent_of_source": True,
    }


def derive_promotion_decision(
    *,
    production: bool,
    hardware: dict[str, Any],
    source: dict[str, Any],
    complete_timed: bool,
    complete_replay: bool,
    failures: list[dict[str, Any]],
) -> dict[str, Any]:
    checks = {
        "production_mode": production,
        "hardware_qualification_pass": hardware.get("status") == "PASS",
        "source_clean": source.get("clean") is True,
        "timed_complete": complete_timed,
        "correctness_replay_complete": complete_replay,
        "no_failed_cells": not failures,
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return {
        "paper_promotion_eligible": not reasons,
        "checks": checks,
        "reasons": reasons,
        "hardware_qualification_is_independent": True,
        "dirty_source_never_relabels_hardware": True,
    }


def _failure(
    output_dir: Path,
    failures: list[dict[str, Any]],
    *,
    identity: dict[str, Any],
    role: str,
    error: BaseException,
    campaign_policy_digest_value: str,
) -> None:
    evidence = error.evidence if isinstance(error, InvocationError) else {}
    failures.append(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": campaign_policy_digest_value,
            "captured_at": utc_now(),
            "role": role,
            "identity": identity,
            "error_type": type(error).__name__,
            "error": str(error),
            "invocation_evidence": evidence,
        }
    )
    atomic_write_json(
        output_dir / "failure-checkpoint.json",
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": campaign_policy_digest_value,
            "records": failures,
        },
    )
    write_raw_hash_manifest(output_dir)


def _run_task(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    workloads: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    task: dict[str, Any],
    *,
    role: str,
    campaign_policy_digest_value: str,
) -> dict[str, Any]:
    record, metrics, invocation = invoke(
        runner,
        platform,
        config,
        workloads[str(task["workload"])],
        variants[str(task["variant"])],
        task,
        role=role,
    )
    identity_field = "task_id" if role == TIMED_ROLE else "replay_id"
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": campaign_policy_digest_value,
        **task,
        identity_field: task[identity_field],
        "role": role,
        "record": record,
        "metrics": metrics,
        "invocation": invocation,
    }


def _load_telemetry(output_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(
        (output_dir / "thermal").glob("*-telemetry.jsonl")
    ):
        records.extend(load_jsonl(path))
    return records


def verify_raw_hash_manifest_local(
    output_dir: Path,
) -> dict[str, Any]:
    path = output_dir / "raw-hash-manifest.json"
    require(path.is_file() and not path.is_symlink(), "raw inventory missing")
    envelope = read_json(path)
    require(
        isinstance(envelope, dict)
        and set(envelope)
        == {
            "schema_version",
            "algorithm",
            "scope",
            "files",
            "aggregate_sha256",
        }
        and envelope.get("schema_version") == 1
        and envelope.get("algorithm") == "sha256"
        and envelope.get("scope")
        in {
            RAW_INVENTORY_SCOPE_LEGACY,
            RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST,
        },
        "raw inventory schema differs",
    )
    entries = envelope.get("files")
    require(isinstance(entries, list), "raw inventory entries missing")
    expected_paths: set[str] = set()
    for candidate in output_dir.rglob("*"):
        require(
            not candidate.is_symlink(),
            f"sealed campaign contains symlink: {candidate}",
        )
        require(
            not (
                candidate.is_file()
                and candidate.name.endswith(".tmp")
            ),
            f"sealed campaign contains temporary file: {candidate}",
        )
        if candidate.is_file() and candidate.name != "raw-hash-manifest.json":
            if (
                envelope["scope"]
                == RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
                and candidate.name == "manifest.json"
                and candidate.parent == output_dir
            ):
                continue
            expected_paths.add(
                candidate.relative_to(output_dir).as_posix()
            )
    observed: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        require(
            isinstance(entry, dict)
            and set(entry) == {"path", "bytes", "sha256"},
            "raw inventory entry schema differs",
        )
        relative_value = entry.get("path")
        require(
            isinstance(relative_value, str)
            and relative_value
            and relative_value not in observed,
            "raw inventory path is absent or duplicated",
        )
        relative = Path(relative_value)
        require(
            not relative.is_absolute() and ".." not in relative.parts,
            "raw inventory path is unsafe",
        )
        target = output_dir / relative
        require(
            target.is_file()
            and not target.is_symlink()
            and type(entry.get("bytes")) is int
            and entry["bytes"] == target.stat().st_size
            and re.fullmatch(
                r"[0-9a-f]{64}", str(entry.get("sha256"))
            )
            is not None
            and entry["sha256"] == sha256(target),
            f"raw inventory mismatch: {relative_value}",
        )
        observed.add(relative_value)
        normalized.append(
            {
                "path": relative_value,
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
            }
        )
    require(
        observed == expected_paths,
        "raw inventory does not enumerate the complete file set",
    )
    require(
        envelope.get("aggregate_sha256")
        == sha256_bytes(canonical_bytes(normalized)),
        "raw inventory aggregate differs",
    )
    return envelope


def _safe_artifact_path(output_dir: Path, value: Any) -> Path:
    require(isinstance(value, str) and value, "artifact path is invalid")
    relative = Path(value)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        "artifact path is unsafe",
    )
    return output_dir / relative


def _verify_artifact_record(
    output_dir: Path, record: Any, label: str
) -> Path:
    require(isinstance(record, dict), f"{label}: artifact record missing")
    target = _safe_artifact_path(output_dir, record.get("path"))
    require(
        target.is_file()
        and not target.is_symlink()
        and type(record.get("bytes")) is int
        and record["bytes"] == target.stat().st_size
        and record.get("sha256") == sha256(target),
        f"{label}: sealed artifact differs",
    )
    return target


def verify_sealed_artifacts(
    output_dir: Path, artifacts: Any
) -> dict[str, Path]:
    require(isinstance(artifacts, dict), "artifact seal is missing")
    resolved: dict[str, Path] = {}
    expected_paths = {
        "config": "artifacts/config/campaign.json",
        "platform": "artifacts/config/platform.json",
        "binary": "artifacts/bin/sparseq-run",
    }
    for name, expected_path in expected_paths.items():
        require(
            isinstance(artifacts.get(name), dict)
            and artifacts[name].get("path") == expected_path,
            f"{name}: sealed path differs",
        )
        resolved[name] = _verify_artifact_record(
            output_dir, artifacts.get(name), name
        )
    require(
        os.access(resolved["binary"], os.X_OK),
        "sealed sparseq-run is not executable",
    )
    source_records = artifacts.get("sources")
    require(
        isinstance(source_records, list)
        and len(source_records) == len(ARTIFACT_SOURCE_FILES),
        "sealed source inventory differs",
    )
    source_by_path = {
        str(record.get("path")): record
        for record in source_records
        if isinstance(record, dict)
    }
    expected_source_paths = {
        (Path("artifacts") / relative).as_posix()
        for relative in ARTIFACT_SOURCE_FILES
    }
    require(
        set(source_by_path) == expected_source_paths,
        "sealed source paths differ",
    )
    for relative in sorted(expected_source_paths):
        _verify_artifact_record(
            output_dir,
            source_by_path[relative],
            f"source artifact {relative}",
        )
    dependency = artifacts.get("runtime_dependencies")
    dependency_path = _verify_artifact_record(
        output_dir, dependency, "runtime dependency manifest"
    )
    dependency_value = read_json(dependency_path)
    require(
        isinstance(dependency_value, dict)
        and dependency_value.get("schema_version")
        == ARTIFACT_SCHEMA_VERSION
        and dependency_value.get("record_type")
        == "fidelity_runtime_dependencies_v1"
        and dependency_value.get("binary_sha256")
        == sha256(resolved["binary"]),
        "runtime dependency manifest schema differs",
    )
    ldd_output = dependency_value.get("ldd_output")
    _verify_artifact_record(output_dir, ldd_output, "ldd output")
    libraries = dependency_value.get("libraries")
    require(
        isinstance(libraries, list)
        and len(libraries) == dependency.get("libraries")
        and all(
            isinstance(item, dict)
            and re.fullmatch(
                r"[0-9a-f]{64}", str(item.get("sha256"))
            )
            is not None
            and type(item.get("bytes")) is int
            for item in libraries
        ),
        "runtime dependency identity inventory differs",
    )
    capability = artifacts.get("binary_capabilities")
    capability_path = _verify_artifact_record(
        output_dir, capability, "binary capability probe"
    )
    require(
        capability.get("status") == "PASS"
        and capability_path.stat().st_size > 0,
        "binary capability probe was not PASS",
    )
    python_identity = artifacts.get("python")
    tegrastats_identity = artifacts.get("tegrastats")
    require(
        isinstance(python_identity, dict)
        and isinstance(tegrastats_identity, dict)
        and re.fullmatch(
            r"[0-9a-f]{64}", str(python_identity.get("sha256"))
        )
        is not None
        and tegrastats_identity.get("requested_path")
        == str(TRUSTED_TEGRSTATS)
        and tegrastats_identity.get("resolved_path")
        == str(TRUSTED_TEGRSTATS)
        and tegrastats_identity.get("uid") == 0
        and int(tegrastats_identity.get("mode", 0)) & 0o022 == 0,
        "runtime executable identities are invalid",
    )
    return resolved


def _validate_invocation_evidence(
    item: dict[str, Any], *, context: str
) -> None:
    invocation = item.get("invocation")
    require(
        isinstance(invocation, dict)
        and type(invocation.get("started_at_monotonic_ns")) is int
        and type(invocation.get("completed_at_monotonic_ns")) is int
        and invocation["completed_at_monotonic_ns"]
        >= invocation["started_at_monotonic_ns"]
        and invocation.get("returncode") == 0,
        f"{context}: invocation interval differs",
    )
    command = invocation.get("command")
    require(
        isinstance(command, list)
        and command
        and all(isinstance(value, str) for value in command)
        and invocation.get("command_sha256")
        == sha256_bytes(canonical_bytes(command)),
        f"{context}: exact invocation command seal differs",
    )
    for stream in ("stdout", "stderr"):
        require(
            type(invocation.get(f"{stream}_bytes")) is int
            and invocation[f"{stream}_bytes"] >= 0
            and re.fullmatch(
                r"[0-9a-f]{64}",
                str(invocation.get(f"{stream}_sha256")),
            )
            is not None,
            f"{context}: {stream} identity is invalid",
        )


def _validate_item_against_task(
    item: dict[str, Any],
    task: dict[str, Any],
    *,
    config: dict[str, Any],
    workloads: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    validation_role: str,
    serialized_role: str,
) -> None:
    for key, value in task.items():
        require(
            item.get(key) == value,
            f"{task.get('task_id', task.get('replay_id'))}: "
            f"scheduled field {key} differs",
        )
    require(
        item.get("role") == serialized_role,
        "checkpoint serialized role differs",
    )
    record = item.get("record")
    require(isinstance(record, dict), "execution record is absent")
    metrics = validate_execution_record(
        record,
        config,
        workloads[str(task["workload"])],
        variants[str(task["variant"])],
        task,
        role=validation_role,
    )
    require(
        value_digest(item.get("metrics")) == value_digest(metrics),
        "serialized derived metrics differ from execution record",
    )
    _validate_invocation_evidence(
        item,
        context=str(task.get("task_id", task.get("replay_id"))),
    )


def _read_failure_records(
    output_dir: Path, policy_digest: str
) -> list[dict[str, Any]]:
    path = output_dir / "failure-checkpoint.json"
    if not path.is_file():
        return []
    value = read_json(path)
    require(
        isinstance(value, dict)
        and value.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and value.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and value.get("campaign_policy_digest") == policy_digest
        and isinstance(value.get("records"), list),
        "failure checkpoint seal differs",
    )
    return list(value["records"])


def verify_sealed_campaign(output_dir: Path) -> dict[str, Any]:
    """Recompute every final seal and reject any incomplete campaign."""

    output_dir = output_dir.resolve()
    raw_inventory = verify_raw_hash_manifest_local(output_dir)
    manifest = read_json(output_dir / "manifest.json")
    require(
        isinstance(manifest, dict)
        and manifest.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and manifest.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and manifest.get("status") == "complete"
        and manifest.get("sealed") is True
        and manifest.get("inventory_complete") is True,
        "campaign final manifest is not sealed and complete",
    )
    if (
        raw_inventory.get("scope")
        == RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
    ):
        require(
            manifest.get("raw_inventory_scope")
            == RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
            and manifest.get("raw_inventory_aggregate_sha256")
            == raw_inventory.get("aggregate_sha256")
            and manifest.get("raw_hash_manifest_sha256")
            == sha256(output_dir / "raw-hash-manifest.json"),
            "final manifest does not bind the raw inventory",
        )
    provenance = read_json(output_dir / "provenance.json")
    require(
        isinstance(provenance, dict)
        and provenance.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and provenance.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY,
        "campaign provenance schema differs",
    )
    artifacts = provenance.get("artifacts")
    sealed_paths = verify_sealed_artifacts(output_dir, artifacts)
    config = load_config(sealed_paths["config"])
    profile = read_json(sealed_paths["platform"])
    require(isinstance(profile, dict), "sealed platform is invalid")
    production = manifest.get("production")
    require(type(production) is bool, "production mode is invalid")
    policy_digest = campaign_policy_digest(
        config, production=production
    )
    require(
        manifest.get("experiment") == config["experiment"]
        and manifest.get("campaign_policy_digest") == policy_digest
        and provenance.get("campaign_policy_digest") == policy_digest,
        "campaign policy binding differs",
    )
    schedule_path = output_dir / "schedule.jsonl"
    replay_schedule_path = output_dir / "correctness-schedule.jsonl"
    effective_path = output_dir / "effective-config.json"
    schedule = load_jsonl(schedule_path)
    replay_schedule = load_jsonl(replay_schedule_path)
    expected_schedule = build_schedule(config, production=production)
    expected_replay_schedule = build_correctness_schedule(
        config, production=production
    )
    require(
        schedule == expected_schedule
        and replay_schedule == expected_replay_schedule,
        "sealed schedules differ from deterministic policy",
    )
    schedule_digest = sha256(schedule_path)
    replay_schedule_digest = sha256(replay_schedule_path)
    effective = read_json(effective_path)
    axes = effective_axes(config, production=production)
    workloads_list = effective_workloads(
        config, production=production
    )
    require(
        isinstance(effective, dict)
        and effective.get("schema_version")
        == ARTIFACT_SCHEMA_VERSION
        and effective.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and effective.get("campaign_policy_digest") == policy_digest
        and effective.get("source_config_sha256")
        == sha256(sealed_paths["config"])
        and effective.get("production") is production
        and all(effective.get(key) == value for key, value in axes.items())
        and effective.get("effective_workloads") == workloads_list
        and effective.get("timed_schedule_records") == len(schedule)
        and effective.get("correctness_schedule_records")
        == len(replay_schedule),
        "effective config differs from sealed policy",
    )
    task_ids = {str(task["task_id"]) for task in schedule}
    replay_ids = {
        str(task["replay_id"]) for task in replay_schedule
    }
    warmups = load_checkpoint(
        output_dir / "warmup-checkpoint.json",
        schedule_sha256=schedule_digest,
        role="warmup",
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
    )
    timed = load_checkpoint(
        output_dir / "timed-checkpoint.json",
        schedule_sha256=schedule_digest,
        role=TIMED_ROLE,
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
    )
    correctness = load_checkpoint(
        output_dir / "correctness-checkpoint.json",
        schedule_sha256=replay_schedule_digest,
        role=CORRECTNESS_ROLE,
        id_field="replay_id",
        valid_ids=replay_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
    )
    warmup_tasks = {
        str(task["task_id"]): task
        for task in schedule
        if task["phase"] == "warmup"
    }
    measured_tasks = {
        str(task["task_id"]): task
        for task in schedule
        if task["phase"] == "measured"
    }
    correctness_tasks = {
        str(task["replay_id"]): task for task in replay_schedule
    }
    require(
        {str(item["task_id"]) for item in warmups}
        == set(warmup_tasks)
        and {str(item["task_id"]) for item in timed}
        == set(measured_tasks)
        and {str(item["replay_id"]) for item in correctness}
        == set(correctness_tasks),
        "checkpoint inventory is incomplete",
    )
    workloads = {
        str(value["id"]): value for value in workloads_list
    }
    variants = {
        str(value["id"]): value for value in config["variants"]
    }
    def validate_full_checkpoint(
        *,
        path: Path,
        compact_items: list[dict[str, Any]],
        schedule_sha256_value: str,
        serialized_role: str,
        validation_role: str,
        id_field: str,
        tasks: dict[str, dict[str, Any]],
    ) -> None:
        count = 0
        for full_item, compact_item in zip(
            iter_checkpoint(
                path,
                schedule_sha256=schedule_sha256_value,
                role=serialized_role,
                id_field=id_field,
                valid_ids=set(tasks),
                campaign_policy_digest_value=policy_digest,
            ),
            compact_items,
            strict=True,
        ):
            _validate_item_against_task(
                full_item,
                tasks[str(full_item[id_field])],
                config=config,
                workloads=workloads,
                variants=variants,
                validation_role=validation_role,
                serialized_role=serialized_role,
            )
            require(
                compact_checkpoint_item(full_item) == compact_item,
                f"{serialized_role}: compact checkpoint projection differs",
            )
            count += 1
        require(
            count == len(compact_items),
            f"{serialized_role}: checkpoint projection count differs",
        )

    validate_full_checkpoint(
        path=output_dir / "warmup-checkpoint.json",
        compact_items=warmups,
        schedule_sha256_value=schedule_digest,
        serialized_role="warmup",
        validation_role=TIMED_ROLE,
        id_field="task_id",
        tasks=warmup_tasks,
    )
    validate_full_checkpoint(
        path=output_dir / "timed-checkpoint.json",
        compact_items=timed,
        schedule_sha256_value=schedule_digest,
        serialized_role=TIMED_ROLE,
        validation_role=TIMED_ROLE,
        id_field="task_id",
        tasks=measured_tasks,
    )
    validate_full_checkpoint(
        path=output_dir / "correctness-checkpoint.json",
        compact_items=correctness,
        schedule_sha256_value=replay_schedule_digest,
        serialized_role=CORRECTNESS_ROLE,
        validation_role=CORRECTNESS_ROLE,
        id_field="replay_id",
        tasks=correctness_tasks,
    )
    replay_by_cell = {
        str(item["accuracy_cell_id"]): item for item in correctness
    }
    require(
        len(replay_by_cell) == len(correctness),
        "correctness cell identity is duplicated",
    )
    for item in timed:
        replay = replay_by_cell.get(str(item["accuracy_cell_id"]))
        require(replay is not None, "timed cell lacks correctness replay")
        validate_compact_timed_correctness_join(
            item["record"],
            replay["record"],
            context=str(item["task_id"]),
        )
    records = read_json(output_dir / "records.json")
    serialized_timed = (
        records.get("timed") if isinstance(records, dict) else None
    )
    serialized_correctness = (
        records.get("correctness_replay")
        if isinstance(records, dict)
        else None
    )

    def serialized_projections(value: Any) -> list[dict[str, Any]]:
        require(
            isinstance(value, list),
            "combined record list is invalid",
        )
        return [
            (
                item
                if isinstance(item, dict)
                and "checkpoint_projection" in item
                else compact_checkpoint_item(item)
            )
            for item in value
        ]

    require(
        isinstance(records, dict)
        and records.get("schema_version") == ARTIFACT_SCHEMA_VERSION
        and records.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and records.get("campaign_policy_digest") == policy_digest
        and serialized_projections(serialized_timed) == timed
        and serialized_projections(serialized_correctness) == correctness,
        "combined record seal differs from checkpoints",
    )
    verify_telemetry_raw_bindings(output_dir)
    samples = _load_telemetry(output_dir)
    validate_telemetry_samples(samples)
    intervals = build_task_intervals(warmups, timed, correctness)
    interval_path = (
        output_dir / "thermal" / "task-telemetry-intervals.jsonl"
    )
    join_path = output_dir / "thermal" / "task-telemetry-join.jsonl"
    require(
        load_jsonl(interval_path) == intervals,
        "serialized task telemetry intervals differ",
    )
    joins = join_intervals_with_roles(
        intervals,
        samples,
        interval_ms=TELEMETRY_INTERVAL_MS,
    )
    require(
        load_jsonl(join_path) == joins,
        "serialized task telemetry joins differ",
    )
    collector_identities = _collector_identity_records(output_dir)
    sealed_preflight = provenance.get("clock_preflight")
    require(
        isinstance(sealed_preflight, dict),
        "sealed preflight identity is missing",
    )
    first_sample = min(
        int(item["captured_at_monotonic_ns"]) for item in samples
    )
    preflight, preflight_records = validate_sealed_clock_preflight(
        sealed_preflight,
        output_dir=output_dir,
        profile=profile,
        first_sample_monotonic_ns=first_sample,
    )
    require(
        preflight.get("status") == "PASS",
        "sealed preflight no longer validates",
    )
    if config["workload_suite"] in HARDENED_WORKLOAD_SUITES:
        require(
            preflight.get("accepted_record_type")
            == "jetson_readonly_clock_preflight",
            "C9 requires the read-only preflight",
        )
    hardware = derive_hardware_qualification(
        profile=profile,
        samples=samples,
        joins=joins,
        preflight=preflight,
        preflight_records=preflight_records,
        collector_identities=collector_identities,
        expected_collector_identity=artifacts["tegrastats"],
        expected_collector_segments=len(
            list(
                (output_dir / "thermal").glob(
                    "*-telemetry.jsonl"
                )
            )
        ),
    )
    environment = provenance.get("environment")
    require(
        isinstance(environment, dict)
        and isinstance(environment.get("source"), dict),
        "sealed source environment is absent",
    )
    source = derive_source_cleanliness(environment["source"])
    failures = _read_failure_records(output_dir, policy_digest)
    run_state = read_json(output_dir / "run-state.json")
    require(
        isinstance(run_state, dict)
        and run_state.get("schema_version")
        == ARTIFACT_SCHEMA_VERSION
        and run_state.get("campaign_policy_history")
        == CAMPAIGN_POLICY_HISTORY
        and run_state.get("campaign_policy_digest")
        == policy_digest
        and run_state.get("status") == "complete"
        and run_state.get("timed_records") == len(timed)
        and run_state.get("correctness_records")
        == len(correctness)
        and run_state.get("failure_records") == len(failures)
        and isinstance(run_state.get("updated_at"), str),
        "final run state differs from sealed campaign",
    )
    promotion = derive_promotion_decision(
        production=production,
        hardware=hardware,
        source=source,
        complete_timed=True,
        complete_replay=True,
        failures=failures,
    )
    require(
        read_json(output_dir / "thermal" / "qualification.json")
        == hardware
        and read_json(output_dir / "source-cleanliness.json")
        == source
        and read_json(output_dir / "promotion-decision.json")
        == promotion,
        "qualification/source/promotion evidence differs",
    )
    policy_inventory = execution_policy_inventory(
        [*timed, *correctness]
    )
    require(
        manifest.get("execution_policy_digest_inventory")
        == policy_inventory
        and manifest.get(
            "execution_policy_digest_inventory_sha256"
        )
        == sha256_bytes(canonical_bytes(policy_inventory))
        and manifest.get(
            "campaign_execution_policy_binding_digest"
        )
        == execution_policy_binding_digest(
            policy_digest, policy_inventory
        ),
        "execution policy inventory binding differs",
    )
    manifest_checks = {
        "source_config_sha256": sha256(sealed_paths["config"]),
        "effective_config_sha256": sha256(effective_path),
        "schedule_sha256": schedule_digest,
        "correctness_schedule_sha256": replay_schedule_digest,
        "provenance_sha256": sha256(output_dir / "provenance.json"),
        "qualification_sha256": sha256(
            output_dir / "thermal" / "qualification.json"
        ),
        "source_cleanliness_sha256": sha256(
            output_dir / "source-cleanliness.json"
        ),
        "promotion_decision_sha256": sha256(
            output_dir / "promotion-decision.json"
        ),
        "warmup_records": len(warmups),
        "timed_records": len(timed),
        "correctness_records": len(correctness),
        "expected_warmup_records": len(warmup_tasks),
        "expected_timed_records": len(measured_tasks),
        "expected_correctness_records": len(correctness_tasks),
        "failure_records": len(failures),
        "hardware_qualification": hardware,
        "source_cleanliness": source,
        "promotion_decision": promotion,
        "qualification": hardware["qualification"],
    }
    if (
        raw_inventory.get("scope")
        == RAW_INVENTORY_SCOPE_FINAL_MANIFEST_LAST
    ):
        manifest_checks["checkpoint_index"] = checkpoint_index(output_dir)
    require(
        all(manifest.get(key) == value for key, value in manifest_checks.items())
        and manifest.get("instance_seeds") == axes["instance_seeds"]
        and manifest.get("thermal_blocks") == axes["thermal_blocks"]
        and manifest.get("warmup_iterations")
        == axes["warmup_iterations"]
        and manifest.get("measured_repetitions")
        == axes["measured_repetitions"]
        and manifest.get("repetition_scope")
        == axes["repetition_scope"]
        and all(
            manifest.get(field) == axes[field]
            for field in (
                "budgeted_projection_mode",
                "minimum_avoided_block_gate_uses",
                "minimum_retained_mass",
                "approximation_interval",
                "budgeted_approximation_publication",
                "primary_charged_time_field",
            )
        ),
        "final manifest does not match recomputed campaign evidence",
    )
    if production and config["hardened_evidence"][
        "require_hardware_qualification_pass"
    ]:
        require(
            hardware["status"] == "PASS",
            "production campaign hardware qualification is not PASS",
        )
    if source["clean"] is not True:
        require(
            promotion["paper_promotion_eligible"] is False,
            "dirty source was promoted",
        )
    return {
        "status": "PASS",
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "campaign_status": manifest["status"],
        "raw_inventory_files": len(raw_inventory["files"]),
        "raw_inventory_aggregate_sha256": raw_inventory[
            "aggregate_sha256"
        ],
        "timed_records": len(timed),
        "correctness_records": len(correctness),
        "hardware_qualification": hardware["status"],
        "source_clean": source["clean"],
        "paper_promotion_eligible": promotion[
            "paper_promotion_eligible"
        ],
    }


def _write_run_state(
    output_dir: Path,
    *,
    campaign_policy_digest_value: str,
    status: str,
    timed_records: int,
    correctness_records: int,
    failures: int,
) -> None:
    atomic_write_json(
        output_dir / "run-state.json",
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest":
                campaign_policy_digest_value,
            "status": status,
            "timed_records": timed_records,
            "correctness_records": correctness_records,
            "failure_records": failures,
            "updated_at": utc_now(),
        },
    )


def _legacy_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-fidelity-frontier.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build/jetson-production")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--budgeted-projection-mode",
        choices=sorted(CUDA_PROJECTION_MODES),
    )
    parser.add_argument(
        "--minimum-avoided-block-gate-uses", type=int
    )
    parser.add_argument(
        "--phase", choices=("all", "timed", "replay"), default="all"
    )
    parser.add_argument(
        "--clock-preflight",
        type=Path,
        help="root-captured fixed-command evidence; never a password",
    )
    arguments = parser.parse_args(argv)

    config_path = arguments.config.resolve()
    config = load_config(config_path)
    if arguments.budgeted_projection_mode is not None:
        require(
            arguments.budgeted_projection_mode
            == config["budgeted_projection_mode"],
            "schema-v4 execution refuses controller drift; "
            "seal the value in the config",
        )
    if arguments.minimum_avoided_block_gate_uses is not None:
        require(
            arguments.minimum_avoided_block_gate_uses
            == config["minimum_avoided_block_gate_uses"],
            "schema-v4 execution refuses ROI drift; "
            "seal the value in the config",
        )
    validate_projection_controller(config)
    policy_digest = campaign_policy_digest(
        config, production=arguments.production
    )
    platform = platform_path(config)
    require(platform.is_file(), "platform profile is missing")
    runner = arguments.build_dir.resolve() / "sparseq-run"
    if not arguments.dry_run:
        require(
            runner.is_file() and os.access(runner, os.X_OK),
            "sparseq-run is not executable",
        )
    require(
        not (arguments.resume and arguments.dry_run),
        "--resume cannot be combined with --dry-run",
    )
    require(
        arguments.phase != "replay" or arguments.resume,
        "--phase replay requires --resume",
    )
    require(
        not (arguments.resume and arguments.clock_preflight is not None),
        "--clock-preflight cannot replace sealed evidence on resume",
    )
    if arguments.output_dir.exists() and not arguments.resume:
        raise ValueError("refusing to overwrite output directory")
    arguments.output_dir.mkdir(parents=True, exist_ok=arguments.resume)

    schedule = build_schedule(config, production=arguments.production)
    correctness_schedule = build_correctness_schedule(
        config, production=arguments.production
    )
    schedule_path = arguments.output_dir / "schedule.jsonl"
    replay_schedule_path = arguments.output_dir / "correctness-schedule.jsonl"
    effective_path = arguments.output_dir / "effective-config.json"
    if arguments.resume:
        require(
            load_jsonl(schedule_path) == schedule
            and load_jsonl(replay_schedule_path) == correctness_schedule,
            "resume schedule differs from sealed schedule",
        )
        effective = json.loads(effective_path.read_text(encoding="utf-8"))
        require(
            effective.get("schema_version") == ARTIFACT_SCHEMA_VERSION
            and effective.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and effective.get("campaign_policy_digest") == policy_digest
            and effective.get("source_config_sha256") == sha256(config_path)
            and effective.get("production") is arguments.production
            and effective.get("budgeted_projection_mode")
            == config["budgeted_projection_mode"]
            and effective.get("minimum_avoided_block_gate_uses")
            == config["minimum_avoided_block_gate_uses"],
            "resume effective config differs",
        )
    else:
        atomic_write_jsonl(schedule_path, schedule)
        atomic_write_jsonl(replay_schedule_path, correctness_schedule)
        axes = effective_axes(config, production=arguments.production)
        atomic_write_json(
            effective_path,
            {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "experiment": config["experiment"],
                "source_config_sha256": sha256(config_path),
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "production": arguments.production,
                **axes,
                "timed_schedule_records": len(schedule),
                "correctness_schedule_records": len(correctness_schedule),
            },
        )
    schedule_digest = sha256(schedule_path)
    replay_schedule_digest = sha256(replay_schedule_path)

    if arguments.dry_run:
        manifest = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment": config["experiment"],
            "status": "dry_run",
            "qualification": "exploratory_only",
            "production": arguments.production,
            "schedule_records": len(schedule),
            "correctness_schedule_records": len(correctness_schedule),
            "schedule_sha256": schedule_digest,
            "correctness_schedule_sha256": replay_schedule_digest,
            "source_config_sha256": sha256(config_path),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "execution_policy_digest_inventory": [],
            "execution_policy_digest_inventory_sha256": hashlib.sha256(
                canonical_bytes([])
            ).hexdigest(),
            "campaign_execution_policy_binding_digest":
                execution_policy_binding_digest(policy_digest, []),
            "budgeted_projection_mode": config[
                "budgeted_projection_mode"
            ],
            "minimum_avoided_block_gate_uses": config[
                "minimum_avoided_block_gate_uses"
            ],
            "minimum_retained_mass": axes["minimum_retained_mass"],
            "approximation_interval": axes["approximation_interval"],
            "budgeted_approximation_publication":
                axes["budgeted_approximation_publication"],
            "primary_charged_time_field":
                axes["primary_charged_time_field"],
            "negative_result_policy": "preserve_all_points",
        }
        atomic_write_json(arguments.output_dir / "manifest.json", manifest)
        write_raw_hash_manifest(arguments.output_dir)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "dry_run",
                    "schedule_records": len(schedule),
                    "output_dir": str(arguments.output_dir),
                }
            )
        )
        return 0

    profile = json.loads(platform.read_text(encoding="utf-8"))
    require(isinstance(profile, dict), "platform profile must be an object")
    operator_lock_asserted = os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    preflight_path = (
        arguments.output_dir / "thermal" / "clock-preflight.json"
    )
    if arguments.resume:
        provenance = json.loads(
            (arguments.output_dir / "provenance.json").read_text(
                encoding="utf-8"
            )
        )
        require(
            provenance.get("schema_version") == ARTIFACT_SCHEMA_VERSION
            and provenance.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and provenance.get("campaign_policy_digest") == policy_digest
            and provenance.get("source_config_sha256")
            == sha256(config_path)
            and provenance.get("effective_config_sha256")
            == sha256(effective_path)
            and provenance.get("platform_sha256") == sha256(platform)
            and provenance.get("runner_sha256") == sha256(runner)
            and type(provenance.get("operator_clock_lock_asserted")) is bool,
            "resume provenance belongs to an older or different policy",
        )
        operator_lock_asserted = provenance["operator_clock_lock_asserted"]
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        preflight_records = preflight.get("records")
        require(
            isinstance(preflight_records, list),
            "resume preflight records are missing",
        )
    elif arguments.clock_preflight is not None:
        external = arguments.clock_preflight.resolve()
        envelope = json.loads(external.read_text(encoding="utf-8"))
        require(
            isinstance(envelope, dict)
            and envelope.get("schema_version") == 1
            and envelope.get("record_type") == "jetson_root_clock_preflight"
            and envelope.get("captured_by_euid") == 0
            and envelope.get("status") == "PASS"
            and isinstance(envelope.get("records"), list),
            "external root preflight envelope is invalid",
        )
        preflight_records = envelope["records"]
        require(
            not validate_clock_preflight(preflight_records),
            "external root preflight commands failed validation",
        )
        atomic_write_json(
            preflight_path,
            {"schema_version": 1, "records": preflight_records},
        )
    else:
        preflight_records = [
            capture_clock_preflight(["jetson_clocks", "--show"]),
            capture_clock_preflight(["nvpmodel", "-q"]),
        ]
        atomic_write_json(
            preflight_path,
            {"schema_version": 1, "records": preflight_records},
        )
    if not arguments.resume:
        atomic_write_json(
            arguments.output_dir / "provenance.json",
            {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "experiment": config["experiment"],
                "started_at": utc_now(),
                "source_config_sha256": sha256(config_path),
                "effective_config_sha256": sha256(effective_path),
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "platform_sha256": sha256(platform),
                "runner_sha256": sha256(runner),
                "schedule_sha256": schedule_digest,
                "correctness_schedule_sha256": replay_schedule_digest,
                "operator_clock_lock_asserted": operator_lock_asserted,
                "clock_preflight_sha256": sha256(preflight_path),
                "environment_capture_policy": (
                    "only SPARSEQ_CLOCKS_VERIFIED is observed"
                ),
                "privilege_escalation": "never_attempted",
                "password_storage": "forbidden",
            },
        )

    workloads = {
        str(value["id"]): value for value in config["workloads"]
    }
    variants = {str(value["id"]): value for value in config["variants"]}
    failures_path = arguments.output_dir / "failure-checkpoint.json"
    failures: list[dict[str, Any]] = []
    if failures_path.is_file():
        failure_envelope = json.loads(failures_path.read_text(encoding="utf-8"))
        require(
            failure_envelope.get("schema_version")
            == ARTIFACT_SCHEMA_VERSION
            and failure_envelope.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and failure_envelope.get("campaign_policy_digest")
            == policy_digest,
            "failure checkpoint belongs to an older or different policy",
        )
        records = failure_envelope.get("records")
        require(isinstance(records, list), "failure checkpoint is invalid")
        failures = records

    warmup_path = arguments.output_dir / "warmup-checkpoint.json"
    timed_path = arguments.output_dir / "timed-checkpoint.json"
    replay_path = arguments.output_dir / "correctness-checkpoint.json"
    task_ids = {str(task["task_id"]) for task in schedule}
    replay_ids = {
        str(task["replay_id"]) for task in correctness_schedule
    }
    warmups = load_checkpoint(
        warmup_path,
        schedule_sha256=schedule_digest,
        role="warmup",
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    timed = load_checkpoint(
        timed_path,
        schedule_sha256=schedule_digest,
        role=TIMED_ROLE,
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    correctness = load_checkpoint(
        replay_path,
        schedule_sha256=replay_schedule_digest,
        role=CORRECTNESS_ROLE,
        id_field="replay_id",
        valid_ids=replay_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    completed_task_ids = {
        str(item["task_id"]) for item in [*warmups, *timed]
    }
    measured_ids = {
        str(task["task_id"])
        for task in schedule
        if task["phase"] == "measured"
    }
    if arguments.phase == "replay":
        require(
            {str(item["task_id"]) for item in timed} == measured_ids,
            "correctness replay requires all timed tasks",
        )

    if arguments.phase in {"all", "timed"}:
        interval_ms = int(config["thermal"]["tegrastats_interval_ms"])
        axes = effective_axes(config, production=arguments.production)
        for block in axes["thermal_blocks"]:
            pending = [
                task
                for task in schedule
                if task["thermal_block"] == block
                and task["task_id"] not in completed_task_ids
            ]
            if not pending:
                continue
            segment = _telemetry_segment(arguments.output_dir, block)
            prefix = (
                arguments.output_dir
                / "thermal"
                / f"block-{block:02d}-segment-{segment:03d}"
            )
            capture = TegrastatsCapture.start(
                raw_path=prefix.with_name(prefix.name + "-tegrastats.log"),
                parsed_path=prefix.with_name(prefix.name + "-telemetry.jsonl"),
                interval_ms=interval_ms,
                thermal_epoch=block,
            )
            try:
                time.sleep(
                    interval_ms
                    * int(config["thermal"]["pre_block_settle_samples"])
                    / 1000.0
                )
                for task in pending:
                    role = (
                        "warmup"
                        if task["phase"] == "warmup"
                        else TIMED_ROLE
                    )
                    try:
                        item = _run_task(
                            runner,
                            platform,
                            config,
                            workloads,
                            variants,
                            task,
                            role=TIMED_ROLE,
                            campaign_policy_digest_value=policy_digest,
                        )
                    except BaseException as error:
                        _failure(
                            arguments.output_dir,
                            failures,
                            identity=task,
                            role=role,
                            error=error,
                            campaign_policy_digest_value=policy_digest,
                        )
                        raise
                    if task["phase"] == "warmup":
                        item["role"] = "warmup"
                        append_checkpoint(
                            warmup_path,
                            item,
                            schedule_sha256=schedule_digest,
                            role="warmup",
                            id_field="task_id",
                            campaign_policy_digest_value=policy_digest,
                            expected_record_count=len(warmups),
                        )
                        warmups.append(compact_checkpoint_item(item))
                    else:
                        append_checkpoint(
                            timed_path,
                            item,
                            schedule_sha256=schedule_digest,
                            role=TIMED_ROLE,
                            id_field="task_id",
                            campaign_policy_digest_value=policy_digest,
                            expected_record_count=len(timed),
                        )
                        timed.append(compact_checkpoint_item(item))
                    completed_task_ids.add(str(task["task_id"]))
                time.sleep(
                    interval_ms
                    * int(config["thermal"]["post_block_settle_samples"])
                    / 1000.0
                )
            finally:
                capture.stop()

    telemetry = _load_telemetry(arguments.output_dir)
    task_intervals = [
        {
            "task_id": item["task_id"],
            "thermal_epoch": item["thermal_block"],
            **item["invocation"],
        }
        for item in timed
    ]
    joins = join_tasks_to_samples(
        task_intervals,
        telemetry,
        sampling_interval_ms=int(
            config["thermal"]["tegrastats_interval_ms"]
        ),
    )
    atomic_write_jsonl(
        arguments.output_dir / "thermal" / "task-telemetry-join.jsonl",
        joins,
    )
    qualification = evaluate_claim_qualification(
        profile,
        operator_lock_asserted=operator_lock_asserted,
        samples=telemetry,
        task_joins=joins,
        clock_preflight_records=preflight_records,
    )
    atomic_write_json(
        arguments.output_dir / "thermal" / "qualification.json",
        qualification,
    )

    if arguments.phase in {"all", "replay"}:
        require(
            {str(item["task_id"]) for item in timed} == measured_ids,
            "correctness replay cannot precede complete timed measurements",
        )
        completed_replays = {
            str(item["replay_id"]) for item in correctness
        }
        for task in correctness_schedule:
            if task["replay_id"] in completed_replays:
                continue
            try:
                item = _run_task(
                    runner,
                    platform,
                    config,
                    workloads,
                    variants,
                    task,
                    role=CORRECTNESS_ROLE,
                    campaign_policy_digest_value=policy_digest,
                )
            except BaseException as error:
                _failure(
                    arguments.output_dir,
                    failures,
                    identity=task,
                    role=CORRECTNESS_ROLE,
                    error=error,
                    campaign_policy_digest_value=policy_digest,
                )
                raise
            append_checkpoint(
                replay_path,
                item,
                schedule_sha256=replay_schedule_digest,
                role=CORRECTNESS_ROLE,
                id_field="replay_id",
                campaign_policy_digest_value=policy_digest,
                expected_record_count=len(correctness),
            )
            correctness.append(compact_checkpoint_item(item))
            completed_replays.add(str(task["replay_id"]))

    complete_timed = {str(item["task_id"]) for item in timed} == measured_ids
    complete_replay = {
        str(item["replay_id"]) for item in correctness
    } == replay_ids
    if complete_timed and complete_replay:
        replay_by_cell = {
            str(item["accuracy_cell_id"]): item for item in correctness
        }
        for item in timed:
            replay = replay_by_cell.get(str(item["accuracy_cell_id"]))
            require(replay is not None, "timed task lacks correctness replay")
            validate_compact_timed_correctness_join(
                item["record"],
                replay["record"],
                context=str(item["task_id"]),
            )
        atomic_write_json(
            arguments.output_dir / "records.json",
            {
                "schema_version": ARTIFACT_SCHEMA_VERSION,
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "timed": timed,
                "correctness_replay": correctness,
            },
        )

    axes = effective_axes(config, production=arguments.production)
    status = (
        "complete"
        if complete_timed and complete_replay
        else "timed_complete"
        if complete_timed
        else "incomplete"
    )
    policy_inventory = execution_policy_inventory([*timed, *correctness])
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": config["experiment"],
        "status": status,
        "production": arguments.production,
        "qualification": qualification.get("qualification"),
        "qualification_sha256": sha256(
            arguments.output_dir / "thermal" / "qualification.json"
        ),
        "source_config_sha256": sha256(config_path),
        "effective_config_sha256": sha256(effective_path),
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": policy_digest,
        "execution_policy_digest_inventory": policy_inventory,
        "execution_policy_digest_inventory_sha256": hashlib.sha256(
            canonical_bytes(policy_inventory)
        ).hexdigest(),
        "campaign_execution_policy_binding_digest":
            execution_policy_binding_digest(
                policy_digest, policy_inventory
            ),
        "budgeted_projection_mode": config[
            "budgeted_projection_mode"
        ],
        "minimum_avoided_block_gate_uses": config[
            "minimum_avoided_block_gate_uses"
        ],
        "minimum_retained_mass": axes["minimum_retained_mass"],
        "approximation_interval": axes["approximation_interval"],
        "budgeted_approximation_publication":
            axes["budgeted_approximation_publication"],
        "primary_charged_time_field":
            axes["primary_charged_time_field"],
        "schedule_sha256": schedule_digest,
        "correctness_schedule_sha256": replay_schedule_digest,
        "warmup_iterations": axes["warmup_iterations"],
        "measured_repetitions": axes["measured_repetitions"],
        "instance_seeds": axes["instance_seeds"],
        "thermal_blocks": axes["thermal_blocks"],
        "warmup_records": len(warmups),
        "timed_records": len(timed),
        "correctness_records": len(correctness),
        "expected_timed_records": len(measured_ids),
        "expected_correctness_records": len(replay_ids),
        "timer_accuracy_separation": (
            "timed_unverified_then_timer_external_per_gate_cpu_dense_"
            "and_final_distribution_observable_replay"
        ),
        "randomization": (
            "sealed_pair_contiguous_variant_order_and_thermal_block_order"
        ),
        "negative_result_policy": (
            "preserve_all_speed_memory_accuracy_points_and_failures"
        ),
        "failure_records": len(failures),
        "completed_at": utc_now(),
    }
    atomic_write_json(arguments.output_dir / "manifest.json", manifest)
    write_raw_hash_manifest(arguments.output_dir)
    print(
        json.dumps(
            {
                "status": "PASS" if status == "complete" else "INCOMPLETE",
                "campaign_status": status,
                "qualification": manifest["qualification"],
                "timed_records": len(timed),
                "correctness_records": len(correctness),
                "output_dir": str(arguments.output_dir),
            },
            sort_keys=True,
        )
    )
    return 0 if status == "complete" else 2


def _validate_live_resume_identity(
    *,
    output_dir: Path,
    provenance: dict[str, Any],
    config_path: Path,
    platform: Path,
    binary: Path,
) -> None:
    artifacts = provenance.get("artifacts")
    require(isinstance(artifacts, dict), "resume artifact seal is absent")
    verify_sealed_artifacts(output_dir, artifacts)
    verify_external_artifact_drift(
        artifacts,
        output_dir=output_dir,
        config_path=config_path,
        platform=platform,
        binary=binary,
    )
    require(
        artifacts.get("python") == file_identity(Path(sys.executable)),
        "resume Python runtime identity drift detected",
    )
    environment = provenance.get("environment")
    require(
        isinstance(environment, dict)
        and environment.get("source") == source_identity()
        and environment.get("boot_id_sha256") == boot_id_sha256()
        and environment.get("hostname") == socket.gethostname()
        and environment.get("machine") == host_platform.machine()
        and environment.get("kernel_release") == host_platform.release(),
        "resume source or host identity drift detected",
    )
    preflight = provenance.get("clock_preflight")
    require(
        isinstance(preflight, dict),
        "resume preflight identity is absent",
    )
    source_path = Path(str(preflight.get("source_path")))
    require(
        source_path.is_absolute()
        and source_path.is_file()
        and preflight.get("sha256") == sha256(source_path),
        "resume external preflight drift detected",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-fidelity-frontier.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build/jetson-production")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-run", type=Path)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--budgeted-projection-mode",
        choices=sorted(CUDA_PROJECTION_MODES),
    )
    parser.add_argument(
        "--minimum-avoided-block-gate-uses", type=int
    )
    parser.add_argument(
        "--phase", choices=("all", "timed", "replay"), default="all"
    )
    parser.add_argument(
        "--clock-preflight",
        type=Path,
        help=(
            "PASS read-only preflight from "
            "capture_jetson_readonly_preflight.py"
        ),
    )
    arguments = parser.parse_args(argv)

    if arguments.verify_run is not None:
        require(
            arguments.output_dir is None
            and not arguments.production
            and not arguments.dry_run
            and not arguments.resume
            and arguments.phase == "all"
            and arguments.clock_preflight is None
            and arguments.budgeted_projection_mode is None
            and arguments.minimum_avoided_block_gate_uses is None,
            "--verify-run cannot be combined with execution options",
        )
        report = verify_sealed_campaign(arguments.verify_run.resolve())
        print(json.dumps(report, sort_keys=True))
        return 0

    require(arguments.output_dir is not None, "--output-dir is required")
    output_dir = arguments.output_dir.resolve()
    require(
        not (arguments.resume and arguments.dry_run),
        "--resume cannot be combined with --dry-run",
    )
    require(
        arguments.phase != "replay" or arguments.resume,
        "--phase replay requires --resume",
    )
    require(
        not (arguments.resume and arguments.clock_preflight is not None),
        "--clock-preflight cannot replace sealed evidence on resume",
    )

    config_path = arguments.config.resolve()
    config = load_config(config_path)
    if arguments.budgeted_projection_mode is not None:
        require(
            arguments.budgeted_projection_mode
            == config["budgeted_projection_mode"],
            "schema-v4 execution refuses controller drift; "
            "seal the value in the config",
        )
    if arguments.minimum_avoided_block_gate_uses is not None:
        require(
            arguments.minimum_avoided_block_gate_uses
            == config["minimum_avoided_block_gate_uses"],
            "schema-v4 execution refuses ROI drift; "
            "seal the value in the config",
        )
    validate_projection_controller(config)
    if config["workload_suite"] in HARDENED_WORKLOAD_SUITES:
        require(
            config["budgeted_projection_mode"] == "mass_epoch_scoped"
            and config["minimum_avoided_block_gate_uses"] == 256,
            "C9 runtime overrides may not weaken the sealed ROI policy",
        )
    policy_digest = campaign_policy_digest(
        config, production=arguments.production
    )
    external_platform = platform_path(config)
    require(
        external_platform.is_file(),
        "platform profile is missing",
    )
    external_binary = (
        arguments.build_dir.resolve() / "sparseq-run"
    )
    if not arguments.dry_run:
        require(
            external_binary.is_file()
            and os.access(external_binary, os.X_OK),
            "sparseq-run is not executable",
        )

    if arguments.resume:
        require(
            output_dir.is_dir() and not output_dir.is_symlink(),
            "resume output directory is missing or unsafe",
        )
        recover_interrupted_campaign(
            output_dir,
            campaign_policy_digest_value=policy_digest,
        )
    else:
        require(
            not os.path.lexists(output_dir),
            "refusing to overwrite output directory",
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        write_raw_hash_manifest(output_dir)

    schedule = build_schedule(
        config, production=arguments.production
    )
    correctness_schedule = build_correctness_schedule(
        config, production=arguments.production
    )
    schedule_path = output_dir / "schedule.jsonl"
    replay_schedule_path = (
        output_dir / "correctness-schedule.jsonl"
    )
    effective_path = output_dir / "effective-config.json"
    axes = effective_axes(config, production=arguments.production)
    workloads_list = effective_workloads(
        config, production=arguments.production
    )
    effective = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": config["experiment"],
        "source_config_sha256": sha256(config_path),
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": policy_digest,
        "production": arguments.production,
        **axes,
        "effective_workloads": workloads_list,
        "timed_schedule_records": len(schedule),
        "correctness_schedule_records": len(correctness_schedule),
    }
    if arguments.resume:
        require(
            load_jsonl(schedule_path) == schedule
            and load_jsonl(replay_schedule_path)
            == correctness_schedule
            and read_json(effective_path) == effective,
            "resume schedule or effective config drift detected",
        )
    else:
        atomic_write_jsonl(schedule_path, schedule)
        atomic_write_jsonl(
            replay_schedule_path, correctness_schedule
        )
        atomic_write_json(effective_path, effective)
    schedule_digest = sha256(schedule_path)
    replay_schedule_digest = sha256(replay_schedule_path)

    if arguments.dry_run:
        manifest = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment": config["experiment"],
            "status": "dry_run",
            "sealed": True,
            "inventory_complete": True,
            "qualification": "exploratory_only",
            "production": arguments.production,
            "schedule_records": len(schedule),
            "correctness_schedule_records": len(correctness_schedule),
            "schedule_sha256": schedule_digest,
            "correctness_schedule_sha256": replay_schedule_digest,
            "source_config_sha256": sha256(config_path),
            "effective_config_sha256": sha256(effective_path),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "execution_policy_digest_inventory": [],
            "execution_policy_digest_inventory_sha256":
                sha256_bytes(canonical_bytes([])),
            "campaign_execution_policy_binding_digest":
                execution_policy_binding_digest(policy_digest, []),
            "budgeted_projection_mode":
                config["budgeted_projection_mode"],
            "minimum_avoided_block_gate_uses":
                config["minimum_avoided_block_gate_uses"],
            "minimum_retained_mass": axes["minimum_retained_mass"],
            "approximation_interval": axes["approximation_interval"],
            "budgeted_approximation_publication":
                axes["budgeted_approximation_publication"],
            "primary_charged_time_field":
                axes["primary_charged_time_field"],
            "repetition_scope": config["repetition_scope"],
            "effective_workloads": workloads_list,
            "negative_result_policy": "preserve_all_points",
        }
        atomic_write_bytes_new(
            output_dir / "manifest.json",
            canonical_bytes(manifest) + b"\n",
        )
        write_raw_hash_manifest(output_dir)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "dry_run",
                    "schedule_records": len(schedule),
                    "correctness_schedule_records":
                        len(correctness_schedule),
                    "output_dir": str(output_dir),
                },
                sort_keys=True,
            )
        )
        return 0

    provenance_path = output_dir / "provenance.json"
    if arguments.resume:
        provenance = read_json(provenance_path)
        require(
            isinstance(provenance, dict)
            and provenance.get("schema_version")
            == ARTIFACT_SCHEMA_VERSION
            and provenance.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and provenance.get("campaign_policy_digest")
            == policy_digest
            and provenance.get("source_config_sha256")
            == sha256(config_path)
            and provenance.get("effective_config_sha256")
            == sha256(effective_path)
            and provenance.get("schedule_sha256")
            == schedule_digest
            and provenance.get("correctness_schedule_sha256")
            == replay_schedule_digest,
            "resume provenance policy drift detected",
        )
        _validate_live_resume_identity(
            output_dir=output_dir,
            provenance=provenance,
            config_path=config_path,
            platform=external_platform,
            binary=external_binary,
        )
        if (output_dir / "manifest.json").is_file():
            report = verify_sealed_campaign(output_dir)
            print(json.dumps(report, sort_keys=True))
            return 0
        artifacts = provenance["artifacts"]
        runner_path = _safe_artifact_path(
            output_dir, artifacts["binary"]["path"]
        )
        platform = _safe_artifact_path(
            output_dir, artifacts["platform"]["path"]
        )
        profile = read_json(platform)
        sealed_preflight = provenance["clock_preflight"]
    else:
        require(
            arguments.clock_preflight is not None,
            "real execution requires --clock-preflight",
        )
        artifacts = seal_campaign_artifacts(
            output_dir=output_dir,
            config_path=config_path,
            platform=external_platform,
            binary=external_binary,
        )
        runner_path = _safe_artifact_path(
            output_dir, artifacts["binary"]["path"]
        )
        platform = _safe_artifact_path(
            output_dir, artifacts["platform"]["path"]
        )
        artifacts["binary_capabilities"] = (
            probe_binary_capabilities(
                runner_path, config, output_dir
            )
        )
        profile = read_json(platform)
        require(
            isinstance(profile, dict),
            "platform profile must be an object",
        )
        sealed_preflight = seal_clock_preflight(
            arguments.clock_preflight.resolve(), output_dir
        )
        environment = capture_environment()
        prelaunch_preflight, _ = validate_sealed_clock_preflight(
            sealed_preflight,
            output_dir=output_dir,
            profile=profile,
            first_sample_monotonic_ns=time.monotonic_ns(),
        )
        require(
            prelaunch_preflight.get("status") == "PASS",
            "read-only clock preflight is not PASS before launch: "
            + ", ".join(
                str(value)
                for value in prelaunch_preflight.get(
                    "validation_reasons", []
                )
            ),
        )
        if config["workload_suite"] in HARDENED_WORKLOAD_SUITES:
            require(
                prelaunch_preflight.get("accepted_record_type")
                == "jetson_readonly_clock_preflight",
                "C9 requires a PASS read-only preflight",
            )
        provenance = {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "record_type": "sparseq_fidelity_provenance_v4",
            "experiment": config["experiment"],
            "started_at": utc_now(),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "source_config_sha256": sha256(config_path),
            "effective_config_sha256": sha256(effective_path),
            "schedule_sha256": schedule_digest,
            "correctness_schedule_sha256": replay_schedule_digest,
            "artifacts": artifacts,
            "clock_preflight": sealed_preflight,
            "prelaunch_preflight_validation": prelaunch_preflight,
            "environment": environment,
            "telemetry_contract": {
                "collector_executable": str(TRUSTED_TEGRSTATS),
                "interval_ms": TELEMETRY_INTERVAL_MS,
                "sysfs_root": "/sys",
                "required_roles": [
                    TIMED_ROLE,
                    CORRECTNESS_ROLE,
                ],
            },
            "privilege_escalation": "never_attempted",
            "credential_storage": "forbidden",
        }
        atomic_write_bytes_new(
            provenance_path,
            canonical_bytes(provenance) + b"\n",
        )

    require(isinstance(profile, dict), "sealed platform is invalid")
    prelaunch_preflight, preflight_records = (
        validate_sealed_clock_preflight(
            sealed_preflight,
            output_dir=output_dir,
            profile=profile,
            first_sample_monotonic_ns=time.monotonic_ns(),
        )
    )
    require(
        prelaunch_preflight.get("status") == "PASS",
        "sealed preflight is not PASS immediately before launch",
    )
    if config["workload_suite"] in HARDENED_WORKLOAD_SUITES:
        require(
            prelaunch_preflight.get("accepted_record_type")
            == "jetson_readonly_clock_preflight",
            "C9 resume requires the sealed read-only preflight",
        )

    workloads = {
        str(value["id"]): value for value in workloads_list
    }
    variants = {
        str(value["id"]): value for value in config["variants"]
    }
    failures = _read_failure_records(output_dir, policy_digest)
    warmup_path = output_dir / "warmup-checkpoint.json"
    timed_path = output_dir / "timed-checkpoint.json"
    replay_path = output_dir / "correctness-checkpoint.json"
    task_ids = {str(task["task_id"]) for task in schedule}
    replay_ids = {
        str(task["replay_id"]) for task in correctness_schedule
    }
    warmups = load_checkpoint(
        warmup_path,
        schedule_sha256=schedule_digest,
        role="warmup",
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    timed = load_checkpoint(
        timed_path,
        schedule_sha256=schedule_digest,
        role=TIMED_ROLE,
        id_field="task_id",
        valid_ids=task_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    correctness = load_checkpoint(
        replay_path,
        schedule_sha256=replay_schedule_digest,
        role=CORRECTNESS_ROLE,
        id_field="replay_id",
        valid_ids=replay_ids,
        campaign_policy_digest_value=policy_digest,
        compact=True,
        recover_uncommitted_tail=arguments.resume,
        migrate_legacy=arguments.resume,
    )
    completed_task_ids = {
        str(item["task_id"]) for item in [*warmups, *timed]
    }
    measured_ids = {
        str(task["task_id"])
        for task in schedule
        if task["phase"] == "measured"
    }
    warmup_ids = {
        str(task["task_id"])
        for task in schedule
        if task["phase"] == "warmup"
    }
    if arguments.phase == "replay":
        require(
            {str(item["task_id"]) for item in timed}
            == measured_ids,
            "correctness replay requires all timed tasks",
        )
    # Establish a durable pre-segment inventory.  Resume has already
    # authenticated immutable files; this refresh adds an intentional legacy
    # journal migration or quarantined uncommitted suffix.
    write_raw_hash_manifest(output_dir)
    verify_raw_hash_manifest_local(output_dir)

    if arguments.phase in {"all", "timed"}:
        for block in axes["thermal_blocks"]:
            pending = [
                task
                for task in schedule
                if task["thermal_block"] == block
                and str(task["task_id"]) not in completed_task_ids
            ]
            if not pending:
                continue
            segment = _telemetry_segment(output_dir, int(block))
            prefix = (
                output_dir
                / "thermal"
                / f"block-{int(block):02d}-segment-{segment:03d}"
            )
            recovery_intent = begin_telemetry_segment_intent(
                prefix=prefix,
                campaign_policy_digest_value=policy_digest,
                checkpoint_counts={
                    "warmup": len(warmups),
                    TIMED_ROLE: len(timed),
                    CORRECTNESS_ROLE: len(correctness),
                },
            )
            capture, before = start_bound_hardened_telemetry_capture(
                intent_path=recovery_intent,
                prefix=prefix,
                interval_ms=TELEMETRY_INTERVAL_MS,
                thermal_epoch=int(block),
            )
            pending_error: BaseException | None = None
            try:
                time.sleep(
                    TELEMETRY_INTERVAL_MS
                    * int(
                        config["thermal"][
                            "pre_block_settle_samples"
                        ]
                    )
                    / 1000.0
                )
                for task in pending:
                    serialized_role = (
                        "warmup"
                        if task["phase"] == "warmup"
                        else TIMED_ROLE
                    )
                    try:
                        item = _run_task(
                            runner_path,
                            platform,
                            config,
                            workloads,
                            variants,
                            task,
                            role=TIMED_ROLE,
                            campaign_policy_digest_value=
                                policy_digest,
                        )
                    except BaseException as error:
                        _failure(
                            output_dir,
                            failures,
                            identity=task,
                            role=serialized_role,
                            error=error,
                            campaign_policy_digest_value=
                                policy_digest,
                        )
                        raise
                    if task["phase"] == "warmup":
                        item["role"] = "warmup"
                        append_checkpoint(
                            warmup_path,
                            item,
                            schedule_sha256=schedule_digest,
                            role="warmup",
                            id_field="task_id",
                            campaign_policy_digest_value=
                                policy_digest,
                            expected_record_count=len(warmups),
                        )
                        warmups.append(compact_checkpoint_item(item))
                    else:
                        append_checkpoint(
                            timed_path,
                            item,
                            schedule_sha256=schedule_digest,
                            role=TIMED_ROLE,
                            id_field="task_id",
                            campaign_policy_digest_value=
                                policy_digest,
                            expected_record_count=len(timed),
                        )
                        timed.append(compact_checkpoint_item(item))
                    completed_task_ids.add(str(task["task_id"]))
                time.sleep(
                    TELEMETRY_INTERVAL_MS
                    * int(
                        config["thermal"][
                            "post_block_settle_samples"
                        ]
                    )
                    / 1000.0
                )
            except BaseException as error:
                pending_error = error
            finally:
                try:
                    stop_hardened_telemetry_capture(
                        capture=capture,
                        before=before,
                        prefix=prefix,
                    )
                    complete_telemetry_segment_intent(
                        recovery_intent,
                        collector_identity_path=prefix.with_name(
                            prefix.name + "-collector-identity.json"
                        ),
                    )
                except BaseException as error:
                    if pending_error is None:
                        pending_error = error
                write_raw_hash_manifest(output_dir)
            if pending_error is not None:
                raise pending_error

    complete_timed = {
        str(item["task_id"]) for item in timed
    } == measured_ids
    if arguments.phase in {"all", "replay"}:
        require(
            complete_timed,
            "correctness replay cannot precede complete timed measurements",
        )
        completed_replays = {
            str(item["replay_id"]) for item in correctness
        }
        pending_replays = [
            task
            for task in correctness_schedule
            if str(task["replay_id"]) not in completed_replays
        ]
        if pending_replays:
            segment = _telemetry_segment(
                output_dir, REPLAY_THERMAL_EPOCH
            )
            prefix = (
                output_dir
                / "thermal"
                / f"replay-segment-{segment:03d}"
            )
            recovery_intent = begin_telemetry_segment_intent(
                prefix=prefix,
                campaign_policy_digest_value=policy_digest,
                checkpoint_counts={
                    "warmup": len(warmups),
                    TIMED_ROLE: len(timed),
                    CORRECTNESS_ROLE: len(correctness),
                },
            )
            capture, before = start_bound_hardened_telemetry_capture(
                intent_path=recovery_intent,
                prefix=prefix,
                interval_ms=TELEMETRY_INTERVAL_MS,
                thermal_epoch=REPLAY_THERMAL_EPOCH,
            )
            pending_error = None
            try:
                time.sleep(
                    TELEMETRY_INTERVAL_MS
                    * int(
                        config["thermal"][
                            "pre_block_settle_samples"
                        ]
                    )
                    / 1000.0
                )
                for task in pending_replays:
                    try:
                        item = _run_task(
                            runner_path,
                            platform,
                            config,
                            workloads,
                            variants,
                            task,
                            role=CORRECTNESS_ROLE,
                            campaign_policy_digest_value=
                                policy_digest,
                        )
                    except BaseException as error:
                        _failure(
                            output_dir,
                            failures,
                            identity=task,
                            role=CORRECTNESS_ROLE,
                            error=error,
                            campaign_policy_digest_value=
                                policy_digest,
                        )
                        raise
                    append_checkpoint(
                        replay_path,
                        item,
                        schedule_sha256=replay_schedule_digest,
                        role=CORRECTNESS_ROLE,
                        id_field="replay_id",
                        campaign_policy_digest_value=policy_digest,
                        expected_record_count=len(correctness),
                    )
                    correctness.append(compact_checkpoint_item(item))
                    completed_replays.add(str(task["replay_id"]))
                time.sleep(
                    TELEMETRY_INTERVAL_MS
                    * int(
                        config["thermal"][
                            "post_block_settle_samples"
                        ]
                    )
                    / 1000.0
                )
            except BaseException as error:
                pending_error = error
            finally:
                try:
                    stop_hardened_telemetry_capture(
                        capture=capture,
                        before=before,
                        prefix=prefix,
                    )
                    complete_telemetry_segment_intent(
                        recovery_intent,
                        collector_identity_path=prefix.with_name(
                            prefix.name + "-collector-identity.json"
                        ),
                    )
                except BaseException as error:
                    if pending_error is None:
                        pending_error = error
                write_raw_hash_manifest(output_dir)
            if pending_error is not None:
                raise pending_error

    complete_replay = {
        str(item["replay_id"]) for item in correctness
    } == replay_ids
    verify_telemetry_raw_bindings(output_dir)
    telemetry = _load_telemetry(output_dir)
    validate_telemetry_samples(telemetry)
    intervals = build_task_intervals(warmups, timed, correctness)
    complete_evidence = complete_timed and complete_replay
    joins = join_intervals_with_roles(
        intervals,
        telemetry,
        interval_ms=TELEMETRY_INTERVAL_MS,
        require_complete_roles=complete_evidence,
    )
    finalization_recovery_intent = begin_finalization_intent(
        output_dir,
        campaign_policy_digest_value=policy_digest,
    )
    atomic_write_jsonl(
        output_dir / "thermal" / "task-telemetry-intervals.jsonl",
        intervals,
    )
    atomic_write_jsonl(
        output_dir / "thermal" / "task-telemetry-join.jsonl",
        joins,
    )
    first_sample = min(
        int(item["captured_at_monotonic_ns"]) for item in telemetry
    )
    preflight, preflight_records = validate_sealed_clock_preflight(
        sealed_preflight,
        output_dir=output_dir,
        profile=profile,
        first_sample_monotonic_ns=first_sample,
    )
    collector_identities = _collector_identity_records(output_dir)
    hardware = derive_hardware_qualification(
        profile=profile,
        samples=telemetry,
        joins=joins,
        preflight=preflight,
        preflight_records=preflight_records,
        collector_identities=collector_identities,
        expected_collector_identity=artifacts["tegrastats"],
        expected_collector_segments=len(
            list(
                (output_dir / "thermal").glob(
                    "*-telemetry.jsonl"
                )
            )
        ),
    )
    source = derive_source_cleanliness(
        provenance["environment"]["source"]
    )
    promotion = derive_promotion_decision(
        production=arguments.production,
        hardware=hardware,
        source=source,
        complete_timed=complete_timed,
        complete_replay=complete_replay,
        failures=failures,
    )
    qualification_path = (
        output_dir / "thermal" / "qualification.json"
    )
    source_path = output_dir / "source-cleanliness.json"
    promotion_path = output_dir / "promotion-decision.json"
    atomic_write_json(qualification_path, hardware)
    atomic_write_json(source_path, source)
    atomic_write_json(promotion_path, promotion)

    if not complete_evidence:
        status = (
            "timed_complete" if complete_timed else "incomplete"
        )
        _write_run_state(
            output_dir,
            campaign_policy_digest_value=policy_digest,
            status=status,
            timed_records=len(timed),
            correctness_records=len(correctness),
            failures=len(failures),
        )
        complete_finalization_intent(
            finalization_recovery_intent
        )
        write_raw_hash_manifest(output_dir)
        print(
            json.dumps(
                {
                    "status": "INCOMPLETE",
                    "campaign_status": status,
                    "timed_records": len(timed),
                    "correctness_records": len(correctness),
                    "output_dir": str(output_dir),
                },
                sort_keys=True,
            )
        )
        return 2

    replay_by_cell = {
        str(item["accuracy_cell_id"]): item for item in correctness
    }
    require(
        len(replay_by_cell) == len(correctness),
        "correctness accuracy cell is duplicated",
    )
    for item in timed:
        replay = replay_by_cell.get(str(item["accuracy_cell_id"]))
        require(replay is not None, "timed task lacks correctness replay")
        validate_compact_timed_correctness_join(
            item["record"],
            replay["record"],
            context=str(item["task_id"]),
        )
    atomic_write_json(
        output_dir / "records.json",
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "timed": timed,
            "correctness_replay": correctness,
        },
    )

    if (
        arguments.production
        and config.get("hardened_evidence", {}).get(
            "require_hardware_qualification_pass"
        )
        is True
        and hardware["status"] != "PASS"
    ):
        _write_run_state(
            output_dir,
            campaign_policy_digest_value=policy_digest,
            status="complete_unqualified",
            timed_records=len(timed),
            correctness_records=len(correctness),
            failures=len(failures),
        )
        complete_finalization_intent(
            finalization_recovery_intent
        )
        write_raw_hash_manifest(output_dir)
        print(
            json.dumps(
                {
                    "status": "UNQUALIFIED",
                    "campaign_status": "complete_unqualified",
                    "hardware_qualification": hardware["status"],
                    "hardware_reasons": hardware["reasons"],
                    "output_dir": str(output_dir),
                },
                sort_keys=True,
            )
        )
        return 2

    policy_inventory = execution_policy_inventory(
        [*timed, *correctness]
    )
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": config["experiment"],
        "status": "complete",
        "sealed": True,
        "inventory_complete": True,
        "production": arguments.production,
        "qualification": hardware["qualification"],
        "qualification_sha256": sha256(qualification_path),
        "hardware_qualification": hardware,
        "source_cleanliness": source,
        "source_cleanliness_sha256": sha256(source_path),
        "promotion_decision": promotion,
        "promotion_decision_sha256": sha256(promotion_path),
        "source_config_sha256": sha256(config_path),
        "effective_config_sha256": sha256(effective_path),
        "provenance_sha256": sha256(provenance_path),
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": policy_digest,
        "execution_policy_digest_inventory": policy_inventory,
        "execution_policy_digest_inventory_sha256":
            sha256_bytes(canonical_bytes(policy_inventory)),
        "campaign_execution_policy_binding_digest":
            execution_policy_binding_digest(
                policy_digest, policy_inventory
            ),
        "budgeted_projection_mode":
            config["budgeted_projection_mode"],
        "minimum_avoided_block_gate_uses":
            config["minimum_avoided_block_gate_uses"],
        "minimum_retained_mass": axes["minimum_retained_mass"],
        "approximation_interval": axes["approximation_interval"],
        "budgeted_approximation_publication":
            axes["budgeted_approximation_publication"],
        "primary_charged_time_field":
            axes["primary_charged_time_field"],
        "schedule_sha256": schedule_digest,
        "correctness_schedule_sha256": replay_schedule_digest,
        "warmup_iterations": axes["warmup_iterations"],
        "measured_repetitions": axes["measured_repetitions"],
        "instance_seeds": axes["instance_seeds"],
        "thermal_blocks": axes["thermal_blocks"],
        "repetition_scope": axes["repetition_scope"],
        "warmup_records": len(warmups),
        "timed_records": len(timed),
        "correctness_records": len(correctness),
        "expected_warmup_records": len(warmup_ids),
        "expected_timed_records": len(measured_ids),
        "expected_correctness_records": len(replay_ids),
        "telemetry_samples": len(telemetry),
        "telemetry_collector_segments": len(collector_identities),
        "telemetry_required_roles": [
            TIMED_ROLE,
            CORRECTNESS_ROLE,
        ],
        "telemetry_join_records": len(joins),
        "timer_accuracy_separation": (
            "timed_unverified_then_timer_external_per_gate_cpu_dense_"
            "and_final_distribution_observable_replay"
        ),
        "randomization": (
            "sealed_pair_contiguous_variant_order_and_thermal_block_order"
        ),
        "negative_result_policy": (
            "preserve_all_speed_memory_accuracy_points_and_failures"
        ),
        "failure_records": len(failures),
        "completed_at": utc_now(),
    }
    require(
        not (output_dir / "manifest.json").exists(),
        "refusing to replace final manifest",
    )
    _write_run_state(
        output_dir,
        campaign_policy_digest_value=policy_digest,
        status="complete",
        timed_records=len(timed),
        correctness_records=len(correctness),
        failures=len(failures),
    )
    manifest["checkpoint_index"] = checkpoint_index(output_dir)
    complete_finalization_intent(finalization_recovery_intent)
    write_raw_hash_manifest(output_dir)
    final_inventory = verify_raw_hash_manifest_local(output_dir)
    manifest["raw_inventory_scope"] = final_inventory["scope"]
    manifest["raw_inventory_aggregate_sha256"] = final_inventory[
        "aggregate_sha256"
    ]
    manifest["raw_hash_manifest_sha256"] = sha256(
        output_dir / "raw-hash-manifest.json"
    )
    # The final manifest is the commit point.  The inventory deliberately
    # excludes this file, so all referenced bytes and checkpoint indexes are
    # durable and hash-bound before this no-replace publication.
    atomic_write_bytes_new(
        output_dir / "manifest.json",
        canonical_bytes(manifest) + b"\n",
    )
    report = verify_sealed_campaign(output_dir)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"run_fidelity_frontier: {error}", file=sys.stderr)
        raise SystemExit(1)
