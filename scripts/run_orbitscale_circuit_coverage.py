#!/usr/bin/env python3
"""Run and cryptographically inventory pinned real-circuit coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

from convert_qasm2_to_orbitscale import convert_file
from generate_supermarq_orbitscale import (
    PINNED_SUPERMARQ_COMMIT,
    generate_file,
)


PINNED_QASMBENCH_COMMIT = "357b942396d5c2b7cbc1c229c585a6ef5ccaebac"
RUNNER_VERSION = "orbitscale-circuit-coverage-v2"
MANIFEST_SCHEMA_VERSION = 2
MANIFEST_SELF_DIGEST_DOMAIN = (
    "orbitscale-circuit-coverage-manifest-self-v1"
)
SMOKE_QASM_PATH = "small/qft_n4/qft_n4.qasm"
_SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_EXPECTED_QASMBENCH = (
    ("qasmbench-bv-n14", "medium/bv_n14/bv_n14.qasm"),
    ("qasmbench-qft-n18", "medium/qft_n18/qft_n18.qasm"),
    ("qasmbench-multiply-n13", "medium/multiply_n13/multiply_n13.qasm"),
    ("qasmbench-ising-n10", "small/ising_n10/ising_n10.qasm"),
    ("qasmbench-qaoa-n6", "small/qaoa_n6/qaoa_n6.qasm"),
    (
        "qasmbench-basis-trotter-n4",
        "small/basis_trotter_n4/basis_trotter_n4.qasm",
    ),
)
_EXPECTED_SUPERMARQ = (
    ("supermarq-ghz-n18", "ghz", 18),
    (
        "supermarq-hamiltonian-n18",
        "hamiltonian-simulation",
        18,
    ),
)
EXPECTED_POLICIES = {
    "dense_static_range_partition",
    "static_sparse_owner",
    "full_replica_sparse",
    "topology_blind_active_routing",
    "certified_orbit_ownership",
    "sparse_to_dense_fallback",
}
_VIOLATION_FIELDS = (
    "false_zero_violations",
    "duplicate_kernel_invocations",
    "double_execution_violations",
    "accepted_stale_messages",
    "accepted_wrong_version_messages",
    "lost_updates",
    "authoritative_owner_conflicts",
    "present_without_owner",
    "unfenced_stale_writes",
    "partial_epoch_publications",
    "support_directory_digest_mismatches",
    "absent_payload_objects",
    "absent_directory_entries",
)
POLICY_COEFFICIENT_FIELDS = (
    "uniform_remote_distance_cost",
    "ring_hop_distance_cost",
    "hierarchy_intra_group_distance_cost",
    "hierarchy_inter_group_distance_cost",
    "fallback_density_guard_enabled",
    "fallback_density_numerator",
    "fallback_density_denominator",
    "fallback_routed_byte_weight",
    "fallback_message_weight",
    "fallback_migration_byte_weight",
    "fallback_rank_imbalance_weight",
    "fallback_metadata_byte_weight",
    "fallback_conversion_byte_weight",
    "fallback_minimum_savings",
    "metadata_bytes_per_block",
    "metadata_bytes_per_orbit",
    "controller_base_time_ns",
    "controller_time_per_orbit_ns",
    "controller_time_per_lookahead_orbit_ns",
)
_COEFFICIENT_OPTIONS = {
    "uniform_remote_distance_cost": "--uniform-remote-distance-cost",
    "ring_hop_distance_cost": "--ring-hop-distance-cost",
    "hierarchy_intra_group_distance_cost":
        "--hierarchy-intra-group-distance-cost",
    "hierarchy_inter_group_distance_cost":
        "--hierarchy-inter-group-distance-cost",
    "fallback_density_guard_enabled":
        "--fallback-density-guard-enabled",
    "fallback_density_numerator": "--fallback-density-numerator",
    "fallback_density_denominator": "--fallback-density-denominator",
    "fallback_routed_byte_weight": "--fallback-routed-byte-weight",
    "fallback_message_weight": "--fallback-message-weight",
    "fallback_migration_byte_weight":
        "--fallback-migration-byte-weight",
    "fallback_rank_imbalance_weight":
        "--fallback-rank-imbalance-weight",
    "fallback_metadata_byte_weight":
        "--fallback-metadata-byte-weight",
    "fallback_conversion_byte_weight":
        "--fallback-conversion-byte-weight",
    "fallback_minimum_savings": "--fallback-minimum-savings",
    "metadata_bytes_per_block": "--metadata-bytes-per-block",
    "metadata_bytes_per_orbit": "--metadata-bytes-per-orbit",
    "controller_base_time_ns": "--controller-base-time-ns",
    "controller_time_per_orbit_ns":
        "--controller-time-per-orbit-ns",
    "controller_time_per_lookahead_orbit_ns":
        "--controller-time-per-lookahead-orbit-ns",
}
_PRIMARY_POLICY_COEFFICIENTS = {
    "uniform_remote_distance_cost": 1,
    "ring_hop_distance_cost": 1,
    "hierarchy_intra_group_distance_cost": 1,
    "hierarchy_inter_group_distance_cost": 4,
    "fallback_density_guard_enabled": True,
    "fallback_density_numerator": 1,
    "fallback_density_denominator": 2,
    "fallback_routed_byte_weight": 1,
    "fallback_message_weight": 1,
    "fallback_migration_byte_weight": 1,
    "fallback_rank_imbalance_weight": 1,
    "fallback_metadata_byte_weight": 1,
    "fallback_conversion_byte_weight": 1,
    "fallback_minimum_savings": 1,
    "metadata_bytes_per_block": 32,
    "metadata_bytes_per_orbit": 32,
    "controller_base_time_ns": 1,
    "controller_time_per_orbit_ns": 1,
    "controller_time_per_lookahead_orbit_ns": 1,
}
_ARTIFACT_ROOTS = (
    "inputs",
    "circuits",
    "provenance",
    "evidence",
    "stderr",
)


class CoverageError(ValueError):
    """Raised when configuration, execution, or evidence is invalid."""


def _reject_constant(value: str) -> None:
    raise CoverageError(f"non-finite JSON constant is forbidden: {value}")


def _object_without_duplicates(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CoverageError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(payload: bytes, context: str) -> Any:
    try:
        return json.loads(
            payload,
            object_pairs_hook=_object_without_duplicates,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CoverageError(f"invalid JSON in {context}") from error


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def external_file_record(path: Path, kind: str) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise CoverageError(f"external input is not a file: {resolved}")
    return {
        "scope": "external",
        "kind": kind,
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def artifact_file_record(
    path: Path, output_root: Path, kind: str
) -> dict[str, object]:
    resolved = path.resolve(strict=True)
    root = output_root.resolve(strict=True)
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise CoverageError(f"artifact escaped output root: {resolved}") from error
    if not resolved.is_file():
        raise CoverageError(f"artifact is not a file: {resolved}")
    return {
        "scope": "artifact",
        "kind": kind,
        "path": relative.as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def coefficient_digest(
    coefficients: Mapping[str, object],
    horizon: int,
    topology: str,
) -> str:
    topology_codes = {
        "uniform": 0,
        "ring": 1,
        "two_group_hierarchical": 2,
    }
    if topology not in topology_codes or horizon <= 0:
        raise CoverageError("invalid topology or controller horizon")
    value = 14695981039346656037

    def add_bytes(content: bytes) -> None:
        nonlocal value
        for byte in content:
            value ^= byte
            value = (value * 1099511628211) & ((1 << 64) - 1)

    def add_uint64(number: int) -> None:
        if isinstance(number, bool) or number < 0 or number >= 1 << 64:
            raise CoverageError("invalid coefficient digest integer")
        add_bytes(number.to_bytes(8, "little"))

    def add_string(text: str) -> None:
        encoded = text.encode("utf-8")
        add_uint64(len(encoded))
        add_bytes(encoded)

    add_string("orbitscale-policy-coefficients-v2")
    add_uint64(horizon)
    add_uint64(topology_codes[topology])
    for field in POLICY_COEFFICIENT_FIELDS:
        raw = coefficients[field]
        add_uint64(int(raw) if isinstance(raw, bool) else int(raw))
    return f"fnv1a64-orbitscale-policy-coefficients-v2:{value:016x}"


def _git_head(root: Path, label: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise CoverageError(f"cannot resolve {label} git HEAD at {root}") from error


def _verify_checkout(root: Path, label: str, expected_commit: str) -> Path:
    resolved = root.resolve(strict=True)
    actual = _git_head(resolved, label)
    if actual != expected_commit:
        raise CoverageError(
            f"{label} must be pinned to {expected_commit}; found {actual}"
        )
    return resolved


def _load_config(path: Path) -> tuple[dict[str, object], bytes]:
    resolved = path.resolve(strict=True)
    payload = resolved.read_bytes()
    config = _load_json_bytes(payload, str(resolved))
    if not isinstance(config, dict) or config.get("schema_version") != 2:
        raise CoverageError("coverage config schema_version must be 2")
    if config.get("experiment") != "orbitscale-real-circuit-coverage-v2":
        raise CoverageError("unexpected coverage experiment")
    if config.get("frozen") is not True:
        raise CoverageError("coverage config must be frozen")
    sources = config.get("sources")
    if not isinstance(sources, dict):
        raise CoverageError("coverage config sources must be an object")
    expected_commits = {
        "qasmbench": PINNED_QASMBENCH_COMMIT,
        "supermarq": PINNED_SUPERMARQ_COMMIT,
    }
    for label, commit in expected_commits.items():
        source = sources.get(label)
        if not isinstance(source, dict) or source.get("commit") != commit:
            raise CoverageError(f"{label} commit must be pinned to {commit}")

    qasm_entries = config.get("qasmbench")
    if not isinstance(qasm_entries, list):
        raise CoverageError("qasmbench entries must be an array")
    actual_qasm = tuple(
        (entry.get("name"), entry.get("path"))
        for entry in qasm_entries
        if isinstance(entry, dict)
    )
    if actual_qasm != _EXPECTED_QASMBENCH:
        raise CoverageError("frozen QASMBench subset does not match contract")
    supermarq_entries = config.get("supermarq")
    if not isinstance(supermarq_entries, list):
        raise CoverageError("supermarq entries must be an array")
    actual_supermarq = tuple(
        (
            entry.get("name"),
            entry.get("benchmark"),
            entry.get("num_qubits"),
        )
        for entry in supermarq_entries
        if isinstance(entry, dict)
    )
    if actual_supermarq != _EXPECTED_SUPERMARQ:
        raise CoverageError("frozen SupermarQ subset does not match contract")
    for entry in [*qasm_entries, *supermarq_entries]:
        name = entry.get("name")
        if not isinstance(name, str) or _SAFE_NAME.fullmatch(name) is None:
            raise CoverageError(f"unsafe circuit name: {name!r}")
        for field in ("role", "workload_label"):
            if not isinstance(entry.get(field), str) or not entry[field]:
                raise CoverageError(f"{name} requires nonempty {field}")

    execution = config.get("execution")
    if not isinstance(execution, dict):
        raise CoverageError("execution must be an object")
    expected_execution = {
        "precision": "fp64",
        "ranks": 2,
        "controller_horizon": 4,
        "topology_digest": "ring",
        "block_bits_rule": "min(8,num_qubits)",
        "seed": 41,
        "timing_mode": "zero",
        "controller_version":
            "orbitscale-certified-owner-controller-v3",
    }
    for field, expected in expected_execution.items():
        if execution.get(field) != expected:
            raise CoverageError(
                f"execution.{field} must equal {expected!r}"
            )
    coefficients = execution.get("policy_coefficients")
    if coefficients != _PRIMARY_POLICY_COEFFICIENTS:
        raise CoverageError(
            "coverage policy coefficients must match primary campaign"
        )
    return config, payload


def _capture_build_identity(binary: Path) -> dict[str, object]:
    binary_record = external_file_record(binary, "binary")
    build_directory = binary.resolve(strict=True).parent
    build_inputs: list[dict[str, object]] = []
    for name in ("CMakeCache.txt", "compile_commands.json"):
        candidate = build_directory / name
        if candidate.is_file():
            build_inputs.append(external_file_record(candidate, "build-input"))
    return {
        "schema_version": 1,
        "identity": "orbitscale-coverage-build-v1",
        "binary": binary_record,
        "build_directory": str(build_directory),
        "build_inputs": build_inputs,
    }


def _validate_rows(
    encoded: str,
    name: str,
    *,
    depth: int,
    expected: Mapping[str, object],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line_number, line in enumerate(encoded.splitlines(), start=1):
        if not line:
            continue
        row = _load_json_bytes(
            (line + "\n").encode("utf-8"),
            f"{name} evidence line {line_number}",
        )
        if not isinstance(row, dict):
            raise CoverageError(f"{name} evidence row must be an object")
        if row.get("exactness_pass") is not True:
            raise CoverageError(f"{name} emitted failed exactness evidence")
        for field in _VIOLATION_FIELDS:
            if row.get(field) != 0:
                raise CoverageError(
                    f"{name} emitted {field}={row.get(field)!r}"
                )
        for field, value in expected.items():
            if field == "controller_version":
                observed = row.get(field)
                if not isinstance(observed, str) or not observed.startswith(
                    f"{value}|"
                ):
                    raise CoverageError(
                        f"{name} evidence has wrong controller_version"
                    )
            elif row.get(field) != value:
                raise CoverageError(
                    f"{name} evidence {field} does not match command"
                )
        for field in ("relative_l2", "max_absolute_error", "squared_fidelity"):
            value = row.get(field)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise CoverageError(f"{name} has invalid {field}")
        rows.append(row)
    if len(rows) != depth * len(EXPECTED_POLICIES):
        raise CoverageError(
            f"{name} emitted {len(rows)} rows; expected "
            f"{depth * len(EXPECTED_POLICIES)}"
        )
    by_epoch: dict[int, set[str]] = {}
    for row in rows:
        epoch = row.get("epoch_index")
        policy = row.get("policy")
        if not isinstance(epoch, int) or isinstance(epoch, bool):
            raise CoverageError(f"{name} has invalid epoch_index")
        if not isinstance(policy, str):
            raise CoverageError(f"{name} has invalid policy")
        if policy in by_epoch.setdefault(epoch, set()):
            raise CoverageError(f"{name} has duplicate policy row in epoch {epoch}")
        by_epoch[epoch].add(policy)
    if set(by_epoch) != set(range(depth)):
        raise CoverageError(f"{name} evidence epoch coverage is incomplete")
    if any(policies != EXPECTED_POLICIES for policies in by_epoch.values()):
        raise CoverageError(f"{name} evidence policy coverage is incomplete")
    circuit_digests = {row.get("circuit_digest") for row in rows}
    if len(circuit_digests) != 1 or not next(iter(circuit_digests), None):
        raise CoverageError(f"{name} circuit digest is inconsistent")
    return rows


def _command_with_coefficients(
    command: list[str], coefficients: Mapping[str, object]
) -> None:
    for field in POLICY_COEFFICIENT_FIELDS:
        value = coefficients[field]
        command.extend(
            [
                _COEFFICIENT_OPTIONS[field],
                (
                    "true" if value is True
                    else "false" if value is False
                    else str(value)
                ),
            ]
        )


def _execute(
    *,
    binary: Path,
    binary_digest: str,
    build_digest: str,
    circuit_path: Path,
    provenance: dict[str, object],
    entry: dict[str, object],
    execution: dict[str, object],
    config_digest: str,
    output_directory: Path,
    timeout_seconds: int,
) -> dict[str, object]:
    circuit = _load_json_bytes(
        circuit_path.read_bytes(), str(circuit_path)
    )
    if not isinstance(circuit, dict):
        raise CoverageError(f"{entry['name']} circuit must be an object")
    qubits = circuit.get("num_qubits")
    gates = circuit.get("gates")
    if (
        not isinstance(qubits, int)
        or isinstance(qubits, bool)
        or qubits <= 0
        or not isinstance(gates, list)
        or not gates
    ):
        raise CoverageError(f"{entry['name']} produced invalid geometry")
    depth = len(gates)
    block_bits = min(8, qubits)
    active_qubits = min(3, qubits)
    coefficients = execution["policy_coefficients"]
    horizon = int(execution["controller_horizon"])
    topology = str(execution["topology_digest"])
    coefficients_digest = coefficient_digest(
        coefficients, horizon, topology
    )
    source_digest = f"sha256:{provenance['source_sha256']}"
    command = [
        str(binary),
        "--circuit",
        str(circuit_path),
        "--workload",
        str(entry["workload_label"]),
        "--qubits",
        str(qubits),
        "--depth",
        str(depth),
        "--active-qubits",
        str(active_qubits),
        "--epochs",
        "1",
        "--seed",
        str(execution["seed"]),
        "--precision",
        str(execution["precision"]),
        "--block-bits",
        str(block_bits),
        "--ranks",
        str(execution["ranks"]),
        "--controller-horizon",
        str(horizon),
        "--topology-digest",
        topology,
        "--run-id",
        f"circuit-coverage:{entry['name']}",
        "--source-digest",
        source_digest,
        "--build-digest",
        build_digest,
        "--binary-digest",
        binary_digest,
        "--config-digest",
        config_digest,
        "--coefficient-digest",
        coefficients_digest,
        "--controller-version",
        str(execution["controller_version"]),
    ]
    _command_with_coefficients(command, coefficients)
    command.extend(
        [
            "--timing-mode",
            str(execution["timing_mode"]),
            "--output-format",
            "jsonl",
        ]
    )
    environment = os.environ.copy()
    environment.update(
        {
            "LC_ALL": "C",
            "LANG": "C",
            "TZ": "UTC",
            "PYTHONHASHSEED": "0",
        }
    )
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_seconds,
            env=environment,
        )
    except subprocess.TimeoutExpired as error:
        raise CoverageError(f"{entry['name']} timed out") from error
    stderr_path = output_directory / "stderr" / f"{entry['name']}.txt"
    _atomic_write(stderr_path, completed.stderr.encode("utf-8"))
    if completed.returncode != 0:
        raise CoverageError(
            f"{entry['name']} failed with exit {completed.returncode}: "
            f"{completed.stderr.strip()}"
        )
    expected_evidence = {
        "source_digest": source_digest,
        "build_digest": build_digest,
        "binary_digest": binary_digest,
        "config_digest": config_digest,
        "coefficient_digest": coefficients_digest,
        "controller_version": execution["controller_version"],
        "workload_name": entry["workload_label"],
        "seed": execution["seed"],
        "topology_digest": topology,
        "topology_kind": topology,
        "controller_horizon": horizon,
        "virtual_rank_count": execution["ranks"],
        "num_qubits": qubits,
        "block_bits": block_bits,
        "precision": execution["precision"],
        "timing_scope": "excluded_deterministic_zero",
    }
    rows = _validate_rows(
        completed.stdout,
        str(entry["name"]),
        depth=depth,
        expected=expected_evidence,
    )
    evidence_path = (
        output_directory / "evidence" / f"{entry['name']}.jsonl"
    )
    _atomic_write(evidence_path, completed.stdout.encode("utf-8"))
    return {
        "name": entry["name"],
        "role": entry["role"],
        "workload_label": entry["workload_label"],
        "coverage_eligible": entry["coverage_eligible"],
        "qubits": qubits,
        "depth": depth,
        "block_bits": block_bits,
        "provenance": provenance,
        "command": command,
        "evidence_contract": expected_evidence,
        "evidence_rows": len(rows),
        "exactness_pass": True,
        "files": {
            "generated_circuit": artifact_file_record(
                circuit_path, output_directory, "generated-circuit"
            ),
            "evidence": artifact_file_record(
                evidence_path, output_directory, "evidence-jsonl"
            ),
            "stderr": artifact_file_record(
                stderr_path, output_directory, "stderr"
            ),
        },
    }


def _inventory(output: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for root_name in _ARTIFACT_ROOTS:
        root = output / root_name
        if not root.is_dir():
            raise CoverageError(f"missing artifact root: {root_name}")
        for path in sorted(root.rglob("*")):
            if path.is_file():
                records.append(
                    artifact_file_record(path, output, "inventory-member")
                )
            elif not path.is_dir():
                raise CoverageError(f"unsupported artifact object: {path}")
    records.sort(key=lambda record: str(record["path"]))
    paths = [record["path"] for record in records]
    if len(paths) != len(set(paths)):
        raise CoverageError("artifact inventory contains duplicate paths")
    return records


def _manifest_self_digest(manifest: Mapping[str, object]) -> str:
    normalized = dict(manifest)
    normalized["self_digest"] = None
    payload = _canonical_json_bytes(
        {
            "domain": MANIFEST_SELF_DIGEST_DOMAIN,
            "manifest": normalized,
        }
    )
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _seal_manifest(output: Path, manifest: dict[str, object]) -> None:
    manifest["self_digest"] = None
    manifest["self_digest"] = _manifest_self_digest(manifest)
    manifest_path = output / "manifest.json"
    manifest_bytes = _canonical_json_bytes(manifest)
    _atomic_write(manifest_path, manifest_bytes)
    seal = {
        "schema_version": 1,
        "seal": "orbitscale-circuit-coverage-manifest-file-v1",
        "manifest_file": artifact_file_record(
            manifest_path, output, "manifest"
        ),
    }
    _atomic_write(output / "manifest.seal.json", _canonical_json_bytes(seal))


def _build_selection(
    config: Mapping[str, object], smoke: bool
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if smoke:
        return (
            [
                {
                    "name": "smoke-qasmbench-qft-n4",
                    "path": SMOKE_QASM_PATH,
                    "role": "smoke-only",
                    "workload_label": "external:qasmbench:qft_n4_smoke",
                    "coverage_eligible": False,
                }
            ],
            [],
        )
    qasm_entries = [
        {**entry, "coverage_eligible": True}
        for entry in config["qasmbench"]
    ]
    supermarq_entries = [
        {**entry, "coverage_eligible": True}
        for entry in config["supermarq"]
    ]
    return qasm_entries, supermarq_entries


def run_coverage(
    *,
    config_path: Path,
    binary_path: Path,
    qasmbench_root: Path,
    supermarq_root: Path,
    output_directory: Path,
    smoke: bool,
    timeout_seconds: int,
) -> dict[str, object]:
    config, config_payload = _load_config(config_path)
    qasmbench = _verify_checkout(
        qasmbench_root, "QASMBench", PINNED_QASMBENCH_COMMIT
    )
    supermarq = _verify_checkout(
        supermarq_root, "SupermarQ", PINNED_SUPERMARQ_COMMIT
    )
    binary = binary_path.resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise CoverageError(f"binary is not executable: {binary}")
    output = output_directory.resolve()
    for source_root, source_label in (
        (qasmbench, "QASMBench"),
        (supermarq, "SupermarQ"),
    ):
        try:
            output.relative_to(source_root)
        except ValueError:
            continue
        raise CoverageError(
            f"output directory must be outside {source_label} checkout"
        )
    if output.exists() and (
        not output.is_dir() or any(output.iterdir())
    ):
        raise CoverageError(f"output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for root_name in _ARTIFACT_ROOTS:
        (output / root_name).mkdir()

    config_record = external_file_record(config_path, "config")
    config_snapshot_path = output / "inputs" / "config.json"
    _atomic_write(config_snapshot_path, config_payload)
    build_identity = _capture_build_identity(binary)
    build_identity_path = output / "inputs" / "build-identity.json"
    build_identity_bytes = _canonical_json_bytes(build_identity)
    _atomic_write(build_identity_path, build_identity_bytes)
    build_digest = "sha256:" + hashlib.sha256(
        build_identity_bytes
    ).hexdigest()
    binary_record = build_identity["binary"]
    binary_digest = f"sha256:{binary_record['sha256']}"
    config_digest = f"sha256:{config_record['sha256']}"
    execution = config["execution"]

    selected_qasm, selected_supermarq = _build_selection(config, smoke)
    results: list[dict[str, object]] = []
    external_sources: list[dict[str, object]] = []
    for entry in selected_qasm:
        source = (qasmbench / str(entry["path"])).resolve(strict=True)
        try:
            source.relative_to(qasmbench)
        except ValueError as error:
            raise CoverageError(
                f"{entry['name']} source escaped QASMBench checkout"
            ) from error
        source_record = external_file_record(source, "qasm-source")
        external_sources.append(source_record)
        circuit_path = output / "circuits" / f"{entry['name']}.json"
        provenance = convert_file(
            source,
            circuit_path,
            PINNED_QASMBENCH_COMMIT,
            qasmbench,
        )
        provenance_path = (
            output / "provenance" / f"{entry['name']}.json"
        )
        _atomic_write(provenance_path, _canonical_json_bytes(provenance))
        result = _execute(
            binary=binary,
            binary_digest=binary_digest,
            build_digest=build_digest,
            circuit_path=circuit_path,
            provenance=provenance,
            entry=entry,
            execution=execution,
            config_digest=config_digest,
            output_directory=output,
            timeout_seconds=timeout_seconds,
        )
        result["files"]["source"] = source_record
        result["files"]["provenance"] = artifact_file_record(
            provenance_path, output, "conversion-provenance"
        )
        results.append(result)

    for entry in selected_supermarq:
        source_relative = (
            "supermarq-benchmarks/supermarq/benchmarks/ghz.py"
            if entry["benchmark"] == "ghz"
            else
            "supermarq-benchmarks/supermarq/benchmarks/"
            "hamiltonian_simulation.py"
        )
        source = (supermarq / source_relative).resolve(strict=True)
        source_record = external_file_record(source, "supermarq-source")
        external_sources.append(source_record)
        circuit_path = output / "circuits" / f"{entry['name']}.json"
        provenance = generate_file(
            str(entry["benchmark"]),
            int(entry["num_qubits"]),
            circuit_path,
            supermarq,
            time_step=int(entry.get("time_step", 1)),
            total_time=int(entry.get("total_time", 1)),
        )
        provenance_path = (
            output / "provenance" / f"{entry['name']}.json"
        )
        _atomic_write(provenance_path, _canonical_json_bytes(provenance))
        result = _execute(
            binary=binary,
            binary_digest=binary_digest,
            build_digest=build_digest,
            circuit_path=circuit_path,
            provenance=provenance,
            entry=entry,
            execution=execution,
            config_digest=config_digest,
            output_directory=output,
            timeout_seconds=timeout_seconds,
        )
        result["files"]["source"] = source_record
        result["files"]["provenance"] = artifact_file_record(
            provenance_path, output, "generation-provenance"
        )
        results.append(result)
    if not results:
        raise CoverageError("coverage selection is empty")

    external_inputs = [
        config_record,
        binary_record,
        *build_identity["build_inputs"],
        *external_sources,
    ]
    external_inputs.sort(
        key=lambda record: (str(record["kind"]), str(record["path"]))
    )
    manifest: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "runner": RUNNER_VERSION,
        "mode": "smoke" if smoke else "full",
        "coverage_eligible": not smoke,
        "coverage_contract": {
            "frozen_qasmbench_circuits": len(_EXPECTED_QASMBENCH),
            "frozen_supermarq_circuits": len(_EXPECTED_SUPERMARQ),
            "full_circuit_count":
                len(_EXPECTED_QASMBENCH) + len(_EXPECTED_SUPERMARQ),
            "smoke_fixture": SMOKE_QASM_PATH if smoke else None,
        },
        "config": {
            "file": config_record,
            "snapshot": artifact_file_record(
                config_snapshot_path, output, "config-snapshot"
            ),
            "digest": config_digest,
        },
        "binary": {
            "file": binary_record,
            "digest": binary_digest,
        },
        "build": {
            "identity": build_identity,
            "identity_file": artifact_file_record(
                build_identity_path, output, "build-identity"
            ),
            "digest": build_digest,
        },
        "controller": {
            "version": execution["controller_version"],
            "coefficient_digest": coefficient_digest(
                execution["policy_coefficients"],
                int(execution["controller_horizon"]),
                str(execution["topology_digest"]),
            ),
            "policy_coefficients": execution["policy_coefficients"],
        },
        "source_checkouts": {
            "qasmbench": {
                **config["sources"]["qasmbench"],
                "path": str(qasmbench),
                "verified_head": PINNED_QASMBENCH_COMMIT,
            },
            "supermarq": {
                **config["sources"]["supermarq"],
                "path": str(supermarq),
                "verified_head": PINNED_SUPERMARQ_COMMIT,
            },
        },
        "external_inputs": external_inputs,
        "circuits": results,
        "all_exactness_pass": True,
        "inventory": {
            "scope": "all regular files under declared artifact roots",
            "roots": list(_ARTIFACT_ROOTS),
            "files": _inventory(output),
        },
        "self_digest_algorithm":
            "sha256(canonical(domain,manifest-with-self_digest-null))",
        "self_digest": None,
    }
    _seal_manifest(output, manifest)
    return manifest


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sealed pinned QASMBench and SupermarQ coverage"
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--qasmbench-root", required=True, type=Path)
    parser.add_argument("--supermarq-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run only the non-coverage QASMBench QFT-4 smoke fixture",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        if arguments.timeout_seconds <= 0:
            raise CoverageError("--timeout-seconds must be positive")
        manifest = run_coverage(
            config_path=arguments.config,
            binary_path=arguments.binary,
            qasmbench_root=arguments.qasmbench_root,
            supermarq_root=arguments.supermarq_root,
            output_directory=arguments.output_dir,
            smoke=arguments.smoke,
            timeout_seconds=arguments.timeout_seconds,
        )
        print(_canonical_json_bytes(manifest).decode("utf-8"), end="")
        return 0
    except (
        CoverageError,
        OSError,
        KeyError,
        TypeError,
        subprocess.SubprocessError,
    ) as error:
        raise SystemExit(f"circuit coverage failed: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
