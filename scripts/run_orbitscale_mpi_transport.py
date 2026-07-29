#!/usr/bin/env python3
"""Run and seal the two same-host OrbitScale MPI transport calibrations.

The resulting evidence is deliberately narrower than an OrbitScale evaluation:
it measures host-buffer process transport on one host.  It is not end-to-end,
multi-node, physical-network, CUDA-aware MPI, NCCL, or NVLink evidence.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = 1
EXPERIMENT = "orbitscale-mpi-transport-calibration-v1"
BENCHMARK_SCHEMA = "sparseq.orbitscale.mpi_transport_calibration.v1"
FROZEN_CONFIG_DIGEST = (
    "b1a29ecdcc0c69452f7a5c1f5efc8b7382ec4fea1050139f2f8adbd87469a84d"
)
CLAIM_SCOPE = (
    "same-host process-transport calibration only; not end-to-end, "
    "not multi-node, not physical network"
)
BENCHMARK_SCOPE = "single_host_process_transport_calibration"
PAYLOAD_SCOPE = "synthetic_trace_shaped_host_buffer"
CLAIM_BOUNDARY = (
    "not_orbitscale_end_to_end_not_multi_node_not_network_performance"
)
BYTE_SCOPE = "application_payload_and_64_byte_envelope_not_mpi_wire_bytes"
TIMED_REGION = "mpi_nonblocking_post_wait_round_trip_only"
ONE_WAY_DEFINITION = "round_trip_elapsed_divided_by_two"
FINAL_PAYLOADS = [64, 4096, 65536, 1048576]
FINAL_MESSAGES = [1, 4, 16]
FINAL_WARMUPS = 20
FINAL_REPETITIONS = 100
SMOKE_WARMUPS = 1
SMOKE_REPETITIONS = 3
TRANSPORTS = {
    "vader_shared_memory": {
        "transport_label": "vader_shared_memory",
        "mpirun_args": [
            "--oversubscribe",
            "--mca",
            "pml",
            "ob1",
            "--mca",
            "btl",
            "self,vader",
        ],
    },
    "tcp_loopback": {
        "transport_label": "tcp_loopback",
        "mpirun_args": [
            "--oversubscribe",
            "--mca",
            "pml",
            "ob1",
            "--mca",
            "btl",
            "self,tcp",
            "--mca",
            "btl_tcp_if_include",
            "lo",
        ],
    },
}
CAPABILITIES = {
    "rank_count": 2,
    "node_count": 1,
    "gpu_count": 1,
    "host_buffer": True,
    "same_host_process_transport": True,
    "cuda_aware": False,
    "nccl": False,
    "nvlink": False,
    "multi_node": False,
    "orbitscale_end_to_end": False,
    "physical_ownership_data_plane": False,
    "process_transport_time_measured": True,
    "network_time_measured": False,
}
SOURCE_PATHS = (
    "CMakeLists.txt",
    "benchmarks/micro/orbitscale_mpi_transport_bench.cpp",
    "configs/experiments/orbitscale-mpi-transport.json",
    "scripts/run_orbitscale_mpi_transport.py",
    "scripts/summarize_orbitscale_mpi_transport.py",
    "tests/integration/test_orbitscale_mpi_transport_bench.py",
    "tests/unit/test_orbitscale_mpi_transport.py",
)
HEX64 = re.compile(r"^[0-9a-f]{16}$")


class CampaignError(RuntimeError):
    """A fail-closed campaign validation error."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CampaignError(message)


def canonical_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise CampaignError(f"value is not canonical JSON: {error}") from error
    return encoded.encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(value: str) -> None:
    raise CampaignError(f"non-finite JSON constant is forbidden: {value}")


def _without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(
                stream,
                object_pairs_hook=_without_duplicate_keys,
                parse_constant=_reject_constant,
            )
    except CampaignError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise CampaignError(f"cannot read JSON {path}: {error}") from error


def atomic_bytes(path: Path, content: bytes, *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(replace or not path.exists(), f"refusing to overwrite {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json(path: Path, value: Any, *, replace: bool = False) -> None:
    atomic_bytes(path, canonical_bytes(value) + b"\n", replace=replace)


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def validate_config(config: Any) -> Mapping[str, Any]:
    require(isinstance(config, dict), "frozen config must be a JSON object")
    require(
        canonical_digest(config) == FROZEN_CONFIG_DIGEST,
        "frozen config digest differs; refusing an unregistered campaign",
    )
    require(
        config.get("schema_version") == SCHEMA_VERSION
        and config.get("experiment") == EXPERIMENT
        and config.get("benchmark_schema") == BENCHMARK_SCHEMA
        and config.get("claim_scope") == CLAIM_SCOPE,
        "frozen config identity differs",
    )
    runner = config.get("runner")
    require(isinstance(runner, dict), "runner config is missing")
    require(
        runner.get("binary_name") == "orbitscale_mpi_transport_bench"
        and runner.get("rank_count") == 2
        and runner.get("warmup_repetitions") == FINAL_WARMUPS
        and runner.get("measured_repetitions") == FINAL_REPETITIONS
        and runner.get("semantic_payload_bytes") == FINAL_PAYLOADS
        and runner.get("semantic_message_counts") == FINAL_MESSAGES,
        "frozen runner contract differs",
    )
    transports = config.get("transports")
    require(
        isinstance(transports, list)
        and len(transports) == 2
        and {
            item.get("name"): {
                "transport_label": item.get("transport_label"),
                "mpirun_args": item.get("mpirun_args"),
            }
            for item in transports
            if isinstance(item, dict)
        }
        == TRANSPORTS,
        "frozen transport selection differs",
    )
    require(config.get("capabilities") == CAPABILITIES, "capability seal differs")
    model = config.get("model")
    require(
        isinstance(model, dict)
        and model.get("formula")
        == "t_ns = intercept + alpha * payload_bytes + beta * mpi_messages"
        and model.get("response") == "sample_one_way_equivalent_ns"
        and model.get("payload_predictor")
        == "semantic_payload_bytes_per_direction"
        and model.get("message_predictor")
        == "semantic_message_count_per_direction"
        and model.get("controller_use_scope") == CLAIM_SCOPE
        and "not causal" in str(model.get("fit_interpretation")),
        "frozen fit contract differs",
    )
    return config


def effective_profile(config: Mapping[str, Any], smoke: bool) -> dict[str, Any]:
    runner = config["runner"]
    return {
        "name": "smoke" if smoke else "final",
        "warmup_repetitions": SMOKE_WARMUPS
        if smoke
        else runner["warmup_repetitions"],
        "measured_repetitions": SMOKE_REPETITIONS
        if smoke
        else runner["measured_repetitions"],
        "semantic_payload_bytes": list(runner["semantic_payload_bytes"]),
        "semantic_message_counts": list(runner["semantic_message_counts"]),
        "rank_count": runner["rank_count"],
        "paper_eligible": not smoke,
        "paper_eligibility_reason": (
            "frozen 20-warmup/100-measured profile"
            if not smoke
            else "development smoke only; fewer than frozen repetitions"
        ),
    }


def build_command(
    mpirun: Path,
    binary: Path,
    transport_name: str,
    profile: Mapping[str, Any],
) -> list[str]:
    require(transport_name in TRANSPORTS, f"unknown transport {transport_name}")
    transport = TRANSPORTS[transport_name]
    return [
        str(mpirun),
        *transport["mpirun_args"],
        "-np",
        str(profile["rank_count"]),
        str(binary),
        "--semantic-payload-bytes",
        ",".join(str(value) for value in profile["semantic_payload_bytes"]),
        "--message-counts",
        ",".join(str(value) for value in profile["semantic_message_counts"]),
        "--warmups",
        str(profile["warmup_repetitions"]),
        "--repetitions",
        str(profile["measured_repetitions"]),
        "--transport-label",
        str(transport["transport_label"]),
    ]


def parse_jsonl(content: str, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        require(line.strip() != "", f"{label}:{line_number}: blank JSONL line")
        try:
            value = json.loads(
                line,
                object_pairs_hook=_without_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (json.JSONDecodeError, CampaignError) as error:
            raise CampaignError(
                f"{label}:{line_number}: invalid JSON record: {error}"
            ) from error
        require(
            isinstance(value, dict),
            f"{label}:{line_number}: record must be an object",
        )
        rows.append(value)
    require(rows, f"{label}: no sample records")
    return rows


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_finite_positive(value: Any, label: str) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{label} must be numeric",
    )
    result = float(value)
    require(math.isfinite(result) and result > 0.0, f"{label} must be positive")
    return result


def validate_rows(
    rows: Sequence[Mapping[str, Any]],
    transport_name: str,
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every sample and the complete ordered factorial grid."""
    require(transport_name in TRANSPORTS, f"unknown transport {transport_name}")
    transport_label = TRANSPORTS[transport_name]["transport_label"]
    payloads = profile["semantic_payload_bytes"]
    messages = profile["semantic_message_counts"]
    repetitions = profile["measured_repetitions"]
    expected_order = [
        (cell_id, payload, message_count, sample)
        for cell_id, (payload, message_count) in enumerate(
            (payload, message_count)
            for payload in payloads
            for message_count in messages
        )
        for sample in range(repetitions)
    ]
    require(
        len(rows) == len(expected_order),
        f"{transport_name}: expected {len(expected_order)} rows, got {len(rows)}",
    )
    observed_order: list[tuple[int, int, int, int]] = []
    hosts: set[str] = set()
    mpi_versions: set[str] = set()
    fingerprints: set[str] = set()
    git_revisions: set[str] = set()
    for index, row in enumerate(rows):
        label = f"{transport_name} row {index}"
        require(
            row.get("schema_name") == BENCHMARK_SCHEMA
            and row.get("schema_version") == SCHEMA_VERSION
            and row.get("record_type") == "sample"
            and row.get("mode") == "host_buffer_ping_pong",
            f"{label}: benchmark schema identity differs",
        )
        require(
            row.get("scope") == BENCHMARK_SCOPE
            and row.get("payload_scope") == PAYLOAD_SCOPE
            and row.get("claim_boundary") == CLAIM_BOUNDARY
            and row.get("byte_accounting_scope") == BYTE_SCOPE
            and row.get("timed_region") == TIMED_REGION
            and row.get("one_way_equivalent_definition")
            == ONE_WAY_DEFINITION,
            f"{label}: claim or measurement scope differs",
        )
        require(
            row.get("transport_label") == transport_label
            and row.get("transport_selection") == "external_mpirun_cli",
            f"{label}: transport label differs",
        )
        for key, expected in CAPABILITIES.items():
            require(
                row.get(key) == expected,
                f"{label}: capability {key} differs",
            )
        require(
            row.get("gpu_count_scope")
            == "declared_single_jetson_capability_not_used_by_benchmark",
            f"{label}: GPU scope differs",
        )
        require(
            row.get("warmup_repetitions") == profile["warmup_repetitions"]
            and row.get("measured_repetitions") == repetitions,
            f"{label}: repetition profile differs",
        )
        integer_fields = (
            "cell_id",
            "sample_index",
            "semantic_payload_bytes_per_direction",
            "semantic_message_count_per_direction",
            "wire_header_bytes_per_message",
            "application_payload_bytes_round_trip",
            "application_control_bytes_round_trip",
            "application_total_bytes_round_trip",
            "mpi_data_messages_round_trip",
        )
        require(
            all(_is_exact_int(row.get(field)) for field in integer_fields),
            f"{label}: integer accounting field has the wrong type",
        )
        payload = row["semantic_payload_bytes_per_direction"]
        message_count = row["semantic_message_count_per_direction"]
        require(
            row["wire_header_bytes_per_message"] == 64
            and row["application_payload_bytes_round_trip"] == 2 * payload
            and row["application_control_bytes_round_trip"]
            == 2 * message_count * 64
            and row["application_total_bytes_round_trip"]
            == 2 * payload + 2 * message_count * 64
            and row["mpi_data_messages_round_trip"] == 2 * message_count,
            f"{label}: application byte/message accounting differs",
        )
        round_trip = _require_finite_positive(
            row.get("round_trip_ns"), f"{label} round_trip_ns"
        )
        one_way = _require_finite_positive(
            row.get("sample_one_way_equivalent_ns"),
            f"{label} sample_one_way_equivalent_ns",
        )
        require(
            math.isclose(round_trip / 2.0, one_way, abs_tol=0.001),
            f"{label}: one-way-equivalent is not RTT/2",
        )
        require(
            row.get("checksum_pass") is True
            and row.get("pass") is True
            and isinstance(row.get("payload_checksum"), str)
            and HEX64.fullmatch(row["payload_checksum"]) is not None,
            f"{label}: checksum/pass seal differs",
        )
        host = row.get("host")
        mpi_version = row.get("mpi_library_version")
        fingerprint = row.get("benchmark_build_fingerprint")
        git_revision = row.get("git_revision")
        require(
            all(
                isinstance(value, str) and value and "\x00" not in value
                for value in (host, mpi_version, fingerprint, git_revision)
            ),
            f"{label}: runtime/build identity is missing",
        )
        hosts.add(host)
        mpi_versions.add(mpi_version)
        fingerprints.add(fingerprint)
        git_revisions.add(git_revision)
        observed_order.append(
            (
                row["cell_id"],
                payload,
                message_count,
                row["sample_index"],
            )
        )
    require(
        observed_order == expected_order,
        f"{transport_name}: factorial grid/sample ordering differs",
    )
    require(len(hosts) == 1, f"{transport_name}: more than one host observed")
    require(
        len(mpi_versions) == 1
        and len(fingerprints) == 1
        and len(git_revisions) == 1,
        f"{transport_name}: runtime/build identity changed within the run",
    )
    return {
        "row_count": len(rows),
        "cell_count": len(payloads) * len(messages),
        "samples_per_cell": repetitions,
        "host": next(iter(hosts)),
        "mpi_library_version": next(iter(mpi_versions)),
        "benchmark_build_fingerprint": next(iter(fingerprints)),
        "git_revision": next(iter(git_revisions)),
        "all_checksums_pass": True,
        "all_samples_pass": True,
    }


def file_record(path: Path, root: Path) -> dict[str, Any]:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        relative = resolved.relative_to(root_resolved)
    except ValueError as error:
        raise CampaignError(f"evidence path escapes campaign: {path}") from error
    require(resolved.is_file(), f"evidence file is missing: {relative}")
    return {
        "path": relative.as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def build_inventory(root: Path) -> dict[str, Any]:
    paths = sorted(
        (
            path
            for directory in ("inputs", "raw")
            for path in (root / directory).rglob("*")
            if path.is_file()
        ),
        key=lambda value: value.relative_to(root).as_posix(),
    )
    environment_path = root / "environment.json"
    require(environment_path.is_file(), "environment record is missing")
    paths.append(environment_path)
    files = [file_record(path, root) for path in paths]
    require(files, "raw inventory is empty")
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": EXPERIMENT,
        "excluded_derived_files": [
            "raw-inventory.json",
            "manifest.json",
            "summary.json",
        ],
        "files": files,
        "inventory_digest": canonical_digest(files),
    }


def verify_inventory(root: Path, inventory: Mapping[str, Any]) -> None:
    require(
        inventory.get("schema_version") == SCHEMA_VERSION
        and inventory.get("experiment") == EXPERIMENT,
        "raw inventory identity differs",
    )
    files = inventory.get("files")
    require(isinstance(files, list) and files, "raw inventory files are missing")
    observed: set[str] = set()
    for record in files:
        require(isinstance(record, dict), "invalid raw inventory record")
        relative = record.get("path")
        require(
            isinstance(relative, str)
            and relative
            and relative not in observed,
            "invalid or duplicate inventory path",
        )
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as error:
            raise CampaignError("inventory path escapes campaign") from error
        require(
            candidate.is_file()
            and candidate.stat().st_size == record.get("bytes")
            and sha256_file(candidate) == record.get("sha256"),
            f"inventory file changed: {relative}",
        )
        observed.add(relative)
    actual = {
        path.relative_to(root).as_posix()
        for directory in ("inputs", "raw")
        for path in (root / directory).rglob("*")
        if path.is_file()
    }
    actual.add("environment.json")
    require(observed == actual, "raw inventory does not exhaust sealed inputs")
    require(
        inventory.get("inventory_digest") == canonical_digest(files),
        "raw inventory aggregate digest differs",
    )


def _probe(command: Sequence[str], cwd: Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        return {
            "command": list(command),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "command": list(command),
            "returncode": None,
            "stdout": "",
            "stderr": str(error),
        }


def source_inventory(repo_root: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for relative in SOURCE_PATHS:
        path = repo_root / relative
        require(path.is_file(), f"sealed source file is missing: {relative}")
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    git_head = _probe(["git", "rev-parse", "HEAD"], repo_root)
    git_status = _probe(["git", "status", "--short"], repo_root)
    record = {
        "files": files,
        "files_digest": canonical_digest(files),
        "git_head": git_head,
        "git_status": git_status,
        "git_status_digest": canonical_digest(git_status),
    }
    record["source_identity_digest"] = canonical_digest(record)
    return record


def environment_record(
    repo_root: Path,
    mpirun: Path,
    binary: Path,
    effective_environment: Mapping[str, str],
) -> dict[str, Any]:
    selected_keys = sorted(
        {
            "LANG",
            "LC_ALL",
            "TZ",
            "PYTHONHASHSEED",
            "PATH",
            "LD_LIBRARY_PATH",
            "CUDA_VISIBLE_DEVICES",
            *(
                key
                for key in effective_environment
                if key.startswith(("OMPI_", "PMIX_", "UCX_", "NCCL_"))
            ),
        }
    )
    selected_environment = {
        key: effective_environment[key]
        for key in selected_keys
        if key in effective_environment
    }
    uname = os.uname()
    record = {
        "captured_at_utc": utc_now(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "uname": {
            "sysname": uname.sysname,
            "nodename": uname.nodename,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
        },
        "selected_environment": selected_environment,
        "selected_environment_digest": canonical_digest(selected_environment),
        "mpirun_version_probe": _probe([str(mpirun), "--version"], repo_root),
        "benchmark_schema_probe": _probe(
            [str(binary), "--describe-schema"], repo_root
        ),
    }
    record["environment_digest"] = canonical_digest(record)
    return record


def _run_transport(
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            env=dict(environment),
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=timeout_seconds,
        )
    except (OSError, UnicodeError, subprocess.TimeoutExpired) as error:
        raise CampaignError(f"MPI transport command failed: {error}") from error


def run_campaign(
    *,
    config_path: Path,
    binary: Path,
    mpirun: Path,
    output_dir: Path,
    smoke: bool,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    repo = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    config_path = config_path.resolve()
    binary = binary.resolve()
    mpirun = mpirun.resolve()
    output_dir = output_dir.resolve()
    require(config_path.is_file(), f"config does not exist: {config_path}")
    require(
        binary.is_file() and os.access(binary, os.X_OK),
        f"benchmark is not executable: {binary}",
    )
    require(
        mpirun.is_file() and os.access(mpirun, os.X_OK),
        f"mpirun is not executable: {mpirun}",
    )
    require(not output_dir.exists(), f"output already exists: {output_dir}")
    config = validate_config(load_json(config_path))
    profile = effective_profile(config, smoke)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging.", dir=output_dir.parent
        )
    )
    try:
        (staging / "inputs").mkdir()
        (staging / "raw").mkdir()
        atomic_json(staging / "inputs" / "config.json", config)
        sources = source_inventory(repo)
        atomic_json(staging / "inputs" / "source-inventory.json", sources)

        environment = os.environ.copy()
        environment.update(config["runner"]["environment"])
        environment_data = environment_record(
            repo, mpirun, binary, environment
        )
        atomic_json(staging / "environment.json", environment_data)

        timeout_seconds = config["runner"]["subprocess_timeout_seconds"]
        runs: list[dict[str, Any]] = []
        common_runtime_identity: dict[str, str] | None = None
        for transport_name in TRANSPORTS:
            command = build_command(mpirun, binary, transport_name, profile)
            result = _run_transport(
                command,
                cwd=repo,
                environment=environment,
                timeout_seconds=timeout_seconds,
            )
            stdout_path = staging / "raw" / f"{transport_name}.jsonl"
            stderr_path = staging / "raw" / f"{transport_name}.stderr.txt"
            atomic_bytes(stdout_path, result.stdout.encode("utf-8"))
            atomic_bytes(stderr_path, result.stderr.encode("utf-8"))
            require(
                result.returncode == 0,
                f"{transport_name} exited {result.returncode}; "
                f"see {stderr_path.name}",
            )
            rows = parse_jsonl(result.stdout, transport_name)
            validation = validate_rows(rows, transport_name, profile)
            runtime_identity = {
                key: validation[key]
                for key in (
                    "host",
                    "mpi_library_version",
                    "benchmark_build_fingerprint",
                    "git_revision",
                )
            }
            if common_runtime_identity is None:
                common_runtime_identity = runtime_identity
            else:
                require(
                    common_runtime_identity == runtime_identity,
                    "VADER and TCP-loopback runtime/build identities differ",
                )
            require(
                "PASS" in result.stderr
                and "scope=single_host_process_transport_calibration"
                in result.stderr
                and "multi_node=false" in result.stderr,
                f"{transport_name}: benchmark completion boundary is missing",
            )
            runs.append(
                {
                    "transport": transport_name,
                    "transport_label": TRANSPORTS[transport_name][
                        "transport_label"
                    ],
                    "command": command,
                    "command_digest": canonical_digest(command),
                    "returncode": result.returncode,
                    "stdout": file_record(stdout_path, staging),
                    "stderr": file_record(stderr_path, staging),
                    "validation": validation,
                }
            )

        inventory = build_inventory(staging)
        verify_inventory(staging, inventory)
        inventory_path = staging / "raw-inventory.json"
        atomic_json(inventory_path, inventory)
        input_config_path = staging / "inputs" / "config.json"
        source_inventory_path = staging / "inputs" / "source-inventory.json"
        environment_path = staging / "environment.json"
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "experiment": EXPERIMENT,
            "status": "sealed",
            "sealed_at_utc": utc_now(),
            "claim_scope": CLAIM_SCOPE,
            "claim_boundary": CLAIM_BOUNDARY,
            "capabilities": CAPABILITIES,
            "profile": profile,
            "config": {
                "original_path": str(config_path),
                "original_file_sha256": sha256_file(config_path),
                "canonical_digest": canonical_digest(config),
                "sealed_copy": file_record(input_config_path, staging),
            },
            "source": {
                "inventory": file_record(source_inventory_path, staging),
                "source_identity_digest": sources["source_identity_digest"],
            },
            "build": {
                "binary_path": str(binary),
                "binary_name": binary.name,
                "binary_sha256": sha256_file(binary),
            },
            "runtime": {
                "mpirun_path": str(mpirun),
                "mpirun_sha256": sha256_file(mpirun),
                "environment": file_record(environment_path, staging),
                "environment_digest": environment_data["environment_digest"],
                "common_identity": common_runtime_identity,
            },
            "transport_runs": runs,
            "raw_inventory": {
                "path": "raw-inventory.json",
                "sha256": sha256_file(inventory_path),
                "inventory_digest": inventory["inventory_digest"],
            },
            "paper_eligible": profile["paper_eligible"],
            "all_checksums_pass": True,
            "all_samples_pass": True,
        }
        manifest["manifest_digest"] = canonical_digest(manifest)
        atomic_json(staging / "manifest.json", manifest)
        os.replace(staging, output_dir)
        return manifest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _resolve_executable(value: str, label: str) -> Path:
    candidate = Path(value)
    if candidate.parent != Path(".") or candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        found = shutil.which(value)
        require(found is not None, f"{label} not found on PATH: {value}")
        resolved = Path(found).resolve()
    require(
        resolved.is_file() and os.access(resolved, os.X_OK),
        f"{label} is not executable: {resolved}",
    )
    return resolved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Seal VADER and forced TCP-loopback host-buffer calibration. "
            "Scope: same-host process transport only; never OrbitScale "
            "end-to-end, multi-node, or physical-network evidence."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root
        / "configs"
        / "experiments"
        / "orbitscale-mpi-transport.json",
    )
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--mpirun", default="mpirun")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "run the full grid with 1 warmup/3 measured samples; sealed as "
            "development-only and paper_eligible=false"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_args(argv)
    try:
        manifest = run_campaign(
            config_path=arguments.config,
            binary=arguments.binary,
            mpirun=_resolve_executable(arguments.mpirun, "mpirun"),
            output_dir=arguments.output_dir,
            smoke=arguments.smoke,
        )
    except CampaignError as error:
        print(f"run_orbitscale_mpi_transport.py: ERROR: {error}", file=sys.stderr)
        return 2
    print(
        "OrbitScale MPI transport campaign sealed: "
        f"{manifest['manifest_digest']}; "
        f"profile={manifest['profile']['name']}; "
        f"paper_eligible={str(manifest['paper_eligible']).lower()}; "
        f"scope={CLAIM_SCOPE}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
