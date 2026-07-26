#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
config_path="${repo_root}/configs/experiments/jetson-gate-algebra.json"
build_dir=${SPARSEQ_BUILD_DIR:-"${repo_root}/build/jetson-sm110"}
raw_root_override=${SPARSEQ_GATE_ALGEBRA_RAW_ROOT:-}
run_id=
mode=full
skip_build=false
build_type=${SPARSEQ_BUILD_TYPE:-Release}
cuda_architectures=${SPARSEQ_CUDA_ARCHITECTURES:-110}

usage() {
  cat <<'EOF'
usage: scripts/run_gate_algebra_study.sh [options]

Run the randomized Jetson gate-algebra experiment and seal its raw artifact.

Options:
  --smoke             Run the small, 27-process validation campaign.
  --config FILE       Experiment configuration JSON.
  --build-dir DIR     CUDA build directory.
  --raw-root DIR      Parent directory for the immutable run artifact.
  --run-id ID         Stable run identifier (default: UTC timestamp).
  --skip-build        Reuse an existing sparseq-run binary.
  -h, --help          Show this help.

Environment:
  SPARSEQ_CLOCKS_VERIFIED=1
      Record an operator assertion that Jetson clocks were locked. This flag is
      necessary but never sufficient for claim eligibility: timestamped
      telemetry must also satisfy the platform evidence_clock_contract.
  SPARSEQ_POWER_PROFILE=VALUE
      Optional explicit power-profile label. No other environment variables are
      copied into the artifact.
EOF
}

while (($# > 0)); do
  case "$1" in
    --smoke)
      mode=smoke
      shift
      ;;
    --config)
      [[ $# -ge 2 ]] || {
        echo "--config requires a value" >&2
        exit 2
      }
      config_path=$2
      shift 2
      ;;
    --build-dir)
      [[ $# -ge 2 ]] || {
        echo "--build-dir requires a value" >&2
        exit 2
      }
      build_dir=$2
      shift 2
      ;;
    --raw-root)
      [[ $# -ge 2 ]] || {
        echo "--raw-root requires a value" >&2
        exit 2
      }
      raw_root_override=$2
      shift 2
      ;;
    --run-id)
      [[ $# -ge 2 ]] || {
        echo "--run-id requires a value" >&2
        exit 2
      }
      run_id=$2
      shift 2
      ;;
    --skip-build)
      skip_build=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${config_path}" ]]; then
  echo "experiment config not found: ${config_path}" >&2
  exit 1
fi
if [[ -z "${run_id}" ]]; then
  run_id=$(date -u +%Y%m%dT%H%M%SZ)
  if [[ "${mode}" == smoke ]]; then
    run_id+="-smoke"
  fi
fi
if [[ ! "${run_id}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "run ID must contain only letters, digits, '.', '_' and '-': ${run_id}" >&2
  exit 2
fi

if [[ "${skip_build}" == false ]]; then
  cmake -S "${repo_root}" -B "${build_dir}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${build_type}" \
    -DCMAKE_CUDA_ARCHITECTURES="${cuda_architectures}" \
    -DSPARSEQ_ENABLE_CUDA=ON \
    -DSPARSEQ_BUILD_TESTS=ON \
    -DSPARSEQ_BUILD_BENCHMARKS=ON
  cmake --build "${build_dir}" --parallel --target sparseq-run
fi

runner="${build_dir}/sparseq-run"
if [[ ! -x "${runner}" ]]; then
  echo "CUDA runner is missing or not executable: ${runner}" >&2
  exit 1
fi

python3 - \
  "${repo_root}" \
  "${config_path}" \
  "${runner}" \
  "${raw_root_override}" \
  "${run_id}" \
  "${mode}" \
  "${BASH_SOURCE[0]}" <<'PY'
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import pathlib
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterable


REPO_ROOT = pathlib.Path(sys.argv[1]).resolve()
CONFIG_PATH = pathlib.Path(sys.argv[2]).resolve()
RUNNER = pathlib.Path(sys.argv[3]).resolve()
RAW_ROOT_OVERRIDE = sys.argv[4]
RUN_ID = sys.argv[5]
MODE = sys.argv[6]
SCRIPT_PATH = pathlib.Path(sys.argv[7]).resolve()

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from evidence_contract import (  # noqa: E402
    compare_correctness_evidence,
    validate_final_state_evidence,
)
from jetson_telemetry import (  # noqa: E402
    TegrastatsCapture,
    evaluate_claim_qualification,
    join_tasks_to_samples,
    preflight_qualification,
)

REQUIRED_VARIANTS = {
    "dense_cuda",
    "sparse_generic",
    "eager_metadata",
    "trace_off",
    "deferred_program",
    "affine_compiler",
    "active_id_planner_experimental",
}
REQUIRED_GATES = {"x", "y", "z", "s", "heldout", "swap_external"}
DEFERRED_VARIANTS = {
    "deferred_program",
    "affine_compiler",
    "active_id_planner_experimental",
}
AFFINE_COMPILER_VARIANTS = {
    "affine_compiler",
    "active_id_planner_experimental",
}
DIAGNOSTIC_VARIANTS = {"deferred_program", "affine_compiler"}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: pathlib.Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary = pathlib.Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_json(path: pathlib.Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_bytes(value) + b"\n")


def append_jsonl(path: pathlib.Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_json(path: pathlib.Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def checked_relative(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def run_capture(command: list[str], timeout: float = 5.0) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout[-16384:],
            "stderr": result.stderr[-4096:],
        }
    except (FileNotFoundError, PermissionError, subprocess.TimeoutExpired) as error:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(error).__name__}: {error}",
        }


def git_provenance() -> dict[str, Any]:
    revision = run_capture(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], timeout=3.0
    )
    if revision["returncode"] != 0:
        return {"git_sha": "unknown", "git_dirty": None}
    status = run_capture(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain=v1"], timeout=5.0
    )
    return {
        "git_sha": revision["stdout"].strip(),
        "git_dirty": status["returncode"] != 0 or bool(status["stdout"].strip()),
    }


def source_hashes(platform_path: pathlib.Path) -> dict[str, str]:
    candidates = [
        CONFIG_PATH,
        SCRIPT_PATH,
        platform_path,
        RUNNER,
        REPO_ROOT / "CMakeLists.txt",
        REPO_ROOT / "apps" / "sparseq_run.cpp",
        REPO_ROOT / "scripts" / "evidence_contract.py",
        REPO_ROOT / "scripts" / "jetson_telemetry.py",
    ]
    for directory in (
        REPO_ROOT / "include" / "sparseq",
        REPO_ROOT / "src" / "core",
        REPO_ROOT / "src" / "cuda",
    ):
        if directory.is_dir():
            candidates.extend(path for path in directory.rglob("*") if path.is_file())
    result: dict[str, str] = {}
    for path in sorted(set(candidates)):
        if path.is_file():
            result[checked_relative(path, REPO_ROOT)] = sha256_file(path)
    return result


def command_available(name: str) -> bool:
    result = run_capture(["sh", "-c", f"command -v {name}"], timeout=2.0)
    return result["returncode"] == 0 and bool(result["stdout"].strip())


def power_provenance(
    config: dict[str, Any], platform_profile: dict[str, Any]
) -> dict[str, Any]:
    nvpmodel = (
        run_capture(["nvpmodel", "-q"], timeout=5.0)
        if command_available("nvpmodel")
        else {
            "command": ["nvpmodel", "-q"],
            "returncode": None,
            "stdout": "",
            "stderr": "not found",
        }
    )
    clocks = (
        run_capture(["jetson_clocks", "--show"], timeout=10.0)
        if command_available("jetson_clocks")
        else {
            "command": ["jetson_clocks", "--show"],
            "returncode": None,
            "stdout": "",
            "stderr": "not found",
        }
    )
    clock_lock_asserted = os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    thermal_config = config["thermal"]
    if (
        thermal_config.get("require_clock_verification", False)
        and not clock_lock_asserted
    ):
        raise RuntimeError(
            "config requires an operator clock-lock assertion; set "
            "SPARSEQ_CLOCKS_VERIFIED=1 only after locking the clocks. The "
            "assertion alone never makes the artifact claim-eligible"
        )
    first_line = next(
        (line.strip() for line in nvpmodel["stdout"].splitlines() if line.strip()),
        "power-profile-unknown",
    )
    explicit_profile = os.environ.get("SPARSEQ_POWER_PROFILE", "").strip()
    power_label = explicit_profile or first_line
    power_label = re.sub(r"[^A-Za-z0-9 .,:;_+=/@()-]", "?", power_label)[:256]
    power_label += ";clocks=" + (
        "operator-asserted" if clock_lock_asserted else "unasserted"
    )
    qualification = preflight_qualification(
        platform_profile, operator_lock_asserted=clock_lock_asserted
    )
    return {
        "nvpmodel": nvpmodel,
        "jetson_clocks_show": clocks,
        "clock_lock_asserted_by_operator": clock_lock_asserted,
        "operator_assertion_is_sufficient": False,
        "power_profile_label": power_label,
        "qualification": qualification["qualification"],
        "qualification_evidence": qualification,
    }


def validate_matrix(matrix: Any, width: int, gate_id: str) -> None:
    if not isinstance(matrix, list) or len(matrix) != width:
        raise ValueError(f"{gate_id}: matrix must contain {width} entries")
    for entry in matrix:
        if isinstance(entry, bool):
            raise ValueError(f"{gate_id}: boolean is not a matrix scalar")
        if isinstance(entry, (int, float)):
            continue
        if (
            isinstance(entry, list)
            and len(entry) == 2
            and all(isinstance(component, (int, float)) for component in entry)
        ):
            continue
        raise ValueError(f"{gate_id}: invalid real/complex matrix entry {entry!r}")


def active_block_count(density: float, logical_blocks: int) -> int:
    raw = density * logical_blocks
    count = int(round(raw))
    if count <= 0 or count > logical_blocks or not math.isclose(
        raw, count, rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise ValueError(
            f"density {density} does not select an exact positive block count "
            f"from {logical_blocks} logical blocks"
        )
    if count & (count - 1):
        raise ValueError(f"density {density} selects non-power-of-two count {count}")
    return count


def validate_and_select(
    config: dict[str, Any],
) -> tuple[
    int,
    int,
    list[int],
    int,
    list[float],
    list[int],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
]:
    if config.get("schema_version") != 1:
        raise ValueError("unsupported experiment schema_version")
    if config.get("experiment") != "jetson-gate-algebra":
        raise ValueError("unexpected experiment name")
    variants = config.get("variants")
    gates = config.get("gates")
    if not isinstance(variants, list) or not isinstance(gates, list):
        raise ValueError("variants and gates must be arrays")
    variant_map = {variant["id"]: variant for variant in variants}
    gate_map = {gate["id"]: gate for gate in gates}
    if len(variant_map) != len(variants) or set(variant_map) != REQUIRED_VARIANTS:
        raise ValueError(
            f"variant IDs must be exactly {sorted(REQUIRED_VARIANTS)}"
        )
    if len(gate_map) != len(gates) or set(gate_map) != REQUIRED_GATES:
        raise ValueError(f"gate IDs must be exactly {sorted(REQUIRED_GATES)}")

    expected_variants = {
        "dense_cuda": (
            "dense_cuda",
            False,
            False,
            False,
            True,
            False,
            False,
        ),
        "sparse_generic": (
            "block_sparse_cuda",
            False,
            False,
            False,
            True,
            False,
            True,
        ),
        "eager_metadata": (
            "block_sparse_cuda",
            True,
            False,
            False,
            True,
            False,
            True,
        ),
        "trace_off": (
            "block_sparse_cuda",
            True,
            False,
            False,
            True,
            False,
            False,
        ),
        "deferred_program": (
            "block_sparse_cuda",
            True,
            True,
            False,
            True,
            False,
            False,
        ),
        "affine_compiler": (
            "block_sparse_cuda",
            True,
            True,
            True,
            True,
            False,
            False,
        ),
        "active_id_planner_experimental": (
            "block_sparse_cuda",
            True,
            True,
            True,
            True,
            True,
            False,
        ),
    }
    for variant_id, expected in expected_variants.items():
        variant = variant_map[variant_id]
        observed = (
            variant.get("backend"),
            variant.get("certified_support"),
            variant.get("deferred_monomial_epoch"),
            variant.get("affine_phase_compiler"),
            variant.get("block_phase_frame"),
            variant.get("active_id_orbit_planner"),
            variant.get("trace_orbit_activity"),
        )
        if observed != expected:
            raise ValueError(
                f"{variant_id}: backend/feature flags {observed!r} != {expected!r}"
            )

    for gate_id, gate in gate_map.items():
        selector = gate.get("target_selector")
        expected_selector = (
            "two_lowest_external"
            if gate_id == "swap_external"
            else "lowest_external"
        )
        if selector != expected_selector:
            raise ValueError(
                f"{gate_id}: expected target_selector={expected_selector}"
            )
        validate_matrix(gate.get("matrix"), 16 if gate_id == "swap_external" else 4, gate_id)

    if MODE == "smoke":
        smoke = config.get("smoke")
        if not isinstance(smoke, dict):
            raise ValueError("smoke override is missing")
        qubits = int(smoke["qubits"])
        block_bits = int(smoke["block_bits"])
        seeds = [int(value) for value in smoke["fixed_seeds"]]
        thermal_epochs = int(smoke["thermal_epochs"])
        densities = [float(value) for value in smoke["requested_block_densities"]]
        epoch_lengths = [int(value) for value in smoke["epoch_lengths"]]
        selected_variants = [variant_map[value] for value in smoke["variant_ids"]]
        selected_gates = [gate_map[value] for value in smoke["gate_ids"]]
        max_raw_bytes = int(smoke["max_raw_bytes"])
    else:
        qubits = int(config["qubits"])
        block_bits = int(config["block_bits"])
        seeds = [int(value) for value in config["fixed_seeds"]]
        thermal_epochs = int(config["thermal_epochs"])
        densities = [float(value) for value in config["requested_block_densities"]]
        epoch_lengths = [int(value) for value in config["epoch_lengths"]]
        selected_variants = variants
        selected_gates = gates
        max_raw_bytes = int(config["artifact"]["max_raw_bytes"])

    if qubits <= block_bits + 2:
        raise ValueError("the study requires at least three external qubits")
    if not 1 <= block_bits < qubits <= 30:
        raise ValueError("invalid qubits/block_bits")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("fixed seeds must be unique non-negative integers")
    if thermal_epochs <= 0 or thermal_epochs > len(seeds):
        raise ValueError("thermal_epochs must be in [1, number of seeds]")
    if any(length <= 0 for length in epoch_lengths):
        raise ValueError("epoch lengths must be positive")
    if max_raw_bytes <= 0:
        raise ValueError("max_raw_bytes must be positive")
    logical_blocks = 1 << (qubits - block_bits)
    for density in densities:
        active_block_count(density, logical_blocks)
    if config["materialization_boundary"].get("target_selector") != "highest_external":
        raise ValueError("the forced boundary must target the highest external bit")
    if config["state_preparation"].get("method") != "external_hadamard_prefix":
        raise ValueError("unsupported state preparation method")
    interval_ms = config.get("thermal", {}).get("tegrastats_interval_ms")
    if (
        isinstance(interval_ms, bool)
        or not isinstance(interval_ms, int)
        or interval_ms < 100
        or interval_ms > 200
    ):
        raise ValueError("tegrastats_interval_ms must be in [100, 200]")
    if (
        config["thermal"].get("qualification_if_unverified")
        != "exploratory_only"
    ):
        raise ValueError(
            "unverified telemetry must remain exploratory_only"
        )
    return (
        qubits,
        block_bits,
        seeds,
        thermal_epochs,
        densities,
        epoch_lengths,
        selected_variants,
        selected_gates,
        max_raw_bytes,
    )


def resolve_repo_path(value: str) -> pathlib.Path:
    path = pathlib.Path(value)
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def gate_targets(selector: str, qubits: int, block_bits: int) -> list[int]:
    if selector == "lowest_external":
        return [block_bits]
    if selector == "two_lowest_external":
        return [block_bits, block_bits + 1]
    if selector == "highest_external":
        return [qubits - 1]
    raise ValueError(f"unknown target selector: {selector}")


def make_gate(
    spec: dict[str, Any], qubits: int, block_bits: int, *, name: str | None = None
) -> dict[str, Any]:
    return {
        "name": name or str(spec["name"]),
        "targets": gate_targets(spec["target_selector"], qubits, block_bits),
        "controls": [],
        "matrix": spec["matrix"],
    }


def make_circuit(
    config: dict[str, Any],
    qubits: int,
    block_bits: int,
    seed: int,
    density: float,
    epoch_length: int,
    gate_spec: dict[str, Any],
    append_boundary: bool,
) -> tuple[dict[str, Any], dict[str, int]]:
    logical_blocks = 1 << (qubits - block_bits)
    active_blocks = active_block_count(density, logical_blocks)
    active_qubits = active_blocks.bit_length() - 1
    h_matrix = config["materialization_boundary"]["matrix"]
    gates: list[dict[str, Any]] = []
    for index, target in enumerate(range(block_bits, block_bits + active_qubits)):
        gates.append(
            {
                "name": f"density_prepare_h_{index}",
                "targets": [target],
                "controls": [],
                "matrix": h_matrix,
            }
        )
    if active_qubits > 0:
        recert = config["state_preparation"][
            "recertification_gate_after_nonempty_prefix"
        ]
        gates.append(
            make_gate(
                recert,
                qubits,
                block_bits,
                name=str(recert["name"]),
            )
        )
    preparation_gate_count = len(gates)
    for index in range(epoch_length):
        gates.append(
            make_gate(
                gate_spec,
                qubits,
                block_bits,
                name=f"{gate_spec['name']}_epoch_{index}",
            )
        )
    boundary_index = -1
    if append_boundary:
        boundary = config["materialization_boundary"]
        boundary_index = len(gates)
        gates.append(
            make_gate(
                boundary,
                qubits,
                block_bits,
                name=str(boundary["name"]),
            )
        )
    circuit = {
        "schema_version": 1,
        "num_qubits": qubits,
        "seed": seed,
        "gates": gates,
    }
    indexes = {
        "preparation_gate_count": preparation_gate_count,
        "epoch_start_index": preparation_gate_count,
        "boundary_index": boundary_index,
        "active_blocks": active_blocks,
        "logical_blocks": logical_blocks,
    }
    return circuit, indexes


def snapshot_thermal() -> dict[str, Any]:
    captured_at_utc = utc_now()
    captured_at_monotonic_ns = time.monotonic_ns()
    zones: list[dict[str, Any]] = []
    for zone in sorted(pathlib.Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            zone_type = (zone / "type").read_text(encoding="utf-8").strip()
            temperature = int((zone / "temp").read_text(encoding="utf-8").strip())
            zones.append(
                {
                    "zone": zone.name,
                    "type": zone_type,
                    "temperature_millicelsius": temperature,
                }
            )
        except (OSError, ValueError, TypeError):
            continue
    return {
        "captured_at_utc": captured_at_utc,
        "captured_at_monotonic_ns": captured_at_monotonic_ns,
        "monotonic_clock": "CLOCK_MONOTONIC",
        "thermal_zones": zones,
        "nvpmodel": run_capture(["nvpmodel", "-q"], timeout=5.0),
        "jetson_clocks_show": run_capture(
            ["jetson_clocks", "--show"], timeout=10.0
        ),
    }


def start_tegrastats(
    raw_path: pathlib.Path,
    parsed_path: pathlib.Path,
    interval_ms: int,
    thermal_epoch: int,
) -> TegrastatsCapture:
    return TegrastatsCapture.start(
        raw_path=raw_path,
        parsed_path=parsed_path,
        interval_ms=interval_ms,
        thermal_epoch=thermal_epoch,
    )


def stop_tegrastats(capture: TegrastatsCapture) -> None:
    capture.stop()


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            records.append(value)
    return records


def rewrite_jsonl(
    path: pathlib.Path, transform: Any
) -> None:
    records = load_jsonl(path)
    output = bytearray()
    for record in records:
        updated = transform(record)
        if not isinstance(updated, dict):
            raise TypeError("JSONL transform must return an object")
        output.extend(canonical_bytes(updated) + b"\n")
    atomic_write_bytes(path, bytes(output))


def tree_size(root: pathlib.Path) -> int:
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            total += path.stat().st_size
    return total


def bool_flag(enabled: bool, positive: str, negative: str) -> str:
    return positive if enabled else negative


def runner_command(
    *,
    circuit_path: pathlib.Path,
    backend: str,
    precision: str,
    block_bits: int,
    platform_path: pathlib.Path,
    trace_orbit_activity: bool,
    certified_support: bool,
    deferred_monomial_epoch: bool,
    affine_phase_compiler: bool,
    block_phase_frame: bool,
    active_id_orbit_planner: bool,
    final_state_evidence: bool,
    verify_final_state: bool,
) -> list[str]:
    return [
        str(RUNNER),
        "--circuit",
        str(circuit_path),
        "--backend",
        backend,
        "--precision",
        precision,
        "--block-bits",
        str(block_bits),
        "--platform",
        str(platform_path),
        "--no-verify-each-gate",
        bool_flag(
            verify_final_state,
            "--verify-final-state",
            "--no-verify-final-state",
        ),
        "--verification-backend",
        "dense_cuda",
        "--no-trace-nonzero-amplitudes",
        bool_flag(
            trace_orbit_activity,
            "--trace-orbit-activity",
            "--no-trace-orbit-activity",
        ),
        bool_flag(
            certified_support,
            "--certified-support",
            "--no-certified-support",
        ),
        bool_flag(
            deferred_monomial_epoch,
            "--deferred-monomial-epoch",
            "--no-deferred-monomial-epoch",
        ),
        bool_flag(
            affine_phase_compiler,
            "--affine-phase-compiler",
            "--no-affine-phase-compiler",
        ),
        bool_flag(
            block_phase_frame,
            "--block-phase-frame",
            "--no-block-phase-frame",
        ),
        bool_flag(
            active_id_orbit_planner,
            "--active-id-orbit-planner",
            "--no-active-id-orbit-planner",
        ),
        bool_flag(
            final_state_evidence,
            "--final-state-evidence",
            "--no-final-state-evidence",
        ),
        "--output",
        "-",
    ]


def trace_sum(traces: list[dict[str, Any]]) -> float:
    return float(sum(float(trace["elapsed_ns"]) for trace in traces))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def validate_record(
    record: dict[str, Any],
    task: dict[str, Any],
    variant: dict[str, Any],
) -> dict[str, Any]:
    traces = record.get("gate_traces")
    require(isinstance(traces, list), "gate_traces is not an array")
    preparation_count = int(task["preparation_gate_count"])
    epoch_length = int(task["epoch_length"])
    boundary_count = 1 if task["append_boundary"] else 0
    expected_gates = preparation_count + epoch_length + boundary_count
    require(record.get("status") == "PASS", "runner record status is not PASS")
    require(
        record.get("gates_applied") == expected_gates,
        f"gates_applied={record.get('gates_applied')} expected={expected_gates}",
    )
    require(len(traces) == expected_gates, "gate trace count mismatch")
    require(record.get("backend") == variant["backend"], "backend mismatch")
    require(record.get("precision") == task["precision"], "precision mismatch")
    require(record.get("qubits") == task["qubits"], "qubit count mismatch")
    require(record.get("block_bits") == task["block_bits"], "block_bits mismatch")
    require(record.get("seed") == task["seed"], "seed mismatch")
    require(
        record.get("trace_orbit_activity") is variant["trace_orbit_activity"],
        "trace_orbit_activity flag mismatch",
    )
    require(
        record.get("certified_support_fast_path")
        is variant["certified_support"],
        "certified_support flag mismatch",
    )
    require(
        record.get("deferred_monomial_epoch")
        is variant["deferred_monomial_epoch"],
        "deferred_monomial_epoch flag mismatch",
    )
    require(
        record.get("affine_phase_compiler")
        is variant["affine_phase_compiler"],
        "affine_phase_compiler flag mismatch",
    )
    require(
        record.get("block_phase_frame") is variant["block_phase_frame"],
        "block_phase_frame flag mismatch",
    )
    require(
        record.get("active_id_orbit_planner")
        is variant["active_id_orbit_planner"],
        "active_id_orbit_planner flag mismatch",
    )
    require(record.get("verification_requested") is False, "verification entered timing")
    require(
        record.get("trace_nonzero_amplitudes") is False,
        "nonzero-amplitude trace entered timing",
    )
    require(
        record.get("final_state_evidence_requested") is False,
        "final-state export entered the performance invocation",
    )
    require(
        record.get("final_state_evidence_scope") == "not_requested"
        and record.get("final_state_digest") is None
        and record.get("final_state_semantic_digest") is None
        and record.get("exact_support_digest") is None,
        "performance invocation emitted timer-external correctness evidence",
    )
    structural_decisions = record.get("structural_zero_decisions")
    structural_false_zeros = record.get("structural_false_zero_events")
    require(
        isinstance(structural_decisions, int)
        and not isinstance(structural_decisions, bool)
        and structural_decisions >= 0
        and structural_false_zeros == 0,
        "performance invocation lacks backend-internal zero counters",
    )
    if record.get("backend") == "dense_cuda":
        require(
            record.get("structural_zero_authority") == "not_applicable"
            and structural_decisions == 0
            and record.get("structural_false_zero_measurement")
            == "not_applicable_no_structural_zero_deletion",
            "dense invocation fabricated a structural deletion",
        )
    else:
        require(
            record.get("structural_zero_authority")
            == "exact_candidate_payload_witness"
            and record.get("structural_false_zero_measurement")
            == (
                "backend_internal_prepublication_"
                "exact_candidate_payload_witness"
            ),
            "sparse invocation lacks prepublication payload authority",
        )
    require(
        isinstance(record.get("circuit_semantic_digest"), str)
        and str(record["circuit_semantic_digest"]).startswith("sha256:"),
        "circuit semantic digest is missing",
    )

    preparation = traces[:preparation_count]
    epoch = traces[preparation_count : preparation_count + epoch_length]
    boundary = traces[-1:] if task["append_boundary"] else []
    final_trace = traces[-1]
    pending_at_end = int(final_trace["metadata_program_actions_pending"])
    flushed_at_boundary = (
        int(boundary[0]["metadata_program_actions_flushed"]) if boundary else 0
    )

    if variant["id"] in DEFERRED_VARIANTS:
        expected_motion = (
            "metadata_affine_compose"
            if variant["id"] in AFFINE_COMPILER_VARIANTS
            else "metadata_program_append"
        )
        for offset, trace in enumerate(epoch, start=1):
            require(
                trace["data_motion"] == expected_motion,
                "deferred epoch used the wrong metadata data path",
            )
            require(trace["payload_stationary"] is True, "deferred payload moved")
            require(
                trace["payload_traffic_exact"] is True,
                "deferred payload accounting is not exact",
            )
            require(trace["payload_bytes_read"] == 0, "deferred payload was read")
            require(trace["payload_bytes_written"] == 0, "deferred payload was written")
            require(
                trace["metadata_program_actions_pending"] == offset,
                "deferred pending-action depth is not contiguous",
            )
        if task["append_boundary"]:
            require(
                boundary[0]["metadata_program_flushed"] is True,
                "forced boundary did not report a program flush",
            )
            require(
                flushed_at_boundary == epoch_length,
                "forced boundary flushed the wrong action count",
            )
            require(pending_at_end == 0, "forced boundary left pending work")
            expected_directory_materialization = not bool(
                variant["active_id_orbit_planner"]
            )
            require(
                boundary[0]["directory_materialized"]
                is expected_directory_materialization,
                "forced external mixing used the wrong inverse-map path",
            )
        else:
            require(
                pending_at_end == epoch_length,
                "enqueue diagnostic did not retain the full pending epoch",
            )
    else:
        require(
            all(
                trace["data_motion"]
                not in {"metadata_program_append", "metadata_affine_compose"}
                for trace in epoch
            ),
            "non-deferred variant entered a deferred metadata path",
        )
        require(pending_at_end == 0, "non-deferred variant left pending work")

    if task["claim_eligible"]:
        require(task["append_boundary"], "claim-eligible task has no boundary")
        require(pending_at_end == 0, "claim-eligible task ends with pending work")
    else:
        require(
            task["phase"] == "enqueue_only_diagnostic"
            and variant["id"] in DIAGNOSTIC_VARIANTS,
            "unexpected claim-ineligible task",
        )

    preparation_ns = trace_sum(preparation)
    enqueue_ns = trace_sum(epoch)
    boundary_ns = trace_sum(boundary)
    return {
        "preparation_backend_trace_ns": preparation_ns,
        "enqueue_backend_trace_ns": enqueue_ns,
        "boundary_backend_trace_ns": boundary_ns,
        "canonicalized_epoch_backend_trace_ns": (
            enqueue_ns + boundary_ns if task["append_boundary"] else None
        ),
        "pending_metadata_actions_at_end": pending_at_end,
        "flushed_metadata_actions_at_boundary": flushed_at_boundary,
        "settlement_method": (
            "forced_external_mixing_canonicalization"
            if task["append_boundary"]
            else "none_enqueue_only_diagnostic"
        ),
        "final_export_measured": False,
    }


def normalized_cost(record: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "study_schema_version",
        "run_id",
        "task_id",
        "mode",
        "variant",
        "gate_id",
        "seed",
        "requested_block_density",
        "realized_block_density",
        "active_blocks",
        "logical_blocks",
        "epoch_length",
        "thermal_epoch",
        "global_randomized_order",
        "phase",
        "claim_eligible",
        "claim_eligibility_scope",
        "performance_claim_eligible",
        "qualification",
        "clock_lock_asserted_by_operator",
        "task_started_at_utc",
        "task_completed_at_utc",
        "task_started_at_monotonic_ns",
        "task_completed_at_monotonic_ns",
        "task_monotonic_duration_ns",
        "telemetry_join_status",
        "telemetry_coverage_method",
        "telemetry_samples_within_task",
        "telemetry_nearest_before_gap_ns",
        "telemetry_nearest_after_gap_ns",
        "circuit_digest",
        "circuit_semantic_digest",
        "circuit_source_sha256",
        "elapsed_ns",
        "backend_timed_region_ns",
        "process_wall_ns",
        "preparation_backend_trace_ns",
        "enqueue_backend_trace_ns",
        "boundary_backend_trace_ns",
        "canonicalized_epoch_backend_trace_ns",
        "pending_metadata_actions_at_end",
        "flushed_metadata_actions_at_boundary",
        "settlement_method",
        "final_export_measured",
        "peak_allocated_bytes",
    )
    return {field: record.get(field) for field in fields}


def seal_run(run_dir: pathlib.Path) -> dict[str, Any]:
    excluded = {"seal.sha256", "SEALED.json"}
    entries: list[tuple[str, str]] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in excluded:
            continue
        entries.append((sha256_file(path), relative))
    seal_text = "".join(f"{digest}  {relative}\n" for digest, relative in entries)
    seal_path = run_dir / "seal.sha256"
    atomic_write_bytes(seal_path, seal_text.encode("utf-8"))
    seal_digest = sha256_file(seal_path)
    marker = {
        "schema_version": 1,
        "status": "SEALED",
        "algorithm": "sha256",
        "sealed_at": utc_now(),
        "seal_file": "seal.sha256",
        "seal_sha256": seal_digest,
        "sealed_file_count": len(entries),
        "mutation_policy": "any subsequent mutation invalidates seal.sha256",
    }
    atomic_write_json(run_dir / "SEALED.json", marker)
    return marker


def main() -> None:
    config = load_json(CONFIG_PATH)
    (
        qubits,
        block_bits,
        seeds,
        thermal_epochs,
        densities,
        epoch_lengths,
        variants,
        gates,
        max_raw_bytes,
    ) = validate_and_select(config)
    platform_path = resolve_repo_path(config["platform_profile"])
    if not platform_path.is_file():
        raise FileNotFoundError(f"platform profile not found: {platform_path}")
    platform_profile = load_json(platform_path)

    configured_root = resolve_repo_path(config["artifact"]["raw_root"])
    raw_root = (
        resolve_repo_path(RAW_ROOT_OVERRIDE)
        if RAW_ROOT_OVERRIDE
        else configured_root
    )
    raw_root.mkdir(parents=True, exist_ok=True)
    run_dir = raw_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing run artifact: {run_dir}"
        )
    run_dir.mkdir()
    (run_dir / "circuits").mkdir()
    (run_dir / "thermal").mkdir()

    power = power_provenance(config, platform_profile)
    config_digest = sha256_file(CONFIG_PATH)
    sources = source_hashes(platform_path)
    expected_primary = (
        len(seeds)
        * len(densities)
        * len(epoch_lengths)
        * len(gates)
        * len(variants)
    )
    diagnostic_variant_count = sum(
        variant["id"] in DIAGNOSTIC_VARIANTS
        for variant in variants
    )
    expected_diagnostics = (
        len(seeds)
        * len(densities)
        * len(epoch_lengths)
        * len(gates)
        * diagnostic_variant_count
    )
    expected_tasks = expected_primary + expected_diagnostics
    started_at = utc_now()
    provenance = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "mode": MODE,
        "run_id": RUN_ID,
        "started_at": started_at,
        "repo_root": str(REPO_ROOT),
        "config": checked_relative(CONFIG_PATH, REPO_ROOT),
        "config_sha256": config_digest,
        "platform_profile": checked_relative(platform_path, REPO_ROOT),
        "runner": checked_relative(RUNNER, REPO_ROOT),
        "runner_sha256": sha256_file(RUNNER),
        "host": {
            "hostname": platform.node(),
            "kernel": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "git": git_provenance(),
        "power_and_clocks": power,
        "qualification": power["qualification"],
        "qualification_stage": "preflight_before_timestamped_telemetry",
        "source_sha256": sources,
        "selected_axes": {
            "qubits": qubits,
            "block_bits": block_bits,
            "precision": config["precision"],
            "seeds": seeds,
            "thermal_epochs": thermal_epochs,
            "densities": densities,
            "epoch_lengths": epoch_lengths,
            "variants": [variant["id"] for variant in variants],
            "gates": [gate["id"] for gate in gates],
        },
        "expected_tasks": {
            "claim_eligible_forced_boundary": expected_primary,
            "claim_ineligible_enqueue_diagnostic": expected_diagnostics,
            "total": expected_tasks,
        },
        "timing_contract": config["timing_contract"],
        "timestamp_contract": {
            "utc_clock": "CLOCK_REALTIME formatted as UTC ISO-8601",
            "interval_clock": "CLOCK_MONOTONIC via time.monotonic_ns",
            "task_fields": [
                "task_started_at_utc",
                "task_completed_at_utc",
                "task_started_at_monotonic_ns",
                "task_completed_at_monotonic_ns",
            ],
            "tegrastats_interval_ms": int(
                config["thermal"]["tegrastats_interval_ms"]
            ),
            "join": (
                "same-epoch within-task samples or bounded bracketing samples; "
                "all raw, parsed, and join files are covered by the final seal"
            ),
        },
        "settlement_contract": {
            "claim_path": "forced external H mixing boundary",
            "separate_costs": "enqueue_backend_trace_ns and boundary_backend_trace_ns",
            "combined_cost": "canonicalized_epoch_backend_trace_ns",
            "primary_end_to_end_cost": "elapsed_ns",
            "final_export_measured": False,
            "enqueue_only_diagnostic_claim_eligible": False,
        },
        "correctness_contract": {
            "schedule_position": (
                "after every timed thermal block; never interleaved with "
                "performance tasks"
            ),
            "numerical_oracle": (
                "same-precision dense_cuda final-state differential with "
                "relative-L2, norm, and fidelity thresholds"
            ),
            "structural_oracle": (
                "same-precision dense_cuda exact-support digest and count"
            ),
            "raw_final_state_digest": (
                "repeatability evidence only; cross-backend bitwise equality "
                "is recorded but not required"
            ),
            "structural_false_zero_events": (
                "measured at backend prepublication payload authority; never "
                "inferred from final export or tolerance"
            ),
        },
        "environment_capture_policy": (
            "allowlisted power/clock labels only; complete environment and secrets "
            "are never copied"
        ),
    }
    atomic_write_json(run_dir / "provenance.json", provenance)

    campaign_seed = int(config["randomization"]["campaign_seed"])
    gate_map = {gate["id"]: gate for gate in gates}
    variant_map = {variant["id"]: variant for variant in variants}
    epoch_cells: list[list[dict[str, Any]]] = [[] for _ in range(thermal_epochs)]
    for seed_index, seed in enumerate(seeds):
        thermal_epoch = seed_index % thermal_epochs
        for density in densities:
            for epoch_length in epoch_lengths:
                for gate in gates:
                    cell = {
                        "seed": seed,
                        "density": density,
                        "epoch_length": epoch_length,
                        "gate_id": gate["id"],
                        "thermal_epoch": thermal_epoch,
                    }
                    cell["cell_id"] = sha256_bytes(canonical_bytes(cell))[:20]
                    epoch_cells[thermal_epoch].append(cell)

    circuit_cache: dict[str, dict[str, Any]] = {}
    schedule: list[dict[str, Any]] = []
    global_order = 0
    for thermal_epoch, cells in enumerate(epoch_cells):
        rng = random.Random(campaign_seed + thermal_epoch)
        rng.shuffle(cells)
        for cell_order, cell in enumerate(cells):
            randomized_variants = [variant["id"] for variant in variants]
            rng.shuffle(randomized_variants)
            for variant_order, variant_id in enumerate(randomized_variants):
                phases = ["forced_boundary"]
                if variant_id in DIAGNOSTIC_VARIANTS:
                    phases.append("enqueue_only_diagnostic")
                rng.shuffle(phases)
                for phase_order, phase in enumerate(phases):
                    append_boundary = phase == "forced_boundary"
                    circuit_key_value = {
                        "seed": cell["seed"],
                        "density": cell["density"],
                        "epoch_length": cell["epoch_length"],
                        "gate_id": cell["gate_id"],
                        "append_boundary": append_boundary,
                        "qubits": qubits,
                        "block_bits": block_bits,
                    }
                    circuit_key = sha256_bytes(canonical_bytes(circuit_key_value))
                    cached = circuit_cache.get(circuit_key)
                    if cached is None:
                        circuit, indexes = make_circuit(
                            config,
                            qubits,
                            block_bits,
                            int(cell["seed"]),
                            float(cell["density"]),
                            int(cell["epoch_length"]),
                            gate_map[cell["gate_id"]],
                            append_boundary,
                        )
                        circuit_path = run_dir / "circuits" / f"{circuit_key[:24]}.json"
                        atomic_write_json(circuit_path, circuit)
                        cached = {
                            "path": circuit_path,
                            "sha256": sha256_file(circuit_path),
                            **indexes,
                        }
                        circuit_cache[circuit_key] = cached
                    task_identity = {
                        **circuit_key_value,
                        "variant": variant_id,
                        "phase": phase,
                        "thermal_epoch": thermal_epoch,
                    }
                    task_id = sha256_bytes(canonical_bytes(task_identity))[:24]
                    task = {
                        "study_schema_version": 1,
                        "task_id": task_id,
                        "global_randomized_order": global_order,
                        "thermal_epoch": thermal_epoch,
                        "cell_randomized_order": cell_order,
                        "variant_randomized_order": variant_order,
                        "phase_randomized_order": phase_order,
                        "cell_id": cell["cell_id"],
                        "seed": cell["seed"],
                        "requested_block_density": cell["density"],
                        "realized_block_density": (
                            cached["active_blocks"] / cached["logical_blocks"]
                        ),
                        "active_blocks": cached["active_blocks"],
                        "logical_blocks": cached["logical_blocks"],
                        "epoch_length": cell["epoch_length"],
                        "gate_id": cell["gate_id"],
                        "variant": variant_id,
                        "phase": phase,
                        "claim_eligible": append_boundary,
                        "append_boundary": append_boundary,
                        "qubits": qubits,
                        "block_bits": block_bits,
                        "precision": config["precision"],
                        "preparation_gate_count": cached["preparation_gate_count"],
                        "epoch_start_index": cached["epoch_start_index"],
                        "boundary_index": (
                            cached["boundary_index"]
                            if cached["boundary_index"] >= 0
                            else None
                        ),
                        "circuit_source": cached["path"].relative_to(run_dir).as_posix(),
                        "circuit_source_sha256": cached["sha256"],
                    }
                    schedule.append(task)
                    global_order += 1

    require(len(schedule) == expected_tasks, "generated schedule size mismatch")
    require(
        len({task["task_id"] for task in schedule}) == expected_tasks,
        "generated task IDs are not unique",
    )
    schedule_path = run_dir / "schedule.jsonl"
    for task in schedule:
        append_jsonl(schedule_path, task)

    records_path = run_dir / "records.jsonl"
    costs_path = run_dir / "costs.jsonl"
    commands_path = run_dir / "commands.jsonl"
    correctness_path = run_dir / "correctness.jsonl"
    correctness_commands_path = run_dir / "correctness-commands.jsonl"
    failures_path = run_dir / "failures.jsonl"
    completed = 0
    completed_primary = 0
    completed_diagnostics = 0
    performance_evidence: dict[str, dict[str, Any]] = {}
    interval_ms = int(config["thermal"]["tegrastats_interval_ms"])
    telemetry_paths: list[pathlib.Path] = []
    task_intervals: list[dict[str, Any]] = []

    for thermal_epoch in range(thermal_epochs):
        epoch_tasks = [
            task for task in schedule if task["thermal_epoch"] == thermal_epoch
        ]
        thermal_prefix = run_dir / "thermal" / f"epoch-{thermal_epoch:02d}"
        atomic_write_json(
            thermal_prefix.with_name(thermal_prefix.name + "-pre.json"),
            snapshot_thermal(),
        )
        tegrastats_raw_path = thermal_prefix.with_name(
            thermal_prefix.name + "-tegrastats.log"
        )
        telemetry_path = thermal_prefix.with_name(
            thermal_prefix.name + "-telemetry.jsonl"
        )
        telemetry_paths.append(telemetry_path)
        tegrastats_capture = start_tegrastats(
            tegrastats_raw_path,
            telemetry_path,
            interval_ms,
            thermal_epoch,
        )
        try:
            for task in epoch_tasks:
                variant = variant_map[task["variant"]]
                circuit_path = run_dir / task["circuit_source"]
                command = runner_command(
                    circuit_path=circuit_path,
                    backend=str(variant["backend"]),
                    precision=str(task["precision"]),
                    block_bits=int(task["block_bits"]),
                    platform_path=platform_path,
                    trace_orbit_activity=bool(
                        variant["trace_orbit_activity"]
                    ),
                    certified_support=bool(variant["certified_support"]),
                    deferred_monomial_epoch=bool(
                        variant["deferred_monomial_epoch"]
                    ),
                    affine_phase_compiler=bool(
                        variant["affine_phase_compiler"]
                    ),
                    block_phase_frame=bool(variant["block_phase_frame"]),
                    active_id_orbit_planner=bool(
                        variant["active_id_orbit_planner"]
                    ),
                    final_state_evidence=False,
                    verify_final_state=False,
                )
                child_environment = os.environ.copy()
                child_environment["SPARSEQ_POWER_PROFILE"] = power[
                    "power_profile_label"
                ]
                task_started_at_utc = utc_now()
                task_started_at_monotonic_ns = time.monotonic_ns()
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    env=child_environment,
                )
                task_completed_at_monotonic_ns = time.monotonic_ns()
                task_completed_at_utc = utc_now()
                process_wall_ns = (
                    task_completed_at_monotonic_ns
                    - task_started_at_monotonic_ns
                )
                task_interval = {
                    "task_id": task["task_id"],
                    "thermal_epoch": task["thermal_epoch"],
                    "started_at_utc": task_started_at_utc,
                    "completed_at_utc": task_completed_at_utc,
                    "started_at_monotonic_ns": task_started_at_monotonic_ns,
                    "completed_at_monotonic_ns": task_completed_at_monotonic_ns,
                }
                task_intervals.append(task_interval)
                command_record = {
                    "study_schema_version": 1,
                    "task_id": task["task_id"],
                    "started_order": task["global_randomized_order"],
                    "task_started_at_utc": task_started_at_utc,
                    "task_completed_at_utc": task_completed_at_utc,
                    "task_started_at_monotonic_ns": (
                        task_started_at_monotonic_ns
                    ),
                    "task_completed_at_monotonic_ns": (
                        task_completed_at_monotonic_ns
                    ),
                    "task_monotonic_duration_ns": process_wall_ns,
                    "command": [
                        (
                            checked_relative(pathlib.Path(argument), REPO_ROOT)
                            if argument in {str(RUNNER), str(platform_path)}
                            else (
                                f"$RUN/{pathlib.Path(argument).relative_to(run_dir).as_posix()}"
                                if argument == str(circuit_path)
                                else argument
                            )
                        )
                        for argument in command
                    ],
                    "returncode": result.returncode,
                    "process_wall_ns": process_wall_ns,
                    "stdout_sha256": sha256_bytes(result.stdout.encode("utf-8")),
                    "stderr_sha256": sha256_bytes(result.stderr.encode("utf-8")),
                    "stderr_tail": result.stderr[-4096:],
                    "environment_allowlist": {
                        "SPARSEQ_POWER_PROFILE": power["power_profile_label"]
                    },
                }
                append_jsonl(commands_path, command_record)
                try:
                    require(result.returncode == 0, "runner returned non-zero")
                    output_lines = [
                        line for line in result.stdout.splitlines() if line.strip()
                    ]
                    require(
                        len(output_lines) == 1,
                        f"runner emitted {len(output_lines)} non-empty JSONL lines",
                    )
                    record = json.loads(output_lines[0])
                    require(isinstance(record, dict), "runner output is not an object")
                    derived = validate_record(record, task, variant)
                    record.update(
                        {
                            "study_schema_version": 1,
                            "study_experiment": config["experiment"],
                            "run_id": RUN_ID,
                            "task_id": task["task_id"],
                            "mode": MODE,
                            "variant": task["variant"],
                            "gate_id": task["gate_id"],
                            "requested_block_density": task[
                                "requested_block_density"
                            ],
                            "realized_block_density": task[
                                "realized_block_density"
                            ],
                            "active_blocks": task["active_blocks"],
                            "logical_blocks": task["logical_blocks"],
                            "epoch_length": task["epoch_length"],
                            "thermal_epoch": task["thermal_epoch"],
                            "global_randomized_order": task[
                                "global_randomized_order"
                            ],
                            "cell_randomized_order": task[
                                "cell_randomized_order"
                            ],
                            "variant_randomized_order": task[
                                "variant_randomized_order"
                            ],
                            "phase_randomized_order": task[
                                "phase_randomized_order"
                            ],
                            "phase": task["phase"],
                            "claim_eligible": task["claim_eligible"],
                            "qualification": power["qualification"],
                            "clock_lock_asserted_by_operator": power[
                                "clock_lock_asserted_by_operator"
                            ],
                            "boundary_kind": (
                                config["materialization_boundary"]["id"]
                                if task["append_boundary"]
                                else None
                            ),
                            "preparation_gate_count": task[
                                "preparation_gate_count"
                            ],
                            "epoch_start_index": task["epoch_start_index"],
                            "boundary_index": task["boundary_index"],
                            "process_wall_ns": process_wall_ns,
                            "task_started_at_utc": task_started_at_utc,
                            "task_completed_at_utc": task_completed_at_utc,
                            "task_started_at_monotonic_ns": (
                                task_started_at_monotonic_ns
                            ),
                            "task_completed_at_monotonic_ns": (
                                task_completed_at_monotonic_ns
                            ),
                            "task_monotonic_duration_ns": process_wall_ns,
                            "circuit_source": task["circuit_source"],
                            "circuit_source_sha256": task[
                                "circuit_source_sha256"
                            ],
                            **derived,
                        }
                    )
                    require(
                        task["task_id"] not in performance_evidence,
                        "duplicate performance task evidence",
                    )
                    performance_evidence[task["task_id"]] = {
                        "circuit_digest": record["circuit_digest"],
                        "circuit_semantic_digest": record[
                            "circuit_semantic_digest"
                        ],
                        "final_state_evidence_requested": record[
                            "final_state_evidence_requested"
                        ],
                        "final_state_digest": record["final_state_digest"],
                        "exact_support_digest": record[
                            "exact_support_digest"
                        ],
                    }
                    append_jsonl(records_path, record)
                    append_jsonl(costs_path, normalized_cost(record))
                except Exception as error:
                    failure = {
                        "study_schema_version": 1,
                        "failed_at": utc_now(),
                        "task": task,
                        "returncode": result.returncode,
                        "stdout_sha256": sha256_bytes(
                            result.stdout.encode("utf-8")
                        ),
                        "stderr_sha256": sha256_bytes(
                            result.stderr.encode("utf-8")
                        ),
                        "stdout_tail": result.stdout[-4096:],
                        "stderr_tail": result.stderr[-4096:],
                        "error": f"{type(error).__name__}: {error}",
                    }
                    append_jsonl(failures_path, failure)
                    raise
                completed += 1
                if task["claim_eligible"]:
                    completed_primary += 1
                else:
                    completed_diagnostics += 1
                current_size = tree_size(run_dir)
                require(
                    current_size <= max_raw_bytes,
                    f"raw artifact exceeded byte cap: {current_size} > {max_raw_bytes}",
                )
        finally:
            stop_tegrastats(tegrastats_capture)
            atomic_write_json(
                thermal_prefix.with_name(thermal_prefix.name + "-post.json"),
                snapshot_thermal(),
            )

    require(
        len(task_intervals) == expected_tasks,
        "timestamped task interval count mismatch",
    )
    telemetry_samples = [
        sample
        for path in telemetry_paths
        for sample in load_jsonl(path)
    ]
    task_joins = join_tasks_to_samples(
        task_intervals,
        telemetry_samples,
        sampling_interval_ms=interval_ms,
    )
    require(
        len(task_joins) == expected_tasks,
        "task/telemetry join count mismatch",
    )
    task_telemetry_path = run_dir / "thermal" / "task-telemetry-join.jsonl"
    for join in task_joins:
        append_jsonl(task_telemetry_path, join)
    qualification_evidence = evaluate_claim_qualification(
        platform_profile,
        operator_lock_asserted=power["clock_lock_asserted_by_operator"],
        samples=telemetry_samples,
        task_joins=task_joins,
    )
    qualification_path = run_dir / "thermal" / "qualification.json"
    atomic_write_json(
        qualification_path,
        {
            "schema_version": 1,
            "run_id": RUN_ID,
            "evaluated_at_utc": utc_now(),
            "tegrastats_interval_ms": interval_ms,
            **qualification_evidence,
        },
    )
    power["qualification"] = qualification_evidence["qualification"]
    power["qualification_evidence"] = qualification_evidence
    join_by_task = {join["task_id"]: join for join in task_joins}
    require(
        len(join_by_task) == expected_tasks,
        "task/telemetry join IDs are not unique",
    )

    def enrich_performance_record(record: dict[str, Any]) -> dict[str, Any]:
        task_id = record.get("task_id")
        join = join_by_task.get(task_id)
        require(join is not None, f"missing telemetry join for task {task_id}")
        record["qualification"] = power["qualification"]
        record["claim_eligibility_scope"] = "timing_settlement_only"
        record["performance_claim_eligible"] = bool(
            record.get("claim_eligible")
        ) and power["qualification"] == "claim_eligible"
        record["clock_lock_asserted_by_operator"] = power[
            "clock_lock_asserted_by_operator"
        ]
        record["telemetry_join_status"] = join["telemetry_join_status"]
        record["telemetry_coverage_method"] = join["coverage_method"]
        record["telemetry_samples_within_task"] = len(
            join["sample_indexes_within_task"]
        )
        record["telemetry_nearest_before_gap_ns"] = join[
            "nearest_sample_before_gap_ns"
        ]
        record["telemetry_nearest_after_gap_ns"] = join[
            "nearest_sample_after_gap_ns"
        ]
        return record

    rewrite_jsonl(records_path, enrich_performance_record)
    rewrite_jsonl(costs_path, enrich_performance_record)

    # Correctness is replayed only after all timed thermal blocks have
    # completed. This keeps exports, hashing, and reference execution out of
    # both the performance process and the randomized thermal schedule.
    correctness_oracles: dict[str, dict[str, Any]] = {}
    correctness_completed = 0
    correctness_processes = 0
    structural_zero_decisions = 0
    structural_false_zero_events = 0

    def execute_correctness_replay(
        command: list[str], *, role: str, identity: str
    ) -> dict[str, Any]:
        nonlocal correctness_processes
        child_environment = os.environ.copy()
        child_environment["SPARSEQ_POWER_PROFILE"] = power[
            "power_profile_label"
        ]
        replay_started_at_utc = utc_now()
        replay_started_at_monotonic_ns = time.monotonic_ns()
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=child_environment,
        )
        replay_completed_at_monotonic_ns = time.monotonic_ns()
        replay_completed_at_utc = utc_now()
        replay_wall_ns = (
            replay_completed_at_monotonic_ns
            - replay_started_at_monotonic_ns
        )
        command_record = {
            "study_schema_version": 1,
            "purpose": "post_campaign_correctness_replay",
            "role": role,
            "identity": identity,
            "task_started_at_utc": replay_started_at_utc,
            "task_completed_at_utc": replay_completed_at_utc,
            "task_started_at_monotonic_ns": replay_started_at_monotonic_ns,
            "task_completed_at_monotonic_ns": (
                replay_completed_at_monotonic_ns
            ),
            "task_monotonic_duration_ns": replay_wall_ns,
            "command": [
                (
                    checked_relative(pathlib.Path(argument), REPO_ROOT)
                    if argument in {str(RUNNER), str(platform_path)}
                    else (
                        f"$RUN/{pathlib.Path(argument).relative_to(run_dir).as_posix()}"
                        if argument.startswith(str(run_dir))
                        else argument
                    )
                )
                for argument in command
            ],
            "returncode": result.returncode,
            "process_wall_ns": replay_wall_ns,
            "stdout_sha256": sha256_bytes(result.stdout.encode("utf-8")),
            "stderr_sha256": sha256_bytes(result.stderr.encode("utf-8")),
            "stderr_tail": result.stderr[-4096:],
            "environment_allowlist": {
                "SPARSEQ_POWER_PROFILE": power["power_profile_label"]
            },
        }
        append_jsonl(correctness_commands_path, command_record)
        correctness_processes += 1
        require(result.returncode == 0, f"{role} runner returned non-zero")
        output_lines = [
            line for line in result.stdout.splitlines() if line.strip()
        ]
        require(
            len(output_lines) == 1,
            f"{role} emitted {len(output_lines)} non-empty JSONL lines",
        )
        record = json.loads(output_lines[0])
        require(isinstance(record, dict), f"{role} output is not an object")
        validate_final_state_evidence(record, role=role)
        return record

    try:
        for task in schedule:
            variant = variant_map[task["variant"]]
            circuit_path = run_dir / task["circuit_source"]
            oracle_key = (
                f"{task['circuit_source_sha256']}:{task['precision']}:"
                f"{task['block_bits']}"
            )
            oracle = correctness_oracles.get(oracle_key)
            if oracle is None:
                dense_variant = variant_map["dense_cuda"]
                oracle_command = runner_command(
                    circuit_path=circuit_path,
                    backend="dense_cuda",
                    precision=str(task["precision"]),
                    block_bits=int(task["block_bits"]),
                    platform_path=platform_path,
                    trace_orbit_activity=False,
                    certified_support=False,
                    deferred_monomial_epoch=False,
                    affine_phase_compiler=False,
                    block_phase_frame=bool(
                        dense_variant["block_phase_frame"]
                    ),
                    active_id_orbit_planner=False,
                    final_state_evidence=True,
                    verify_final_state=True,
                )
                oracle = execute_correctness_replay(
                    oracle_command,
                    role="dense CUDA structural oracle",
                    identity=oracle_key,
                )
                require(
                    oracle.get("backend") == "dense_cuda",
                    "structural oracle used the wrong backend",
                )
                correctness_oracles[oracle_key] = oracle

            if variant["id"] == "dense_cuda":
                replay = oracle
            else:
                replay_command = runner_command(
                    circuit_path=circuit_path,
                    backend=str(variant["backend"]),
                    precision=str(task["precision"]),
                    block_bits=int(task["block_bits"]),
                    platform_path=platform_path,
                    trace_orbit_activity=bool(
                        variant["trace_orbit_activity"]
                    ),
                    certified_support=bool(variant["certified_support"]),
                    deferred_monomial_epoch=bool(
                        variant["deferred_monomial_epoch"]
                    ),
                    affine_phase_compiler=bool(
                        variant["affine_phase_compiler"]
                    ),
                    block_phase_frame=bool(variant["block_phase_frame"]),
                    active_id_orbit_planner=bool(
                        variant["active_id_orbit_planner"]
                    ),
                    final_state_evidence=True,
                    verify_final_state=True,
                )
                replay = execute_correctness_replay(
                    replay_command,
                    role=f"variant replay {task['variant']}",
                    identity=str(task["task_id"]),
                )
            require(
                replay.get("backend") == variant["backend"],
                "correctness replay backend mismatch",
            )
            summary = compare_correctness_evidence(
                performance_evidence[task["task_id"]], replay, oracle
            )
            replay_decisions = summary.get("structural_zero_decisions")
            replay_false_zeros = summary.get(
                "structural_false_zero_events"
            )
            require(
                isinstance(replay_decisions, int)
                and not isinstance(replay_decisions, bool)
                and replay_decisions >= 0
                and replay_false_zeros == 0,
                "correctness summary lacks structural-zero authority",
            )
            structural_zero_decisions += replay_decisions
            structural_false_zero_events += replay_false_zeros
            append_jsonl(
                correctness_path,
                {
                    "study_schema_version": 1,
                    "run_id": RUN_ID,
                    "task_id": task["task_id"],
                    "cell_id": task["cell_id"],
                    "variant": task["variant"],
                    "phase": task["phase"],
                    "qualification": power["qualification"],
                    "clock_lock_asserted_by_operator": power[
                        "clock_lock_asserted_by_operator"
                    ],
                    "circuit_source": task["circuit_source"],
                    "circuit_source_sha256": task[
                        "circuit_source_sha256"
                    ],
                    "correctness_scope": (
                        "separate_post_campaign_timer_external_replay"
                    ),
                    **summary,
                },
            )
            correctness_completed += 1
            require(
                tree_size(run_dir) <= max_raw_bytes,
                "raw artifact exceeded byte cap during correctness replay",
            )
    except Exception as error:
        append_jsonl(
            failures_path,
            {
                "study_schema_version": 1,
                "failed_at": utc_now(),
                "phase": "post_campaign_correctness_replay",
                "completed_correctness_records": correctness_completed,
                "error": f"{type(error).__name__}: {error}",
            },
        )
        raise

    require(completed == expected_tasks, "campaign completed task count mismatch")
    require(
        completed_primary == expected_primary,
        "campaign completed primary count mismatch",
    )
    require(
        completed_diagnostics == expected_diagnostics,
        "campaign completed diagnostic count mismatch",
    )
    require(
        correctness_completed == expected_tasks,
        "campaign correctness replay count mismatch",
    )
    require(not failures_path.exists(), "failure artifact exists at campaign end")
    manifest = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": config["experiment"],
        "run_id": RUN_ID,
        "mode": MODE,
        "started_at": started_at,
        "completed_at": utc_now(),
        "qualification": power["qualification"],
        "clock_lock_asserted_by_operator": power[
            "clock_lock_asserted_by_operator"
        ],
        "operator_assertion_is_sufficient": False,
        "qualification_reasons": qualification_evidence["reasons"],
        "telemetry_qualification_sha256": sha256_file(qualification_path),
        "task_telemetry_join_sha256": sha256_file(task_telemetry_path),
        "timestamped_telemetry_samples": qualification_evidence[
            "observations"
        ]["timestamped_samples"],
        "config_sha256": config_digest,
        "runner_sha256": sha256_file(RUNNER),
        "schedule_sha256": sha256_file(schedule_path),
        "records_sha256": sha256_file(records_path),
        "costs_sha256": sha256_file(costs_path),
        "correctness_sha256": sha256_file(correctness_path),
        "correctness_commands_sha256": sha256_file(
            correctness_commands_path
        ),
        "completed_tasks": {
            "claim_eligible_forced_boundary": completed_primary,
            "claim_ineligible_enqueue_diagnostic": completed_diagnostics,
            "final_performance_claim_eligible": (
                completed_primary
                if power["qualification"] == "claim_eligible"
                else 0
            ),
            "total": completed,
        },
        "correctness_replay": {
            "validated_task_records": correctness_completed,
            "unique_dense_oracles": len(correctness_oracles),
            "processes": correctness_processes,
            "schedule_position": "post_timing_campaign",
            "support_comparison": "bitwise_digest_and_count_no_tolerance",
            "numerical_comparison": (
                "final_state_relative_l2_norm_fidelity"
            ),
            "structural_zero_decisions": structural_zero_decisions,
            "structural_false_zero_events": structural_false_zero_events,
            "structural_false_zero_measurement": (
                "backend_internal_prepublication_exact_candidate_payload_witness"
            ),
        },
        "failed_tasks": 0,
        "timing_contract": config["timing_contract"],
        "claim_rule": (
            "A forced_boundary record with zero pending actions is only "
            "structurally eligible. Performance claims additionally require the "
            "final timestamped telemetry qualification to be claim_eligible; "
            "an operator environment assertion alone is never sufficient. "
            "enqueue_only_diagnostic records are never speedup denominators."
        ),
        "raw_artifact_bytes_before_manifest_and_seal": tree_size(run_dir),
    }
    atomic_write_json(run_dir / "campaign.json", manifest)
    marker = seal_run(run_dir)
    print(
        json.dumps(
            {
                "status": "PASS",
                "run_dir": str(run_dir),
                "tasks": completed,
                "qualification": power["qualification"],
                "seal_sha256": marker["seal_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
PY
