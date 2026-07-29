#!/usr/bin/env python3
"""Run a pinned qblaze CPU baseline on unitary QASM2 circuits.

The timed region contains only qblaze gate dispatch and the final ``flush``.
QASM parsing, simulator construction, state-vector extraction, and independent
Qiskit state-vector verification are deliberately outside the timed region.
This is a CPU-only baseline artifact; it is not a speedup denominator for the
OrbitScale/cuStateVec Jetson GPU measurements.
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
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Sequence


SCHEMA_NAME = "orbitscale.qblaze_cpu_baseline.v1"
SCHEMA_VERSION = 1
PINNED_QBLAZE_VERSION = "0.1.0"
PINNED_QBLAZE_COMMIT = "369e4b4ba7f5f9b62c5be42228444e8db22d0c08"
PINNED_QASMBENCH_COMMIT = "357b942396d5c2b7cbc1c229c585a6ef5ccaebac"
DEFAULT_CIRCUITS = (
    ("qasmbench-bv-n14", "medium/bv_n14/bv_n14.qasm"),
    ("qasmbench-qft-n18", "medium/qft_n18/qft_n18.qasm"),
    ("qasmbench-ising-n10", "small/ising_n10/ising_n10.qasm"),
    ("qasmbench-qaoa-n6", "small/qaoa_n6/qaoa_n6.qasm"),
)
CLAIM_BOUNDARY = (
    "qblaze v0.1.0 is measured as a pinned multicore CPU sparse-simulation "
    "baseline. OrbitScale and cuStateVec are measured on the Jetson GPU; this "
    "artifact does not support a cross-device speedup claim."
)
TIMING_SCOPE = (
    "qblaze gate dispatch plus final Simulator.flush; excludes QASM parsing, "
    "Simulator construction/destruction, reference simulation, state-vector "
    "copy, correctness checks, and artifact I/O"
)
_CAMPAIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class BaselineError(RuntimeError):
    """Raised when the baseline evidence contract cannot be satisfied."""


def canonical_json_bytes(value: Any) -> bytes:
    """Encode an object in the canonical form used by evidence digests."""

    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, canonical_json_bytes(value) + b"\n")


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    payload = b"".join(canonical_json_bytes(record) + b"\n" for record in records)
    atomic_write_bytes(path, payload)


def run_checked(command: Sequence[str]) -> str:
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise BaselineError(f"command failed ({' '.join(command)}): {detail}")
    return result.stdout.strip()


def git_identity(root: Path, expected_commit: str, label: str) -> dict[str, Any]:
    root = root.resolve(strict=True)
    if not (root / ".git").exists():
        raise BaselineError(f"{label} is not a Git checkout: {root}")
    commit = run_checked(("git", "-C", str(root), "rev-parse", "HEAD"))
    if commit != expected_commit:
        raise BaselineError(
            f"{label} commit mismatch: expected {expected_commit}, found {commit}"
        )
    status = run_checked(
        ("git", "-C", str(root), "status", "--porcelain", "--untracked-files=all")
    )
    if status:
        raise BaselineError(f"{label} checkout is dirty: {root}")
    remote = run_checked(
        ("git", "-C", str(root), "config", "--get", "remote.origin.url")
    )
    describe = run_checked(
        ("git", "-C", str(root), "describe", "--tags", "--always")
    )
    return {
        "label": label,
        "root": str(root),
        "commit": commit,
        "dirty": False,
        "origin": remote,
        "describe": describe,
    }


def parse_circuit_spec(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("circuit must be NAME=RELATIVE_QASM_PATH")
    name, relative = value.split("=", 1)
    if not name or not _CAMPAIGN_ID_RE.fullmatch(name):
        raise argparse.ArgumentTypeError(f"invalid circuit name: {name!r}")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or not relative.endswith(".qasm"):
        raise argparse.ArgumentTypeError(
            "circuit path must be a repository-relative .qasm path"
        )
    return name, relative


def percentile(values: Sequence[float], probability: float) -> float:
    """Return a linearly interpolated percentile for non-empty values."""

    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def operation_plan(circuit: Any) -> dict[str, Any]:
    """Classify operations and enforce final-measurement-only semantics."""

    kept: list[Any] = []
    barrier_count = 0
    measurement_count = 0
    saw_measurement = False
    for instruction in circuit.data:
        name = str(instruction.operation.name)
        if name == "barrier":
            barrier_count += 1
            continue
        if name == "measure":
            measurement_count += 1
            saw_measurement = True
            continue
        if saw_measurement:
            raise BaselineError(
                "only final measurements (with optional barriers) may be removed"
            )
        if instruction.clbits:
            raise BaselineError(
                f"timed operation {name!r} has classical operands or control"
            )
        if name == "reset":
            raise BaselineError("reset is not a unitary timed operation")
        kept.append(instruction)
    if not kept:
        raise BaselineError("circuit has no timed quantum gates")
    return {
        "instructions": kept,
        "unitary_gate_count": len(kept),
        "removed_barrier_count": barrier_count,
        "removed_final_measurement_count": measurement_count,
    }


def load_timed_circuit(path: Path) -> tuple[Any, dict[str, Any]]:
    """Parse QASM2 and construct the measurement/barrier-free timed circuit."""

    try:
        import qiskit
        import qiskit.qasm2
    except ImportError as error:
        raise BaselineError("qiskit is required to parse QASM2") from error

    source = qiskit.qasm2.load(str(path))
    plan = operation_plan(source)
    timed = qiskit.QuantumCircuit(source.num_qubits, name=source.name)
    timed.global_phase = source.global_phase
    for instruction in plan["instructions"]:
        qubits = [source.find_bit(qubit).index for qubit in instruction.qubits]
        timed.append(instruction.operation, qubits, [])
    metadata = {
        key: value for key, value in plan.items() if key != "instructions"
    }
    metadata.update(
        {
            "num_qubits": timed.num_qubits,
            "timed_depth": timed.depth(),
            "source_operation_count": len(source.data),
        }
    )
    return timed, metadata


def canonical_state_digest(state: Any) -> str:
    import numpy

    canonical = numpy.ascontiguousarray(state, dtype="<c16")
    return "sha256:" + hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def verify_state(actual: Any, reference: Any, tolerance: float) -> dict[str, Any]:
    """Compare two state vectors up to a single global phase."""

    import numpy

    actual = numpy.asarray(actual, dtype=numpy.complex128)
    reference = numpy.asarray(reference, dtype=numpy.complex128)
    if actual.shape != reference.shape:
        raise BaselineError(
            f"state shape mismatch: qblaze={actual.shape}, reference={reference.shape}"
        )
    actual_norm = float(numpy.vdot(actual, actual).real)
    reference_norm = float(numpy.vdot(reference, reference).real)
    pivot = int(numpy.argmax(numpy.abs(reference)))
    if abs(actual[pivot]) == 0.0:
        phase = complex(1.0, 0.0)
    else:
        ratio = reference[pivot] / actual[pivot]
        phase = ratio / abs(ratio) if abs(ratio) else complex(1.0, 0.0)
    aligned = actual * phase
    max_abs_error = float(numpy.max(numpy.abs(aligned - reference)))
    overlap = numpy.vdot(reference, actual)
    denominator = actual_norm * reference_norm
    fidelity = float(abs(overlap) ** 2 / denominator) if denominator else 0.0
    norm_error = abs(actual_norm - 1.0)
    passed = (
        math.isfinite(max_abs_error)
        and math.isfinite(norm_error)
        and max_abs_error <= tolerance
        and norm_error <= tolerance
    )
    return {
        "passed": passed,
        "tolerance": tolerance,
        "qblaze_norm": actual_norm,
        "reference_norm": reference_norm,
        "qblaze_norm_error": norm_error,
        "max_abs_error_global_phase_aligned": max_abs_error,
        "state_fidelity": fidelity,
        "qblaze_state_sha256": canonical_state_digest(actual),
        "reference_state_sha256": canonical_state_digest(reference),
    }


def hardware_identity() -> dict[str, Any]:
    affinity = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None
    )
    device_model_path = Path("/proc/device-tree/model")
    device_model = None
    if device_model_path.is_file():
        device_model = (
            device_model_path.read_bytes().rstrip(b"\0").decode("utf-8", "replace")
        )
    cpu_model = None
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        for line in cpuinfo_path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.lower().startswith(("model name", "hardware")) and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                if cpu_model:
                    break
    lscpu: dict[str, str] | None = None
    try:
        payload = json.loads(run_checked(("lscpu", "--json")))
        selected = {
            "Architecture",
            "Byte Order",
            "CPU(s)",
            "On-line CPU(s) list",
            "Vendor ID",
            "Model name",
            "Thread(s) per core",
            "Core(s) per cluster",
            "Cluster(s)",
            "CPU max MHz",
            "CPU min MHz",
            "L1d cache",
            "L1i cache",
            "L2 cache",
            "NUMA node(s)",
        }
        lscpu = {
            str(entry["field"]).rstrip(":"): str(entry["data"])
            for entry in payload.get("lscpu", [])
            if str(entry.get("field", "")).rstrip(":") in selected
        }
    except (BaselineError, FileNotFoundError, json.JSONDecodeError):
        lscpu = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "process_affinity_cpus": affinity,
        "cpu_model": cpu_model,
        "device_model": device_model,
        "lscpu": lscpu,
    }


def summarize_records(
    records: Sequence[dict[str, Any]], circuit_order: Sequence[str]
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for circuit_name in circuit_order:
        selected = [
            record for record in records if record["circuit"]["name"] == circuit_name
        ]
        if not selected:
            raise BaselineError(f"missing samples for {circuit_name}")
        elapsed = [float(record["elapsed_ns"]) for record in selected]
        throughput = [float(record["gates_per_second"]) for record in selected]
        errors = [
            float(record["verification"]["max_abs_error_global_phase_aligned"])
            for record in selected
        ]
        norm_errors = [
            float(record["verification"]["qblaze_norm_error"])
            for record in selected
        ]
        summaries.append(
            {
                "circuit": selected[0]["circuit"],
                "sample_count": len(selected),
                "all_state_checks_passed": all(
                    bool(record["verification"]["passed"]) for record in selected
                ),
                "elapsed_ns": {
                    "min": min(elapsed),
                    "p25": percentile(elapsed, 0.25),
                    "median": statistics.median(elapsed),
                    "p75": percentile(elapsed, 0.75),
                    "max": max(elapsed),
                },
                "gates_per_second": {
                    "min": min(throughput),
                    "p25": percentile(throughput, 0.25),
                    "median": statistics.median(throughput),
                    "p75": percentile(throughput, 0.75),
                    "max": max(throughput),
                },
                "maximum_state_error": max(errors),
                "maximum_norm_error": max(norm_errors),
                "stable_state_digest": len(
                    {
                        record["verification"]["qblaze_state_sha256"]
                        for record in selected
                    }
                )
                == 1,
            }
        )
    return summaries


def run_sample(
    *,
    circuit: Any,
    reference: Any,
    gate_count: int,
    thread_count: int,
    tolerance: float,
) -> tuple[int, dict[str, Any]]:
    """Run one fresh-simulator sample and verify it outside the timer."""

    import numpy
    import qblaze
    from qblaze.qiskit import run_circuit

    simulator = qblaze.Simulator(
        qubit_count=circuit.num_qubits,
        thread_count=thread_count,
        dump_config=False,
    )
    start_ns = time.perf_counter_ns()
    run_circuit(simulator, circuit, respect_barriers=False)
    simulator.flush()
    elapsed_ns = time.perf_counter_ns() - start_ns
    state = numpy.zeros(1 << circuit.num_qubits, dtype=numpy.complex128)
    simulator.copy_amplitudes(state)
    verification = verify_state(state, reference, tolerance)
    if elapsed_ns <= 0 or gate_count <= 0:
        raise BaselineError("non-positive timing or gate count")
    return elapsed_ns, verification


def run_warmup(circuit: Any, thread_count: int) -> None:
    """Run the same timed work as a sample, discarding the result."""

    import qblaze
    from qblaze.qiskit import run_circuit

    simulator = qblaze.Simulator(
        qubit_count=circuit.num_qubits,
        thread_count=thread_count,
        dump_config=False,
    )
    run_circuit(simulator, circuit, respect_barriers=False)
    simulator.flush()


def require_new_outputs(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.exists():
            raise BaselineError(f"refusing to overwrite existing artifact: {path}")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qblaze-source", type=Path, required=True)
    parser.add_argument("--qasmbench-root", type=Path, required=True)
    parser.add_argument("--campaign-id", required=True)
    parser.add_argument("--thread-count", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument(
        "--circuit",
        action="append",
        type=parse_circuit_spec,
        dest="circuits",
        help="NAME=RELATIVE_QASM_PATH; defaults to four pinned QASMBench circuits",
    )
    parser.add_argument("--raw-output", type=Path, required=True)
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not _CAMPAIGN_ID_RE.fullmatch(args.campaign_id):
        parser.error("campaign-id must contain only letters, digits, '.', '_', or '-'")
    if args.thread_count <= 0:
        parser.error("thread-count must be positive")
    if args.warmups < 0 or args.repetitions <= 0:
        parser.error("warmups must be non-negative and repetitions positive")
    if not math.isfinite(args.tolerance) or args.tolerance <= 0.0:
        parser.error("tolerance must be finite and positive")
    args.circuits = tuple(args.circuits or DEFAULT_CIRCUITS)
    names = [name for name, _ in args.circuits]
    if len(names) != len(set(names)):
        parser.error("circuit names must be unique")
    outputs = [args.raw_output, args.manifest_output, args.summary_output]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("raw, manifest, and summary outputs must be distinct")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    require_new_outputs(
        (args.raw_output, args.manifest_output, args.summary_output)
    )

    try:
        import numpy
        import qblaze
        import qiskit
        from qiskit.quantum_info import Statevector
    except ImportError as error:
        raise BaselineError(
            "run this harness in an environment containing qblaze, qiskit, and numpy"
        ) from error

    if qblaze.__version__ != PINNED_QBLAZE_VERSION:
        raise BaselineError(
            f"qblaze version mismatch: expected {PINNED_QBLAZE_VERSION}, "
            f"found {qblaze.__version__}"
        )

    started_at = utc_now()
    qblaze_source = git_identity(
        args.qblaze_source, PINNED_QBLAZE_COMMIT, "qblaze"
    )
    qasmbench_source = git_identity(
        args.qasmbench_root, PINNED_QASMBENCH_COMMIT, "QASMBench"
    )
    qasmbench_root = args.qasmbench_root.resolve(strict=True)
    hardware = hardware_identity()
    environment = {
        "qblaze_version": qblaze.__version__,
        "qiskit_version": qiskit.__version__,
        "numpy_version": numpy.__version__,
        "qblaze_extension": {
            "path": str(Path(qblaze.__file__).resolve(strict=True)),
            "sha256": "sha256:"
            + sha256_file(Path(qblaze.__file__).resolve(strict=True)),
        },
        "thread_count": args.thread_count,
        "hardware": hardware,
        "qblaze_source": qblaze_source,
        "qasmbench_source": qasmbench_source,
    }

    records: list[dict[str, Any]] = []
    circuit_inputs: list[dict[str, Any]] = []
    for circuit_name, relative_path in args.circuits:
        source_path = (qasmbench_root / relative_path).resolve(strict=True)
        try:
            source_path.relative_to(qasmbench_root)
        except ValueError as error:
            raise BaselineError(
                f"circuit escaped QASMBench checkout: {source_path}"
            ) from error
        timed_circuit, circuit_metadata = load_timed_circuit(source_path)
        circuit = {
            "name": circuit_name,
            "source": relative_path,
            "source_sha256": "sha256:" + sha256_file(source_path),
            **circuit_metadata,
        }
        circuit_inputs.append(circuit)

        reference = numpy.asarray(
            Statevector.from_instruction(timed_circuit).data,
            dtype=numpy.complex128,
        )
        reference_check = abs(float(numpy.vdot(reference, reference).real) - 1.0)
        if reference_check > args.tolerance:
            raise BaselineError(
                f"Qiskit reference norm failed for {circuit_name}: {reference_check}"
            )

        for _ in range(args.warmups):
            run_warmup(timed_circuit, args.thread_count)
        for sample_index in range(args.repetitions):
            elapsed_ns, verification = run_sample(
                circuit=timed_circuit,
                reference=reference,
                gate_count=circuit["unitary_gate_count"],
                thread_count=args.thread_count,
                tolerance=args.tolerance,
            )
            records.append(
                {
                    "schema_name": SCHEMA_NAME,
                    "schema_version": SCHEMA_VERSION,
                    "record_type": "measured_sample",
                    "campaign_id": args.campaign_id,
                    "circuit": circuit,
                    "sample_index": sample_index,
                    "warmup_count_before_measurement": args.warmups,
                    "thread_count": args.thread_count,
                    "software_and_hardware": environment,
                    "claim_boundary": CLAIM_BOUNDARY,
                    "cross_device_speedup_claim_supported": False,
                    "timing_scope": TIMING_SCOPE,
                    "elapsed_ns": elapsed_ns,
                    "gates_per_second": (
                        circuit["unitary_gate_count"] * 1_000_000_000.0
                        / elapsed_ns
                    ),
                    "verification": verification,
                }
            )

    circuit_order = [name for name, _ in args.circuits]
    circuit_summaries = summarize_records(records, circuit_order)
    all_checks_passed = all(
        bool(record["verification"]["passed"]) for record in records
    )
    completed_at = utc_now()
    summary = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "record_type": "campaign_summary",
        "campaign_id": args.campaign_id,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "claim_boundary": CLAIM_BOUNDARY,
        "cross_device_speedup_claim_supported": False,
        "timing_scope": TIMING_SCOPE,
        "warmups_per_circuit": args.warmups,
        "measured_samples_per_circuit": args.repetitions,
        "thread_count": args.thread_count,
        "environment": environment,
        "circuits": circuit_summaries,
        "all_state_checks_passed": all_checks_passed,
        "within_cpu_baseline_evidence_eligible": all_checks_passed,
    }

    atomic_write_jsonl(args.raw_output, records)
    summary["raw_jsonl"] = {
        "path": str(args.raw_output),
        "sha256": "sha256:" + sha256_file(args.raw_output),
        "record_count": len(records),
    }
    atomic_write_json(args.summary_output, summary)
    manifest = {
        "schema_name": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "record_type": "campaign_manifest",
        "campaign_id": args.campaign_id,
        "created_at_utc": completed_at,
        "claim_boundary": CLAIM_BOUNDARY,
        "cross_device_speedup_claim_supported": False,
        "timing_scope": TIMING_SCOPE,
        "harness": {
            "path": str(Path(__file__).resolve(strict=True)),
            "sha256": "sha256:"
            + sha256_file(Path(__file__).resolve(strict=True)),
            "argv": [str(Path(__file__).resolve(strict=True)), *sys.argv[1:]],
        },
        "inputs": {
            "circuits": circuit_inputs,
            "qblaze_source": qblaze_source,
            "qasmbench_source": qasmbench_source,
        },
        "execution": {
            "warmups_per_circuit": args.warmups,
            "measured_samples_per_circuit": args.repetitions,
            "thread_count": args.thread_count,
            "state_tolerance": args.tolerance,
            "fresh_simulator_per_sample": True,
            "parser_inside_timed_region": False,
            "simulator_construction_inside_timed_region": False,
            "state_verification_inside_timed_region": False,
        },
        "environment": environment,
        "outputs": {
            "raw_jsonl": {
                "path": str(args.raw_output),
                "sha256": "sha256:" + sha256_file(args.raw_output),
            },
            "summary": {
                "path": str(args.summary_output),
                "sha256": "sha256:" + sha256_file(args.summary_output),
            },
        },
    }
    atomic_write_json(args.manifest_output, manifest)

    for circuit_summary in circuit_summaries:
        circuit = circuit_summary["circuit"]
        print(
            f"{circuit['name']}: gates={circuit['unitary_gate_count']} "
            f"median_ns={circuit_summary['elapsed_ns']['median']:.0f} "
            "median_gates_per_second="
            f"{circuit_summary['gates_per_second']['median']:.3f} "
            f"verified={circuit_summary['all_state_checks_passed']}"
        )
    print(f"raw={args.raw_output}")
    print(f"manifest={args.manifest_output}")
    print(f"summary={args.summary_output}")
    return 0 if all_checks_passed else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaselineError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
