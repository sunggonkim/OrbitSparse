#!/usr/bin/env python3
"""Generate measurement-free OrbitScale equivalents of pinned SupermarQ circuits."""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Sequence


PINNED_SUPERMARQ_COMMIT = "8f1d0827921005ecd2dcde3c0d33153892963479"
GENERATOR_VERSION = "orbitscale-supermarq-equivalent-v1"
_SOURCE_PATHS = {
    "ghz": Path("supermarq-benchmarks/supermarq/benchmarks/ghz.py"),
    "hamiltonian-simulation": Path(
        "supermarq-benchmarks/supermarq/benchmarks/"
        "hamiltonian_simulation.py"
    ),
}


class GenerationError(ValueError):
    """Raised when source provenance or generation parameters are invalid."""


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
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


def _complex_json(value: complex) -> list[float]:
    return [
        0.0 if value.real == 0.0 else float(value.real),
        0.0 if value.imag == 0.0 else float(value.imag),
    ]


def _gate(
    name: str,
    target: int,
    matrix: Sequence[complex],
    controls: Sequence[int] = (),
) -> dict[str, object]:
    return {
        "name": name,
        "targets": [target],
        "controls": [
            {"qubit": control, "value": 1} for control in controls
        ],
        "matrix": [_complex_json(value) for value in matrix],
    }


def _h(target: int) -> dict[str, object]:
    factor = math.sqrt(0.5)
    return _gate("h", target, [factor, factor, factor, -factor])


def _rz(target: int, angle: float) -> dict[str, object]:
    return _gate(
        "rz",
        target,
        [
            cmath.exp(-0.5j * angle),
            0,
            0,
            cmath.exp(0.5j * angle),
        ],
    )


def _cx(control: int, target: int) -> dict[str, object]:
    return _gate("cx", target, [0, 1, 1, 0], [control])


def generate_ghz(num_qubits: int) -> dict[str, object]:
    """Reproduce SupermarQ GHZ's default ladder, excluding measurement."""
    if num_qubits <= 0:
        raise GenerationError("GHZ num_qubits must be positive")
    gates = [_h(0)]
    gates.extend(_cx(index - 1, index) for index in range(1, num_qubits))
    return {
        "schema_version": 1,
        "num_qubits": num_qubits,
        "seed": 0,
        "gates": gates,
    }


def generate_hamiltonian_simulation(
    num_qubits: int, time_step: int, total_time: int
) -> dict[str, object]:
    """Reproduce pinned SupermarQ's TFIM circuit, excluding measurement."""
    if num_qubits <= 0:
        raise GenerationError(
            "HamiltonianSimulation num_qubits must be positive"
        )
    if time_step <= 0 or total_time <= 0:
        raise GenerationError("time_step and total_time must be positive")
    steps = int(total_time / time_step)
    if steps <= 0:
        raise GenerationError("total_time must include at least one time step")

    hbar = 0.658212
    jz = hbar * math.pi / 4.0
    frequency = 0.0048
    w_ph = 2.0 * math.pi * frequency
    e_ph = 3.0 * math.pi * hbar / (
        8.0 * math.cos(math.pi * frequency)
    )
    gates: list[dict[str, object]] = []
    for step in range(steps):
        time = (step + 0.5) * time_step
        psi = (
            -2.0
            * e_ph
            * math.cos(w_ph * time)
            * time_step
            / hbar
        )
        for qubit in range(num_qubits):
            gates.extend((_h(qubit), _rz(qubit, psi), _h(qubit)))
        psi2 = -2.0 * jz * time_step / hbar
        for qubit in range(num_qubits - 1):
            gates.extend(
                (
                    _cx(qubit, qubit + 1),
                    _rz(qubit + 1, psi2),
                    _cx(qubit, qubit + 1),
                )
            )
    return {
        "schema_version": 1,
        "num_qubits": num_qubits,
        "seed": 0,
        "gates": gates,
    }


def _verified_source(
    source_root: Path, benchmark: str
) -> tuple[Path, str]:
    root = source_root.resolve(strict=True)
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise GenerationError(
            f"cannot resolve SupermarQ git HEAD at {root}"
        ) from error
    if head != PINNED_SUPERMARQ_COMMIT:
        raise GenerationError(
            "SupermarQ checkout must be pinned to "
            f"{PINNED_SUPERMARQ_COMMIT}; found {head}"
        )
    relative = _SOURCE_PATHS[benchmark]
    source = (root / relative).resolve(strict=True)
    try:
        source.relative_to(root)
    except ValueError as error:
        raise GenerationError("SupermarQ source escaped checkout root") from error
    if not source.is_file():
        raise GenerationError(f"missing SupermarQ source: {relative}")
    return source, relative.as_posix()


def generate_file(
    benchmark: str,
    num_qubits: int,
    output_path: Path,
    source_root: Path,
    *,
    time_step: int = 1,
    total_time: int = 1,
) -> dict[str, object]:
    if benchmark not in _SOURCE_PATHS:
        raise GenerationError(f"unsupported SupermarQ benchmark: {benchmark}")
    source, relative_source = _verified_source(source_root, benchmark)
    source_root_resolved = source_root.resolve(strict=True)
    output_resolved = output_path.resolve()
    try:
        output_resolved.relative_to(source_root_resolved)
    except ValueError:
        pass
    else:
        raise GenerationError(
            "output must be outside the pinned SupermarQ checkout"
        )
    if benchmark == "ghz":
        circuit = generate_ghz(num_qubits)
        parameters: dict[str, object] = {
            "num_qubits": num_qubits,
            "method": "ladder",
        }
    else:
        circuit = generate_hamiltonian_simulation(
            num_qubits, time_step, total_time
        )
        parameters = {
            "num_qubits": num_qubits,
            "time_step": time_step,
            "total_time": total_time,
        }
    payload = _canonical_json_bytes(circuit)
    _atomic_write(output_resolved, payload)
    source_bytes = source.read_bytes()
    return {
        "schema_version": 1,
        "generator": GENERATOR_VERSION,
        "benchmark": benchmark,
        "parameters": parameters,
        "source_commit": PINNED_SUPERMARQ_COMMIT,
        "source_path": relative_source,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "converted_json_path": str(output_resolved),
        "converted_json_sha256": hashlib.sha256(payload).hexdigest(),
        "num_qubits": num_qubits,
        "gate_count": len(circuit["gates"]),
        "terminal_measurements_removed": 1,
    }


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pinned SupermarQ-equivalent OrbitScale JSON"
    )
    parser.add_argument(
        "--benchmark",
        required=True,
        choices=sorted(_SOURCE_PATHS),
    )
    parser.add_argument("--num-qubits", required=True, type=int)
    parser.add_argument("--time-step", type=int, default=1)
    parser.add_argument("--total-time", type=int, default=1)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--provenance-output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        provenance = generate_file(
            arguments.benchmark,
            arguments.num_qubits,
            arguments.output,
            arguments.source_root,
            time_step=arguments.time_step,
            total_time=arguments.total_time,
        )
        encoded = _canonical_json_bytes(provenance)
        if arguments.provenance_output is not None:
            if arguments.provenance_output.resolve() == arguments.output.resolve():
                raise GenerationError(
                    "--provenance-output and --output must differ"
                )
            _atomic_write(arguments.provenance_output.resolve(), encoded)
        print(encoded.decode("utf-8"), end="")
        return 0
    except (GenerationError, OSError) as error:
        raise SystemExit(f"SupermarQ generation failed: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
