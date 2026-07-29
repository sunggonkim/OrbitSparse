#!/usr/bin/env python3
"""Convert a fail-closed OpenQASM 2 unitary prefix to OrbitScale JSON."""

from __future__ import annotations

import argparse
import ast
import cmath
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Sequence


CONVERTER_VERSION = "orbitscale-qasm2-unitary-prefix-v1"
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_INDEXED_QUBIT = re.compile(rf"^({_NAME})\s*\[\s*([0-9]+)\s*\]$")
_REGISTER = re.compile(rf"^({_NAME})\s*\[\s*([0-9]+)\s*\]$")
_MAX_EXPRESSION_LENGTH = 256
_MAX_EXPRESSION_NODES = 64


class ConversionError(ValueError):
    """Raised when input is outside the deliberately small safe subset."""


def _strip_comments(source: str) -> str:
    output: list[str] = []
    index = 0
    state = "code"
    while index < len(source):
        char = source[index]
        following = source[index + 1] if index + 1 < len(source) else ""
        if state == "line":
            if char == "\n":
                output.append(char)
                state = "code"
            index += 1
            continue
        if state == "block":
            if char == "*" and following == "/":
                state = "code"
                index += 2
            else:
                if char == "\n":
                    output.append(char)
                index += 1
            continue
        if state == "string":
            output.append(char)
            if char == "\\" and following:
                output.append(following)
                index += 2
                continue
            if char == '"':
                state = "code"
            index += 1
            continue
        if char == "/" and following == "/":
            state = "line"
            index += 2
        elif char == "/" and following == "*":
            state = "block"
            index += 2
        else:
            output.append(char)
            if char == '"':
                state = "string"
            index += 1
    if state == "block":
        raise ConversionError("unterminated block comment")
    if state == "string":
        raise ConversionError("unterminated string literal")
    return "".join(output)


def _split_top_level(text: str) -> list[str]:
    values: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise ConversionError("unbalanced parenthesis")
        elif char == "," and depth == 0:
            value = text[start:index].strip()
            if not value:
                raise ConversionError("empty comma-separated value")
            values.append(value)
            start = index + 1
    if depth != 0:
        raise ConversionError("unbalanced parenthesis")
    final = text[start:].strip()
    if not final:
        raise ConversionError("empty comma-separated value")
    values.append(final)
    return values


def _safe_angle(expression: str) -> float:
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ConversionError("angle expression is too long")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError as error:
        raise ConversionError(f"invalid angle expression: {expression}") from error
    nodes = list(ast.walk(tree))
    if len(nodes) > _MAX_EXPRESSION_NODES:
        raise ConversionError("angle expression is too complex")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(
                node.value, (int, float)
            ):
                raise ConversionError("angle constants must be numeric")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id != "pi":
                raise ConversionError(f"unknown angle symbol: {node.id}")
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.UAdd, ast.USub)
        ):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        ):
            left = evaluate(node.left)
            right = evaluate(node.right)
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
                if abs(right) > 16.0:
                    raise ConversionError("angle exponent magnitude exceeds 16")
                value = left**right
                if isinstance(value, complex):
                    raise ConversionError("angle expression produced a complex value")
                return value
            except (OverflowError, ZeroDivisionError) as error:
                raise ConversionError("invalid angle arithmetic") from error
        raise ConversionError(
            f"unsafe angle syntax: {node.__class__.__name__}"
        )

    result = evaluate(tree)
    if not math.isfinite(result) or abs(result) > 1.0e12:
        raise ConversionError("angle expression is non-finite or out of range")
    return result


def _complex_json(value: complex) -> list[float]:
    real = 0.0 if value.real == 0.0 else float(value.real)
    imaginary = 0.0 if value.imag == 0.0 else float(value.imag)
    return [real, imaginary]


def _matrix_json(values: Sequence[complex]) -> list[list[float]]:
    return [_complex_json(value) for value in values]


def _single_gate(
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
        "matrix": _matrix_json(matrix),
    }


def _two_target_gate(
    name: str,
    targets: Sequence[int],
    matrix: Sequence[complex],
    controls: Sequence[int] = (),
) -> dict[str, object]:
    return {
        "name": name,
        "targets": list(targets),
        "controls": [
            {"qubit": control, "value": 1} for control in controls
        ],
        "matrix": _matrix_json(matrix),
    }


def _u3(theta: float, phi: float, lam: float) -> list[complex]:
    cosine = math.cos(theta / 2.0)
    sine = math.sin(theta / 2.0)
    return [
        cosine,
        -cmath.exp(1j * lam) * sine,
        cmath.exp(1j * phi) * sine,
        cmath.exp(1j * (phi + lam)) * cosine,
    ]


def _one_qubit_matrix(name: str, parameters: Sequence[float]) -> list[complex]:
    sqrt_half = math.sqrt(0.5)
    fixed: dict[str, list[complex]] = {
        "id": [1, 0, 0, 1],
        "x": [0, 1, 1, 0],
        "y": [0, -1j, 1j, 0],
        "z": [1, 0, 0, -1],
        "h": [sqrt_half, sqrt_half, sqrt_half, -sqrt_half],
        "s": [1, 0, 0, 1j],
        "sdg": [1, 0, 0, -1j],
        "t": [1, 0, 0, cmath.exp(1j * math.pi / 4.0)],
        "tdg": [1, 0, 0, cmath.exp(-1j * math.pi / 4.0)],
        "sx": [
            (1 + 1j) / 2.0,
            (1 - 1j) / 2.0,
            (1 - 1j) / 2.0,
            (1 + 1j) / 2.0,
        ],
    }
    if name in fixed:
        if parameters:
            raise ConversionError(f"{name} takes no parameters")
        return fixed[name]
    if name in {"rx", "ry", "rz", "u1", "p"}:
        if len(parameters) != 1:
            raise ConversionError(f"{name} requires one parameter")
        theta = parameters[0]
        if name == "rx":
            cosine = math.cos(theta / 2.0)
            off_diagonal = -1j * math.sin(theta / 2.0)
            return [cosine, off_diagonal, off_diagonal, cosine]
        if name == "ry":
            cosine = math.cos(theta / 2.0)
            sine = math.sin(theta / 2.0)
            return [cosine, -sine, sine, cosine]
        if name == "rz":
            return [
                cmath.exp(-0.5j * theta),
                0,
                0,
                cmath.exp(0.5j * theta),
            ]
        return [1, 0, 0, cmath.exp(1j * theta)]
    if name == "u2":
        if len(parameters) != 2:
            raise ConversionError("u2 requires two parameters")
        return _u3(math.pi / 2.0, parameters[0], parameters[1])
    if name in {"u3", "u"}:
        if len(parameters) != 3:
            raise ConversionError(f"{name} requires three parameters")
        return _u3(parameters[0], parameters[1], parameters[2])
    raise ConversionError(f"unsupported one-qubit gate: {name}")


def _parse_qubit(operand: str, qreg_name: str, qreg_size: int) -> int:
    match = _INDEXED_QUBIT.fullmatch(operand.strip())
    if match is None:
        raise ConversionError(
            "gate operands must be explicit indexed qubits"
        )
    name, encoded_index = match.groups()
    if name != qreg_name:
        raise ConversionError(f"unknown quantum register: {name}")
    index = int(encoded_index)
    if index >= qreg_size:
        raise ConversionError(f"qubit index out of range: {operand.strip()}")
    return index


def _parse_gate(
    statement: str, qreg_name: str, qreg_size: int
) -> dict[str, object]:
    match = re.fullmatch(
        rf"({_NAME})\s*(?:\((.*)\))?\s+(.+)", statement, re.DOTALL
    )
    if match is None:
        raise ConversionError(f"invalid gate statement: {statement}")
    name = match.group(1).lower()
    encoded_parameters = match.group(2)
    parameters = (
        []
        if encoded_parameters is None
        else [_safe_angle(value) for value in _split_top_level(encoded_parameters)]
    )
    operands = [
        _parse_qubit(value, qreg_name, qreg_size)
        for value in _split_top_level(match.group(3))
    ]
    if len(set(operands)) != len(operands):
        raise ConversionError(f"{name} operands must refer to distinct qubits")
    one_qubit = {
        "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx",
        "rx", "ry", "rz", "u1", "p", "u2", "u3", "u",
    }
    controlled = {"cx", "cy", "cz", "ch", "crz", "cu1", "cp"}
    if name in one_qubit:
        if len(operands) != 1:
            raise ConversionError(f"{name} requires one qubit operand")
        return _single_gate(
            name, operands[0], _one_qubit_matrix(name, parameters)
        )
    if name in controlled:
        if len(operands) != 2:
            raise ConversionError(f"{name} requires control,target operands")
        base_name = {
            "cx": "x",
            "cy": "y",
            "cz": "z",
            "ch": "h",
            "crz": "rz",
            "cu1": "u1",
            "cp": "p",
        }[name]
        matrix = _one_qubit_matrix(base_name, parameters)
        return _single_gate(name, operands[1], matrix, [operands[0]])
    if name in {"swap", "iswap"}:
        if parameters:
            raise ConversionError(f"{name} takes no parameters")
        if len(operands) != 2:
            raise ConversionError(f"{name} requires two qubit operands")
        matrix = (
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
            if name == "swap"
            else [1, 0, 0, 0, 0, 0, 1j, 0, 0, 1j, 0, 0, 0, 0, 0, 1]
        )
        return _two_target_gate(name, operands, matrix)
    if name == "ccx":
        if parameters or len(operands) != 3:
            raise ConversionError("ccx requires three operands and no parameters")
        return _single_gate(
            name, operands[2], _one_qubit_matrix("x", []), operands[:2]
        )
    if name == "cswap":
        if parameters or len(operands) != 3:
            raise ConversionError(
                "cswap requires three operands and no parameters"
            )
        return _two_target_gate(
            name,
            operands[1:],
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
            [operands[0]],
        )
    raise ConversionError(f"unsupported or custom gate: {name}")


def _validate_barrier(
    operands_text: str, qreg_name: str, qreg_size: int
) -> None:
    for operand in _split_top_level(operands_text):
        stripped = operand.strip()
        if stripped == qreg_name:
            continue
        _parse_qubit(stripped, qreg_name, qreg_size)


def _validate_measurement(
    statement: str,
    qreg_name: str,
    qreg_size: int,
    classical_registers: dict[str, int],
) -> None:
    match = re.fullmatch(r"measure\s+(.+?)\s*->\s*(.+)", statement)
    if match is None:
        raise ConversionError(f"invalid measurement: {statement}")
    quantum, classical = (value.strip() for value in match.groups())
    if quantum == qreg_name:
        if classical not in classical_registers:
            raise ConversionError(
                "whole-register measurement requires a declared creg"
            )
        if classical_registers[classical] != qreg_size:
            raise ConversionError("measurement register widths do not match")
        return
    qubit = _parse_qubit(quantum, qreg_name, qreg_size)
    del qubit
    classical_match = _INDEXED_QUBIT.fullmatch(classical)
    if classical_match is None:
        raise ConversionError("indexed qubit measurement requires an indexed bit")
    register_name, encoded_index = classical_match.groups()
    if register_name not in classical_registers:
        raise ConversionError(f"unknown classical register: {register_name}")
    if int(encoded_index) >= classical_registers[register_name]:
        raise ConversionError(f"classical bit index out of range: {classical}")


def convert_qasm2(source: str) -> tuple[dict[str, object], dict[str, int]]:
    """Convert supported QASM source and return circuit plus conversion counts."""
    cleaned = _strip_comments(source)
    if re.search(r"(^|[;\s])(gate|opaque)\s+", cleaned, re.IGNORECASE):
        raise ConversionError("custom gate and opaque declarations are unsupported")
    if "{" in cleaned or "}" in cleaned:
        raise ConversionError("blocks and custom gate bodies are unsupported")
    pieces = cleaned.split(";")
    if pieces[-1].strip():
        raise ConversionError("every OpenQASM statement must end with ';'")
    statements = [piece.strip() for piece in pieces[:-1] if piece.strip()]
    if not statements or not re.fullmatch(
        r"OPENQASM\s+2(?:\.0)?", statements[0], re.IGNORECASE
    ):
        raise ConversionError("input must start with OPENQASM 2.0")

    qreg_name: str | None = None
    qreg_size = 0
    classical_registers: dict[str, int] = {}
    gates: list[dict[str, object]] = []
    measurements_started = False
    measurement_count = 0
    barrier_count = 0

    for statement in statements[1:]:
        if re.fullmatch(
            r'include\s+"qelib1\.inc"', statement, re.IGNORECASE
        ):
            if measurements_started:
                raise ConversionError("declaration after measurement")
            continue
        declaration = re.fullmatch(
            rf"(qreg|creg)\s+({_NAME})\s*\[\s*([0-9]+)\s*\]",
            statement,
            re.IGNORECASE,
        )
        if declaration is not None:
            if measurements_started:
                raise ConversionError("declaration after measurement")
            kind, name, encoded_size = declaration.groups()
            size = int(encoded_size)
            if size <= 0 or size > 0xFFFFFFFF:
                raise ConversionError(
                    "register size must be in [1, 2^32-1]"
                )
            if kind.lower() == "qreg":
                if qreg_name is not None:
                    raise ConversionError("exactly one qreg is supported")
                qreg_name, qreg_size = name, size
            else:
                if name in classical_registers:
                    raise ConversionError(f"duplicate creg: {name}")
                classical_registers[name] = size
            continue
        if qreg_name is None:
            raise ConversionError("qreg must be declared before operations")
        barrier = re.fullmatch(r"barrier\s+(.+)", statement, re.IGNORECASE)
        if barrier is not None:
            _validate_barrier(barrier.group(1), qreg_name, qreg_size)
            barrier_count += 1
            continue
        if statement.lower().startswith("measure"):
            _validate_measurement(
                statement,
                qreg_name,
                qreg_size,
                classical_registers,
            )
            measurements_started = True
            measurement_count += 1
            continue
        if re.match(r"^(reset|if)\b", statement, re.IGNORECASE):
            raise ConversionError("reset and conditional operations are unsupported")
        if measurements_started:
            raise ConversionError("mid-circuit measurement is unsupported")
        gates.append(_parse_gate(statement, qreg_name, qreg_size))

    if qreg_name is None:
        raise ConversionError("exactly one qreg is required")
    circuit: dict[str, object] = {
        "schema_version": 1,
        "num_qubits": qreg_size,
        "seed": 0,
        "gates": gates,
    }
    counts = {
        "gate_count": len(gates),
        "terminal_measurements_removed": measurement_count,
        "barriers_ignored": barrier_count,
    }
    return circuit, counts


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


def convert_file(
    source_path: Path,
    output_path: Path,
    source_commit: str,
    source_root: Path | None = None,
) -> dict[str, object]:
    source_resolved = source_path.resolve(strict=True)
    output_resolved = output_path.resolve()
    if source_resolved == output_resolved:
        raise ConversionError("input and output paths must differ")
    if not source_commit.strip():
        raise ConversionError("source commit cannot be empty")
    if source_root is None:
        recorded_source_path = str(source_resolved)
    else:
        root = source_root.resolve(strict=True)
        try:
            recorded_source_path = source_resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ConversionError("source path is outside --source-root") from error
    source_bytes = source_resolved.read_bytes()
    try:
        source = source_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ConversionError("QASM input must be UTF-8") from error
    circuit, counts = convert_qasm2(source)
    converted_bytes = _canonical_json_bytes(circuit)
    _atomic_write(output_resolved, converted_bytes)
    return {
        "schema_version": 1,
        "converter": CONVERTER_VERSION,
        "source_commit": source_commit,
        "source_path": recorded_source_path,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "converted_json_path": str(output_resolved),
        "converted_json_sha256": hashlib.sha256(converted_bytes).hexdigest(),
        "num_qubits": circuit["num_qubits"],
        **counts,
    }


def _parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a safe OpenQASM 2 unitary prefix to OrbitScale JSON"
        )
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--provenance-output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parse_arguments(argv)
    try:
        provenance = convert_file(
            arguments.input,
            arguments.output,
            arguments.source_commit,
            arguments.source_root,
        )
        encoded = _canonical_json_bytes(provenance)
        if arguments.provenance_output is not None:
            provenance_resolved = arguments.provenance_output.resolve()
            if provenance_resolved == arguments.output.resolve():
                raise ConversionError(
                    "--provenance-output and --output must differ"
                )
            _atomic_write(provenance_resolved, encoded)
        print(encoded.decode("utf-8"), end="")
        return 0
    except (ConversionError, OSError) as error:
        raise SystemExit(f"qasm2 conversion failed: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
