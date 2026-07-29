#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import convert_qasm2_to_orbitscale as converter  # noqa: E402


class Qasm2ConverterTest(unittest.TestCase):
    def test_supported_gate_set_converts_to_unitary_circuit(self) -> None:
        source = """
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[4];
            creg c[4];
            id q[0]; x q[0]; y q[0]; z q[0]; h q[0];
            s q[0]; sdg q[0]; t q[0]; tdg q[0]; sx q[0];
            rx(pi/3) q[0]; ry(-pi/7) q[0]; rz(pi*0.25) q[0];
            u1(pi/5) q[0]; p(pi/5) q[0];
            u2(pi/3,pi/4) q[0]; u3(pi/2,0,pi) q[0];
            u(pi/2,0,pi) q[0];
            cx q[0],q[1]; cy q[0],q[1]; cz q[0],q[1];
            ch q[0],q[1]; crz(pi/8) q[0],q[1];
            cu1(pi/8) q[0],q[1]; cp(pi/8) q[0],q[1];
            swap q[0],q[1]; iswap q[0],q[1];
            ccx q[0],q[1],q[2]; cswap q[0],q[1],q[2];
            barrier q;
            measure q -> c;
        """
        circuit, counts = converter.convert_qasm2(source)
        self.assertEqual(circuit["num_qubits"], 4)
        self.assertEqual(len(circuit["gates"]), 29)
        self.assertEqual(counts["terminal_measurements_removed"], 1)
        self.assertEqual(counts["barriers_ignored"], 1)
        self.assertEqual(
            {gate["name"] for gate in circuit["gates"]},
            {
                "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg",
                "sx", "rx", "ry", "rz", "u1", "p", "u2", "u3", "u",
                "cx", "cy", "cz", "ch", "crz", "cu1", "cp", "swap",
                "iswap", "ccx", "cswap",
            },
        )
        for gate in circuit["gates"]:
            dimension = 1 << len(gate["targets"])
            matrix = [
                complex(real, imaginary)
                for real, imaginary in gate["matrix"]
            ]
            self.assertEqual(len(matrix), dimension * dimension)
            for left_column in range(dimension):
                for right_column in range(dimension):
                    inner_product = sum(
                        matrix[row * dimension + left_column].conjugate()
                        * matrix[row * dimension + right_column]
                        for row in range(dimension)
                    )
                    expected = (
                        1.0 if left_column == right_column else 0.0
                    )
                    self.assertTrue(
                        math.isclose(
                            inner_product.real,
                            expected,
                            rel_tol=0.0,
                            abs_tol=2.0e-14,
                        )
                    )
                    self.assertTrue(
                        math.isclose(
                            inner_product.imag,
                            0.0,
                            rel_tol=0.0,
                            abs_tol=2.0e-14,
                        )
                    )
        ccx = circuit["gates"][-2]
        self.assertEqual(ccx["targets"], [2])
        self.assertEqual(
            [control["qubit"] for control in ccx["controls"]], [0, 1]
        )

    def test_comments_barriers_and_terminal_measurements_are_removed(self) -> None:
        circuit, counts = converter.convert_qasm2(
            """
            // leading comment
            OPENQASM 2.0;
            include "qelib1.inc";
            qreg q[2]; /* block
                         comment */
            creg c[2];
            h q[0];
            barrier q[0], q[1];
            cx q[0], q[1];
            measure q[0] -> c[0];
            barrier q;
            measure q[1] -> c[1];
            """
        )
        self.assertEqual(
            [gate["name"] for gate in circuit["gates"]], ["h", "cx"]
        )
        self.assertEqual(counts["terminal_measurements_removed"], 2)
        self.assertEqual(counts["barriers_ignored"], 2)

    def test_unsafe_or_nonunitary_constructs_fail_closed(self) -> None:
        cases = {
            "unsafe expression": "rx(__import__('os')) q[0];",
            "attribute expression": "rx(pi.real) q[0];",
            "unknown symbol": "rx(theta) q[0];",
            "reset": "reset q[0];",
            "conditional": "if(c==1) x q[0];",
            "custom gate": "gate mine a { x a; } mine q[0];",
            "broadcast gate": "h q;",
            "duplicate operand": "cx q[0],q[0];",
        }
        for label, operation in cases.items():
            with self.subTest(label=label):
                source = (
                    "OPENQASM 2.0; include \"qelib1.inc\"; "
                    "qreg q[2]; creg c[2]; "
                    f"{operation}"
                )
                with self.assertRaises(converter.ConversionError):
                    converter.convert_qasm2(source)

    def test_mid_circuit_measurement_and_multiple_qregs_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            converter.ConversionError, "mid-circuit"
        ):
            converter.convert_qasm2(
                """
                OPENQASM 2.0; include "qelib1.inc";
                qreg q[2]; creg c[2];
                measure q[0] -> c[0]; x q[1];
                """
            )
        with self.assertRaisesRegex(
            converter.ConversionError, "exactly one qreg"
        ):
            converter.convert_qasm2(
                """
                OPENQASM 2.0; include "qelib1.inc";
                qreg q[1]; qreg r[1];
                """
            )

    def test_file_provenance_binds_source_and_converted_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.qasm"
            output = root / "sample.json"
            source.write_text(
                """
                OPENQASM 2.0; include "qelib1.inc";
                qreg q[1]; h q[0];
                """,
                encoding="utf-8",
            )
            provenance = converter.convert_file(
                source, output, "a" * 40, root
            )
            self.assertEqual(provenance["source_path"], "sample.qasm")
            self.assertEqual(
                provenance["source_sha256"],
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                provenance["converted_json_sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )
            parsed = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(parsed["num_qubits"], 1)
            self.assertEqual(len(parsed["gates"]), 1)


if __name__ == "__main__":
    unittest.main()
