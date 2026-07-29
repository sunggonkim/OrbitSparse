#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def discover_scanner() -> Path | None:
    if len(sys.argv) == 2:
        scanner = Path(sys.argv[1]).resolve()
        del sys.argv[1]
        return scanner
    return None


SCANNER = discover_scanner()


class SecretScanRegressionTest(unittest.TestCase):
    scanner: Path

    @classmethod
    def setUpClass(cls) -> None:
        if SCANNER is None:
            raise unittest.SkipTest("pass the secret scanner path")
        if not SCANNER.is_file():
            raise AssertionError(f"secret scanner does not exist: {SCANNER}")
        cls.scanner = SCANNER

    def run_scan(self, source: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "fixture.cpp").write_text(source, encoding="utf-8")
            return subprocess.run(
                [str(self.scanner), str(root)],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )

    def test_exact_protocol_identifiers_are_benign(self) -> None:
        result = self.run_scan(
            "fencing_token = request.fencing_token;\n"
            "writer_fencing_token = next_fencing_token;\n"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("secret scan passed", result.stdout)

    def test_mixed_line_cannot_hide_real_credential(self) -> None:
        credential_name = "api_" + "key"
        result = self.run_scan(
            'fencing_token = request.fencing_token; '
            f'{credential_name} = "abcdefghijkl";\n'
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("possible credential material detected", result.stderr)
        self.assertIn(credential_name, result.stderr)

    def test_larger_identifier_is_not_exempt(self) -> None:
        credential_name = "auth_" + "fencing_" + "token"
        result = self.run_scan(
            f'{credential_name} = "abcdefghijkl";\n'
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn(credential_name, result.stderr)


if __name__ == "__main__":
    unittest.main()
