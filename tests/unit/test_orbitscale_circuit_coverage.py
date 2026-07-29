#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import generate_supermarq_orbitscale as generator  # noqa: E402
import run_orbitscale_circuit_coverage as runner  # noqa: E402
import summarize_orbitscale_circuit_coverage as summarizer  # noqa: E402


class OrbitScaleCircuitCoverageTest(unittest.TestCase):
    def test_supermarq_ghz_n18_ladder_equivalence(self) -> None:
        circuit = generator.generate_ghz(18)
        self.assertEqual(circuit["num_qubits"], 18)
        self.assertEqual(len(circuit["gates"]), 18)
        self.assertEqual(circuit["gates"][0]["name"], "h")
        for index, gate in enumerate(circuit["gates"][1:], start=1):
            self.assertEqual(gate["name"], "cx")
            self.assertEqual(gate["targets"], [index])
            self.assertEqual(
                gate["controls"], [{"qubit": index - 1, "value": 1}]
            )

    def test_supermarq_hamiltonian_n18_t1_equivalence(self) -> None:
        circuit = generator.generate_hamiltonian_simulation(18, 1, 1)
        self.assertEqual(circuit["num_qubits"], 18)
        self.assertEqual(len(circuit["gates"]), 18 * 3 + 17 * 3)
        self.assertEqual(
            [gate["name"] for gate in circuit["gates"][:3]],
            ["h", "rz", "h"],
        )
        coupling_start = 18 * 3
        self.assertEqual(
            [
                gate["name"]
                for gate in circuit["gates"][
                    coupling_start:coupling_start + 3
                ]
            ],
            ["cx", "rz", "cx"],
        )
        rz = circuit["gates"][coupling_start + 1]["matrix"]
        expected_angle = -math.pi / 2.0
        self.assertAlmostEqual(
            rz[0][0], math.cos(-expected_angle / 2.0), places=14
        )
        self.assertAlmostEqual(
            rz[0][1], math.sin(-expected_angle / 2.0), places=14
        )

    def test_frozen_config_matches_paper_grade_subset(self) -> None:
        config_path = (
            REPOSITORY_ROOT
            / "configs/experiments/orbitscale-circuit-coverage.json"
        )
        config, payload = runner._load_config(config_path)
        self.assertTrue(payload)
        self.assertEqual(config["schema_version"], 2)
        self.assertTrue(config["frozen"])
        self.assertEqual(
            tuple(
                (entry["name"], entry["path"])
                for entry in config["qasmbench"]
            ),
            runner._EXPECTED_QASMBENCH,
        )
        self.assertEqual(len(config["qasmbench"]), 6)
        self.assertFalse(
            any(
                entry["path"].endswith(
                    (
                        "qft_n4/qft_n4.qasm",
                        "toffoli_n3/toffoli_n3.qasm",
                        "iswap_n2/iswap_n2.qasm",
                    )
                )
                for entry in config["qasmbench"]
            )
        )
        execution = config["execution"]
        self.assertEqual(execution["ranks"], 2)
        self.assertEqual(execution["controller_horizon"], 4)
        self.assertEqual(execution["topology_digest"], "ring")
        self.assertEqual(
            execution["block_bits_rule"], "min(8,num_qubits)"
        )
        self.assertEqual(
            runner.coefficient_digest(
                execution["policy_coefficients"], 4, "ring"
            ),
            "fnv1a64-orbitscale-policy-coefficients-v2:"
            "c0f66d4264a09da5",
        )

    @staticmethod
    def _fixture(root: Path) -> tuple[Path, Path]:
        campaign = root / "campaign"
        campaign.mkdir()
        for name in runner._ARTIFACT_ROOTS:
            (campaign / name).mkdir()

        config_source = (
            REPOSITORY_ROOT
            / "configs/experiments/orbitscale-circuit-coverage.json"
        )
        config_path = root / "config.json"
        config_bytes = config_source.read_bytes()
        config_path.write_bytes(config_bytes)
        config, _ = runner._load_config(config_path)
        config_record = runner.external_file_record(config_path, "config")
        config_snapshot = campaign / "inputs/config.json"
        config_snapshot.write_bytes(config_bytes)

        binary_path = root / "orbitscale-run"
        binary_path.write_bytes(b"fixture-binary\n")
        os.chmod(binary_path, 0o755)
        binary_record = runner.external_file_record(binary_path, "binary")
        binary_digest = f"sha256:{binary_record['sha256']}"

        build_identity = {
            "schema_version": 1,
            "identity": "orbitscale-coverage-build-v1",
            "binary": binary_record,
            "build_directory": str(root),
            "build_inputs": [],
        }
        build_identity_path = campaign / "inputs/build-identity.json"
        build_identity_bytes = runner._canonical_json_bytes(build_identity)
        build_identity_path.write_bytes(build_identity_bytes)
        build_digest = "sha256:" + hashlib.sha256(
            build_identity_bytes
        ).hexdigest()
        config_digest = f"sha256:{config_record['sha256']}"

        qasm_root = root / "QASMBench"
        qasm_source = qasm_root / runner.SMOKE_QASM_PATH
        qasm_source.parent.mkdir(parents=True)
        qasm_source.write_text(
            'OPENQASM 2.0; include "qelib1.inc"; '
            "qreg q[2]; h q[0];\n",
            encoding="utf-8",
        )
        supermarq_root = root / "SupermarQ"
        supermarq_root.mkdir()
        source_record = runner.external_file_record(
            qasm_source, "qasm-source"
        )

        factor = 2 ** -0.5
        circuit = {
            "schema_version": 1,
            "num_qubits": 2,
            "seed": 0,
            "gates": [
                {
                    "name": "h",
                    "targets": [0],
                    "controls": [],
                    "matrix": [
                        [factor, 0.0],
                        [factor, 0.0],
                        [factor, 0.0],
                        [-factor, 0.0],
                    ],
                }
            ],
        }
        circuit_path = campaign / "circuits/smoke-qasmbench-qft-n4.json"
        circuit_path.write_bytes(runner._canonical_json_bytes(circuit))
        provenance = {
            "schema_version": 1,
            "converter": "orbitscale-qasm2-unitary-prefix-v1",
            "source_commit": runner.PINNED_QASMBENCH_COMMIT,
            "source_path": runner.SMOKE_QASM_PATH,
            "source_sha256": source_record["sha256"],
            "converted_json_path": str(circuit_path.resolve()),
            "converted_json_sha256": runner.sha256_file(circuit_path),
            "num_qubits": 2,
            "gate_count": 1,
            "terminal_measurements_removed": 0,
            "barriers_ignored": 0,
        }
        provenance_path = (
            campaign / "provenance/smoke-qasmbench-qft-n4.json"
        )
        provenance_path.write_bytes(
            runner._canonical_json_bytes(provenance)
        )

        execution = config["execution"]
        coefficient_digest = runner.coefficient_digest(
            execution["policy_coefficients"], 4, "ring"
        )
        source_digest = f"sha256:{source_record['sha256']}"
        command = [
            str(binary_path.resolve()),
            "--circuit",
            str(circuit_path.resolve()),
            "--workload",
            "external:qasmbench:qft_n4_smoke",
            "--qubits",
            "2",
            "--depth",
            "1",
            "--active-qubits",
            "2",
            "--epochs",
            "1",
            "--seed",
            "41",
            "--precision",
            "fp64",
            "--block-bits",
            "2",
            "--ranks",
            "2",
            "--controller-horizon",
            "4",
            "--topology-digest",
            "ring",
            "--run-id",
            "circuit-coverage:smoke-qasmbench-qft-n4",
            "--source-digest",
            source_digest,
            "--build-digest",
            build_digest,
            "--binary-digest",
            binary_digest,
            "--config-digest",
            config_digest,
            "--coefficient-digest",
            coefficient_digest,
            "--controller-version",
            execution["controller_version"],
        ]
        runner._command_with_coefficients(
            command, execution["policy_coefficients"]
        )
        command.extend(
            ["--timing-mode", "zero", "--output-format", "jsonl"]
        )
        evidence_contract = {
            "source_digest": source_digest,
            "build_digest": build_digest,
            "binary_digest": binary_digest,
            "config_digest": config_digest,
            "coefficient_digest": coefficient_digest,
            "controller_version": execution["controller_version"],
            "workload_name": "external:qasmbench:qft_n4_smoke",
            "seed": 41,
            "topology_digest": "ring",
            "topology_kind": "ring",
            "controller_horizon": 4,
            "virtual_rank_count": 2,
            "num_qubits": 2,
            "block_bits": 2,
            "precision": "fp64",
            "timing_scope": "excluded_deterministic_zero",
        }
        rows: list[dict[str, object]] = []
        for policy in sorted(runner.EXPECTED_POLICIES):
            row = {
                **evidence_contract,
                "controller_version":
                    execution["controller_version"]
                    + "|fixture-timing-scope",
                "epoch_index": 0,
                "policy": policy,
                "circuit_digest": "fnv1a64-canonical-v1:fixture",
                "exactness_pass": True,
                "relative_l2": 1.0e-15,
                "max_absolute_error": 2.0e-15,
                "squared_fidelity": 1.0,
                "converted_to_dense":
                    policy == "sparse_to_dense_fallback",
                "policy_routed_bytes": (
                    10 if policy == "certified_orbit_ownership" else 0
                ),
                "policy_replica_bytes": (
                    20 if policy == "full_replica_sparse" else 0
                ),
                "dense_static_equivalent_bytes": (
                    30
                    if policy == "dense_static_range_partition"
                    else 0
                ),
                "communication_bytes": 0,
                "total_charged_bytes": (
                    40 if policy == "sparse_to_dense_fallback" else 0
                ),
                "observed_routed_state_bytes": 5,
                "observed_message_count": 1,
                **{field: 0 for field in runner._VIOLATION_FIELDS},
            }
            rows.append(row)
        evidence_path = (
            campaign / "evidence/smoke-qasmbench-qft-n4.jsonl"
        )
        evidence_path.write_bytes(
            b"".join(runner._canonical_json_bytes(row) for row in rows)
        )
        stderr_path = campaign / "stderr/smoke-qasmbench-qft-n4.txt"
        stderr_path.write_text(
            "orbitscale-run: PASS; fixture\n", encoding="utf-8"
        )

        circuit_entry = {
            "name": "smoke-qasmbench-qft-n4",
            "role": "smoke-only",
            "workload_label": "external:qasmbench:qft_n4_smoke",
            "coverage_eligible": False,
            "qubits": 2,
            "depth": 1,
            "block_bits": 2,
            "provenance": provenance,
            "command": command,
            "evidence_contract": evidence_contract,
            "evidence_rows": 6,
            "exactness_pass": True,
            "files": {
                "source": source_record,
                "generated_circuit": runner.artifact_file_record(
                    circuit_path, campaign, "generated-circuit"
                ),
                "provenance": runner.artifact_file_record(
                    provenance_path, campaign, "conversion-provenance"
                ),
                "evidence": runner.artifact_file_record(
                    evidence_path, campaign, "evidence-jsonl"
                ),
                "stderr": runner.artifact_file_record(
                    stderr_path, campaign, "stderr"
                ),
            },
        }
        manifest = {
            "schema_version": runner.MANIFEST_SCHEMA_VERSION,
            "runner": runner.RUNNER_VERSION,
            "mode": "smoke",
            "coverage_eligible": False,
            "coverage_contract": {
                "frozen_qasmbench_circuits": 6,
                "frozen_supermarq_circuits": 2,
                "full_circuit_count": 8,
                "smoke_fixture": runner.SMOKE_QASM_PATH,
            },
            "config": {
                "file": config_record,
                "snapshot": runner.artifact_file_record(
                    config_snapshot, campaign, "config-snapshot"
                ),
                "digest": config_digest,
            },
            "binary": {
                "file": binary_record,
                "digest": binary_digest,
            },
            "build": {
                "identity": build_identity,
                "identity_file": runner.artifact_file_record(
                    build_identity_path, campaign, "build-identity"
                ),
                "digest": build_digest,
            },
            "controller": {
                "version": execution["controller_version"],
                "coefficient_digest": coefficient_digest,
                "policy_coefficients": execution["policy_coefficients"],
            },
            "source_checkouts": {
                "qasmbench": {
                    **config["sources"]["qasmbench"],
                    "path": str(qasm_root.resolve()),
                    "verified_head": runner.PINNED_QASMBENCH_COMMIT,
                },
                "supermarq": {
                    **config["sources"]["supermarq"],
                    "path": str(supermarq_root.resolve()),
                    "verified_head": generator.PINNED_SUPERMARQ_COMMIT,
                },
            },
            "external_inputs": sorted(
                [config_record, binary_record, source_record],
                key=lambda record: (
                    str(record["kind"]),
                    str(record["path"]),
                ),
            ),
            "circuits": [circuit_entry],
            "all_exactness_pass": True,
            "inventory": {
                "scope":
                    "all regular files under declared artifact roots",
                "roots": list(runner._ARTIFACT_ROOTS),
                "files": runner._inventory(campaign),
            },
            "self_digest_algorithm":
                "sha256(canonical(domain,manifest-with-self_digest-null))",
            "self_digest": None,
        }
        runner._seal_manifest(campaign, manifest)
        return campaign / "manifest.json", evidence_path

    def test_sealed_manifest_summary_and_tex(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = self._fixture(Path(directory))
            with mock.patch.object(
                runner,
                "_verify_checkout",
                side_effect=lambda root, _label, _commit:
                    Path(root).resolve(strict=True),
            ):
                summary = summarizer.summarize(manifest_path)
            self.assertFalse(summary["coverage_eligible"])
            self.assertEqual(summary["circuit_count"], 1)
            self.assertEqual(summary["evidence_rows"], 6)
            self.assertEqual(summary["max_relative_l2"], 1.0e-15)
            self.assertEqual(summary["max_absolute_error"], 2.0e-15)
            circuit = summary["circuits"][0]
            self.assertEqual(circuit["representation_conversion_count"], 1)
            self.assertEqual(circuit["first_conversion_epoch"], 0)
            self.assertEqual(circuit["traffic"]["certified_routed_bytes"], 10)
            self.assertEqual(circuit["traffic"]["full_replica_bytes"], 20)
            self.assertEqual(
                circuit["traffic"]["dense_static_equivalent_bytes"], 30
            )
            self.assertEqual(
                circuit["traffic"]["fallback_total_charged_bytes"], 40
            )
            tex = summarizer.render_tex(summary).decode("utf-8")
            self.assertIn(
                r"\providecommand{\OrbitScaleCoverageCircuitCount}{1}",
                tex,
            )
            self.assertIn(
                r"\OrbitScaleCoverageSmokeQasmbenchQftNFourDepth",
                tex,
            )
            self.assertIn(r"\OrbitScaleCoverageCircuitData", tex)
            self.assertNotRegex(tex, r"\\[A-Za-z]+[0-9]")

    def test_summarizer_detects_artifact_and_manifest_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path, evidence_path = self._fixture(Path(directory))
            evidence_path.write_bytes(evidence_path.read_bytes() + b"{}\n")
            with mock.patch.object(
                runner,
                "_verify_checkout",
                side_effect=lambda root, _label, _commit:
                    Path(root).resolve(strict=True),
            ):
                with self.assertRaisesRegex(
                    summarizer.SummaryError, "inventory"
                ):
                    summarizer.summarize(manifest_path)

        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = self._fixture(Path(directory))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["coverage_eligible"] = True
            manifest_path.write_bytes(
                runner._canonical_json_bytes(manifest)
            )
            with mock.patch.object(
                runner,
                "_verify_checkout",
                side_effect=lambda root, _label, _commit:
                    Path(root).resolve(strict=True),
            ):
                with self.assertRaisesRegex(
                    summarizer.SummaryError, "self digest|seal"
                ):
                    summarizer.summarize(manifest_path)

        with tempfile.TemporaryDirectory() as directory:
            manifest_path, _ = self._fixture(Path(directory))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            source_path = Path(
                manifest["circuits"][0]["files"]["source"]["path"]
            )
            source_path.write_text(
                source_path.read_text(encoding="utf-8") + "// tampered\n",
                encoding="utf-8",
            )
            with mock.patch.object(
                runner,
                "_verify_checkout",
                side_effect=lambda root, _label, _commit:
                    Path(root).resolve(strict=True),
            ):
                with self.assertRaisesRegex(
                    summarizer.SummaryError, "external file digest"
                ):
                    summarizer.summarize(manifest_path)


if __name__ == "__main__":
    unittest.main()
