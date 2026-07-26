#!/usr/bin/env python3
"""End-to-end CLI test for sparse CUDA to vendor cuStateVec calibration."""

from __future__ import annotations

import cmath
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(
    command: list[str], environment: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def main() -> int:
    if len(sys.argv) != 4:
        raise RuntimeError(
            "usage: test_cli_custatevec_auto.py "
            "SPARSEQ_RUN CUDA_GATE_BENCH REPOSITORY_ROOT"
        )
    sparseq_run = Path(sys.argv[1])
    cuda_gate_bench = Path(sys.argv[2])
    repository = Path(sys.argv[3])
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "sparseq-ctest-profile"

    with tempfile.TemporaryDirectory(
        prefix="sparseq-cli-custatevec-auto-"
    ) as temporary:
        directory = Path(temporary)
        raw = directory / "raw.jsonl"
        calibration = directory / "calibration.json"
        circuit = directory / "circuit.json"
        direct_circuit = directory / "direct-publication.json"

        hadamard_scale = 2.0 ** -0.5
        direct_circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 6,
                    "seed": 41,
                    "gates": [
                        {
                            "name": "h",
                            "targets": [4],
                            "controls": [],
                            "matrix": [
                                [hadamard_scale, 0.0],
                                [hadamard_scale, 0.0],
                                [hadamard_scale, 0.0],
                                [-hadamard_scale, 0.0],
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        direct_base = [
            str(sparseq_run),
            "--circuit",
            str(direct_circuit),
            "--backend",
            "block_sparse_cuda",
            "--precision",
            "fp64",
            "--block-bits",
            "2",
            "--active-id-orbit-planner",
            "--no-deferred-monomial-epoch",
            "--no-verify-each-gate",
            "--final-state-evidence",
            "--output",
            "-",
        ]
        direct_on = run(
            direct_base + ["--external-all-active-direct-commit"],
            environment,
        )
        direct_off = run(
            direct_base + ["--no-external-all-active-direct-commit"],
            environment,
        )
        scratch_off = run(
            direct_base
            + [
                "--external-all-active-direct-commit",
                "--no-gate-scratch-reuse",
            ],
            environment,
        )
        require(direct_on.returncode == 0, direct_on.stderr)
        require(direct_off.returncode == 0, direct_off.stderr)
        require(scratch_off.returncode == 0, scratch_off.stderr)
        direct_on_record = json.loads(direct_on.stdout)
        direct_off_record = json.loads(direct_off.stdout)
        scratch_off_record = json.loads(scratch_off.stdout)
        require(
            direct_on_record["external_all_active_direct_commits"] == 1
            and direct_on_record["gate_traces"][0][
                "external_all_active_direct_commits"
            ]
            == 1
            and direct_on_record["sparse_inverse_radix_sort_builds"] == 1
            and direct_on_record[
                "sparse_inverse_sorted_validation_builds"
            ]
            == 0,
            "sparseq-run omitted committed direct-publication authority",
        )
        require(
            direct_off_record["external_all_active_direct_commits"] == 0
            and direct_off_record["gate_traces"][0][
                "external_all_active_direct_commits"
            ]
            == 0
            and direct_off_record["sparse_inverse_radix_sort_builds"] == 0
            and direct_off_record[
                "sparse_inverse_sorted_validation_builds"
            ]
            == 1,
            "sparseq-run fabricated direct publication in toggle-off mode",
        )
        require(
            direct_on_record["final_state_digest"]
            == direct_off_record["final_state_digest"]
            and direct_on_record["exact_support_digest"]
            == direct_off_record["exact_support_digest"],
            "direct-publication A/B changed exact state evidence",
        )
        require(
            direct_on_record["gate_scratch_reuse"] is True
            and scratch_off_record["gate_scratch_reuse"] is False,
            "sparseq-run did not serialize the gate-workspace toggle",
        )
        require(
            direct_on_record["final_state_digest"]
            == scratch_off_record["final_state_digest"]
            and direct_on_record["exact_support_digest"]
            == scratch_off_record["exact_support_digest"],
            "gate-workspace A/B changed exact state evidence",
        )
        require(
            direct_on_record["peak_allocated_bytes"]
            > scratch_off_record["peak_allocated_bytes"],
            "persistent gate workspace was hidden from peak allocation",
        )

        dense_scratch_off = run(
            [
                str(sparseq_run),
                "--circuit",
                str(direct_circuit),
                "--backend",
                "dense_cuda",
                "--precision",
                "fp64",
                "--block-bits",
                "2",
                "--no-gate-scratch-reuse",
                "--no-verify-each-gate",
                "--final-state-evidence",
                "--output",
                "-",
            ],
            environment,
        )
        require(dense_scratch_off.returncode == 0, dense_scratch_off.stderr)
        dense_scratch_off_record = json.loads(dense_scratch_off.stdout)
        require(
            dense_scratch_off_record["gate_scratch_reuse"] is False
            and dense_scratch_off_record["status"] == "PASS",
            "dense CUDA did not safely parse and serialize workspace-off",
        )

        measured = run(
            [
                str(cuda_gate_bench),
                "--qubits",
                "6",
                "--block-bits",
                "0",
                "--target",
                "5",
                "--gate",
                "rz",
                "--precision",
                "fp64",
                "--warmup",
                "1",
                "--iterations",
                "3",
                "--finiteness-mode",
                "runtime-scan",
                "--dense-backend",
                "dense_cuquantum",
            ],
            environment,
        )
        require(measured.returncode == 0, measured.stderr)
        raw.write_text(measured.stdout, encoding="utf-8")

        calibrated = run(
            [
                sys.executable,
                str(repository / "scripts" / "calibrate_auto.py"),
                str(raw),
                "--output",
                str(calibration),
                "--source-root",
                str(directory),
            ],
            environment,
        )
        require(calibrated.returncode == 0, calibrated.stderr)
        artifact = json.loads(calibration.read_text(encoding="utf-8"))
        require(
            artifact["sparse_backend"] == "block_sparse_cuda"
            and artifact["dense_backend"] == "dense_cuquantum"
            and artifact["domain"]["block_bits"] == 0
            and artifact["domain"]["finiteness_precondition"]
            == "runtime_scan_included"
            and len(artifact["points"]) == 4,
            "vendor calibration identity or density coverage is incomplete",
        )
        require(
            "cuquantum_fingerprint="
            in artifact["domain"]["build_flags"],
            "vendor calibration omitted the cuQuantum build fingerprint",
        )

        angle = 0.44879895051282759
        low = cmath.exp(complex(0.0, -angle / 2.0))
        high = cmath.exp(complex(0.0, angle / 2.0))
        gate = {
            "name": "rz",
            "targets": [5],
            "controls": [],
            "matrix": [
                [low.real, low.imag],
                [0.0, 0.0],
                [0.0, 0.0],
                [high.real, high.imag],
            ],
        }
        circuit.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "num_qubits": 6,
                    "seed": 41,
                    "gates": [gate, gate, gate, gate, gate, gate],
                }
            ),
            encoding="utf-8",
        )

        command = [
            str(sparseq_run),
            "--circuit",
            str(circuit),
            "--backend",
            "auto_cuda_cuquantum",
            "--precision",
            "fp64",
            "--block-bits",
            "0",
            "--calibration",
            str(calibration),
            "--no-verify-each-gate",
            "--verify-final-state",
            "--verification-backend",
            "dense_cuquantum",
            "--final-state-evidence",
            "--output",
            "-",
        ]
        executed = run(command, environment)
        require(executed.returncode == 0, executed.stderr)
        result = json.loads(executed.stdout)
        require(
            result["status"] == "PASS"
            and result["backend"] == "auto_cuda_cuquantum"
            and result["accuracy_validated"] is True
            and result["relative_l2"] <= 1.0e-12
            and result["structural_false_zero_events"] == 0,
            "vendor auto CLI run failed exact differential validation",
        )
        require(
            result["auto_dense_backend"] == "dense_cuquantum"
            and isinstance(result["auto_using_dense_backend"], bool)
            and result["conversion_attempts"] >= 0
            and result["conversion_failures"] == 0
            and result["conversion_host_staging_bytes"] >= 0
            and result["conversion_transfer_bytes"] >= 0,
            "vendor auto conversion evidence is incomplete",
        )

        portfolio_path = directory / "portfolio.json"
        gate_digest = artifact["domain"]["gate_semantic_digest"]
        portfolio = {
            "schema_version": 1,
            "kind": "sparseq.auto-calibration-portfolio",
            "sparse_backend": "block_sparse_cuda",
            "dense_backend": "dense_cuquantum",
            "curves": [artifact],
            "conversion": {
                "elapsed_ns": 1.0,
                "artifact_digest": "sha256:cli-test-conversion-v1",
                "domain": artifact["domain"],
            },
            "planned_gate_semantic_digests": [gate_digest] * 6,
        }
        portfolio_path.write_text(
            json.dumps(portfolio), encoding="utf-8"
        )
        portfolio_command = list(command)
        portfolio_command[
            portfolio_command.index("auto_cuda_cuquantum")
        ] = "auto_cuda_cuquantum_portfolio"
        portfolio_command[
            portfolio_command.index(str(calibration))
        ] = str(portfolio_path)
        portfolio_run = run(portfolio_command, environment)
        require(portfolio_run.returncode == 0, portfolio_run.stderr)
        portfolio_result = json.loads(portfolio_run.stdout)
        selector = portfolio_result.get("portfolio_selector_telemetry")
        require(
            portfolio_result["status"] == "PASS"
            and portfolio_result["backend"]
            == "auto_cuda_cuquantum_portfolio"
            and portfolio_result["accuracy_validated"] is True
            and portfolio_result["relative_l2"] <= 1.0e-12
            and portfolio_result["structural_false_zero_events"] == 0,
            "portfolio CLI run failed exact differential validation",
        )
        require(
            portfolio_result["auto_controller_kind"]
            == "multi_signature_remaining_horizon_portfolio"
            and isinstance(selector, dict)
            and len(selector["decisions"]) == 6
            and selector["matched_signature_gates"]
            == selector["sparse_decision_gates"]
            and selector["matched_signature_gates"] == 3
            and selector["signature_ood_gates"] == 0
            and selector["decision_domain_coverage"] == 1.0
            and selector["selector_elapsed_ns"] > 0.0,
            "portfolio selector evidence is incomplete: "
            + json.dumps(
                {
                    "controller": portfolio_result.get(
                        "auto_controller_kind"
                    ),
                    "selector": selector,
                },
                sort_keys=True,
            ),
        )

        wrong_horizon = dict(portfolio)
        wrong_horizon["planned_gate_semantic_digests"] = [
            gate_digest
        ] * 5
        wrong_horizon_path = directory / "wrong-horizon.json"
        wrong_horizon_path.write_text(
            json.dumps(wrong_horizon), encoding="utf-8"
        )
        wrong_horizon_command = list(portfolio_command)
        wrong_horizon_command[
            wrong_horizon_command.index(str(portfolio_path))
        ] = str(wrong_horizon_path)
        wrong_horizon_run = run(wrong_horizon_command, environment)
        require(
            wrong_horizon_run.returncode == 1
            and "horizon length" in wrong_horizon_run.stderr,
            "portfolio accepted a calibration for a different schedule",
        )

        mismatched = dict(artifact)
        mismatched["dense_backend"] = "dense_cuda"
        mismatch_path = directory / "wrong-pair.json"
        mismatch_path.write_text(json.dumps(mismatched), encoding="utf-8")
        invalid_command = list(command)
        invalid_command[invalid_command.index(str(calibration))] = str(
            mismatch_path
        )
        invalid = run(invalid_command, environment)
        require(
            invalid.returncode == 1
            and "backend pair" in invalid.stderr,
            "vendor auto accepted a custom-dense calibration pair",
        )

    print("cuStateVec auto CLI integration test passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
