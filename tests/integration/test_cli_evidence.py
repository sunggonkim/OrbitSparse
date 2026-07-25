#!/usr/bin/env python3
"""End-to-end regression for calibrated CLI provenance and failure records."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run(command: list[str], *, environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        capture_output=True,
        env=environment,
    )


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    if len(sys.argv) != 4:
        raise RuntimeError(
            "usage: test_cli_evidence.py SPARSEQ_RUN CPU_BENCH REPOSITORY_ROOT"
        )
    sparseq_run = Path(sys.argv[1])
    cpu_bench = Path(sys.argv[2])
    repository = Path(sys.argv[3])
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "sparseq-ctest-profile"

    with tempfile.TemporaryDirectory(prefix="sparseq-cli-") as temporary:
        temporary_path = Path(temporary)
        raw = temporary_path / "cpu.jsonl"
        calibration = temporary_path / "calibration.json"
        circuit = temporary_path / "circuit.json"

        builtin_cases = (
            ("affine-reversible", 7, 3, 7, 1),
            ("phase-heavy", 7, 2, 9, 4),
            ("controlled-mixing", 7, 3, 8, 9),
        )
        for builtin, depth, active_qubits, expected_gates, expected_support in builtin_cases:
            builtin_command = [
                str(sparseq_run),
                "--builtin",
                builtin,
                "--qubits",
                "6",
                "--depth",
                str(depth),
                "--active-qubits",
                str(active_qubits),
                "--seed",
                "769",
                "--backend",
                "cpu_reference",
                "--precision",
                "fp64",
                "--trace-nonzero-amplitudes",
                "--output",
                "-",
            ]
            first = run(builtin_command, environment=environment)
            second = run(builtin_command, environment=environment)
            require(first.returncode == 0, first.stderr)
            require(second.returncode == 0, second.stderr)
            first_record = json.loads(first.stdout)
            second_record = json.loads(second.stdout)
            require(first_record["status"] == "PASS", f"{builtin} did not pass")
            require(
                first_record["active_id_orbit_planner"] is False,
                f"{builtin} lost the default-off planner invariant",
            )
            require(
                first_record["zero_estimator_shadow"] is False,
                f"{builtin} enabled the shadow estimator by default",
            )
            require(
                first_record["zero_estimator_evaluation_scope"] == "disabled"
                and first_record["zero_estimator_predictions"] == 0
                and first_record["zero_estimator_observations"] == 0
                and first_record["zero_estimator_total_elapsed_ns"] == 0.0
                and first_record["zero_estimator_prequential_mae"] is None
                and first_record["zero_estimator_prequential_rmse"] is None,
                f"{builtin} fabricated aggregate estimator evidence",
            )
            require(
                first_record["backend_timed_region_scope"]
                == (
                    "backend_gate_or_cuda_event_regions_exclude_"
                    "zero_estimator_host_shadow"
                ),
                f"{builtin} omitted the backend timing-scope boundary",
            )
            require(
                first_record["benchmark"] == builtin,
                f"{builtin} evidence lost its workload identity",
            )
            require(
                first_record["gates_applied"] == expected_gates
                and len(first_record["gate_traces"]) == expected_gates,
                f"{builtin} emitted the wrong gate count",
            )
            require(
                first_record["gate_traces"][-1]["nonzero_amplitudes"]
                == expected_support,
                f"{builtin} emitted unexpected final support",
            )
            require(
                first_record["circuit_digest"] == second_record["circuit_digest"],
                f"{builtin} is not deterministic for a fixed seed",
            )
            require(
                first_record["circuit_semantic_digest"]
                == second_record["circuit_semantic_digest"],
                f"{builtin} semantic digest is not deterministic",
            )
            require(
                first_record["final_state_evidence_requested"] is False
                and first_record["final_state_digest"] is None
                and first_record["exact_support_digest"] is None,
                f"{builtin} enabled timer-external evidence without opt-in",
            )
            require(
                first_record["structural_false_zero_events"] is None
                and first_record["structural_false_zero_measurement"]
                == "not_measured_by_final_state_export",
                f"{builtin} manufactured a structural false-zero count",
            )
            first_trace = first_record["gate_traces"][0]
            require(
                isinstance(first_trace["candidate_blocks"], int)
                and isinstance(first_trace["input_active_blocks"], int)
                and 0.0 <= first_trace["active_block_ratio"] <= 1.0
                and 0.0 <= first_trace["zero_block_ratio"] <= 1.0
                and abs(
                    first_trace["active_block_ratio"]
                    + first_trace["zero_block_ratio"]
                    - 1.0
                )
                <= 1.0e-15
                and first_trace["block_ratio_scope"]
                == "all_logical_blocks_in_representation",
                f"{builtin} omitted block-support telemetry",
            )
            require(
                first_trace["estimator_authority"] == "disabled"
                and first_trace["zero_estimator_prediction_valid"] is False
                and first_trace["zero_estimator_observation_valid"] is False
                and first_trace[
                    "predicted_candidate_zero_block_ratio"
                ]
                is None
                and first_trace[
                    "observed_candidate_zero_block_ratio"
                ]
                is None
                and first_trace["estimator_model_maturity"] is None
                and "predicted_zero_block_ratio" not in first_trace
                and "observed_zero_block_ratio" not in first_trace
                and "zero_estimator_confidence" not in first_trace
                and first_trace["zero_estimator_elapsed_ns"] == 0.0
                and first_trace["zero_estimator_observations"] == 0,
                f"{builtin} fabricated estimator evidence while disabled",
            )

        shadow_flag = run(
            builtin_command + ["--zero-estimator-shadow"],
            environment=environment,
        )
        require(shadow_flag.returncode == 0, shadow_flag.stderr)
        shadow_record = json.loads(shadow_flag.stdout)
        require(
            shadow_record["zero_estimator_shadow"] is True,
            "CLI did not preserve the explicit zero-estimator policy",
        )
        require(
            shadow_record["zero_estimator_evaluation_scope"]
            == "enabled_but_no_supported_predictions"
            and shadow_record["zero_estimator_predictions"] == 0
            and shadow_record["zero_estimator_observations"] == 0,
            "unsupported CPU shadow mode did not remain explicit",
        )
        require(
            all(
                trace["estimator_authority"] == "disabled"
                and trace["zero_estimator_prediction_valid"] is False
                and trace["zero_estimator_observation_valid"] is False
                for trace in shadow_record["gate_traces"]
            ),
            "CPU execution claimed CUDA shadow-estimator evidence",
        )

        evidence_command = [
            str(sparseq_run),
            "--builtin",
            "controlled-mixing",
            "--qubits",
            "6",
            "--depth",
            "7",
            "--active-qubits",
            "3",
            "--seed",
            "769",
            "--precision",
            "fp64",
            "--block-bits",
            "3",
            "--no-verify-each-gate",
            "--final-state-evidence",
            "--output",
            "-",
        ]
        evidence_records: list[dict[str, object]] = []
        for backend in ("cpu_reference", "block_sparse"):
            result = run(
                evidence_command
                + [
                    "--backend",
                    backend,
                ],
                environment=environment,
            )
            require(result.returncode == 0, result.stderr)
            record = json.loads(result.stdout)
            evidence_records.append(record)
            require(
                record["final_state_evidence_requested"] is True
                and record["final_state_evidence_scope"]
                == "post_timer_backend_export_and_host_digest",
                f"{backend} did not emit timer-external state evidence",
            )
            for field in (
                "circuit_semantic_digest",
                "final_state_digest",
                "final_state_semantic_digest",
                "exact_support_digest",
            ):
                value = record[field]
                require(
                    isinstance(value, str)
                    and value.startswith("sha256:")
                    and len(value) == 71,
                    f"{backend} emitted malformed {field}",
                )
            require(
                record["exact_support_amplitudes"] == 9
                and record["final_state_amplitudes"] == 64
                and record["final_state_finite"] is True,
                f"{backend} emitted invalid support evidence",
            )
            require(
                record["accuracy_validated"] is False
                and "final validation excluded" in record["timing_scope"],
                f"{backend} evidence contaminated the performance scope",
            )
            require(
                record["structural_false_zero_events"] is None,
                f"{backend} inferred false-zero events from a final export",
            )
        for field in (
            "circuit_digest",
            "circuit_semantic_digest",
            "final_state_digest",
            "final_state_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
        ):
            require(
                evidence_records[0][field] == evidence_records[1][field],
                f"CPU and sparse evidence differ in {field}",
            )
        verified_replay = run(
            evidence_command
            + [
                "--backend",
                "block_sparse",
                "--verify-final-state",
                "--verification-backend",
                "cpu_reference",
            ],
            environment=environment,
        )
        require(verified_replay.returncode == 0, verified_replay.stderr)
        verified_record = json.loads(verified_replay.stdout)
        require(
            verified_record["accuracy_validated"] is True
            and verified_record["verified_final_state"] is True
            and verified_record["accuracy_scope"]
            == "final_state_cpu_reference_differential"
            and verified_record["relative_l2"] <= 1.0e-12,
            "timer-external final-state differential was not validated",
        )
        require(
            "final exports, digest, and comparison excluded"
            in verified_record["timing_scope"],
            "final-state verification scope is ambiguous",
        )

        block_builtin_cases = (
            ("block-monomial-epoch", 1, 8),
            ("monomial-mixing-hybrid", 2, 20),
        )
        for builtin, epochs, expected_gates in block_builtin_cases:
            builtin_command = [
                str(sparseq_run),
                "--builtin",
                builtin,
                "--qubits",
                "8",
                "--block-bits",
                "3",
                "--depth",
                "8",
                "--epochs",
                str(epochs),
                "--seed",
                "1543",
                "--backend",
                "cpu_reference",
                "--precision",
                "fp64",
                "--trace-nonzero-amplitudes",
                "--output",
                "-",
            ]
            first = run(builtin_command, environment=environment)
            second = run(builtin_command, environment=environment)
            require(first.returncode == 0, first.stderr)
            require(second.returncode == 0, second.stderr)
            first_record = json.loads(first.stdout)
            second_record = json.loads(second.stdout)
            require(first_record["status"] == "PASS", f"{builtin} did not pass")
            require(
                first_record["benchmark"] == builtin
                and first_record["block_bits"] == 3,
                f"{builtin} evidence lost its block-boundary identity",
            )
            require(
                first_record["requested_depth"] == 8
                and first_record["requested_epochs"] == epochs,
                f"{builtin} evidence lost its epoch parameters",
            )
            require(
                first_record["gates_applied"] == expected_gates
                and len(first_record["gate_traces"]) == expected_gates,
                f"{builtin} emitted the wrong epoch gate count",
            )
            require(
                first_record["circuit_digest"] == second_record["circuit_digest"],
                f"{builtin} is not deterministic for a fixed seed",
            )
            if builtin == "block-monomial-epoch":
                require(
                    first_record["gate_traces"][-1]["nonzero_amplitudes"] == 1,
                    "block-monomial epoch changed support cardinality",
                )
            else:
                require(
                    first_record["gate_traces"][7]["nonzero_amplitudes"] == 1
                    and first_record["gate_traces"][8]["nonzero_amplitudes"] == 2
                    and first_record["gate_traces"][9]["nonzero_amplitudes"] == 2,
                    "hybrid H/Rz boundary did not expose 1 -> 2 -> 2 support",
                )

        invalid_boundary = run(
            [
                str(sparseq_run),
                "--builtin",
                "block-monomial-epoch",
                "--qubits",
                "6",
                "--block-bits",
                "5",
                "--depth",
                "8",
                "--backend",
                "cpu_reference",
                "--output",
                "-",
            ],
            environment=environment,
        )
        require(invalid_boundary.returncode == 1, "invalid block boundary passed")
        require(
            "at least 2 external qubits" in invalid_boundary.stderr,
            "invalid block boundary did not produce a clear diagnostic",
        )

        benchmark = run(
            [
                str(cpu_bench),
                "--qubits",
                "4",
                "--block-bits",
                "2",
                "--warmup",
                "1",
                "--iterations",
                "2",
            ],
            environment=environment,
        )
        require(benchmark.returncode == 0, benchmark.stderr)
        raw.write_text(benchmark.stdout, encoding="utf-8")

        calibrated = run(
            [
                sys.executable,
                str(repository / "scripts" / "calibrate_auto.py"),
                "--sparse-backend",
                "block_sparse",
                "--dense-backend",
                "cpu_reference",
                "--where",
                "qubits=4",
                "--where",
                "block_bits=2",
                "--where",
                "gate=rz",
                "--where",
                "target=0",
                "--where",
                "precision=fp64",
                "--output",
                str(calibration),
                "--source-root",
                str(temporary_path),
                str(raw),
            ],
            environment=environment,
        )
        require(calibrated.returncode == 0, calibrated.stderr)
        calibration_payload = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        require(
            calibration_payload["schema_version"] == 2
            and calibration_payload["domain"]["arity"] == 1
            and calibration_payload["domain"]["target_signature"] == "0"
            and calibration_payload["domain"]["control_count"] == 0
            and calibration_payload["domain"]["control_signature"] == "none"
            and isinstance(
                calibration_payload["domain"]["algebra_class"], str
            )
            and str(
                calibration_payload["domain"]["gate_semantic_digest"]
            ).startswith("fnv1a64-gate-v1:"),
            "calibration generator omitted the schema-v2 gate identity",
        )

        angle = 0.44879895051282759
        import cmath

        low = cmath.exp(complex(0.0, -angle / 2.0))
        high = cmath.exp(complex(0.0, angle / 2.0))
        gate = {
            "name": "rz",
            "targets": [0],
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
                    "num_qubits": 4,
                    "seed": 41,
                    "gates": [gate, gate, gate],
                }
            ),
            encoding="utf-8",
        )

        base_command = [
            str(sparseq_run),
            "--circuit",
            str(circuit),
            "--backend",
            "auto",
            "--precision",
            "fp64",
            "--block-bits",
            "2",
            "--calibration",
            str(calibration),
            "--output",
            "-",
        ]
        valid = run(base_command, environment=environment)
        require(valid.returncode == 0, valid.stderr)
        valid_record = json.loads(valid.stdout)
        require(valid_record["status"] == "PASS", "valid run did not pass")
        require(
            valid_record["active_id_orbit_planner"] is False,
            "calibrated CLI run lost the planner execution-policy field",
        )
        require(
            valid_record["gate_trace_reserve"] == 3,
            "CLI did not preallocate the complete circuit trace",
        )
        require(
            valid_record["accuracy_validated"],
            "valid calibrated run was not differentially checked",
        )
        require(
            isinstance(valid_record["calibration_digest"], str),
            "calibration digest was not recorded",
        )

        legacy = dict(calibration_payload)
        legacy["schema_version"] = 1
        legacy_path = temporary_path / "legacy-calibration.json"
        legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
        legacy_command = list(base_command)
        legacy_command[legacy_command.index(str(calibration))] = str(
            legacy_path
        )
        legacy_result = run(legacy_command, environment=environment)
        require(
            legacy_result.returncode == 1,
            "legacy unbound calibration schema was accepted",
        )
        require(
            "legacy calibration schema_version 1 is not executable"
            in legacy_result.stderr,
            "legacy calibration rejection lacked a precise diagnostic",
        )

        mismatched = json.loads(calibration.read_text(encoding="utf-8"))
        mismatched["domain"]["hostname"] = "not-this-host"
        mismatch_path = temporary_path / "mismatch.json"
        mismatch_path.write_text(json.dumps(mismatched), encoding="utf-8")
        invalid_command = list(base_command)
        invalid_command[invalid_command.index(str(calibration))] = str(
            mismatch_path
        )
        invalid = run(invalid_command, environment=environment)
        require(invalid.returncode == 1, "provenance mismatch was accepted")
        invalid_record = json.loads(invalid.stdout)
        require(
            invalid_record["status"] == "FAIL"
            and invalid_record["termination_reason"] == "exception",
            "failed run did not emit a machine-readable termination record",
        )

        policy_mismatched = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        policy_mismatched["domain"]["block_phase_frame"] = False
        policy_mismatch_path = temporary_path / "policy-mismatch.json"
        policy_mismatch_path.write_text(
            json.dumps(policy_mismatched), encoding="utf-8"
        )
        policy_command = list(base_command)
        policy_command[policy_command.index(str(calibration))] = str(
            policy_mismatch_path
        )
        policy_invalid = run(policy_command, environment=environment)
        require(
            policy_invalid.returncode == 1,
            "execution-policy calibration mismatch was accepted",
        )
        policy_record = json.loads(policy_invalid.stdout)
        require(
            policy_record["status"] == "FAIL"
            and policy_record["termination_reason"] == "exception",
            "policy mismatch did not emit a machine-readable failure",
        )

        estimator_mismatched = json.loads(
            calibration.read_text(encoding="utf-8")
        )
        estimator_mismatched["domain"]["zero_estimator_shadow"] = True
        estimator_mismatch_path = temporary_path / "estimator-mismatch.json"
        estimator_mismatch_path.write_text(
            json.dumps(estimator_mismatched), encoding="utf-8"
        )
        estimator_command = list(base_command)
        estimator_command[estimator_command.index(str(calibration))] = str(
            estimator_mismatch_path
        )
        estimator_invalid = run(estimator_command, environment=environment)
        require(
            estimator_invalid.returncode == 1,
            "zero-estimator calibration mismatch was accepted",
        )
        estimator_record = json.loads(estimator_invalid.stdout)
        require(
            estimator_record["status"] == "FAIL"
            and estimator_record["termination_reason"] == "exception",
            "zero-estimator mismatch did not emit a machine-readable failure",
        )

    print("CLI evidence integration test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
