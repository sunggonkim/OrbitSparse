#!/usr/bin/env python3
"""End-to-end CLI test for sparse CUDA to vendor cuStateVec calibration."""

from __future__ import annotations

import cmath
import json
import math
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


def validate_auto_plan_record(
    record: dict[str, object],
    *,
    expected_backend: str,
    expected_layout: str,
    expected_gate_count: int,
    expected_signed_monomial_count: int,
    plan_only: bool,
) -> str:
    telemetry = record.get("auto_plan_selector_telemetry")
    require(
        isinstance(telemetry, dict),
        "pre-run automatic selector telemetry is missing",
    )
    gate_evidence = (
        record.get("planned_gates")
        if plan_only
        else record.get("gate_traces")
    )
    require(
        isinstance(gate_evidence, list)
        and len(gate_evidence) == expected_gate_count,
        "pre-run automatic gate evidence has the wrong horizon",
    )
    observed_signed_monomial_count = sum(
        1
        for gate in gate_evidence
        if isinstance(gate, dict)
        and gate.get("algebra_class") == "signed_monomial"
    )
    schedule_digest = telemetry.get(
        "scheduled_logical_circuit_semantic_digest"
    )
    require(
        telemetry.get("schema_version") == 1
        and telemetry.get("policy") == "pre_run_registered_gate_mix_v1"
        and telemetry.get("decision_scope")
        == "scheduled_logical_circuit_before_wire_layout"
        and telemetry.get("selected_backend") == expected_backend
        and telemetry.get("selected_wire_layout") == expected_layout
        and telemetry.get("requested_wire_layout") == "automatic"
        and telemetry.get("gate_count") == expected_gate_count
        and telemetry.get("signed_monomial_gate_count")
        == expected_signed_monomial_count
        and observed_signed_monomial_count
        == expected_signed_monomial_count
        and telemetry.get("sparse_threshold_numerator") == 1
        and telemetry.get("sparse_threshold_denominator") == 2
        and telemetry.get("threshold_comparison") == "strictly_greater"
        and telemetry.get("tie_break") == "dense_cuquantum"
        and telemetry.get("deferred_monomial_epoch_enabled") is True
        and telemetry.get("affine_phase_compiler_enabled") is True
        and telemetry.get("runtime_gate_selector_evaluations") == 0
        and isinstance(schedule_digest, str)
        and schedule_digest.startswith("sha256:")
        and len(schedule_digest) == 71
        and record.get("backend") == "auto_cuda_cuquantum_plan"
        and record.get("auto_controller_kind")
        == "pre_run_registered_gate_mix_v1"
        and record.get("wire_layout") == expected_layout
        and record.get("requested_wire_layout") == "automatic"
        and record.get("calibration_digest") is None,
        "pre-run automatic selector identity is incomplete: "
        + json.dumps(telemetry, sort_keys=True),
    )
    if plan_only:
        require(
            record.get("record_type") == "plan"
            and record.get("status") == "PASS"
            and record.get("backend_constructed") is False
            and record.get("backend_initialized") is False
            and record.get("gates_executed") == 0
            and record.get("state_observations") == 0
            and "selector_elapsed_ns" not in telemetry,
            "plan-only automatic selection performed runtime work",
        )
    else:
        selector_elapsed = telemetry.get("selector_elapsed_ns")
        require(
            record.get("status") == "PASS"
            and record.get("accuracy_validated") is True
            and record.get("relative_l2", math.inf) <= 1.0e-12
            and record.get("structural_false_zero_events") == 0
            and record.get("auto_using_dense_backend")
            is (expected_backend == "dense_cuquantum")
            and record.get("auto_dense_backend") == "dense_cuquantum"
            and record.get("conversion_attempts") == 0
            and record.get("conversion_failures") == 0
            and record.get("representation_conversions") == 0
            and record.get("conversion_elapsed_ns") == 0.0
            and record.get("conversion_host_staging_bytes") == 0
            and record.get("conversion_transfer_bytes") == 0
            and record.get("conversion_disabled_due_to_export_cap") is False
            and record.get("conversion_disabled_due_to_failure") is False
            and record.get("conversion_disable_events") == 0
            and record.get("conversion_disabled_reason") is None
            and type(selector_elapsed) is float
            and math.isfinite(selector_elapsed)
            and selector_elapsed >= 0.0,
            "pre-run automatic execution or zero-conversion evidence failed",
        )
    return schedule_digest


def main() -> int:
    if len(sys.argv) != 4:
        raise RuntimeError(
            "usage: test_cli_custatevec_auto.py "
            "SPARSEQ_RUN CUDA_GATE_BENCH REPOSITORY_ROOT"
        )
    sparseq_run = Path(sys.argv[1])
    cuda_gate_bench = Path(sys.argv[2])
    repository = Path(sys.argv[3])
    sys.path.insert(0, str(repository / "scripts"))
    import run_paper_a_confirmation as confirmation  # noqa: PLC0415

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

        auto_plan_majority_circuit = directory / "auto-plan-majority.json"
        auto_plan_nonmajority_circuit = (
            directory / "auto-plan-nonmajority.json"
        )

        def x_gate(target: int) -> dict[str, object]:
            return {
                "name": "x",
                "targets": [target],
                "controls": [],
                "matrix": [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 0.0],
                ],
            }

        def h_gate(target: int) -> dict[str, object]:
            return {
                "name": "h",
                "targets": [target],
                "controls": [],
                "matrix": [
                    [hadamard_scale, 0.0],
                    [hadamard_scale, 0.0],
                    [hadamard_scale, 0.0],
                    [-hadamard_scale, 0.0],
                ],
            }

        for path, gates in (
            (
                auto_plan_majority_circuit,
                [x_gate(5), x_gate(4), h_gate(3)],
            ),
            (
                auto_plan_nonmajority_circuit,
                [x_gate(5), h_gate(4), h_gate(3)],
            ),
        ):
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "num_qubits": 6,
                        "seed": 41,
                        "gates": gates,
                    }
                ),
                encoding="utf-8",
            )

        def auto_plan_command(
            path: Path, *, plan_only: bool
        ) -> list[str]:
            command = [
                str(sparseq_run),
                "--circuit",
                str(path),
                "--backend",
                "auto_cuda_cuquantum_plan",
                "--precision",
                "fp64",
                "--block-bits",
                "2",
                "--wire-layout",
                "automatic",
                "--affine-phase-compiler",
                "--no-trace-orbit-activity",
                "--no-verify-each-gate",
            ]
            if plan_only:
                command.append("--plan-only")
            else:
                command.extend(
                    [
                        "--verify-final-state",
                        "--verification-backend",
                        "dense_cuquantum",
                        "--final-state-evidence",
                    ]
                )
            command.extend(["--output", "-"])
            return command

        majority_plan_run = run(
            auto_plan_command(
                auto_plan_majority_circuit, plan_only=True
            ),
            environment,
        )
        nonmajority_plan_run = run(
            auto_plan_command(
                auto_plan_nonmajority_circuit, plan_only=True
            ),
            environment,
        )
        require(majority_plan_run.returncode == 0, majority_plan_run.stderr)
        require(
            nonmajority_plan_run.returncode == 0,
            nonmajority_plan_run.stderr,
        )
        majority_plan = json.loads(majority_plan_run.stdout)
        nonmajority_plan = json.loads(nonmajority_plan_run.stdout)
        majority_plan_digest = validate_auto_plan_record(
            majority_plan,
            expected_backend="block_sparse_cuda",
            expected_layout="planned",
            expected_gate_count=3,
            expected_signed_monomial_count=2,
            plan_only=True,
        )
        nonmajority_plan_digest = validate_auto_plan_record(
            nonmajority_plan,
            expected_backend="dense_cuquantum",
            expected_layout="identity",
            expected_gate_count=3,
            expected_signed_monomial_count=1,
            plan_only=True,
        )
        require(
            majority_plan_digest != nonmajority_plan_digest,
            "pre-run automatic plans did not bind layout and schedule",
        )

        majority_auto_run = run(
            auto_plan_command(
                auto_plan_majority_circuit, plan_only=False
            ),
            environment,
        )
        nonmajority_auto_run = run(
            auto_plan_command(
                auto_plan_nonmajority_circuit, plan_only=False
            ),
            environment,
        )
        require(majority_auto_run.returncode == 0, majority_auto_run.stderr)
        require(
            nonmajority_auto_run.returncode == 0,
            nonmajority_auto_run.stderr,
        )
        majority_auto = json.loads(majority_auto_run.stdout)
        nonmajority_auto = json.loads(nonmajority_auto_run.stdout)
        majority_run_digest = validate_auto_plan_record(
            majority_auto,
            expected_backend="block_sparse_cuda",
            expected_layout="planned",
            expected_gate_count=3,
            expected_signed_monomial_count=2,
            plan_only=False,
        )
        nonmajority_run_digest = validate_auto_plan_record(
            nonmajority_auto,
            expected_backend="dense_cuquantum",
            expected_layout="identity",
            expected_gate_count=3,
            expected_signed_monomial_count=1,
            plan_only=False,
        )
        require(
            majority_run_digest == majority_plan_digest
            and nonmajority_run_digest == nonmajority_plan_digest
            and nonmajority_auto["wire_layout_logical_to_physical"]
            == list(range(6))
            and majority_auto["scheduled_logical_circuit_digest"]
            == majority_plan["scheduled_logical_circuit_digest"]
            and nonmajority_auto["scheduled_logical_circuit_digest"]
            == nonmajority_plan["scheduled_logical_circuit_digest"],
            "plan-only and runtime automatic decisions diverged",
        )

        def direct_plan_child_command(
            path: Path, backend: str, wire_layout: str
        ) -> list[str]:
            return [
                str(sparseq_run),
                "--circuit",
                str(path),
                "--backend",
                backend,
                "--precision",
                "fp64",
                "--block-bits",
                "2",
                "--wire-layout",
                wire_layout,
                "--affine-phase-compiler",
                "--no-trace-orbit-activity",
                "--no-verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                "dense_cuquantum",
                "--final-state-evidence",
                "--output",
                "-",
            ]

        majority_direct_run = run(
            direct_plan_child_command(
                auto_plan_majority_circuit,
                "block_sparse_cuda",
                "planned",
            ),
            environment,
        )
        nonmajority_direct_run = run(
            direct_plan_child_command(
                auto_plan_nonmajority_circuit,
                "dense_cuquantum",
                "identity",
            ),
            environment,
        )
        require(
            majority_direct_run.returncode == 0,
            majority_direct_run.stderr,
        )
        require(
            nonmajority_direct_run.returncode == 0,
            nonmajority_direct_run.stderr,
        )
        majority_direct = json.loads(majority_direct_run.stdout)
        nonmajority_direct = json.loads(nonmajority_direct_run.stdout)
        require(
            majority_auto["final_state_digest"]
            == majority_direct["final_state_digest"]
            and majority_auto["exact_support_digest"]
            == majority_direct["exact_support_digest"]
            and nonmajority_auto["final_state_digest"]
            == nonmajority_direct["final_state_digest"]
            and nonmajority_auto["exact_support_digest"]
            == nonmajority_direct["exact_support_digest"],
            "pre-run selected child diverged from its direct exact arm",
        )

        calibration_rejected = run(
            auto_plan_command(
                auto_plan_majority_circuit, plan_only=True
            )
            + ["--calibration", str(directory / "unused.json")],
            environment,
        )
        require(
            calibration_rejected.returncode == 1
            and "calibration-free" in calibration_rejected.stderr,
            "pre-run automatic backend accepted a calibration artifact",
        )

        automatic_layout_rejected = run(
            [
                str(sparseq_run),
                "--circuit",
                str(auto_plan_nonmajority_circuit),
                "--backend",
                "dense_cuquantum",
                "--wire-layout",
                "automatic",
                "--no-verify-each-gate",
                "--output",
                "-",
            ],
            environment,
        )
        require(
            automatic_layout_rejected.returncode == 1
            and "reserved for auto_cuda_cuquantum_plan"
            in automatic_layout_rejected.stderr,
            "a fixed backend accepted the automatic wire-layout policy",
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
                "--measurement-boundary",
                "apply-gate-finalize",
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
            and artifact["domain"]["timing_scope"]
            == "host_wall_Backend::ApplyGate_plus_Backend::Finalize"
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
        cost_class_key = (
            "sparseq-cost-class-v1:b=0|a=general_diagonal"
            "|r=1|t=E|c=0|u=none"
        )
        portfolio_curve = dict(artifact)
        portfolio_curve["cost_class_key"] = cost_class_key
        portfolio = {
            "schema_version": 2,
            "kind": "sparseq.auto-calibration-portfolio",
            "sparse_backend": "block_sparse_cuda",
            "dense_backend": "dense_cuquantum",
            "curves": [portfolio_curve],
            "conversion": {
                "elapsed_ns": 1.0,
                "artifact_digest": "sha256:cli-test-conversion-v1",
                "domain": artifact["domain"],
            },
            "planned_gate_semantic_digests": [gate_digest] * 6,
            "planned_gate_cost_class_keys": [cost_class_key] * 6,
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
        require(
            all(
                decision["cost_class_key"] == cost_class_key
                for decision in selector["decisions"]
            ),
            "portfolio decisions omitted the runtime cost-class identity",
        )
        confirmation_config = confirmation.load_config(
            repository
            / "configs/experiments/jetson-auto-policy-confirmation.json"
        )
        selector_digest = confirmation.selector_decision_path_digest(
            portfolio_result,
            confirmation_config["variants"][2],
            role_label="real converted portfolio CLI",
            expected_gate_semantic_digests=[gate_digest] * 6,
            expected_cost_class_keys=[cost_class_key] * 6,
        )
        require(
            isinstance(selector_digest, str)
            and selector_digest.startswith("sha256:"),
            "campaign validator rejected the real converted selector path",
        )

        legacy_portfolio = dict(portfolio)
        legacy_portfolio["schema_version"] = 1
        legacy_portfolio["curves"] = [artifact]
        legacy_portfolio.pop("planned_gate_cost_class_keys")
        legacy_path = directory / "portfolio-v1.json"
        legacy_path.write_text(
            json.dumps(legacy_portfolio), encoding="utf-8"
        )
        legacy_command = list(portfolio_command)
        legacy_command[
            legacy_command.index(str(portfolio_path))
        ] = str(legacy_path)
        legacy_run = run(legacy_command, environment)
        require(
            legacy_run.returncode == 0,
            "unique-class schema-v1 compatibility failed: "
            + legacy_run.stderr,
        )

        colliding_curve = json.loads(json.dumps(artifact))
        colliding_curve["domain"]["gate_semantic_digest"] = (
            "fnv1a64-gate-v1:0000000000000001"
        )
        legacy_collision = dict(legacy_portfolio)
        legacy_collision["curves"] = [artifact, colliding_curve]
        legacy_collision_path = directory / "portfolio-v1-collision.json"
        legacy_collision_path.write_text(
            json.dumps(legacy_collision), encoding="utf-8"
        )
        legacy_collision_command = list(portfolio_command)
        legacy_collision_command[
            legacy_collision_command.index(str(portfolio_path))
        ] = str(legacy_collision_path)
        legacy_collision_run = run(
            legacy_collision_command, environment
        )
        require(
            legacy_collision_run.returncode == 1
            and "regenerate schema_version 2"
            in legacy_collision_run.stderr,
            "schema-v1 compatibility accepted a cost-class collision",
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

        wrong_cost_class = dict(portfolio)
        wrong_cost_class["planned_gate_cost_class_keys"] = [
            "sparseq-cost-class-v1:b=0|a=mixing"
            "|r=1|t=E|c=0|u=none"
        ] * 6
        wrong_cost_class_path = directory / "wrong-cost-class.json"
        wrong_cost_class_path.write_text(
            json.dumps(wrong_cost_class), encoding="utf-8"
        )
        wrong_cost_class_command = list(portfolio_command)
        wrong_cost_class_command[
            wrong_cost_class_command.index(str(portfolio_path))
        ] = str(wrong_cost_class_path)
        wrong_cost_class_run = run(
            wrong_cost_class_command, environment
        )
        require(
            wrong_cost_class_run.returncode == 1
            and "cost-class horizon" in wrong_cost_class_run.stderr,
            "portfolio accepted a tampered planned cost class",
        )

        wrong_curve_key = dict(portfolio)
        tampered_curve = dict(portfolio_curve)
        tampered_curve["cost_class_key"] = (
            "sparseq-cost-class-v1:b=0|a=mixing"
            "|r=1|t=E|c=0|u=none"
        )
        wrong_curve_key["curves"] = [tampered_curve]
        wrong_curve_key_path = directory / "wrong-curve-key.json"
        wrong_curve_key_path.write_text(
            json.dumps(wrong_curve_key), encoding="utf-8"
        )
        wrong_curve_key_command = list(portfolio_command)
        wrong_curve_key_command[
            wrong_curve_key_command.index(str(portfolio_path))
        ] = str(wrong_curve_key_path)
        wrong_curve_key_run = run(
            wrong_curve_key_command, environment
        )
        require(
            wrong_curve_key_run.returncode == 1
            and "does not match its domain"
            in wrong_curve_key_run.stderr,
            "portfolio accepted a tampered curve cost-class key",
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
