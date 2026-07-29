#!/usr/bin/env python3
"""Prepare sealed Jetson auto-policy portfolios without campaign leakage.

The production path has three deliberately separate inputs:

* kernel-free ``sparseq-run --plan-only`` records bind held-out circuit order;
* a frozen, seed-disjoint microbenchmark suite supplies every coarse class;
* full-density conversion cases supply a conservative one-way switch cost.

No held-out state, support, timing, or selector observation enters a curve.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import build_auto_portfolio as portfolio_builder  # noqa: E402
import capture_jetson_readonly_preflight as readonly_preflight  # noqa: E402
import run_paper_a_confirmation as campaign  # noqa: E402


MANIFEST_SCHEMA_VERSION = 1
TRACE_MODES = ("trace-off", "trace-on")
TRAINING_SUITE = "frozen-q18-b0-b10-boundary-contexts-v1"
SPARSE_BACKEND = "block_sparse_cuda"
DENSE_BACKEND = "dense_cuquantum"
PRODUCTION_WARMUPS = 10
PRODUCTION_SAMPLES = 100
MIRRORED_CASES = 2
PLAN_PROHIBITED_FIELDS = frozenset({
    "gate_traces",
    "elapsed_ns",
    "timing_scope",
    "active_blocks",
    "input_active_blocks",
    "nonzero_amplitudes",
    "exact_support_digest",
    "final_state_digest",
    "portfolio_selector_telemetry",
})


@dataclass(frozen=True)
class CostClassSpec:
    qubits: int
    block_bits: int
    algebra_class: str
    target_pattern: str
    control_pattern: str

    @property
    def key(self) -> str:
        targets = [
            0 if locality == "I" else self.block_bits
            for locality in self.target_pattern
        ]
        controls = [
            0 if locality == "I" else self.block_bits
            for locality in self.control_pattern
        ]
        return portfolio_builder.cost_class_key(
            self.block_bits,
            self.algebra_class,
            targets,
            controls,
        )


@dataclass(frozen=True)
class TrainingMember:
    spec: CostClassSpec
    member: int
    seed: int
    targets: tuple[int, ...]
    controls: tuple[int, ...]


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256(path: Path) -> str:
    return campaign.sha256(path)


def fnv1a64(path: Path) -> str:
    return campaign.fnv1a64(path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_record_git_sha(
    record: Mapping[str, Any],
    expected_full_git_sha: str,
    *,
    context: str,
) -> None:
    require(
        len(expected_full_git_sha) == 40
        and record.get("git_sha") == expected_full_git_sha[:12],
        f"{context} was emitted by a stale or different binary",
    )


def write_new_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(value) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def write_new_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def run_checked(
    command: Sequence[str],
    *,
    environment: Mapping[str, str],
    stdout_path: Path | None = None,
) -> None:
    completed = subprocess.run(
        list(command),
        cwd=REPOSITORY_ROOT,
        env=dict(environment),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): "
            f"{' '.join(command)}\n{completed.stderr[-4096:]}"
        )
    if stdout_path is not None:
        write_new_text(stdout_path, completed.stdout)


def density_grid(qubits: int, block_bits: int) -> tuple[float, ...]:
    require(
        0 <= block_bits <= qubits < 63,
        "invalid calibration geometry",
    )
    logical_bits = qubits - block_bits
    return tuple(math.ldexp(1.0, exponent) for exponent in range(-logical_bits, 1))


def possible_localities(qubits: int, block_bits: int) -> tuple[str, ...]:
    result: list[str] = []
    if block_bits > 0:
        result.append("I")
    if block_bits < qubits:
        result.append("E")
    return tuple(result)


def frozen_cost_classes(
    qubits: int, block_bits: int
) -> tuple[CostClassSpec, ...]:
    localities = possible_localities(qubits, block_bits)
    specs: set[CostClassSpec] = set()
    for algebra in ("signed_monomial", "general_diagonal", "mixing"):
        for target in localities:
            specs.add(
                CostClassSpec(qubits, block_bits, algebra, target, "")
            )
            for control in localities:
                specs.add(
                    CostClassSpec(
                        qubits, block_bits, algebra, target, control
                    )
                )
    for targets in itertools.product(localities, repeat=2):
        specs.add(
            CostClassSpec(
                qubits,
                block_bits,
                "signed_monomial",
                "".join(targets),
                "",
            )
        )
    return tuple(sorted(specs, key=lambda spec: spec.key))


def locality_pool(
    locality: str, qubits: int, block_bits: int
) -> tuple[int, ...]:
    if locality == "I":
        return tuple(range(block_bits))
    if locality == "E":
        return tuple(range(block_bits, qubits))
    raise ValueError(f"invalid locality: {locality}")


def exact_contexts(
    spec: CostClassSpec,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    target_pools = [
        locality_pool(locality, spec.qubits, spec.block_bits)
        for locality in spec.target_pattern
    ]
    control_pools = [
        locality_pool(locality, spec.qubits, spec.block_bits)
        for locality in spec.control_pattern
    ]
    contexts: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for targets in itertools.product(*target_pools):
        if len(set(targets)) != len(targets):
            continue
        for controls in (
            itertools.product(*control_pools)
            if control_pools
            else [()]
        ):
            if (
                len(set(controls)) == len(controls)
                and set(targets).isdisjoint(controls)
            ):
                contexts.add((tuple(targets), tuple(controls)))
    ordered = tuple(sorted(contexts))
    require(
        len(ordered) >= 2,
        f"frozen class has fewer than two exact contexts: {spec.key}",
    )
    return (ordered[0], ordered[-1])


def frozen_training_members(
    qubits: int,
    block_bits: int,
    training_seeds: Sequence[int],
) -> tuple[TrainingMember, ...]:
    require(
        len(training_seeds) == 2
        and len(set(training_seeds)) == 2,
        "frozen training suite requires exactly two distinct base seeds",
    )
    members: list[TrainingMember] = []
    geometry_offset = block_bits * 1_000_000
    for class_index, spec in enumerate(
        frozen_cost_classes(qubits, block_bits)
    ):
        for member, (targets, controls) in enumerate(exact_contexts(spec)):
            members.append(
                TrainingMember(
                    spec=spec,
                    member=member,
                    seed=(
                        int(training_seeds[member])
                        + geometry_offset
                        + class_index * 1_000
                    ),
                    targets=targets,
                    controls=controls,
                )
            )
    return tuple(members)


def trace_specific_member(
    member: TrainingMember, trace_mode: str
) -> TrainingMember:
    require(trace_mode in TRACE_MODES, "invalid training trace mode")
    return TrainingMember(
        spec=member.spec,
        member=member.member,
        seed=member.seed + (
            100_000_000 if trace_mode == "trace-on" else 0
        ),
        targets=member.targets,
        controls=member.controls,
    )


def realized_member_seeds(member: TrainingMember) -> set[int]:
    case_count = (
        len(density_grid(member.spec.qubits, member.spec.block_bits))
        * MIRRORED_CASES
    )
    return set(range(member.seed, member.seed + case_count))


def conversion_training_seed(
    qubits: int,
    block_bits: int,
    trace_mode: str,
    member: int,
) -> int:
    require(trace_mode in TRACE_MODES, "invalid conversion trace mode")
    return (
        500_000_000
        + qubits * 10_000_000
        + block_bits * 100_000
        + (50_000 if trace_mode == "trace-on" else 0)
        + member * 1_000
        + 1
    )


def gate_name(spec: CostClassSpec) -> str:
    if spec.algebra_class == "signed_monomial":
        return "swap" if len(spec.target_pattern) == 2 else "x"
    if spec.algebra_class == "general_diagonal":
        return "rz"
    if spec.algebra_class == "mixing":
        return "h"
    raise ValueError(f"unsupported frozen algebra class: {spec.algebra_class}")


def load_one_jsonl(path: Path) -> dict[str, Any]:
    records = campaign.load_jsonl(path)
    require(len(records) == 1, f"{path}: expected exactly one JSONL record")
    return records[0]


def validate_plan_record(
    record: Mapping[str, Any],
    *,
    family: Mapping[str, Any],
    seed: int,
    trace_mode: str,
    expected_git_sha: str | None = None,
) -> None:
    require(
        record.get("schema_version") == 1
        and record.get("record_type") == "plan"
        and record.get("status") == "PASS",
        "schedule evidence is not a PASS plan-only record",
    )
    if expected_git_sha is not None:
        validate_record_git_sha(
            record,
            expected_git_sha,
            context="plan-only record",
        )
    for field in record:
        require(
            field not in PLAN_PROHIBITED_FIELDS
            and not field.endswith("_elapsed_ns"),
            f"plan-only record leaked dynamic field {field}",
        )
    for field, expected in (
        ("backend_constructed", False),
        ("backend_initialized", False),
        ("gates_executed", 0),
        ("state_observations", 0),
        ("calibration_digest", None),
        ("seed", seed),
        ("qubits", int(family["qubits"])),
        ("block_bits", int(family["block_bits"])),
        ("trace_orbit_activity", trace_mode == "trace-on"),
        ("gate_scratch_reuse", True),
    ):
        require(
            record.get(field) == expected,
            f"plan-only proof field differs: {field}",
        )
    planned = record.get("planned_gates")
    digests = record.get("planned_gate_semantic_digests")
    cost_classes = record.get("planned_gate_cost_class_keys")
    require(
        isinstance(planned, list)
        and planned
        and isinstance(digests, list)
        and isinstance(cost_classes, list)
        and len(planned) == len(digests) == len(cost_classes)
        == record.get("gate_trace_reserve"),
        "plan-only horizon is incomplete",
    )
    for index, gate in enumerate(planned):
        require(
            isinstance(gate, dict)
            and set(gate)
            == {
                "gate_index",
                "gate_semantic_digest",
                "target_signature",
                "control_signature",
                "algebra_class",
            }
            and gate["gate_index"] == index
            and gate["gate_semantic_digest"] == digests[index],
            "plan-only gate semantics are malformed",
        )


def plan_cost_classes(record: Mapping[str, Any]) -> set[str]:
    value = record.get("planned_gate_cost_class_keys")
    require(
        isinstance(value, list)
        and value
        and all(isinstance(key, str) and key for key in value),
        "plan cost-class horizon is invalid",
    )
    return set(value)


def plan_command(
    runner: Path,
    platform: Path,
    config: Mapping[str, Any],
    family: Mapping[str, Any],
    seed: int,
    trace_mode: str,
    output: Path,
) -> list[str]:
    trace_flag = (
        "--trace-orbit-activity"
        if trace_mode == "trace-on"
        else "--no-trace-orbit-activity"
    )
    return [
        str(runner),
        "--plan-only",
        "--builtin",
        str(family["builtin"]),
        "--qubits",
        str(family["qubits"]),
        "--depth",
        str(family["depth"]),
        "--active-qubits",
        str(family["active_qubits"]),
        "--epochs",
        str(family["epochs"]),
        "--seed",
        str(seed),
        "--backend",
        SPARSE_BACKEND,
        "--precision",
        str(config["precision"]),
        "--block-bits",
        str(family["block_bits"]),
        "--wire-layout",
        "planned",
        "--platform",
        str(platform),
        "--numerical-contract",
        str(config["numerical_contract"]),
        trace_flag,
        "--no-trace-nonzero-amplitudes",
        "--certified-support",
        "--internal-all-active-direct-commit",
        "--external-all-active-direct-commit",
        "--external-diagonal-support-fast-path",
        "--gate-scratch-reuse",
        "--deferred-monomial-epoch",
        "--affine-phase-compiler",
        "--block-phase-frame",
        "--active-id-orbit-planner",
        "--sorted-inverse-publication-fast-path",
        "--no-zero-estimator-shadow",
        "--max-deferred-actions",
        "1024",
        "--no-verify-each-gate",
        "--no-verify-final-state",
        "--no-final-state-evidence",
        "--no-per-gate-state-digest-trace",
        "--output",
        str(output),
    ]


def gate_command(
    binary: Path,
    member: TrainingMember,
    trace_mode: str,
    *,
    warmups: int = PRODUCTION_WARMUPS,
    samples: int = PRODUCTION_SAMPLES,
    densities: Sequence[float] | None = None,
) -> list[str]:
    spec = member.spec
    command = [
        str(binary),
        "--qubits",
        str(spec.qubits),
        "--block-bits",
        str(spec.block_bits),
        "--target",
        str(member.targets[0]),
        "--gate",
        gate_name(spec),
        "--warmup",
        str(warmups),
        "--iterations",
        str(samples),
        "--seed",
        str(member.seed),
        "--precision",
        "fp32",
        "--dense-backend",
        DENSE_BACKEND,
        "--backend-order",
        "mirrored",
        "--density-order",
        "seeded-permutation",
        "--certified-support",
        "on",
        "--trace-orbit-activity",
        "on" if trace_mode == "trace-on" else "off",
        "--deferred-monomial-epoch",
        "on",
        "--affine-phase-compiler",
        "on",
        "--block-phase-frame",
        "on",
        "--active-id-orbit-planner",
        "on",
        "--sorted-inverse-publication-fast-path",
        "on",
        "--zero-estimator-shadow",
        "off",
        "--internal-all-active-direct-commit",
        "on",
        "--external-all-active-direct-commit",
        "on",
        "--external-diagonal-support-fast-path",
        "on",
        "--gate-scratch-reuse",
        "on",
        "--measurement-boundary",
        "apply-gate-finalize",
        "--final-export",
        "off",
        "--max-deferred-actions",
        "1024",
        "--finiteness-mode",
        # The benchmark applies this mode only to gates whose sparse path
        # actually requires a finite-state certificate.  Always requesting
        # runtime-scan therefore leaves every other cost class in domain
        # "none", while external diagonal curves include the scan that a
        # steady-state circuit may need after a mixing gate.  A fresh-import
        # known-finite curve is not valid for that steady-state path.
        "runtime-scan",
    ]
    if len(member.targets) == 2:
        command += ["--target2", str(member.targets[1])]
    if member.controls:
        require(
            len(member.controls) == 1,
            "frozen training gates support one control",
        )
        command += [
            "--control",
            str(member.controls[0]),
            "--control-value",
            "1",
        ]
    for density in (
        density_grid(spec.qubits, spec.block_bits)
        if densities is None
        else densities
    ):
        command += ["--density", format(density, ".17g")]
    return command


def conversion_command(
    binary: Path,
    qubits: int,
    block_bits: int,
    trace_mode: str,
    seed: int,
    *,
    warmups: int = PRODUCTION_WARMUPS,
    samples: int = PRODUCTION_SAMPLES,
) -> list[str]:
    return [
        str(binary),
        "--qubits",
        str(qubits),
        "--block-bits",
        str(block_bits),
        "--density",
        "1",
        "--precision",
        "fp32",
        "--warmup",
        str(warmups),
        "--iterations",
        str(samples),
        "--seed",
        str(seed),
        "--trace-orbit-activity",
        "on" if trace_mode == "trace-on" else "off",
        "--affine-phase-compiler",
        "on",
        "--active-id-orbit-planner",
        "on",
    ]


def validate_member_raw(
    path: Path,
    member: TrainingMember,
    *,
    expected_git_sha: str | None = None,
) -> None:
    rows = campaign.load_jsonl(path)
    if expected_git_sha is not None:
        for index, row in enumerate(rows):
            validate_record_git_sha(
                row,
                expected_git_sha,
                context=f"gate benchmark record {index}",
            )
    raw = [row for row in rows if row.get("record_type") == "cuda_gate_raw"]
    densities = density_grid(member.spec.qubits, member.spec.block_bits)
    expected_finiteness_precondition = (
        "runtime_scan_included"
        if (
            member.spec.algebra_class == "general_diagonal"
            and "E" in member.spec.target_pattern
        )
        else "none"
    )
    require(
        raw
        and all(
            row.get("backend_order_protocol")
            == "paired_mirrored_dense_sparse_v1"
            and row.get("density_order_protocol")
            == "seeded_density_permutation_v1"
            and row.get("gate_scratch_reuse") is True
            and row.get("measurement_boundary")
            == "apply_gate_then_finalize_v1"
            and row.get("timing_scope")
            == "host_wall_Backend::ApplyGate_plus_Backend::Finalize"
            and row.get("boundary_finalize_invoked") is True
            and row.get(
                "post_boundary_metadata_program_actions_pending"
            )
            == 0
            for row in raw
        ),
        "raw training records lack required policy/order/boundary evidence",
    )
    require(
        all(
            row.get("finiteness_precondition")
            == expected_finiteness_precondition
            for row in raw
        ),
        "raw training records have an invalid finiteness precondition",
    )
    for index, row in enumerate(raw):
        location = f"raw training record {index}"
        elapsed = row.get("elapsed_ns")
        apply_elapsed = row.get("apply_gate_elapsed_ns")
        finalize_elapsed = row.get("boundary_finalize_elapsed_ns")
        backend_finalize_elapsed = row.get(
            "boundary_backend_finalization_elapsed_ns"
        )
        require(
            all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0.0
                for value in (
                    elapsed,
                    apply_elapsed,
                    finalize_elapsed,
                    backend_finalize_elapsed,
                )
            ),
            f"{location}: boundary timings must be finite and non-negative",
        )
        require(
            math.isclose(
                float(elapsed),
                float(apply_elapsed) + float(finalize_elapsed),
                rel_tol=1e-12,
                abs_tol=1e-6,
            ),
            f"{location}: boundary timing decomposition is inconsistent",
        )
        pending = row.get("metadata_program_actions_pending")
        boundary_actions = row.get("boundary_finalization_actions")
        boundary_bytes_read = row.get(
            "boundary_finalization_metadata_bytes_read"
        )
        boundary_bytes_written = row.get(
            "boundary_finalization_metadata_bytes_written"
        )
        require(
            all(
                type(value) is int and value >= 0
                for value in (
                    pending,
                    boundary_actions,
                    boundary_bytes_read,
                    boundary_bytes_written,
                )
            ),
            f"{location}: boundary counters must be non-negative integers",
        )
        require(
            boundary_actions == pending,
            f"{location}: Finalize did not consume every pending action",
        )
        backend = row.get("backend")
        data_motion = row.get("data_motion")
        flushed_actions = row.get("metadata_program_actions_flushed")
        metadata_epoch_depth = row.get("metadata_epoch_depth")
        deferred_motion = data_motion in {
            "metadata_program_append",
            "metadata_affine_compose",
        }
        require(
            backend in {"block_sparse_cuda", DENSE_BACKEND}
            and type(flushed_actions) is int
            and flushed_actions >= 0
            and type(metadata_epoch_depth) is int
            and metadata_epoch_depth >= 0,
            f"{location}: malformed backend/deferred-trace evidence",
        )
        if backend != "block_sparse_cuda":
            require(
                pending == 0 and not deferred_motion,
                f"{location}: dense row fabricated deferred metadata work",
            )
        if pending > 0:
            require(
                backend == "block_sparse_cuda"
                and deferred_motion
                and row.get("metadata_program_flushed") is False
                and flushed_actions == 0
                and metadata_epoch_depth == pending,
                f"{location}: pending metadata trace is inconsistent",
            )
        elif deferred_motion:
            require(
                row.get("metadata_program_flushed") is True
                and flushed_actions > 0,
                f"{location}: deferred label lacks an in-gate flush",
            )
        if pending == 0:
            require(
                boundary_bytes_read == 0
                and boundary_bytes_written == 0
                and float(backend_finalize_elapsed) == 0.0,
                f"{location}: no-op Finalize reported backend metadata work",
            )
        else:
            require(
                float(finalize_elapsed) > 0.0
                and float(backend_finalize_elapsed) > 0.0
                and boundary_bytes_read > 0
                and boundary_bytes_written > 0,
                f"{location}: materializing Finalize lacks positive work",
            )
            tolerance = max(
                1.0, abs(float(finalize_elapsed)) * 1e-12
            )
            require(
                float(backend_finalize_elapsed)
                <= float(finalize_elapsed) + tolerance,
                f"{location}: backend Finalize exceeds its host boundary",
            )
    iteration_groups: dict[tuple[object, ...], set[int]] = {}
    iteration_counts: dict[tuple[object, ...], int] = {}
    for index, row in enumerate(raw):
        location = f"raw training record {index}"
        iteration = row.get("iteration")
        measured_iterations = row.get("measured_iterations")
        warmup_iterations = row.get("warmup_iterations")
        case_id = row.get("case_id")
        pair_order = row.get("backend_pair_order")
        ratio = row.get("active_block_ratio")
        require(
            type(iteration) is int
            and type(measured_iterations) is int
            and warmup_iterations == PRODUCTION_WARMUPS
            and measured_iterations == PRODUCTION_SAMPLES
            and 0 <= iteration < measured_iterations
            and isinstance(case_id, str)
            and bool(case_id)
            and pair_order
            in {"dense_then_sparse", "sparse_then_dense"}
            and isinstance(ratio, (int, float))
            and not isinstance(ratio, bool)
            and math.isfinite(float(ratio)),
            f"{location}: malformed iteration/case evidence",
        )
        key = (
            row.get("backend"),
            case_id,
            pair_order,
            float(ratio),
        )
        observed = iteration_groups.setdefault(key, set())
        require(
            iteration not in observed,
            f"{location}: duplicate iteration in one backend/case cell",
        )
        observed.add(iteration)
        expected_count = iteration_counts.setdefault(
            key, measured_iterations
        )
        require(
            expected_count == measured_iterations,
            f"{location}: measured_iterations changed within a cell",
        )
    for key, expected_count in iteration_counts.items():
        require(
            iteration_groups[key] == set(range(expected_count)),
            f"{key}: incomplete production iteration coverage",
        )
    for ratio in densities:
        realized = max(
            ratio,
            math.ldexp(
                1.0,
                -(member.spec.qubits - member.spec.block_bits),
            ),
        )
        rows_at_ratio = [
            row
            for row in raw
            if math.isclose(
                float(row["active_block_ratio"]),
                realized,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
        ]
        orders = {
            str(row["backend_pair_order"]) for row in rows_at_ratio
        }
        require(
            orders == {"dense_then_sparse", "sparse_then_dense"},
            "every density must contain both mirrored backend orders",
        )


def conservative_class_curve(
    curves: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    require(len(curves) >= 2, "coarse class requires two exact curves")
    validated = [
        portfolio_builder.validate_curve(curve, f"curve[{index}]")
        for index, curve in enumerate(curves)
    ]
    keys = {item[1] for item in validated}
    digests = {item[0] for item in validated}
    require(
        len(keys) == 1 and len(digests) == len(curves),
        "training members must share one class and distinct exact digests",
    )
    point_ratios = [
        [float(point["active_block_ratio"]) for point in curve["points"]]
        for curve in curves
    ]
    require(
        all(ratios == point_ratios[0] for ratios in point_ratios[1:]),
        "class member density grids differ",
    )
    selected = min(curves, key=canonical_bytes)
    result = json.loads(json.dumps(selected))
    result["aggregation"] = (
        "conservative_min_sparse_p50_max_dense_p50_across_"
        "frozen_exact_contexts"
    )
    result["source_files"] = sorted({
        source
        for curve in curves
        for source in curve.get("source_files", [])
    })
    result["selected_record_count"] = sum(
        int(curve["selected_record_count"]) for curve in curves
    )
    result["points"] = []
    for index, ratio in enumerate(point_ratios[0]):
        member_points = [curve["points"][index] for curve in curves]
        result["points"].append({
            "active_block_ratio": ratio,
            "sparse_gate_ns": min(
                float(point["sparse_gate_ns"]) for point in member_points
            ),
            "dense_gate_ns": max(
                float(point["dense_gate_ns"]) for point in member_points
            ),
            "matched_context_count": sum(
                int(point["matched_context_count"])
                for point in member_points
            ),
            "samples_per_backend": sum(
                int(point["samples_per_backend"])
                for point in member_points
            ),
        })
    result["order_evidence"] = {
        "schema": "balanced-gate-calibration-order-v1",
        "backend_order_protocol": "paired_mirrored_dense_sparse_v1",
        "density_order_protocol": "seeded_density_permutation_v1",
        "density_count": len(result["points"]),
        "representative_count": len(curves),
        "exact_gate_semantic_digests": sorted(digests),
    }
    portfolio_builder.validate_curve(result, "conservative class curve")
    return result


def validate_density_coverage(
    curve: Mapping[str, Any], qubits: int, block_bits: int
) -> None:
    points = curve.get("points")
    require(isinstance(points, list) and points, "curve points are missing")
    minimum = math.ldexp(1.0, -(qubits - block_bits))
    require(
        float(points[0]["active_block_ratio"]) <= minimum
        and float(points[-1]["active_block_ratio"]) >= 1.0,
        "curve leaves scheduled support densities out of domain",
    )


def publish_new(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    require(not destination.exists(), f"refusing to overwrite {destination}")
    descriptor = os.open(
        destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
    )
    try:
        with source.open("rb") as input_stream, os.fdopen(
            descriptor, "wb"
        ) as output_stream:
            shutil.copyfileobj(input_stream, output_stream)
            output_stream.flush()
            os.fsync(output_stream.fileno())
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def artifact_entry(path: Path, kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "calibration_digest": fnv1a64(path),
        "size_bytes": path.stat().st_size,
    }


def verify_artifact_inventory(manifest: Mapping[str, Any]) -> None:
    inventory = manifest.get("artifact_inventory")
    require(isinstance(inventory, list), "artifact inventory is missing")
    require(
        all(isinstance(entry, dict) for entry in inventory)
        and len({str(entry["path"]) for entry in inventory}) == len(inventory),
        "artifact inventory contains invalid or duplicate entries",
    )
    for entry in inventory:
        artifact = Path(str(entry["path"]))
        require(
            artifact.is_file()
            and entry.get("sha256") == sha256(artifact)
            and entry.get("calibration_digest") == fnv1a64(artifact)
            and entry.get("size_bytes") == artifact.stat().st_size,
            f"artifact changed or is missing: {artifact}",
        )
    require(
        manifest.get("artifact_inventory_sha256")
        == canonical_sha256(inventory),
        "artifact inventory seal differs",
    )


def verify_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(manifest, dict)
        and manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION
        and manifest.get("record_type")
        == "jetson_auto_policy_calibration_preparation"
        and manifest.get("status") == "PASS"
        and manifest.get("qualification") == "claim_eligible"
        and manifest.get("claim_eligible") is True,
        "unsupported preparation manifest",
    )
    require(
        manifest.get("training_suite") == TRAINING_SUITE
        and manifest.get("leakage_boundary")
        == "heldout_plan_order_only_no_state_support_timing_consumed"
        and manifest.get("training_pool_frozen_before_heldout_plans") is True
        and manifest.get("heldout_plan_consumption")
        == "schedule_order_and_cost_class_keys_only",
        "preparation manifest does not seal the frozen no-leakage boundary",
    )

    def verify_file(path_key: str, sha_key: str) -> Path:
        artifact = Path(str(manifest.get(path_key, ""))).resolve()
        require(
            artifact.is_file()
            and manifest.get(sha_key) == sha256(artifact),
            f"sealed preparation input changed or is missing: {path_key}",
        )
        return artifact

    config_path = verify_file("config", "config_sha256")
    platform_path = verify_file("platform", "platform_sha256")
    initial_preflight_path = verify_file(
        "clock_preflight", "clock_preflight_sha256"
    )
    for path_key, sha_key in (
        ("preparation_script", "preparation_script_sha256"),
        ("calibrate_auto", "calibrate_auto_sha256"),
        ("portfolio_builder", "portfolio_builder_sha256"),
        ("runner", "runner_sha256"),
        ("gate_bench", "gate_bench_sha256"),
        ("conversion_bench", "conversion_bench_sha256"),
        (
            "calibration_telemetry_raw",
            "calibration_telemetry_raw_sha256",
        ),
        (
            "calibration_telemetry_parsed",
            "calibration_telemetry_parsed_sha256",
        ),
        (
            "calibration_task_telemetry_join",
            "calibration_task_telemetry_join_sha256",
        ),
        (
            "calibration_qualification_path",
            "calibration_qualification_sha256",
        ),
        ("commands", "commands_sha256"),
    ):
        verify_file(path_key, sha_key)
    config = campaign.load_config(config_path)
    platform_profile = json.loads(
        platform_path.read_text(encoding="utf-8")
    )
    initial_preflight = json.loads(
        initial_preflight_path.read_text(encoding="utf-8")
    )
    initial_records = initial_preflight.get("records")
    require(
        isinstance(initial_records, list) and initial_records,
        "sealed initial clock preflight records are missing",
    )
    campaign.validate_clock_preflight_envelope(
        initial_preflight,
        platform_profile,
        first_sample_monotonic_ns=max(
            int(record["completed_at_monotonic_ns"])
            for record in initial_records
        ),
    )
    require(
        campaign.platform_path(config) == platform_path
        and manifest.get("calibration_sampling_protocol")
        == config["auto_policy_campaign"]["calibration_sampling_protocol"]
        == {
            "warmups_per_case": PRODUCTION_WARMUPS,
            "samples_per_case": PRODUCTION_SAMPLES,
            "backend_order": "mirrored",
            "density_order": "seeded-permutation",
        },
        "preparation manifest config/platform/sampling binding differs",
    )
    require(
        manifest.get("clean_worktree") is True
        and manifest.get("dirty_worktree_override") is False
        and manifest.get("dirty_worktree_status_sha256")
        == canonical_sha256("")
        and manifest.get("operator_lock_asserted") is True
        and manifest.get("power_profile")
        == config["power_profile_label"],
        "preparation manifest is not a clean, operator-locked production run",
    )

    qualification_path = Path(
        str(manifest["calibration_qualification_path"])
    )
    qualification = json.loads(
        qualification_path.read_text(encoding="utf-8")
    )
    require(
        qualification == manifest.get("calibration_qualification")
        and qualification.get("qualification") == "claim_eligible"
        and qualification.get("reasons") == [],
        "calibration qualification is not sealed and claim eligible",
    )
    attestations = manifest.get("periodic_clock_attestations")
    require(
        isinstance(attestations, list)
        and len(attestations) >= 2
        and manifest.get("periodic_clock_attestations_sha256")
        == canonical_sha256(attestations),
        "periodic clock attestations are missing or unsealed",
    )
    capture_times: list[int] = []
    attestation_paths: set[Path] = set()
    for entry in attestations:
        require(
            isinstance(entry, dict)
            and entry.get("mode") == "external_readonly_contract_v1"
            and entry.get("source") == "periodic_in_process",
            "periodic clock attestation identity is invalid",
        )
        artifact = Path(str(entry.get("path", ""))).resolve()
        require(
            artifact.is_file()
            and artifact not in attestation_paths
            and entry.get("sha256") == sha256(artifact),
            "periodic clock attestation changed or is missing",
        )
        attestation_paths.add(artifact)
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        require(
            payload.get("record_type") == "jetson_readonly_clock_preflight"
            and payload.get("status") == "PASS"
            and payload.get("validation_reasons") == []
            and payload.get("platform_profile_sha256")
            == canonical_sha256(platform_profile),
            "periodic clock attestation payload is not a PASS for the "
            "sealed platform",
        )
        payload_records = payload.get("records")
        require(
            isinstance(payload_records, list) and payload_records,
            "periodic clock attestation records are missing",
        )
        payload_completed = max(
            int(record["completed_at_monotonic_ns"])
            for record in payload_records
        )
        campaign.validate_clock_preflight_envelope(
            payload,
            platform_profile,
            first_sample_monotonic_ns=payload_completed,
        )
        captured = entry.get("capture_completed_monotonic_ns")
        validated = entry.get("validated_at_monotonic_ns")
        require(
            isinstance(captured, int)
            and not isinstance(captured, bool)
            and captured == payload_completed
            and isinstance(validated, int)
            and not isinstance(validated, bool)
            and captured <= validated <= captured + 60_000_000_000,
            "periodic clock attestation monotonic time is invalid",
        )
        capture_times.append(captured)
    intervals = [
        (current - previous) / 1_000_000_000.0
        for previous, current in zip(capture_times, capture_times[1:])
    ]
    require(
        manifest.get("maximum_attestation_interval_seconds") == 600
        and manifest.get("periodic_attestation_intervals_seconds")
        == intervals
        and manifest.get("periodic_attestation_intervals_seconds_sha256")
        == canonical_sha256(intervals)
        and manifest.get("maximum_observed_attestation_interval_seconds")
        == max(intervals, default=0.0)
        and all(0.0 < interval <= 600.0 for interval in intervals),
        "periodic clock attestation interval seal is invalid",
    )

    commands_path = Path(str(manifest["commands"]))
    commands = json.loads(commands_path.read_text(encoding="utf-8"))
    require(
        isinstance(commands, list)
        and all(
            isinstance(entry, dict)
            and isinstance(entry.get("stage"), str)
            and isinstance(entry.get("command"), list)
            for entry in commands
        ),
        "preparation command inventory is invalid",
    )
    stages = [str(entry["stage"]) for entry in commands]
    training_stages = {
        "gate_microbench",
        "aggregate_exact_curve",
        "conversion_microbench",
    }
    require(
        stages.count("plan_schema_probe") == len(config["families"])
        and stages.count("plan") == 40
        and stages.count("build_portfolio") == 40
        and max(
            index
            for index, stage in enumerate(stages)
            if stage in training_stages
        )
        < min(index for index, stage in enumerate(stages) if stage == "plan")
        < min(
            index
            for index, stage in enumerate(stages)
            if stage == "build_portfolio"
        ),
        "frozen-training/heldout-plan/publication stage order is invalid",
    )

    probes = manifest.get("plan_schema_probes")
    require(
        isinstance(probes, list)
        and len(probes) == len(config["families"])
        and manifest.get("plan_schema_probes_sha256")
        == canonical_sha256(probes),
        "plan-schema probe inventory is missing or unsealed",
    )
    for probe in probes:
        probe_path = Path(str(probe.get("path", "")))
        require(
            probe_path.is_file()
            and probe.get("sha256") == sha256(probe_path),
            "plan-schema probe changed or is missing",
        )
        probe_record = load_one_jsonl(probe_path)
        validate_record_git_sha(
            probe_record,
            str(manifest["git_sha"]),
            context="sealed plan-schema probe",
        )

    binary_probes = manifest.get("binary_git_probes")
    require(
        isinstance(binary_probes, list)
        and len(binary_probes) == 2
        and manifest.get("binary_git_probes_sha256")
        == canonical_sha256(binary_probes),
        "binary git-identity probes are missing or unsealed",
    )
    for probe in binary_probes:
        probe_path = Path(str(probe.get("path", "")))
        require(
            probe_path.is_file()
            and probe.get("sha256") == sha256(probe_path)
            and probe.get("calibration_digest") == fnv1a64(probe_path)
            and probe.get("size_bytes") == probe_path.stat().st_size,
            "binary git-identity probe changed or is missing",
        )
        rows = campaign.load_jsonl(probe_path)
        require(rows, "binary git-identity probe emitted no records")
        for row_index, row in enumerate(rows):
            validate_record_git_sha(
                row,
                str(manifest["git_sha"]),
                context=f"sealed binary git probe record {row_index}",
            )

    training_members = manifest.get("training_members")
    realized_seeds = manifest.get("realized_gate_training_seeds")
    conversion_seeds = manifest.get("conversion_training_seeds")
    require(
        isinstance(training_members, list)
        and manifest.get("training_members_sha256")
        == canonical_sha256(training_members)
        and isinstance(realized_seeds, list)
        and manifest.get("realized_gate_training_seeds_sha256")
        == canonical_sha256(realized_seeds)
        and isinstance(conversion_seeds, list)
        and manifest.get("conversion_training_seeds_sha256")
        == canonical_sha256(conversion_seeds),
        "frozen training seed pool is missing or unsealed",
    )
    member_seed_union = {
        int(seed)
        for member in training_members
        for seed in member["realized_mirrored_seeds"]
    }
    heldout = {
        int(seed) for seed in config["instance_seeds"]
    } | {
        campaign.effective_seed(
            instance_seed=int(instance_seed),
            layout_seed=int(layout_seed),
            family_id=str(family["id"]),
        )
        for instance_seed in config["instance_seeds"]
        for layout_seed in config["layout_seeds"]
        for family in config["families"]
    }
    require(
        member_seed_union == set(realized_seeds)
        and len(realized_seeds) == len(set(realized_seeds))
        and len(conversion_seeds) == len(set(conversion_seeds))
        and set(realized_seeds).isdisjoint(conversion_seeds)
        and set(realized_seeds).isdisjoint(heldout)
        and set(conversion_seeds).isdisjoint(heldout),
        "frozen training seed domains overlap or differ from their seals",
    )
    grouped_members: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for member in training_members:
        grouped_members.setdefault(
            (str(member["trace_mode"]), str(member["cost_class_key"])), []
        ).append(member)
    require(
        grouped_members
        and all(
            {int(member["member"]) for member in members} == {0, 1}
            and len({
                str(member["gate_semantic_digest"])
                for member in members
            }) == 2
            for members in grouped_members.values()
        ),
        "each frozen cost class must have two distinct exact contexts",
    )

    portfolios = manifest.get("portfolio_inventory")
    require(
        isinstance(portfolios, list)
        and len(portfolios) == 40
        and manifest.get("portfolio_inventory_sha256")
        == canonical_sha256(portfolios)
        and len({
            (
                entry["family"],
                entry["effective_seed"],
                entry["trace_mode"],
            )
            for entry in portfolios
        }) == 40,
        "portfolio inventory is incomplete, duplicated, or unsealed",
    )
    verify_artifact_inventory(manifest)
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    require(
        manifest.get("git_sha") == git_sha,
        "preparation manifest git commit differs from the current checkout",
    )
    execution_identity = manifest.get("execution_identity")
    require(
        isinstance(execution_identity, dict)
        and manifest.get("execution_identity_sha256")
        == canonical_sha256(execution_identity)
        and execution_identity
        == {
            "git_sha": git_sha,
            "config_sha256": sha256(config_path),
            "platform_sha256": sha256(platform_path),
            "preparation_script_sha256": sha256(
                Path(__file__).resolve()
            ),
            "calibrate_auto_sha256": sha256(
                REPOSITORY_ROOT / "scripts/calibrate_auto.py"
            ),
            "portfolio_builder_sha256": sha256(
                REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"
            ),
            "runner_sha256": sha256(Path(str(manifest["runner"]))),
            "gate_bench_sha256": sha256(
                Path(str(manifest["gate_bench"]))
            ),
            "conversion_bench_sha256": sha256(
                Path(str(manifest["conversion_bench"]))
            ),
            "clock_preflight_sha256": sha256(
                initial_preflight_path
            ),
        },
        "preparation execution identity seal differs",
    )
    return manifest


def campaign_cells(
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    auto = next(
        variant for variant in config["variants"] if variant["id"] == "auto"
    )
    cells: list[dict[str, Any]] = []
    for family in config["families"]:
        for instance_seed in config["instance_seeds"]:
            seed = campaign.effective_seed(
                instance_seed=int(instance_seed),
                layout_seed=int(config["layout_seeds"][0]),
                family_id=str(family["id"]),
            )
            for trace_mode in TRACE_MODES:
                role = (
                    campaign.SUPPORT_TRACE_REPLAY_ROLE
                    if trace_mode == "trace-on"
                    else campaign.TIMED_ROLE
                )
                path = campaign.calibration_path_for(
                    auto, family, seed, role=role
                )
                require(path is not None, "auto calibration path is missing")
                cells.append({
                    "family": family,
                    "instance_seed": int(instance_seed),
                    "effective_seed": seed,
                    "trace_mode": trace_mode,
                    "portfolio_path": path,
                })
    return cells


def dry_run_summary(
    config: Mapping[str, Any],
    cells: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    training_seeds = config["auto_policy_campaign"][
        "calibration_training_seeds"
    ]
    geometries = sorted({
        (int(cell["family"]["qubits"]), int(cell["family"]["block_bits"]))
        for cell in cells
    })
    class_counts: dict[str, int] = {}
    representative_curves = 0
    gate_samples = 0
    density_points: dict[str, int] = {}
    for qubits, block_bits in geometries:
        classes = frozen_cost_classes(qubits, block_bits)
        densities = density_grid(qubits, block_bits)
        label = f"q{qubits}-b{block_bits}"
        class_counts[label] = len(classes)
        density_points[label] = len(densities)
        reps = len(classes) * len(training_seeds) * len(TRACE_MODES)
        representative_curves += reps
        gate_samples += (
            reps
            * len(densities)
            * 2
            * MIRRORED_CASES
            * PRODUCTION_SAMPLES
        )
    conversion_cases = (
        len(geometries) * len(TRACE_MODES) * len(training_seeds)
    )
    by_mode = {
        mode: sum(cell["trace_mode"] == mode for cell in cells)
        for mode in TRACE_MODES
    }
    return {
        "plan_records": len(cells),
        "plan_schema_probe_records": len(config["families"]),
        "binary_git_probe_commands": 2,
        "portfolios": len(cells),
        "plans_by_trace_mode": by_mode,
        "portfolios_by_trace_mode": by_mode,
        "unique_q_b_domains": [
            {"qubits": qubits, "block_bits": block_bits}
            for qubits, block_bits in geometries
        ],
        "unique_cost_classes_by_domain": class_counts,
        "unique_cost_classes": sum(class_counts.values()),
        "conservative_policy_curves":
            sum(class_counts.values()) * len(TRACE_MODES),
        "representative_curves": representative_curves,
        "density_points_by_domain": density_points,
        "gate_samples": gate_samples,
        "gate_sample_formula":
            "representatives*density_points*2_backends*"
            "2_mirrored_orders*100",
        "warmups_per_case": PRODUCTION_WARMUPS,
        "samples_per_case": PRODUCTION_SAMPLES,
        "conversion_cases": conversion_cases,
        "conversion_samples": conversion_cases * PRODUCTION_SAMPLES,
        "estimated_calibration_wall_clock": "6-18 hours on Jetson Thor",
        "estimated_raw_disk": "3-7 GiB before portfolio publication",
        "estimate_basis":
            "529600 paired gate timing rows plus finalize/order evidence "
            "for the sealed q18 b0/b10 training pool",
        "expected_output_paths": sorted(
            str(cell["portfolio_path"]) for cell in cells
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/experiments/jetson-auto-policy-confirmation.json"
        ),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build/jetson-sm110")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--clock-preflight", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty-worktree", action="store_true")
    parser.add_argument("--verify-manifest", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.verify_manifest is not None:
        manifest = verify_manifest(args.verify_manifest.resolve())
        print(json.dumps({
            "status": "PASS",
            "mode": "verify",
            "artifacts": len(manifest["artifact_inventory"]),
        }, sort_keys=True))
        return 0
    require(args.output_dir is not None, "--output-dir is required")
    output_dir = args.output_dir.resolve()
    require(not output_dir.exists(), "refusing to overwrite output directory")
    config_path = args.config.resolve()
    config = campaign.load_config(config_path)
    require(
        config.get("auto_policy_campaign", {}).get(
            "calibration_training_suite"
        )
        == TRAINING_SUITE,
        "configuration does not select the frozen training suite",
    )
    require(
        config["auto_policy_campaign"].get("calibration_sampling_protocol")
        == {
            "warmups_per_case": PRODUCTION_WARMUPS,
            "samples_per_case": PRODUCTION_SAMPLES,
            "backend_order": "mirrored",
            "density_order": "seeded-permutation",
        },
        "configuration does not select the preregistered calibration "
        "sampling protocol",
    )
    cells = campaign_cells(config)
    summary = dry_run_summary(config, cells)
    build_dir = args.build_dir.resolve()
    runner = build_dir / "sparseq-run"
    gate_bench = build_dir / "cuda_gate_bench"
    conversion_bench = build_dir / "cuda_custatevec_conversion_bench"
    platform = campaign.platform_path(config)
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = str(
        config["power_profile_label"]
    )
    operator_lock_asserted = (
        os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    )

    if args.dry_run:
        output_dir.mkdir(parents=True)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "record_type": "jetson_auto_policy_calibration_preparation",
            "status": "dry_run",
            "qualification": "exploratory_only",
            "claim_eligible": False,
            "config": str(config_path),
            "config_sha256": sha256(config_path),
            "preparation_script_sha256": sha256(Path(__file__).resolve()),
            "training_suite": TRAINING_SUITE,
            "dry_run_counts": summary,
            "artifact_inventory": [],
            "artifact_inventory_sha256": canonical_sha256([]),
        }
        write_new_json(output_dir / "manifest.json", manifest)
        print(json.dumps({
            "status": "PASS",
            "mode": "dry_run",
            **summary,
            "output_dir": str(output_dir),
        }, sort_keys=True))
        return 0

    require(
        args.clock_preflight is not None,
        "--clock-preflight is required for production calibration",
    )
    require(
        operator_lock_asserted,
        "production calibration requires SPARSEQ_CLOCKS_VERIFIED=1; "
        "read-only evidence cannot substitute for the operator lock assertion",
    )
    for binary in (runner, gate_bench, conversion_bench):
        require(
            binary.is_file() and os.access(binary, os.X_OK),
            f"required binary is not executable: {binary}",
        )
    git_status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    require(
        not args.allow_dirty_worktree,
        "--allow-dirty-worktree is dry-run-only and cannot produce "
        "claim-eligible calibration",
    )
    require(
        not git_status,
        "production calibration refuses a dirty git worktree",
    )
    git_sha_at_start = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    output_dir.mkdir(parents=True)
    supplied_preflight_path = args.clock_preflight.resolve()
    require(
        supplied_preflight_path.is_file(),
        "operator-supplied clock preflight is missing",
    )
    preflight_path = (
        output_dir / "qualification/initial-clock-preflight.json"
    )
    publish_new(supplied_preflight_path, preflight_path)
    execution_identity_at_start = {
        "git_sha": git_sha_at_start,
        "config_sha256": sha256(config_path),
        "platform_sha256": sha256(platform),
        "preparation_script_sha256": sha256(Path(__file__).resolve()),
        "calibrate_auto_sha256": sha256(
            REPOSITORY_ROOT / "scripts/calibrate_auto.py"
        ),
        "portfolio_builder_sha256": sha256(
            REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"
        ),
        "runner_sha256": sha256(runner),
        "gate_bench_sha256": sha256(gate_bench),
        "conversion_bench_sha256": sha256(conversion_bench),
        "clock_preflight_sha256": sha256(preflight_path),
    }
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    profile = json.loads(platform.read_text(encoding="utf-8"))
    initial_preflight_records, preflight_mode = (
        campaign.validate_clock_preflight_envelope(
        preflight,
        profile,
        first_sample_monotonic_ns=time.monotonic_ns(),
        )
    )
    telemetry_raw = output_dir / "qualification/tegrastats.log"
    telemetry_parsed = output_dir / "qualification/telemetry.jsonl"
    telemetry = campaign.TegrastatsCapture.start(
        raw_path=telemetry_raw,
        parsed_path=telemetry_parsed,
        interval_ms=int(config["thermal"]["tegrastats_interval_ms"]),
        thermal_epoch=0,
    )
    atexit.register(telemetry.stop)
    time.sleep(
        int(config["thermal"]["pre_task_settle_samples"])
        * int(config["thermal"]["tegrastats_interval_ms"])
        / 1_000.0
    )
    measurement_intervals: list[dict[str, Any]] = []
    periodic_attestations: list[dict[str, Any]] = []
    last_attestation_monotonic = time.monotonic()

    def refresh_attestation(*, force: bool = False) -> None:
        nonlocal last_attestation_monotonic
        now = time.monotonic()
        if not force and now - last_attestation_monotonic < 540.0:
            return
        payload = readonly_preflight.capture_payload(platform)
        require(
            payload.get("status") == "PASS"
            and payload.get("validation_reasons") == [],
            "periodic read-only calibration attestation failed",
        )
        records, _ = campaign.validate_clock_preflight_envelope(
            payload,
            profile,
            first_sample_monotonic_ns=time.monotonic_ns(),
        )
        path = (
            output_dir
            / "qualification"
            / f"periodic-preflight-{len(periodic_attestations):04d}.json"
        )
        write_new_json(path, payload)
        periodic_attestations.append({
            "path": str(path),
            "sha256": sha256(path),
            "mode": "external_readonly_contract_v1",
            "source": "periodic_in_process",
            "capture_completed_monotonic_ns": max(
                int(record["completed_at_monotonic_ns"])
                for record in records
            ),
            "validated_at_monotonic_ns": time.monotonic_ns(),
        })
        last_attestation_monotonic = now

    # Start the periodic series with a fresh in-process snapshot.  The
    # operator-supplied preflight may be up to its sealed freshness bound old;
    # it cannot be used to reset the <=600 s periodic-attestation clock.
    refresh_attestation(force=True)

    def measured_command(
        command: Sequence[str],
        *,
        task_id: str,
        stdout_path: Path | None = None,
    ) -> str | None:
        started_utc = campaign.utc_now()
        started_ns = time.monotonic_ns()
        output_stream = None
        if stdout_path is not None:
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(
                stdout_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o644,
            )
            output_stream = os.fdopen(descriptor, "w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                list(command),
                cwd=REPOSITORY_ROOT,
                env=environment,
                text=True,
                stdout=(
                    output_stream
                    if output_stream is not None
                    else subprocess.PIPE
                ),
                stderr=subprocess.PIPE,
            )
            while True:
                try:
                    stdout, stderr = process.communicate(timeout=30.0)
                    break
                except subprocess.TimeoutExpired:
                    refresh_attestation()
            if process.returncode != 0:
                raise RuntimeError(
                    f"command failed ({process.returncode}): "
                    f"{' '.join(command)}\n{(stderr or '')[-4096:]}"
                )
            if output_stream is not None:
                output_stream.flush()
                os.fsync(output_stream.fileno())
                stdout = None
        except BaseException:
            if output_stream is not None:
                output_stream.close()
                stdout_path.unlink(missing_ok=True)
            raise
        finally:
            if output_stream is not None and not output_stream.closed:
                output_stream.close()
        completed_ns = time.monotonic_ns()
        measurement_intervals.append({
            "task_id": task_id,
            "thermal_epoch": 0,
            "started_at_utc": started_utc,
            "completed_at_utc": campaign.utc_now(),
            "started_at_monotonic_ns": started_ns,
            "completed_at_monotonic_ns": completed_ns,
        })
        refresh_attestation()
        return stdout

    commands: list[dict[str, Any]] = []
    plan_records: dict[tuple[str, int, str], dict[str, Any]] = {}
    frozen_keys_by_geometry: dict[tuple[int, int], set[str]] = {}
    for qubits, block_bits in {
        (
            int(cell["family"]["qubits"]),
            int(cell["family"]["block_bits"]),
        )
        for cell in cells
    }:
        frozen_keys_by_geometry[(qubits, block_bits)] = {
            spec.key for spec in frozen_cost_classes(qubits, block_bits)
        }

    training_seeds = [
        int(seed)
        for seed in config["auto_policy_campaign"][
            "calibration_training_seeds"
        ]
    ]
    heldout_seeds = {
        int(cell["instance_seed"]) for cell in cells
    } | {
        int(cell["effective_seed"]) for cell in cells
    }
    plan_probe_inventory: list[dict[str, Any]] = []
    for family_index, family in enumerate(config["families"]):
        probe_seed = 900_000_001 + family_index * 10_000
        require(
            probe_seed not in heldout_seeds,
            "plan-schema probe seed overlaps held-out seeds",
        )
        probe_path = (
            output_dir
            / "qualification"
            / "plan-schema-probes"
            / f"{family['id']}.jsonl"
        )
        command = plan_command(
            runner,
            platform,
            config,
            family,
            probe_seed,
            "trace-off",
            probe_path,
        )
        commands.append({
            "stage": "plan_schema_probe",
            "command": command,
        })
        measured_command(
            command,
            task_id=f"plan-schema-probe:{family['id']}",
        )
        probe_record = load_one_jsonl(probe_path)
        validate_plan_record(
            probe_record,
            family=family,
            seed=probe_seed,
            trace_mode="trace-off",
            expected_git_sha=git_sha_at_start,
        )
        plan_probe_inventory.append({
            "family": str(family["id"]),
            "builtin": str(family["builtin"]),
            "seed": probe_seed,
            "path": str(probe_path),
            "sha256": sha256(probe_path),
            "circuit_semantic_digest":
                probe_record["execution_circuit_semantic_digest"],
        })
    realized_training_seeds: set[int] = set()
    seed_owner: dict[int, str] = {}
    for qubits, block_bits in sorted(frozen_keys_by_geometry):
        for trace_mode in TRACE_MODES:
            for base_member in frozen_training_members(
                qubits, block_bits, training_seeds
            ):
                member = trace_specific_member(base_member, trace_mode)
                owner = (
                    f"q{qubits}-b{block_bits}:{trace_mode}:"
                    f"{member.spec.key}:member-{member.member}"
                )
                for seed in realized_member_seeds(member):
                    require(
                        seed not in seed_owner,
                        "frozen benchmark realized seed overlap between "
                        f"{seed_owner.get(seed)} and {owner}",
                    )
                    seed_owner[seed] = owner
                    realized_training_seeds.add(seed)
    require(
        realized_training_seeds.isdisjoint(heldout_seeds),
        "training seeds overlap held-out instance/effective seeds",
    )
    conversion_seeds = {
        conversion_training_seed(
            qubits, block_bits, trace_mode, member_index
        )
        for qubits, block_bits in frozen_keys_by_geometry
        for trace_mode in TRACE_MODES
        for member_index in range(len(training_seeds))
    }
    require(
        conversion_seeds.isdisjoint(heldout_seeds)
        and conversion_seeds.isdisjoint(realized_training_seeds)
        and len(conversion_seeds)
        == (
            len(frozen_keys_by_geometry)
            * len(TRACE_MODES)
            * len(training_seeds)
        ),
        "conversion and gate/held-out seed domains overlap",
    )
    gate_probe_seed = 990_000_001
    conversion_probe_seed = 990_100_001
    require(
        {gate_probe_seed, conversion_probe_seed}.isdisjoint(
            heldout_seeds | realized_training_seeds | conversion_seeds
        ),
        "binary identity probe seeds overlap a sealed seed domain",
    )
    probe_qubits, probe_block_bits = sorted(
        frozen_keys_by_geometry
    )[0]
    base_gate_probe = frozen_training_members(
        probe_qubits,
        probe_block_bits,
        training_seeds,
    )[0]
    gate_probe_member = TrainingMember(
        spec=base_gate_probe.spec,
        member=base_gate_probe.member,
        seed=gate_probe_seed,
        targets=base_gate_probe.targets,
        controls=base_gate_probe.controls,
    )
    gate_probe_path = (
        output_dir / "qualification/binary-git-probes/gate.jsonl"
    )
    gate_probe_command = gate_command(
        gate_bench,
        gate_probe_member,
        "trace-off",
        warmups=1,
        samples=1,
        densities=(1.0,),
    )
    commands.append({
        "stage": "binary_git_probe",
        "command": gate_probe_command,
    })
    measured_command(
        gate_probe_command,
        task_id="binary-git-probe:cuda-gate",
        stdout_path=gate_probe_path,
    )
    gate_probe_rows = campaign.load_jsonl(gate_probe_path)
    require(gate_probe_rows, "gate binary identity probe emitted no records")
    for row_index, row in enumerate(gate_probe_rows):
        validate_record_git_sha(
            row,
            git_sha_at_start,
            context=f"gate binary identity probe record {row_index}",
        )

    conversion_probe_command = conversion_command(
        conversion_bench,
        probe_qubits,
        probe_block_bits,
        "trace-off",
        conversion_probe_seed,
        warmups=1,
        samples=1,
    )
    commands.append({
        "stage": "binary_git_probe",
        "command": conversion_probe_command,
    })
    conversion_probe_stdout = measured_command(
        conversion_probe_command,
        task_id="binary-git-probe:conversion",
    )
    require(
        isinstance(conversion_probe_stdout, str),
        "conversion binary identity probe stdout is unavailable",
    )
    conversion_probe_path = (
        output_dir / "qualification/binary-git-probes/conversion.jsonl"
    )
    write_new_text(conversion_probe_path, conversion_probe_stdout)
    conversion_probe_rows = campaign.load_jsonl(conversion_probe_path)
    require(
        conversion_probe_rows,
        "conversion binary identity probe emitted no records",
    )
    for row_index, row in enumerate(conversion_probe_rows):
        validate_record_git_sha(
            row,
            git_sha_at_start,
            context=(
                f"conversion binary identity probe record {row_index}"
            ),
        )
    binary_git_probe_inventory = [
        artifact_entry(gate_probe_path, "binary-git-probe"),
        artifact_entry(conversion_probe_path, "binary-git-probe"),
    ]
    class_curves: dict[tuple[int, int, str, str], Path] = {}
    training_inventory: list[dict[str, Any]] = []
    geometries = sorted(frozen_keys_by_geometry)
    for qubits, block_bits in geometries:
        base_members = frozen_training_members(
            qubits, block_bits, training_seeds
        )
        for trace_mode in TRACE_MODES:
            curves_by_class: dict[str, list[dict[str, Any]]] = {}
            for base_member in base_members:
                member = trace_specific_member(base_member, trace_mode)
                label = canonical_sha256({
                    "key": member.spec.key,
                    "member": member.member,
                })[:16]
                member_dir = (
                    output_dir
                    / "training"
                    / f"q{qubits}-b{block_bits}"
                    / trace_mode
                    / label
                )
                raw_path = member_dir / "gate.jsonl"
                curve_path = member_dir / "curve.json"
                command = gate_command(gate_bench, member, trace_mode)
                commands.append({"stage": "gate_microbench", "command": command})
                measured_command(
                    command,
                    task_id=(
                        f"gate:q{qubits}-b{block_bits}:{trace_mode}:"
                        f"{label}"
                    ),
                    stdout_path=raw_path,
                )
                validate_member_raw(
                    raw_path,
                    member,
                    expected_git_sha=git_sha_at_start,
                )
                calibrate_command = [
                    sys.executable,
                    str(REPOSITORY_ROOT / "scripts/calibrate_auto.py"),
                    str(raw_path),
                    "--output",
                    str(curve_path),
                    "--source-root",
                    str(output_dir),
                    "--sparse-backend",
                    SPARSE_BACKEND,
                    "--dense-backend",
                    DENSE_BACKEND,
                    "--require-balanced-order",
                ]
                commands.append({
                    "stage": "aggregate_exact_curve",
                    "command": calibrate_command,
                })
                run_checked(calibrate_command, environment=environment)
                curve = json.loads(curve_path.read_text(encoding="utf-8"))
                curves_by_class.setdefault(member.spec.key, []).append(curve)
                training_inventory.append({
                    "cost_class_key": member.spec.key,
                    "trace_mode": trace_mode,
                    "member": member.member,
                    "base_seed": member.seed,
                    "realized_mirrored_seeds": sorted(
                        realized_member_seeds(member)
                    ),
                    "targets": list(member.targets),
                    "controls": list(member.controls),
                    "gate_semantic_digest":
                        curve["domain"]["gate_semantic_digest"],
                    "raw_path": str(raw_path),
                    "raw_sha256": sha256(raw_path),
                    "curve_path": str(curve_path),
                    "curve_sha256": sha256(curve_path),
                })
            for cost_class, curves in sorted(curves_by_class.items()):
                conservative = conservative_class_curve(curves)
                curve_path = (
                    output_dir
                    / "curves"
                    / f"q{qubits}-b{block_bits}"
                    / trace_mode
                    / (hashlib.sha256(cost_class.encode()).hexdigest()[:16]
                       + ".json")
                )
                write_new_json(curve_path, conservative)
                class_curves[
                    (qubits, block_bits, trace_mode, cost_class)
                ] = curve_path

    conversions: dict[tuple[int, int, str], Path] = {}
    for qubits, block_bits in geometries:
        for trace_mode in TRACE_MODES:
            conversion_path = (
                output_dir
                / "conversion"
                / f"q{qubits}-b{block_bits}"
                / trace_mode
                / "conversion.jsonl"
            )
            chunks: list[str] = []
            for member_index, _ in enumerate(training_seeds):
                seed = conversion_training_seed(
                    qubits, block_bits, trace_mode, member_index
                )
                command = conversion_command(
                    conversion_bench,
                    qubits,
                    block_bits,
                    trace_mode,
                    seed,
                )
                commands.append({
                    "stage": "conversion_microbench",
                    "command": command,
                })
                stdout = measured_command(
                    command,
                    task_id=(
                        f"conversion:q{qubits}-b{block_bits}:"
                        f"{trace_mode}:member-{member_index}"
                    ),
                )
                require(
                    isinstance(stdout, str),
                    "conversion benchmark stdout is unavailable",
                )
                conversion_rows = [
                    json.loads(line)
                    for line in stdout.splitlines()
                    if line
                ]
                require(
                    bool(conversion_rows),
                    "conversion benchmark emitted no records",
                )
                for row_index, row in enumerate(conversion_rows):
                    require(
                        isinstance(row, dict),
                        "conversion benchmark record is invalid",
                    )
                    validate_record_git_sha(
                        row,
                        git_sha_at_start,
                        context=(
                            "conversion benchmark record "
                            f"{row_index}"
                        ),
                    )
                chunks.append(stdout)
            write_new_text(conversion_path, "".join(chunks))
            conversions[(qubits, block_bits, trace_mode)] = conversion_path

    refresh_attestation(force=True)
    require(
        len(periodic_attestations) >= 2,
        "calibration requires start and final in-process attestations",
    )
    periodic_attestation_intervals_seconds = [
        (
            int(current["capture_completed_monotonic_ns"])
            - int(previous["capture_completed_monotonic_ns"])
        )
        / 1_000_000_000.0
        for previous, current in zip(
            periodic_attestations, periodic_attestations[1:]
        )
    ]
    require(
        all(
            0.0 < interval <= 600.0
            for interval in periodic_attestation_intervals_seconds
        ),
        "periodic calibration attestation interval exceeded 600 seconds",
    )
    maximum_observed_attestation_interval_seconds = max(
        periodic_attestation_intervals_seconds,
        default=0.0,
    )
    time.sleep(
        int(config["thermal"]["post_task_settle_samples"])
        * int(config["thermal"]["tegrastats_interval_ms"])
        / 1_000.0
    )
    telemetry.stop()
    atexit.unregister(telemetry.stop)
    telemetry_samples = campaign.load_jsonl(telemetry_parsed)
    telemetry_joins = campaign.join_tasks_to_samples(
        measurement_intervals,
        telemetry_samples,
        sampling_interval_ms=int(
            config["thermal"]["tegrastats_interval_ms"]
        ),
    )
    joins_path = output_dir / "qualification/task-telemetry-join.jsonl"
    campaign.write_jsonl(joins_path, telemetry_joins)
    calibration_qualification = campaign.evaluate_claim_qualification(
        profile,
        operator_lock_asserted=operator_lock_asserted,
        samples=telemetry_samples,
        task_joins=telemetry_joins,
        clock_preflight_records=initial_preflight_records,
    )
    require(
        calibration_qualification.get("qualification") == "claim_eligible",
        "calibration telemetry/clock qualification failed: "
        f"{calibration_qualification.get('reasons')}",
    )
    qualification_path = output_dir / "qualification/qualification.json"
    write_new_json(qualification_path, calibration_qualification)

    # Freeze every training curve and conversion scalar before reading a
    # held-out schedule. Plans may select an already-frozen coarse class but
    # can never cause a new class or measurement to be added.
    for cell in cells:
        family = cell["family"]
        plan_path = (
            output_dir
            / "plans"
            / str(family["id"])
            / str(cell["effective_seed"])
            / str(cell["trace_mode"])
            / "plan.jsonl"
        )
        command = plan_command(
            runner,
            platform,
            config,
            family,
            int(cell["effective_seed"]),
            str(cell["trace_mode"]),
            plan_path,
        )
        commands.append({"stage": "plan", "command": command})
        run_checked(command, environment=environment)
        record = load_one_jsonl(plan_path)
        validate_plan_record(
            record,
            family=family,
            seed=int(cell["effective_seed"]),
            trace_mode=str(cell["trace_mode"]),
            expected_git_sha=git_sha_at_start,
        )
        geometry = (int(family["qubits"]), int(family["block_bits"]))
        missing = plan_cost_classes(record).difference(
            frozen_keys_by_geometry[geometry]
        )
        require(
            not missing,
            "held-out plan needs classes absent from the frozen pool: "
            + ", ".join(sorted(missing)),
        )
        plan_records[
            (
                str(family["id"]),
                int(cell["effective_seed"]),
                str(cell["trace_mode"]),
            )
        ] = record

    artifacts: list[dict[str, Any]] = []
    portfolio_inventory: list[dict[str, Any]] = []
    pending_publications: list[tuple[Path, Path]] = []
    for cell in cells:
        family = cell["family"]
        qubits = int(family["qubits"])
        block_bits = int(family["block_bits"])
        trace_mode = str(cell["trace_mode"])
        key = (
            str(family["id"]),
            int(cell["effective_seed"]),
            trace_mode,
        )
        plan_path = (
            output_dir
            / "plans"
            / key[0]
            / str(key[1])
            / trace_mode
            / "plan.jsonl"
        )
        required_classes = plan_cost_classes(plan_records[key])
        curve_paths = [
            class_curves[(qubits, block_bits, trace_mode, cost_class)]
            for cost_class in sorted(required_classes)
        ]
        for curve_path in curve_paths:
            curve = json.loads(curve_path.read_text(encoding="utf-8"))
            validate_density_coverage(curve, qubits, block_bits)
        raw_portfolio = (
            output_dir
            / "portfolios"
            / key[0]
            / str(key[1])
            / trace_mode
            / "portfolio.json"
        )
        command = [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"),
        ]
        for curve_path in curve_paths:
            command += ["--curve", str(curve_path)]
        command += [
            "--conversion-jsonl",
            str(conversions[(qubits, block_bits, trace_mode)]),
            "--conversion-aggregation",
            "conservative_max_case_p99_ns",
            "--require-balanced-calibration",
            "--schedule-evidence",
            str(plan_path),
            "--platform-profile",
            str(platform),
            "--source-root",
            str(output_dir),
            "--output",
            str(raw_portfolio),
        ]
        commands.append({"stage": "build_portfolio", "command": command})
        run_checked(command, environment=environment)
        sealed = json.loads(raw_portfolio.read_text(encoding="utf-8"))
        require(
            sealed.get("schema_version") == 2
            and sealed.get("planned_gate_cost_class_keys")
            == plan_records[key]["planned_gate_cost_class_keys"],
            "portfolio did not seal the exact planned horizon",
        )
        destination = Path(str(cell["portfolio_path"]))
        require(
            not destination.exists(),
            f"refusing to overwrite {destination}",
        )
        pending_publications.append((raw_portfolio, destination))
        raw_entry = artifact_entry(
            raw_portfolio, "schema-v2-portfolio"
        )
        entry = {
            **raw_entry,
            "path": str(destination.resolve()),
        }
        artifacts.append(entry)
        portfolio_inventory.append({
            "family": key[0],
            "effective_seed": key[1],
            "trace_mode": trace_mode,
            **entry,
        })

    commands_path = output_dir / "commands.json"
    write_new_json(commands_path, commands)
    artifacts.extend(
        artifact_entry(path, "preparation-evidence")
        for path in sorted(output_dir.rglob("*"))
        if path.is_file() and path.resolve() != preflight_path.resolve()
    )
    artifacts.append(
        artifact_entry(preflight_path, "readonly-clock-preflight")
    )
    artifacts.sort(key=lambda entry: str(entry["path"]))
    require(
        len({entry["path"] for entry in artifacts}) == len(artifacts),
        "artifact inventory contains duplicate paths",
    )
    git_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    execution_identity_at_end = {
        "git_sha": git_sha,
        "config_sha256": sha256(config_path),
        "platform_sha256": sha256(platform),
        "preparation_script_sha256": sha256(Path(__file__).resolve()),
        "calibrate_auto_sha256": sha256(
            REPOSITORY_ROOT / "scripts/calibrate_auto.py"
        ),
        "portfolio_builder_sha256": sha256(
            REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"
        ),
        "runner_sha256": sha256(runner),
        "gate_bench_sha256": sha256(gate_bench),
        "conversion_bench_sha256": sha256(conversion_bench),
        "clock_preflight_sha256": sha256(preflight_path),
    }
    final_git_status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPOSITORY_ROOT,
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    require(
        execution_identity_at_end == execution_identity_at_start
        and not final_git_status,
        "source, binaries, config, platform, or git worktree changed during "
        "calibration preparation",
    )
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "record_type": "jetson_auto_policy_calibration_preparation",
        "status": "PASS",
        "qualification": "claim_eligible",
        "claim_eligible": True,
        "created_at": campaign.utc_now(),
        "training_suite": TRAINING_SUITE,
        "leakage_boundary":
            "heldout_plan_order_only_no_state_support_timing_consumed",
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "platform": str(platform),
        "platform_sha256": sha256(platform),
        "preparation_script": str(Path(__file__).resolve()),
        "preparation_script_sha256": sha256(Path(__file__).resolve()),
        "calibrate_auto": str(
            REPOSITORY_ROOT / "scripts/calibrate_auto.py"
        ),
        "calibrate_auto_sha256": sha256(
            REPOSITORY_ROOT / "scripts/calibrate_auto.py"
        ),
        "portfolio_builder": str(
            REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"
        ),
        "portfolio_builder_sha256": sha256(
            REPOSITORY_ROOT / "scripts/build_auto_portfolio.py"
        ),
        "runner": str(runner),
        "runner_sha256": sha256(runner),
        "gate_bench": str(gate_bench),
        "gate_bench_sha256": sha256(gate_bench),
        "conversion_bench": str(conversion_bench),
        "conversion_bench_sha256": sha256(conversion_bench),
        "clock_preflight": str(preflight_path),
        "clock_preflight_sha256": sha256(preflight_path),
        "clock_preflight_capture_mode": preflight_mode,
        "periodic_clock_attestations": periodic_attestations,
        "periodic_clock_attestations_sha256":
            canonical_sha256(periodic_attestations),
        "maximum_attestation_interval_seconds": 600,
        "periodic_attestation_intervals_seconds":
            periodic_attestation_intervals_seconds,
        "periodic_attestation_intervals_seconds_sha256":
            canonical_sha256(periodic_attestation_intervals_seconds),
        "maximum_observed_attestation_interval_seconds":
            maximum_observed_attestation_interval_seconds,
        "calibration_telemetry_raw": str(telemetry_raw),
        "calibration_telemetry_raw_sha256": sha256(telemetry_raw),
        "calibration_telemetry_parsed": str(telemetry_parsed),
        "calibration_telemetry_parsed_sha256": sha256(telemetry_parsed),
        "calibration_task_telemetry_join": str(joins_path),
        "calibration_task_telemetry_join_sha256": sha256(joins_path),
        "calibration_qualification": calibration_qualification,
        "calibration_qualification_path": str(qualification_path),
        "calibration_qualification_sha256": sha256(qualification_path),
        "git_sha": git_sha,
        "execution_identity": execution_identity_at_start,
        "execution_identity_sha256":
            canonical_sha256(execution_identity_at_start),
        "clean_worktree": True,
        "dirty_worktree_override": False,
        "dirty_worktree_status_sha256": canonical_sha256(git_status),
        "operator_lock_asserted": operator_lock_asserted,
        "power_profile": environment["SPARSEQ_POWER_PROFILE"],
        "calibration_sampling_protocol":
            config["auto_policy_campaign"]["calibration_sampling_protocol"],
        "dry_run_counts": summary,
        "plan_schema_probes": plan_probe_inventory,
        "plan_schema_probes_sha256":
            canonical_sha256(plan_probe_inventory),
        "binary_git_probes": binary_git_probe_inventory,
        "binary_git_probes_sha256":
            canonical_sha256(binary_git_probe_inventory),
        "training_pool_frozen_before_heldout_plans": True,
        "heldout_plan_consumption":
            "schedule_order_and_cost_class_keys_only",
        "training_members": training_inventory,
        "training_members_sha256": canonical_sha256(training_inventory),
        "realized_gate_training_seeds": sorted(realized_training_seeds),
        "realized_gate_training_seeds_sha256":
            canonical_sha256(sorted(realized_training_seeds)),
        "conversion_training_seeds": sorted(conversion_seeds),
        "conversion_training_seeds_sha256":
            canonical_sha256(sorted(conversion_seeds)),
        "portfolio_inventory": portfolio_inventory,
        "portfolio_inventory_sha256": canonical_sha256(portfolio_inventory),
        "artifact_inventory": artifacts,
        "artifact_inventory_sha256": canonical_sha256(artifacts),
        "commands": str(commands_path),
        "commands_sha256": sha256(commands_path),
    }
    pending_manifest = output_dir / "manifest.pending.json"
    write_new_json(pending_manifest, manifest)
    published: list[Path] = []
    try:
        for source, destination in pending_publications:
            publish_new(source, destination)
            published.append(destination)
        for source, destination in pending_publications:
            require(
                sha256(source) == sha256(destination)
                and fnv1a64(source) == fnv1a64(destination),
                "published portfolio differs from its validated staging file",
            )
        os.replace(pending_manifest, output_dir / "manifest.json")
    except BaseException:
        for destination in published:
            destination.unlink(missing_ok=True)
        pending_manifest.unlink(missing_ok=True)
        raise
    print(json.dumps({
        "status": "PASS",
        "qualification": "claim_eligible",
        "portfolios": len(portfolio_inventory),
        "manifest": str(output_dir / "manifest.json"),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
