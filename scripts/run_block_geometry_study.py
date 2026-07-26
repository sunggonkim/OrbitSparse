#!/usr/bin/env python3
"""Run a sealed Jetson block-geometry and density campaign.

The performance execution, correctness replay, and support-instrumented replay
are deliberately separate invocations.  A resumable campaign never mutates its
schedule, never attempts privilege escalation, and never promotes a run whose
root clock preflight or timestamped telemetry is incomplete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from evidence_contract import validate_final_state_evidence  # noqa: E402
from jetson_telemetry import (  # noqa: E402
    TegrastatsCapture,
    capture_clock_preflight,
    evaluate_claim_qualification,
    join_tasks_to_samples,
    validate_clock_preflight,
)


TIMED_ROLE = "timed"
CORRECTNESS_ROLE = "correctness_replay"
SUPPORT_TRACE_ROLE = "support_trace_replay"
ROLES = frozenset({TIMED_ROLE, CORRECTNESS_ROLE, SUPPORT_TRACE_ROLE})
MANDATORY_BLOCK_BITS = (0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 18)
EXPECTED_VARIANTS = {
    "vendor_dense": ("dense_cuquantum", "identity"),
    "custom_dense": ("dense_cuda", "identity"),
    "sparse_identity": ("block_sparse_cuda", "identity"),
    "sparse_planned": ("block_sparse_cuda", "planned"),
}
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        for value in values:
            stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line:
            continue
        value = json.loads(line)
        require(
            isinstance(value, dict),
            f"{path}:{line_number}: JSONL value must be an object",
        )
        records.append(value)
    return records


def _integer(
    value: Any, label: str, *, minimum: int = 0, maximum: int | None = None
) -> int:
    require(
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= minimum
        and (maximum is None or value <= maximum),
        f"{label} is invalid",
    )
    return int(value)


def _number(value: Any, label: str, *, minimum: float = 0.0) -> float:
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= minimum,
        f"{label} is invalid",
    )
    return float(value)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict), "geometry config must be an object")
    require(config.get("schema_version") == 1, "unsupported geometry schema")
    require(
        config.get("experiment") == "jetson-block-geometry",
        "wrong geometry experiment",
    )
    require(config.get("precision") in {"fp32", "fp64"}, "invalid precision")
    require(
        config.get("numerical_contract") in {"strict", "accumulated-v1"},
        "invalid numerical contract",
    )
    block_bits = config.get("block_bits")
    require(
        isinstance(block_bits, list)
        and block_bits
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 0 <= value < 64
            for value in block_bits
        )
        and len(set(block_bits)) == len(block_bits),
        "block_bits must contain unique integers in [0, 63]",
    )
    require(
        all(value in block_bits for value in MANDATORY_BLOCK_BITS),
        "geometry config omits a mandatory block_bits point",
    )
    for key in ("instance_seeds", "thermal_blocks"):
        values = config.get(key)
        require(
            isinstance(values, list)
            and values
            and all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
                for value in values
            )
            and len(set(values)) == len(values),
            f"{key} must contain unique non-negative integers",
        )
    _integer(config.get("campaign_seed"), "campaign_seed")
    _integer(config.get("warmup_iterations"), "warmup_iterations")
    _integer(
        config.get("measured_repetitions"),
        "measured_repetitions",
        minimum=1,
    )
    production = config.get("production_counts")
    require(isinstance(production, dict), "production_counts is missing")
    _integer(
        production.get("warmup_iterations"),
        "production warmup_iterations",
        minimum=10,
    )
    _integer(
        production.get("measured_repetitions"),
        "production measured_repetitions",
        minimum=100,
    )
    thermal = config.get("thermal")
    require(isinstance(thermal, dict), "thermal config is missing")
    _integer(
        thermal.get("tegrastats_interval_ms"),
        "tegrastats_interval_ms",
        minimum=100,
        maximum=200,
    )
    for key in ("pre_block_settle_samples", "post_block_settle_samples"):
        _integer(thermal.get(key), key, minimum=1, maximum=20)
    trace = config.get("timer_external_trace_replay")
    require(isinstance(trace, dict), "trace replay policy is missing")
    for key in ("trace_orbit_activity", "trace_nonzero_amplitudes"):
        require(trace.get(key) is True, f"{key} must be explicitly true")

    families = config.get("families")
    require(isinstance(families, list) and families, "families is empty")
    family_ids: set[str] = set()
    for family in families:
        require(isinstance(family, dict), "family must be an object")
        family_id = family.get("id")
        require(
            isinstance(family_id, str)
            and family_id
            and family_id not in family_ids,
            "family identifiers must be unique non-empty strings",
        )
        family_ids.add(family_id)
        require(
            isinstance(family.get("builtin"), str) and family["builtin"],
            f"family {family_id} builtin is invalid",
        )
        qubits = _integer(
            family.get("qubits"), f"family {family_id} qubits", maximum=63
        )
        for key in ("depth", "active_qubits", "epochs"):
            _integer(family.get(key), f"family {family_id} {key}")
        allowed = family.get("block_bits")
        if allowed is not None:
            require(
                isinstance(allowed, list)
                and allowed
                and all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value in block_bits
                    and value <= qubits
                    for value in allowed
                )
                and len(set(allowed)) == len(allowed),
                f"family {family_id} block_bits is invalid",
            )
        require(
            valid_block_bits(config, family),
            f"family {family_id} has no valid block geometry",
        )

    variants = config.get("variants")
    require(isinstance(variants, list), "variants must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for variant in variants:
        require(isinstance(variant, dict), "variant must be an object")
        identifier = variant.get("id")
        require(
            isinstance(identifier, str)
            and identifier
            and identifier not in by_id,
            "variant identifiers must be unique non-empty strings",
        )
        by_id[identifier] = variant
        for key in (
            "certified_support",
            "deferred_monomial_epoch",
            "affine_phase_compiler",
            "block_phase_frame",
            "active_id_orbit_planner",
        ):
            require(
                type(variant.get(key)) is bool,
                f"variant {identifier} {key} must be bool",
            )
    require(set(by_id) == set(EXPECTED_VARIANTS), "baseline variants differ")
    for identifier, (backend, wire_layout) in EXPECTED_VARIANTS.items():
        require(
            by_id[identifier].get("backend") == backend
            and by_id[identifier].get("wire_layout") == wire_layout,
            f"variant {identifier} backend/layout contract differs",
        )
    return config


def valid_block_bits(
    config: dict[str, Any], family: dict[str, Any]
) -> list[int]:
    requested = family.get("block_bits", config["block_bits"])
    return [int(value) for value in requested if int(value) <= family["qubits"]]


def effective_seed(family_id: str, instance_seed: int) -> int:
    digest = hashlib.sha256(
        canonical_bytes(
            {
                "schema": "sparseq-geometry-circuit-seed-v1",
                "family": family_id,
                "instance_seed": instance_seed,
            }
        )
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def effective_counts(
    config: dict[str, Any], *, production: bool
) -> tuple[int, int]:
    source = config["production_counts"] if production else config
    return (
        int(source["warmup_iterations"]),
        int(source["measured_repetitions"]),
    )


def _short_digest(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()[:24]


def build_schedule(
    config: dict[str, Any], *, production: bool = False
) -> list[dict[str, Any]]:
    """Build the immutable order randomized within each thermal block.

    Each measured repetition has one four-variant pair at every valid
    ``(family, block_bits, instance)`` cell.  Warmups are randomized separately
    and always precede measured tasks in their thermal block.
    """

    warmups, measurements = effective_counts(config, production=production)
    blocks = [int(value) for value in config["thermal_blocks"]]
    schedule: list[dict[str, Any]] = []
    global_order = 0
    for block_index, thermal_block in enumerate(blocks):
        for phase, repetitions in (("warmup", warmups), ("measured", measurements)):
            tasks: list[dict[str, Any]] = []
            for repetition in range(repetitions):
                if blocks[repetition % len(blocks)] != thermal_block:
                    continue
                for instance_seed in config["instance_seeds"]:
                    for family in config["families"]:
                        family_id = str(family["id"])
                        semantic_context = {
                            "family": family_id,
                            "instance_seed": int(instance_seed),
                        }
                        for block_bits in valid_block_bits(config, family):
                            pair_context = {
                                **semantic_context,
                                "block_bits": block_bits,
                                "phase": phase,
                                "repetition": repetition,
                                "thermal_block": thermal_block,
                            }
                            pair_id = _short_digest(pair_context)
                            for variant in config["variants"]:
                                identity = {
                                    **pair_context,
                                    "variant": str(variant["id"]),
                                }
                                tasks.append(
                                    {
                                        **identity,
                                        "pair_id": pair_id,
                                        "semantic_cell_id": _short_digest(
                                            semantic_context
                                        ),
                                        "effective_seed": effective_seed(
                                            family_id, int(instance_seed)
                                        ),
                                        "task_id": _short_digest(identity),
                                    }
                                )
            phase_salt = 0xA17E if phase == "warmup" else 0x5EA1
            random.Random(
                int(config["campaign_seed"])
                ^ (thermal_block << 19)
                ^ (block_index << 11)
                ^ phase_salt
            ).shuffle(tasks)
            for block_order, task in enumerate(tasks):
                schedule.append(
                    {
                        **task,
                        "global_randomized_order": global_order,
                        "thermal_block_phase_randomized_order": block_order,
                    }
                )
                global_order += 1
    require(
        len({item["task_id"] for item in schedule}) == len(schedule),
        "schedule task identifiers collide",
    )
    return schedule


def platform_path(config: dict[str, Any]) -> Path:
    candidate = Path(str(config["platform_profile"]))
    return (
        candidate if candidate.is_absolute() else REPOSITORY_ROOT / candidate
    ).resolve()


def command_for(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    family: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
    output: Path,
) -> list[str]:
    require(role in ROLES, f"invalid invocation role {role}")
    traced = role == SUPPORT_TRACE_ROLE
    verified = role != TIMED_ROLE
    command = [
        str(runner),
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
        str(task["effective_seed"]),
        "--backend",
        str(variant["backend"]),
        "--precision",
        str(config["precision"]),
        "--block-bits",
        str(task["block_bits"]),
        "--wire-layout",
        str(variant["wire_layout"]),
        "--platform",
        str(platform),
        "--numerical-contract",
        str(config["numerical_contract"]),
        "--trace-orbit-activity"
        if traced
        else "--no-trace-orbit-activity",
        "--trace-nonzero-amplitudes"
        if traced
        else "--no-trace-nonzero-amplitudes",
    ]
    for key, enabled, disabled in (
        ("certified_support", "--certified-support", "--no-certified-support"),
        (
            "deferred_monomial_epoch",
            "--deferred-monomial-epoch",
            "--no-deferred-monomial-epoch",
        ),
        (
            "affine_phase_compiler",
            "--affine-phase-compiler",
            "--no-affine-phase-compiler",
        ),
        ("block_phase_frame", "--block-phase-frame", "--no-block-phase-frame"),
        (
            "active_id_orbit_planner",
            "--active-id-orbit-planner",
            "--no-active-id-orbit-planner",
        ),
    ):
        command.append(enabled if variant[key] else disabled)
    if verified:
        command.extend(
            [
                "--no-verify-each-gate",
                "--verify-final-state",
                "--verification-backend",
                "dense_cuda",
                "--final-state-evidence",
            ]
        )
    else:
        command.extend(
            [
                "--no-verify-each-gate",
                "--no-verify-final-state",
                "--no-final-state-evidence",
            ]
        )
    command.extend(["--output", str(output)])
    return command


def _validate_structural_zero(record: dict[str, Any], context: str) -> None:
    authority = record.get("structural_zero_authority")
    decisions = record.get("structural_zero_decisions")
    false_zeros = record.get("structural_false_zero_events")
    status = record.get("structural_false_zero_measurement")
    require(
        authority in {"exact_candidate_payload_witness", "not_applicable"},
        f"{context}: structural-zero authority is missing",
    )
    _integer(decisions, f"{context}: structural_zero_decisions")
    require(false_zeros == 0, f"{context}: structural false zero observed")
    if authority == "exact_candidate_payload_witness":
        require(
            status
            == (
                "backend_internal_prepublication_"
                "exact_candidate_payload_witness"
            ),
            f"{context}: exact structural-zero status differs",
        )
    else:
        require(
            decisions == 0
            and status == "not_applicable_no_structural_zero_deletion",
            f"{context}: non-sparse backend fabricated structural deletion",
        )
    traces = record.get("gate_traces")
    require(isinstance(traces, list), f"{context}: gate traces are missing")
    decision_sum = 0
    false_zero_sum = 0
    for index, trace in enumerate(traces):
        require(isinstance(trace, dict), f"{context}: trace {index} is invalid")
        decision_sum += _integer(
            trace.get("structural_zero_decisions"),
            f"{context}: trace {index} structural decisions",
        )
        false_zero_sum += _integer(
            trace.get("structural_false_zero_events"),
            f"{context}: trace {index} structural false zeros",
        )
    require(
        decision_sum == decisions and false_zero_sum == false_zeros == 0,
        f"{context}: gate structural-zero totals differ",
    )


def validate_execution_record(
    record: dict[str, Any],
    config: dict[str, Any],
    family: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
) -> dict[str, Any] | None:
    require(role in ROLES, f"invalid validation role {role}")
    context = f"{task['task_id']} {role}"
    require(record.get("status") == "PASS", f"{context}: execution failed")
    require(
        record.get("backend") == variant["backend"],
        f"{context}: backend differs",
    )
    require(
        record.get("wire_layout") == variant["wire_layout"],
        f"{context}: wire layout differs",
    )
    require(
        record.get("precision") == config["precision"]
        and record.get("numerical_contract") == config["numerical_contract"],
        f"{context}: numerical contract differs",
    )
    require(
        record.get("qubits") == family["qubits"]
        and record.get("block_bits") == task["block_bits"],
        f"{context}: circuit geometry differs",
    )
    _integer(record.get("seed"), f"{context}: serialized circuit seed")
    digest = record.get("circuit_semantic_digest")
    require(
        isinstance(digest, str) and SHA256_RE.fullmatch(digest) is not None,
        f"{context}: circuit semantic digest is invalid",
    )
    traced = role == SUPPORT_TRACE_ROLE
    verified = role != TIMED_ROLE
    require(
        record.get("trace_orbit_activity") is traced
        and record.get("trace_nonzero_amplitudes") is traced,
        f"{context}: trace policy differs",
    )
    require(
        record.get("verification_requested") is verified
        and record.get("final_state_evidence_requested") is verified,
        f"{context}: verification role differs",
    )
    traces = record.get("gate_traces")
    gates = _integer(record.get("gates_applied"), f"{context}: gates_applied")
    require(
        isinstance(traces, list) and len(traces) == gates,
        f"{context}: gate trace cardinality differs",
    )
    _validate_structural_zero(record, context)
    end_to_end = _number(
        record.get("elapsed_ns_including_layout_preprocessing"),
        f"{context}: end-to-end time",
    )
    elapsed = _number(record.get("elapsed_ns"), f"{context}: elapsed_ns")
    layout = _number(
        record.get("wire_layout_preprocessing_elapsed_ns"),
        f"{context}: layout preprocessing",
    )
    _number(
        record.get("backend_timed_region_ns"),
        f"{context}: backend timed region",
    )
    _number(
        record.get("finalization_elapsed_ns"),
        f"{context}: finalization",
    )
    _integer(
        record.get("peak_allocated_bytes"),
        f"{context}: peak allocated bytes",
    )
    require(
        math.isclose(end_to_end, elapsed + layout, rel_tol=1.0e-12, abs_tol=1.0),
        f"{context}: end-to-end time omits preprocessing",
    )
    for index, trace in enumerate(traces):
        require(
            trace.get("gate_index") == index,
            f"{context}: gate trace index differs",
        )
        for key in (
            "candidate_blocks",
            "candidate_orbits",
            "eligible_orbits",
            "skipped_zero_orbits",
            "active_blocks",
            "nonzero_amplitudes",
            "allocated_bytes",
        ):
            _integer(trace.get(key), f"{context}: trace {index} {key}")
        require(
            trace["eligible_orbits"] <= trace["candidate_orbits"]
            and trace["skipped_zero_orbits"] <= trace["eligible_orbits"],
            f"{context}: trace {index} orbit counters differ",
        )
        if traced:
            require(
                type(trace.get("orbit_activity_traced")) is bool,
                f"{context}: trace {index} support status is missing",
            )
            logical_blocks = 1 << (
                int(family["qubits"]) - int(task["block_bits"])
            )
            require(
                trace["active_blocks"] <= logical_blocks
                and trace["nonzero_amplitudes"] <= (1 << int(family["qubits"])),
                f"{context}: trace {index} support exceeds geometry",
            )
    if not verified:
        require(
            record.get("final_state_digest") is None
            and record.get("exact_support_digest") is None,
            f"{context}: timed execution exported final state",
        )
        return None
    return validate_final_state_evidence(record, role=context)


def validate_task_join(
    timed: dict[str, Any],
    replay: dict[str, Any],
    trace_replay: dict[str, Any],
    replay_evidence: dict[str, Any],
    trace_evidence: dict[str, Any],
    *,
    context: str,
) -> None:
    circuit_digest = timed.get("circuit_semantic_digest")
    require(
        circuit_digest
        == replay.get("circuit_semantic_digest")
        == trace_replay.get("circuit_semantic_digest"),
        f"{context}: timed/replay circuit semantic digest mismatch",
    )
    for field in (
        "circuit_semantic_digest",
        "final_state_digest",
        "final_state_semantic_digest",
        "exact_support_digest",
        "exact_support_amplitudes",
        "final_state_amplitudes",
    ):
        require(
            replay_evidence.get(field) == trace_evidence.get(field),
            f"{context}: canonical replay/support join differs in {field}",
        )
    require(
        replay_evidence.get("structural_false_zero_events") == 0
        and trace_evidence.get("structural_false_zero_events") == 0,
        f"{context}: replay recorded a structural false zero",
    )


def invoke(
    runner: Path,
    platform: Path,
    config: dict[str, Any],
    family: dict[str, Any],
    variant: dict[str, Any],
    task: dict[str, Any],
    *,
    role: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sparseq-geometry-") as temporary:
        output = Path(temporary) / "result.jsonl"
        command = command_for(
            runner,
            platform,
            config,
            family,
            variant,
            task,
            role=role,
            output=output,
        )
        completed = subprocess.run(
            command, text=True, capture_output=True, check=False
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"runner failed ({completed.returncode}): "
                f"{completed.stderr[-4096:]}"
            )
        records = load_jsonl(output)
        if len(records) != 1:
            raise RuntimeError("runner did not emit exactly one record")
        validate_execution_record(
            records[0], config, family, variant, task, role=role
        )
        return records[0]


def validate_checkpoint(
    values: Any,
    schedule: dict[str, dict[str, Any]],
    config: dict[str, Any],
    families: dict[str, dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    *,
    phase: str,
) -> list[dict[str, Any]]:
    require(isinstance(values, list), f"{phase} checkpoint must be an array")
    seen: set[str] = set()
    checked: list[dict[str, Any]] = []
    record_key = "record" if phase in {"warmup", "timed"} else phase
    role = TIMED_ROLE if phase in {"warmup", "timed"} else (
        CORRECTNESS_ROLE if phase == "correctness_replay" else SUPPORT_TRACE_ROLE
    )
    for item in values:
        require(isinstance(item, dict), f"{phase} checkpoint entry is invalid")
        task_id = item.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id in schedule
            and task_id not in seen,
            f"{phase} checkpoint task ID is invalid or duplicated",
        )
        task = schedule[task_id]
        expected_phase = "warmup" if phase == "warmup" else "measured"
        require(
            task["phase"] == expected_phase,
            f"{phase} checkpoint contains wrong schedule phase",
        )
        record = item.get(record_key)
        require(isinstance(record, dict), f"{phase} record is missing")
        validate_execution_record(
            record,
            config,
            families[str(task["family"])],
            variants[str(task["variant"])],
            task,
            role=role,
        )
        if phase in {"correctness_replay", "support_trace_replay"}:
            evidence_key = (
                "correctness_evidence"
                if phase == "correctness_replay"
                else "support_trace_evidence"
            )
            expected_evidence = validate_final_state_evidence(
                record, role=f"{task_id} sealed {phase}"
            )
            require(
                item.get(evidence_key) == expected_evidence,
                f"{phase} checkpoint evidence differs from its record",
            )
        seen.add(task_id)
        checked.append(item)
    return checked


def validate_semantic_cells(
    timed: Iterable[dict[str, Any]]
) -> dict[str, str]:
    digests: dict[str, str] = {}
    for item in timed:
        semantic_cell = str(item["semantic_cell_id"])
        digest = item["record"].get("circuit_semantic_digest")
        prior = digests.setdefault(semantic_cell, digest)
        require(
            prior == digest,
            "block geometry/backend changed logical circuit semantic digest",
        )
    return digests


def raw_hash_manifest(output_dir: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(output_dir.rglob("*")):
        if (
            not path.is_file()
            or path.name.endswith(".tmp")
            or path.name == "raw-hash-manifest.json"
        ):
            continue
        files.append(
            {
                "path": path.relative_to(output_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    aggregate = hashlib.sha256(canonical_bytes(files)).hexdigest()
    return {
        "schema_version": 1,
        "algorithm": "sha256",
        "scope": "all_regular_files_except_this_manifest_and_temporary_files",
        "files": files,
        "aggregate_sha256": aggregate,
    }


def _next_telemetry_segment(output_dir: Path, thermal_block: int) -> int:
    pattern = f"block-{thermal_block:02d}-segment-*-telemetry.jsonl"
    indexes: list[int] = []
    for path in (output_dir / "thermal").glob(pattern):
        match = re.search(r"-segment-(\d+)-telemetry\.jsonl$", path.name)
        if match is not None:
            indexes.append(int(match.group(1)))
    return 0 if not indexes else max(indexes) + 1


def _write_hash_manifest(output_dir: Path) -> None:
    atomic_write_json(
        output_dir / "raw-hash-manifest.json", raw_hash_manifest(output_dir)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/jetson-block-geometry.json"),
    )
    parser.add_argument(
        "--build-dir", type=Path, default=Path("build/jetson-production")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--phase", choices=("all", "timed", "replay"), default="all"
    )
    parser.add_argument(
        "--clock-preflight",
        type=Path,
        help="root-captured fixed-command JSON; this runner stays unprivileged",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    platform = platform_path(config)
    require(platform.is_file(), "platform profile is missing")
    runner = args.build_dir.resolve() / "sparseq-run"
    if not args.dry_run:
        require(
            runner.is_file() and os.access(runner, os.X_OK),
            "sparseq-run is not executable",
        )
    require(
        not (args.resume and args.dry_run),
        "--resume cannot be combined with --dry-run",
    )
    require(
        args.phase != "replay" or args.resume,
        "--phase replay requires --resume",
    )
    require(
        not (args.resume and args.clock_preflight is not None),
        "--clock-preflight cannot replace sealed evidence on resume",
    )
    if args.output_dir.exists() and not args.resume:
        raise ValueError("refusing to overwrite output directory")
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)

    schedule = build_schedule(config, production=args.production)
    schedule_path = args.output_dir / "schedule.jsonl"
    if args.resume:
        require(
            load_jsonl(schedule_path) == schedule,
            "resume schedule differs from sealed schedule",
        )
        effective = json.loads(
            (args.output_dir / "effective-config.json").read_text(
                encoding="utf-8"
            )
        )
        require(
            effective.get("source_config_sha256") == sha256(config_path)
            and effective.get("production") is args.production,
            "resume effective config differs",
        )
    else:
        atomic_write_jsonl(schedule_path, schedule)
        warmups, measurements = effective_counts(
            config, production=args.production
        )
        atomic_write_json(
            args.output_dir / "effective-config.json",
            {
                "schema_version": 1,
                "experiment": config["experiment"],
                "source_config_sha256": sha256(config_path),
                "production": args.production,
                "warmup_iterations": warmups,
                "measured_repetitions": measurements,
                "schedule_records": len(schedule),
            },
        )
    if args.dry_run:
        manifest = {
            "schema_version": 1,
            "experiment": config["experiment"],
            "status": "dry_run",
            "qualification": "exploratory_only",
            "production": args.production,
            "schedule_records": len(schedule),
            "schedule_sha256": sha256(schedule_path),
            "source_config_sha256": sha256(config_path),
            "randomization": "sealed_schedule_backend_and_layout_order",
        }
        atomic_write_json(args.output_dir / "manifest.json", manifest)
        _write_hash_manifest(args.output_dir)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "mode": "dry_run",
                    "schedule_records": len(schedule),
                    "output_dir": str(args.output_dir),
                }
            )
        )
        return 0

    profile = json.loads(platform.read_text(encoding="utf-8"))
    require(isinstance(profile, dict), "platform profile must be an object")
    operator_lock_asserted = os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    if args.resume:
        sealed_provenance = json.loads(
            (args.output_dir / "provenance.json").read_text(encoding="utf-8")
        )
        sealed_assertion = sealed_provenance.get(
            "operator_clock_lock_asserted"
        )
        require(
            type(sealed_assertion) is bool,
            "resume provenance clock assertion is missing",
        )
        operator_lock_asserted = bool(sealed_assertion)
    preflight_path = args.output_dir / "thermal" / "clock-preflight.json"
    if args.resume:
        preflight_envelope = json.loads(
            preflight_path.read_text(encoding="utf-8")
        )
        clock_preflight = preflight_envelope.get("records")
        require(
            isinstance(clock_preflight, list),
            "resume clock preflight is missing",
        )
        preflight_mode = "sealed_resume"
        external_preflight_sha256 = None
    elif args.clock_preflight is not None:
        external_path = args.clock_preflight.resolve()
        require(external_path.is_file(), "external clock preflight is missing")
        external = json.loads(external_path.read_text(encoding="utf-8"))
        require(
            isinstance(external, dict)
            and external.get("schema_version") == 1
            and external.get("record_type") == "jetson_root_clock_preflight"
            and external.get("captured_by_euid") == 0
            and external.get("status") == "PASS",
            "external root preflight envelope is invalid",
        )
        clock_preflight = external.get("records")
        require(
            isinstance(clock_preflight, list),
            "external root preflight records are missing",
        )
        require(
            not validate_clock_preflight(clock_preflight),
            "external root preflight commands failed validation",
        )
        preflight_mode = "external_root_fixed_commands"
        external_preflight_sha256 = sha256(external_path)
        atomic_write_json(
            preflight_path,
            {"schema_version": 1, "records": clock_preflight},
        )
    else:
        clock_preflight = [
            capture_clock_preflight(["jetson_clocks", "--show"]),
            capture_clock_preflight(["nvpmodel", "-q"]),
        ]
        preflight_mode = "inline_unprivileged_fixed_commands"
        external_preflight_sha256 = None
        atomic_write_json(
            preflight_path,
            {"schema_version": 1, "records": clock_preflight},
        )
    if not args.resume:
        atomic_write_json(
            args.output_dir / "provenance.json",
            {
                "schema_version": 1,
                "experiment": config["experiment"],
                "started_at": utc_now(),
                "source_config_sha256": sha256(config_path),
                "effective_config_sha256": sha256(
                    args.output_dir / "effective-config.json"
                ),
                "platform_sha256": sha256(platform),
                "runner_sha256": sha256(runner),
                "schedule_sha256": sha256(schedule_path),
                "operator_clock_lock_asserted": operator_lock_asserted,
                "clock_preflight_capture_mode": preflight_mode,
                "clock_preflight_sha256": sha256(preflight_path),
                "external_clock_preflight_sha256": external_preflight_sha256,
                "environment_capture_policy": (
                    "only SPARSEQ_CLOCKS_VERIFIED is observed"
                ),
                "privilege_escalation": "never_attempted",
            },
        )

    families = {str(value["id"]): value for value in config["families"]}
    variants = {str(value["id"]): value for value in config["variants"]}
    schedule_by_id = {str(value["task_id"]): value for value in schedule}
    warmup_path = args.output_dir / "warmup-progress.json"
    timed_path = args.output_dir / "timed-progress.json"
    warmup = validate_checkpoint(
        json.loads(warmup_path.read_text(encoding="utf-8"))
        if args.resume and warmup_path.is_file()
        else [],
        schedule_by_id,
        config,
        families,
        variants,
        phase="warmup",
    )
    timed = validate_checkpoint(
        json.loads(timed_path.read_text(encoding="utf-8"))
        if args.resume and timed_path.is_file()
        else [],
        schedule_by_id,
        config,
        families,
        variants,
        phase="timed",
    )
    completed_ids = {
        str(value["task_id"]) for value in [*warmup, *timed]
    }
    measured_ids = {
        str(task["task_id"]) for task in schedule if task["phase"] == "measured"
    }
    if args.phase == "replay":
        require(
            measured_ids == {str(value["task_id"]) for value in timed},
            "replay phase requires complete timed measurements",
        )

    if args.phase in {"all", "timed"}:
        interval_ms = int(config["thermal"]["tegrastats_interval_ms"])
        for thermal_block in config["thermal_blocks"]:
            pending = [
                task
                for task in schedule
                if task["thermal_block"] == thermal_block
                and task["task_id"] not in completed_ids
            ]
            if not pending:
                continue
            segment = _next_telemetry_segment(
                args.output_dir, int(thermal_block)
            )
            raw_path = (
                args.output_dir
                / "thermal"
                / (
                    f"block-{int(thermal_block):02d}-"
                    f"segment-{segment:03d}-tegrastats.log"
                )
            )
            parsed_path = (
                args.output_dir
                / "thermal"
                / (
                    f"block-{int(thermal_block):02d}-"
                    f"segment-{segment:03d}-telemetry.jsonl"
                )
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            capture = TegrastatsCapture.start(
                raw_path=raw_path,
                parsed_path=parsed_path,
                interval_ms=interval_ms,
                thermal_epoch=int(thermal_block),
            )
            try:
                time.sleep(
                    int(config["thermal"]["pre_block_settle_samples"])
                    * interval_ms
                    / 1000.0
                )
                for task in pending:
                    family = families[str(task["family"])]
                    variant = variants[str(task["variant"])]
                    started_utc = utc_now()
                    started_ns = time.monotonic_ns()
                    record = invoke(
                        runner,
                        platform,
                        config,
                        family,
                        variant,
                        task,
                        role=TIMED_ROLE,
                    )
                    completed_ns = time.monotonic_ns()
                    item = {
                        **task,
                        "record": record,
                        "task_started_at_utc": started_utc,
                        "task_completed_at_utc": utc_now(),
                        "task_started_at_monotonic_ns": started_ns,
                        "task_completed_at_monotonic_ns": completed_ns,
                        "task_monotonic_duration_ns": completed_ns - started_ns,
                    }
                    if task["phase"] == "warmup":
                        warmup.append(item)
                        atomic_write_json(warmup_path, warmup)
                    else:
                        timed.append(item)
                        atomic_write_json(timed_path, timed)
                    completed_ids.add(str(task["task_id"]))
            finally:
                time.sleep(
                    int(config["thermal"]["post_block_settle_samples"])
                    * interval_ms
                    / 1000.0
                )
                capture.stop()

    require(
        measured_ids == {str(value["task_id"]) for value in timed},
        "timed checkpoint is incomplete",
    )
    semantic_digests = validate_semantic_cells(timed)
    telemetry_paths = sorted(
        (args.output_dir / "thermal").glob("*-telemetry.jsonl")
    )
    samples = [
        sample for path in telemetry_paths for sample in load_jsonl(path)
    ]
    samples.sort(key=lambda value: int(value["captured_at_monotonic_ns"]))
    intervals = [
        {
            "task_id": item["task_id"],
            "thermal_epoch": item["thermal_block"],
            "started_at_utc": item["task_started_at_utc"],
            "completed_at_utc": item["task_completed_at_utc"],
            "started_at_monotonic_ns": item["task_started_at_monotonic_ns"],
            "completed_at_monotonic_ns": item[
                "task_completed_at_monotonic_ns"
            ],
        }
        for item in timed
    ]
    joins = join_tasks_to_samples(
        intervals,
        samples,
        sampling_interval_ms=int(
            config["thermal"]["tegrastats_interval_ms"]
        ),
    )
    atomic_write_jsonl(
        args.output_dir / "thermal" / "task-telemetry-join.jsonl", joins
    )
    qualification = evaluate_claim_qualification(
        profile,
        operator_lock_asserted=operator_lock_asserted,
        samples=samples,
        task_joins=joins,
        clock_preflight_records=clock_preflight,
    )
    atomic_write_json(
        args.output_dir / "thermal" / "qualification.json", qualification
    )

    if args.phase == "timed":
        atomic_write_json(
            args.output_dir / "manifest.json",
            {
                "schema_version": 1,
                "experiment": config["experiment"],
                "status": "timed_checkpoint_complete",
                "qualification": qualification["qualification"],
                "qualification_reasons": qualification["reasons"],
                "warmup_records": len(warmup),
                "timed_records": len(timed),
                "semantic_cells": len(semantic_digests),
                "schedule_sha256": sha256(schedule_path),
                "timed_sha256": sha256(timed_path),
            },
        )
        _write_hash_manifest(args.output_dir)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "phase": "timed",
                    "timed_records": len(timed),
                    "qualification": qualification["qualification"],
                    "output_dir": str(args.output_dir),
                }
            )
        )
        return 0

    correctness_path = args.output_dir / "correctness-progress.json"
    correctness = validate_checkpoint(
        json.loads(correctness_path.read_text(encoding="utf-8"))
        if args.resume and correctness_path.is_file()
        else [],
        schedule_by_id,
        config,
        families,
        variants,
        phase="correctness_replay",
    )
    correctness_by_id = {
        str(value["task_id"]): value for value in correctness
    }
    for item in timed:
        task_id = str(item["task_id"])
        if task_id in correctness_by_id:
            continue
        task = schedule_by_id[task_id]
        evidence_record = invoke(
            runner,
            platform,
            config,
            families[str(task["family"])],
            variants[str(task["variant"])],
            task,
            role=CORRECTNESS_ROLE,
        )
        evidence = validate_final_state_evidence(
            evidence_record, role=f"{task_id} correctness replay"
        )
        require(
            item["record"].get("circuit_semantic_digest")
            == evidence_record.get("circuit_semantic_digest"),
            f"{task_id}: timed/correctness circuit digest differs",
        )
        entry = {
            **task,
            "correctness_replay": evidence_record,
            "correctness_evidence": evidence,
        }
        correctness.append(entry)
        correctness_by_id[task_id] = entry
        atomic_write_json(correctness_path, correctness)

    trace_path = args.output_dir / "support-trace-progress.json"
    trace = validate_checkpoint(
        json.loads(trace_path.read_text(encoding="utf-8"))
        if args.resume and trace_path.is_file()
        else [],
        schedule_by_id,
        config,
        families,
        variants,
        phase="support_trace_replay",
    )
    trace_by_id = {str(value["task_id"]): value for value in trace}
    for item in timed:
        task_id = str(item["task_id"])
        if task_id in trace_by_id:
            continue
        task = schedule_by_id[task_id]
        trace_record = invoke(
            runner,
            platform,
            config,
            families[str(task["family"])],
            variants[str(task["variant"])],
            task,
            role=SUPPORT_TRACE_ROLE,
        )
        trace_evidence = validate_final_state_evidence(
            trace_record, role=f"{task_id} support-trace replay"
        )
        correctness_entry = correctness_by_id[task_id]
        validate_task_join(
            item["record"],
            correctness_entry["correctness_replay"],
            trace_record,
            correctness_entry["correctness_evidence"],
            trace_evidence,
            context=task_id,
        )
        entry = {
            **task,
            "support_trace_replay": trace_record,
            "support_trace_evidence": trace_evidence,
        }
        trace.append(entry)
        trace_by_id[task_id] = entry
        atomic_write_json(trace_path, trace)

    require(
        set(correctness_by_id) == measured_ids
        and set(trace_by_id) == measured_ids,
        "replay checkpoint is incomplete",
    )
    # Exact support is a structural join across every geometry and backend for
    # one logical circuit.  Floating state digests remain backend-specific and
    # are joined only between the trace-off and support replay of the same task.
    support_by_semantic_cell: dict[str, tuple[str, int]] = {}
    records: list[dict[str, Any]] = []
    timed_by_id = {str(value["task_id"]): value for value in timed}
    for task in schedule:
        if task["phase"] != "measured":
            continue
        task_id = str(task["task_id"])
        timed_item = timed_by_id[task_id]
        correctness_item = correctness_by_id[task_id]
        trace_item = trace_by_id[task_id]
        evidence = correctness_item["correctness_evidence"]
        support_key = (
            str(evidence["exact_support_digest"]),
            int(evidence["exact_support_amplitudes"]),
        )
        prior = support_by_semantic_cell.setdefault(
            str(task["semantic_cell_id"]), support_key
        )
        require(
            prior == support_key,
            "exact support differs across block geometry or backend",
        )
        records.append(
            {
                **task,
                "timed": timed_item["record"],
                "correctness_replay": correctness_item[
                    "correctness_replay"
                ],
                "correctness_evidence": evidence,
                "support_trace_replay": trace_item[
                    "support_trace_replay"
                ],
                "support_trace_evidence": trace_item[
                    "support_trace_evidence"
                ],
                "canonical_final_state_digest": evidence[
                    "final_state_semantic_digest"
                ],
                "canonical_digest_join_scope": (
                    "same-task correctness/support replay; exact support "
                    "joined across backend and block geometry"
                ),
                "timing_claim_eligible": (
                    qualification["qualification"] == "claim_eligible"
                ),
            }
        )
    records_path = args.output_dir / "records.json"
    atomic_write_json(records_path, records)
    manifest = {
        "schema_version": 1,
        "experiment": config["experiment"],
        "status": "PASS",
        "created_at": utc_now(),
        "qualification": qualification["qualification"],
        "qualification_reasons": qualification["reasons"],
        "production": args.production,
        "warmup_iterations": effective_counts(
            config, production=args.production
        )[0],
        "measured_repetitions": effective_counts(
            config, production=args.production
        )[1],
        "warmup_records": len(warmup),
        "records": len(records),
        "semantic_cells": len(semantic_digests),
        "source_config_sha256": sha256(config_path),
        "effective_config_sha256": sha256(
            args.output_dir / "effective-config.json"
        ),
        "platform_sha256": sha256(platform),
        "runner_sha256": sha256(runner),
        "schedule_sha256": sha256(schedule_path),
        "records_sha256": sha256(records_path),
        "qualification_sha256": sha256(
            args.output_dir / "thermal" / "qualification.json"
        ),
        "task_telemetry_join_sha256": sha256(
            args.output_dir / "thermal" / "task-telemetry-join.jsonl"
        ),
        "timed_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "correctness_replay_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "support_trace_replay_policy": config[
            "timer_external_trace_replay"
        ],
        "support_trace_timing_claim_eligible": False,
        "structural_false_zero_events": 0,
        "randomization": "sealed_backend_and_layout_order_per_thermal_phase",
        "raw_hash_manifest": "raw-hash-manifest.json",
    }
    atomic_write_json(args.output_dir / "manifest.json", manifest)
    _write_hash_manifest(args.output_dir)
    print(
        json.dumps(
            {
                "status": "PASS",
                "records": len(records),
                "qualification": qualification["qualification"],
                "output_dir": str(args.output_dir),
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
