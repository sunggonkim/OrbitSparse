#!/usr/bin/env python3
"""Run a fully-crossed, telemetry-sealed Jetson Paper-A confirmation campaign.

This script intentionally has a separate configuration schema from the small
exploratory screening runner.  It records actual circuit seeds derived from
independent instance/layout axes, randomizes backend order within every
thermal block, and downgrades the completed artifact unless the platform clock
contract is evidenced by timestamped telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

from confirmation_schedule import build_schedule  # noqa: E402
from evidence_contract import validate_final_state_evidence  # noqa: E402
from jetson_telemetry import (  # noqa: E402
    TegrastatsCapture,
    capture_clock_preflight,
    evaluate_claim_qualification,
    join_tasks_to_samples,
    validate_clock_preflight,
)

TIMED_ROLE = "timed"
CORRECTNESS_REPLAY_ROLE = "correctness_replay"
SUPPORT_TRACE_REPLAY_ROLE = "support_trace_replay"
INVOCATION_ROLES = frozenset(
    {TIMED_ROLE, CORRECTNESS_REPLAY_ROLE, SUPPORT_TRACE_REPLAY_ROLE}
)
CONFIG_SCHEMA_VERSION = 2
ARTIFACT_SCHEMA_VERSION = 3
CAMPAIGN_POLICY_HISTORY = (
    "jetson-paper-a-confirmation-execution-policy-v2"
)
EXECUTION_POLICY_DIGEST_SCOPE = (
    "complete_cli_backend_execution_policy_v1"
)
SHA256_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_bytes(value) + b"\n")
    os.replace(temporary, path)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        for record in records:
            stream.write(canonical_bytes(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    result: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected JSON object")
        result.append(value)
    return result


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def campaign_policy_digest(config: dict[str, Any]) -> str:
    """Bind every checked-in campaign choice to one versioned digest."""

    envelope = {
        "history": CAMPAIGN_POLICY_HISTORY,
        "config": config,
    }
    return "sha256:" + hashlib.sha256(canonical_bytes(envelope)).hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(config, dict), "confirmation config must be an object")
    require(
        config.get("schema_version") == CONFIG_SCHEMA_VERSION,
        "unsupported confirmation schema",
    )
    require(config.get("experiment") == "jetson-paper-a-confirmation",
            "wrong confirmation experiment")
    require(config.get("confirmation_only") is True,
            "confirmation_only must be explicitly true")
    require(config.get("screening_only") is not True,
            "confirmation config must not be a screening config")
    for key in ("families", "variants", "instance_seeds", "layout_seeds",
                "system_replicates", "thermal_blocks"):
        require(isinstance(config.get(key), list) and config[key],
                f"{key} must be a non-empty list")
    require(config.get("precision") in {"fp32", "fp64"}, "invalid precision")
    require(config.get("numerical_contract") in {"strict", "accumulated-v1"},
            "invalid numerical contract")
    require(
        isinstance(config.get("block_bits"), int)
        and not isinstance(config.get("block_bits"), bool)
        and 0 <= config["block_bits"] < 64,
        "block_bits must be an integer in [0, 63]",
    )
    thermal = config.get("thermal")
    require(isinstance(thermal, dict), "thermal configuration is missing")
    interval = thermal.get("tegrastats_interval_ms")
    require(isinstance(interval, int) and 100 <= interval <= 200,
            "tegrastats_interval_ms must be in [100, 200]")
    for key in ("pre_task_settle_samples", "post_task_settle_samples"):
        value = thermal.get(key)
        require(
            isinstance(value, int)
            and not isinstance(value, bool)
            and 1 <= value <= 10,
            f"{key} must be in [1, 10]",
        )
    trace_replay = config.get("timer_external_trace_replay")
    require(
        isinstance(trace_replay, dict),
        "timer_external_trace_replay configuration is missing",
    )
    for key in ("trace_orbit_activity", "trace_nonzero_amplitudes"):
        require(
            type(trace_replay.get(key)) is bool,
            f"timer_external_trace_replay.{key} must be bool",
        )
        require(
            trace_replay[key] is True,
            f"timer_external_trace_replay.{key} must be explicitly true",
        )
    require(isinstance(config.get("campaign_seed"), int),
            "campaign_seed must be an integer")
    for family in config["families"]:
        require(isinstance(family, dict) and all(
            isinstance(family.get(key), (str, int))
            for key in ("id", "builtin", "qubits", "depth", "active_qubits", "epochs")
        ), "malformed family")
        qubits = family.get("qubits")
        require(
            isinstance(qubits, int)
            and not isinstance(qubits, bool)
            and 0 <= qubits < 64,
            f"family {family.get('id', '<unknown>')}.qubits is invalid",
        )
        family_block_bits = family.get("block_bits", config["block_bits"])
        require(
            isinstance(family_block_bits, int)
            and not isinstance(family_block_bits, bool)
            and 0 <= family_block_bits <= qubits,
            f"family {family.get('id', '<unknown>')}.block_bits is invalid",
        )
    for variant in config["variants"]:
        require(isinstance(variant, dict)
                and isinstance(variant.get("id"), str)
                and isinstance(variant.get("backend"), str)
                and variant.get("wire_layout") in {"identity", "planned"},
                "malformed variant")
        for key in (
            "certified_support",
            "deferred_monomial_epoch",
            "affine_phase_compiler",
            "block_phase_frame",
            "active_id_orbit_planner",
            "sorted_inverse_publication_fast_path",
            "external_diagonal_support_fast_path",
        ):
            require(
                type(variant.get(key)) is bool,
                f"variant {variant.get('id', '<unknown>')}.{key} must be bool",
            )
    return config


def effective_seed(*, instance_seed: int, layout_seed: int, family_id: str) -> int:
    """Derive the actual builtin seed that enters serialized circuit semantics."""

    digest = hashlib.sha256(canonical_bytes({
        "schema": "paper-a-confirmation-seed-v1",
        "instance_seed": instance_seed,
        "layout_seed": layout_seed,
        "family": family_id,
    })).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def command_for(
    runner: Path, platform: Path, config: dict[str, Any], family: dict[str, Any],
    variant: dict[str, Any], seed: int, *, role: str, output: Path,
) -> list[str]:
    require(role in INVOCATION_ROLES, f"invalid invocation role: {role}")
    trace_replay = config["timer_external_trace_replay"]
    trace_evidence = role == SUPPORT_TRACE_REPLAY_ROLE
    trace_orbit_activity = bool(
        trace_evidence and trace_replay["trace_orbit_activity"]
    )
    trace_nonzero_amplitudes = bool(
        trace_evidence and trace_replay["trace_nonzero_amplitudes"]
    )
    command = [
        str(runner), "--builtin", str(family["builtin"]),
        "--qubits", str(family["qubits"]), "--depth", str(family["depth"]),
        "--active-qubits", str(family["active_qubits"]),
        "--epochs", str(family["epochs"]), "--seed", str(seed),
        "--backend", str(variant["backend"]), "--precision", config["precision"],
        "--block-bits", str(family.get("block_bits", config["block_bits"])),
        "--wire-layout", str(variant["wire_layout"]),
        "--platform", str(platform),
        "--numerical-contract", config["numerical_contract"],
        (
            "--trace-orbit-activity"
            if trace_orbit_activity
            else "--no-trace-orbit-activity"
        ),
        (
            "--trace-nonzero-amplitudes"
            if trace_nonzero_amplitudes
            else "--no-trace-nonzero-amplitudes"
        ),
    ]
    for key, enabled, disabled in (
        ("certified_support", "--certified-support", "--no-certified-support"),
        ("deferred_monomial_epoch", "--deferred-monomial-epoch",
         "--no-deferred-monomial-epoch"),
        ("affine_phase_compiler", "--affine-phase-compiler",
         "--no-affine-phase-compiler"),
        ("block_phase_frame", "--block-phase-frame", "--no-block-phase-frame"),
        ("active_id_orbit_planner", "--active-id-orbit-planner",
         "--no-active-id-orbit-planner"),
        (
            "sorted_inverse_publication_fast_path",
            "--sorted-inverse-publication-fast-path",
            "--no-sorted-inverse-publication-fast-path",
        ),
        (
            "external_diagonal_support_fast_path",
            "--external-diagonal-support-fast-path",
            "--no-external-diagonal-support-fast-path",
        ),
    ):
        command.append(enabled if variant.get(key) is True else disabled)
    if role != TIMED_ROLE:
        command += ["--no-verify-each-gate", "--verify-final-state",
                    "--verification-backend", "dense_cuda", "--final-state-evidence"]
    else:
        command += ["--no-verify-each-gate", "--no-verify-final-state",
                    "--no-final-state-evidence"]
    return [*command, "--output", str(output)]


def validate_phase_record(
    record: dict[str, Any], config: dict[str, Any],
    variant: dict[str, Any], *, role: str,
) -> None:
    """Prove that timed/correctness/trace records obey disjoint policies."""

    require(role in INVOCATION_ROLES, f"invalid invocation role: {role}")
    trace_replay = config["timer_external_trace_replay"]
    trace_evidence = role == SUPPORT_TRACE_REPLAY_ROLE
    expected_orbit_trace = bool(
        trace_evidence and trace_replay["trace_orbit_activity"]
    )
    expected_nonzero_trace = bool(
        trace_evidence and trace_replay["trace_nonzero_amplitudes"]
    )
    verification = role != TIMED_ROLE
    role_label = role.replace("_", " ")
    require(
        record.get("active_id_orbit_planner")
        is variant["active_id_orbit_planner"],
        f"{role_label} active_id_orbit_planner policy mismatch",
    )
    require(
        record.get("sorted_inverse_publication_fast_path")
        is variant["sorted_inverse_publication_fast_path"],
        f"{role_label} sorted inverse publication policy mismatch",
    )
    require(
        record.get("external_diagonal_support_fast_path")
        is variant["external_diagonal_support_fast_path"],
        f"{role_label} external diagonal support policy mismatch",
    )
    execution_digest = record.get("execution_policy_digest")
    require(
        isinstance(execution_digest, str)
        and SHA256_DIGEST_RE.fullmatch(execution_digest) is not None
        and record.get("execution_policy_digest_algorithm") == "sha256"
        and record.get("execution_policy_digest_scope")
        == EXECUTION_POLICY_DIGEST_SCOPE,
        f"{role_label} execution policy digest is invalid",
    )
    require(
        record.get("wire_layout") == variant["wire_layout"],
        f"{role_label} wire-layout policy mismatch",
    )
    require(
        record.get("trace_orbit_activity") is expected_orbit_trace,
        f"{role_label} orbit-trace policy mismatch",
    )
    require(
        record.get("trace_nonzero_amplitudes") is expected_nonzero_trace,
        f"{role_label} nonzero-amplitude-trace policy mismatch",
    )
    require(
        record.get("verification_requested") is verification,
        f"{role_label} verification policy mismatch",
    )
    require(
        record.get("final_state_evidence_requested") is verification,
        f"{role_label} final-state-evidence policy mismatch",
    )
    gates_applied = record.get("gates_applied")
    gate_traces = record.get("gate_traces")
    require(
        isinstance(gates_applied, int)
        and not isinstance(gates_applied, bool)
        and gates_applied >= 0,
        f"{role_label} gates_applied is invalid",
    )
    require(
        isinstance(gate_traces, list) and len(gate_traces) == gates_applied,
        f"{role_label} gate trace cardinality mismatch",
    )
    diagonal_commits = record.get(
        "external_diagonal_support_fast_path_commits"
    )
    external_direct_commits = record.get(
        "external_all_active_direct_commits"
    )
    require(
        isinstance(diagonal_commits, int)
        and not isinstance(diagonal_commits, bool)
        and 0 <= diagonal_commits <= gates_applied,
        f"{role_label} external diagonal commit counter is invalid",
    )
    require(
        isinstance(external_direct_commits, int)
        and not isinstance(external_direct_commits, bool)
        and 0 <= external_direct_commits <= gates_applied,
        f"{role_label} external direct commit counter is invalid",
    )
    traced_diagonal_commits = 0
    traced_external_direct_commits = 0
    for gate_index, trace in enumerate(gate_traces):
        require(
            isinstance(trace, dict) and trace.get("gate_index") == gate_index,
            f"{role_label} gate trace index mismatch",
        )
        for key in (
            "candidate_orbits",
            "eligible_orbits",
            "skipped_zero_orbits",
            "active_blocks",
            "nonzero_amplitudes",
        ):
            require(
                isinstance(trace.get(key), int)
                and not isinstance(trace.get(key), bool)
                and trace[key] >= 0,
                f"{role_label} gate trace {key} is invalid",
            )
        require(
            trace["eligible_orbits"] <= trace["candidate_orbits"]
            and trace["skipped_zero_orbits"] <= trace["candidate_orbits"],
            f"{role_label} gate orbit counts are inconsistent",
        )
        trace_diagonal_commits = trace.get(
            "external_diagonal_support_fast_path_commits"
        )
        require(
            isinstance(trace_diagonal_commits, int)
            and not isinstance(trace_diagonal_commits, bool)
            and trace_diagonal_commits in {0, 1},
            f"{role_label} gate diagonal commit counter is invalid",
        )
        traced_diagonal_commits += trace_diagonal_commits
        trace_external_direct_commits = trace.get(
            "external_all_active_direct_commits"
        )
        require(
            isinstance(trace_external_direct_commits, int)
            and not isinstance(trace_external_direct_commits, bool)
            and trace_external_direct_commits in {0, 1}
            and trace_external_direct_commits + trace_diagonal_commits <= 1,
            f"{role_label} mutually exclusive external fast paths overlap",
        )
        traced_external_direct_commits += trace_external_direct_commits
        if trace_evidence:
            if str(variant["backend"]).startswith("block_sparse"):
                require(
                    trace.get("orbit_activity_traced") is True
                    or (
                        trace.get("support_proof")
                        == "diagonal_support_nonexpanding"
                        and trace_diagonal_commits == 1
                    ),
                    f"{role_label} gate orbit evidence is missing",
                )
            else:
                require(
                    type(trace.get("orbit_activity_traced")) is bool,
                    f"{role_label} gate orbit trace status is missing",
                )
            qubits = record.get("qubits")
            block_bits = record.get("block_bits")
            require(
                isinstance(qubits, int)
                and not isinstance(qubits, bool)
                and isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and 0 <= block_bits <= qubits < 64,
                f"{role_label} state geometry is invalid",
            )
            require(
                trace["active_blocks"] <= (1 << (qubits - block_bits))
                and trace["nonzero_amplitudes"] <= (1 << qubits),
                f"{role_label} support counts exceed state geometry",
            )
    require(
        traced_diagonal_commits == diagonal_commits
        and traced_external_direct_commits == external_direct_commits
        and diagonal_commits + external_direct_commits <= gates_applied
        and (
            variant["external_diagonal_support_fast_path"]
            or diagonal_commits == 0
        ),
        f"{role_label} external diagonal trace/root counters differ",
    )


def invoke(
    runner: Path, platform: Path, config: dict[str, Any], family: dict[str, Any],
    variant: dict[str, Any], seed: int, *, role: str,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sparseq-confirmation-") as temporary:
        output = Path(temporary) / "result.jsonl"
        command = command_for(runner, platform, config, family, variant, seed,
                              role=role, output=output)
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"runner failed ({completed.returncode}): "
                               f"{completed.stderr[-2048:]}")
        records = load_jsonl(output)
        if len(records) != 1 or records[0].get("status") != "PASS":
            raise RuntimeError("runner did not emit exactly one PASS record")
        validate_phase_record(records[0], config, variant, role=role)
        return records[0]


def platform_path(config: dict[str, Any]) -> Path:
    candidate = Path(str(config["platform_profile"]))
    return (candidate if candidate.is_absolute()
            else (REPOSITORY_ROOT / candidate)).resolve()


def execution_policy_inventory(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the canonical role/variant/geometry policy-digest inventory."""

    inventory: set[tuple[str, str, int, str]] = set()
    for item in records:
        variant = item.get("variant")
        require(isinstance(variant, str), "policy inventory variant is invalid")
        for role, key in (
            (TIMED_ROLE, "timed"),
            (CORRECTNESS_REPLAY_ROLE, "replay"),
            (SUPPORT_TRACE_REPLAY_ROLE, "trace_replay"),
        ):
            execution = item.get(key)
            require(
                isinstance(execution, dict),
                f"policy inventory {role} execution is missing",
            )
            block_bits = execution.get("block_bits")
            digest = execution.get("execution_policy_digest")
            require(
                isinstance(block_bits, int)
                and not isinstance(block_bits, bool)
                and block_bits >= 0
                and isinstance(digest, str)
                and SHA256_DIGEST_RE.fullmatch(digest) is not None,
                f"policy inventory {role} entry is invalid",
            )
            inventory.add((variant, role, block_bits, digest))
    return [
        {
            "variant": variant,
            "role": role,
            "block_bits": block_bits,
            "execution_policy_digest": digest,
        }
        for variant, role, block_bits, digest in sorted(inventory)
    ]


def execution_policy_binding_digest(
    policy_digest: str, inventory: list[dict[str, Any]]
) -> str:
    return "sha256:" + hashlib.sha256(
        canonical_bytes(
            {
                "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
                "campaign_policy_digest": policy_digest,
                "execution_policy_digest_inventory": inventory,
            }
        )
    ).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/jetson-paper-a-confirmation.json"))
    parser.add_argument("--build-dir", type=Path,
                        default=Path("build/jetson-sm110"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phase", choices=("all", "timed", "replay"),
                        default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--clock-preflight",
        type=Path,
        help=(
            "root-captured fixed-command JSON; the benchmark remains "
            "unprivileged"
        ),
    )
    args = parser.parse_args()
    config_file = args.config.resolve()
    config = load_config(config_file)
    policy_digest = campaign_policy_digest(config)
    runner = args.build_dir.resolve() / "sparseq-run"
    platform = platform_path(config)
    require(platform.is_file(), "platform profile is missing")
    if not args.dry_run:
        require(runner.is_file() and os.access(runner, os.X_OK),
                "runner is not executable")
    if args.output_dir.exists() and not args.resume:
        raise ValueError("refusing to overwrite output directory")
    if args.resume and args.dry_run:
        raise ValueError("--resume cannot be combined with --dry-run")
    if args.resume and args.clock_preflight is not None:
        raise ValueError(
            "--clock-preflight cannot replace the sealed preflight on resume"
        )
    args.output_dir.mkdir(parents=True, exist_ok=args.resume)

    schedule = build_schedule(
        instance_seeds=config["instance_seeds"], layout_seeds=config["layout_seeds"],
        system_replicates=config["system_replicates"], thermal_blocks=config["thermal_blocks"],
        cells=config["families"], variants=[variant["id"] for variant in config["variants"]],
        campaign_seed=config["campaign_seed"],
    )
    for task in schedule:
        task["campaign_policy_history"] = CAMPAIGN_POLICY_HISTORY
        task["campaign_policy_digest"] = policy_digest
    schedule_task_ids = {str(task["task_id"]) for task in schedule}
    require(
        len(schedule_task_ids) == len(schedule),
        "schedule contains duplicate task IDs",
    )
    families = {str(family["id"]): family for family in config["families"]}
    variants = {str(variant["id"]): variant for variant in config["variants"]}
    for task in schedule:
        family = families[str(task["cell_id"])]
        task["effective_seed"] = effective_seed(
            instance_seed=int(task["instance_seed"]),
            layout_seed=int(task["layout_seed"]), family_id=str(family["id"]),
        )
    schedule_path = args.output_dir / "schedule.jsonl"
    if args.resume:
        existing_schedule = load_jsonl(schedule_path)
        require(existing_schedule == schedule,
                "resume schedule differs from current config")
    else:
        write_jsonl(schedule_path, schedule)
    if args.dry_run:
        write_json(args.output_dir / "manifest.json", {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "experiment": config["experiment"],
            "status": "dry_run", "qualification": "exploratory_only",
            "schedule_records": len(schedule), "config_sha256": sha256(config_file),
            "schedule_sha256": sha256(schedule_path),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "campaign_execution_policy_binding_digest":
                execution_policy_binding_digest(policy_digest, []),
        })
        print(json.dumps({"status": "PASS", "mode": "dry_run",
                          "schedule_records": len(schedule)}))
        return 0

    profile = json.loads(platform.read_text(encoding="utf-8"))
    require(isinstance(profile, dict), "platform profile must be an object")
    provenance_path = args.output_dir / "provenance.json"
    if args.resume:
        provenance = json.loads(
            provenance_path.read_text(encoding="utf-8")
        )
        require(
            isinstance(provenance, dict)
            and provenance.get("schema_version") == 2
            and provenance.get("campaign_policy_history")
            == CAMPAIGN_POLICY_HISTORY
            and provenance.get("campaign_policy_digest") == policy_digest
            and provenance.get("config_sha256") == sha256(config_file)
            and provenance.get("platform_sha256") == sha256(platform)
            and provenance.get("runner_sha256") == sha256(runner),
            "resume provenance belongs to an older or different policy",
        )
    operator_lock_asserted = os.environ.get("SPARSEQ_CLOCKS_VERIFIED") == "1"
    # Do not attempt privilege escalation.  A fixed-command root capture can
    # be supplied explicitly; otherwise a permission failure is sealed and
    # keeps the campaign exploratory rather than being silently ignored.
    preflight_path = args.output_dir / "thermal" / "clock-preflight.json"
    if args.resume:
        prior = json.loads(preflight_path.read_text(encoding="utf-8"))
        clock_preflight = prior.get("records")
        require(isinstance(clock_preflight, list), "resume preflight is missing")
        preflight_capture_mode = "sealed_resume"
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
            "external clock preflight envelope is invalid",
        )
        clock_preflight = external.get("records")
        require(isinstance(clock_preflight, list), "external preflight is missing")
        reasons = validate_clock_preflight(clock_preflight)
        require(not reasons, f"external clock preflight failed: {reasons}")
        preflight_capture_mode = "external_root_fixed_commands"
        external_preflight_sha256 = sha256(external_path)
        write_json(
            preflight_path,
            {"schema_version": 1, "records": clock_preflight},
        )
    else:
        clock_preflight = [
            capture_clock_preflight(["jetson_clocks", "--show"]),
            capture_clock_preflight(["nvpmodel", "-q"]),
        ]
        preflight_capture_mode = "inline_unprivileged_fixed_commands"
        external_preflight_sha256 = None
        write_json(preflight_path, {"schema_version": 1, "records": clock_preflight})
    if not args.resume:
        write_json(provenance_path, {
            "schema_version": 2, "experiment": config["experiment"],
            "started_at": utc_now(), "config_sha256": sha256(config_file),
            "platform_sha256": sha256(platform), "runner_sha256": sha256(runner),
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "operator_clock_lock_asserted": operator_lock_asserted,
            "clock_preflight_sha256": sha256(preflight_path),
            "clock_preflight_capture_mode": preflight_capture_mode,
            "external_clock_preflight_sha256": external_preflight_sha256,
            "schedule_sha256": sha256(schedule_path),
            "environment_capture_policy": "only SPARSEQ_CLOCKS_VERIFIED is observed",
        })

    timed_path = args.output_dir / "timed.json"
    timed: list[dict[str, Any]] = (
        json.loads(timed_path.read_text(encoding="utf-8"))
        if args.resume and timed_path.is_file() else []
    )
    require(isinstance(timed, list), "timed checkpoint must be an array")
    timed_task_ids: set[str] = set()
    for item in timed:
        require(isinstance(item, dict), "timed checkpoint record is invalid")
        task_id = item.get("task_id")
        variant_id = item.get("variant")
        require(
            isinstance(task_id, str)
            and task_id in schedule_task_ids
            and task_id not in timed_task_ids,
            "timed checkpoint task ID is invalid or duplicated",
        )
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "timed checkpoint variant is invalid",
        )
        require(
            item.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest") == policy_digest,
            "timed checkpoint campaign policy differs",
        )
        timed_record = item.get("timed")
        require(isinstance(timed_record, dict),
                "timed checkpoint measurement is invalid")
        validate_phase_record(
            timed_record, config, variants[variant_id], role=TIMED_ROLE,
        )
        timed_task_ids.add(task_id)
    completed_timed = set(timed_task_ids)
    if args.phase == "replay":
        require(args.resume and completed_timed == schedule_task_ids,
                "replay phase requires a complete timed checkpoint")
    intervals: list[dict[str, Any]] = []
    for item in timed:
        require(isinstance(item, dict), "timed checkpoint record is invalid")
        intervals.append({
            "task_id": item.get("task_id"), "thermal_epoch": item.get("thermal_block"),
            "started_at_utc": item.get("task_started_at_utc"),
            "completed_at_utc": item.get("task_completed_at_utc"),
            "started_at_monotonic_ns": item.get("task_started_at_monotonic_ns"),
            "completed_at_monotonic_ns": item.get("task_completed_at_monotonic_ns"),
        })
    telemetry_paths: list[Path] = []
    interval_ms = int(config["thermal"]["tegrastats_interval_ms"])
    for thermal_block in config["thermal_blocks"]:
        block = int(thermal_block)
        raw_path = args.output_dir / "thermal" / f"block-{block:02d}-tegrastats.log"
        parsed_path = args.output_dir / "thermal" / f"block-{block:02d}-telemetry.jsonl"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        telemetry_paths.append(parsed_path)
        pending = [item for item in schedule if item["thermal_block"] == block
                   and item["task_id"] not in completed_timed]
        if not pending:
            continue
        capture = TegrastatsCapture.start(raw_path=raw_path, parsed_path=parsed_path,
                                          interval_ms=interval_ms, thermal_epoch=block)
        try:
            time.sleep(
                int(config["thermal"]["pre_task_settle_samples"])
                * interval_ms
                / 1_000.0
            )
            for task in pending:
                family = families[str(task["cell_id"])]
                variant = variants[str(task["variant"])]
                started_utc, started_ns = utc_now(), time.monotonic_ns()
                record = invoke(runner, platform, config, family, variant,
                                int(task["effective_seed"]), role=TIMED_ROLE)
                completed_ns, completed_utc = time.monotonic_ns(), utc_now()
                interval = {
                    "task_id": task["task_id"], "thermal_epoch": block,
                    "started_at_utc": started_utc, "completed_at_utc": completed_utc,
                    "started_at_monotonic_ns": started_ns,
                    "completed_at_monotonic_ns": completed_ns,
                }
                intervals.append(interval)
                timed.append({
                    **task, "family": family["id"], "timed": record,
                    "task_started_at_utc": started_utc,
                    "task_completed_at_utc": completed_utc,
                    "task_started_at_monotonic_ns": started_ns,
                    "task_completed_at_monotonic_ns": completed_ns,
                    "task_monotonic_duration_ns": completed_ns - started_ns,
                })
                completed_timed.add(task["task_id"])
        finally:
            time.sleep(
                int(config["thermal"]["post_task_settle_samples"])
                * interval_ms
                / 1_000.0
            )
            capture.stop()
        write_json(timed_path, timed)

    if args.phase == "timed":
        write_json(timed_path, timed)
        print(json.dumps({"status": "PASS", "phase": "timed",
                          "timed_records": len(timed),
                          "output_dir": str(args.output_dir)}))
        return 0

    samples = [sample for path in telemetry_paths for sample in load_jsonl(path)]
    joins = join_tasks_to_samples(intervals, samples, sampling_interval_ms=interval_ms)
    write_jsonl(args.output_dir / "thermal" / "task-telemetry-join.jsonl", joins)
    qualification = evaluate_claim_qualification(
        profile, operator_lock_asserted=operator_lock_asserted,
        samples=samples, task_joins=joins,
        clock_preflight_records=clock_preflight,
    )
    write_json(args.output_dir / "thermal" / "qualification.json", qualification)

    # This first replay intentionally preserves the timed invocation's trace
    # policy.  Enabling trace changes the deferred-monomial CUDA fast path, so
    # correctness for the performance path and support-evolution
    # instrumentation must be separate executions.
    replay_path = args.output_dir / "replay-progress.json"
    completed: list[dict[str, Any]] = (
        json.loads(replay_path.read_text(encoding="utf-8"))
        if args.resume and replay_path.is_file() else []
    )
    require(isinstance(completed, list), "replay checkpoint must be an array")
    replayed: set[str] = set()
    for item in completed:
        require(isinstance(item, dict), "replay checkpoint record is invalid")
        task_id = item.get("task_id")
        variant_id = item.get("variant")
        require(
            isinstance(task_id, str) and task_id not in replayed,
            "replay checkpoint task ID is invalid or duplicated",
        )
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "replay checkpoint variant is invalid",
        )
        require(
            item.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and item.get("campaign_policy_digest") == policy_digest,
            "replay checkpoint campaign policy differs",
        )
        replay_record = item.get("replay")
        require(
            isinstance(replay_record, dict),
            "replay checkpoint measurement is invalid",
        )
        validate_phase_record(
            replay_record, config, variants[variant_id],
            role=CORRECTNESS_REPLAY_ROLE,
        )
        replay_evidence = validate_final_state_evidence(
            replay_record, role="sealed confirmation correctness replay"
        )
        require(
            isinstance(item.get("timed"), dict)
            and item["timed"].get("circuit_semantic_digest")
            == replay_record.get("circuit_semantic_digest"),
            "timed/correctness replay circuit semantic digest mismatch",
        )
        require(
            item["timed"].get("execution_policy_digest")
            == replay_record.get("execution_policy_digest"),
            "timed/correctness replay execution policy digest mismatch",
        )
        require(
            item.get("replay_evidence") == replay_evidence,
            "sealed correctness replay evidence differs from its record",
        )
        replayed.add(task_id)
    for item in timed:
        if item.get("task_id") in replayed:
            continue
        family = families[str(item["family"])]
        variant = variants[str(item["variant"])]
        replay_record = invoke(
            runner, platform, config, family, variant,
            int(item["effective_seed"]), role=CORRECTNESS_REPLAY_ROLE,
        )
        if (
            item["timed"].get("circuit_semantic_digest")
            != replay_record.get("circuit_semantic_digest")
        ):
            raise RuntimeError(
                "timed/correctness replay circuit semantic digest mismatch"
            )
        if (
            item["timed"].get("execution_policy_digest")
            != replay_record.get("execution_policy_digest")
        ):
            raise RuntimeError(
                "timed/correctness replay execution policy digest mismatch"
            )
        evidence = validate_final_state_evidence(
            replay_record, role="confirmation correctness replay"
        )
        # Dense runs validate against their same-precision dense backend; sparse
        # runs do so through the runner's dense_cuda verifier.  Pairing and
        # cross-variant comparison are deferred to the checked processor.
        completed.append({
            **item, "replay": replay_record, "replay_evidence": evidence,
            "replay_execution_role":
                "timer_external_correctness_and_final_state_evidence",
            "replay_trace_policy_matches_timed": True,
            "replay_timing_claim_eligible": False,
            "qualification": qualification["qualification"],
        })
        replayed.add(item["task_id"])
        write_json(replay_path, completed)

    correctness_by_task = {
        str(item["task_id"]): item for item in completed
    }
    require(
        set(correctness_by_task) == completed_timed,
        "correctness replay checkpoint is incomplete",
    )

    trace_path = args.output_dir / "support-trace-progress.json"
    trace_completed: list[dict[str, Any]] = (
        json.loads(trace_path.read_text(encoding="utf-8"))
        if args.resume and trace_path.is_file() else []
    )
    require(
        isinstance(trace_completed, list),
        "support-trace checkpoint must be an array",
    )
    trace_by_task: dict[str, dict[str, Any]] = {}
    for entry in trace_completed:
        require(
            isinstance(entry, dict),
            "support-trace checkpoint record is invalid",
        )
        task_id = entry.get("task_id")
        require(
            isinstance(task_id, str)
            and task_id in correctness_by_task
            and task_id not in trace_by_task,
            "support-trace checkpoint task ID is invalid or duplicated",
        )
        require(
            entry.get("campaign_policy_history") == CAMPAIGN_POLICY_HISTORY
            and entry.get("campaign_policy_digest") == policy_digest,
            "support-trace checkpoint campaign policy differs",
        )
        source = correctness_by_task[task_id]
        variant_id = source.get("variant")
        require(
            isinstance(variant_id, str) and variant_id in variants,
            "support-trace checkpoint variant is invalid",
        )
        trace_record = entry.get("trace_replay")
        require(
            isinstance(trace_record, dict),
            "support-trace checkpoint measurement is invalid",
        )
        validate_phase_record(
            trace_record, config, variants[variant_id],
            role=SUPPORT_TRACE_REPLAY_ROLE,
        )
        trace_evidence = validate_final_state_evidence(
            trace_record, role="sealed confirmation support-trace replay"
        )
        require(
            source["timed"].get("circuit_semantic_digest")
            == trace_record.get("circuit_semantic_digest"),
            "timed/support-trace circuit semantic digest mismatch",
        )
        require(
            source["timed"].get("execution_policy_digest")
            != trace_record.get("execution_policy_digest"),
            "support tracing did not change the execution policy digest",
        )
        require(
            entry.get("trace_replay_evidence") == trace_evidence,
            "sealed support-trace evidence differs from its record",
        )
        correctness_evidence = source["replay_evidence"]
        for field in (
            "circuit_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
            "final_state_amplitudes",
        ):
            require(
                trace_evidence.get(field) == correctness_evidence.get(field),
                f"correctness/support-trace replay differs in {field}",
            )
        trace_by_task[task_id] = entry

    for item in timed:
        task_id = str(item["task_id"])
        if task_id in trace_by_task:
            continue
        family = families[str(item["family"])]
        variant = variants[str(item["variant"])]
        trace_record = invoke(
            runner, platform, config, family, variant,
            int(item["effective_seed"]), role=SUPPORT_TRACE_REPLAY_ROLE,
        )
        if (
            item["timed"].get("circuit_semantic_digest")
            != trace_record.get("circuit_semantic_digest")
        ):
            raise RuntimeError(
                "timed/support-trace circuit semantic digest mismatch"
            )
        if (
            item["timed"].get("execution_policy_digest")
            == trace_record.get("execution_policy_digest")
        ):
            raise RuntimeError(
                "support tracing did not change the execution policy digest"
            )
        trace_evidence = validate_final_state_evidence(
            trace_record, role="confirmation support-trace replay"
        )
        correctness_evidence = correctness_by_task[task_id]["replay_evidence"]
        for field in (
            "circuit_semantic_digest",
            "exact_support_digest",
            "exact_support_amplitudes",
            "final_state_amplitudes",
        ):
            require(
                trace_evidence.get(field) == correctness_evidence.get(field),
                f"correctness/support-trace replay differs in {field}",
            )
        entry = {
            "task_id": task_id,
            "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
            "campaign_policy_digest": policy_digest,
            "trace_replay": trace_record,
            "trace_replay_evidence": trace_evidence,
        }
        trace_completed.append(entry)
        trace_by_task[task_id] = entry
        write_json(trace_path, trace_completed)

    require(
        set(trace_by_task) == completed_timed,
        "support-trace replay checkpoint is incomplete",
    )
    records: list[dict[str, Any]] = []
    for item in completed:
        trace_entry = trace_by_task[str(item["task_id"])]
        records.append({
            **item,
            "trace_replay": trace_entry["trace_replay"],
            "trace_replay_evidence": trace_entry["trace_replay_evidence"],
            "trace_replay_execution_role":
                "instrumented_support_evolution_only",
            "trace_replay_execution_path_equivalent_to_timed": False,
            "trace_replay_timing_claim_eligible": False,
        })
    write_json(args.output_dir / "records.json", records)
    policy_inventory = execution_policy_inventory(records)
    manifest = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "experiment": config["experiment"],
        "created_at": utc_now(), "qualification": qualification["qualification"],
        "qualification_reasons": qualification["reasons"],
        "config_sha256": sha256(config_file), "platform_sha256": sha256(platform),
        "runner_sha256": sha256(runner), "schedule_sha256": sha256(args.output_dir / "schedule.jsonl"),
        "records_sha256": sha256(args.output_dir / "records.json"),
        "task_telemetry_join_sha256": sha256(args.output_dir / "thermal" / "task-telemetry-join.jsonl"),
        "qualification_sha256": sha256(args.output_dir / "thermal" / "qualification.json"),
        "clock_preflight_sha256": sha256(preflight_path),
        "records": len(records), "telemetry_samples": len(samples),
        "correctness_replay_records": len(completed),
        "support_trace_replay_records": len(trace_completed),
        "timed_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "correctness_replay_trace_policy": {
            "trace_orbit_activity": False,
            "trace_nonzero_amplitudes": False,
        },
        "timer_external_trace_replay_policy":
            config["timer_external_trace_replay"],
        "support_trace_execution_path_equivalent_to_timed": False,
        "support_trace_timing_claim_eligible": False,
        "campaign_policy_history": CAMPAIGN_POLICY_HISTORY,
        "campaign_policy_digest": policy_digest,
        "execution_policy_digest_inventory": policy_inventory,
        "execution_policy_digest_inventory_sha256": hashlib.sha256(
            canonical_bytes(policy_inventory)
        ).hexdigest(),
        "campaign_execution_policy_binding_digest":
            execution_policy_binding_digest(
                policy_digest, policy_inventory
            ),
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"status": "PASS", "records": len(records),
                      "qualification": qualification["qualification"],
                      "output_dir": str(args.output_dir)}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
