from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]
PROCESSOR_PATH = (
    ROOT / "scripts" / "summarize_diagonal_support_ab_v4.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_diagonal_support_ab_v4", PROCESSOR_PATH
)
assert SPEC is not None and SPEC.loader is not None
processor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(processor)


def write_bytes(root: pathlib.Path, relative: str, payload: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def json_bytes(value: object) -> bytes:
    return processor.canonical_bytes(value) + b"\n"


def jsonl_bytes(rows: list[dict]) -> bytes:
    return b"".join(processor.canonical_bytes(row) + b"\n" for row in rows)


def common_row(
    *,
    block: int,
    density: float,
    backend: str,
    record_type: str,
    warmup: int,
    measured: int,
    iteration: int | None,
) -> dict:
    active = int(density * 1024)
    row = {
        "schema_version": 1,
        "record_type": record_type,
        "benchmark": "cuda_gate",
        "case_id": f"rz-q22-b12-t18-cnone-a{active}-s{1000 + block}",
        "device": "Mock NVIDIA Thor",
        "hostname": "mock-thor",
        "git_sha": "0123456789ab",
        "version": "test",
        "build_type": "release",
        "build_flags": "strict;fingerprint=fixture",
        "compiler": "fixture-cxx",
        "cuda_runtime_version": 13000,
        "cuda_driver_version": 13000,
        "compute_capability": "11.0",
        "compiled_cuda_architectures": "110",
        "power_profile": "v4-fixture",
        "precision": "fp32",
        "qubits": 22,
        "block_bits": 12,
        "gate": "rz",
        "gate_semantic_digest": "fnv1a64-gate-v1:0123456789abcdef",
        "algebra_class": "general_diagonal",
        "arity": 1,
        "target_signature": "18",
        "control_count": 0,
        "control_signature": "none",
        "requested_block_density": density,
        "seed": 1000 + block,
        "pre_state_digest": f"fnv1a64:{block + 1:016x}",
        "warmup_iterations": warmup,
        "measured_iterations": measured,
        "iteration": iteration,
        "input_active_blocks": active,
        "active_block_ratio": density,
        "backend": backend,
        "structural_false_zero_events": 0,
        "cuda_default_mempool_metrics_emitted": False,
        "cuda_default_mempool_metrics_scope": processor.MEMPOOL_SCOPE,
    }
    return row


def make_timed_rows(block: int, variant: str) -> list[dict]:
    rows: list[dict] = []
    factors = {
        ("on", processor.SPARSE_BACKEND): 1.0,
        ("off", processor.SPARSE_BACKEND): 2.0,
        ("on", processor.DENSE_BACKEND): 3.0,
        ("off", processor.DENSE_BACKEND): 3.5,
    }
    for density in processor.DENSITIES:
        for backend in processor.BACKENDS:
            dense = backend == processor.DENSE_BACKEND
            current = 32_000 if dense else int(1_000 + density * 8_000)
            peak = 64_000 if dense else int(2_000 + density * 16_000)
            for iteration in range(processor.MEASURED_ITERATIONS):
                row = common_row(
                    block=block,
                    density=density,
                    backend=backend,
                    record_type="cuda_gate_raw",
                    warmup=10,
                    measured=100,
                    iteration=iteration,
                )
                row.update(
                    {
                        "timing_scope": "host_wall_Backend::ApplyGate",
                        "elapsed_ns": (
                            factors[(variant, backend)]
                            * float(block + 1)
                            * float(iteration + 1)
                        ),
                        "current_allocated_bytes": current,
                        "current_allocated_bytes_scope": processor.MEMORY_SCOPE,
                        "peak_allocated_bytes": peak,
                        "candidate_blocks": (
                            0 if dense else int(density * 1024)
                        ),
                        "candidate_orbits": int(density * 512),
                        "eligible_orbits": 512,
                        "skipped_zero_orbits": (
                            0 if dense else int((1.0 - density) * 512)
                        ),
                        "structural_zero_decisions": 0,
                    }
                )
                rows.append(row)
            finalize = common_row(
                block=block,
                density=density,
                backend=backend,
                record_type="cuda_gate_finalize",
                warmup=10,
                measured=100,
                iteration=None,
            )
            finalize.update(
                {
                    "peak_allocated_bytes": peak,
                    "peak_allocated_bytes_scope": processor.MEMORY_SCOPE,
                }
            )
            rows.append(finalize)
    assert len(rows) == 808
    return rows


def make_replay_rows(block: int, variant: str) -> list[dict]:
    rows: list[dict] = []
    for density_index, density in enumerate(processor.DENSITIES):
        digests: dict[str, str] = {}
        for backend_index, backend in enumerate(processor.BACKENDS):
            raw = common_row(
                block=block,
                density=density,
                backend=backend,
                record_type="cuda_gate_raw",
                warmup=0,
                measured=1,
                iteration=0,
            )
            rows.append(raw)
            digest = (
                f"fnv1a64:{block * 100 + density_index * 10 + backend_index:016x}"
            )
            digests[backend] = digest
            finalize = common_row(
                block=block,
                density=density,
                backend=backend,
                record_type="cuda_gate_finalize",
                warmup=0,
                measured=1,
                iteration=None,
            )
            finalize["final_state_digest"] = digest
            rows.append(finalize)
        rows.append(
            {
                "schema_version": 1,
                "record_type": "cuda_gate_differential",
                "requested_block_density": density,
                "accuracy_pass": True,
                "finite": True,
                "shape_match": True,
                "semantic_identity_match": True,
                "relative_l2": 1e-7,
                "dense_norm": 1.0,
                "sparse_norm": 1.0,
                "dense_norm_drift": 0.0,
                "sparse_norm_drift": 0.0,
                "squared_fidelity": 1.0,
                "infidelity": 0.0,
                "dense_final_state_digest": digests[processor.DENSE_BACKEND],
                "sparse_final_state_digest": digests[processor.SPARSE_BACKEND],
                "variant": variant,
            }
        )
    assert len(rows) == 20
    return rows


def create_fixture(root: pathlib.Path) -> dict:
    crossed = [
        ["on", "off"],
        ["off", "on"],
        ["on", "off"],
        ["off", "on"],
        ["on", "off"],
    ]
    config = {
        "schema_version": 1,
        "experiment": processor.EXPERIMENT,
        "qubits": 22,
        "block_bits": 12,
        "target": 18,
        "gate": "rz",
        "precision": "fp32",
        "densities": list(processor.DENSITIES),
        "crossed_variant_order": crossed,
        "timed_protocol": {
            "warmup_iterations": 10,
            "measured_iterations": 100,
            "final_export": False,
        },
        "correctness_replay_protocol": {
            "warmup_iterations": 0,
            "measured_iterations": 1,
            "final_export": True,
        },
    }
    write_bytes(
        root, "artifacts/config/campaign-v4.json", json_bytes(config)
    )
    write_bytes(root, "artifacts/config/platform.json", b"{}\n")
    write_bytes(root, "artifacts/bin/cuda_gate_bench", b"fixture-binary\n")
    source_paths = (
        "artifacts/scripts/run_diagonal_support_ab_v4.py",
        "artifacts/scripts/run_diagonal_support_ab.py",
        "artifacts/scripts/jetson_telemetry.py",
        "artifacts/scripts/capture_jetson_readonly_preflight.py",
        "artifacts/scripts/capture_jetson_preflight.py",
    )
    for relative in source_paths:
        write_bytes(root, relative, f"# {relative}\n".encode())
    write_bytes(
        root,
        "artifacts/dependencies/runtime-dependencies.json",
        json_bytes({"status": "fixture"}),
    )
    write_bytes(
        root, "artifacts/dependencies/ldd.txt", b"fixture dependency list\n"
    )
    environment = {
        "record_type": "sparseq_diagonal_campaign_environment_v4",
        "source": {"git_dirty": True},
        "operator_clock_lock_asserted": True,
    }
    write_bytes(
        root, "environment/environment-v4.json", json_bytes(environment)
    )
    state_identity = {
        "schema_version": 1,
        "record_type": "state_identity_evidence_v4",
        "status": "PASS",
        "observed_on_off_fnv1a64_match": True,
        "cryptographic_full_state_digest_available": False,
        "state_digest_algorithm": "fnv1a64-noncryptographic",
        "limitation": "fixture non-cryptographic digest",
    }
    write_bytes(
        root, "environment/state-identity-v4.json", json_bytes(state_identity)
    )
    schedule: list[dict] = []
    launches: list[dict] = []

    def append_task(
        role: str,
        block: int | None,
        variant: str | None,
        pair_position: int | None,
        stdout_path: str,
        stderr_path: str,
    ) -> None:
        index = len(schedule)
        task_id = (
            "capability-probe"
            if role == "capability_probe"
            else f"{role}:block-{block:02d}:{variant}"
        )
        argv = ["artifact/cuda_gate_bench", task_id]
        task = {
            "schema_version": 1,
            "schedule_index": index,
            "task_id": task_id,
            "role": role,
            "block_index": block,
            "pair_id": None if block is None else f"{role}:block-{block:02d}",
            "pair_position": pair_position,
            "variant": variant,
            "seed": None if block is None else 1000 + block,
            "argv": argv,
            "stdout_path": stdout_path,
            "stderr_path": stderr_path,
            "thermal_epoch": None if block is None else 0,
        }
        schedule.append(task)
        started = 1_000_000_000 + index * 10_000_000
        launches.append(
            {
                "schedule_index": index,
                "task_id": task_id,
                "status": "completed",
                "return_code": 0,
                "argv": argv,
                "started_at_monotonic_ns": started,
                "completed_at_monotonic_ns": started + 5_000_000,
            }
        )

    append_task(
        "capability_probe",
        None,
        None,
        None,
        "raw/capability-probe.stdout.txt",
        "raw/capability-probe.stderr.txt",
    )
    write_bytes(root, "raw/capability-probe.stdout.txt", b"fixture help\n")
    write_bytes(root, "raw/capability-probe.stderr.txt", b"")
    for role in ("timed", "correctness_replay"):
        for block, order in enumerate(crossed):
            for position, variant in enumerate(order):
                stdout = (
                    f"raw/{role}/block-{block:02d}-{variant}.jsonl"
                )
                stderr = (
                    f"raw/{role}/block-{block:02d}-{variant}.stderr.txt"
                )
                append_task(
                    role, block, variant, position, stdout, stderr
                )
                rows = (
                    make_timed_rows(block, variant)
                    if role == "timed"
                    else make_replay_rows(block, variant)
                )
                write_bytes(root, stdout, jsonl_bytes(rows))
                write_bytes(root, stderr, b"")

    sample_times = [900_000_000, 1_100_000_000, 1_300_000_000, 1_500_000_000]
    samples = [
        {
            "schema_version": 1,
            "record_type": "tegrastats_sample",
            "sample_index": index,
            "thermal_epoch": 0,
            "captured_at_monotonic_ns": timestamp,
            "temperatures_celsius": {"gpu": 40.0 + index},
            "clock_observations_mhz": {
                "cpu": [2601.0],
                "gpu": [1575.0],
                "emc": [4266.0],
            },
            "throttle_observation": {"status": "clear", "signals": []},
        }
        for index, timestamp in enumerate(sample_times)
    ]
    joins = [
        {
            "schema_version": 1,
            "task_id": task["task_id"],
            "telemetry_join_status": "covered",
            "nearest_sample_before_index": 0,
            "nearest_sample_after_index": 3,
            "nearest_sample_before_gap_ns": 100_000_000,
            "nearest_sample_after_gap_ns": 100_000_000,
        }
        for task in schedule
        if task["role"] in {"timed", "correctness_replay"}
    ]
    intervals = [
        {
            "task_id": launch["task_id"],
            "started_at_monotonic_ns": launch["started_at_monotonic_ns"],
            "completed_at_monotonic_ns": launch[
                "completed_at_monotonic_ns"
            ],
        }
        for task, launch in zip(schedule, launches, strict=True)
        if task["role"] in {"timed", "correctness_replay"}
    ]
    write_bytes(root, "telemetry/samples-v4.jsonl", jsonl_bytes(samples))
    write_bytes(
        root, "telemetry/task-sample-joins-v4.jsonl", jsonl_bytes(joins)
    )
    write_bytes(
        root, "telemetry/task-intervals-v4.jsonl", jsonl_bytes(intervals)
    )
    write_bytes(root, "telemetry/tegrastats-v4.log", b"fixture telemetry\n")
    write_bytes(
        root,
        "telemetry/collector-identity-v4.json",
        json_bytes({"stable": True, "trusted_absolute_identity": True}),
    )
    artifacts = {
        "config": {
            "path": "artifacts/config/campaign-v4.json",
            "sha256": processor.sha256_file(
                root / "artifacts/config/campaign-v4.json"
            ),
            "bytes": (
                root / "artifacts/config/campaign-v4.json"
            ).stat().st_size,
        },
        "platform_profile": {
            "path": "artifacts/config/platform.json",
            "sha256": processor.sha256_file(
                root / "artifacts/config/platform.json"
            ),
            "bytes": (root / "artifacts/config/platform.json").stat().st_size,
        },
        "binary": {
            "path": "artifacts/bin/cuda_gate_bench",
            "sha256": processor.sha256_file(
                root / "artifacts/bin/cuda_gate_bench"
            ),
            "bytes": (root / "artifacts/bin/cuda_gate_bench").stat().st_size,
        },
        "sources": [
            {
                "path": relative,
                "sha256": processor.sha256_file(root / relative),
                "bytes": (root / relative).stat().st_size,
            }
            for relative in source_paths
        ],
        "runtime_dependencies": {
            "path": "artifacts/dependencies/runtime-dependencies.json",
            "sha256": processor.sha256_file(
                root
                / "artifacts/dependencies/runtime-dependencies.json"
            ),
            "status": "fixture",
            "libraries": 0,
        },
    }
    observations = {
        "timestamped_samples": 4,
        "expected_clock_coverage": {
            domain: {
                "samples": 4,
                "fraction": 1.0,
                "minimum_observed_mhz": value,
                "maximum_observed_mhz": value,
            }
            for domain, value in (
                ("cpu", 2601.0),
                ("gpu", 1575.0),
                ("emc", 4266.0),
            )
        },
        "clock_limit_coverage": {
            domain: {"samples": 4, "fraction": 1.0}
            for domain in ("cpu", "gpu", "emc")
        },
        "maximum_observed_gap_ms": 200.0,
        "minimum_thermal_trip_margin_celsius": 50.0,
        "explicit_throttle_samples": 0,
        "throttle_status_samples": 4,
        "throttle_status_coverage": 1.0,
        "joined_tasks": 20,
        "uncovered_tasks": 0,
    }
    hardware = {
        "qualification": "exploratory_only",
        "final": True,
        "reasons": ["fixture_exploratory"],
        "evaluate_claim_qualification_result": {
            "qualification": "exploratory_only",
            "final": True,
            "reasons": ["fixture_exploratory"],
            "operator_lock_asserted": True,
            "observations": observations,
        },
    }
    state_path = root / "environment/state-identity-v4.json"
    environment_path = root / "environment/environment-v4.json"
    telemetry_paths = {
        "raw_path": "telemetry/tegrastats-v4.log",
        "parsed_path": "telemetry/samples-v4.jsonl",
        "collector_identity_path": "telemetry/collector-identity-v4.json",
        "task_intervals_path": "telemetry/task-intervals-v4.jsonl",
        "task_joins_path": "telemetry/task-sample-joins-v4.jsonl",
    }
    manifest = {
        "schema_version": 1,
        "experiment": processor.EXPERIMENT,
        "execution_mode": "production_q22",
        "status": "sealed",
        "phase": "complete",
        "started_at_utc": "2026-07-26T00:00:00Z",
        "started_at_monotonic_ns": 1,
        "updated_at_utc": "2026-07-26T00:01:00Z",
        "updated_at_monotonic_ns": 2,
        "completed_at_utc": "2026-07-26T00:01:00Z",
        "completed_at_monotonic_ns": 3,
        "monotonic_clock": "CLOCK_MONOTONIC",
        "active_task_id": None,
        "failure": None,
        "artifacts": artifacts,
        "environment": {
            "path": "environment/environment-v4.json",
            "sha256": processor.sha256_file(environment_path),
            "bytes": environment_path.stat().st_size,
        },
        "preflight_input": {
            "supplied": False,
            "path": None,
            "source_path": None,
            "source_sha256": None,
            "sealed_sha256": None,
        },
        "preflight_validation": {
            "status": "missing",
            "accepted_type": None,
            "validation_reasons": ["clock_preflight_not_supplied"],
            "records_sha256": processor.value_digest([]),
        },
        "schedule": schedule,
        "schedule_sha256": processor.value_digest(schedule),
        "launch_timeout_seconds": 30.0,
        "launches": launches,
        "telemetry": {
            **telemetry_paths,
            "raw_sha256": processor.sha256_file(
                root / telemetry_paths["raw_path"]
            ),
            "parsed_sha256": processor.sha256_file(
                root / telemetry_paths["parsed_path"]
            ),
            "collector_identity_sha256": processor.sha256_file(
                root / telemetry_paths["collector_identity_path"]
            ),
            "samples": len(samples),
            "interval_ms": 200,
            "thermal_epoch": 0,
        },
        "campaign_validation": {
            "status": "PASS",
            "validated_timed_launches": 10,
            "validated_correctness_replays": 10,
            "provenance": {"device": "Mock NVIDIA Thor"},
            "dense_sparse_numerical_correctness": {
                "status": "validated",
                "all_accuracy_pass": True,
            },
        },
        "state_identity": {
            "path": "environment/state-identity-v4.json",
            "sha256": processor.sha256_file(state_path),
            "bytes": state_path.stat().st_size,
        },
        "hardware_telemetry_qualification": hardware,
        "source_cleanliness": {
            "status": "FAIL",
            "clean": False,
            "reasons": ["fixture_dirty"],
        },
        "promotion_decision": {
            "paper_promotion_eligible": False,
            "checks": {"source_clean": False},
            "reasons": ["source_clean"],
        },
        "run_inventory": None,
        "partial_file_inventory": [],
    }
    entries: list[dict] = []
    for root_name in processor.INVENTORIED_ROOTS:
        evidence_root = root / root_name
        if not evidence_root.is_dir():
            continue
        for path in sorted(
            item for item in evidence_root.rglob("*") if item.is_file()
        ):
            relative = path.relative_to(root).as_posix()
            payload = path.read_bytes()
            entries.append(
                {
                    "path": relative,
                    "sha256": processor.sha256_bytes(payload),
                    "bytes": len(payload),
                    "records": (
                        len(processor.decode_jsonl(payload, relative))
                        if path.suffix == ".jsonl"
                        else None
                    ),
                }
            )
    inventory = {
        "schema_version": 1,
        "experiment": processor.EXPERIMENT,
        "files": entries,
        "inventory_digest": processor.value_digest(entries),
        "inventoried_roots": list(processor.INVENTORIED_ROOTS),
    }
    inventory_payload = json_bytes(inventory)
    write_bytes(root, "run-inventory.json", inventory_payload)
    manifest["run_inventory"] = {
        "path": "run-inventory.json",
        "sha256": processor.sha256_bytes(inventory_payload),
        "inventory_digest": inventory["inventory_digest"],
        "files": len(entries),
    }
    write_bytes(root, "manifest.json", json_bytes(manifest))
    return manifest


def verifier_record() -> dict:
    return {
        "selection": "run_internal",
        "runner_path": "artifacts/scripts/run_diagonal_support_ab_v4.py",
        "runner_sha256": None,
        "invocation": (
            "python3 -B <frozen-v4-runner> --verify-run <sealed-run-dir>"
        ),
        "return_code": 0,
        "stdout_sha256": "0" * 64,
        "stderr_sha256": "0" * 64,
    }


def rehash_inventory_and_manifest(run_dir: pathlib.Path, relative: str) -> None:
    inventory_path = run_dir / "run-inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    target = run_dir / relative
    entry = next(item for item in inventory["files"] if item["path"] == relative)
    payload = target.read_bytes()
    entry["sha256"] = processor.sha256_bytes(payload)
    entry["bytes"] = len(payload)
    if target.suffix == ".jsonl":
        entry["records"] = len(processor.decode_jsonl(payload, relative))
    inventory["inventory_digest"] = processor.value_digest(inventory["files"])
    inventory_payload = json_bytes(inventory)
    inventory_path.write_bytes(inventory_payload)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_inventory"]["sha256"] = processor.sha256_bytes(
        inventory_payload
    )
    manifest["run_inventory"]["inventory_digest"] = inventory[
        "inventory_digest"
    ]
    manifest_path.write_bytes(json_bytes(manifest))


class DiagonalSupportAbV4ProcessorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(
            prefix="sparseq-v4-processor-"
        )
        self.root = pathlib.Path(self.temporary.name)
        self.run_dir = self.root / "sealed-q22"
        self.run_dir.mkdir()
        create_fixture(self.run_dir)
        self.verifier = verifier_record()
        self.verifier["runner_sha256"] = processor.sha256_file(
            self.run_dir / self.verifier["runner_path"]
        )
        self.verifier_patch = mock.patch.object(
            processor,
            "invoke_frozen_verifier",
            return_value=self.verifier,
        )
        self.verifier_patch.start()

    def tearDown(self) -> None:
        self.verifier_patch.stop()
        self.temporary.cleanup()

    def test_exhaustive_bootstrap_is_deterministic(self) -> None:
        first = processor.paired_bootstrap_geomean_ci([2.0] * 5)
        second = processor.paired_bootstrap_geomean_ci([2.0] * 5)
        self.assertEqual(first, second)
        self.assertEqual(first["resamples"], 3125)
        self.assertEqual(first["lower"], 2.0)
        self.assertEqual(first["upper"], 2.0)
        self.assertIsNone(first["random_seed"])

    def test_summary_statistics_scopes_and_qualification(self) -> None:
        first = processor.summarize(self.run_dir)
        second = processor.summarize(self.run_dir)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "PASS")
        self.assertEqual(first["domain"]["qubits"], 22)
        self.assertEqual(
            first["qualification"]["hardware_telemetry_qualification"],
            json.loads(
                (self.run_dir / "manifest.json").read_text()
            )["hardware_telemetry_qualification"],
        )
        for density in first["densities"]:
            self.assertEqual(len(density["blocks"]), 5)
            self.assertAlmostEqual(
                density["sparse_off_over_sparse_on"]["geometric_mean"],
                2.0,
            )
            self.assertAlmostEqual(
                density["dense_on_over_sparse_on"]["geometric_mean"],
                3.0,
            )
            self.assertEqual(
                density["sparse_off_over_sparse_on"][
                    "bootstrap_95_percent_ci"
                ]["resamples"],
                3125,
            )
            for block in density["blocks"]:
                for variant in processor.VARIANTS:
                    for backend in processor.BACKENDS:
                        latency = block["latency_ns"][variant][backend]
                        self.assertTrue(
                            {"p50", "p99", "p99_9"}.issubset(latency)
                        )
            memory = density["memory_and_work_evidence"]
            self.assertTrue(memory["cuda_mempool_excluded"])
            for context in memory["contexts"].values():
                self.assertFalse(
                    context["cuda_default_mempool_metrics"][
                        "backend_attributable"
                    ]
                )
                self.assertTrue(
                    context["cuda_default_mempool_metrics"][
                        "excluded_from_backend_memory_comparisons"
                    ]
                )
                capacities = context[
                    "backend_owned_requested_capacity_bytes"
                ]
                self.assertEqual(
                    capacities["current"]["scope"],
                    processor.MEMORY_SCOPE,
                )
                self.assertEqual(
                    capacities["peak"]["scope"], processor.MEMORY_SCOPE
                )
                self.assertTrue(
                    {"p50", "p99", "p99_9"}.issubset(
                        capacities["current"]
                    )
                )
        self.assertEqual(
            first["correctness"]["independent_replay_audit"][
                "differential_records"
            ],
            40,
        )
        self.assertEqual(first["telemetry"]["task_joins"]["covered"], 20)
        self.assertEqual(
            first["telemetry"]["derived_coverage_observations_verbatim"][
                "expected_clock_coverage"
            ]["gpu"]["fraction"],
            1.0,
        )

    def test_promotion_eligible_manifest_is_accepted_verbatim(self) -> None:
        path = self.run_dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["hardware_telemetry_qualification"]["qualification"] = (
            "claim_eligible"
        )
        manifest["hardware_telemetry_qualification"]["reasons"] = []
        manifest["source_cleanliness"] = {
            "status": "PASS",
            "clean": True,
            "reasons": [],
        }
        manifest["promotion_decision"] = {
            "paper_promotion_eligible": True,
            "checks": {
                "hardware_telemetry_claim_eligible": True,
                "source_clean": True,
            },
            "reasons": [],
        }
        path.write_bytes(json_bytes(manifest))
        result = processor.summarize(self.run_dir)
        self.assertTrue(
            result["qualification"]["promotion_decision"][
                "paper_promotion_eligible"
            ]
        )
        self.assertEqual(
            result["qualification"]["hardware_telemetry_qualification"][
                "qualification"
            ],
            "claim_eligible",
        )

    def test_q8_or_unsealed_run_is_rejected_after_verifier(self) -> None:
        path = self.run_dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["execution_mode"] = "smoke_q8"
        path.write_bytes(json_bytes(manifest))
        with self.assertRaisesRegex(
            processor.ProcessorError, "production_q22"
        ):
            processor.summarize(self.run_dir)
        processor.invoke_frozen_verifier.assert_called()

    def test_verifier_failure_happens_before_manifest_processing(self) -> None:
        (self.run_dir / "manifest.json").write_bytes(b"not-json\n")
        processor.invoke_frozen_verifier.side_effect = processor.ProcessorError(
            "frozen verifier failed first"
        )
        with self.assertRaisesRegex(
            processor.ProcessorError, "failed first"
        ):
            processor.summarize(self.run_dir)

    def test_inventory_tampering_is_rejected(self) -> None:
        target = self.run_dir / "raw/timed/block-00-on.jsonl"
        target.write_bytes(target.read_bytes() + b"{}\n")
        with self.assertRaisesRegex(
            processor.ProcessorError, "hash or size differs"
        ):
            processor.summarize(self.run_dir)

    def test_manifest_environment_and_telemetry_hashes_are_bound(self) -> None:
        for record, field, error in (
            ("environment", "sha256", "environment.*binding"),
            ("telemetry", "parsed_sha256", "telemetry.*hash binding"),
        ):
            with self.subTest(record=record):
                clone = self.root / f"manifest-hash-{record}"
                shutil.copytree(self.run_dir, clone)
                manifest_path = clone / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest[record][field] = "f" * 64
                manifest_path.write_bytes(json_bytes(manifest))
                with self.assertRaisesRegex(processor.ProcessorError, error):
                    processor.summarize(clone)

    def test_rehashed_memory_scope_or_mempool_attribution_is_rejected(
        self,
    ) -> None:
        for field, value, error in (
            (
                "current_allocated_bytes_scope",
                "cuda_pool_reserved_bytes",
                "current memory scope",
            ),
            (
                "cuda_default_mempool_metrics_emitted",
                True,
                "mempool attribution",
            ),
        ):
            with self.subTest(field=field):
                clone = self.root / f"tamper-{field}"
                shutil.copytree(self.run_dir, clone)
                relative = "raw/timed/block-00-on.jsonl"
                path = clone / relative
                rows = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                ]
                rows[0][field] = value
                path.write_bytes(jsonl_bytes(rows))
                rehash_inventory_and_manifest(clone, relative)
                with self.assertRaisesRegex(
                    processor.ProcessorError, error
                ):
                    processor.summarize(clone)

    def test_atomic_no_clobber_and_deterministic_regeneration(self) -> None:
        first = self.root / "processed-a.json"
        second = self.root / "processed-b.json"
        processor.write_summary(self.run_dir, first)
        processor.write_summary(self.run_dir, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        original = first.read_bytes()
        with self.assertRaisesRegex(
            processor.ProcessorError, "refusing to replace"
        ):
            processor.write_summary(self.run_dir, first)
        self.assertEqual(first.read_bytes(), original)
        with self.assertRaisesRegex(
            processor.ProcessorError, "inside the sealed run"
        ):
            processor.write_summary(
                self.run_dir, self.run_dir / "processed.json"
            )


if __name__ == "__main__":
    unittest.main()
