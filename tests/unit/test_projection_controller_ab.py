#!/usr/bin/env python3
"""Mutation tests for the projection-controller cross-campaign summary."""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import summarize_projection_controller_ab as summary  # noqa: E402


WORKLOADS = (
    ("favorable", "favorable_structured"),
    ("adverse", "adverse_dense"),
)
VARIANTS = (
    ("vendor_dense", "dense_cuquantum", "exact", 1.0),
    ("exact_sparse", "block_sparse_cuda", "exact", 1.0),
    ("f99_sparse", "block_sparse_budgeted_cuda", "f99", 0.99),
    ("f90_sparse", "block_sparse_budgeted_cuda", "f90", 0.90),
)
CAMPAIGNS = (
    ("legacy_fixed_retain", "legacy_fixed_retain", 0),
    ("fixed_scoped", "fixed_scoped", 0),
    ("mass_epoch_scoped_v1", "mass_epoch_scoped", 256),
    ("mass_epoch_scoped_v2", "mass_epoch_scoped", 256),
)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value) + b"\n")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh_hash_manifest(raw_dir: Path) -> None:
    entries = []
    for path in sorted(raw_dir.rglob("*")):
        if (
            path.is_file()
            and path.name != "raw-hash-manifest.json"
            and not path.name.endswith(".tmp")
        ):
            entries.append(
                {
                    "path": path.relative_to(raw_dir).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": file_sha256(path),
                }
            )
    write_json(
        raw_dir / "raw-hash-manifest.json",
        {
            "schema_version": 1,
            "algorithm": "sha256",
            "scope": "fixture",
            "files": entries,
            "aggregate_sha256": hashlib.sha256(
                canonical_bytes(entries)
            ).hexdigest(),
        },
    )


def mode_timing(label: str, workload: str) -> float:
    if label == "legacy_fixed_retain":
        return 80.0 if workload == "favorable" else 110.0
    if label == "fixed_scoped":
        return 70.0 if workload == "favorable" else 100.0
    if label == "mass_epoch_scoped_v1":
        return 65.0 if workload == "favorable" else 107.0
    if label == "mass_epoch_scoped_v2":
        return 60.0 if workload == "favorable" else 105.0
    raise AssertionError(label)


def mode_memory(label: str) -> tuple[int, int]:
    return {
        "legacy_fixed_retain": (1200, 1000),
        "fixed_scoped": (800, 700),
        "mass_epoch_scoped_v1": (760, 650),
        "mass_epoch_scoped_v2": (700, 600),
    }[label]


def counters(mode: str) -> dict[str, int]:
    values = {name: 0 for name in summary.ALL_COUNTERS}
    values.update(
        {
            "projection_points": 4,
            "mass_measurements": 4,
            "approximation_commits": 1,
            "approximately_deleted_blocks": 2,
            "exact_commits": 8,
            "no_prune_exact_commits": 3,
            "support_only_scans": 7,
            "structural_zero_witnessed_decisions": 5,
            "structural_zero_witness_payload_bytes_read": 4096,
            "pruning_payload_bytes_read": 8192,
            "pruning_payload_bytes_written": 2048,
            "device_compactions": 2,
            "device_radix_sorts": 1,
            "projection_workspace_peak_bytes": 64,
        }
    )
    if mode == "fixed_scoped":
        values["logical_publication_spare_bytes_retired"] = 256
        values["projection_workspace_retirements"] = 1
    elif mode == "mass_epoch_scoped":
        values.update(
            {
                "projection_points": 2,
                "mass_measurements": 2,
                "mass_epoch_opportunities": 8,
                "roi_preflight_vetoes": 2,
                "roi_evaluations": 2,
                "roi_admissions": 1,
                "roi_vetoes": 1,
                "roi_predicted_avoided_block_gate_uses": 512,
                "roi_proposed_approximately_deleted_blocks": 2,
                "logical_publication_spare_bytes_retired": 256,
                "projection_workspace_retirements": 1,
            }
        )
    return values


def make_item(
    *,
    campaign_label: str,
    mode: str,
    threshold: int,
    workload: str,
    variant_id: str,
    backend: str,
    contract: str,
    target: float,
    repetition: int | None,
    role: str,
) -> dict[str, Any]:
    effective_seed = 100 if workload == "favorable" else 200
    pair_id = f"pair-{workload}-{repetition}"
    accuracy_cell = f"accuracy-{workload}-{variant_id}"
    circuit_digest = f"sha256:circuit-{workload}"
    if backend == "dense_cuquantum":
        elapsed = 100.0
        peak, persistent = 1000, 800
    elif backend == "block_sparse_cuda":
        elapsed = 125.0
        peak, persistent = 1100, 900
    else:
        elapsed = mode_timing(campaign_label, workload)
        peak, persistent = mode_memory(campaign_label)
    achieved = 1.0 if contract == "exact" else min(1.0, target + 0.005)
    metric_values: dict[str, Any] = {
        "elapsed_ns": elapsed,
        "peak_allocated_bytes": peak,
        "persistent_allocated_bytes": persistent,
        "approximately_deleted_blocks": (
            2 if backend == "block_sparse_budgeted_cuda" else 0
        ),
    }
    if role == "correctness_replay":
        metric_values.update(
            {
                "achieved_squared_fidelity": achieved,
                "relative_l2": 0.0 if contract == "exact" else 0.01,
                "norm_drift": 0.0,
                "final_state_semantic_digest": (
                    f"sha256:final-{variant_id}"
                    if contract == "exact"
                    else f"sha256:approx-{campaign_label}-{variant_id}"
                ),
            }
        )
    policy = None
    policy_digest = None
    cuda_counters = None
    if backend == "block_sparse_budgeted_cuda":
        policy = {
            "minimum_retained_mass": 0.0,
            "approximation_interval": 8,
            "block_bits": 8,
            "precision": "fp64",
            "wire_layout": "identity",
            "numerical_contract": "accumulated-v1",
            "budgeted_signed_monomial_fast_path": True,
            "budgeted_support_only_fast_path": True,
            "gate_scratch_reuse": True,
            "gate_scratch_reuse_effective": False,
            "budgeted_projection_mode": mode,
            "minimum_avoided_block_gate_uses": threshold,
            "projection_opportunities": (
                [{"gate": 4, "horizon": 8}]
                if mode == "mass_epoch_scoped"
                else []
            ),
        }
        policy_digest = f"policy:{mode}:{threshold}"
        cuda_counters = counters(mode)
    record = {
        "status": "PASS",
        "backend": backend,
        "benchmark": workload,
        "precision": "fp64",
        "qubits": 12,
        "block_bits": 8,
        "seed": effective_seed,
        "wire_layout": "identity",
        "gate_schedule": "identity",
        "numerical_contract": "accumulated-v1",
        "accuracy_contract_id": contract,
        "accuracy_contract_target_squared_fidelity": target,
        "circuit_semantic_digest": circuit_digest,
        "execution_circuit_semantic_digest": circuit_digest,
        "scheduled_logical_circuit_digest": f"fnv:{workload}",
        "gates_applied": 16,
        "git_sha": "fixture-git",
        "build_flags": (
            "fixture-build-v1"
            if campaign_label == "mass_epoch_scoped_v1"
            else "fixture-build-v2"
        ),
        "compiled_cuda_architectures": "110",
        "cuda_runtime_version": 13000,
        "cuquantum_version": "fixture-cuquantum",
        "structural_false_zero_events": 0,
        "accuracy_validated": role == "correctness_replay",
        "relative_l2_tolerance": 1.0e-12,
        "norm_drift_tolerance": 1.0e-12,
        "approximation_policy_name": (
            "retained-mass"
            if backend == "block_sparse_budgeted_cuda"
            else None
        ),
        "approximation_policy_config": policy,
        "approximation_policy_digest": policy_digest,
        "cuda_budgeted_pruning_counters": cuda_counters,
    }
    common = {
        "schema_version": 1,
        "accuracy_cell_id": accuracy_cell,
        "semantic_cell_id": f"semantic-{workload}",
        "workload": workload,
        "instance_seed": 7,
        "effective_seed": effective_seed,
        "variant": variant_id,
        "block_bits": 8,
        "role": role,
        "record": record,
        "metrics": metric_values,
    }
    if role == "timed":
        return {
            **common,
            "task_id": f"task-{workload}-{variant_id}-{repetition}",
            "pair_id": pair_id,
            "phase": "measured",
            "repetition": repetition,
            "thermal_block": 0,
        }
    return {
        **common,
        "replay_id": f"replay-{workload}-{variant_id}",
        "pair_id": None,
        "phase": None,
        "repetition": None,
        "thermal_block": None,
    }


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


class ProjectionControllerAbTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config_path = self.root / "frontier.json"
        write_json(
            self.config_path,
            {
                "schema_version": 1,
                "experiment": "jetson-fidelity-frontier",
                "workloads": [
                    {
                        "id": identifier,
                        "workload_origin": "fixture",
                        "sparsity_regime": regime,
                    }
                    for identifier, regime in WORKLOADS
                ],
                "variants": [
                    {
                        "id": identifier,
                        "backend": backend,
                        "accuracy_contract": contract,
                        "target_squared_fidelity": target,
                    }
                    for identifier, backend, contract, target in VARIANTS
                ],
            },
        )
        self.raw_dirs: dict[str, Path] = {}
        self.processed_paths: dict[str, Path] = {}
        for label, mode, threshold in CAMPAIGNS:
            self.raw_dirs[label] = self._write_campaign(
                label, mode, threshold
            )
            self.processed_paths[label] = self._write_processed(
                label, mode, threshold
            )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _write_campaign(
        self, label: str, mode: str, threshold: int
    ) -> Path:
        raw_dir = self.root / label
        timed = []
        correctness = []
        for workload, _ in WORKLOADS:
            for repetition in range(2):
                for variant_id, backend, contract, target in VARIANTS:
                    timed.append(
                        make_item(
                            campaign_label=label,
                            mode=mode,
                            threshold=threshold,
                            workload=workload,
                            variant_id=variant_id,
                            backend=backend,
                            contract=contract,
                            target=target,
                            repetition=repetition,
                            role="timed",
                        )
                    )
            for variant_id, backend, contract, target in VARIANTS:
                correctness.append(
                    make_item(
                        campaign_label=label,
                        mode=mode,
                        threshold=threshold,
                        workload=workload,
                        variant_id=variant_id,
                        backend=backend,
                        contract=contract,
                        target=target,
                        repetition=None,
                        role="correctness_replay",
                    )
                )
        source_hash = file_sha256(self.config_path)
        effective = {
            "schema_version": 1,
            "experiment": "jetson-fidelity-frontier",
            "source_config_sha256": source_hash,
            "budgeted_projection_mode": mode,
            "minimum_avoided_block_gate_uses": threshold,
            "instance_seeds": [7],
            "thermal_blocks": [0],
            "measured_repetitions": 2,
            "production": False,
        }
        write_json(raw_dir / "effective-config.json", effective)
        write_json(
            raw_dir / "provenance.json",
            {
                "schema_version": 1,
                "experiment": "jetson-fidelity-frontier",
                "source_config_sha256": source_hash,
                "runner_sha256": (
                    "1" * 64
                    if label == "mass_epoch_scoped_v1"
                    else "2" * 64
                ),
            },
        )
        manifest = {
            "schema_version": 1,
            "experiment": "jetson-fidelity-frontier",
            "status": "complete",
            "qualification": "exploratory_only",
            "production": False,
            "source_config_sha256": source_hash,
            "effective_config_sha256": file_sha256(
                raw_dir / "effective-config.json"
            ),
            "budgeted_projection_mode": mode,
            "minimum_avoided_block_gate_uses": threshold,
            "instance_seeds": [7],
            "thermal_blocks": [0],
            "measured_repetitions": 2,
            "timed_records": len(timed),
            "correctness_records": len(correctness),
            "failure_records": 0,
        }
        write_json(raw_dir / "manifest.json", manifest)
        write_json(
            raw_dir / "records.json",
            {
                "schema_version": 1,
                "timed": timed,
                "correctness_replay": correctness,
            },
        )
        refresh_hash_manifest(raw_dir)
        return raw_dir

    def _write_processed(
        self, label: str, mode: str, threshold: int
    ) -> Path:
        raw_dir = self.raw_dirs[label]
        records = json.loads(
            (raw_dir / "records.json").read_text(encoding="utf-8")
        )
        pairs: dict[str, dict[str, dict[str, Any]]] = {}
        for item in records["timed"]:
            pairs.setdefault(item["pair_id"], {})[item["variant"]] = item
        groups = []
        negatives = {
            "slowdowns": [],
            "peak_memory_regressions": [],
            "persistent_memory_regressions": [],
            "no_approximate_deletion": [],
            "dominated_points": [],
        }
        for workload, _ in WORKLOADS:
            for variant_id, _backend, contract, _target in VARIANTS:
                observations = [
                    pair[variant_id]
                    for pair in pairs.values()
                    if pair[variant_id]["workload"] == workload
                ]
                speed = [
                    pairs[item["pair_id"]]["vendor_dense"]["metrics"][
                        "elapsed_ns"
                    ]
                    / item["metrics"]["elapsed_ns"]
                    for item in observations
                ]
                peak = [
                    pairs[item["pair_id"]]["vendor_dense"]["metrics"][
                        "peak_allocated_bytes"
                    ]
                    / item["metrics"]["peak_allocated_bytes"]
                    for item in observations
                ]
                persistent = [
                    pairs[item["pair_id"]]["vendor_dense"]["metrics"][
                        "persistent_allocated_bytes"
                    ]
                    / item["metrics"]["persistent_allocated_bytes"]
                    for item in observations
                ]
                point = {
                    "workload": workload,
                    "variant": variant_id,
                    "vendor_speedup_geomean": geomean(speed),
                    "peak_memory_reduction_geomean": geomean(peak),
                    "persistent_memory_reduction_geomean": geomean(
                        persistent
                    ),
                }
                groups.append(point)
                if point["vendor_speedup_geomean"] < 1.0:
                    negatives["slowdowns"].append(point)
                if point["peak_memory_reduction_geomean"] < 1.0:
                    negatives["peak_memory_regressions"].append(point)
                if point["persistent_memory_reduction_geomean"] < 1.0:
                    negatives[
                        "persistent_memory_regressions"
                    ].append(point)
                deleted = sum(
                    item["metrics"]["approximately_deleted_blocks"]
                    for item in observations
                )
                if contract != "exact" and deleted == 0:
                    negatives["no_approximate_deletion"].append(point)
        raw_hash = json.loads(
            (raw_dir / "raw-hash-manifest.json").read_text(encoding="utf-8")
        )["aggregate_sha256"]
        processed = {
            "schema_version": 1,
            "experiment": "jetson-fidelity-frontier",
            "status": "PASS",
            "claim_qualification": "exploratory_only",
            "source_config_sha256": file_sha256(self.config_path),
            "budgeted_projection_mode": mode,
            "minimum_avoided_block_gate_uses": threshold,
            "raw_hash_aggregate_sha256": raw_hash,
            "timed_records": len(records["timed"]),
            "correctness_records": len(records["correctness_replay"]),
            "paired_cells": len(pairs),
            "groups": groups,
            "negative_results_preserved": negatives,
            "failure_records_preserved": [],
        }
        path = self.root / f"{label}-processed.json"
        write_json(path, processed)
        return path

    def _paths(
        self, *, processed: bool = False, include_v2: bool = True
    ) -> dict[str, list[Path]]:
        labels = [value[0] for value in CAMPAIGNS]
        if not include_v2:
            labels = labels[:2] + ["mass_epoch_scoped_v1"]
        return {
            label: (
                [self.raw_dirs[label], self.processed_paths[label]]
                if processed
                else [self.raw_dirs[label]]
            )
            for label in labels
        }

    def _mutate_records(
        self, label: str, mutation: Callable[[dict[str, Any]], None]
    ) -> None:
        path = self.raw_dirs[label] / "records.json"
        records = json.loads(path.read_text(encoding="utf-8"))
        mutation(records)
        write_json(path, records)
        refresh_hash_manifest(self.raw_dirs[label])

    def test_four_campaign_summary_pairs_v1_v2_and_preserves_negatives(
        self,
    ) -> None:
        result = summary.summarize(
            mode_paths=self._paths(), config_path=self.config_path
        )
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["budgeted_cells"], 4)
        comparisons = result["overall_geometric_means"]["favorable"][
            "paired_mode_comparisons"
        ]
        self.assertIn(
            "mass_epoch_scoped_v2_vs_mass_epoch_scoped_v1", comparisons
        )
        self.assertIn(
            "mass_epoch_scoped_v2_vs_legacy_fixed_retain", comparisons
        )
        self.assertAlmostEqual(
            comparisons[
                "mass_epoch_scoped_v2_vs_mass_epoch_scoped_v1"
            ]["candidate_speedup_vs_baseline"]["geometric_mean"],
            65.0 / 60.0,
        )
        self.assertGreater(
            len(
                result["negative_results_preserved"][
                    "slowdowns_vs_dense"
                ]
            ),
            0,
        )
        self.assertEqual(result["promotion_gates"]["decision"], "HOLD")
        self.assertFalse(
            result["promotion_gates"]["checks"][
                "production_thermal_evidence_qualified"
            ]
        )
        combined = result["campaign_counter_totals"][
            "mass_epoch_scoped_v2"
        ]["combined"]
        self.assertEqual(combined["roi_admissions"], 12)
        self.assertEqual(combined["structural_false_zero_vetoes"], 0)

    def test_processed_summaries_are_hash_bound_and_recomputed(self) -> None:
        result = summary.summarize(
            mode_paths=self._paths(processed=True),
            config_path=self.config_path,
        )
        for source in result["campaigns"].values():
            self.assertIsNotNone(source["processed_summary"])
            self.assertEqual(len(source["processed_summary"]["sha256"]), 64)

    def test_processed_only_input_is_rejected_without_invented_pairs(
        self,
    ) -> None:
        paths = self._paths(include_v2=False)
        paths["legacy_fixed_retain"] = [
            self.processed_paths["legacy_fixed_retain"]
        ]
        with self.assertRaisesRegex(ValueError, "raw directory is required"):
            summary.summarize(
                mode_paths=paths, config_path=self.config_path
            )

    def test_source_config_mutation_is_rejected_even_with_fresh_raw_hash(
        self,
    ) -> None:
        path = (
            self.raw_dirs["fixed_scoped"] / "effective-config.json"
        )
        effective = json.loads(path.read_text(encoding="utf-8"))
        effective["source_config_sha256"] = "0" * 64
        write_json(path, effective)
        refresh_hash_manifest(self.raw_dirs["fixed_scoped"])
        with self.assertRaisesRegex(ValueError, "source hash differs"):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_threshold_mutation_is_rejected(self) -> None:
        def mutation(records: dict[str, Any]) -> None:
            record = next(
                item["record"]
                for item in records["timed"]
                if item["variant"] == "f99_sparse"
            )
            record["approximation_policy_config"][
                "minimum_avoided_block_gate_uses"
            ] = 255

        self._mutate_records("mass_epoch_scoped_v2", mutation)
        with self.assertRaisesRegex(ValueError, "threshold is not bound"):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_missing_negative_cell_is_rejected(self) -> None:
        def mutation(records: dict[str, Any]) -> None:
            del records["timed"][0]

        self._mutate_records("legacy_fixed_retain", mutation)
        manifest_path = (
            self.raw_dirs["legacy_fixed_retain"] / "manifest.json"
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["timed_records"] -= 1
        write_json(manifest_path, manifest)
        refresh_hash_manifest(self.raw_dirs["legacy_fixed_retain"])
        with self.assertRaisesRegex(ValueError, "omits a variant"):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_false_zero_mutation_is_rejected(self) -> None:
        def false_zero(records: dict[str, Any]) -> None:
            records["timed"][0]["record"][
                "structural_false_zero_events"
            ] = 1

        self._mutate_records("fixed_scoped", false_zero)
        with self.assertRaisesRegex(ValueError, "false-zero event observed"):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_exact_fidelity_mutation_is_rejected(self) -> None:
        def fidelity(records: dict[str, Any]) -> None:
            exact = next(
                item
                for item in records["correctness_replay"]
                if item["variant"] == "exact_sparse"
            )
            exact["metrics"]["achieved_squared_fidelity"] = 0.999

        self._mutate_records("fixed_scoped", fidelity)
        with self.assertRaisesRegex(ValueError, "fidelity contract"):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_noncontroller_policy_mutation_is_rejected(self) -> None:
        def mutation(records: dict[str, Any]) -> None:
            for role in ("timed", "correctness_replay"):
                for item in records[role]:
                    if item["variant"] in {"f99_sparse", "f90_sparse"}:
                        item["record"]["approximation_policy_config"][
                            "approximation_interval"
                        ] = 16

        self._mutate_records("mass_epoch_scoped_v2", mutation)
        with self.assertRaisesRegex(
            ValueError, "non-controller policy fields differ"
        ):
            summary.summarize(
                mode_paths=self._paths(), config_path=self.config_path
            )

    def test_processed_raw_aggregate_mutation_is_rejected(self) -> None:
        path = self.processed_paths["mass_epoch_scoped_v2"]
        processed = json.loads(path.read_text(encoding="utf-8"))
        processed["raw_hash_aggregate_sha256"] = "f" * 64
        write_json(path, processed)
        with self.assertRaisesRegex(ValueError, "not bound to raw evidence"):
            summary.summarize(
                mode_paths=self._paths(processed=True),
                config_path=self.config_path,
            )


if __name__ == "__main__":
    unittest.main()
