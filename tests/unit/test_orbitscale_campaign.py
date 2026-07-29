#!/usr/bin/env python3
"""Hermetic tests for the OrbitScale Jetson campaign and summarizer."""

from __future__ import annotations

import csv
import copy
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPOSITORY_ROOT / "configs/experiments/orbitscale-jetson.json"


def load_script(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, REPOSITORY_ROOT / relative)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {relative}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = load_script(
    "run_orbitscale_jetson",
    "scripts/run_orbitscale_jetson.py",
)
summarizer = load_script(
    "orbitscale_campaign_summarizer",
    "scripts/summarize_orbitscale_jetson.py",
)


FAKE_BINARY = r"""#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys

name = Path(sys.argv[0]).name

if name == "ctest":
    print("100% tests passed, 0 tests failed out of 9")
    raise SystemExit(0)

power = os.environ.get("SPARSEQ_POWER_PROFILE", "UNSPECIFIED")
if name == "cuda_gate_bench":
    print(json.dumps({
        "schema_version": 1,
        "record_type": "cuda_gate_raw",
        "power_profile": power,
        "cuda_event_region_ns": 10.0,
        "metadata_program_append_ns": 2.0,
        "metadata_program_boundary_ns": 3.0,
        "directory_elapsed_ns": 4.0,
        "measured_controller_time_ns": 5.0,
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(0)

if name == "cuda_custatevec_conversion_bench":
    print(json.dumps({
        "schema_version": 1,
        "record_type": "cuda_custatevec_conversion_raw",
        "power_profile": power,
        "state_digest_verified": True,
        "elapsed_ns": 20.0,
        "estimated_transfer_bytes": 64,
        "sparse_peak_allocated_bytes": 32,
        "dense_peak_allocated_bytes": 64,
        "host_staging_bytes": 16,
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(0)

if name == "orbitscale_mechanism_bench":
    args = {}
    index = 1
    while index < len(sys.argv):
        key = sys.argv[index]
        if key == "--allow-no-fallback":
            args[key] = True
            index += 1
        else:
            args[key] = sys.argv[index + 1]
            index += 2
    repetitions = int(args["--repetitions"])
    gate_count = int(args["--depth"])
    policies = (
        "dense_static_range_partition",
        "static_sparse_owner",
        "full_replica_sparse",
        "topology_blind_active_routing",
        "certified_orbit_ownership",
        "sparse_to_dense_fallback",
    )
    common = {
        "schema_name": "sparseq.orbitscale.mechanism_bench.v1",
        "schema_version": 1,
        "power_profile": power,
        "timing_scope": "local_cpu_only",
        "network_timing_scope": "not_measured",
        "traffic_scope": "virtual_semantic_state_bytes_and_messages",
        "exactness_pass": True,
        "support_mismatch_count": 0,
        "semantic_violation_count": 0,
        "warmup_repetitions": int(args["--warmups"]),
        "measured_repetitions": repetitions,
        "circuit_gate_count": gate_count,
    }
    for sample in range(repetitions):
        for gate in range(gate_count):
            row = {
                **common,
                "record_type": "virtual_rank_epoch",
                "sample_index": sample,
                "epoch_index": gate,
                "epoch_wall_time_ns": 3,
                "exact_orbit_kernel_sum_ns": 1,
                "residual_local_ownership_directory_protocol_time_ns": 2,
                "committed_directory_snapshot_time_ns": 1,
                "committed_directory_entry_count": 1,
                "committed_view_validation_time_ns": 1,
                "output_active_blocks": 1,
                "timing_decomposition_pass": True,
                "committed_view_valid": True,
                "fault_detection_count": 0,
            }
            print(json.dumps(row, sort_keys=True, separators=(",", ":")))
        for policy in policies:
            row = {
                **common,
                "record_type": "policy_controller_replay",
                "sample_index": sample,
                "policy": policy,
                "replay_wall_time_ns": 4,
            }
            print(json.dumps(row, sort_keys=True, separators=(",", ":")))
        for gate in range(gate_count):
            conversion = 1 if gate == 0 else 0
            row = {
                **common,
                "record_type": "adaptive_lifecycle",
                "sample_index": sample,
                "gate_index": gate,
                "gate_wall_time_ns": 3,
                "controller_time_ns": 1,
                "conversion_time_ns": conversion,
                "residual_gate_execution_time_ns": 2 - conversion,
                "timing_decomposition_pass": True,
                "conversion_attempted": gate == 0,
                "conversion_succeeded": gate == 0,
                "conversion_failure": "none",
                "conversion_bytes": 64 if gate == 0 else 0,
                "simultaneous_sparse_dense_resident_bytes":
                    96 if gate == 0 else 0,
                "conversion_process_peak_bytes": 128 if gate == 0 else 0,
            }
            print(json.dumps(row, sort_keys=True, separators=(",", ":")))
    raise SystemExit(0)

if "--describe-schema" in sys.argv:
    print(json.dumps({
        "schema_name": "sparseq.orbitscale.policy_epoch.v2",
        "schema_version": 2,
        "rows_per_epoch": 6,
        "network_timing_scope": "not_measured",
    }, sort_keys=True, separators=(",", ":")))
    raise SystemExit(0)

options = {}
index = 1
while index < len(sys.argv):
    key = sys.argv[index]
    if not key.startswith("--") or index + 1 >= len(sys.argv):
        raise SystemExit(3)
    options[key] = sys.argv[index + 1]
    index += 2

def coefficient_digest(horizon, topology):
    value = 14695981039346656037
    def add_bytes(content):
        nonlocal value
        for byte in content:
            value ^= byte
            value = (value * 1099511628211) & ((1 << 64) - 1)
    def add_uint64(number):
        add_bytes(int(number).to_bytes(8, "little"))
    def add_string(content):
        encoded = content.encode("utf-8")
        add_uint64(len(encoded))
        add_bytes(encoded)
    add_string("orbitscale-policy-coefficients-v2")
    add_uint64(horizon)
    add_uint64({
        "uniform": 0,
        "ring": 1,
        "two_group_hierarchical": 2,
    }[topology])
    for flag in (
        "--uniform-remote-distance-cost",
        "--ring-hop-distance-cost",
        "--hierarchy-intra-group-distance-cost",
        "--hierarchy-inter-group-distance-cost",
        "--fallback-density-guard-enabled",
        "--fallback-density-numerator",
        "--fallback-density-denominator",
        "--fallback-routed-byte-weight",
        "--fallback-message-weight",
        "--fallback-migration-byte-weight",
        "--fallback-rank-imbalance-weight",
        "--fallback-metadata-byte-weight",
        "--fallback-conversion-byte-weight",
        "--fallback-minimum-savings",
        "--metadata-bytes-per-block",
        "--metadata-bytes-per-orbit",
        "--controller-base-time-ns",
        "--controller-time-per-orbit-ns",
        "--controller-time-per-lookahead-orbit-ns",
    ):
        raw = options[flag]
        add_uint64(1 if raw == "true" else 0 if raw == "false" else int(raw))
    return "fnv1a64-orbitscale-policy-coefficients-v2:" + format(
        value, "016x"
    )

def bind_matrix_cell_identity(domain, base, topology, horizon):
    value = 14695981039346656037
    def add_bytes(content):
        nonlocal value
        for byte in content:
            value ^= byte
            value = (value * 1099511628211) & ((1 << 64) - 1)
    def add_uint64(number):
        add_bytes(int(number).to_bytes(8, "little"))
    def add_string(content):
        encoded = content.encode("utf-8")
        add_uint64(len(encoded))
        add_bytes(encoded)
    add_string(domain)
    add_string(base)
    add_string(topology)
    add_uint64(horizon)
    return "fnv1a64-orbitscale-matrix-cell-v2:" + format(value, "016x")

policies = (
    "dense_static_range_partition",
    "static_sparse_owner",
    "full_replica_sparse",
    "topology_blind_active_routing",
    "certified_orbit_ownership",
    "sparse_to_dense_fallback",
)
topologies = options["--topologies"].split(",")
horizons = [int(value) for value in options["--controller-horizons"].split(",")]
workload = options["--workload"]
ranks = int(options["--ranks"])
qubits = int(options["--qubits"])
block_bits = int(options["--block-bits"])
seed = int(options["--seed"])
logical_blocks = 1 << (qubits - block_bits)
native_block_bytes = (1 << block_bits) * (
    8 if options["--precision"] == "fp32" else 16
)
if workload == "qft-seeded":
    epoch_count = (
        qubits * (qubits + 1) // 2
        + qubits // 2
        + (seed & ((1 << qubits) - 1)).bit_count()
    )
elif workload == "qaoa-ring":
    layers = int(options["--depth"])
    epoch_count = qubits + layers * 4 * qubits
else:
    epoch_count = int(options["--depth"])

def predicted(prefix, routed, messages, migration, imbalance, metadata,
              conversion):
    values = {
        "routed_bytes": routed,
        "messages": messages,
        "migration_bytes": migration,
        "rank_imbalance_units": imbalance,
        "metadata_bytes": metadata,
        "conversion_bytes": conversion,
        "routed_cost": routed,
        "message_cost": messages,
        "migration_cost": migration,
        "rank_imbalance_cost": imbalance,
        "metadata_cost": metadata,
        "conversion_cost": conversion,
    }
    values["total_cost"] = sum(
        values[field] for field in (
            "routed_cost", "message_cost", "migration_cost",
            "rank_imbalance_cost", "metadata_cost", "conversion_cost"
        )
    )
    return {prefix + "_" + field: value for field, value in values.items()}

for topology in topologies:
    for horizon in horizons:
        matrix = len(topologies) > 1 or len(horizons) > 1
        run_id = options["--run-id"]
        config_digest = options["--config-digest"]
        if matrix:
            run_id = bind_matrix_cell_identity(
                "orbitscale-user-run-matrix-cell-v2",
                run_id,
                topology,
                horizon,
            )
            config_digest = bind_matrix_cell_identity(
                "orbitscale-user-config-matrix-cell-v2",
                config_digest,
                topology,
                horizon,
            )
        for epoch in range(epoch_count):
            for policy in policies:
                routed = 0
                migration = 0
                replica = 0
                conversion = 0
                dense_equivalent = 100
                if policy == "dense_static_range_partition":
                    routed = 100
                elif policy == "full_replica_sparse":
                    replica = 100
                elif policy == "topology_blind_active_routing":
                    routed = 30
                elif policy == "certified_orbit_ownership":
                    routed = 10
                    migration = 10

                is_qft_fallback = (
                    workload == "qft-seeded"
                    and policy == "sparse_to_dense_fallback"
                )
                converted = is_qft_fallback and epoch == 0
                dense_before = is_qft_fallback and epoch > 0
                dense_after = is_qft_fallback
                input_active_blocks = (
                    logical_blocks if is_qft_fallback else 1
                )
                sparse_representation_bytes = (
                    input_active_blocks * native_block_bytes
                    + input_active_blocks * 32
                    + 32
                )
                dense_representation_bytes = (
                    logical_blocks * native_block_bytes
                )
                if converted:
                    conversion = 20
                communication = routed + migration + replica + conversion
                metadata = 5
                row = {
                    "schema_version": 2,
                    "schema_name": "sparseq.orbitscale.policy_epoch.v2",
                    "schema_digest": "fake-schema-v2",
                    "evidence_digest":
                        "fake-evidence-v2:" + topology + ":" + str(horizon),
                    "run_id": run_id,
                    "source_digest": options["--source-digest"],
                    "build_digest": options["--build-digest"],
                    "binary_digest": options["--binary-digest"],
                    "config_digest": config_digest,
                    "circuit_digest": "fake-circuit-" + workload,
                    "semantic_trace_digest": "fake-semantic-" + workload,
                    "workload_name": workload,
                    "seed": int(options["--seed"]),
                    "precision": options["--precision"],
                    "num_qubits": int(options["--qubits"]),
                    "block_bits": int(options["--block-bits"]),
                    "virtual_rank_count": ranks,
                    "topology_digest": topology,
                    "controller_horizon": horizon,
                    "controller_version":
                        options["--controller-version"] + "|fake",
                    "coefficient_digest":
                        coefficient_digest(horizon, topology),
                    "uniform_remote_distance_cost": 1,
                    "ring_hop_distance_cost": 1,
                    "hierarchy_intra_group_distance_cost": 1,
                    "hierarchy_inter_group_distance_cost": 4,
                    "fallback_density_guard_enabled": True,
                    "fallback_density_numerator": 1,
                    "fallback_density_denominator": 2,
                    "fallback_routed_byte_weight": 1,
                    "fallback_message_weight": 1,
                    "fallback_migration_byte_weight": 1,
                    "fallback_rank_imbalance_weight": 1,
                    "fallback_metadata_byte_weight": 1,
                    "fallback_conversion_byte_weight": 1,
                    "fallback_minimum_savings": 1,
                    "metadata_bytes_per_block": 32,
                    "metadata_bytes_per_orbit": 32,
                    "controller_base_time_ns": 1,
                    "controller_time_per_orbit_ns": 1,
                    "controller_time_per_lookahead_orbit_ns": 1,
                    "timing_scope": "excluded_deterministic_zero",
                    "policy": policy,
                    "epoch_index": epoch,
                    "input_generation": epoch,
                    "output_generation": epoch + 1,
                    "controller_decision": (
                        "convert_sparse_to_dense" if converted
                        else "continue_dense_suffix" if dense_before
                        else "continue_sparse"
                    ),
                    "controller_reason": "fake_typed_cost_decision",
                    "dense_before": dense_before,
                    "dense_after": dense_after,
                    "converted_to_dense": converted,
                    "fallback_epoch": 0 if is_qft_fallback else None,
                    "fallback_generation": 0 if is_qft_fallback else None,
                    "external_target_mask": 1,
                    "policy_routed_bytes": routed,
                    "policy_migration_bytes": migration,
                    "policy_replica_bytes": replica,
                    "sparse_to_dense_conversion_bytes": conversion,
                    "dense_static_equivalent_bytes": dense_equivalent,
                    "policy_message_count": 1 if communication else 0,
                    "policy_migration_count": 1 if migration else 0,
                    "metadata_bytes": metadata,
                    "rank_imbalance_time_ns": 0,
                    "local_kernel_time_ns": 0,
                    "controller_time_ns": 1,
                    "communication_bytes": communication,
                    "total_charged_bytes": communication + metadata,
                    "total_charged_time_ns": 1,
                    "sparse_to_dense_simultaneous_peak_bytes":
                        40 if converted else 0,
                    "input_active_blocks": input_active_blocks,
                    "output_active_blocks": input_active_blocks,
                    "support_created_blocks": 0,
                    "support_deleted_blocks": 0,
                    "support_churn_blocks": 0,
                    "complete_orbit_count": 1,
                    "complete_orbit_members": 2,
                    "nonempty_input_members": 1,
                    "cross_owner_orbits": 1,
                    "cross_owner_input_members": 1,
                    "relative_l2": 0.0,
                    "max_absolute_error": 0.0,
                    "squared_fidelity": 1.0,
                    "support_mismatch_count": 0,
                    "exactness_pass": True,
                    "fallback_density_guard_passed": True,
                    "fallback_sparse_candidate_owner_ranks": [0],
                    "fallback_sparse_epochs_considered": 1,
                    "fallback_dense_epochs_considered": 1,
                    "fallback_sparse_representation_bytes":
                        sparse_representation_bytes,
                    "fallback_dense_representation_bytes":
                        dense_representation_bytes,
                    "predicted_fallback_savings": 50 if converted else 0,
                }
                for field in (
                    "delayed_messages",
                    "deduplicated_routes",
                    "deduplicated_execution_requests",
                    "deduplicated_acknowledgements",
                    "rejected_phase_messages",
                    "rejected_stale_messages",
                    "rejected_wrong_version_messages",
                    "rejected_checksum_messages",
                    "rejected_wrong_block_messages",
                    "rejected_incomplete_directory_lookups",
                    "rejected_support_directory_mismatches",
                    "retryable_aborts",
                    "migration_retries",
                    "false_zero_violations",
                    "duplicate_kernel_invocations",
                    "double_execution_violations",
                    "accepted_stale_messages",
                    "accepted_wrong_version_messages",
                    "lost_updates",
                    "authoritative_owner_conflicts",
                    "present_without_owner",
                    "unfenced_stale_writes",
                    "partial_epoch_publications",
                    "support_directory_digest_mismatches",
                    "absent_payload_objects",
                    "absent_directory_entries",
                ):
                    row[field] = 0
                if policy == "sparse_to_dense_fallback" and not dense_before:
                    if converted:
                        row["fallback_reason"] = (
                            "sparse_representation_not_smaller"
                        )
                        row.update(predicted(
                            "predicted_sparse_current_cost",
                            100, 0, 0, 0, 0, 0
                        ))
                        row.update(predicted(
                            "predicted_dense_suffix_cost",
                            0, 0, 0, 0, 0, 50
                        ))
                    else:
                        row["fallback_reason"] = "sparse_cost_not_higher"
                        row.update(predicted(
                            "predicted_sparse_current_cost",
                            10, 0, 0, 0, 0, 0
                        ))
                        row.update(predicted(
                            "predicted_dense_suffix_cost",
                            20, 0, 0, 0, 0, 0
                        ))
                elif policy == "sparse_to_dense_fallback":
                    row["fallback_reason"] = "one_way_dense_already_committed"
                print(json.dumps(row, sort_keys=True, separators=(",", ":")))
"""


class OrbitScaleCampaignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = runner.load_config(CONFIG_PATH)

    def test_preregistered_schedule_cardinalities(self) -> None:
        self.assertEqual(self.config["schema_version"], 2)
        self.assertEqual(self.config["experiment"], "orbitscale-jetson-v2")
        self.assertEqual(
            self.config["runner"]["controller_version"],
            "orbitscale-certified-owner-controller-v3",
        )
        self.assertEqual(
            self.config["predecessor_evidence"],
            runner.PREDECESSOR_EVIDENCE,
        )
        fault_suites = runner.FAULT_GATE["suites"]
        self.assertEqual(
            [(suite["ctest"], len(suite["faults"])) for suite in fault_suites],
            [
                ("test_certified_ownership", 8),
                ("test_virtual_rank_backend", 21),
            ],
        )
        self.assertTrue(
            all(suite["virtual_ranks"] == [2, 4, 8] for suite in fault_suites)
        )
        expected = {
            "smoke": (2, 2),
            "correctness-small": (2160, 4320),
            "evidence-primary": (135, 810),
            "sensitivity": (864, 3456),
        }
        for profile, (tasks, replay_cells) in expected.items():
            schedule = runner.expand_schedule(self.config, profile)
            self.assertEqual(len(schedule), tasks)
            self.assertEqual(
                sum(
                    len(task.topologies) * len(task.controller_horizons)
                    for task in schedule
                ),
                replay_cells,
            )
        self.assertEqual(
            self.config["profiles"]["correctness-small"]["topologies"],
            ["uniform"],
        )
        primary = runner.expand_schedule(self.config, "evidence-primary")
        primary_seeds = self.config["profiles"]["evidence-primary"]["seeds"]
        self.assertEqual(primary_seeds, [211, 223, 227, 229, 233])
        self.assertTrue(
            set(primary_seeds).isdisjoint(
                self.config["profiles"]["correctness-small"]["seeds"]
            )
        )
        qaoa = next(task for task in primary if task.workload == "qaoa-ring")
        self.assertEqual(qaoa.depth, 256)
        self.assertEqual(qaoa.generator_depth_argument, 3)
        self.assertEqual(qaoa.generator_layers, 3)
        self.assertEqual(qaoa.generator_gate_count, 234)
        qft = next(task for task in primary if task.workload == "qft-seeded")
        self.assertEqual(
            qft.generator_rule,
            "fixed_seeded_qft_requested_depth_ignored",
        )
        self.assertIsNone(qft.generator_layers)
        self.assertGreater(qft.generator_gate_count or 0, 0)
        monomial = next(
            task
            for task in primary
            if task.workload == "monomial-local-mixing-hybrid"
        )
        self.assertEqual(monomial.generator_depth_argument, 16)
        self.assertEqual(monomial.generator_epoch_length, 16)
        self.assertEqual(monomial.generator_gate_count, 292)
        random_task = next(
            task for task in primary if task.workload == "random"
        )
        self.assertEqual(
            random_task.generator_rule, "random_layers_requested_depth"
        )
        self.assertEqual(random_task.generator_layers, 256)
        self.assertEqual(random_task.generator_gate_count_minimum, 4608)
        self.assertEqual(random_task.generator_gate_count_maximum, 4864)

    def test_config_mutation_is_rejected(self) -> None:
        self.assertEqual(
            self.config["runner"]["controller_version"],
            runner.CONTROLLER_VERSION,
        )
        mutated = copy.deepcopy(self.config)
        mutated["profiles"]["evidence-primary"]["seeds"] = [41]
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        mutated["runner"]["controller_version"] = (
            "orbitscale-certified-owner-controller-v1"
        )
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        mutated["runner"]["policy_definitions"]["full_replica_sparse"][
            "replication_rule"
        ] = "replicate_changed_outputs_only"
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        mutated["runner"]["policy_coefficients"][
            "fallback_migration_byte_weight"
        ] = 99
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        mutated["predecessor_evidence"]["raw_manifest_digest"] = (
            "sha256:" + "0" * 64
        )
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        fallback_case = mutated["runner"]["local_calibration"][
            "mechanism_cases"
        ][1]
        fallback_case["depth"] = 6
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)
        mutated = copy.deepcopy(self.config)
        fallback_case = mutated["runner"]["local_calibration"][
            "mechanism_cases"
        ][1]
        fallback_case["adaptive_controller"] = "force-immediate-fallback"
        with self.assertRaises(runner.CampaignError):
            runner.validate_config(mutated)

    def test_policy_coverage_rejects_malformed_replay_matrices(self) -> None:
        replay_one = ("ring", 1)
        replay_two = ("ring", 4)
        expected = {replay_one, replay_two}

        def add_complete_epoch(
            coverage: runner.PolicyCoverage,
            replay: tuple[str, int],
            epoch: int,
        ) -> None:
            for policy in runner.POLICIES:
                coverage.add(
                    replay,
                    epoch,
                    policy,
                    context="coverage-test",
                )

        duplicate = runner.PolicyCoverage()
        duplicate.add(
            replay_one,
            0,
            runner.POLICIES[0],
            context="coverage-test",
        )
        with self.assertRaisesRegex(
            runner.CampaignError, "duplicate policy row"
        ):
            duplicate.add(
                replay_one,
                0,
                runner.POLICIES[0],
                context="coverage-test",
            )

        missing_policy = runner.PolicyCoverage()
        for replay in expected:
            for policy in runner.POLICIES[:-1]:
                missing_policy.add(
                    replay, 0, policy, context="coverage-test"
                )
        with self.assertRaisesRegex(
            runner.CampaignError, "six-policy epoch coverage differs"
        ):
            missing_policy.validate(expected, context="coverage-test")

        epoch_gap = runner.PolicyCoverage()
        for replay in expected:
            add_complete_epoch(epoch_gap, replay, 0)
            add_complete_epoch(epoch_gap, replay, 2)
        with self.assertRaisesRegex(
            runner.CampaignError, "noncontiguous epochs"
        ):
            epoch_gap.validate(expected, context="coverage-test")

        mismatched_epochs = runner.PolicyCoverage()
        add_complete_epoch(mismatched_epochs, replay_one, 0)
        add_complete_epoch(mismatched_epochs, replay_one, 1)
        add_complete_epoch(mismatched_epochs, replay_two, 0)
        with self.assertRaisesRegex(
            runner.CampaignError, "replay epoch sets differ"
        ):
            mismatched_epochs.validate(
                expected, context="coverage-test"
            )

        extra_replay = runner.PolicyCoverage()
        for replay in expected | {("uniform", 1)}:
            add_complete_epoch(extra_replay, replay, 0)
        with self.assertRaisesRegex(
            runner.CampaignError, "replay cells differ"
        ):
            extra_replay.validate(expected, context="coverage-test")

    def test_policy_coverage_large_matrix_visits_each_epoch_once(self) -> None:
        replays = {
            (topology, horizon)
            for topology in ("ring", "two_group_hierarchical")
            for horizon in (1, 4, 8)
        }
        epoch_count = 2048
        coverage = runner.PolicyCoverage()
        for replay in sorted(replays):
            for epoch in range(epoch_count):
                for policy in runner.POLICIES:
                    coverage.add(
                        replay,
                        epoch,
                        policy,
                        context="large-coverage-test",
                    )

        summary = coverage.validate(
            replays, context="large-coverage-test"
        )
        self.assertEqual(summary.replay_count, 6)
        self.assertEqual(summary.epoch_count, epoch_count)
        self.assertEqual(
            summary.row_count,
            len(replays) * epoch_count * len(runner.POLICIES),
        )
        self.assertEqual(
            summary.epoch_slots_visited,
            len(replays) * epoch_count,
        )

    def test_run_captured_interrupt_terminates_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            child_pid_path = root / "child.pid"
            script = (
                "import pathlib,subprocess,sys,time\n"
                "child=subprocess.Popen("
                "[sys.executable,'-c','import time;time.sleep(60)'])\n"
                "pathlib.Path(sys.argv[1]).write_text("
                "str(child.pid),encoding='utf-8')\n"
                "time.sleep(60)\n"
            )
            real_popen = subprocess.Popen
            spawned: list[subprocess.Popen[bytes]] = []

            class InterruptingProcess:
                def __init__(self, process: subprocess.Popen[bytes]) -> None:
                    self.process = process
                    self.interrupt_pending = True

                @property
                def pid(self) -> int:
                    return self.process.pid

                @property
                def returncode(self) -> int | None:
                    return self.process.returncode

                def wait(self, timeout: int | None = None) -> int:
                    if self.interrupt_pending:
                        self.interrupt_pending = False
                        deadline = time.monotonic() + 2.0
                        while (
                            not child_pid_path.is_file()
                            and time.monotonic() < deadline
                        ):
                            time.sleep(0.01)
                        if not child_pid_path.is_file():
                            raise AssertionError(
                                "child process did not publish its PID"
                            )
                        raise KeyboardInterrupt
                    return self.process.wait(timeout=timeout)

            def interrupting_popen(*args, **kwargs):
                process = real_popen(*args, **kwargs)
                spawned.append(process)
                return InterruptingProcess(process)

            with (
                tempfile.TemporaryFile("w+b") as stdout,
                tempfile.TemporaryFile("w+b") as stderr,
                mock.patch.object(
                    runner.subprocess,
                    "Popen",
                    side_effect=interrupting_popen,
                ),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.run_captured(
                        [sys.executable, "-c", script, str(child_pid_path)],
                        cwd=root,
                        environment=os.environ,
                        stdout=stdout,
                        stderr=stderr,
                        timeout=30,
                    )

            self.assertEqual(len(spawned), 1)
            self.assertIsNotNone(spawned[0].returncode)
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    state = Path(f"/proc/{child_pid}/stat").read_text(
                        encoding="utf-8"
                    ).split()[2]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if state == "Z":
                    break
                time.sleep(0.01)
            else:
                self.fail("interrupted child process remained alive")

    def test_every_cell_not_aggregate_controls_traffic_gate(self) -> None:
        cells = []
        for index, numerator in enumerate((0, 60)):
            policies = {
                policy: summarizer._blank_policy_totals()
                for policy in runner.POLICIES
            }
            cells.append(
                {
                    "task_id": f"cell-{index}",
                    "workload": "affine-reversible",
                    "role": "sustained_sparse",
                    "seed": 41,
                    "qubits": 18,
                    "depth": 256,
                    "generator_rule": "requested_depth_argument",
                    "generator_depth_argument": 256,
                    "generator_layers": None,
                    "generator_epoch_length": None,
                    "generator_gate_count": None,
                    "generator_gate_count_minimum": None,
                    "generator_gate_count_maximum": None,
                    "actual_generator_gate_count": 1,
                    "virtual_ranks": 2,
                    "topology": "ring",
                    "controller_horizon": index + 1,
                    "certified_active_orbit_state_traffic_bytes": numerator,
                    "certified_policy_state_traffic_bytes": numerator,
                    "full_replica_sparse_state_traffic_bytes": 100,
                    "dense_static_exchange_equivalent_bytes": 100,
                    "ratio_to_full_replica": numerator / 100,
                    "ratio_to_dense_static": numerator / 100,
                    "policy_totals": policies,
                }
            )
        family = summarizer._aggregate_families(cells, 0.5)[0]
        self.assertAlmostEqual(family["ratio_to_full_replica"], 0.3)
        self.assertAlmostEqual(
            family["worst_cell_ratio_to_full_replica"], 0.6
        )
        self.assertFalse(family["traffic_gate_pass"])
        paired = family["paired_cell_ratio_statistics"]
        self.assertEqual(paired["pair_count"], 2)
        self.assertEqual(
            paired["analysis_unit"],
            "preregistered_seed_rank_topology_horizon_replay_cell",
        )
        for comparison in (
            "ratio_to_full_replica",
            "ratio_to_dense_static",
        ):
            statistic = paired[comparison]
            self.assertEqual(statistic["status"], "defined")
            self.assertEqual(statistic["total_cell_count"], 2)
            self.assertEqual(statistic["defined_cell_count"], 2)
            self.assertEqual(statistic["undefined_cell_count"], 0)
            self.assertEqual(statistic["undefined_cells"], [])
            self.assertEqual(statistic["pair_count"], 2)
            self.assertAlmostEqual(statistic["median"], 0.3)
            self.assertEqual(statistic["minimum"], 0.0)
            self.assertAlmostEqual(statistic["maximum"], 0.6)
            self.assertEqual(
                statistic["bootstrap_95_percent_ci"]["resamples"],
                10_000,
            )
            self.assertEqual(
                statistic["bootstrap_95_percent_ci"]["lower"], 0.0
            )
            self.assertAlmostEqual(
                statistic["bootstrap_95_percent_ci"]["upper"], 0.6
            )

        rows = summarizer._table_rows([family])
        certified = next(
            row
            for row in rows
            if row["scope"] == "family_policy_total"
            and row["policy"] == "certified_orbit_ownership"
        )
        self.assertEqual(certified["paired_cell_count"], 2)
        self.assertAlmostEqual(
            certified["paired_cell_ratio_to_full_replica_median"],
            0.3,
        )
        self.assertAlmostEqual(
            certified["paired_cell_ratio_to_dense_static_ci_upper"],
            0.6,
        )
        seed_row = next(
            row for row in rows if row["scope"] == "family_seed_traffic"
        )
        self.assertEqual(seed_row["paired_cell_count"], "")

    def test_generator_geometry_order_is_input_order_independent(self) -> None:
        cells = []
        geometries = (
            {
                "generator_gate_count": None,
                "generator_gate_count_minimum": 4608,
                "generator_gate_count_maximum": 4864,
                "actual_generator_gate_count": 4691,
            },
            {
                "generator_gate_count": None,
                "generator_gate_count_minimum": 4608,
                "generator_gate_count_maximum": 4864,
                "actual_generator_gate_count": 4683,
            },
        )
        for index, geometry in enumerate(geometries):
            policies = {
                policy: summarizer._blank_policy_totals()
                for policy in runner.POLICIES
            }
            cells.append(
                {
                    "task_id": f"geometry-{index}",
                    "workload": "random",
                    "role": "sparse_to_dense",
                    "seed": 211 + index,
                    "qubits": 18,
                    "depth": 256,
                    "generator_rule": "random_layers_requested_depth",
                    "generator_depth_argument": 256,
                    "generator_layers": 256,
                    "generator_epoch_length": None,
                    **geometry,
                    "virtual_ranks": 2,
                    "topology": "ring",
                    "controller_horizon": 1,
                    "certified_active_orbit_state_traffic_bytes": 0,
                    "certified_policy_state_traffic_bytes": 0,
                    "full_replica_sparse_state_traffic_bytes": 100,
                    "dense_static_exchange_equivalent_bytes": 100,
                    "ratio_to_full_replica": 0.0,
                    "ratio_to_dense_static": 0.0,
                    "policy_totals": policies,
                }
            )

        forward = summarizer._aggregate_families(cells, 0.5)[0]
        reverse = summarizer._aggregate_families(
            list(reversed(cells)), 0.5
        )[0]
        self.assertEqual(
            forward["generator_geometries"],
            reverse["generator_geometries"],
        )
        self.assertEqual(
            [
                geometry["actual_generator_gate_count"]
                for geometry in forward["generator_geometries"]
            ],
            [4683, 4691],
        )

    def test_paired_statistics_retain_zero_denominator_cells(self) -> None:
        cells = []
        for index, numerator in enumerate((0, 60)):
            policies = {
                policy: summarizer._blank_policy_totals()
                for policy in runner.POLICIES
            }
            full_denominator = 0 if index == 0 else 100
            dense_denominator = 100 if index == 0 else 0
            cells.append(
                {
                    "task_id": f"zero-denominator-{index}",
                    "workload": "bounded-mixing",
                    "role": "sustained_sparse",
                    "seed": 41,
                    "qubits": 18,
                    "depth": 256,
                    "generator_rule": "requested_depth_argument",
                    "generator_depth_argument": 256,
                    "generator_layers": None,
                    "generator_epoch_length": None,
                    "generator_gate_count": None,
                    "generator_gate_count_minimum": None,
                    "generator_gate_count_maximum": None,
                    "actual_generator_gate_count": 1,
                    "virtual_ranks": 2,
                    "topology": "ring",
                    "controller_horizon": index + 1,
                    "certified_active_orbit_state_traffic_bytes": numerator,
                    "certified_policy_state_traffic_bytes": numerator,
                    "full_replica_sparse_state_traffic_bytes":
                        full_denominator,
                    "dense_static_exchange_equivalent_bytes":
                        dense_denominator,
                    "ratio_to_full_replica":
                        None
                        if full_denominator == 0
                        else numerator / full_denominator,
                    "ratio_to_dense_static":
                        None
                        if dense_denominator == 0
                        else numerator / dense_denominator,
                    "policy_totals": policies,
                }
            )

        family = summarizer._aggregate_families(cells, 0.5)[0]
        self.assertAlmostEqual(family["ratio_to_full_replica"], 0.6)
        self.assertAlmostEqual(family["ratio_to_dense_static"], 0.6)
        self.assertIsNone(family["worst_cell_ratio_to_full_replica"])
        self.assertIsNone(family["worst_cell_ratio_to_dense_static"])
        self.assertFalse(family["traffic_gate_pass"])
        paired = family["paired_cell_ratio_statistics"]
        self.assertEqual(paired["pair_count"], 2)

        replica = paired["ratio_to_full_replica"]
        self.assertEqual(replica["status"], "partially_defined")
        self.assertEqual(replica["total_cell_count"], 2)
        self.assertEqual(replica["defined_cell_count"], 1)
        self.assertEqual(replica["undefined_cell_count"], 1)
        self.assertEqual(replica["pair_count"], 1)
        self.assertAlmostEqual(replica["median"], 0.6)
        self.assertEqual(
            replica["undefined_cells"][0]["identity"],
            "task=zero-denominator-0;seed=41;ranks=2;"
            "topology=ring;horizon=1",
        )

        dense = paired["ratio_to_dense_static"]
        self.assertEqual(dense["status"], "partially_defined")
        self.assertEqual(dense["total_cell_count"], 2)
        self.assertEqual(dense["defined_cell_count"], 1)
        self.assertEqual(dense["undefined_cell_count"], 1)
        self.assertEqual(dense["pair_count"], 1)
        self.assertEqual(dense["median"], 0.0)
        self.assertEqual(
            dense["undefined_cells"][0]["identity"],
            "task=zero-denominator-1;seed=41;ranks=2;"
            "topology=ring;horizon=2",
        )

        rows = summarizer._table_rows([family])
        certified = next(
            row
            for row in rows
            if row["scope"] == "family_policy_total"
            and row["policy"] == "certified_orbit_ownership"
        )
        self.assertEqual(
            certified[
                "paired_cell_ratio_to_full_replica_undefined_count"
            ],
            1,
        )
        undefined_cells = json.loads(
            certified[
                "paired_cell_ratio_to_full_replica_undefined_cells"
            ]
        )
        self.assertEqual(
            undefined_cells,
            replica["undefined_cells"],
        )
        markdown = "\n".join(
            summarizer._paired_statistics_markdown([family])
        )
        self.assertIn("partially_defined", markdown)
        self.assertIn(replica["undefined_cells"][0]["identity"], markdown)
        self.assertIn(dense["undefined_cells"][0]["identity"], markdown)

        all_undefined_cells = copy.deepcopy(cells)
        for cell in all_undefined_cells:
            cell["full_replica_sparse_state_traffic_bytes"] = 0
            cell["dense_static_exchange_equivalent_bytes"] = 0
            cell["ratio_to_full_replica"] = None
            cell["ratio_to_dense_static"] = None
        all_undefined = summarizer._aggregate_families(
            all_undefined_cells, 0.5
        )[0]
        self.assertIsNone(all_undefined["ratio_to_full_replica"])
        self.assertIsNone(all_undefined["ratio_to_dense_static"])
        self.assertFalse(all_undefined["traffic_gate_pass"])
        for comparison in (
            "ratio_to_full_replica",
            "ratio_to_dense_static",
        ):
            statistic = all_undefined[
                "paired_cell_ratio_statistics"
            ][comparison]
            self.assertEqual(statistic["status"], "all_undefined")
            self.assertEqual(statistic["total_cell_count"], 2)
            self.assertEqual(statistic["defined_cell_count"], 0)
            self.assertEqual(statistic["undefined_cell_count"], 2)
            self.assertEqual(statistic["pair_count"], 0)
            self.assertIsNone(statistic["median"])
            self.assertIsNone(statistic["bootstrap_95_percent_ci"])
        all_undefined_rows = summarizer._table_rows([all_undefined])
        all_undefined_certified = next(
            row
            for row in all_undefined_rows
            if row["scope"] == "family_policy_total"
            and row["policy"] == "certified_orbit_ownership"
        )
        self.assertEqual(
            all_undefined_certified[
                "paired_cell_ratio_to_full_replica_median"
            ],
            "",
        )
        self.assertEqual(
            all_undefined_certified["paired_cell_bootstrap_method"],
            "",
        )
        all_undefined_markdown = "\n".join(
            summarizer._paired_statistics_markdown([all_undefined])
        )
        self.assertIn("all-undefined", all_undefined_markdown)
        self.assertIn("all_undefined", all_undefined_markdown)
        self.assertIn("undefined", all_undefined_markdown)

    def test_fallback_footprint_trigger_and_false_positive_gate(self) -> None:
        def cost(total: int) -> dict[str, int]:
            return {
                "routed_bytes": total,
                "messages": 0,
                "migration_bytes": 0,
                "rank_imbalance_units": 0,
                "metadata_bytes": 0,
                "conversion_bytes": 0,
                "routed_cost": total,
                "message_cost": 0,
                "migration_cost": 0,
                "rank_imbalance_cost": 0,
                "metadata_cost": 0,
                "conversion_cost": 0,
                "total_cost": total,
            }

        row = {
            "precision": "fp64",
            "num_qubits": 4,
            "block_bits": 2,
            "virtual_rank_count": 2,
            "input_active_blocks": 2,
            "complete_orbit_count": 2,
            "fallback_sparse_representation_bytes": 256,
            "fallback_dense_representation_bytes": 256,
            "predicted_sparse_current_cost": cost(10),
            "predicted_dense_suffix_cost": cost(20),
            "fallback_density_guard_passed": True,
            "fallback_reason": "sparse_representation_not_smaller",
            "predicted_fallback_savings": 0,
            "converted_to_dense": True,
            "fallback_sparse_candidate_owner_ranks": [0],
            "fallback_sparse_epochs_considered": 1,
            "fallback_dense_epochs_considered": 1,
            "external_target_mask": 1,
        }
        self.assertEqual(
            summarizer._cost_proof_errors(
                row, self.config["runner"]["policy_coefficients"]
            ),
            [],
        )

        tampered = copy.deepcopy(row)
        tampered["fallback_sparse_representation_bytes"] += 1
        self.assertIn(
            "sparse representation footprint differs",
            summarizer._cost_proof_errors(
                tampered, self.config["runner"]["policy_coefficients"]
            ),
        )

        control = copy.deepcopy(row)
        control.update(
            {
                "input_active_blocks": 1,
                "complete_orbit_count": 1,
                "fallback_sparse_representation_bytes": 128,
                "fallback_reason": "sparse_cost_not_higher",
                "converted_to_dense": False,
                "fallback_epoch": None,
                "fallback_generation": None,
                "dense_before": False,
                "dense_after": False,
                "epoch_index": 0,
            }
        )
        cell = {
            "task_id": "control-cell",
            "seed": 211,
            "virtual_ranks": 2,
            "topology": "ring",
            "controller_horizon": 1,
            "fallback_rows": [control],
        }
        passing = summarizer._audit_sparse_false_positive_cell(
            cell, self.config["runner"]["policy_coefficients"]
        )
        self.assertTrue(passing["audit_complete"])
        self.assertTrue(passing["pass"])

        false_positive = copy.deepcopy(control)
        false_positive.update(
            {
                "input_active_blocks": 2,
                "complete_orbit_count": 2,
                "fallback_sparse_representation_bytes": 256,
                "fallback_reason": "sparse_representation_not_smaller",
                "converted_to_dense": True,
                "fallback_epoch": 0,
                "fallback_generation": 0,
                "dense_after": True,
            }
        )
        cell["fallback_rows"] = [false_positive]
        failed = summarizer._audit_sparse_false_positive_cell(
            cell, self.config["runner"]["policy_coefficients"]
        )
        self.assertTrue(failed["audit_complete"])
        self.assertFalse(failed["pass"])
        self.assertIn(
            "expected zero conversions, observed 1",
            failed["reasons"],
        )

    def test_decision_distinguishes_calibration_failure_from_missing(self) -> None:
        families = [
            {"workload": name, "traffic_gate_pass": True}
            for name in (
                "affine-reversible",
                "phase-heavy",
                "monomial-local-mixing-hybrid",
            )
        ]
        fallback = {
            name: {"pass": True, "audit_complete": True}
            for name in (
                "qft-seeded",
                "hadamard-prefix",
                "random",
                "qaoa-ring",
            )
        }
        false_positive = {
            name: {"pass": True, "audit_complete": True}
            for name in (
                "affine-reversible",
                "phase-heavy",
                "monomial-local-mixing-hybrid",
            )
        }
        arguments = {
            "family_summaries": families,
            "fallback_audit": fallback,
            "fallback_false_positive_audit": false_positive,
            "correctness": {"pass": True},
            "calibration_evidence_complete": True,
            "calibration_gate_pass": True,
            "profile": "evidence-primary",
        }
        passed = summarizer.evaluate_decision(**arguments)
        self.assertEqual(passed["verdict"], "PASS")
        self.assertTrue(passed["local_cost_gate_pass"])

        arguments["calibration_gate_pass"] = False
        failed = summarizer.evaluate_decision(**arguments)
        self.assertEqual(failed["verdict"], "NO-GO")
        self.assertEqual(failed["completeness_reasons"], [])
        self.assertIn(
            "one or more fully executed local calibration cases failed the "
            "separated local-cost gate",
            failed["gate_failures"],
        )

        arguments["calibration_evidence_complete"] = False
        missing = summarizer.evaluate_decision(**arguments)
        self.assertEqual(missing["verdict"], "INCOMPLETE")
        self.assertIn(
            "one or more expected local calibration cases or required "
            "separated components are missing or unavailable",
            missing["completeness_reasons"],
        )

    def test_primary_calibration_24_case_coverage_and_9_failures(self) -> None:
        expected = runner.calibration_commands(
            self.config,
            "evidence-primary",
            Path("/sealed/build"),
        )
        self.assertEqual(len(expected), 24)
        adaptive_commands = [
            case["command"]
            for case in expected
            if "mechanism-adaptive-fallback" in case["case_id"]
        ]
        self.assertEqual(len(adaptive_commands), 9)
        for command in adaptive_commands:
            self.assertEqual(command[command.index("--depth") + 1], "18")
            self.assertEqual(
                command[command.index("--adaptive-controller") + 1],
                "default",
            )
            self.assertNotIn("force-immediate-fallback", command)
        cases = [
            {
                "case_id": case["case_id"],
                "kind": case["kind"],
                "command": case["command"],
                "status": "pass",
            }
            for case in expected
        ]

        passing = summarizer._calibration_case_coverage(cases, expected)
        self.assertTrue(passing["evidence_complete"])
        self.assertEqual(passing["passing_cases"], 24)
        self.assertEqual(passing["failed_cases"], 0)

        failed_ids = {
            case["case_id"]
            for case in cases
            if "mechanism-adaptive-fallback" in case["case_id"]
        }
        self.assertEqual(len(failed_ids), 9)
        for case in cases:
            if case["case_id"] in failed_ids:
                case["status"] = "failed"
        explicit_failure = summarizer._calibration_case_coverage(
            cases, expected
        )
        self.assertTrue(explicit_failure["evidence_complete"])
        self.assertEqual(explicit_failure["executed_case_count"], 24)
        self.assertEqual(explicit_failure["passing_cases"], 15)
        self.assertEqual(explicit_failure["failed_cases"], 9)
        self.assertEqual(
            explicit_failure["failed_case_ids"], sorted(failed_ids)
        )

        missing = summarizer._calibration_case_coverage(
            cases[:-1], expected
        )
        self.assertFalse(missing["evidence_complete"])
        self.assertEqual(missing["executed_case_count"], 23)
        self.assertEqual(len(missing["missing_case_ids"]), 1)

    def test_decision_traffic_no_go_and_fallback_incomplete(self) -> None:
        families = [
            {"workload": name, "traffic_gate_pass": True}
            for name in (
                "affine-reversible",
                "phase-heavy",
                "monomial-local-mixing-hybrid",
            )
        ]
        fallback = {
            name: {"pass": True, "audit_complete": True}
            for name in (
                "qft-seeded",
                "hadamard-prefix",
                "random",
                "qaoa-ring",
            )
        }
        false_positive = {
            name: {"pass": True, "audit_complete": True}
            for name in (
                "affine-reversible",
                "phase-heavy",
                "monomial-local-mixing-hybrid",
            )
        }
        arguments = {
            "family_summaries": families,
            "fallback_audit": fallback,
            "fallback_false_positive_audit": false_positive,
            "correctness": {"pass": True},
            "calibration_evidence_complete": True,
            "calibration_gate_pass": True,
            "profile": "evidence-primary",
        }
        families[1]["traffic_gate_pass"] = False
        families[2]["traffic_gate_pass"] = False
        self.assertEqual(
            summarizer.evaluate_decision(**arguments)["verdict"], "NO-GO"
        )
        families[1]["traffic_gate_pass"] = True
        false_positive["affine-reversible"]["pass"] = False
        false_positive_failure = summarizer.evaluate_decision(**arguments)
        self.assertEqual(false_positive_failure["verdict"], "NO-GO")
        self.assertFalse(
            false_positive_failure["fallback_false_positive_gate_pass"]
        )
        false_positive["affine-reversible"]["pass"] = True
        fallback["random"]["audit_complete"] = False
        self.assertEqual(
            summarizer.evaluate_decision(**arguments)["verdict"],
            "INCOMPLETE",
        )

    def _make_fake_build(self, root: Path) -> tuple[Path, Path]:
        build = root / "build"
        build.mkdir()
        for name in (
            "orbitscale-run",
            "cuda_gate_bench",
            "cuda_custatevec_conversion_bench",
            "orbitscale_mechanism_bench",
            "ctest",
        ):
            path = build / name
            path.write_text(
                textwrap.dedent(FAKE_BINARY),
                encoding="utf-8",
            )
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return build, build / "ctest"

    def test_multi_horizon_evidence_digest_is_replay_scoped(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = copy.deepcopy(self.config)
            config["profiles"]["smoke"]["controller_horizons"] = [1, 4]
            config_path = root / "matrix-config.json"
            config_path.write_bytes(runner.canonical_bytes(config))
            runner.validate_config(config)
            build, ctest = self._make_fake_build(root)
            output = root / "campaign"
            source_identity = {
                "git_commit": "fake",
                "source_files": [],
                "source_tree_digest": "sha256:" + "1" * 64,
            }
            platform = {
                "platform": "hermetic-test",
                "temperature_clock_throttle_scope":
                    "observed_endpoint_snapshot_not_continuous_monitoring",
                "network_time_scope": "not_measured",
            }
            with (
                mock.patch.object(
                    runner,
                    "capture_source_identity",
                    return_value=source_identity,
                ),
                mock.patch.object(
                    runner,
                    "capture_platform_identity",
                    side_effect=[
                        {**platform, "endpoint": "before"},
                        {**platform, "endpoint": "after"},
                    ],
                ),
            ):
                manifest = runner.run_campaign(
                    config_path=config_path,
                    profile_name="smoke",
                    output_dir=output,
                    binary=build / "orbitscale-run",
                    build_dir=build,
                    ctest=ctest,
                    resume=False,
                    power_profile="MAXN-TEST",
                    subprocess_timeout=20,
                    ctest_timeout=20,
                )
            self.assertEqual(
                manifest["execution"]["expected_policy_cells"], 4
            )
            self.assertTrue(
                all(
                    cell["evidence"]["evidence_digest_count"] == 2
                    for cell in manifest["cells"]
                )
            )
            summary = summarizer.summarize(
                campaign_dir=output,
                config_path=config_path,
                output_dir=output / "derived",
            )
            self.assertEqual(summary["coverage"]["replay_cells"], 4)

            bundle = summarizer._load_campaign(
                output, config, config_path
            )
            task = bundle["schedule"][0]
            metadata = bundle["cells"][task.task_id]
            evidence_path = output / metadata["evidence"]["path"]
            original = evidence_path.read_bytes()
            rows = list(runner.stream_jsonl(evidence_path))
            replay_digests: dict[tuple[str, int], set[str]] = {}
            for row in rows:
                replay = (
                    row["topology_digest"],
                    row["controller_horizon"],
                )
                replay_digests.setdefault(replay, set()).add(
                    row["evidence_digest"]
                )
            self.assertEqual(len(replay_digests), 2)
            self.assertTrue(
                all(len(digests) == 1 for digests in replay_digests.values())
            )
            replays = sorted(replay_digests)
            first_digest = next(iter(replay_digests[replays[0]]))
            second_digest = next(iter(replay_digests[replays[1]]))
            self.assertNotEqual(first_digest, second_digest)

            def write_rows(values: list[dict[str, object]]) -> None:
                plain = root / "tampered.jsonl"
                plain.write_bytes(
                    b"".join(runner.canonical_bytes(row) for row in values)
                )
                runner.deterministic_gzip(plain, evidence_path)

            analyze_arguments = {
                "bundle": bundle,
                "task": task,
                "config_sha256": runner.sha256_file(config_path),
                "zero_fields": tuple(
                    config["decision_rule"][
                        "required_zero_violation_fields"
                    ]
                ),
            }
            unstable = copy.deepcopy(rows)
            first_index = next(
                index
                for index, row in enumerate(unstable)
                if (
                    row["topology_digest"],
                    row["controller_horizon"],
                )
                == replays[0]
            )
            unstable[first_index]["evidence_digest"] = second_digest
            write_rows(unstable)
            with self.assertRaisesRegex(
                runner.CampaignError,
                "replay evidence digest is not stable",
            ):
                summarizer._analyze_task(**analyze_arguments)

            aliased = copy.deepcopy(rows)
            for row in aliased:
                if (
                    row["topology_digest"],
                    row["controller_horizon"],
                ) == replays[1]:
                    row["evidence_digest"] = first_digest
            write_rows(aliased)
            with self.assertRaisesRegex(
                runner.CampaignError,
                "replay evidence digest cardinality seal differs",
            ):
                summarizer._analyze_task(**analyze_arguments)
            evidence_path.write_bytes(original)

    def test_fake_smoke_resume_hashes_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build, ctest = self._make_fake_build(root)
            output = root / "campaign"
            source_identity = {
                "git_commit": "fake",
                "source_files": [],
                "source_tree_digest": "sha256:" + "1" * 64,
            }
            platform_before_identity = {
                "platform": "hermetic-test",
                "thermal_zone_millicelsius": {"cpu": "40000"},
                "clock_lock_status": "test-locked",
                "throttling_status": "not-throttled",
                "temperature_clock_throttle_scope":
                    "observed_endpoint_snapshot_not_continuous_monitoring",
                "network_time_scope": "not_measured",
            }
            platform_after_identity = {
                **platform_before_identity,
                "thermal_zone_millicelsius": {"cpu": "41000"},
            }
            with (
                mock.patch.object(
                    runner,
                    "capture_source_identity",
                    return_value=source_identity,
                ),
                mock.patch.object(
                    runner,
                    "capture_platform_identity",
                    side_effect=[
                        platform_before_identity,
                        platform_after_identity,
                    ],
                ) as platform_capture,
            ):
                manifest = runner.run_campaign(
                    config_path=CONFIG_PATH,
                    profile_name="smoke",
                    output_dir=output,
                    binary=build / "orbitscale-run",
                    build_dir=build,
                    ctest=ctest,
                    resume=False,
                    power_profile="MAXN-TEST",
                    subprocess_timeout=20,
                    ctest_timeout=20,
                )
            self.assertEqual(platform_capture.call_count, 2)
            self.assertEqual(manifest["status"], "sealed")
            self.assertEqual(len(manifest["cells"]), 2)
            self.assertEqual(
                manifest["local_calibration"]["status"], "complete"
            )
            for endpoint, expected in (
                ("before", platform_before_identity),
                ("after", platform_after_identity),
            ):
                seal = manifest["platform"][endpoint]
                identity_path = output / seal["identity_path"]
                self.assertEqual(runner.load_json(identity_path), expected)
                self.assertEqual(
                    seal["identity_sha256"],
                    runner.sha256_file(identity_path),
                )
                self.assertEqual(
                    seal["identity_digest"],
                    runner.canonical_digest(expected),
                )

            resumed = runner.run_campaign(
                config_path=CONFIG_PATH,
                profile_name="smoke",
                output_dir=output,
                binary=build / "orbitscale-run",
                build_dir=build,
                ctest=ctest,
                resume=True,
                power_profile="MAXN-TEST",
                subprocess_timeout=20,
                ctest_timeout=20,
            )
            self.assertEqual(
                resumed["manifest_digest"], manifest["manifest_digest"]
            )
            evidence = output / manifest["cells"][0]["evidence"]["path"]
            self.assertEqual(evidence.read_bytes()[4:8], b"\x00\x00\x00\x00")

            derived = output / "derived"
            summary = summarizer.summarize(
                campaign_dir=output,
                config_path=CONFIG_PATH,
                output_dir=derived,
            )
            self.assertEqual(summary["verdict"], "INCOMPLETE")
            self.assertEqual(summary["sensitivity"]["status"], "NOT_RUN")
            for family in summary["family_summaries"]:
                paired = family["paired_cell_ratio_statistics"]
                self.assertEqual(paired["pair_count"], family["cell_count"])
                for comparison in (
                    "ratio_to_full_replica",
                    "ratio_to_dense_static",
                ):
                    statistic = paired[comparison]
                    self.assertEqual(
                        statistic["total_cell_count"],
                        family["cell_count"],
                    )
                    self.assertEqual(
                        statistic["defined_cell_count"]
                        + statistic["undefined_cell_count"],
                        family["cell_count"],
                    )
                    self.assertEqual(
                        statistic["pair_count"],
                        statistic["defined_cell_count"],
                    )
            for relative in (
                "summary.json",
                "tables.csv",
                "traffic-ratios.svg",
                "cost-breakdown.svg",
                "manifest.json",
                "JETSON_EVIDENCE_REPORT.md",
            ):
                self.assertTrue((derived / relative).is_file(), relative)
            processed = runner.load_json(derived / "manifest.json")
            unsigned = dict(processed)
            digest = unsigned.pop("manifest_digest")
            self.assertEqual(digest, runner.canonical_digest(unsigned))
            helper = processed["generator"]["statistics_helper"]
            helper_path = Path(helper["path"])
            self.assertEqual(
                helper_path.resolve(),
                (
                    REPOSITORY_ROOT
                    / "scripts"
                    / "orbitscale_statistics.py"
                ).resolve(),
            )
            self.assertEqual(
                helper["sha256"], runner.sha256_file(helper_path)
            )
            runner_helper = processed["generator"]["runner_helper"]
            runner_helper_path = Path(runner_helper["path"])
            self.assertEqual(
                runner_helper_path.resolve(),
                (
                    REPOSITORY_ROOT
                    / "scripts"
                    / "run_orbitscale_jetson.py"
                ).resolve(),
            )
            self.assertEqual(
                runner_helper["sha256"],
                runner.sha256_file(runner_helper_path),
            )
            self.assertEqual(
                processed["generator"]["runner_sha256"],
                runner_helper["sha256"],
            )
            self.assertFalse(
                processed["report"]["included_in_artifact_inventory"]
            )
            self.assertEqual(
                processed["report"]["derived_from"],
                ["manifest.json", "summary.json"],
            )
            for record in processed["artifacts"]:
                path = derived / record["path"]
                self.assertEqual(record["sha256"], runner.sha256_file(path))
            with (derived / "tables.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                table_rows = list(csv.DictReader(stream))
            certified_rows = [
                row
                for row in table_rows
                if row["scope"] == "family_policy_total"
                and row["policy"] == "certified_orbit_ownership"
            ]
            self.assertTrue(certified_rows)
            self.assertTrue(
                all(row["paired_cell_count"] for row in certified_rows)
            )
            report = (
                derived / "JETSON_EVIDENCE_REPORT.md"
            ).read_text(encoding="utf-8")
            self.assertIn("## Paired-cell traffic statistics", report)
            self.assertIn(helper["sha256"], report)

            original = evidence.read_bytes()
            coefficient_rows = list(runner.stream_jsonl(evidence))
            coefficients = self.config["runner"]["policy_coefficients"]
            self.assertNotEqual(
                runner.coefficient_digest(coefficients, 1, "ring"),
                runner.coefficient_digest(coefficients, 4, "ring"),
            )
            self.assertNotEqual(
                runner.coefficient_digest(coefficients, 1, "ring"),
                runner.coefficient_digest(coefficients, 1, "uniform"),
            )
            coefficient_rows[0]["coefficient_digest"] = (
                "fnv1a64-orbitscale-policy-coefficients-v2:"
                "0000000000000000"
            )
            coefficient_tamper = root / "coefficient-tamper.jsonl"
            coefficient_tamper.write_bytes(
                b"".join(runner.canonical_bytes(row) for row in coefficient_rows)
            )
            first_task = runner.expand_schedule(self.config, "smoke")[0]
            task_config_digest = runner.canonical_digest(
                {
                    "campaign_config_sha256": runner.sha256_file(CONFIG_PATH),
                    "profile": "smoke",
                    "task": first_task.identity(),
                }
            )
            with self.assertRaises(runner.CampaignError):
                runner.validate_task_rows(
                    coefficient_tamper,
                    first_task,
                    source_digest=coefficient_rows[0]["source_digest"],
                    build_digest=coefficient_rows[0]["build_digest"],
                    binary_digest=coefficient_rows[0]["binary_digest"],
                    config_digest=task_config_digest,
                    policy_coefficients=coefficients,
                    controller_version=runner.CONTROLLER_VERSION,
                )

            platform_after_path = (
                output / manifest["platform"]["after"]["identity_path"]
            )
            platform_after_bytes = platform_after_path.read_bytes()
            platform_after_path.write_bytes(platform_after_bytes + b"tamper")
            with self.assertRaises(runner.CampaignError):
                summarizer.summarize(
                    campaign_dir=output,
                    config_path=CONFIG_PATH,
                    output_dir=derived,
                )
            platform_after_path.write_bytes(platform_after_bytes)

            evidence.write_bytes(original + b"tamper")
            with self.assertRaises(runner.CampaignError):
                summarizer.summarize(
                    campaign_dir=output,
                    config_path=CONFIG_PATH,
                    output_dir=derived,
                )
            evidence.write_bytes(original)

            missing = output / manifest["cells"][1]["evidence"]["path"]
            missing_bytes = missing.read_bytes()
            missing.unlink()
            with self.assertRaises(runner.CampaignError):
                summarizer.summarize(
                    campaign_dir=output,
                    config_path=CONFIG_PATH,
                    output_dir=derived,
                )
            missing.write_bytes(missing_bytes)


if __name__ == "__main__":
    unittest.main()
