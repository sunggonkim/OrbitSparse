import importlib.util
import json
import pathlib
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "summarize_research_matrix", ROOT / "scripts" / "summarize_research_matrix.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


ORBIT_SHA = "a" * 64
BASELINE_SHA = "b" * 64


def pair(
    repeat,
    *,
    cell_id="local-cell",
    regime="local_support",
    digest="digest-v1",
    orbit_sha=ORBIT_SHA,
    baseline_sha=BASELINE_SHA,
    orbit_ms=2.0,
    baseline_ms=4.0,
    inter_node_bytes=0,
    order=None,
    orbit_accuracy_evaluated=True,
    baseline_accuracy_evaluated=True,
):
    if order is None:
        order = "orbit-first" if repeat % 2 else "baseline-first"
    return {
        "record_type": "orbitsparse_research_pair_v1",
        "cell_id": cell_id,
        "topology": "perlmutter_hbm80",
        "node_count": 1 if regime == "local_support" else 2,
        "rank_count": 4 if regime == "local_support" else 8,
        "regime": regime,
        "family": "structured_sparse",
        "circuit": "structured_sparse.00",
        "circuit_digest": digest,
        "qubits": 20,
        "block_bits": 8,
        "logical_block_count": 4096,
        "gate_count": 96,
        "occupancy_class": "small-discovery",
        "initial_active_blocks": 1,
        "final_active_blocks": 1,
        "initial_support_density": 1.0 / 4096.0,
        "final_support_density": 1.0 / 64.0,
        "repeat": repeat,
        "order": order,
        "timer_metric": "gate_steady_state_ms",
        "orbitsparse": {
            "backend": "orbitsparse_physical_sharded",
            "binary_sha256": orbit_sha,
            "returncode": 0,
            "gate_steady_state_ms": orbit_ms,
            "accuracy_evaluated": orbit_accuracy_evaluated,
            "accuracy_pass": orbit_accuracy_evaluated,
        },
        "baseline": {
            "backend": "dense_sharded_exact_v1",
            "binary_sha256": baseline_sha,
            "returncode": 0,
            "gate_steady_state_ms": baseline_ms,
            "accuracy_evaluated": baseline_accuracy_evaluated,
            "accuracy_pass": baseline_accuracy_evaluated,
        },
        "correctness": {
            "evaluated": True,
            "orbit_accuracy_pass": True,
            "baseline_accuracy_pass": True,
            "digest_match": True,
        },
        "inter_node_payload_bytes": inter_node_bytes,
        "valid_pair": True,
        "hold_reason": "",
        "claim_eligible": False,
        "companion_id": f"correctness-{cell_id}",
    }


class ResearchMatrixSummaryTest(unittest.TestCase):
    def summarize(
        self, records, seed=17, require_complete_matrix=False, auto_companions=True
    ):
        expanded = list(records)
        companions = {}
        for record in records:
            if record.get("record_type") != "orbitsparse_research_pair_v1":
                continue
            identifier = record.get("companion_id")
            if not identifier or identifier in companions:
                continue
            companions[identifier] = {
                "record_type": "orbitsparse_research_correctness_v1",
                "companion_id": identifier,
                "cell_id": record.get("cell_id"),
                "topology": record.get("topology"),
                "node_count": record.get("node_count"),
                "rank_count": record.get("rank_count"),
                "regime": record.get("regime"),
                "fixture": record.get("circuit") or record.get("fixture"),
                "orbitsparse": {
                    "backend": record.get("orbitsparse", {}).get("backend"),
                    "binary_sha256": record.get("orbitsparse", {}).get("binary_sha256"),
                    "returncode": 0,
                    "accuracy_evaluated": True,
                    "accuracy_pass": True,
                    "circuit_digest": record.get("circuit_digest"),
                },
                "baseline": {
                    "backend": record.get("baseline", {}).get("backend"),
                    "binary_sha256": record.get("baseline", {}).get("binary_sha256"),
                    "returncode": 0,
                    "accuracy_evaluated": True,
                    "accuracy_pass": True,
                    "circuit_digest": record.get("circuit_digest"),
                },
                "correctness": {
                    "evaluated": True,
                    "orbit_accuracy_pass": True,
                    "baseline_accuracy_pass": True,
                    "digest_match": True,
                    "pass": True,
                },
                "qubits": record.get("qubits"),
                "block_bits": record.get("block_bits"),
                "gate_count": record.get("gate_count"),
                "occupancy_class": record.get("occupancy_class"),
                "logical_block_count": record.get("logical_block_count"),
                "initial_active_blocks": record.get("initial_active_blocks"),
                "final_active_blocks": record.get("final_active_blocks"),
                "initial_support_density": record.get("initial_support_density"),
                "final_support_density": record.get("final_support_density"),
                "inter_node_payload_bytes": record.get("inter_node_payload_bytes"),
                "remote_transport_valid": record.get("regime") != "real_remote"
                or record.get("inter_node_payload_bytes", 0) > 0,
                "valid_for_timing": True,
                "claim_eligible": False,
            }
        expanded = (list(companions.values()) if auto_companions else []) + expanded
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "pairs.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in expanded),
                encoding="utf-8",
            )
            return MODULE.summarize_files(
                [path], bootstrap_samples=1000, bootstrap_seed=seed,
                require_complete_matrix=require_complete_matrix,
            )

    def test_valid_local_cell(self):
        records = [pair(index) for index in range(1, 6)]
        result = self.summarize(records)
        self.assertEqual(result["status"], "PASS_DIAGNOSTIC_SOTA_HOLD")
        self.assertTrue(result["performance_comparison_valid"])
        self.assertFalse(result["claim_eligible"])
        cell = result["cells"][0]
        self.assertEqual(cell["ratio_definition"], "T_dense/T_OrbitSparse")
        self.assertAlmostEqual(cell["geometric_mean_dense_over_orbitsparse"], 2.0)
        self.assertEqual(cell["dense_over_orbitsparse_ratios"], [2.0] * 5)
        self.assertEqual(cell["wins"], 5)
        self.assertTrue(cell["bootstrap_ci_valid"])
        self.assertEqual(cell["remote_validity"]["status"], "NOT_APPLICABLE")
        self.assertEqual(cell["surface_axes"]["final_support_density"], 1.0 / 64.0)
        self.assertEqual(cell["surface_axes"]["inter_node_payload_bytes"], [0])

    def test_real_remote_zero_bytes_is_hold_and_not_filtered(self):
        records = [
            pair(
                index,
                cell_id="remote-cell",
                regime="real_remote",
                inter_node_bytes=1280 if index < 5 else 0,
            )
            for index in range(1, 6)
        ]
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        cell = result["cells"][0]
        self.assertEqual(cell["status"], "HOLD")
        self.assertEqual(cell["remote_validity"]["status"], "HOLD")
        self.assertEqual(cell["baseline_over_orbitsparse_ratios"], [])
        self.assertIsNone(cell["geometric_mean_baseline_over_orbitsparse"])

    def test_real_remote_requires_multiple_nodes(self):
        records = [
            pair(
                index,
                cell_id="remote-cell",
                regime="real_remote",
                inter_node_bytes=1280,
            )
            for index in range(1, 6)
        ]
        for record in records:
            record["node_count"] = 1
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("node_count >= 2", result["cells"][0]["hold_reason"])

    def test_digest_mismatch_holds_entire_cell(self):
        records = [pair(index) for index in range(1, 5)]
        records.append(pair(5, digest="digest-v2"))
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertEqual(result["cells"][0]["baseline_over_orbitsparse_ratios"], [])
        errors = json.dumps(result["failures"])
        self.assertIn("mismatched topology/circuit/support/backend/SHA/timer", errors)

    def test_mixed_orbitsparse_sha_is_forbidden(self):
        records = [pair(index) for index in range(1, 5)]
        records.append(pair(5, orbit_sha="c" * 64))
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertFalse(result["binary_freeze"]["passed"])
        self.assertIn("mixed OrbitSparse binary", json.dumps(result["failures"]))
        self.assertTrue(
            all(cell["baseline_over_orbitsparse_ratios"] == [] for cell in result["cells"])
        )

    def test_mixed_sha_within_one_baseline_backend_is_forbidden(self):
        first = [pair(index, cell_id="first") for index in range(1, 6)]
        second = [
            pair(index, cell_id="second", baseline_sha="e" * 64)
            for index in range(1, 6)
        ]
        result = self.summarize(first + second)
        self.assertEqual(result["status"], "HOLD")
        self.assertFalse(result["binary_freeze"]["passed"])
        self.assertIn("mixed dense_sharded_exact_v1", json.dumps(result["failures"]))

    def test_missing_baseline_pair_is_fail_closed(self):
        records = [pair(index) for index in range(1, 6)]
        del records[-1]["baseline"]
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        cell = result["cells"][0]
        self.assertEqual(cell["valid_pair_count"], 0)
        self.assertEqual(cell["wins"], 0)
        self.assertIn("baseline must be an object", cell["hold_reason"])

    def test_bootstrap_ci_is_deterministic(self):
        ratios = [1.1, 1.4, 1.8, 2.2, 3.0]
        records = [
            pair(index, orbit_ms=2.0, baseline_ms=2.0 * ratio)
            for index, ratio in enumerate(ratios, 1)
        ]
        first = self.summarize(records, seed=20260813)
        second = self.summarize(records, seed=20260813)
        self.assertEqual(
            first["cells"][0]["bootstrap_95ci_geometric_mean"],
            second["cells"][0]["bootstrap_95ci_geometric_mean"],
        )

    def test_timer_metric_mismatch_is_hold(self):
        records = [pair(index) for index in range(1, 6)]
        records[-1]["baseline"]["timer_metric"] = "simulation_end_to_end_ms"
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn(
            "timer_metric values must match", result["cells"][0]["hold_reason"]
        )

    def test_baseline_backends_are_separate_comparison_groups(self):
        records = [pair(index) for index in range(1, 6)]
        for index in range(1, 6):
            row = pair(index)
            row["baseline"]["backend"] = "custatevec_ex"
            row["baseline"]["binary_sha256"] = "d" * 64
            row["companion_id"] = "correctness-local-cell-custatevec"
            records.append(row)
        result = self.summarize(records)
        self.assertEqual(result["status"], "PASS_DIAGNOSTIC_SOTA_HOLD")
        self.assertEqual(result["cell_count"], 2)
        definitions = {cell["ratio_definition"] for cell in result["cells"]}
        self.assertEqual(
            definitions,
            {"T_dense/T_OrbitSparse", "T_cuStateVec/T_OrbitSparse"},
        )

    def test_no_verify_timing_is_validated_by_correctness_companion(self):
        records = [
            pair(
                index,
                orbit_accuracy_evaluated=False,
                baseline_accuracy_evaluated=False,
            )
            for index in range(1, 6)
        ]
        result = self.summarize(records)
        self.assertEqual(result["status"], "PASS_DIAGNOSTIC_SOTA_HOLD")
        self.assertEqual(result["cells"][0]["valid_pair_count"], 5)
        del records[-1]["companion_id"]
        held = self.summarize(records)
        self.assertEqual(held["status"], "HOLD")
        self.assertIn("correctness companion_id", held["cells"][0]["hold_reason"])

        missing = self.summarize([pair(index) for index in range(1, 6)], auto_companions=False)
        self.assertEqual(missing["status"], "HOLD")
        self.assertIn("companion was not found", missing["cells"][0]["hold_reason"])

    def test_repeat_and_abba_order_contract_is_fail_closed(self):
        insufficient = [pair(index) for index in range(1, 5)]
        result = self.summarize(insufficient)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("at least 5", result["cells"][0]["hold_reason"])

        noncontiguous = [pair(index) for index in (1, 2, 3, 4, 6)]
        result = self.summarize(noncontiguous)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("contiguous starting at 1", result["cells"][0]["hold_reason"])

        repeated_order = [pair(index) for index in range(1, 6)]
        repeated_order[1]["order"] = "orbit-first"
        result = self.summarize(repeated_order)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("order must alternate", result["cells"][0]["hold_reason"])

    def test_capability_records_are_inventoried_not_compared(self):
        records = [
            {"record_type": "orbitsparse_capability_probe_v1", "passed": True}
        ] + [pair(index) for index in range(1, 6)]
        result = self.summarize(records)
        self.assertEqual(result["status"], "PASS_DIAGNOSTIC_SOTA_HOLD")
        self.assertEqual(result["ignored_record_count"], 2)
        self.assertEqual(
            result["ignored_record_types"]["orbitsparse_capability_probe_v1"], 1
        )
        self.assertEqual(result["correctness_companion_count"], 1)

    def test_unknown_record_type_is_not_silently_ignored(self):
        records = [{"record_type": "typo_research_pair_v1"}] + [
            pair(index) for index in range(1, 6)
        ]
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("unsupported or missing record_type", json.dumps(result["failures"]))

    def test_final_support_density_is_required(self):
        records = [pair(index) for index in range(1, 6)]
        for record in records:
            del record["final_support_density"]
            record["active_blocks"] = 1
        result = self.summarize(records)
        self.assertEqual(result["status"], "HOLD")
        self.assertIn("final_support_density is required", result["cells"][0]["hold_reason"])

    def test_complete_campaign_mixed_jsonl_and_not_applicable_cell(self):
        records = [
            {"record_type": "orbitsparse_research_environment_v1"},
            {"record_type": "orbitsparse_research_resume_v1"},
            {"record_type": "orbitsparse_research_checkpoint_v1"},
            {"record_type": "orbitsparse_research_capability_v1"},
            {"record_type": "orbitsparse_research_backend_event_v1"},
            {"record_type": "orbitsparse_research_analysis_v1"},
            {
                "record_type": "orbitsparse_research_cell_v1",
                "cell_id": "N1.real_remote",
                "topology": "N1",
                "node_count": 1,
                "rank_count": 4,
                "regime": "real_remote",
                "fixture": "research_prototype_real_remote.00",
                "status": "NOT_APPLICABLE",
                "reason": "single_node_has_no_inter_node_transport",
                "planned_pairs": 0,
                "prototype_mode": True,
                "claim_eligible": False,
            },
            {"record_type": "orbitsparse_research_campaign_complete_v1"},
        ]
        cells = (
            ("N1", 1, 4, "local_support"),
            ("N1", 1, 4, "dense_adverse"),
            ("N2", 2, 8, "local_support"),
            ("N2", 2, 8, "real_remote"),
            ("N2", 2, 8, "dense_adverse"),
            ("N4", 4, 16, "local_support"),
            ("N4", 4, 16, "real_remote"),
            ("N4", 4, 16, "dense_adverse"),
        )
        for topology, nodes, ranks, regime in cells:
            cell_id = f"{topology}.{regime}"
            for repeat in range(1, 6):
                row = pair(
                    repeat,
                    cell_id=cell_id,
                    regime=regime,
                    inter_node_bytes=1280 if regime == "real_remote" else 0,
                )
                row["topology"] = topology
                row["node_count"] = nodes
                row["rank_count"] = ranks
                row["final_support_density"] = (
                    1.0 if regime == "dense_adverse" else 1.0 / 4096.0
                )
                records.append(row)
        result = self.summarize(records, require_complete_matrix=True)
        self.assertEqual(result["status"], "PASS_DIAGNOSTIC_SOTA_HOLD")
        self.assertTrue(result["complete_grid_passed"])
        self.assertEqual(result["cell_count"], 8)
        self.assertEqual(
            [cell["cell_id"] for cell in result["not_applicable_cells"]],
            ["N1.real_remote"],
        )


if __name__ == "__main__":
    unittest.main()
