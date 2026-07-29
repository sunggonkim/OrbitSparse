from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts"))

import build_auto_portfolio as portfolio  # noqa: E402
import confirmation_schedule  # noqa: E402
import prepare_jetson_auto_policy_calibrations as prep  # noqa: E402
import run_paper_a_confirmation as campaign  # noqa: E402


CONFIG_PATH = (
    REPOSITORY_ROOT
    / "configs/experiments/jetson-auto-policy-confirmation.json"
)


class JetsonAutoPolicyCampaignTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = campaign.load_config(CONFIG_PATH)

    def plan_variant(self) -> dict[str, object]:
        variant = copy.deepcopy(self.config["variants"][2])
        variant["backend"] = campaign.AUTO_PLAN_BACKEND
        variant["wire_layout"] = "automatic"
        variant["deferred_monomial_epoch"] = True
        variant["affine_phase_compiler"] = True
        variant.pop("calibration_template", None)
        return variant

    def plan_record(
        self,
        algebra_classes: list[str],
        *,
        selector_elapsed_ns: float = 1.0,
    ) -> dict[str, object]:
        gate_count = len(algebra_classes)
        signed_count = algebra_classes.count("signed_monomial")
        selected_sparse = signed_count > gate_count - signed_count
        selected_backend = (
            "block_sparse_cuda"
            if selected_sparse
            else "dense_cuquantum"
        )
        selected_layout = "planned" if selected_sparse else "identity"
        schedule_digest = "sha256:" + ("a" * 64)
        return {
            "backend": campaign.AUTO_PLAN_BACKEND,
            "gates_applied": gate_count,
            "gate_traces": [
                {
                    "gate_index": gate_index,
                    "algebra_class": algebra_class,
                }
                for gate_index, algebra_class in enumerate(algebra_classes)
            ],
            "scheduled_logical_circuit_semantic_digest": schedule_digest,
            "requested_wire_layout": "automatic",
            "wire_layout": selected_layout,
            "deferred_monomial_epoch": True,
            "affine_phase_compiler": True,
            "auto_controller_kind":
                campaign.AUTO_PLAN_CONTROLLER_KIND,
            "auto_using_dense_backend": not selected_sparse,
            "auto_dense_backend": "dense_cuquantum",
            "conversion_attempts": 0,
            "conversion_failures": 0,
            "representation_conversions": 0,
            "conversion_elapsed_ns": 0.0,
            "conversion_host_staging_bytes": 0,
            "conversion_transfer_bytes": 0,
            "conversion_disabled_due_to_export_cap": False,
            "conversion_disabled_due_to_failure": False,
            "conversion_disable_events": 0,
            "conversion_disabled_reason": None,
            "calibration_digest": None,
            "auto_plan_selector_telemetry": {
                "schema_version": 1,
                "policy": campaign.AUTO_PLAN_CONTROLLER_KIND,
                "decision_scope":
                    "scheduled_logical_circuit_before_wire_layout",
                "selected_backend": selected_backend,
                "selected_wire_layout": selected_layout,
                "requested_wire_layout": "automatic",
                "decision_reason": (
                    "strict_majority_with_sparse_batching_enabled"
                    if selected_sparse
                    else "dense_fail_closed"
                ),
                "gate_count": gate_count,
                "signed_monomial_gate_count": signed_count,
                "signed_monomial_gate_fraction":
                    signed_count / gate_count,
                "sparse_threshold_numerator": 1,
                "sparse_threshold_denominator": 2,
                "threshold_comparison": "strictly_greater",
                "tie_break": "dense_cuquantum",
                "deferred_monomial_epoch_required": True,
                "affine_phase_compiler_required": True,
                "deferred_monomial_epoch_enabled": True,
                "affine_phase_compiler_enabled": True,
                "runtime_gate_selector_evaluations": 0,
                "scheduled_logical_circuit_semantic_digest":
                    schedule_digest,
                "selector_elapsed_ns": selector_elapsed_ns,
            },
        }

    def write_v2_config(self, root: Path) -> Path:
        reference_path = root / "heldout-v1.json"
        reference_path.write_text(
            json.dumps(self.config),
            encoding="utf-8",
        )
        config = copy.deepcopy(self.config)
        development_seeds = list(config["instance_seeds"])
        config["instance_seeds"] = [
            104729,
            130363,
            155921,
            181081,
            206369,
        ]
        config["auto_policy_campaign"] = {
            "profile": campaign.AUTO_POLICY_PROFILE_V2,
            "reference_confirmation_config": str(reference_path),
            "reference_confirmation_instance_seeds": development_seeds,
            "development_instance_seeds": development_seeds,
            "development_frozen_before_heldout": True,
            "selector_policy": campaign.AUTO_PLAN_CONTROLLER_KIND,
            "selector_threshold_numerator": 1,
            "selector_threshold_denominator": 2,
            "measurement_batches_per_instance": 5,
            "timed_arm_schedule": "balanced-contiguous-triads-v1",
        }
        config["variants"][2] = self.plan_variant()
        config_path = root / "heldout-v2.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        return config_path

    def test_config_is_exact_heldout_three_arm_5_by_5_design(self) -> None:
        self.assertEqual(
            [variant["id"] for variant in self.config["variants"]],
            ["dense", "certificate", "auto"],
        )
        self.assertEqual(len(self.config["instance_seeds"]), 5)
        self.assertEqual(self.config["thermal_blocks"], list(range(5)))
        self.assertTrue(
            set(self.config["instance_seeds"]).isdisjoint(
                self.config["auto_policy_campaign"][
                    "reference_confirmation_instance_seeds"
                ]
            )
        )
        self.assertEqual(
            [
                family.get("block_bits", self.config["block_bits"])
                for family in self.config["families"]
            ],
            [0, 10, 10, 10],
        )
        self.assertEqual(
            next(
                family["builtin"]
                for family in self.config["families"]
                if family["id"] == "qft"
            ),
            "qft-seeded",
        )
        self.assertEqual(
            self.config["auto_policy_campaign"][
                "calibration_sampling_protocol"
            ],
            {
                "warmups_per_case": 10,
                "samples_per_case": 100,
                "backend_order": "mirrored",
                "density_order": "seeded-permutation",
            },
        )
        auto = self.config["variants"][2]
        self.assertEqual(
            auto["backend"], "auto_cuda_cuquantum_portfolio"
        )
        self.assertIn("{trace_mode}", auto["calibration_template"])

    def test_heldout_v2_config_seals_fresh_split_and_plan_policy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = self.write_v2_config(root)
            config = campaign.load_config(config_path)
            auto_campaign = config["auto_policy_campaign"]
            self.assertEqual(
                auto_campaign["development_instance_seeds"],
                campaign.AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS,
            )
            self.assertTrue(
                set(config["instance_seeds"]).isdisjoint(
                    auto_campaign["development_instance_seeds"]
                )
            )
            auto = config["variants"][2]
            self.assertEqual(auto["backend"], campaign.AUTO_PLAN_BACKEND)
            self.assertEqual(auto["wire_layout"], "automatic")
            self.assertNotIn("calibration_template", auto)

            mutations = (
                (
                    "reused held-out seed",
                    lambda value: value.__setitem__(
                        "instance_seeds",
                        [
                            campaign.AUTO_POLICY_V2_DEVELOPMENT_INSTANCE_SEEDS[
                                0
                            ],
                            *value["instance_seeds"][1:],
                        ],
                    ),
                    "seed partitions",
                ),
                (
                    "unfrozen development split",
                    lambda value: value[
                        "auto_policy_campaign"
                    ].__setitem__(
                        "development_frozen_before_heldout", False
                    ),
                    "development split",
                ),
                (
                    "different selector",
                    lambda value: value[
                        "auto_policy_campaign"
                    ].__setitem__("selector_policy", "runtime-heuristic"),
                    "selector policy",
                ),
                (
                    "different threshold",
                    lambda value: value[
                        "auto_policy_campaign"
                    ].__setitem__("selector_threshold_denominator", 3),
                    "strict-majority threshold",
                ),
                (
                    "calibration template",
                    lambda value: value["variants"][2].__setitem__(
                        "calibration_template",
                        "data/{family}/{effective_seed}.json",
                    ),
                    "not valid",
                ),
            )
            for name, mutate, message in mutations:
                with self.subTest(name=name):
                    corrupted = json.loads(
                        config_path.read_text(encoding="utf-8")
                    )
                    mutate(corrupted)
                    candidate = root / f"{name.replace(' ', '-')}.json"
                    candidate.write_text(
                        json.dumps(corrupted),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, message):
                        campaign.load_config(candidate)

    def test_plan_commands_and_dry_manifest_are_calibration_free(
        self,
    ) -> None:
        variant = self.plan_variant()
        family = self.config["families"][0]
        for role in campaign.INVOCATION_ROLES:
            command = campaign.command_for(
                Path("/audit/sparseq-run"),
                Path("/audit/platform.json"),
                self.config,
                family,
                variant,
                7,
                role=role,
                output=Path("/audit/result.jsonl"),
            )
            self.assertEqual(
                command[command.index("--wire-layout") + 1],
                "automatic",
            )
            self.assertNotIn("--calibration", command)
            self.assertIsNone(
                campaign.calibration_path_for(
                    variant,
                    family,
                    7,
                    role=role,
                )
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = self.write_v2_config(root)
            output = root / "dry-run"
            with mock.patch.object(
                sys,
                "argv",
                [
                    "run_paper_a_confirmation.py",
                    "--config",
                    str(config_path),
                    "--output-dir",
                    str(output),
                    "--dry-run",
                ],
            ):
                self.assertEqual(campaign.main(), 0)
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertFalse(
                manifest[
                    "calibration_preparation_manifest_required_for_production"
                ]
            )
            self.assertEqual(
                manifest["calibration_artifact_inventory"],
                [],
            )
            self.assertEqual(
                manifest["calibration_artifact_inventory_sha256"],
                campaign.canonical_sha256([]),
            )
            self.assertNotIn(
                "calibration_preparation_manifest_sha256",
                manifest,
            )
            self.assertEqual(
                manifest["auto_plan_selector_policy_digest"],
                campaign.auto_plan_selector_policy_digest(),
            )
            self.assertEqual(
                manifest["auto_plan_selector_source_path"],
                "apps/sparseq_run.cpp",
            )
            self.assertRegex(
                manifest["auto_plan_selector_source_sha256"],
                r"^[0-9a-f]{64}$",
            )
            self.assertEqual(
                manifest["source_git_head"],
                campaign.production_source_git_head(),
            )

    def test_final_commands_only_set_approximation_witness_for_budgeted_backend(
        self,
    ) -> None:
        family = self.config["families"][0]
        output = Path("/audit/result.jsonl")
        for variant in self.config["variants"]:
            for role in campaign.INVOCATION_ROLES:
                command = campaign.command_for(
                    Path("/audit/sparseq-run"),
                    Path("/audit/platform.json"),
                    self.config,
                    family,
                    variant,
                    7,
                    role=role,
                    output=output,
                )
                self.assertNotIn(
                    "--approximation-selection-witness", command
                )
                self.assertNotIn(
                    "--no-approximation-selection-witness", command
                )

        budgeted = copy.deepcopy(self.config["variants"][1])
        budgeted["backend"] = "block_sparse_budgeted_cuda"
        for role in campaign.INVOCATION_ROLES:
            budgeted_command = campaign.command_for(
                Path("/audit/sparseq-run"),
                Path("/audit/platform.json"),
                self.config,
                family,
                budgeted,
                7,
                role=role,
                output=output,
            )
            self.assertNotIn(
                "--approximation-selection-witness", budgeted_command
            )
            self.assertEqual(
                budgeted_command.count(
                    "--no-approximation-selection-witness"
                ),
                1,
            )

    def test_schedule_has_100_contiguous_balanced_triads(self) -> None:
        schedule = confirmation_schedule.build_schedule(
            instance_seeds=self.config["instance_seeds"],
            layout_seeds=self.config["layout_seeds"],
            system_replicates=self.config["system_replicates"],
            thermal_blocks=self.config["thermal_blocks"],
            cells=self.config["families"],
            variants=[
                variant["id"] for variant in self.config["variants"]
            ],
            campaign_seed=self.config["campaign_seed"],
            balanced_contiguous_variants=True,
        )
        evidence = campaign.validate_balanced_triad_schedule(
            schedule,
            {family["id"] for family in self.config["families"]},
        )
        self.assertEqual(len(schedule), 300)
        self.assertEqual(evidence["pair_count"], 100)
        self.assertLessEqual(
            max(evidence["permutation_counts"].values())
            - min(evidence["permutation_counts"].values()),
            1,
        )
        self.assertEqual(
            schedule,
            confirmation_schedule.build_schedule(
                instance_seeds=self.config["instance_seeds"],
                layout_seeds=self.config["layout_seeds"],
                system_replicates=self.config["system_replicates"],
                thermal_blocks=self.config["thermal_blocks"],
                cells=self.config["families"],
                variants=[
                    variant["id"] for variant in self.config["variants"]
                ],
                campaign_seed=self.config["campaign_seed"],
                balanced_contiguous_variants=True,
            ),
        )

    def test_trace_mode_calibration_paths_are_role_specific(self) -> None:
        auto = self.config["variants"][2]
        family = self.config["families"][0]
        seed = campaign.effective_seed(
            instance_seed=self.config["instance_seeds"][0],
            layout_seed=self.config["layout_seeds"][0],
            family_id=family["id"],
        )
        timed = campaign.calibration_path_for(
            auto, family, seed, role=campaign.TIMED_ROLE
        )
        correctness = campaign.calibration_path_for(
            auto, family, seed, role=campaign.CORRECTNESS_REPLAY_ROLE
        )
        support = campaign.calibration_path_for(
            auto, family, seed, role=campaign.SUPPORT_TRACE_REPLAY_ROLE
        )
        self.assertEqual(timed, correctness)
        self.assertNotEqual(timed, support)
        self.assertEqual(timed.parent.name, "trace-off")
        self.assertEqual(support.parent.name, "trace-on")

    def test_frozen_domains_cover_every_possible_schedule_density(self) -> None:
        self.assertEqual(len(prep.density_grid(18, 0)), 19)
        self.assertEqual(prep.density_grid(18, 0)[0], 2.0**-18)
        self.assertEqual(len(prep.density_grid(18, 10)), 9)
        self.assertEqual(prep.density_grid(18, 10)[0], 2.0**-8)
        for block_bits in (0, 10):
            points = [
                {
                    "active_block_ratio": ratio,
                    "sparse_gate_ns": 2.0,
                    "dense_gate_ns": 3.0,
                }
                for ratio in prep.density_grid(18, block_bits)
            ]
            prep.validate_density_coverage(
                {"points": points}, 18, block_bits
            )
            logical_blocks = 1 << (18 - block_bits)
            for active_blocks in range(1, logical_blocks + 1):
                ratio = active_blocks / logical_blocks
                self.assertGreaterEqual(ratio, points[0]["active_block_ratio"])
                self.assertLessEqual(ratio, points[-1]["active_block_ratio"])

    def test_training_command_and_rows_bind_materialized_boundary(
        self,
    ) -> None:
        spec = prep.CostClassSpec(4, 2, "mixing", "E", "")
        member = prep.TrainingMember(
            spec=spec,
            member=0,
            seed=41,
            targets=(3,),
            controls=(),
        )
        command = prep.gate_command(
            Path("/audit/cuda_gate_bench"),
            member,
            "trace-off",
        )
        boundary_index = command.index("--measurement-boundary")
        self.assertEqual(
            command[boundary_index + 1], "apply-gate-finalize"
        )
        finiteness_index = command.index("--finiteness-mode")
        self.assertEqual(
            command[finiteness_index + 1],
            "runtime-scan",
        )

        # A mixing gate does not use the external-diagonal fast path, so the
        # benchmark serializes an effective ``none`` precondition despite the
        # conservative command mode.  External diagonal gates are
        # different: an earlier mixing gate can clear the finite-state
        # certificate, and both production observer modes must therefore
        # measure the mandatory runtime scan instead of assuming a certificate.
        external_diagonal = prep.CostClassSpec(
            4, 2, "general_diagonal", "E", "I"
        )
        external_member = prep.TrainingMember(
            spec=external_diagonal,
            member=0,
            seed=43,
            targets=(3,),
            controls=(0,),
        )
        for trace_mode in prep.TRACE_MODES:
            with self.subTest(
                trace_mode=trace_mode,
                cost_class="external_general_diagonal",
            ):
                diagonal_command = prep.gate_command(
                    Path("/audit/cuda_gate_bench"),
                    external_member,
                    trace_mode,
                )
                mode_index = diagonal_command.index("--finiteness-mode")
                self.assertEqual(
                    diagonal_command[mode_index + 1],
                    "runtime-scan",
                )

        rows: list[dict[str, object]] = []
        for density in prep.density_grid(spec.qubits, spec.block_bits):
            for order in ("dense_then_sparse", "sparse_then_dense"):
                for iteration in range(prep.PRODUCTION_SAMPLES):
                    rows.append(
                        {
                            "record_type": "cuda_gate_raw",
                            "backend": "block_sparse_cuda",
                            "backend_order_protocol":
                                "paired_mirrored_dense_sparse_v1",
                            "density_order_protocol":
                                "seeded_density_permutation_v1",
                            "backend_pair_order": order,
                            "case_id": f"case-{density}-{order}",
                            "gate_scratch_reuse": True,
                            "measurement_boundary":
                                "apply_gate_then_finalize_v1",
                            "finiteness_precondition": "none",
                            "timing_scope": (
                                "host_wall_Backend::ApplyGate_plus_"
                                "Backend::Finalize"
                            ),
                            "boundary_finalize_invoked": True,
                            "elapsed_ns": 3.0,
                            "apply_gate_elapsed_ns": 1.0,
                            "boundary_finalize_elapsed_ns": 2.0,
                            "metadata_program_actions_pending": 1,
                            "metadata_program_actions_flushed": 0,
                            "metadata_epoch_depth": 1,
                            "metadata_program_flushed": False,
                            "data_motion": "metadata_affine_compose",
                            "boundary_finalization_actions": 1,
                            "boundary_finalization_metadata_bytes_read": 8,
                            "boundary_finalization_metadata_bytes_written": 8,
                            "boundary_backend_finalization_elapsed_ns": 1.5,
                            "post_boundary_metadata_program_actions_pending":
                                0,
                            "active_block_ratio": density,
                            "warmup_iterations": prep.PRODUCTION_WARMUPS,
                            "measured_iterations":
                                prep.PRODUCTION_SAMPLES,
                            "iteration": iteration,
                        }
                    )
        with mock.patch.object(
            prep.campaign, "load_jsonl", return_value=rows
        ):
            prep.validate_member_raw(Path("/audit/gate.jsonl"), member)

        external_rows = copy.deepcopy(rows)
        for row in external_rows:
            row["finiteness_precondition"] = "runtime_scan_included"
        with mock.patch.object(
            prep.campaign,
            "load_jsonl",
            return_value=external_rows,
        ):
            prep.validate_member_raw(
                Path("/audit/external-diagonal.jsonl"),
                external_member,
            )

        corrupted = copy.deepcopy(rows)
        corrupted[0]["timing_scope"] = "host_wall_Backend::ApplyGate"
        with mock.patch.object(
            prep.campaign, "load_jsonl", return_value=corrupted
        ):
            with self.assertRaisesRegex(ValueError, "boundary evidence"):
                prep.validate_member_raw(
                    Path("/audit/gate.jsonl"), member
                )

        corrupted_finiteness = copy.deepcopy(rows)
        corrupted_finiteness[0]["finiteness_precondition"] = (
            "known_finite_certificate"
        )
        with mock.patch.object(
            prep.campaign,
            "load_jsonl",
            return_value=corrupted_finiteness,
        ):
            with self.assertRaisesRegex(ValueError, "finiteness precondition"):
                prep.validate_member_raw(
                    Path("/audit/gate.jsonl"), member
                )

    def test_frozen_class_members_are_deterministic_and_independent(
        self,
    ) -> None:
        training_seeds = self.config["auto_policy_campaign"][
            "calibration_training_seeds"
        ]
        members = prep.frozen_training_members(
            18, 10, training_seeds
        )
        self.assertEqual(members, prep.frozen_training_members(
            18, 10, training_seeds
        ))
        by_class: dict[str, list[prep.TrainingMember]] = {}
        for member in members:
            by_class.setdefault(member.spec.key, []).append(member)
        self.assertEqual(len(by_class), 22)
        for class_members in by_class.values():
            self.assertEqual(len(class_members), 2)
            self.assertEqual(
                len({member.seed for member in class_members}), 2
            )
            self.assertEqual(
                len({
                    (member.targets, member.controls)
                    for member in class_members
                }),
                2,
            )
        realized: set[int] = set()
        for block_bits in (0, 10):
            for trace_mode in prep.TRACE_MODES:
                for base_member in prep.frozen_training_members(
                    18, block_bits, training_seeds
                ):
                    member = prep.trace_specific_member(
                        base_member, trace_mode
                    )
                    member_seeds = prep.realized_member_seeds(member)
                    self.assertTrue(realized.isdisjoint(member_seeds))
                    realized.update(member_seeds)
        heldout = set(self.config["instance_seeds"]) | {
            campaign.effective_seed(
                instance_seed=instance_seed,
                layout_seed=layout_seed,
                family_id=family["id"],
            )
            for instance_seed in self.config["instance_seeds"]
            for layout_seed in self.config["layout_seeds"]
            for family in self.config["families"]
        }
        self.assertTrue(realized.isdisjoint(heldout))

    def test_conservative_class_curve_is_deterministic_and_delays_dense(
        self,
    ) -> None:
        curves = [
            {
                "source_files": [f"member-{index}.jsonl"],
                "selected_record_count": 400,
                "domain": {"gate_semantic_digest": f"digest-{index}"},
                "points": [
                    {
                        "active_block_ratio": 0.25,
                        "sparse_gate_ns": sparse,
                        "dense_gate_ns": dense,
                        "matched_context_count": 2,
                        "samples_per_backend": 200,
                    },
                    {
                        "active_block_ratio": 1.0,
                        "sparse_gate_ns": sparse + 1.0,
                        "dense_gate_ns": dense + 1.0,
                        "matched_context_count": 2,
                        "samples_per_backend": 200,
                    },
                ],
            }
            for index, (sparse, dense) in enumerate(
                ((10.0, 20.0), (12.0, 18.0))
            )
        ]
        validations = [
            ("digest-0", "class", {}),
            ("digest-1", "class", {}),
            ("digest-0", "class", {}),
        ]
        with mock.patch.object(
            prep.portfolio_builder,
            "validate_curve",
            side_effect=validations,
        ):
            result = prep.conservative_class_curve(curves)
        self.assertEqual(result["points"][0]["sparse_gate_ns"], 10.0)
        self.assertEqual(result["points"][0]["dense_gate_ns"], 20.0)
        self.assertEqual(
            result["order_evidence"]["representative_count"], 2
        )

    def test_builder_rejects_run_or_dynamic_schedule_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "plan-only"):
            portfolio.extract_planned_gate_digests(
                {"schema_version": 1, "record_type": "run"},
                {},
                "run.json",
            )
        with self.assertRaisesRegex(ValueError, "prohibited dynamic"):
            portfolio.extract_planned_gate_digests(
                {
                    "schema_version": 1,
                    "record_type": "plan",
                    "status": "PASS",
                    "backend_constructed": False,
                    "backend_initialized": False,
                    "gates_executed": 0,
                    "state_observations": 0,
                    "calibration_digest": None,
                    "elapsed_ns": 1.0,
                },
                {},
                "leaky-plan.json",
            )

    def test_dry_run_counts_are_exact(self) -> None:
        summary = prep.dry_run_summary(
            self.config, prep.campaign_cells(self.config)
        )
        self.assertEqual(summary["plan_records"], 40)
        self.assertEqual(summary["portfolios"], 40)
        self.assertEqual(summary["unique_cost_classes"], 29)
        self.assertEqual(summary["representative_curves"], 116)
        self.assertEqual(summary["gate_samples"], 529600)
        self.assertEqual(summary["conversion_cases"], 8)
        self.assertEqual(summary["conversion_samples"], 800)

    def test_policy_digest_roles_bind_state_and_separate_observers(
        self,
    ) -> None:
        def record(execution: str, observer: str) -> dict[str, str]:
            return {
                "execution_policy_digest": execution,
                "execution_policy_digest_algorithm": "sha256",
                "execution_policy_digest_scope":
                    campaign.EXECUTION_POLICY_DIGEST_SCOPE,
                "observer_evidence_policy_digest": observer,
                "observer_evidence_policy_digest_algorithm": "sha256",
                "observer_evidence_policy_digest_scope":
                    campaign.OBSERVER_EVIDENCE_POLICY_DIGEST_SCOPE,
            }

        execution = "sha256:" + ("a" * 64)
        campaign.validate_role_policy_relationships(
            record(execution, "sha256:" + ("b" * 64)),
            record(execution, "sha256:" + ("c" * 64)),
            record(execution, "sha256:" + ("d" * 64)),
        )
        with self.assertRaisesRegex(ValueError, "state-evolution"):
            campaign.validate_role_policy_relationships(
                record(execution, "sha256:" + ("b" * 64)),
                record("sha256:" + ("e" * 64), "sha256:" + ("c" * 64)),
                record(execution, "sha256:" + ("d" * 64)),
            )

    def test_auto_selector_telemetry_is_mandatory(self) -> None:
        auto = self.config["variants"][2]
        with self.assertRaisesRegex(
            ValueError, "selector telemetry is missing"
        ):
            campaign.selector_decision_path_digest(
                {},
                auto,
                role_label="test auto",
            )

    def test_plan_selector_seals_strict_majority_and_excludes_timing(
        self,
    ) -> None:
        variant = self.plan_variant()
        sparse = self.plan_record(
            ["signed_monomial", "signed_monomial", "mixing"]
        )
        sparse_digest = campaign.selector_decision_path_digest(
            sparse,
            variant,
            role_label="plan sparse",
        )
        self.assertRegex(str(sparse_digest), r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(
            sparse["auto_plan_selector_telemetry"]["selected_backend"],
            "block_sparse_cuda",
        )
        different_timing = copy.deepcopy(sparse)
        different_timing["auto_plan_selector_telemetry"][
            "selector_elapsed_ns"
        ] = 999.0
        self.assertEqual(
            campaign.selector_decision_path_digest(
                different_timing,
                variant,
                role_label="plan sparse replay",
            ),
            sparse_digest,
        )

        tie = self.plan_record(["signed_monomial", "mixing"])
        tie_digest = campaign.selector_decision_path_digest(
            tie,
            variant,
            role_label="plan tie",
        )
        self.assertNotEqual(tie_digest, sparse_digest)
        self.assertEqual(
            tie["auto_plan_selector_telemetry"]["selected_backend"],
            "dense_cuquantum",
        )
        self.assertEqual(tie["wire_layout"], "identity")

        item = {
            "task_id": "task-0",
            "pair_id": "pair-0",
            "family": "hybrid",
            "variant": "auto",
            "effective_seed": 7,
            "timed": sparse,
            "selector_decision_path_digest": sparse_digest,
            "replay_selector_decision_path_digest": sparse_digest,
            "trace_selector_decision_path_digest": sparse_digest,
        }
        inventory = campaign.auto_selector_decision_path_inventory([item])
        self.assertEqual(len(inventory), 1)
        corrupted = copy.deepcopy(item)
        corrupted["trace_selector_decision_path_digest"] = tie_digest
        with self.assertRaisesRegex(
            ValueError,
            "timed/correctness/support",
        ):
            campaign.auto_selector_decision_path_inventory([corrupted])

    def test_v2_timed_arms_charge_transformation_preprocessing_once(
        self,
    ) -> None:
        v2_config = {
            "auto_policy_campaign": {
                "profile": campaign.AUTO_POLICY_PROFILE_V2,
            }
        }
        common_timing = {
            "elapsed_ns": 100.0,
            "transformation_preprocessing_elapsed_ns": 5.0,
            "elapsed_ns_including_transformation_preprocessing": 105.0,
        }
        for variant in self.config["variants"][:2]:
            with self.subTest(variant=variant["id"]):
                campaign.validate_v2_timed_transformation_accounting(
                    dict(common_timing),
                    v2_config,
                    variant,
                    role=campaign.TIMED_ROLE,
                    role_label=f"timed {variant['id']}",
                )

        variant = self.plan_variant()
        record = self.plan_record(
            ["signed_monomial", "signed_monomial", "mixing"],
            selector_elapsed_ns=1.0,
        )
        record.update(common_timing)
        campaign.validate_v2_timed_transformation_accounting(
            record,
            v2_config,
            variant,
            role=campaign.TIMED_ROLE,
            role_label="timed auto",
        )

        mutations = (
            (
                "integer inclusive",
                lambda value: value.__setitem__(
                    "elapsed_ns_including_transformation_preprocessing",
                    105,
                ),
                "timing fields",
            ),
            (
                "negative transformation",
                lambda value: value.__setitem__(
                    "transformation_preprocessing_elapsed_ns",
                    -1.0,
                ),
                "timing fields",
            ),
            (
                "double-charged preprocessing",
                lambda value: value.__setitem__(
                    "elapsed_ns_including_transformation_preprocessing",
                    110.0,
                ),
                "charged exactly once",
            ),
            (
                "selector outside preprocessing",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("selector_elapsed_ns", 6.0),
                "not contained",
            ),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(record)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    campaign.validate_v2_timed_transformation_accounting(
                        corrupted,
                        v2_config,
                        variant,
                        role=campaign.TIMED_ROLE,
                        role_label=f"timed auto {name}",
                    )

        # The new claim metric is scoped only to v2 timed records.
        campaign.validate_v2_timed_transformation_accounting(
            {},
            self.config,
            self.config["variants"][0],
            role=campaign.TIMED_ROLE,
            role_label="heldout-v1 timed dense",
        )
        campaign.validate_v2_timed_transformation_accounting(
            {},
            v2_config,
            variant,
            role=campaign.CORRECTNESS_REPLAY_ROLE,
            role_label="heldout-v2 correctness auto",
        )

    def test_plan_selector_rejects_hostile_telemetry_mutations(
        self,
    ) -> None:
        variant = self.plan_variant()
        record = self.plan_record(
            ["signed_monomial", "signed_monomial", "mixing"]
        )
        mutations = (
            (
                "missing schema field",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].pop("tie_break"),
                "telemetry schema",
            ),
            (
                "fabricated algebra count",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("signed_monomial_gate_count", 3),
                "identity/counts",
            ),
            (
                "untyped algebra fraction",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("signed_monomial_gate_fraction", 1),
                "identity/counts",
            ),
            (
                "wrong backend",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("selected_backend", "dense_cuquantum"),
                "choice/layout",
            ),
            (
                "wrong effective layout",
                lambda value: value.__setitem__("wire_layout", "identity"),
                "choice/layout",
            ),
            (
                "detached schedule digest",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__(
                    "scheduled_logical_circuit_semantic_digest",
                    "sha256:" + ("b" * 64),
                ),
                "identity/counts",
            ),
            (
                "disabled actual policy",
                lambda value: value.__setitem__(
                    "deferred_monomial_epoch", False
                ),
                "sparse-policy flags",
            ),
            (
                "runtime gate selector",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("runtime_gate_selector_evaluations", 1),
                "identity/counts",
            ),
            (
                "nonfinite selector time",
                lambda value: value[
                    "auto_plan_selector_telemetry"
                ].__setitem__("selector_elapsed_ns", math.nan),
                "identity/counts",
            ),
            (
                "representation conversion",
                lambda value: value.__setitem__(
                    "representation_conversions", 1
                ),
                "conversion/representation",
            ),
            (
                "untyped zero conversion time",
                lambda value: value.__setitem__(
                    "conversion_elapsed_ns", 0
                ),
                "conversion/representation",
            ),
            (
                "trace algebra rewrite",
                lambda value: value["gate_traces"][0].__setitem__(
                    "algebra_class", "mixing"
                ),
                "identity/counts",
            ),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(record)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    campaign.selector_decision_path_digest(
                        corrupted,
                        variant,
                        role_label=f"hostile plan {name}",
                    )

    def test_selector_path_requires_typed_sparse_prefix_and_dense_suffix(
        self,
    ) -> None:
        auto = self.config["variants"][2]

        def decision(
            gate_index: int,
            *,
            reason: str,
            choice: str,
            conversion: bool,
            sparse_domain: bool,
        ) -> dict[str, object]:
            return {
                "gate_index": gate_index,
                "gate_semantic_digest": f"gate-{gate_index}",
                "cost_class_key": f"class-{gate_index}",
                "online_choice": choice,
                "reason": reason,
                "curve_matched": sparse_domain,
                "schedule_matched": True,
                "active_block_ratio_valid": sparse_domain,
                "density_in_domain": sparse_domain,
                "predicted_dense_win": conversion,
                "horizon_in_domain": sparse_domain,
                "offline_oracle_prefers_vendor": conversion,
                "conversion_triggered": conversion,
                "consecutive_dense_wins": int(conversion),
                "remaining_gates": 3 - gate_index,
                "horizon_covered_gates": 3 - gate_index,
                "active_block_ratio": 0.5,
                "predicted_sparse_gate_ns": 2.0,
                "predicted_vendor_gate_ns": 1.0,
                "predicted_offline_oracle_gate_ns": 1.0,
                "predicted_remaining_fixed_sparse_ns": 4.0,
                "predicted_remaining_fixed_vendor_ns": 3.0,
                "predicted_remaining_offline_oracle_ns": 3.0,
                "predicted_online_counterfactual_ns": 3.0,
                "predicted_regret_input_ns": 0.0,
                "calibrated_conversion_ns": 1.0,
                "selector_elapsed_ns": 1.0,
            }

        converted = {
            "qubits": 3,
            "gates_applied": 3,
            "gate_traces": [
                {
                    "gate_index": index,
                    "gate_semantic_digest": f"gate-{index}",
                }
                for index in range(3)
            ],
            "conversion_attempts": 1,
            "conversion_failures": 0,
            "representation_conversions": 1,
            "conversion_elapsed_ns": 1.0,
            "conversion_host_staging_bytes": 128,
            "conversion_transfer_bytes": 1,
            "elapsed_ns": 10.0,
            "conversion_disabled_due_to_export_cap": False,
            "conversion_disabled_due_to_failure": False,
            "conversion_disable_events": 0,
            "conversion_disabled_reason": None,
            "auto_using_dense_backend": True,
            "auto_dense_backend": "dense_cuquantum",
            "auto_controller_kind":
                "multi_signature_remaining_horizon_portfolio",
            "portfolio_selector_telemetry": {
                "sparse_decision_gates": 2,
                "matched_signature_gates": 2,
                "signature_ood_gates": 0,
                "schedule_ood_gates": 0,
                "density_ood_gates": 0,
                "horizon_ood_evaluations": 0,
                "predicted_dense_win_gates": 1,
                "break_even_evaluations": 1,
                "amortized_conversion_decisions": 1,
                "nonamortized_conversion_decisions": 0,
                "predicted_fixed_sparse_prefix_ns": 6.0,
                "predicted_fixed_vendor_prefix_ns": 3.0,
                "predicted_offline_oracle_prefix_ns": 3.0,
                "predicted_online_prefix_ns": 6.0,
                "selector_elapsed_ns": 3.0,
                "decision_domain_coverage": 1.0,
                "decisions": [
                    decision(
                        0,
                        reason="sparse_predicted_winner",
                        choice="block_sparse_cuda",
                        conversion=False,
                        sparse_domain=True,
                    ),
                    decision(
                        1,
                        reason="converted",
                        choice="dense_cuquantum",
                        conversion=True,
                        sparse_domain=True,
                    ),
                    decision(
                        2,
                        reason="dense_resident",
                        choice="dense_cuquantum",
                        conversion=False,
                        sparse_domain=False,
                    ),
                ],
            },
        }
        digest = campaign.selector_decision_path_digest(
            converted,
            auto,
            role_label="converted auto",
            expected_gate_semantic_digests=[
                "gate-0",
                "gate-1",
                "gate-2",
            ],
            expected_cost_class_keys=[
                "class-0",
                "class-1",
                "class-2",
            ],
        )
        self.assertRegex(str(digest), r"^sha256:[0-9a-f]{64}$")

        numeric_schema_mutations = (
            (
                "boolean selector counter",
                lambda value: value["portfolio_selector_telemetry"].__setitem__(
                    "signature_ood_gates", False
                ),
                "selector counters",
            ),
            (
                "floating selector counter",
                lambda value: value["portfolio_selector_telemetry"].__setitem__(
                    "schedule_ood_gates", 0.0
                ),
                "selector counters",
            ),
            (
                "integer selector float",
                lambda value: value["portfolio_selector_telemetry"].__setitem__(
                    "decision_domain_coverage", 1
                ),
                "selector floating-point telemetry",
            ),
            (
                "nonfinite selector float",
                lambda value: value["portfolio_selector_telemetry"].__setitem__(
                    "selector_elapsed_ns", math.inf
                ),
                "selector floating-point telemetry",
            ),
            (
                "boolean conversion counter",
                lambda value: value.__setitem__("conversion_attempts", True),
                "conversion counters",
            ),
            (
                "floating conversion counter",
                lambda value: value.__setitem__("conversion_failures", 0.0),
                "conversion counters",
            ),
            (
                "integer conversion float",
                lambda value: value.__setitem__("conversion_elapsed_ns", 1),
                "conversion accounting",
            ),
            (
                "boolean decision counter",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("remaining_gates", True),
                "decision counters",
            ),
            (
                "floating decision counter",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("horizon_covered_gates", 3.0),
                "decision counters",
            ),
            (
                "integer decision float",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("active_block_ratio", 1),
                "decision floating-point telemetry",
            ),
            (
                "nonfinite decision float",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("predicted_sparse_gate_ns", math.nan),
                "decision floating-point telemetry",
            ),
        )
        for name, mutate, message in numeric_schema_mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(converted)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    campaign.selector_decision_path_digest(
                        corrupted,
                        auto,
                        role_label=f"numeric schema {name}",
                        expected_gate_semantic_digests=[
                            "gate-0",
                            "gate-1",
                            "gate-2",
                        ],
                        expected_cost_class_keys=[
                            "class-0",
                            "class-1",
                            "class-2",
                        ],
                    )

        hostile_mutations = (
            (
                "gate digest",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("gate_semantic_digest", "detached-gate"),
                "unmatched or invalid",
            ),
            (
                "cost class",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("cost_class_key", "arbitrary-class"),
                "unmatched or invalid",
            ),
            (
                "reason",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("reason", "banana"),
                "sparse decision prefix",
            ),
            (
                "building reason",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("reason", "building_dense_win_streak"),
                "reason/model flags",
            ),
            (
                "converted oracle",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][1].__setitem__(
                    "offline_oracle_prefers_vendor", False
                ),
                "reason/model flags",
            ),
            (
                "predicted flag",
                lambda value: value["portfolio_selector_telemetry"][
                    "decisions"
                ][0].__setitem__("predicted_dense_win", "true"),
                "reason/model flags",
            ),
            (
                "predicted counter",
                lambda value: value["portfolio_selector_telemetry"].__setitem__(
                    "predicted_dense_win_gates", 999
                ),
                "sparse-prefix/conversion path",
            ),
        )
        for name, mutate, message in hostile_mutations:
            with self.subTest(name=name):
                corrupted = copy.deepcopy(converted)
                mutate(corrupted)
                with self.assertRaisesRegex(ValueError, message):
                    campaign.selector_decision_path_digest(
                        corrupted,
                        auto,
                        role_label=f"hostile {name}",
                        expected_gate_semantic_digests=[
                            "gate-0",
                            "gate-1",
                            "gate-2",
                        ],
                        expected_cost_class_keys=[
                            "class-0",
                            "class-1",
                            "class-2",
                        ],
                    )

        fabricated_no_conversion = copy.deepcopy(converted)
        fabricated_no_conversion.update(
            {
                "conversion_attempts": 0,
                "representation_conversions": 0,
                "auto_using_dense_backend": False,
            }
        )
        with self.assertRaisesRegex(ValueError, "conversion accounting"):
            campaign.selector_decision_path_digest(
                fabricated_no_conversion,
                auto,
                role_label="fabricated no-conversion accounting",
                expected_gate_semantic_digests=[
                    "gate-0",
                    "gate-1",
                    "gate-2",
                ],
                expected_cost_class_keys=[
                    "class-0",
                    "class-1",
                    "class-2",
                ],
            )

        fabricated_conversion = copy.deepcopy(converted)
        fabricated_conversion.update(
            {
                "conversion_elapsed_ns": 0.0,
                "conversion_host_staging_bytes": 0,
                "conversion_transfer_bytes": 0,
            }
        )
        with self.assertRaisesRegex(ValueError, "conversion accounting"):
            campaign.selector_decision_path_digest(
                fabricated_conversion,
                auto,
                role_label="fabricated conversion accounting",
                expected_gate_semantic_digests=[
                    "gate-0",
                    "gate-1",
                    "gate-2",
                ],
                expected_cost_class_keys=[
                    "class-0",
                    "class-1",
                    "class-2",
                ],
            )

        zero = copy.deepcopy(converted)
        zero.update(
            {
                "conversion_attempts": 0,
                "representation_conversions": 0,
                "auto_using_dense_backend": False,
                "conversion_elapsed_ns": 0.0,
                "conversion_host_staging_bytes": 0,
                "conversion_transfer_bytes": 0,
            }
        )
        zero["portfolio_selector_telemetry"].update(
            {
                "sparse_decision_gates": 0,
                "matched_signature_gates": 0,
                "decisions": [],
            }
        )
        with self.assertRaisesRegex(ValueError, "sealed calibration domain"):
            campaign.selector_decision_path_digest(
                zero,
                auto,
                role_label="zero-decision auto",
                expected_gate_semantic_digests=[
                    "gate-0",
                    "gate-1",
                    "gate-2",
                ],
                expected_cost_class_keys=[
                    "class-0",
                    "class-1",
                    "class-2",
                ],
            )

    def test_stale_calibration_binary_git_sha_is_rejected(self) -> None:
        head = "a" * 40
        prep.validate_record_git_sha(
            {"git_sha": "a" * 12},
            head,
            context="test",
        )
        with self.assertRaisesRegex(ValueError, "stale"):
            prep.validate_record_git_sha(
                {"git_sha": "b" * 12},
                head,
                context="test",
            )

    def test_production_campaign_rejects_stale_binary_for_every_role(
        self,
    ) -> None:
        head = "a" * 40
        valid_execution = {"git_sha": head[:12]}
        records = [
            {
                "timed": copy.deepcopy(valid_execution),
                "replay": copy.deepcopy(valid_execution),
                "trace_replay": copy.deepcopy(valid_execution),
            }
        ]
        campaign.validate_campaign_record_git_shas(records, head)

        for field in ("timed", "replay", "trace_replay"):
            with self.subTest(field=field):
                stale = copy.deepcopy(records)
                stale[0][field]["git_sha"] = "b" * 12
                with self.assertRaisesRegex(
                    ValueError,
                    "stale or different binary",
                ):
                    campaign.validate_campaign_record_git_shas(stale, head)

    def test_production_source_git_head_is_full_commit(self) -> None:
        head = campaign.production_source_git_head()
        self.assertRegex(head, r"^[0-9a-f]{40}$")

    def test_checkpoint_schedule_substitution_is_rejected(self) -> None:
        expected = {
            "task_id": "task-0",
            "cell_id": "qft",
            "variant": "auto",
            "effective_seed": 7,
        }
        valid = {**expected, "family": "qft"}
        campaign.validate_checkpoint_schedule_binding(
            valid,
            expected,
            checkpoint="test",
        )
        substituted = {**valid, "effective_seed": 8}
        with self.assertRaisesRegex(ValueError, "sealed schedule"):
            campaign.validate_checkpoint_schedule_binding(
                substituted,
                expected,
                checkpoint="test",
            )

    def test_manifest_verifier_detects_artifact_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "portfolio.json"
            artifact.write_text("{}\n", encoding="utf-8")
            inventory = [prep.artifact_entry(artifact, "portfolio")]
            manifest = {
                "artifact_inventory": inventory,
                "artifact_inventory_sha256":
                    prep.canonical_sha256(inventory),
            }
            prep.verify_artifact_inventory(manifest)
            artifact.write_text('{"changed":true}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                prep.verify_artifact_inventory(manifest)

    def test_manifest_verifier_rejects_nonproduction_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(
                json.dumps({"schema_version": 1}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                ValueError, "unsupported preparation manifest"
            ):
                prep.verify_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
