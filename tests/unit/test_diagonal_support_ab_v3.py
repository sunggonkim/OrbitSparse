from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]
PROCESSOR_PATH = ROOT / "scripts" / "summarize_diagonal_support_ab_v3.py"
SOURCE = (
    ROOT
    / "data"
    / "raw"
    / "jetson"
    / "diagonal-support-ab"
    / "20260726T193900Z-v3-auditable-exploratory"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_diagonal_support_ab_v3", PROCESSOR_PATH
)
assert SPEC is not None and SPEC.loader is not None
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


class DiagonalSupportAbV3Test(unittest.TestCase):
    @staticmethod
    def _manifest() -> dict:
        return summary.decode_json(
            (SOURCE / "manifest.json").read_bytes(), "fixture manifest"
        )

    @staticmethod
    def _artifacts_intact(manifest: dict) -> bool:
        return all(
            pathlib.Path(manifest[name]["path"]).is_file()
            and summary.sha256_file(pathlib.Path(manifest[name]["path"]))
            == manifest[name]["sha256"]
            for name in ("config", "platform_profile", "runner", "binary")
        )

    def test_exhaustive_paired_bootstrap_is_deterministic(self) -> None:
        first = summary.paired_bootstrap_geomean_ci([2.0] * 5)
        second = summary.paired_bootstrap_geomean_ci([2.0] * 5)
        self.assertEqual(first, second)
        self.assertEqual(first["resamples"], 3125)
        self.assertEqual(first["lower"], 2.0)
        self.assertEqual(first["upper"], 2.0)
        self.assertIsNone(first["random_seed"])

    @unittest.skipUnless(SOURCE.is_dir(), "sealed v3 campaign is unavailable")
    def test_sealed_campaign_summary_contract(self) -> None:
        manifest = self._manifest()
        if not self._artifacts_intact(manifest):
            self.skipTest(
                "sealed campaign's externally referenced frozen artifacts "
                "are no longer byte-identical"
            )
        before = {
            path.relative_to(SOURCE).as_posix(): summary.sha256_file(path)
            for path in SOURCE.rglob("*")
            if path.is_file()
        }
        result = summary.summarize(SOURCE)
        after = {
            path.relative_to(SOURCE).as_posix(): summary.sha256_file(path)
            for path in SOURCE.rglob("*")
            if path.is_file()
        }
        self.assertEqual(before, after)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(
            result["qualification"]["classification"], "exploratory_only"
        )
        self.assertIs(result["qualification"]["promotion_eligible"], False)
        self.assertEqual(
            result["launch_order"]["timed_on_first_blocks"], [0, 2, 4]
        )
        self.assertEqual(
            result["launch_order"]["timed_off_first_blocks"], [1, 3]
        )
        self.assertEqual(
            result["correctness_replay"]["differential_records"], 40
        )
        self.assertEqual(
            result["correctness_replay"][
                "fast_on_off_bit_identical_pairs"
            ],
            40,
        )
        self.assertEqual(result["structural_false_zero_events_total"], 0)
        self.assertEqual(len(result["densities"]), 4)
        for density in result["densities"]:
            self.assertEqual(len(density["blocks"]), 5)
            self.assertEqual(
                density["sparse_off_over_sparse_on"][
                    "bootstrap_95_percent_ci"
                ]["resamples"],
                3125,
            )
            for block in density["blocks"]:
                for variant in summary.VARIANTS:
                    for backend in summary.BACKENDS:
                        self.assertEqual(
                            set(block["latency_ns"][variant][backend]),
                            {"p50", "p99", "p99_9"},
                        )
        low = result["densities"][0]["memory_and_work_evidence"]
        low_on = low["contexts"]["on/block_sparse_cuda"]
        self.assertEqual(
            low_on["allocation_bytes"]["current_allocated_bytes"]["p50"],
            534232.0,
        )
        self.assertEqual(
            low_on["allocation_bytes"]["peak_allocated_bytes"]["p99"],
            1058520.0,
        )
        self.assertTrue(
            math.isclose(
                low["sparse_memory_reduction_vs_same_variant_dense"]["on"][
                    "persistent_current_allocated_bytes"
                ]["p50"]["reduction_fraction"],
                1.0 - 534232.0 / 33554432.0,
            )
        )
        self.assertEqual(
            low_on["payload_byte_counters"]["availability"],
            "unavailable_for_exact_byte_claims",
        )
        self.assertEqual(
            low_on["metadata_byte_counters"]["metadata_bytes_read"][
                "availability"
            ],
            "unavailable_for_actual_traffic_claims",
        )
        full = result["densities"][-1]["memory_and_work_evidence"]
        self.assertLess(
            full["sparse_memory_reduction_vs_same_variant_dense"]["on"][
                "peak_allocated_bytes"
            ]["p50"]["reduction_fraction"],
            0.0,
        )
        hashes = result["evidence_hashes"]
        for key in (
            "manifest_sha256",
            "raw_inventory_file_sha256",
            "raw_inventory_digest",
            "processor_aggregate_sha256",
        ):
            self.assertRegex(hashes[key], r"^[0-9a-f]{64}$")

    @unittest.skipUnless(SOURCE.is_dir(), "sealed v3 campaign is unavailable")
    def test_manifest_rejects_unsealed_preflight_and_promotion_labels(
        self,
    ) -> None:
        base = self._manifest()
        cases = (
            ("unsealed", "status", "incomplete", "unsealed"),
            (
                "promotion",
                "promotion_eligible",
                True,
                "promotion-eligible",
            ),
            (
                "qualification",
                "qualification",
                "production",
                "exploratory_only",
            ),
        )
        for name, key, value, error in cases:
            with self.subTest(name=name):
                manifest = copy.deepcopy(base)
                manifest[key] = value
                with self.assertRaisesRegex(summary.ProcessorError, error):
                    summary.validate_exploratory_manifest(manifest)
        preflight = copy.deepcopy(base)
        preflight["clock_preflight"]["status"] = "invalid"
        with self.assertRaisesRegex(summary.ProcessorError, "preflight"):
            summary.validate_exploratory_manifest(preflight)
        extra_label = copy.deepcopy(base)
        extra_label["paper_promotion_eligible"] = True
        with self.assertRaisesRegex(summary.ProcessorError, "key set"):
            summary.validate_exploratory_manifest(extra_label)

    @staticmethod
    def _minimal_schedule() -> tuple[list[dict], list[dict]]:
        schedule: list[dict] = []
        launches: list[dict] = []

        def append_task(
            role: str,
            block: int | None,
            variant: str | None,
            stdout_path: str,
            stderr_path: str,
        ) -> None:
            index = len(schedule)
            task_id = f"{role}:{index}"
            task = {
                "schedule_index": index,
                "task_id": task_id,
                "role": role,
                "block_index": block,
                "variant": variant,
                "pair_position": None,
                "seed": None if block is None else 1000 + block,
                "argv": ["benchmark", task_id],
                "stdout_path": stdout_path,
                "stderr_path": stderr_path,
            }
            schedule.append(task)
            launches.append(
                {
                    "schedule_index": index,
                    "task_id": task_id,
                    "status": "completed",
                    "return_code": 0,
                    "argv": task["argv"],
                }
            )

        append_task(
            "capability_probe",
            None,
            None,
            "raw/capability.stdout.txt",
            "raw/capability.stderr.txt",
        )
        for role in ("timed", "correctness_replay"):
            for block in range(summary.BLOCK_COUNT):
                for variant in summary.VARIANTS:
                    append_task(
                        role,
                        block,
                        variant,
                        f"raw/{role}/block-{block:02d}-{variant}.jsonl",
                        (
                            f"raw/{role}/block-{block:02d}-{variant}"
                            ".stderr.txt"
                        ),
                    )
        assert len(schedule) == 21
        return schedule, launches

    @classmethod
    def _minimal_timed_fixture(
        cls,
    ) -> tuple[dict[str, bytes], dict, dict]:
        schedule, launches = cls._minimal_schedule()
        payloads: dict[str, bytes] = {}
        for task in schedule:
            if task["role"] != "timed":
                continue
            rows: list[dict] = []
            for density in summary.DENSITIES:
                input_blocks = int(density * 1024)
                for backend in summary.BACKENDS:
                    for iteration in range(summary.MEASURED_ITERATIONS):
                        rows.append(
                            {
                                "schema_version": 1,
                                "record_type": "cuda_gate_raw",
                                "requested_block_density": density,
                                "backend": backend,
                                "iteration": iteration,
                                "structural_false_zero_events": 0,
                                "elapsed_ns": 10.0 + iteration,
                                "case_id": (
                                    f"block-{task['block_index']}-"
                                    f"density-{density}"
                                ),
                                "seed": 1000 + task["block_index"],
                                "pre_state_digest": "fnv1a64:test",
                                "gate_semantic_digest": "fnv1a64-gate-v1:test",
                                "warmup_iterations": 10,
                                "measured_iterations": 100,
                                "input_active_blocks": input_blocks,
                                "active_block_ratio": density,
                            }
                        )
                    rows.append(
                        {
                            "record_type": "cuda_gate_finalize",
                            "requested_block_density": density,
                            "backend": backend,
                            "structural_false_zero_events": 0,
                        }
                    )
            payloads[task["stdout_path"]] = b"".join(
                summary.canonical_bytes(row) + b"\n" for row in rows
            )
        return (
            payloads,
            {"schedule": schedule, "launches": launches},
            {},
        )

    def test_independent_timed_index_rejects_incomplete_cell(self) -> None:
        payloads, manifest, config = self._minimal_timed_fixture()
        with mock.patch.object(
            summary.frozen, "validate_jsonl_output", return_value={}
        ):
            indexed, audit = summary.index_timed_rows(
                payloads, manifest, config
            )
        self.assertEqual(len(indexed), 8000)
        self.assertEqual(audit["finalize_rows_validated"], 80)

        broken = dict(payloads)
        first = sorted(broken)[0]
        lines = broken[first].splitlines()
        broken[first] = b"\n".join(lines[:-1]) + b"\n"
        with mock.patch.object(
            summary.frozen, "validate_jsonl_output", return_value={}
        ):
            with self.assertRaisesRegex(
                summary.ProcessorError, "808 records"
            ):
                summary.index_timed_rows(broken, manifest, config)

    def test_independent_timed_index_rejects_false_zero(self) -> None:
        payloads, manifest, config = self._minimal_timed_fixture()
        broken = dict(payloads)
        first = sorted(broken)[0]
        lines = broken[first].splitlines()
        row = summary.decode_json(lines[0], "first row")
        row["structural_false_zero_events"] = 1
        lines[0] = summary.canonical_bytes(row)
        broken[first] = b"\n".join(lines) + b"\n"
        with mock.patch.object(
            summary.frozen, "validate_jsonl_output", return_value={}
        ):
            with self.assertRaisesRegex(
                summary.ProcessorError, "false-zero"
            ):
                summary.index_timed_rows(broken, manifest, config)

    def test_inventory_rejects_raw_tampering(self) -> None:
        schedule, _launches = self._minimal_schedule()
        with tempfile.TemporaryDirectory() as temporary:
            raw_dir = pathlib.Path(temporary)
            paths = {
                task[field]
                for task in schedule
                for field in ("stdout_path", "stderr_path")
            }
            paths.update(
                {
                    "environment/environment.json",
                    "environment/clock-preflight.json",
                }
            )
            entries: list[dict] = []
            for index, relative in enumerate(sorted(paths)):
                path = raw_dir / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = f"fixture-{index}\n".encode()
                path.write_bytes(payload)
                entries.append(
                    {
                        "path": relative,
                        "sha256": summary.sha256_bytes(payload),
                        "bytes": len(payload),
                        "records": None,
                    }
                )
            inventory = {
                "schema_version": 1,
                "experiment": summary.EXPERIMENT,
                "files": entries,
                "inventory_digest": summary.sha256_bytes(
                    summary.canonical_bytes(entries)
                ),
            }
            inventory_bytes = summary.canonical_bytes(inventory) + b"\n"
            (raw_dir / "raw-inventory.json").write_bytes(inventory_bytes)
            manifest = {
                "schedule": schedule,
                "environment": {
                    "path": "environment/environment.json"
                },
                "clock_preflight": {
                    "sealed_copy_sha256": "a" * 64
                },
                "raw_inventory": {
                    "path": "raw-inventory.json",
                    "sha256": summary.sha256_bytes(inventory_bytes),
                    "inventory_digest": inventory["inventory_digest"],
                    "files": len(entries),
                },
            }
            payloads, loaded_entries, loaded_inventory = (
                summary.load_and_verify_inventory(raw_dir, manifest)
            )
            self.assertEqual(len(payloads), 44)
            self.assertEqual(loaded_entries, entries)
            self.assertEqual(loaded_inventory, inventory_bytes)
            target = raw_dir / entries[0]["path"]
            target.write_bytes(b"tampered\n")
            with self.assertRaisesRegex(
                summary.ProcessorError, "hash or size differs"
            ):
                summary.load_and_verify_inventory(raw_dir, manifest)

    @unittest.skipUnless(SOURCE.is_dir(), "sealed v3 campaign is unavailable")
    def test_frozen_verifier_rejects_timed_raw_tampering(self) -> None:
        manifest = self._manifest()
        if not self._artifacts_intact(manifest):
            self.skipTest(
                "sealed campaign's externally referenced frozen artifacts "
                "are no longer byte-identical"
            )
        with tempfile.TemporaryDirectory() as temporary:
            clone = pathlib.Path(temporary) / "campaign"
            shutil.copytree(SOURCE, clone, copy_function=os.link)
            target = clone / "raw" / "timed" / "block-00-on.jsonl"
            payload = target.read_bytes()
            replacement = target.with_name(".tampered.jsonl")
            replacement.write_bytes(payload.replace(b'"elapsed_ns":', b'"elapsed_ns":9', 1))
            os.replace(replacement, target)
            with self.assertRaisesRegex(
                summary.ProcessorError,
                "frozen verifier rejected campaign.*changed",
            ):
                summary.summarize(clone)

    def test_atomic_no_clobber_and_raw_output_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            destination = root / "processed" / "summary.json"
            summary.atomic_write_json_new(destination, {"status": "PASS"})
            original = destination.read_bytes()
            with self.assertRaisesRegex(
                summary.ProcessorError, "refusing to replace"
            ):
                summary.atomic_write_json_new(destination, {"status": "FAIL"})
            self.assertEqual(destination.read_bytes(), original)

            raw = root / "raw"
            raw.mkdir()
            with self.assertRaisesRegex(
                summary.ProcessorError, "inside the raw"
            ):
                summary.write_summary(raw, raw / "summary.json")


if __name__ == "__main__":
    unittest.main()
