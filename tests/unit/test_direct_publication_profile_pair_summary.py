from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    ROOT
    / "scripts"
    / "summarize_direct_publication_profile_pair.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_direct_publication_profile_pair",
    MODULE_PATH,
)
assert SPEC is not None and SPEC.loader is not None
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


def stage(total_ns: float, instances: int) -> dict[str, float | int]:
    return {
        "total_ns": total_ns,
        "instances": instances,
        "average_ns": total_ns / instances,
        "symbol_rows": 1,
        "fraction_of_kernel_time": 0.1,
    }


def api(total_ns: float, calls: int) -> dict[str, float | int]:
    return {
        "total_ns": total_ns,
        "calls": calls,
        "average_ns": total_ns / calls,
        "symbol_rows": 1,
        "fraction_of_api_time": 0.1,
    }


def manifest(mode: str, output: str) -> dict[str, object]:
    on = mode == "on"
    return {
        "schema_version": 2,
        "experiment": "cuda-gate-profiler-diagnostic",
        "qualification": "exploratory_only",
        "promotion_eligible": False,
        "gate_bench_sha256": "a" * 64,
        "profile_command": [
            "/opt/cuda/bin/nsys",
            "profile",
            "--trace=cuda",
            f"--output={output}",
            "/repo/build/cuda_gate_bench",
            "--qubits",
            "18",
            "--block-bits",
            "10",
            "--target",
            "17",
            "--gate",
            "h",
            "--precision",
            "fp32",
            "--internal-all-active-direct-commit",
            "off",
            "--active-id-orbit-planner",
            "on",
            "--sorted-inverse-publication-fast-path",
            "on",
            "--external-all-active-direct-commit",
            mode,
            "--final-export",
            "off",
        ],
        "kernel_time_total_ns": 750.0 if on else 1_000.0,
        "exact_block_classifiers": {
            "CompactNonzeroBlocksKernel": None,
            "CountExactActiveBlocksKernel": stage(80.0, 4) if on else None,
            "MarkSortedCandidateBlocksKernel": (
                None if on else stage(100.0, 4)
            ),
        },
        "kernel_time_breakdown": {
            "active_payload_scatter": None if on else stage(120.0, 4),
            "exclusive_scan": None if on else stage(60.0, 4),
            "exclusive_scan_initialization": (
                None if on else stage(20.0, 4)
            ),
            "radix_sort": stage(200.0 if on else 210.0, 4),
            "sorted_inverse_validation": stage(
                90.0 if on else 100.0,
                12,
            ),
            "physical_slot_initialization": stage(
                110.0 if on else 100.0,
                12,
            ),
        },
        "cuda_api_time_total_ns": 8_000.0 if on else 10_000.0,
        "cuda_api_time_breakdown": {
            "device_allocation": api(2_000.0 if on else 3_000.0, 8 if on else 10),
            "device_free": api(1_000.0 if on else 2_000.0, 8 if on else 10),
            "memory_copy": api(1_500.0, 20),
            "memory_set": api(500.0, 12),
            "kernel_launch": api(2_000.0 if on else 2_500.0, 20 if on else 25),
            "event_synchronize": api(1_000.0, 4),
            "device_synchronize": None,
        },
    }


class DirectPublicationProfilePairSummaryTest(unittest.TestCase):
    def summarize(
        self,
        off: dict[str, object] | None = None,
        on: dict[str, object] | None = None,
    ) -> dict:
        return SUMMARY.summarize(
            off or manifest("off", "/raw/off/profile"),
            on or manifest("on", "/raw/on/profile"),
            off_path="raw/off/manifest.json",
            on_path="raw/on/manifest.json",
            off_sha256="1" * 64,
            on_sha256="2" * 64,
        )

    def test_reports_removed_and_added_stages_without_infinity(self) -> None:
        result = self.summarize()
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertFalse(result["promotion_eligible"])
        total = result["kernel_metrics"]["total_ns"]
        self.assertEqual(total["on_minus_off"], -250.0)
        self.assertEqual(total["off_over_on"], 4.0 / 3.0)
        mark = result["kernel_metrics"]["stages"][
            "mark_sorted_candidate_blocks"
        ]
        self.assertEqual(mark["instances"]["off"], 4)
        self.assertEqual(mark["instances"]["on"], 0)
        self.assertIsNone(mark["instances"]["off_over_on"])
        self.assertEqual(
            mark["instances"]["off_over_on_status"],
            "undefined_on_zero",
        )
        self.assertEqual(
            mark["total_ns"]["off_minus_on_fraction_of_off"],
            1.0,
        )
        exact = result["kernel_metrics"]["stages"][
            "count_exact_active_blocks"
        ]
        self.assertEqual(exact["instances"]["off"], 0)
        self.assertEqual(exact["instances"]["on"], 4)
        self.assertEqual(exact["instances"]["off_over_on"], 0.0)
        self.assertIsNone(
            exact["instances"]["off_minus_on_fraction_of_off"]
        )
        malloc = result["cuda_api_metrics"]["families"]["malloc"]
        self.assertEqual(malloc["calls"]["off_over_on"], 1.25)
        self.assertEqual(
            result["cuda_api_metrics"]["families"][
                "synchronization"
            ]["manifest_family"],
            "event_synchronize",
        )

    def test_rejects_policy_or_unallowed_command_difference(self) -> None:
        on = manifest("on", "/raw/on/profile")
        command = on["profile_command"]
        assert isinstance(command, list)
        command[command.index("--sorted-inverse-publication-fast-path") + 1] = "off"
        with self.assertRaisesRegex(ValueError, "expected.*sorted.*=on"):
            self.summarize(on=on)

        on = manifest("on", "/raw/on/profile")
        command = on["profile_command"]
        assert isinstance(command, list)
        command[command.index("--qubits") + 1] = "19"
        with self.assertRaisesRegex(ValueError, "expected.*qubits=18"):
            self.summarize(on=on)

        on = manifest("on", "/raw/on/profile")
        command = on["profile_command"]
        assert isinstance(command, list)
        command.extend(["--unregistered", "value"])
        with self.assertRaisesRegex(ValueError, "commands differ beyond"):
            self.summarize(on=on)

    def test_rejects_binary_qualification_and_missing_api(self) -> None:
        on = manifest("on", "/raw/on/profile")
        on["gate_bench_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different gate_bench"):
            self.summarize(on=on)

        on = manifest("on", "/raw/on/profile")
        on["promotion_eligible"] = True
        with self.assertRaisesRegex(ValueError, "must not be promotion"):
            self.summarize(on=on)

        on = manifest("on", "/raw/on/profile")
        breakdown = on["cuda_api_time_breakdown"]
        assert isinstance(breakdown, dict)
        breakdown["memory_set"] = None
        with self.assertRaisesRegex(ValueError, "family is absent: memset"):
            self.summarize(on=on)

        on = manifest("on", "/raw/on/profile")
        breakdown = on["cuda_api_time_breakdown"]
        assert isinstance(breakdown, dict)
        breakdown["device_synchronize"] = api(100.0, 1)
        with self.assertRaisesRegex(
            ValueError,
            "device_synchronize is present",
        ):
            self.summarize(on=on)

    def test_writer_binds_raw_and_processed_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            off_path = directory / "off.json"
            on_path = directory / "on.json"
            output_path = directory / "processed.json"
            off_path.write_text(
                json.dumps(manifest("off", "/raw/off/profile")),
                encoding="utf-8",
            )
            on_path.write_text(
                json.dumps(manifest("on", "/raw/on/profile")),
                encoding="utf-8",
            )
            _, processed_hash = SUMMARY.write_summary(
                off_path,
                on_path,
                output_path,
            )
            sidecar = json.loads(
                output_path.with_suffix(".sha256.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(
                processed_hash,
                hashlib.sha256(output_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(sidecar["sha256"], processed_hash)
            self.assertEqual(
                sidecar["raw_manifest_sha256"][
                    "direct_publication_off"
                ],
                hashlib.sha256(off_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                sidecar["raw_manifest_sha256"][
                    "direct_publication_on"
                ],
                hashlib.sha256(on_path.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
