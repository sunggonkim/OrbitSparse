import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = (
    REPOSITORY_ROOT / "scripts" / "summarize_cuda_profile_pair.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_cuda_profile_pair",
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
    multiplier = 4 if mode == "off" else 1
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
            "--sorted-inverse-publication-fast-path",
            mode,
            "--final-export",
            "off",
        ],
        "kernel_time_total_ns": 1_000.0 * multiplier,
        "kernel_time_breakdown": {
            name: stage(100.0 * multiplier, multiplier)
            for name in SUMMARY.KERNEL_STAGES
        },
        "cuda_api_time_total_ns": 10_000.0 * multiplier,
        "cuda_api_time_breakdown": {
            name: api(1_000.0 * multiplier, 10 * multiplier)
            for name in SUMMARY.API_FAMILIES
        },
    }


class CudaProfilePairSummaryTest(unittest.TestCase):
    def test_reports_exact_off_to_on_deltas_and_ratios(self) -> None:
        result = SUMMARY.summarize(
            manifest("off", "/raw/off/profile"),
            manifest("on", "/raw/on/profile"),
            off_path="raw/off/manifest.json",
            on_path="raw/on/manifest.json",
            off_sha256="1" * 64,
            on_sha256="2" * 64,
        )
        self.assertEqual(result["qualification"], "exploratory_only")
        self.assertFalse(result["promotion_eligible"])
        total = result["kernel_metrics"]["total_ns"]
        self.assertEqual(total["off"], 4_000.0)
        self.assertEqual(total["on"], 1_000.0)
        self.assertEqual(total["on_minus_off"], -3_000.0)
        self.assertEqual(total["off_over_on"], 4.0)
        self.assertEqual(
            total["off_minus_on_fraction_of_off"],
            0.75,
        )
        radix = result["kernel_metrics"]["stages"]["radix_sort"]
        self.assertEqual(radix["instances"]["on_minus_off"], -3)
        self.assertEqual(radix["total_ns"]["off_over_on"], 4.0)
        allocation = result["cuda_api_metrics"]["families"][
            "device_allocation"
        ]
        self.assertEqual(allocation["calls"]["off"], 40)
        self.assertEqual(allocation["calls"]["on"], 10)
        self.assertEqual(allocation["calls"]["off_over_on"], 4.0)
        self.assertEqual(
            result["inputs"]["sorted_fast_path_off"]["manifest_sha256"],
            "1" * 64,
        )

    def test_rejects_binary_or_unallowed_argv_difference(self) -> None:
        off = manifest("off", "/raw/off/profile")
        on = manifest("on", "/raw/on/profile")
        on["gate_bench_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "different gate_bench"):
            SUMMARY.summarize(
                off,
                on,
                off_path="off",
                on_path="on",
                off_sha256="1" * 64,
                on_sha256="2" * 64,
            )

        on = manifest("on", "/raw/on/profile")
        on["profile_command"][6] = "19"
        with self.assertRaisesRegex(ValueError, "commands differ"):
            SUMMARY.summarize(
                off,
                on,
                off_path="off",
                on_path="on",
                off_sha256="1" * 64,
                on_sha256="2" * 64,
            )

    def test_rejects_promotable_or_mislabeled_pair(self) -> None:
        off = manifest("off", "/raw/off/profile")
        on = manifest("on", "/raw/on/profile")
        off["promotion_eligible"] = True
        with self.assertRaisesRegex(ValueError, "must not be promotion"):
            SUMMARY.summarize(
                off,
                on,
                off_path="off",
                on_path="on",
                off_sha256="1" * 64,
                on_sha256="2" * 64,
            )

        off = manifest("off", "/raw/off/profile")
        with self.assertRaisesRegex(ValueError, "expected.*=on"):
            SUMMARY.summarize(
                off,
                manifest("off", "/raw/on/profile"),
                off_path="off",
                on_path="on",
                off_sha256="1" * 64,
                on_sha256="2" * 64,
            )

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
                sidecar["raw_manifest_sha256"]["sorted_fast_path_off"],
                hashlib.sha256(off_path.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                sidecar["raw_manifest_sha256"]["sorted_fast_path_on"],
                hashlib.sha256(on_path.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
