import importlib.util
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPOSITORY_ROOT / "scripts" / "profile_cuda_gate.py"
SPEC = importlib.util.spec_from_file_location("profile_cuda_gate", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


class ProfileCudaGateTest(unittest.TestCase):
    def write_report(self, directory: Path, text: str) -> Path:
        report = directory / "kernels.csv"
        report.write_text(text, encoding="utf-8")
        return report

    def test_stage_aggregate_and_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = self.write_report(
                Path(temporary),
                "Nsight preamble\n"
                "Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
                "60.0,600,3,200,\"DeviceRadixSortSingleTileKernel\"\n"
                "25.0,250,5,50,\"BuildActiveIdOrbitsKernel\"\n"
                "15.0,150,5,30,\"MarkSortedCandidateBlocksKernel<float>\"\n",
            )
            total = PROFILE.parse_kernel_total(report)
            self.assertEqual(total, 1000.0)
            radix = PROFILE.parse_kernel_family(report, "DeviceRadixSort")
            self.assertEqual(radix["total_ns"], 600.0)
            self.assertEqual(radix["instances"], 3)
            enriched = PROFILE.with_kernel_fraction(radix, total)
            self.assertAlmostEqual(
                enriched["fraction_of_kernel_time"], 0.6
            )
            self.assertIsNone(
                PROFILE.parse_kernel_family(report, "AbsentKernel")
            )

    def test_multiple_symbols_are_combined(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = self.write_report(
                Path(temporary),
                "Time (%),Total Time (ns),Instances,Avg (ns),Name\n"
                "40.0,400,4,100,\"DeviceScanKernel<unsigned long>\"\n"
                "20.0,200,2,100,\"DeviceScanKernel<unsigned int>\"\n"
                "40.0,400,1,400,\"OtherKernel\"\n",
            )
            scan = PROFILE.parse_kernel_family(report, "DeviceScanKernel")
            self.assertEqual(
                scan,
                {
                    "total_ns": 600.0,
                    "instances": 6,
                    "average_ns": 100.0,
                    "symbol_rows": 2,
                },
            )

    def test_nonpositive_total_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            PROFILE.with_kernel_fraction(
                {
                    "total_ns": 0.0,
                    "instances": 1,
                    "average_ns": 0.0,
                    "symbol_rows": 1,
                },
                0.0,
            )

    def test_api_aggregate_and_fraction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = self.write_report(
                Path(temporary),
                "Time (%),Total Time (ns),Num Calls,Avg (ns),Name\n"
                "50.0,100,4,25,\"cudaMalloc\"\n"
                "25.0,50,2,25,\"cudaMallocAsync_v11020\"\n"
                "25.0,50,5,10,\"cudaMemcpy\"\n",
            )
            aggregate = PROFILE.parse_api_family(report, "cudaMalloc")
            self.assertEqual(
                aggregate,
                {
                    "total_ns": 150.0,
                    "calls": 6,
                    "average_ns": 25.0,
                    "symbol_rows": 2,
                },
            )
            total = PROFILE.parse_api_total(report)
            self.assertEqual(total, 200.0)
            enriched = PROFILE.with_api_fraction(aggregate, total)
            self.assertAlmostEqual(
                enriched["fraction_of_api_time"], 0.75
            )
            self.assertIsNone(
                PROFILE.parse_api_family(report, "cudaEventSynchronize")
            )

    def test_api_nonpositive_total_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            PROFILE.with_api_fraction(
                {
                    "total_ns": 0.0,
                    "calls": 1,
                    "average_ns": 0.0,
                    "symbol_rows": 1,
                },
                -1.0,
            )


if __name__ == "__main__":
    unittest.main()
