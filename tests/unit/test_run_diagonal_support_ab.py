from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "run_diagonal_support_ab",
    ROOT / "scripts" / "run_diagonal_support_ab.py",
)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

CONFIG = (
    ROOT
    / "configs"
    / "experiments"
    / "jetson-diagonal-support-runtime-scan-ab.json"
)


MOCK_BENCHMARK = r"""#!/usr/bin/env python3
import json
import os
import sys
import time

if "--help" in sys.argv:
    fragments = [
        "--finiteness-mode known-finite|runtime-scan",
        "--external-diagonal-support-fast-path on|off",
    ]
    if os.environ.get("MOCK_NO_FINAL_EXPORT") != "1":
        fragments.append("--final-export on|off")
    print("usage: mock_cuda_gate_bench " + " ".join(fragments))
    raise SystemExit(0)

if os.environ.get("MOCK_SLEEP") == "1":
    time.sleep(60.0)

def option(name):
    index = sys.argv.index(name)
    return sys.argv[index + 1]

qubits = int(option("--qubits"))
block_bits = int(option("--block-bits"))
target = int(option("--target"))
gate = option("--gate")
precision = option("--precision")
seed_base = int(option("--seed"))
warmups = int(option("--warmup"))
iterations = int(option("--iterations"))
variant = option("--external-diagonal-support-fast-path")
final_export = option("--final-export") == "on"
power = os.environ["SPARSEQ_POWER_PROFILE"]
densities = (1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0)
logical_blocks = 1 << (qubits - block_bits)

for density_index, density in enumerate(densities):
    seed = seed_base + density_index
    active = max(1, int(density * logical_blocks))
    case_id = (
        f"{gate}-q{qubits}-b{block_bits}-t{target}-cnone-"
        f"a{active}-s{seed}"
    )
    pre_digest = f"fnv1a64:{seed:016x}"
    # Different arithmetic implementations may have unequal bitwise digests.
    dense_digest = f"fnv1a64:{seed + 100000:016x}"
    sparse_digest = f"fnv1a64:{seed + 200000:016x}"
    emitted_digests = {}
    for backend in ("dense_cuquantum", "block_sparse_cuda"):
        sparse = backend == "block_sparse_cuda"
        scan = sparse and variant == "on"
        common = {
            "schema_version": 1,
            "benchmark": "cuda_gate",
            "case_id": case_id,
            "device": "Mock NVIDIA Thor",
            "hostname": "mock-thor",
            "git_sha": "0123456789ab",
            "version": "test",
            "build_type": "release",
            "build_flags": "strict;fingerprint=mock",
            "compiler": "mock-cxx",
            "cuda_runtime_version": 13000,
            "cuda_driver_version": 13000,
            "compute_capability": "11.0",
            "compiled_cuda_architectures": "110",
            "power_profile": power,
            "backend": backend,
            "implementation_variant": (
                "sparse_generic" if sparse else "vendor_custatevec"
            ),
            "certified_support_fast_path": False,
            "internal_all_active_direct_commit": True,
            "external_all_active_direct_commit": False,
            "external_diagonal_support_fast_path": variant == "on",
            "finiteness_precondition": (
                "runtime_scan_included" if variant == "on" else "none"
            ),
            "trace_orbit_activity": False,
            "deferred_monomial_epoch": False,
            "affine_phase_compiler": False,
            "block_phase_frame": True,
            "active_id_orbit_planner": False,
            "sorted_inverse_publication_fast_path": True,
            "zero_estimator_shadow": False,
            "max_deferred_monomial_actions": 1024,
            "precision": precision,
            "qubits": qubits,
            "block_bits": block_bits,
            "gate": gate,
            "algebra_class": "general_diagonal",
            "gate_semantic_digest": "fnv1a64-gate-v1:0123456789abcdef",
            "arity": 1,
            "target_signature": str(target),
            "control_count": 0,
            "control_signature": "none",
            "requested_block_density": density,
            "seed": seed,
            "pre_state_policy": (
                "fresh_backend_import_then_clear_finiteness_certificate"
                if variant == "on"
                else "fresh_backend_import_per_iteration"
            ),
            "pre_state_digest": pre_digest,
            "warmup_iterations": warmups,
            "measured_iterations": iterations,
            "structural_false_zero_events": 0,
            "external_diagonal_support_fast_path_commits": (
                1 if scan else 0
            ),
        }
        for iteration in range(iterations):
            row = {
                **common,
                "record_type": "cuda_gate_raw",
                "target_class": "external",
                "target_locality": "external",
                "target": target,
                "density": density,
                "active_block_ratio": density,
                "input_active_blocks": active,
                "realized_output_block_density": (
                    density if sparse else 1.0
                ),
                "representation_block_density": (
                    density if sparse else 1.0
                ),
                "trace_input_active_blocks": (
                    active if sparse else logical_blocks
                ),
                "active_blocks": (
                    active if sparse else logical_blocks
                ),
                "warmups": warmups,
                "iterations": iterations,
                "iteration": iteration,
                "timing_scope": "host_wall_Backend::ApplyGate",
                "elapsed_ns": float(1000 + iteration),
                "gate_scratch_reuse": True,
                "finiteness_certificate_scanned": scan,
                "support_proof": (
                    "diagonal_support_nonexpanding"
                    if scan
                    else (
                        "post_gate_exact_reduction"
                        if sparse
                        else "none"
                    )
                ),
                "data_motion": (
                    "sparse_payload_support_nonexpanding"
                    if scan
                    else (
                        "sparse_payload_kernel"
                        if sparse
                        else "dense_payload_kernel"
                    )
                ),
            }
            print(json.dumps(row, sort_keys=True))
        digest = dense_digest if not sparse else sparse_digest
        if (
            os.environ.get("MOCK_BAD_FAST_DIGEST") == "1"
            and final_export
            and sparse
            and variant == "off"
        ):
            digest = "fnv1a64:ffffffffffffffff"
        final = {
            **common,
            "record_type": "cuda_gate_finalize",
            "timing_scope": (
                "host_wall_Finalize_plus_optional_ExportState"
            ),
            "final_export_enabled": final_export,
            "final_state_amplitudes": (1 << qubits) if final_export else 0,
            "final_state_digest": digest if final_export else None,
        }
        print(json.dumps(final, sort_keys=True))
        emitted_digests[backend] = digest
    if final_export:
        bad_numerical = (
            os.environ.get("MOCK_BAD_NUMERICAL") == "1"
            and variant == "on"
        )
        differential = {
            "schema_version": 1,
            "record_type": "cuda_gate_differential",
            "benchmark": "cuda_gate",
            "case_id": case_id,
            "device": "Mock NVIDIA Thor",
            "hostname": "mock-thor",
            "git_sha": "0123456789ab",
            "version": "test",
            "build_type": "release",
            "build_flags": "strict;fingerprint=mock",
            "compiler": "mock-cxx",
            "cuda_runtime_version": 13000,
            "cuda_driver_version": 13000,
            "compute_capability": "11.0",
            "compiled_cuda_architectures": "110",
            "power_profile": power,
            "dense_backend": "dense_cuquantum",
            "sparse_backend": "block_sparse_cuda",
            "precision": precision,
            "qubits": qubits,
            "block_bits": block_bits,
            "gate": gate,
            "gate_semantic_digest": "fnv1a64-gate-v1:0123456789abcdef",
            "target_signature": str(target),
            "control_signature": "none",
            "requested_block_density": density,
            "seed": seed,
            "pre_state_digest": pre_digest,
            "semantic_identity_match": True,
            "final_state_amplitudes": 1 << qubits,
            "dense_final_state_digest": emitted_digests[
                "dense_cuquantum"
            ],
            "sparse_final_state_digest": emitted_digests[
                "block_sparse_cuda"
            ],
            "bitwise_match": (
                emitted_digests["dense_cuquantum"]
                == emitted_digests["block_sparse_cuda"]
            ),
            "finite": True,
            "shape_match": True,
            "relative_l2": 1e-2 if bad_numerical else 1e-7,
            "relative_l2_tolerance": 1e-5,
            "dense_norm": 1.0,
            "sparse_norm": 1.0,
            "dense_norm_drift": 0.0,
            "sparse_norm_drift": 0.0,
            "norm_drift_tolerance": 4e-5,
            "squared_fidelity": 0.99999999999999,
            "infidelity": 1e-14,
            "infidelity_tolerance": 4e-5,
            "accuracy_contract": "full_state_dense_differential_v1",
            "accuracy_pass": not bad_numerical,
        }
        print(json.dumps(differential, sort_keys=True))
"""


def write_mock_benchmark(path: pathlib.Path) -> None:
    path.write_text(MOCK_BENCHMARK, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class DiagonalSupportRunnerTest(unittest.TestCase):
    def test_atomic_new_file_publication_never_clobbers(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-no-clobber-"
        ) as temporary:
            root = pathlib.Path(temporary)
            destination = root / "evidence.json"
            destination.write_bytes(b"original\n")
            temporary_file = root / ".candidate.tmp"
            temporary_file.write_bytes(b"replacement\n")
            with self.assertRaisesRegex(
                FileExistsError, "refusing to replace"
            ):
                runner.publish_new_file(temporary_file, destination)
            self.assertEqual(destination.read_bytes(), b"original\n")
            self.assertEqual(temporary_file.read_bytes(), b"replacement\n")

    def test_schedule_is_declared_crossed_and_separates_replay(self) -> None:
        config = runner.load_config(CONFIG)
        binary = pathlib.Path("/opt/mock/cuda_gate_bench")
        schedule = runner.build_schedule(binary, config)
        self.assertEqual(len(schedule), 21)
        self.assertEqual(schedule[0]["role"], "capability_probe")
        self.assertEqual(
            [
                (task["block_index"], task["variant"])
                for task in schedule
                if task["role"] == "timed"
            ],
            [
                (0, "on"),
                (0, "off"),
                (1, "off"),
                (1, "on"),
                (2, "on"),
                (2, "off"),
                (3, "off"),
                (3, "on"),
                (4, "on"),
                (4, "off"),
            ],
        )
        timed = next(task for task in schedule if task["role"] == "timed")
        replay = next(
            task
            for task in schedule
            if task["role"] == "correctness_replay"
        )
        self.assertEqual(
            timed["argv"][timed["argv"].index("--warmup") + 1], "10"
        )
        self.assertEqual(
            timed["argv"][timed["argv"].index("--iterations") + 1], "100"
        )
        self.assertEqual(
            timed["argv"][timed["argv"].index("--final-export") + 1],
            "off",
        )
        self.assertEqual(
            replay["argv"][replay["argv"].index("--warmup") + 1], "0"
        )
        self.assertEqual(
            replay["argv"][replay["argv"].index("--iterations") + 1], "1"
        )
        self.assertEqual(
            replay["argv"][replay["argv"].index("--final-export") + 1],
            "on",
        )
        for task in schedule[1:]:
            self.assertEqual(
                task["argv"][
                    task["argv"].index("--finiteness-mode") + 1
                ],
                "runtime-scan",
            )

    def test_complete_mock_campaign_seals_and_is_never_overwritten(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-runner-"
        ) as temporary:
            root = pathlib.Path(temporary)
            binary = root / "mock_cuda_gate_bench"
            write_mock_benchmark(binary)
            output = root / "run"
            manifest = runner.run_campaign(
                config_path=CONFIG,
                binary_override=binary,
                output_dir=output,
                clock_preflight=None,
                timeout_seconds=30.0,
                dry_run=False,
            )
            self.assertEqual(manifest["status"], "sealed")
            self.assertEqual(len(manifest["launches"]), 21)
            self.assertEqual(
                manifest["campaign_validation"][
                    "dense_sparse_numerical_correctness"
                ]["status"],
                "validated",
            )
            self.assertEqual(
                manifest["campaign_validation"][
                    "dense_sparse_numerical_correctness"
                ]["validated_differential_records"],
                40,
            )
            inventory = json.loads(
                (output / "raw-inventory.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(inventory["files"]), 43)
            timed_entries = [
                entry
                for entry in inventory["files"]
                if entry["path"].startswith("raw/timed/")
                and entry["path"].endswith(".jsonl")
            ]
            replay_entries = [
                entry
                for entry in inventory["files"]
                if entry["path"].startswith("raw/correctness_replay/")
                and entry["path"].endswith(".jsonl")
            ]
            self.assertEqual(
                {entry["records"] for entry in timed_entries}, {808}
            )
            self.assertEqual(
                {entry["records"] for entry in replay_entries}, {20}
            )
            runner.verify_sealed_run(output)
            manifest_before = (output / "manifest.json").read_bytes()
            with self.assertRaisesRegex(
                FileExistsError, "refusing to overwrite"
            ):
                runner.run_campaign(
                    config_path=CONFIG,
                    binary_override=binary,
                    output_dir=output,
                    clock_preflight=None,
                    timeout_seconds=30.0,
                    dry_run=True,
                )
            self.assertEqual(
                (output / "manifest.json").read_bytes(), manifest_before
            )

            unlisted = output / "raw" / "unlisted.jsonl"
            unlisted.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                runner.CampaignError, "on-disk.*file set differs"
            ):
                runner.verify_sealed_run(output)
            unlisted.unlink()

            launch_mutation = json.loads(manifest_before)
            launch_mutation["launches"][0]["return_code"] = 99
            launch_mutation["launches"][0]["duration_ns"] = 0
            launch_mutation["launches"][0]["monotonic_clock"] = "FAKE"
            (output / "manifest.json").write_bytes(
                runner.canonical_bytes(launch_mutation) + b"\n"
            )
            with self.assertRaisesRegex(
                runner.CampaignError, "duration, clock, or return code"
            ):
                runner.verify_sealed_run(output)
            (output / "manifest.json").write_bytes(manifest_before)

            off_task = next(
                item
                for item in manifest["schedule"]
                if item["task_id"] == "timed:block-00:off"
            )
            off_rows = [
                json.loads(line)
                for line in (
                    output / off_task["stdout_path"]
                ).read_text(encoding="utf-8").splitlines()
            ]
            off_sparse = next(
                item
                for item in off_rows
                if item.get("record_type") == "cuda_gate_raw"
                and item.get("backend") == "block_sparse_cuda"
            )
            off_sparse["support_proof"] = (
                "diagonal_support_nonexpanding"
            )
            off_sparse["data_motion"] = (
                "sparse_payload_support_nonexpanding"
            )
            with self.assertRaisesRegex(
                runner.CampaignError,
                "generic sparse control mechanism differs",
            ):
                runner.validate_jsonl_output(
                    b"".join(
                        runner.canonical_bytes(item) + b"\n"
                        for item in off_rows
                    ),
                    runner.load_config(CONFIG),
                    off_task,
                )

            # Re-hash a semantically corrupted raw file and its enclosing
            # inventory/manifest.  A hash-only verifier would accept this;
            # the sealed verifier must rerun the support contract.
            stored_manifest = json.loads(
                manifest_before.decode("utf-8")
            )
            target_launch = next(
                item
                for item in stored_manifest["launches"]
                if item["task_id"] == "timed:block-00:on"
            )
            raw_path = output / target_launch["stdout"]["path"]
            lines = raw_path.read_text(encoding="utf-8").splitlines()
            first = json.loads(lines[0])
            first["input_active_blocks"] += 1
            lines[0] = json.dumps(first, sort_keys=True)
            raw_path.write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
            target_launch["stdout"]["sha256"] = runner.sha256_file(
                raw_path
            )
            target_launch["stdout"]["bytes"] = raw_path.stat().st_size
            inventory_path = output / "raw-inventory.json"
            inventory = json.loads(
                inventory_path.read_text(encoding="utf-8")
            )
            target_inventory = next(
                item
                for item in inventory["files"]
                if item["path"] == target_launch["stdout"]["path"]
            )
            target_inventory["sha256"] = runner.sha256_file(raw_path)
            target_inventory["bytes"] = raw_path.stat().st_size
            inventory["inventory_digest"] = runner.value_digest(
                inventory["files"]
            )
            inventory_path.write_bytes(
                runner.canonical_bytes(inventory) + b"\n"
            )
            stored_manifest["raw_inventory"]["sha256"] = (
                runner.sha256_file(inventory_path)
            )
            stored_manifest["raw_inventory"]["inventory_digest"] = (
                inventory["inventory_digest"]
            )
            (output / "manifest.json").write_bytes(
                runner.canonical_bytes(stored_manifest) + b"\n"
            )
            with self.assertRaisesRegex(
                runner.CampaignError, "support evidence differs"
            ):
                runner.verify_sealed_run(output)

    def test_missing_final_export_capability_aborts_before_timing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-no-export-"
        ) as temporary:
            root = pathlib.Path(temporary)
            binary = root / "mock_cuda_gate_bench"
            write_mock_benchmark(binary)
            output = root / "run"
            with mock.patch.dict(
                os.environ, {"MOCK_NO_FINAL_EXPORT": "1"}, clear=False
            ):
                with self.assertRaisesRegex(
                    runner.CampaignError, "lacks required final-export"
                ):
                    runner.run_campaign(
                        config_path=CONFIG,
                        binary_override=binary,
                        output_dir=output,
                        clock_preflight=None,
                        timeout_seconds=30.0,
                        dry_run=False,
                    )
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["phase"], "aborted")
            self.assertEqual(len(manifest["launches"]), 1)
            self.assertEqual(
                manifest["launches"][0]["status"], "failed"
            )
            self.assertTrue(
                any(
                    entry["path"].startswith("failed/")
                    for entry in manifest["partial_file_inventory"]
                )
            )
            self.assertFalse((output / "raw" / "timed").exists())

    def test_fast_path_digest_mismatch_preserves_incomplete_evidence(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-bad-digest-"
        ) as temporary:
            root = pathlib.Path(temporary)
            binary = root / "mock_cuda_gate_bench"
            write_mock_benchmark(binary)
            output = root / "run"
            with mock.patch.dict(
                os.environ, {"MOCK_BAD_FAST_DIGEST": "1"}, clear=False
            ):
                with self.assertRaisesRegex(
                    runner.CampaignError, "fast-path on/off final digest"
                ):
                    runner.run_campaign(
                        config_path=CONFIG,
                        binary_override=binary,
                        output_dir=output,
                        clock_preflight=None,
                        timeout_seconds=30.0,
                        dry_run=False,
                    )
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["phase"], "aborted")
            # All launches can succeed individually; the cross-launch audit
            # must still fail closed before raw-inventory sealing.
            self.assertEqual(len(manifest["launches"]), 21)
            self.assertFalse((output / "raw-inventory.json").exists())
            self.assertGreater(len(manifest["partial_file_inventory"]), 40)

    def test_numerical_differential_failure_aborts_replay(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-bad-numerical-"
        ) as temporary:
            root = pathlib.Path(temporary)
            binary = root / "mock_cuda_gate_bench"
            write_mock_benchmark(binary)
            output = root / "run"
            with mock.patch.dict(
                os.environ, {"MOCK_BAD_NUMERICAL": "1"}, clear=False
            ):
                with self.assertRaisesRegex(
                    runner.CampaignError, "accuracy_pass differs"
                ):
                    runner.run_campaign(
                        config_path=CONFIG,
                        binary_override=binary,
                        output_dir=output,
                        clock_preflight=None,
                        timeout_seconds=30.0,
                        dry_run=False,
                    )
            manifest = json.loads(
                (output / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(len(manifest["launches"]), 12)
            self.assertEqual(
                manifest["launches"][-1]["role"],
                "correctness_replay",
            )
            self.assertEqual(
                manifest["launches"][-1]["status"], "failed"
            )
            self.assertFalse((output / "raw-inventory.json").exists())

    def test_sigterm_seals_incomplete_manifest_and_stops_child(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-sigterm-"
        ) as temporary:
            root = pathlib.Path(temporary)
            binary = root / "mock_cuda_gate_bench"
            write_mock_benchmark(binary)
            output = root / "run"
            environment = os.environ.copy()
            environment["MOCK_SLEEP"] = "1"
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_diagonal_support_ab.py"),
                    "--config",
                    str(CONFIG),
                    "--binary",
                    str(binary),
                    "--output-dir",
                    str(output),
                    "--timeout-seconds",
                    "120",
                ],
                cwd=ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            manifest_path = output / "manifest.json"
            deadline = time.monotonic() + 15.0
            active_task = None
            while time.monotonic() < deadline:
                if manifest_path.is_file():
                    try:
                        current = json.loads(
                            manifest_path.read_text(encoding="utf-8")
                        )
                    except (OSError, json.JSONDecodeError):
                        time.sleep(0.02)
                        continue
                    active_task = current.get("active_task_id")
                    if (
                        isinstance(active_task, str)
                        and active_task.startswith("timed:")
                    ):
                        break
                time.sleep(0.02)
            self.assertIsNotNone(active_task)
            process.terminate()
            stdout, stderr = process.communicate(timeout=10.0)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["status"], "incomplete")
            self.assertEqual(manifest["phase"], "aborted")
            self.assertEqual(
                manifest["failure"]["type"], "CampaignTermination"
            )
            self.assertEqual(manifest["launches"][-1]["status"], "failed")
            self.assertTrue(manifest["partial_file_inventory"])

    def test_preflight_types_are_hash_bound_and_invalid_is_exploratory(
        self,
    ) -> None:
        profile = runner.read_json(
            runner.resolve_repo_path(
                runner.load_config(CONFIG)["platform_profile"]
            )
        )
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-preflight-"
        ) as temporary:
            root = pathlib.Path(temporary)
            output = root / "run"
            output.mkdir()
            envelope = {
                "schema_version": 1,
                "record_type": "jetson_readonly_clock_preflight",
                "status": "PASS",
                "validation_reasons": [],
                "platform_profile_sha256": runner.value_digest(profile),
                "boot_id_sha256": runner.boot_id_sha256(),
                "records": [{"command": ["jetson_sysfs", "snapshot"]}],
            }
            path = root / "readonly.json"
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with mock.patch.object(
                runner, "validate_clock_preflight", return_value=[]
            ):
                result = runner.inspect_clock_preflight(
                    path,
                    platform_profile=profile,
                    first_launch_monotonic_ns=time.monotonic_ns(),
                    output_dir=output,
                )
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(
                result["accepted_type"],
                "jetson_readonly_clock_preflight",
            )
            self.assertEqual(
                result["source_sha256"], result["sealed_copy_sha256"]
            )

            bad_output = root / "bad-run"
            bad_output.mkdir()
            envelope["platform_profile_sha256"] = "0" * 64
            bad_path = root / "bad-readonly.json"
            bad_path.write_text(json.dumps(envelope), encoding="utf-8")
            with mock.patch.object(
                runner, "validate_clock_preflight", return_value=[]
            ):
                invalid = runner.inspect_clock_preflight(
                    bad_path,
                    platform_profile=profile,
                    first_launch_monotonic_ns=time.monotonic_ns(),
                    output_dir=bad_output,
                )
            self.assertEqual(invalid["status"], "invalid")
            self.assertIn(
                "platform profile digest differs",
                " ".join(invalid["validation_reasons"]),
            )
            self.assertFalse(
                (bad_output / "environment" / "clock-preflight.json").exists()
            )

            missing = runner.inspect_clock_preflight(
                root / "does-not-exist.json",
                platform_profile=profile,
                first_launch_monotonic_ns=time.monotonic_ns(),
                output_dir=bad_output,
            )
            self.assertEqual(missing["status"], "invalid")

    def test_config_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(
            prefix="sparseq-diagonal-config-"
        ) as temporary:
            path = pathlib.Path(temporary) / "config.json"
            value = json.loads(CONFIG.read_text(encoding="utf-8"))
            value["timed_protocol"]["measured_iterations"] = 99
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(
                runner.CampaignError, "timed protocol must be exactly"
            ):
                runner.load_config(path)


if __name__ == "__main__":
    unittest.main()
