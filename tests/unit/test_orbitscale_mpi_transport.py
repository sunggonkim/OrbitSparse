#!/usr/bin/env python3

from __future__ import annotations

import copy
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_orbitscale_mpi_transport as runner  # noqa: E402
import summarize_orbitscale_mpi_transport as summarizer  # noqa: E402


CONFIG_PATH = (
    REPO_ROOT
    / "configs"
    / "experiments"
    / "orbitscale-mpi-transport.json"
)


def synthetic_rows(
    transport: str,
    profile: dict[str, object],
    *,
    intercept: float = 500.0,
    alpha: float = 0.01,
    beta: float = 20.0,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cell_id = 0
    for payload in profile["semantic_payload_bytes"]:
        for messages in profile["semantic_message_counts"]:
            for sample in range(profile["measured_repetitions"]):
                one_way = intercept + alpha * payload + beta * messages
                rows.append(
                    {
                        "schema_name": runner.BENCHMARK_SCHEMA,
                        "schema_version": 1,
                        "record_type": "sample",
                        "mode": "host_buffer_ping_pong",
                        "scope": runner.BENCHMARK_SCOPE,
                        "payload_scope": runner.PAYLOAD_SCOPE,
                        "claim_boundary": runner.CLAIM_BOUNDARY,
                        "transport_label": runner.TRANSPORTS[transport][
                            "transport_label"
                        ],
                        "transport_selection": "external_mpirun_cli",
                        "host": "unit-test-host",
                        **runner.CAPABILITIES,
                        "gpu_count_scope": (
                            "declared_single_jetson_capability_not_used_by_"
                            "benchmark"
                        ),
                        "byte_accounting_scope": runner.BYTE_SCOPE,
                        "mpi_library_version": "unit-test MPI 1.0",
                        "mpi_standard_version": 3,
                        "mpi_standard_subversion": 1,
                        "mpi_thread_requested": 1,
                        "mpi_thread_provided": 1,
                        "mpi_wtick_ns": 1.0,
                        "warmup_repetitions": profile[
                            "warmup_repetitions"
                        ],
                        "measured_repetitions": profile[
                            "measured_repetitions"
                        ],
                        "cell_id": cell_id,
                        "sample_index": sample,
                        "semantic_payload_bytes_per_direction": payload,
                        "semantic_message_count_per_direction": messages,
                        "wire_header_bytes_per_message": 64,
                        "application_payload_bytes_round_trip": 2 * payload,
                        "application_control_bytes_round_trip": (
                            2 * messages * 64
                        ),
                        "application_total_bytes_round_trip": (
                            2 * payload + 2 * messages * 64
                        ),
                        "mpi_data_messages_round_trip": 2 * messages,
                        "round_trip_ns": 2.0 * one_way,
                        "sample_one_way_equivalent_ns": one_way,
                        "one_way_equivalent_definition": (
                            runner.ONE_WAY_DEFINITION
                        ),
                        "timed_region": runner.TIMED_REGION,
                        "payload_checksum": f"{cell_id * 1000 + sample:016x}",
                        "checksum_pass": True,
                        "pass": True,
                        "git_revision": "unit-test-revision",
                        "benchmark_build_fingerprint": (
                            "unit-test-build-fingerprint"
                        ),
                    }
                )
            cell_id += 1
    return rows


class FrozenConfigTest(unittest.TestCase):
    def test_frozen_config_and_profile_contract(self) -> None:
        config = runner.validate_config(runner.load_json(CONFIG_PATH))
        self.assertEqual(
            runner.canonical_digest(config), runner.FROZEN_CONFIG_DIGEST
        )
        final = runner.effective_profile(config, False)
        smoke = runner.effective_profile(config, True)
        self.assertEqual(final["warmup_repetitions"], 20)
        self.assertEqual(final["measured_repetitions"], 100)
        self.assertTrue(final["paper_eligible"])
        self.assertEqual(smoke["warmup_repetitions"], 1)
        self.assertEqual(smoke["measured_repetitions"], 3)
        self.assertFalse(smoke["paper_eligible"])
        self.assertEqual(
            final["semantic_payload_bytes"], [64, 4096, 65536, 1048576]
        )
        self.assertEqual(final["semantic_message_counts"], [1, 4, 16])

    def test_any_config_mutation_is_rejected(self) -> None:
        config = runner.load_json(CONFIG_PATH)
        mutated = copy.deepcopy(config)
        mutated["runner"]["measured_repetitions"] = 99
        with self.assertRaisesRegex(
            runner.CampaignError, "frozen config digest differs"
        ):
            runner.validate_config(mutated)

    def test_commands_explicitly_separate_vader_and_tcp_loopback(self) -> None:
        profile = runner.effective_profile(
            runner.validate_config(runner.load_json(CONFIG_PATH)), False
        )
        vader = runner.build_command(
            Path("/usr/bin/mpirun"),
            Path("/tmp/orbitscale_mpi_transport_bench"),
            "vader_shared_memory",
            profile,
        )
        tcp = runner.build_command(
            Path("/usr/bin/mpirun"),
            Path("/tmp/orbitscale_mpi_transport_bench"),
            "tcp_loopback",
            profile,
        )
        self.assertIn("self,vader", vader)
        self.assertNotIn("self,tcp", vader)
        self.assertIn("self,tcp", tcp)
        self.assertIn("btl_tcp_if_include", tcp)
        self.assertIn("lo", tcp)
        self.assertIn("20", vader)
        self.assertIn("100", vader)


class ValidationAndStatisticsTest(unittest.TestCase):
    def setUp(self) -> None:
        config = runner.validate_config(runner.load_json(CONFIG_PATH))
        self.profile = runner.effective_profile(config, True)
        self.rows = synthetic_rows("vader_shared_memory", self.profile)

    def test_complete_rows_validate(self) -> None:
        validation = runner.validate_rows(
            self.rows, "vader_shared_memory", self.profile
        )
        self.assertEqual(validation["row_count"], 36)
        self.assertEqual(validation["cell_count"], 12)
        self.assertTrue(validation["all_checksums_pass"])

    def test_rows_fail_closed_on_tampering(self) -> None:
        mutations = (
            ("checksum", "checksum_pass", False),
            ("capability", "multi_node", True),
            ("scope", "claim_boundary", "multi_node_performance"),
            ("accounting", "application_total_bytes_round_trip", 1),
        )
        for label, field, value in mutations:
            with self.subTest(label=label):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = value
                with self.assertRaises(runner.CampaignError):
                    runner.validate_rows(
                        rows, "vader_shared_memory", self.profile
                    )
        missing = copy.deepcopy(self.rows)
        missing.pop()
        with self.assertRaisesRegex(runner.CampaignError, "expected 36 rows"):
            runner.validate_rows(
                missing, "vader_shared_memory", self.profile
            )

    def test_type7_percentiles(self) -> None:
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(summarizer.percentile_type7(values, 0.5), 2.5)
        self.assertAlmostEqual(
            summarizer.percentile_type7(values, 0.99), 3.97
        )

    def test_exact_descriptive_least_squares_fit(self) -> None:
        fit = summarizer.fit_local_least_squares(self.rows)
        self.assertAlmostEqual(fit["intercept_ns"], 500.0, places=8)
        self.assertAlmostEqual(
            fit["alpha_ns_per_payload_byte"], 0.01, places=12
        )
        self.assertAlmostEqual(
            fit["beta_ns_per_mpi_message"], 20.0, places=8
        )
        self.assertAlmostEqual(fit["r_squared"], 1.0, places=12)
        self.assertIn("not causal", fit["fit_interpretation"])


class SealedCampaignTest(unittest.TestCase):
    def _make_executable(self, path: Path) -> None:
        path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)

    def _seal_smoke(self, temporary: Path) -> Path:
        binary = temporary / "orbitscale_mpi_transport_bench"
        mpirun = temporary / "mpirun"
        self._make_executable(binary)
        self._make_executable(mpirun)
        output = temporary / "campaign"
        config = runner.validate_config(runner.load_json(CONFIG_PATH))
        profile = runner.effective_profile(config, True)

        def fake_run(
            command: list[str],
            *,
            cwd: Path,
            environment: dict[str, str],
            timeout_seconds: int,
        ) -> subprocess.CompletedProcess[str]:
            del cwd, environment, timeout_seconds
            label = command[command.index("--transport-label") + 1]
            rows = synthetic_rows(label, profile)
            stdout = "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows
            )
            stderr = (
                "orbitscale_mpi_transport_bench: PASS; "
                "scope=single_host_process_transport_calibration; "
                f"transport_label={label}; "
                "not_orbitscale_end_to_end=true; multi_node=false\n"
            )
            return subprocess.CompletedProcess(command, 0, stdout, stderr)

        with mock.patch.object(runner, "_run_transport", side_effect=fake_run):
            manifest = runner.run_campaign(
                config_path=CONFIG_PATH,
                binary=binary,
                mpirun=mpirun,
                output_dir=output,
                smoke=True,
                repo_root=REPO_ROOT,
            )
        self.assertEqual(manifest["status"], "sealed")
        self.assertFalse(manifest["paper_eligible"])
        self.assertEqual(len(manifest["transport_runs"]), 2)
        return output

    def test_seal_verify_and_summary_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self._seal_smoke(Path(directory))
            summary = summarizer.summarize_campaign(output)
            self.assertFalse(summary["paper_eligible"])
            self.assertEqual(summary["claim_scope"], runner.CLAIM_SCOPE)
            self.assertEqual(len(summary["transport_summaries"]), 2)
            for transport in summary["transport_summaries"]:
                self.assertEqual(len(transport["cells"]), 12)
                self.assertAlmostEqual(
                    transport["local_linear_fit"]["r_squared"], 1.0
                )
                self.assertIn(
                    "not causal",
                    transport["local_linear_fit"]["fit_interpretation"],
                )
            self.assertIn(
                "not end-to-end",
                summary["modeled_orbitscale_controller_cost_use"]["scope"],
            )

    def test_tex_is_deterministic_complete_and_smoke_gated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self._seal_smoke(Path(directory))
            summary = summarizer.summarize_campaign(output)
            first = summarizer.render_tex(summary)
            second = summarizer.render_tex(copy.deepcopy(summary))
            self.assertEqual(first, second)
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPITransportPaperEligibility}"
                "{false}",
                first,
            )
            self.assertIn(
                "\\PackageError{orbitSparse}{OrbitScale MPI transport "
                "evidence is a paper-ineligible smoke run}",
                first,
            )
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPITransportScope}{\\detokenize{"
                + runner.CLAIM_SCOPE
                + "}}",
                first,
            )
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPIVaderSampleCount}{36}", first
            )
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPITCPLoopbackSampleCount}{36}",
                first,
            )
            for macro_name in ("Vader", "TCPLoopback"):
                for payload in runner.FINAL_PAYLOADS:
                    for messages in runner.FINAL_MESSAGES:
                        payload_name = summarizer._tex_integer_identifier(
                            payload
                        )
                        message_name = summarizer._tex_integer_identifier(
                            messages
                        )
                        self.assertIn(
                            f"\\OrbitScaleMPI{macro_name}P{payload_name}M"
                            f"{message_name}PFiveZeroNs",
                            first,
                        )
                        self.assertIn(
                            f"\\OrbitScaleMPI{macro_name}P{payload_name}M"
                            f"{message_name}PNineNineNs",
                            first,
                        )
                self.assertIn(
                    f"\\OrbitScaleMPI{macro_name}"
                    "MOnePFiveZeroCoordinates",
                    first,
                )
                self.assertIn(
                    f"\\OrbitScaleMPI{macro_name}"
                    "MOnePNineNineCoordinates",
                    first,
                )
            self.assertEqual(first.count(" \\\\%"), 24)
            self.assertNotRegex(first, r"\\[A-Za-z]+[0-9]")

            tampered = copy.deepcopy(summary)
            tampered["transport_summaries"][0]["cells"][0][
                "p50_one_way_equivalent_ns"
            ] = "\\input{malicious}"
            with self.assertRaisesRegex(
                runner.CampaignError, "summary digest differs"
            ):
                summarizer.render_tex(tampered)
            tampered.pop("summary_digest")
            tampered["summary_digest"] = runner.canonical_digest(tampered)
            with self.assertRaisesRegex(
                runner.CampaignError, "must be numeric"
            ):
                summarizer.render_tex(tampered)

    def test_final_tex_is_paper_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self._seal_smoke(Path(directory))
            summary = summarizer.summarize_campaign(output)
            final_summary = copy.deepcopy(summary)
            final_summary["profile"] = "final"
            final_summary["paper_eligible"] = True
            for transport in final_summary["transport_summaries"]:
                transport["sample_count"] = 1200
                transport["local_linear_fit"]["sample_count"] = 1200
                for cell in transport["cells"]:
                    cell["sample_count"] = 100
            final_summary.pop("summary_digest")
            final_summary["summary_digest"] = runner.canonical_digest(
                final_summary
            )
            tex = summarizer.render_tex(final_summary)
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPITransportPaperEligibility}"
                "{true}",
                tex,
            )
            self.assertIn(
                "\\OrbitScaleMPITransportPaperEligibletrue", tex
            )
            self.assertNotIn("\\PackageError", tex)
            self.assertIn(
                "\\newcommand{\\OrbitScaleMPIVaderSampleCount}{1200}", tex
            )

    def test_tex_cli_atomic_replace_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            output = self._seal_smoke(temporary)
            summary_path = temporary / "derived-summary.json"
            tex_path = temporary / "derived-summary.tex"
            arguments = [
                "--campaign-dir",
                str(output),
                "--output",
                str(summary_path),
                "--tex-output",
                str(tex_path),
            ]
            self.assertEqual(summarizer.main(arguments), 0)
            expected_summary = summary_path.read_bytes()
            expected_tex = tex_path.read_bytes()
            self.assertEqual(
                expected_tex.decode("utf-8"),
                summarizer.render_tex(runner.load_json(summary_path)),
            )

            self.assertEqual(summarizer.main(arguments), 2)
            self.assertEqual(summary_path.read_bytes(), expected_summary)
            self.assertEqual(tex_path.read_bytes(), expected_tex)

            summary_path.write_bytes(b"stale summary")
            tex_path.write_bytes(b"stale TeX")
            self.assertEqual(summarizer.main([*arguments, "--replace"]), 0)
            self.assertEqual(summary_path.read_bytes(), expected_summary)
            self.assertEqual(tex_path.read_bytes(), expected_tex)
            self.assertFalse(
                any(
                    path.name.endswith(".tmp")
                    for path in temporary.iterdir()
                )
            )

    def test_tex_is_not_written_when_raw_seal_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            output = self._seal_smoke(temporary)
            raw = output / "raw" / "tcp_loopback.jsonl"
            raw.write_bytes(raw.read_bytes() + b"\n")
            summary_path = temporary / "must-not-exist.json"
            tex_path = temporary / "must-not-exist.tex"
            self.assertEqual(
                summarizer.main(
                    [
                        "--campaign-dir",
                        str(output),
                        "--output",
                        str(summary_path),
                        "--tex-output",
                        str(tex_path),
                    ]
                ),
                2,
            )
            self.assertFalse(summary_path.exists())
            self.assertFalse(tex_path.exists())

    def test_raw_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self._seal_smoke(Path(directory))
            raw = output / "raw" / "vader_shared_memory.jsonl"
            raw.write_text(raw.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(
                runner.CampaignError, "inventory file changed"
            ):
                summarizer.verify_campaign(output)

    def test_manifest_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = self._seal_smoke(Path(directory))
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["paper_eligible"] = True
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(
                runner.CampaignError, "manifest digest differs"
            ):
                summarizer.verify_campaign(output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
