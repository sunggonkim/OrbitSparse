#!/usr/bin/env python3
"""Run the pre-registered Paper-A macro screening matrix reproducibly.

This runner deliberately labels every result exploratory: it is a circuit and
backend screening gate, not a substitute for the locked-clock, thermal-block
confirmation campaign required by plan.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("unsupported Paper-A screening config")
    if value.get("experiment") != "jetson-paper-a-screening":
        raise ValueError("config experiment must be jetson-paper-a-screening")
    if value.get("screening_only") is not True:
        raise ValueError("runner only accepts an explicit screening config")
    for key in ("families", "variants", "seeds"):
        if not isinstance(value.get(key), list) or not value[key]:
            raise ValueError(f"config {key} must be a non-empty list")
    if value.get("precision") not in {"fp32", "fp64"}:
        raise ValueError("config precision must be fp32 or fp64")
    if value.get("numerical_contract") not in {"strict", "accumulated-v1"}:
        raise ValueError("config numerical_contract is invalid")
    if not isinstance(value.get("block_bits"), int):
        raise ValueError("config block_bits must be an integer")
    return value


def invoke(runner: Path, platform: Path, config: dict[str, Any], family: dict[str, Any],
           variant: dict[str, Any], seed: int, replay: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sparseq-paper-a-") as directory:
        output = Path(directory) / "run.jsonl"
        command = [str(runner), "--builtin", str(family["builtin"]),
                   "--qubits", str(family["qubits"]), "--depth", str(family["depth"]),
                   "--active-qubits", str(family["active_qubits"]),
                   "--epochs", str(family["epochs"]), "--seed", str(seed),
                   "--backend", str(variant["backend"]), "--precision", config["precision"],
                   "--block-bits", str(config["block_bits"]), "--platform", str(platform),
                   "--numerical-contract", config["numerical_contract"],
                   "--no-trace-orbit-activity", "--no-trace-nonzero-amplitudes",
                   "--output", str(output)]
        for option, positive, negative in (
            ("certified_support", "--certified-support", "--no-certified-support"),
            ("deferred_monomial_epoch", "--deferred-monomial-epoch", "--no-deferred-monomial-epoch"),
            ("affine_phase_compiler", "--affine-phase-compiler", "--no-affine-phase-compiler"),
            ("block_phase_frame", "--block-phase-frame", "--no-block-phase-frame"),
        ):
            command.append(positive if variant[option] else negative)
        if replay:
            command += ["--no-verify-each-gate", "--verify-final-state",
                        "--verification-backend", "dense_cuda", "--final-state-evidence"]
        else:
            command += ["--no-verify-each-gate", "--no-verify-final-state",
                        "--no-final-state-evidence"]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"runner failed: {completed.stderr.strip()}")
        lines = output.read_text(encoding="utf-8").splitlines()
        if len(lines) != 1:
            raise RuntimeError("runner did not produce exactly one JSONL record")
        record = json.loads(lines[0])
        if record.get("status") != "PASS":
            raise RuntimeError("runner returned a non-PASS record")
        return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("configs/experiments/jetson-paper-a.json"))
    parser.add_argument("--build-dir", type=Path, default=Path("build/jetson-sm110"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    runner = args.build_dir / "sparseq-run"
    if not runner.is_file() or not os.access(runner, os.X_OK):
        raise RuntimeError(f"runner is not executable: {runner}")
    platform = Path(config["platform_profile"])
    if not platform.is_file():
        raise RuntimeError(f"platform profile is missing: {platform}")
    if args.output_dir.exists():
        raise RuntimeError(f"refusing to overwrite output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    for family in config["families"]:
        for seed in config["seeds"]:
            for variant in config["variants"]:
                timed = invoke(runner, platform, config, family, variant, seed, False)
                replay = invoke(runner, platform, config, family, variant, seed, True)
                if timed["circuit_semantic_digest"] != replay["circuit_semantic_digest"]:
                    raise RuntimeError("timed/replay circuit digest mismatch")
                records.append({"family": family["id"], "variant": variant["id"],
                                "seed": seed, "timed": timed, "replay": replay,
                                "qualification": "exploratory_only"})
    records_path = args.output_dir / "records.json"
    write_json(records_path, records)
    manifest = {"schema_version": 1, "experiment": config["experiment"],
                "qualification": "exploratory_only",
                "reason": "locked-clock and independent thermal-block confirmation are absent",
                "created_at": datetime.now(UTC).isoformat(),
                "config_sha256": sha256(args.config), "platform_sha256": sha256(platform),
                "runner_sha256": sha256(runner), "records_sha256": sha256(records_path),
                "records": len(records)}
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"status": "PASS", "records": len(records),
                      "output_dir": str(args.output_dir),
                      "qualification": "exploratory_only"}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
