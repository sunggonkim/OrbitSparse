#!/usr/bin/env python3
"""Run a same-binary A/B for exact internal all-active direct commit.

This is an exploratory mechanism study.  It alternates the two policies,
captures each timed JSON record without final export, then requires one
timer-external dense-CUDA replay per policy to have the identical final-state
digest.  It does not claim thermal qualification or a headline speedup.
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


def invoke(runner: Path, direct_commit: bool, replay: bool) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="sparseq-internal-commit-") as work:
        output = Path(work) / "record.jsonl"
        command = [str(runner), "--builtin", "fixed-hamming", "--qubits", "18",
                   "--depth", "256", "--active-qubits", "6", "--epochs", "4",
                   "--seed", "41", "--backend", "block_sparse_cuda",
                   "--precision", "fp32", "--block-bits", "10", "--platform",
                   "configs/platforms/jetson-thor.json", "--numerical-contract",
                   "accumulated-v1", "--no-trace-orbit-activity",
                   "--no-trace-nonzero-amplitudes", "--no-verify-each-gate",
                   "--internal-all-active-direct-commit" if direct_commit
                   else "--no-internal-all-active-direct-commit", "--output", str(output)]
        if replay:
            command += ["--verify-final-state", "--verification-backend", "dense_cuda",
                        "--final-state-evidence"]
        else:
            command += ["--no-verify-final-state", "--no-final-state-evidence"]
        completed = subprocess.run(command, text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "sparseq-run failed")
        lines = output.read_text(encoding="utf-8").splitlines()
        if len(lines) != 1:
            raise RuntimeError("sparseq-run did not emit exactly one record")
        record = json.loads(lines[0])
        if record.get("status") != "PASS":
            raise RuntimeError("sparseq-run emitted a non-PASS record")
        if record.get("internal_all_active_direct_commit") is not direct_commit:
            raise RuntimeError("A/B policy provenance mismatch")
        return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=Path("build/jetson-sm110"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 2:
        raise ValueError("repetitions must be at least two")
    runner = args.build_dir / "sparseq-run"
    if not runner.is_file() or not os.access(runner, os.X_OK):
        raise RuntimeError(f"runner is not executable: {runner}")
    if args.output_dir.exists():
        raise RuntimeError(f"refusing to overwrite output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    records: list[dict[str, Any]] = []
    # Fixed alternation prevents either policy from always receiving the same
    # early/late position in this explicitly clock-unlocked screening.
    for ordinal in range(args.repetitions):
        for direct_commit in (False, True):
            records.append({"ordinal": ordinal, "policy": "direct_commit"
                            if direct_commit else "full_compaction",
                            "timed": invoke(runner, direct_commit, False),
                            "qualification": "exploratory_only"})
    replays = {policy: invoke(runner, direct, True)
               for policy, direct in (("full_compaction", False),
                                      ("direct_commit", True))}
    if (replays["full_compaction"].get("final_state_digest") !=
            replays["direct_commit"].get("final_state_digest")):
        raise RuntimeError("A/B final-state digest mismatch")
    records_path = args.output_dir / "records.json"
    write_json(records_path, {"timed_records": records, "replays": replays})
    manifest = {"schema_version": 1, "experiment": "internal-direct-commit-ab",
                "qualification": "exploratory_only",
                "reason": "clock and thermal-block contract are absent",
                "created_at": datetime.now(UTC).isoformat(),
                "runner_sha256": sha256(runner), "records_sha256": sha256(records_path),
                "repetitions_per_policy": args.repetitions,
                "workload": "fixed-hamming q18 fp32 b10 depth256 seed41"}
    write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"status": "PASS", "records": len(records),
                      "qualification": "exploratory_only"}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
