#!/usr/bin/env python3
"""Regression test for fixed-pre-state CUDA gate microbenchmark rows."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("usage: test_cuda_gate_bench.py CUDA_GATE_BENCH")
    benchmark = Path(sys.argv[1])
    environment = dict(os.environ)
    environment["SPARSEQ_POWER_PROFILE"] = "sparseq-ctest-profile"
    completed = subprocess.run(
        [
            str(benchmark), "--qubits", "12", "--block-bits", "6",
            "--target", "8", "--gate", "h", "--precision", "fp32",
            "--warmup", "1", "--iterations", "3",
            "--trace-orbit-activity", "off", "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--active-id-orbit-planner", "on",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(completed.returncode == 0, completed.stderr)
    rows = [json.loads(line) for line in completed.stdout.splitlines()]
    raw_rows = [row for row in rows if row.get("record_type") == "cuda_gate_raw"]
    require(raw_rows, "benchmark emitted no raw rows")
    by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in raw_rows:
        case_id = row.get("case_id")
        require(isinstance(case_id, str) and case_id, "raw row lacks case ID")
        by_case[case_id].append(row)
    for case_id, case_rows in by_case.items():
        require(len(case_rows) == 6, f"{case_id}: expected 3 dense + 3 sparse rows")
        require(
            {row.get("backend") for row in case_rows}
            == {"dense_cuda", "block_sparse_cuda"},
            f"{case_id}: backend coverage is incomplete",
        )
        for backend in ("dense_cuda", "block_sparse_cuda"):
            backend_rows = [row for row in case_rows if row["backend"] == backend]
            require(len(backend_rows) == 3, f"{case_id}: wrong {backend} count")
            require(
                all(
                    row.get("pre_state_policy")
                    == "fresh_backend_import_per_iteration"
                    and row.get("gate_trace_reserve") == 1
                    for row in backend_rows
                ),
                f"{case_id}: timed rows lack fixed-pre-state provenance",
            )
            require(
                len({row.get("pre_state_digest") for row in backend_rows}) == 1,
                f"{case_id}: {backend} changed its timed input state",
            )
            require(
                len({row.get("active_blocks") for row in backend_rows}) == 1,
                f"{case_id}: {backend} changed representation support between samples",
            )
            require(
                all(
                    row.get("zero_estimator_shadow") is False
                    and row.get("zero_estimator_prediction_valid") is False
                    and row.get("zero_estimator_observation_valid") is False
                    and row.get("predicted_candidate_zero_block_ratio") is None
                    and row.get("observed_candidate_zero_block_ratio") is None
                    and row.get("estimator_model_maturity") is None
                    and "predicted_zero_block_ratio" not in row
                    and "observed_zero_block_ratio" not in row
                    and "zero_estimator_confidence" not in row
                    for row in backend_rows
                ),
                f"{case_id}: estimator-off rows fabricated candidate evidence",
            )
        require(
            len({row.get("pre_state_digest") for row in case_rows}) == 1,
            f"{case_id}: dense and sparse did not receive the same input state",
        )

    shadow_completed = subprocess.run(
        [
            str(benchmark), "--qubits", "8", "--block-bits", "4",
            "--target", "6", "--gate", "h", "--precision", "fp32",
            "--warmup", "0", "--iterations", "1",
            "--trace-orbit-activity", "off", "--certified-support", "off",
            "--deferred-monomial-epoch", "off",
            "--active-id-orbit-planner", "on",
            "--zero-estimator-shadow", "on",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    require(shadow_completed.returncode == 0, shadow_completed.stderr)
    shadow_all_rows = [
        json.loads(line) for line in shadow_completed.stdout.splitlines()
    ]
    shadow_rows = [
        row
        for row in shadow_all_rows
        if row.get("record_type") == "cuda_gate_raw"
    ]
    require(shadow_rows, "shadow benchmark emitted no raw rows")
    for row in shadow_rows:
        if row.get("backend") == "block_sparse_cuda":
            require(
                row.get("estimator_authority") == "cost_only"
                and row.get("zero_estimator_prediction_valid") is True
                and row.get("zero_estimator_observation_valid") is True
                and isinstance(
                    row.get("predicted_candidate_zero_block_ratio"),
                    (int, float),
                )
                and isinstance(
                    row.get("observed_candidate_zero_block_ratio"),
                    (int, float),
                )
                and isinstance(
                    row.get("estimator_model_maturity"), (int, float)
                ),
                "sparse shadow row omitted cost-only candidate telemetry",
            )
        else:
            require(
                row.get("backend") == "dense_cuda"
                and row.get("estimator_authority") == "disabled"
                and row.get("zero_estimator_prediction_valid") is False
                and row.get("zero_estimator_observation_valid") is False
                and row.get("predicted_candidate_zero_block_ratio") is None
                and row.get("observed_candidate_zero_block_ratio") is None
                and row.get("estimator_model_maturity") is None,
                "dense shadow-policy row fabricated estimator telemetry",
            )
    print(f"CUDA fixed-pre-state benchmark test passed: {len(by_case)} cases")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, json.JSONDecodeError) as error:
        raise SystemExit(f"ERROR: {error}")
