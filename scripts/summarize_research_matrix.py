#!/usr/bin/env python3
"""Summarize frozen OrbitSparse research pairs without promoting a claim.

Only ``orbitsparse_research_pair_v1`` records participate in timing
statistics.  Capability/probe records are inventoried separately.  Pair,
cell, timer, correctness, and binary contracts fail closed: an invalid row is
never silently dropped to make a cell look complete.
"""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


PAIR_RECORD_TYPE = "orbitsparse_research_pair_v1"
SUMMARY_RECORD_TYPE = "orbitsparse_research_matrix_summary_v1"
ALLOWED_REGIMES = {"local_support", "real_remote", "dense_adverse"}
ALLOWED_TIMER_METRIC = "gate_steady_state_ms"
ALLOWED_ORDERS = {"orbit-first", "baseline-first"}
MIN_CI_PAIRS = 5
DEFAULT_BOOTSTRAP_SEED = 20260813
DEFAULT_BOOTSTRAP_SAMPLES = 20000
EXPECTED_BASE_CELLS = {
    "N1.local_support",
    "N1.dense_adverse",
    "N2.local_support",
    "N2.real_remote",
    "N2.dense_adverse",
    "N4.local_support",
    "N4.real_remote",
    "N4.dense_adverse",
}
EXPECTED_NOT_APPLICABLE_CELLS = {"N1.real_remote"}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
CORRECTNESS_RECORD_TYPE = "orbitsparse_research_correctness_v1"
NOT_APPLICABLE_RECORD_TYPE = "orbitsparse_research_cell_v1"
KNOWN_AUXILIARY_RECORD_TYPES = {
    "orbitsparse_capability_probe_v1",
    "orbitsparse_research_environment_v1",
    "orbitsparse_research_resume_v1",
    "orbitsparse_research_checkpoint_v1",
    "orbitsparse_research_capability_v1",
    CORRECTNESS_RECORD_TYPE,
    "orbitsparse_research_backend_event_v1",
    "orbitsparse_research_analysis_v1",
    NOT_APPLICABLE_RECORD_TYPE,
    "orbitsparse_research_campaign_complete_v1",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0.0
    )


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _support_metadata(record: Mapping[str, Any], errors: List[str]) -> Dict[str, Any]:
    """Extract the preregistered density/support description for a cell."""

    result: Dict[str, Any] = {}
    for name in (
        "density",
        "block_density",
        "exact_block_density",
        "initial_support_density",
        "final_support_density",
    ):
        if name not in record:
            continue
        value = record[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            errors.append(f"{name} must be finite and in [0, 1]")
        else:
            result[name] = float(value)
    for name in (
        "qubits",
        "num_qubits",
        "block_bits",
        "logical_block_count",
        "initial_active_blocks",
        "final_active_blocks",
        "active_blocks",
        "active_block_count",
        "global_active_count",
        "support_size",
    ):
        if name not in record:
            continue
        value = record[name]
        if not _is_int(value) or value < 0:
            errors.append(f"{name} must be a non-negative integer")
        else:
            result[name] = value
    if "support_metadata" in record:
        value = record["support_metadata"]
        if not isinstance(value, dict) or not value:
            errors.append("support_metadata must be a non-empty object")
        else:
            result["support_metadata"] = value
    if not result:
        errors.append("one density or support metadata field is required")
    if "final_support_density" not in result:
        errors.append("final_support_density is required for the research surface")
    return result


def _timer_metric(
    record: Mapping[str, Any], orbit: Mapping[str, Any], baseline: Mapping[str, Any], errors: List[str]
) -> Any:
    pair_metric = record.get("timer_metric")
    orbit_metric = orbit.get("timer_metric", pair_metric)
    baseline_metric = baseline.get("timer_metric", pair_metric)
    if pair_metric is None and ("timer_metric" not in orbit or "timer_metric" not in baseline):
        errors.append("timer_metric is required at pair level or in both backends")
        return None
    metrics = [metric for metric in (pair_metric, orbit_metric, baseline_metric) if metric is not None]
    if not metrics or any(metric != metrics[0] for metric in metrics):
        errors.append("OrbitSparse and baseline timer_metric values must match")
        return None
    if metrics[0] != ALLOWED_TIMER_METRIC:
        errors.append(f"timer_metric must be {ALLOWED_TIMER_METRIC!r}")
    return metrics[0]


def _backend(
    value: Any, name: str, errors: List[str]
) -> Dict[str, Any]:
    if not isinstance(value, dict):
        errors.append(f"{name} must be an object")
        return {}
    result = dict(value)
    if not _nonempty_string(value.get("backend")):
        errors.append(f"{name}.backend must be a non-empty string")
    sha = value.get("binary_sha256")
    if not isinstance(sha, str) or SHA256_RE.fullmatch(sha) is None:
        errors.append(f"{name}.binary_sha256 must be a 64-hex SHA-256")
    if not _is_int(value.get("returncode")) or value.get("returncode") != 0:
        errors.append(f"{name}.returncode must be integer zero")
    if not _positive_number(value.get("gate_steady_state_ms")):
        errors.append(f"{name}.gate_steady_state_ms must be finite and positive")
    evaluated = value.get("accuracy_evaluated")
    passed = value.get("accuracy_pass")
    if not isinstance(evaluated, bool):
        errors.append(f"{name}.accuracy_evaluated must be boolean")
    if not isinstance(passed, bool):
        errors.append(f"{name}.accuracy_pass must be boolean")
    if evaluated is True and passed is not True:
        errors.append(f"{name}.accuracy_pass must be true when accuracy is evaluated")
    if evaluated is False and passed is not False:
        errors.append(f"{name}.accuracy_pass must be false when accuracy is not evaluated")
    return result


def validate_pair(record: Any, source: str, line_number: int) -> Dict[str, Any]:
    """Validate one pair and return a normalized row plus all errors."""

    errors: List[str] = []
    if not isinstance(record, dict):
        return {
            "source": source,
            "line_number": line_number,
            "cell_id": None,
            "errors": ["pair record must be an object"],
        }

    def require_string(name: str) -> Any:
        value = record.get(name)
        if not _nonempty_string(value):
            errors.append(f"{name} must be a non-empty string")
        return value

    cell_id = require_string("cell_id")
    topology = require_string("topology")
    regime = record.get("regime")
    if regime not in ALLOWED_REGIMES:
        errors.append("regime must be local_support, real_remote, or dense_adverse")
    node_count = record.get("node_count")
    rank_count = record.get("rank_count")
    if not _is_int(node_count) or node_count < 1:
        errors.append("node_count must be a positive integer")
    if not _is_int(rank_count) or rank_count < 1:
        errors.append("rank_count must be a positive integer")
    elif _is_int(node_count) and rank_count < node_count:
        errors.append("rank_count cannot be smaller than node_count")

    circuit = record.get("circuit")
    fixture = record.get("fixture")
    if not _nonempty_string(circuit) and not _nonempty_string(fixture):
        errors.append("circuit or fixture must be a non-empty string")
    circuit_name = circuit if _nonempty_string(circuit) else fixture
    digest = require_string("circuit_digest")
    repeat = record.get("repeat")
    if not _is_int(repeat) or repeat < 1:
        errors.append("repeat must be a positive integer")
    order = record.get("order")
    if order not in ALLOWED_ORDERS:
        errors.append("order must be orbit-first or baseline-first")

    support = _support_metadata(record, errors)
    orbit = _backend(record.get("orbitsparse"), "orbitsparse", errors)
    baseline = _backend(record.get("baseline"), "baseline", errors)
    metric = _timer_metric(record, orbit, baseline, errors)

    correctness = record.get("correctness")
    if not isinstance(correctness, dict):
        errors.append("correctness must be an object")
        correctness = {}
    for key in (
        "evaluated",
        "orbit_accuracy_pass",
        "baseline_accuracy_pass",
        "digest_match",
    ):
        if correctness.get(key) is not True:
            errors.append(f"correctness.{key} must be true")

    inter_node_bytes = record.get("inter_node_payload_bytes")
    if not _is_int(inter_node_bytes) or inter_node_bytes < 0:
        errors.append("inter_node_payload_bytes must be a non-negative integer")
    elif regime == "real_remote" and inter_node_bytes == 0:
        errors.append("real_remote pair requires positive inter_node_payload_bytes")
    if regime == "real_remote" and (_is_int(node_count) and node_count < 2):
        errors.append("real_remote pair requires node_count >= 2")

    if record.get("valid_pair") is not True:
        errors.append("valid_pair must be true")
    if "hold_reason" not in record:
        errors.append("hold_reason is required")
    elif record.get("valid_pair") is True and record.get("hold_reason") not in (None, ""):
        errors.append("valid_pair=true cannot carry a non-empty hold_reason")
    if record.get("claim_eligible") is not False:
        errors.append("claim_eligible must be false")
    if "companion_id" in record and not _nonempty_string(record.get("companion_id")):
        errors.append("companion_id must be a non-empty string when present")
    timing_needs_companion = (
        orbit.get("accuracy_evaluated") is False
        or baseline.get("accuracy_evaluated") is False
    )
    if timing_needs_companion and not _nonempty_string(record.get("companion_id")):
        errors.append("unevaluated timing pair requires a correctness companion_id")

    family = record.get("family")
    if family is not None and not _nonempty_string(family):
        errors.append("family must be a non-empty string when present")
    if family is None and _nonempty_string(circuit_name):
        family = circuit_name.split(".", 1)[0]

    return {
        "source": source,
        "line_number": line_number,
        "cell_id": cell_id,
        "topology": topology,
        "node_count": node_count,
        "rank_count": rank_count,
        "regime": regime,
        "family": family,
        "circuit": circuit_name,
        "circuit_digest": digest,
        "repeat": repeat,
        "order": order,
        "support_metadata": support,
        "orbitsparse": orbit,
        "baseline": baseline,
        "timer_metric": metric,
        "correctness": correctness,
        "experiment_metadata": {
            name: record.get(name)
            for name in (
                "qubits",
                "block_bits",
                "logical_block_count",
                "gate_count",
                "occupancy_class",
            )
            if name in record
        },
        "inter_node_payload_bytes": inter_node_bytes,
        "companion_id": record.get("companion_id"),
        "errors": errors,
    }


def read_jsonl(paths: Sequence[Path]) -> Tuple[
    List[Dict[str, Any]],
    Counter,
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
    List[Dict[str, Any]],
]:
    pairs: List[Dict[str, Any]] = []
    ignored: Counter = Counter()
    failures: List[Dict[str, Any]] = []
    companions: Dict[str, Dict[str, Any]] = {}
    not_applicable: List[Dict[str, Any]] = []
    for path in paths:
        try:
            stream = path.open("r", encoding="utf-8")
        except OSError as error:
            failures.append({"source": str(path), "error": f"OSError: {error}"})
            continue
        with stream:
            for line_number, text in enumerate(stream, 1):
                if not text.strip():
                    continue
                try:
                    record = json.loads(text)
                except json.JSONDecodeError as error:
                    failures.append(
                        {"source": str(path), "line_number": line_number, "error": f"JSONDecodeError: {error.msg}"}
                    )
                    continue
                if not isinstance(record, dict):
                    failures.append(
                        {"source": str(path), "line_number": line_number, "error": "JSONL row is not an object"}
                    )
                    continue
                record_type = record.get("record_type")
                if record_type != PAIR_RECORD_TYPE:
                    if record_type not in KNOWN_AUXILIARY_RECORD_TYPES:
                        failures.append(
                            {
                                "source": str(path),
                                "line_number": line_number,
                                "error": (
                                    "unsupported or missing record_type: "
                                    + repr(record_type)
                                ),
                            }
                        )
                        continue
                    if record_type == CORRECTNESS_RECORD_TYPE:
                        identifier = record.get("companion_id")
                        if not _nonempty_string(identifier):
                            failures.append(
                                {
                                    "source": str(path),
                                    "line_number": line_number,
                                    "error": "correctness companion lacks companion_id",
                                }
                            )
                            continue
                        if identifier in companions:
                            failures.append(
                                {
                                    "source": str(path),
                                    "line_number": line_number,
                                    "error": f"duplicate correctness companion_id: {identifier}",
                                }
                            )
                            continue
                        companions[str(identifier)] = record
                    elif record_type == NOT_APPLICABLE_RECORD_TYPE:
                        if record.get("status") != "NOT_APPLICABLE":
                            failures.append(
                                {
                                    "source": str(path),
                                    "line_number": line_number,
                                    "error": "research cell auxiliary record must be NOT_APPLICABLE",
                                }
                            )
                            continue
                        not_applicable.append(
                            {
                                "cell_id": record.get("cell_id"),
                                "topology": record.get("topology"),
                                "node_count": record.get("node_count"),
                                "rank_count": record.get("rank_count"),
                                "regime": record.get("regime"),
                                "fixture": record.get("fixture"),
                                "status": "NOT_APPLICABLE",
                                "reason": record.get("reason"),
                                "planned_pairs": record.get("planned_pairs"),
                                "prototype_mode": record.get("prototype_mode"),
                                "claim_eligible": record.get("claim_eligible"),
                            }
                        )
                    ignored[str(record_type or "<missing>")] += 1
                    continue
                pairs.append(validate_pair(record, str(path), line_number))
    return pairs, ignored, failures, companions, not_applicable


def _validate_companion(
    row: Mapping[str, Any], companion: Any
) -> List[str]:
    errors: List[str] = []
    if not isinstance(companion, dict):
        return ["referenced correctness companion was not found"]
    for key in ("cell_id", "topology", "node_count", "rank_count", "regime"):
        if companion.get(key) != row.get(key):
            errors.append(f"correctness companion {key} mismatch")
    companion_fixture = companion.get("fixture") or companion.get("circuit")
    if companion_fixture != row.get("circuit"):
        errors.append("correctness companion fixture mismatch")
    for side in ("orbitsparse", "baseline"):
        expected = row.get(side, {})
        observed = companion.get(side, {})
        for key in ("backend", "binary_sha256"):
            if observed.get(key) != expected.get(key):
                errors.append(f"correctness companion {side}.{key} mismatch")
        if observed.get("returncode") != 0:
            errors.append(f"correctness companion {side}.returncode must be zero")
        if observed.get("accuracy_evaluated") is not True:
            errors.append(f"correctness companion {side}.accuracy_evaluated must be true")
        if observed.get("accuracy_pass") is not True:
            errors.append(f"correctness companion {side}.accuracy_pass must be true")
        if observed.get("circuit_digest") != row.get("circuit_digest"):
            errors.append(f"correctness companion {side}.circuit_digest mismatch")
    correctness = companion.get("correctness")
    if not isinstance(correctness, dict):
        errors.append("correctness companion correctness object is missing")
    else:
        for key in (
            "evaluated",
            "orbit_accuracy_pass",
            "baseline_accuracy_pass",
            "digest_match",
            "pass",
        ):
            if correctness.get(key) is not True:
                errors.append(f"correctness companion correctness.{key} must be true")
    if companion.get("valid_for_timing") is not True:
        errors.append("correctness companion valid_for_timing must be true")
    if companion.get("claim_eligible") is not False:
        errors.append("correctness companion claim_eligible must be false")
    for key in (
        "logical_block_count",
        "initial_active_blocks",
        "final_active_blocks",
        "initial_support_density",
        "final_support_density",
    ):
        pair_value = row.get("support_metadata", {}).get(key)
        if companion.get(key) != pair_value:
            errors.append(f"correctness companion {key} mismatch")
    for key in ("qubits", "block_bits", "gate_count", "occupancy_class"):
        if companion.get(key) != row.get("experiment_metadata", {}).get(key):
            errors.append(f"correctness companion {key} mismatch")
    if row.get("regime") == "real_remote":
        if companion.get("remote_transport_valid") is not True:
            errors.append("correctness companion remote_transport_valid must be true")
        value = companion.get("inter_node_payload_bytes")
        if not _is_int(value) or value <= 0:
            errors.append("correctness companion requires positive inter-node bytes")
    return errors


def _validate_complete_grid(
    pairs: Sequence[Mapping[str, Any]], not_applicable: Sequence[Mapping[str, Any]]
) -> List[str]:
    errors: List[str] = []
    observed = {str(row.get("cell_id")) for row in pairs}
    missing = sorted(EXPECTED_BASE_CELLS - observed)
    if missing:
        errors.append("missing required base cells: " + ", ".join(missing))
    not_applicable_ids = {
        str(row.get("cell_id"))
        for row in not_applicable
        if row.get("status") == "NOT_APPLICABLE"
    }
    missing_na = sorted(EXPECTED_NOT_APPLICABLE_CELLS - not_applicable_ids)
    if missing_na:
        errors.append(
            "missing required NOT_APPLICABLE cells: " + ", ".join(missing_na)
        )
    for row in not_applicable:
        if row.get("cell_id") != "N1.real_remote":
            errors.append("only N1.real_remote may be NOT_APPLICABLE")
            continue
        expected_na = {
            "topology": "N1", "node_count": 1, "rank_count": 4,
            "regime": "real_remote",
            "reason": "single_node_has_no_inter_node_transport",
            "planned_pairs": 0, "prototype_mode": True, "claim_eligible": False,
        }
        for key, expected in expected_na.items():
            if row.get(key) != expected:
                errors.append(f"N1.real_remote NOT_APPLICABLE requires {key}={expected!r}")
    expected_density = {
        "local_support": 1.0 / 4096.0,
        "real_remote": 1.0 / 4096.0,
        "dense_adverse": 1.0,
    }
    for row in pairs:
        cell_id = str(row.get("cell_id"))
        # Additional fallback-suffixed comparison groups are allowed.  Every
        # base-cell row must still retain the frozen q20/b8 research geometry.
        if cell_id not in EXPECTED_BASE_CELLS:
            continue
        topology = cell_id.split(".", 1)[0]
        expected_nodes, expected_ranks = {
            "N1": (1, 4), "N2": (2, 8), "N4": (4, 16)
        }[topology]
        expected_cell = {
            "topology": topology, "node_count": expected_nodes,
            "rank_count": expected_ranks, "regime": cell_id.split(".", 1)[1],
        }
        for key, expected in expected_cell.items():
            if row.get(key) != expected:
                errors.append(f"{cell_id} requires {key}={expected!r}")
        metadata = row.get("experiment_metadata", {})
        support = row.get("support_metadata", {})
        checks = {
            "qubits": 20,
            "block_bits": 8,
            "logical_block_count": 4096,
            "gate_count": 96,
            "occupancy_class": "small-discovery",
        }
        for key, expected in checks.items():
            if metadata.get(key) != expected:
                errors.append(f"{cell_id} requires {key}={expected!r}")
        density = support.get("final_support_density")
        expected = expected_density.get(str(row.get("regime")))
        if expected is None or not isinstance(density, (int, float)) or not math.isclose(
            float(density), expected, rel_tol=0.0, abs_tol=1e-15
        ):
            errors.append(
                f"{cell_id} requires final_support_density={expected!r}"
            )
    return list(dict.fromkeys(errors))


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(statistics.mean(math.log(value) for value in values))


def bootstrap_geometric(
    values: Sequence[float], *, samples: int, seed: int
) -> List[float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(samples):
        sample = [values[rng.randrange(len(values))] for _ in values]
        draws.append(geometric_mean(sample))
    draws.sort()
    low = int(0.025 * samples)
    high = max(low, int(0.975 * samples) - 1)
    return [draws[low], draws[high]]


def _ratio_definition(backend: Any) -> str:
    name = str(backend or "").lower()
    if "custatevec" in name:
        return "T_cuStateVec/T_OrbitSparse"
    if "dense" in name:
        return "T_dense/T_OrbitSparse"
    return "T_baseline/T_OrbitSparse"


def _contract(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "topology": row.get("topology"),
        "node_count": row.get("node_count"),
        "rank_count": row.get("rank_count"),
        "regime": row.get("regime"),
        "family": row.get("family"),
        "circuit": row.get("circuit"),
        "circuit_digest": row.get("circuit_digest"),
        "support_metadata": row.get("support_metadata"),
        "experiment_metadata": row.get("experiment_metadata"),
        "orbitsparse_backend": row.get("orbitsparse", {}).get("backend"),
        "orbitsparse_binary_sha256": row.get("orbitsparse", {}).get("binary_sha256"),
        "baseline_backend": row.get("baseline", {}).get("backend"),
        "baseline_binary_sha256": row.get("baseline", {}).get("binary_sha256"),
        "timer_metric": row.get("timer_metric"),
    }


def _comparison_group_key(row: Mapping[str, Any]) -> Tuple[str, str, str, str]:
    """Keep every baseline implementation and immutable binary disjoint."""

    return (
        str(row.get("cell_id")),
        str(row.get("baseline", {}).get("backend")),
        str(row.get("baseline", {}).get("binary_sha256")),
        str(row.get("orbitsparse", {}).get("binary_sha256")),
    )


def summarize_pairs(
    pairs: Sequence[Dict[str, Any]],
    *,
    ignored: Optional[Mapping[str, int]] = None,
    input_failures: Sequence[Dict[str, Any]] = (),
    companions: Optional[Mapping[str, Dict[str, Any]]] = None,
    not_applicable_cells: Sequence[Dict[str, Any]] = (),
    source_files: Sequence[str] = (),
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    require_complete_matrix: bool = False,
) -> Dict[str, Any]:
    """Create a fail-closed research-matrix summary from normalized pairs."""

    failures: List[Dict[str, Any]] = list(input_failures)
    companion_map = companions or {}
    grouped: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in pairs:
        companion_id = row.get("companion_id")
        companion_errors = _validate_companion(
            row, companion_map.get(str(companion_id))
        )
        if companion_errors:
            row["errors"] = list(row.get("errors", [])) + companion_errors
        if _nonempty_string(row.get("cell_id")):
            grouped[_comparison_group_key(row)].append(row)
        else:
            failures.append(
                {
                    "source": row.get("source"),
                    "line_number": row.get("line_number"),
                    "errors": row.get("errors") or ["missing cell_id"],
                }
            )

    grid_errors = (
        _validate_complete_grid(pairs, not_applicable_cells)
        if require_complete_matrix
        else []
    )
    if grid_errors:
        failures.append({"scope": "expected_research_grid", "errors": grid_errors})

    orbit_shas = sorted(
        {
            row.get("orbitsparse", {}).get("binary_sha256")
            for row in pairs
            if SHA256_RE.fullmatch(str(row.get("orbitsparse", {}).get("binary_sha256", "")))
        }
    )
    baseline_shas: Dict[str, List[str]] = {}
    by_backend: Dict[str, set] = defaultdict(set)
    for row in pairs:
        backend = row.get("baseline", {}).get("backend")
        sha = row.get("baseline", {}).get("binary_sha256")
        if _nonempty_string(backend) and SHA256_RE.fullmatch(str(sha or "")):
            by_backend[str(backend)].add(str(sha))
    baseline_shas = {key: sorted(value) for key, value in sorted(by_backend.items())}

    freeze_errors: List[str] = []
    if len(orbit_shas) > 1:
        freeze_errors.append("mixed OrbitSparse binary SHA-256 values are forbidden")
    for backend, shas in baseline_shas.items():
        if len(shas) > 1:
            freeze_errors.append(f"mixed {backend} binary SHA-256 values are forbidden")
    if freeze_errors:
        failures.append({"scope": "binary_freeze", "errors": freeze_errors})

    cells: List[Dict[str, Any]] = []
    for group_key in sorted(grouped):
        cell_id, baseline_backend, baseline_sha, orbit_sha = group_key
        rows = grouped[group_key]
        cell_errors: List[str] = []
        for row in rows:
            for error in row.get("errors", []):
                cell_errors.append(
                    f"{row.get('source')}:{row.get('line_number')}: {error}"
                )
        contracts = {_canonical(_contract(row)) for row in rows}
        if len(contracts) != 1:
            cell_errors.append("records in one cell have mismatched topology/circuit/support/backend/SHA/timer contracts")
        if len(rows) < MIN_CI_PAIRS:
            cell_errors.append(
                f"cell requires at least {MIN_CI_PAIRS} paired repeats"
            )
        repeats = [row.get("repeat") for row in rows if _is_int(row.get("repeat"))]
        if len(set(repeats)) != len(repeats):
            cell_errors.append("repeat values must be unique within a comparison group")
        if sorted(repeats) != list(range(1, len(rows) + 1)):
            cell_errors.append("repeat values must be contiguous starting at 1")
        ordered_rows = sorted(
            rows,
            key=lambda value: value.get("repeat")
            if _is_int(value.get("repeat"))
            else 1 << 60,
        )
        for previous, current in zip(ordered_rows, ordered_rows[1:]):
            if previous.get("order") == current.get("order"):
                cell_errors.append(
                    "order must alternate orbit-first/baseline-first across adjacent repeats"
                )
                break
        if freeze_errors:
            cell_errors.extend(freeze_errors)

        first = rows[0]
        group_digest = hashlib.sha256(
            _canonical(
                {
                    "cell_id": cell_id,
                    "baseline_backend": baseline_backend,
                    "baseline_binary_sha256": baseline_sha,
                    "orbitsparse_binary_sha256": orbit_sha,
                }
            ).encode("utf-8")
        ).hexdigest()[:16]
        comparison_group_id = f"{cell_id}:{baseline_backend}:{group_digest}"
        pair_rows: List[Dict[str, Any]] = []
        ratios: List[float] = []
        for row in ordered_rows:
            ratio = None
            if not row.get("errors"):
                ratio = float(row["baseline"]["gate_steady_state_ms"]) / float(
                    row["orbitsparse"]["gate_steady_state_ms"]
                )
                ratios.append(ratio)
            pair_rows.append(
                {
                    "repeat": row.get("repeat"),
                    "order": row.get("order"),
                    "companion_id": row.get("companion_id"),
                    "orbitsparse_gate_steady_state_ms": row.get("orbitsparse", {}).get("gate_steady_state_ms"),
                    "baseline_gate_steady_state_ms": row.get("baseline", {}).get("gate_steady_state_ms"),
                    "baseline_over_orbitsparse_ratio": ratio,
                    "inter_node_payload_bytes": row.get("inter_node_payload_bytes"),
                    "valid_pair": not bool(row.get("errors")),
                    "hold_reason": "; ".join(row.get("errors", [])),
                    "claim_eligible": False,
                }
            )

        # Do not publish statistics from a filtered subset of an invalid cell.
        complete = not cell_errors and len(ratios) == len(rows) and bool(rows)
        gm = geometric_mean(ratios) if complete else None
        cell_seed = int.from_bytes(
            hashlib.sha256(
                f"{bootstrap_seed}:{comparison_group_id}".encode("utf-8")
            ).digest()[:8],
            "big",
        )
        ci = (
            bootstrap_geometric(ratios, samples=bootstrap_samples, seed=cell_seed)
            if complete
            else None
        )
        regime = first.get("regime")
        positive_remote = sum(
            1 for row in rows if _is_int(row.get("inter_node_payload_bytes")) and row["inter_node_payload_bytes"] > 0
        )
        remote_required = regime == "real_remote"
        remote_pass = not remote_required or positive_remote == len(rows)
        definition = _ratio_definition(first.get("baseline", {}).get("backend"))
        final_density = first.get("support_metadata", {}).get(
            "final_support_density"
        )
        inter_node_values = sorted(
            {
                row.get("inter_node_payload_bytes")
                for row in rows
                if _is_int(row.get("inter_node_payload_bytes"))
            }
        )
        cell = {
            "cell_id": cell_id,
            "comparison_group_id": comparison_group_id,
            **_contract(first),
            "surface_axes": {
                "final_support_density": final_density,
                "inter_node_payload_bytes": inter_node_values,
            },
            "pair_count": len(rows),
            "valid_pair_count": len(rows) if complete else 0,
            "pairs": pair_rows,
            "ratio_definition": definition,
            "baseline_over_orbitsparse_ratios": ratios if complete else [],
            "geometric_mean_baseline_over_orbitsparse": gm,
            "bootstrap_95ci_geometric_mean": ci,
            "bootstrap_seed": cell_seed,
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_ci_valid": complete and len(rows) >= MIN_CI_PAIRS,
            "bootstrap_ci_min_pairs": MIN_CI_PAIRS,
            "wins": sum(value > 1.0 for value in ratios) if complete else 0,
            "losses": sum(value < 1.0 for value in ratios) if complete else 0,
            "ties": sum(value == 1.0 for value in ratios) if complete else 0,
            "remote_validity": {
                "required": remote_required,
                "positive_inter_node_pair_count": positive_remote,
                "passed": remote_pass and complete,
                "status": (
                    "PASS" if remote_required and remote_pass and complete
                    else "HOLD" if remote_required
                    else "NOT_APPLICABLE"
                ),
            },
            "status": "PASS_DIAGNOSTIC" if complete else "HOLD",
            "hold_reason": "; ".join(dict.fromkeys(cell_errors)),
            "claim_eligible": False,
        }
        if definition == "T_cuStateVec/T_OrbitSparse":
            cell["custatevec_over_orbitsparse_ratios"] = (
                ratios if complete else []
            )
            cell["geometric_mean_custatevec_over_orbitsparse"] = gm
            cell["bootstrap_95ci_custatevec_over_orbitsparse"] = ci
        elif definition == "T_dense/T_OrbitSparse":
            cell["dense_over_orbitsparse_ratios"] = ratios if complete else []
            cell["geometric_mean_dense_over_orbitsparse"] = gm
            cell["bootstrap_95ci_dense_over_orbitsparse"] = ci
        cells.append(cell)
        if cell_errors:
            failures.append(
                {
                    "cell_id": cell_id,
                    "comparison_group_id": comparison_group_id,
                    "errors": list(dict.fromkeys(cell_errors)),
                }
            )

    if not pairs:
        failures.append({"scope": "input", "errors": ["no orbitsparse_research_pair_v1 records found"]})
    complete_matrix = bool(cells) and not failures and all(cell["status"] == "PASS_DIAGNOSTIC" for cell in cells)
    return {
        "record_type": SUMMARY_RECORD_TYPE,
        "status": "PASS_DIAGNOSTIC_SOTA_HOLD" if complete_matrix else "HOLD",
        "source_files": list(source_files),
        "timer_metric": ALLOWED_TIMER_METRIC,
        "input_pair_record_count": len(pairs),
        "cell_count": len(cells),
        "ignored_record_count": sum((ignored or {}).values()),
        "ignored_record_types": dict(sorted((ignored or {}).items())),
        "correctness_companion_count": len(companion_map),
        "not_applicable_cells": sorted(
            list(not_applicable_cells), key=lambda value: str(value.get("cell_id"))
        ),
        "binary_freeze": {
            "orbitsparse_binary_sha256": orbit_shas,
            "baseline_binary_sha256_by_backend": baseline_shas,
            "passed": not freeze_errors,
        },
        "bootstrap": {
            "method": "paired geometric-mean percentile bootstrap",
            "seed": bootstrap_seed,
            "samples": bootstrap_samples,
            "confidence": 0.95,
        },
        "cells": cells,
        "failures": failures,
        "performance_comparison_valid": complete_matrix,
        "complete_grid_required": require_complete_matrix,
        "complete_grid_passed": not grid_errors,
        "claim_eligible": False,
        "sota_claim_status": "SOTA_HOLD",
        "hold_reason": (
            "research matrix is diagnostic only; claim promotion requires independent frozen campaign gates"
            if complete_matrix
            else "missing, mismatched, invalid, remote-zero, or mixed-SHA evidence is held fail-closed"
        ),
    }


def summarize_files(
    paths: Sequence[Path], *, bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    require_complete_matrix: bool = True,
) -> Dict[str, Any]:
    pairs, ignored, failures, companions, not_applicable = read_jsonl(paths)
    return summarize_pairs(
        pairs,
        ignored=ignored,
        input_failures=failures,
        companions=companions,
        not_applicable_cells=not_applicable,
        source_files=[str(path) for path in paths],
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        require_complete_matrix=require_complete_matrix,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--input", dest="input_groups", action="append", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="development-only: summarize without requiring the frozen 8-cell grid",
    )
    args = parser.parse_args(argv)
    paths = list(args.inputs)
    for group in args.input_groups or []:
        paths.extend(Path(item) for item in group)
    if not paths:
        parser.error("at least one JSONL input is required")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    result = summarize_files(
        paths,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
        require_complete_matrix=not args.allow_partial,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "record_type": result["record_type"],
                "status": result["status"],
                "cell_count": result["cell_count"],
                "claim_eligible": False,
            },
            sort_keys=True,
        )
    )
    return 0 if result["performance_comparison_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
