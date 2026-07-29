#!/usr/bin/env python3
"""Deterministic statistics for paired OrbitScale experiment cells.

The pairing unit is supplied by the caller.  For the primary OrbitScale
campaign, one element in each input is the within-cell total for the same
circuit/seed/geometry/rank/topology cell.  Ratios and differences are formed
*before* aggregation so the bootstrap always resamples intact pairs.

The reported point estimate is the exact sample median (the two central order
statistics are averaged for an even sample count).  The confidence interval is
a two-sided 95% nonparametric, paired, n-out-of-n bootstrap percentile interval
for that median.  It uses 10,000 replicates, Hyndman--Fan Type-7 percentiles,
and a fixed SplitMix64 generator with unbiased rejection sampling.  Both the
generator and its seed are implemented here rather than delegated to
``random`` so results remain stable across Python versions.

All public results contain only JSON scalar/list/dictionary types and finite
floating-point values.  ``canonical_json`` additionally serializes with sorted
keys, compact separators, and ``allow_nan=False``.
"""

from __future__ import annotations

import json
import math
from numbers import Real
from typing import Any, Iterable, Literal, Sequence


DEFAULT_BOOTSTRAP_REPLICATES = 10_000
DEFAULT_BOOTSTRAP_SEED = 0x4F524249
BOOTSTRAP_METHOD = (
    "paired_nonparametric_n_out_of_n_bootstrap_median_"
    "percentile_type7"
)
RANDOM_GENERATOR = "splitmix64_rejection_sampling_v1"

_MASK64 = (1 << 64) - 1
_UINT64_RANGE = 1 << 64


def _finite_float(value: object, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{location}: expected a finite number")
    try:
        result = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{location}: expected a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{location}: expected a finite number")
    # Avoid carrying a platform-independent but semantically distracting -0.0
    # into sealed JSON evidence.
    return 0.0 if result == 0.0 else result


def _finite_values(values: Iterable[Real], location: str) -> list[float]:
    checked = [
        _finite_float(value, f"{location}[{index}]")
        for index, value in enumerate(values)
    ]
    if not checked:
        raise ValueError(f"{location}: input must not be empty")
    return checked


def _finite_result(value: float, location: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{location}: computed a non-finite result")
    return 0.0 if value == 0.0 else value


def _midpoint(lower: float, upper: float) -> float:
    """Return a finite midpoint without overflowing same-sign endpoints."""

    if lower <= 0.0 <= upper:
        value = lower / 2.0 + upper / 2.0
    else:
        value = lower + (upper - lower) / 2.0
    return _finite_result(value, "median")


def _median_checked(values: Sequence[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return _midpoint(ordered[middle - 1], ordered[middle])


def exact_median(values: Iterable[Real]) -> float:
    """Return the exact sample median of non-empty finite observations."""

    return _median_checked(_finite_values(values, "median values"))


def min_max_range(values: Iterable[Real]) -> dict[str, float]:
    """Return the exact minimum and maximum of finite observations."""

    checked = _finite_values(values, "range values")
    return {
        "minimum": min(checked),
        "maximum": max(checked),
    }


def _interpolate(lower: float, upper: float, fraction: float) -> float:
    if lower <= 0.0 <= upper:
        value = lower * (1.0 - fraction) + upper * fraction
    else:
        value = lower + (upper - lower) * fraction
    return _finite_result(value, "percentile")


def _percentile_type7_checked(
    ordered_values: Sequence[float],
    probability: float,
) -> float:
    position = (len(ordered_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered_values[lower_index]
    return _interpolate(
        ordered_values[lower_index],
        ordered_values[upper_index],
        position - lower_index,
    )


class _SplitMix64:
    """Small, fully specified SplitMix64 stream used only for bootstrapping."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = seed & _MASK64

    def next_uint64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        value = self._state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (value ^ (value >> 31)) & _MASK64

    def randbelow(self, bound: int) -> int:
        if bound <= 0 or bound > _UINT64_RANGE:
            raise ValueError("random bound must be in [1, 2**64]")
        limit = _UINT64_RANGE - (_UINT64_RANGE % bound)
        while True:
            value = self.next_uint64()
            if value < limit:
                return value % bound


def _bootstrap_arguments(replicates: object, seed: object) -> tuple[int, int]:
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates <= 0
    ):
        raise ValueError("bootstrap replicates must be a positive integer")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
        or seed > _MASK64
    ):
        raise ValueError("bootstrap seed must be an integer in [0, 2**64-1]")
    return replicates, seed


def paired_bootstrap_median_ci(
    paired_effects: Iterable[Real],
    *,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Return a deterministic 95% percentile CI for paired-effect median.

    ``paired_effects`` must contain one already-paired ratio or difference per
    experimental cell.  Each bootstrap replicate samples ``n`` of these
    effects with replacement and computes their exact sample median.
    """

    checked = _finite_values(paired_effects, "paired effects")
    replicate_count, checked_seed = _bootstrap_arguments(replicates, seed)
    generator = _SplitMix64(checked_seed)
    sample_count = len(checked)
    estimates = []
    for _ in range(replicate_count):
        sample = [
            checked[generator.randbelow(sample_count)]
            for _ in range(sample_count)
        ]
        estimates.append(_median_checked(sample))
    estimates.sort()
    return {
        "confidence_level": 0.95,
        "lower": _percentile_type7_checked(estimates, 0.025),
        "method": BOOTSTRAP_METHOD,
        "random_generator": RANDOM_GENERATOR,
        "random_seed": checked_seed,
        "resamples": replicate_count,
        "resample_size": sample_count,
        "resample_unit": "paired_experiment_cell",
        "statistic": "median",
        "upper": _percentile_type7_checked(estimates, 0.975),
    }


def _paired_values(
    left: Iterable[Real],
    right: Iterable[Real],
) -> tuple[list[float], list[float]]:
    left_raw = list(left)
    right_raw = list(right)
    if not left_raw and not right_raw:
        raise ValueError("paired samples must not be empty")
    if len(left_raw) != len(right_raw):
        raise ValueError(
            "paired samples size mismatch: "
            f"left has {len(left_raw)}, right has {len(right_raw)}"
        )
    return (
        [
            _finite_float(value, f"left[{index}]")
            for index, value in enumerate(left_raw)
        ],
        [
            _finite_float(value, f"right[{index}]")
            for index, value in enumerate(right_raw)
        ],
    )


def _paired_effect_summary(
    left: Iterable[Real],
    right: Iterable[Real],
    *,
    effect: Literal["ratio", "difference"],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    left_values, right_values = _paired_values(left, right)
    effects: list[float] = []
    for index, (left_value, right_value) in enumerate(
        zip(left_values, right_values, strict=True)
    ):
        if effect == "ratio":
            if right_value == 0.0:
                raise ValueError(
                    f"paired ratio denominator at index {index} is zero"
                )
            value = left_value / right_value
            definition = "left_over_right"
        else:
            value = left_value - right_value
            definition = "left_minus_right"
        effects.append(
            _finite_result(value, f"paired {effect} at index {index}")
        )

    bounds = min_max_range(effects)
    return {
        "bootstrap_95_percent_ci": paired_bootstrap_median_ci(
            effects,
            replicates=replicates,
            seed=seed,
        ),
        "effect": effect,
        "effect_definition": definition,
        "maximum": bounds["maximum"],
        "median": exact_median(effects),
        "minimum": bounds["minimum"],
        "pair_count": len(effects),
        "pairing": "same_index_experiment_cell",
    }


def paired_ratio_summary(
    numerators: Iterable[Real],
    denominators: Iterable[Real],
    *,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarize per-cell ``numerator / denominator`` paired effects."""

    return _paired_effect_summary(
        numerators,
        denominators,
        effect="ratio",
        replicates=replicates,
        seed=seed,
    )


def paired_difference_summary(
    minuends: Iterable[Real],
    subtrahends: Iterable[Real],
    *,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Summarize per-cell ``minuend - subtrahend`` paired effects."""

    return _paired_effect_summary(
        minuends,
        subtrahends,
        effect="difference",
        replicates=replicates,
        seed=seed,
    )


def canonical_json(value: object) -> str:
    """Serialize a helper result using a stable, strict JSON representation."""

    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


__all__ = [
    "BOOTSTRAP_METHOD",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "DEFAULT_BOOTSTRAP_SEED",
    "RANDOM_GENERATOR",
    "canonical_json",
    "exact_median",
    "min_max_range",
    "paired_bootstrap_median_ci",
    "paired_difference_summary",
    "paired_ratio_summary",
]
