#!/usr/bin/env python3
"""Regression tests for deterministic OrbitScale paired statistics."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPOSITORY_ROOT / "scripts" / "orbitscale_statistics.py"
SPEC = importlib.util.spec_from_file_location(
    "orbitscale_statistics",
    MODULE_PATH,
)
assert SPEC is not None and SPEC.loader is not None
statistics = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = statistics
SPEC.loader.exec_module(statistics)


class OrbitScaleStatisticsTest(unittest.TestCase):
    def test_exact_median_and_min_max_range(self) -> None:
        values = [9, -3, 5, 1]
        self.assertEqual(statistics.exact_median(values), 3.0)
        self.assertEqual(
            statistics.min_max_range(values),
            {"minimum": -3.0, "maximum": 9.0},
        )
        self.assertEqual(statistics.exact_median([8, 1, 3]), 3.0)
        self.assertEqual(
            statistics.exact_median([-float("1e308"), float("1e308")]),
            0.0,
        )
        self.assertEqual(values, [9, -3, 5, 1])

    def test_ratio_summary_forms_effects_within_each_paired_cell(self) -> None:
        result = statistics.paired_ratio_summary(
            [2, 40, 12],
            [1, 10, 6],
            replicates=256,
        )
        self.assertEqual(result["effect_definition"], "left_over_right")
        self.assertEqual(result["pair_count"], 3)
        self.assertEqual(result["median"], 2.0)
        self.assertEqual(result["minimum"], 2.0)
        self.assertEqual(result["maximum"], 4.0)
        interval = result["bootstrap_95_percent_ci"]
        self.assertEqual(interval["resample_size"], 3)
        self.assertEqual(interval["resamples"], 256)
        self.assertEqual(interval["lower"], 2.0)
        self.assertEqual(interval["upper"], 4.0)

    def test_difference_summary_and_constant_interval(self) -> None:
        result = statistics.paired_difference_summary(
            [11, 21, 31, 41, 51],
            [1, 11, 21, 31, 41],
        )
        self.assertEqual(result["effect_definition"], "left_minus_right")
        self.assertEqual(result["median"], 10.0)
        self.assertEqual(result["minimum"], 10.0)
        self.assertEqual(result["maximum"], 10.0)
        interval = result["bootstrap_95_percent_ci"]
        self.assertEqual(interval["lower"], 10.0)
        self.assertEqual(interval["upper"], 10.0)
        self.assertEqual(
            interval["resamples"],
            statistics.DEFAULT_BOOTSTRAP_REPLICATES,
        )

    def test_default_bootstrap_is_repeatable_and_has_fixed_metadata(self) -> None:
        effects = [float(index) for index in range(1, 91)]
        first = statistics.paired_bootstrap_median_ci(effects)
        second = statistics.paired_bootstrap_median_ci(effects)
        self.assertEqual(first, second)
        self.assertEqual(first["confidence_level"], 0.95)
        self.assertEqual(first["method"], statistics.BOOTSTRAP_METHOD)
        self.assertEqual(first["random_generator"], statistics.RANDOM_GENERATOR)
        self.assertEqual(
            first["random_seed"],
            statistics.DEFAULT_BOOTSTRAP_SEED,
        )
        self.assertEqual(first["resamples"], 10_000)
        self.assertEqual(first["resample_size"], 90)
        # Golden endpoints freeze the seed, SplitMix64 transition,
        # rejection sampler, median, and Type-7 percentile implementation.
        self.assertEqual(first["lower"], 36.0)
        self.assertEqual(first["upper"], 54.5)

    def test_rejects_empty_and_mismatched_samples_explicitly(self) -> None:
        with self.assertRaisesRegex(ValueError, "median values.*must not be empty"):
            statistics.exact_median([])
        with self.assertRaisesRegex(ValueError, "range values.*must not be empty"):
            statistics.min_max_range([])
        with self.assertRaisesRegex(ValueError, "paired effects.*must not be empty"):
            statistics.paired_bootstrap_median_ci([])
        with self.assertRaisesRegex(ValueError, "paired samples must not be empty"):
            statistics.paired_ratio_summary([], [])
        with self.assertRaisesRegex(ValueError, "size mismatch.*2.*1"):
            statistics.paired_difference_summary([1, 2], [1])

    def test_rejects_non_finite_non_numeric_and_invalid_ratio_values(self) -> None:
        for value in (math.nan, math.inf, -math.inf, True, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite number"):
                    statistics.exact_median([value])
        with self.assertRaisesRegex(ValueError, "denominator.*zero"):
            statistics.paired_ratio_summary([1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "computed a non-finite result"):
            statistics.paired_ratio_summary([1e308], [1e-308])
        with self.assertRaisesRegex(ValueError, "computed a non-finite result"):
            statistics.paired_difference_summary([1e308], [-1e308])

    def test_rejects_invalid_bootstrap_configuration(self) -> None:
        for replicates in (0, -1, True, 1.5):
            with self.subTest(replicates=replicates):
                with self.assertRaisesRegex(
                    ValueError,
                    "replicates must be a positive integer",
                ):
                    statistics.paired_bootstrap_median_ci(
                        [1.0],
                        replicates=replicates,
                    )
        for seed in (-1, True, 1 << 64):
            with self.subTest(seed=seed):
                with self.assertRaisesRegex(
                    ValueError,
                    "seed must be an integer",
                ):
                    statistics.paired_bootstrap_median_ci([1.0], seed=seed)

    def test_results_have_canonical_strict_json_encoding(self) -> None:
        result = statistics.paired_ratio_summary(
            [1.0, 2.0, 3.0],
            [2.0, 2.0, 2.0],
            replicates=64,
        )
        encoded = statistics.canonical_json(result)
        self.assertEqual(
            encoded,
            json.dumps(
                result,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
        self.assertEqual(json.loads(encoded), result)
        self.assertFalse(encoded.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
