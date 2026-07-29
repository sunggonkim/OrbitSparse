#!/usr/bin/env python3
"""Enforce the paper's top-tier visual and simple-metric contract."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PAPER = REPOSITORY_ROOT / "paper"
SECTIONS = PAPER / "sections"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"

SECTION_MARKERS = (
    ("00-abstract.tex", r"\begin{abstract}"),
    ("01-introduction.tex", r"\section{Introduction}"),
    ("02-background.tex", r"\section{Background and Motivation}"),
    ("03-design.tex", r"\section{Design}"),
    ("04-implementation.tex", r"\section{Implementation}"),
    ("05-evaluation.tex", r"\section{Evaluation}"),
    ("06-discussion-limitations.tex", r"\section{Discussion and Limitations}"),
    ("07-related-work.tex", r"\section{Related Work}"),
    ("08-conclusion.tex", r"\section{Conclusion}"),
)

ACTIVE_INPUTS = (
    r"\input{figures/teaser}",
    r"\input{figures/motivation-runtime}",
    r"\input{figures/system-overview}",
    r"\input{figures/selection-rule}",
    r"\input{figures/sparse-path}",
    r"\input{figures/timing-boundary}",
    r"\input{tables/workloads}",
    r"\input{figures/accuracy-results}",
    r"\input{figures/runtime-results}",
    r"\input{figures/throughput-results}",
    r"\input{figures/choice-cost}",
)

ACTIVE_FIGURES = (
    "teaser.tex",
    "motivation-runtime.tex",
    "system-overview.tex",
    "selection-rule.tex",
    "sparse-path.tex",
    "timing-boundary.tex",
    "accuracy-results.tex",
    "runtime-results.tex",
    "throughput-results.tex",
    "choice-cost.tex",
)


def active_section(name: str, marker: str) -> str:
    """Return the reader-facing suffix after the unexpanded legacy macro."""
    text = (SECTIONS / name).read_text(encoding="utf-8")
    start = text.rfind(marker)
    if start < 0:
        raise AssertionError(f"{name} has no active marker {marker!r}")
    return text[start:]


def reader_facing_paper() -> str:
    """Return all rendered section text, excluding compatibility archives."""
    return "\n".join(active_section(name, marker) for name, marker in SECTION_MARKERS)


class EvaluationFigureCoverageTest(unittest.TestCase):
    def test_single_canonical_paper_has_ten_figures_and_one_table(self) -> None:
        main = (PAPER / "main.tex").read_text(encoding="utf-8")
        self.assertIn(
            r"\title{OrbitScale: Choosing a Sparse or Full-State GPU Path "
            r"for Quantum Simulation}",
            main,
        )

        rendered_inputs = re.findall(
            r"\\input\{(?:figures|tables)/[^}]+\}",
            reader_facing_paper(),
        )
        self.assertEqual(rendered_inputs, list(ACTIVE_INPUTS))

        for name in ACTIVE_FIGURES:
            figure = (FIGURES / name).read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"\\begin\{figure\*?\}", figure)), 1)
            self.assertEqual(len(re.findall(r"\\label\{fig:[^}]+\}", figure)), 1)

        table = (TABLES / "workloads.tex").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"\\begin\{table\*?\}", table)), 1)
        self.assertIn(r"\label{tab:workloads}", table)

    def test_every_figure_and_table_source_remains_reachable(self) -> None:
        source = (PAPER / "main.tex").read_text(encoding="utf-8")
        source += "\n".join(
            path.read_text(encoding="utf-8") for path in SECTIONS.glob("*.tex")
        )
        observed = set(re.findall(r"\\input\{((?:figures|tables)/[^}]+)\}", source))
        expected = {
            str(path.relative_to(PAPER).with_suffix(""))
            for directory in (FIGURES, TABLES)
            for path in directory.glob("*.tex")
        }
        self.assertEqual(observed, expected)

    def test_architecture_is_one_pre_run_choice_before_allocation(self) -> None:
        figure = (FIGURES / "system-overview.tex").read_text(encoding="utf-8")
        for phrase in (
            "Circuit",
            "Count once",
            "Fixed rule",
            "Allocate one state",
            "Execute",
            "Output",
            "Runtime: choice + selected-path setup + all gates + completion",
        ):
            self.assertIn(phrase, figure)
        self.assertIn(r"\label{fig:system-overview}", figure)
        self.assertNotIn("mid-circuit", figure)
        self.assertNotIn("conversion", figure)

    def test_accuracy_runtime_and_throughput_use_direct_units(self) -> None:
        accuracy = (FIGURES / "accuracy-results.tex").read_text(encoding="utf-8")
        self.assertIn("Maximum relative", accuracy)
        self.assertIn("Pass rate", accuracy)
        self.assertIn(r"\OrbitScaleAccuracyRunCount{}/%", accuracy)
        self.assertIn(r"\OrbitScaleIndependentAccuracyRunCount{}/%", accuracy)
        self.assertIn(r"\OrbitScaleNonzeroBlockMatchCount{}/%", accuracy)
        self.assertIn(r"\OrbitScaleCircuitComparisonCount{}", accuracy)
        self.assertIn(r"\label{fig:accuracy-results}", accuracy)

        runtime = (FIGURES / "runtime-results.tex").read_text(encoding="utf-8")
        self.assertIn("group size=4 by 1", runtime)
        self.assertIn("Runtime (ms)", runtime)
        self.assertIn("5th--95th percentiles", runtime)
        self.assertIn("Automatic", runtime)
        self.assertIn("cuStateVec", runtime)
        self.assertNotIn("xmode=log", runtime)
        self.assertNotIn("ymode=log", runtime)

        throughput = (FIGURES / "throughput-results.tex").read_text(
            encoding="utf-8"
        )
        self.assertIn("Throughput (thousand gates/s)", throughput)
        self.assertIn("5th--95th", throughput)
        self.assertIn("Automatic", throughput)
        self.assertIn("cuStateVec", throughput)
        self.assertNotIn("xmode=log", throughput)
        self.assertNotIn("ymode=log", throughput)

    def test_choice_figure_separates_title_and_legend(self) -> None:
        figure = (FIGURES / "choice-cost.tex").read_text(encoding="utf-8")
        self.assertIn("title={(a) Runtime overhead}", figure)
        self.assertIn("title={(b) Choice time}", figure)
        self.assertIn("at={(0.02,0.98)}", figure)
        self.assertIn("anchor=north west", figure)
        self.assertIn("1.05 limit", figure)
        self.assertIn("1.10 limit", figure)
        self.assertIn(r"\label{fig:choice-cost}", figure)

    def test_each_metric_places_evidence_between_question_and_answer(self) -> None:
        evaluation = active_section("05-evaluation.tex", r"\section{Evaluation}")
        self.assertNotIn(r"\FloatBarrier", evaluation)
        evidence = {
            "Accuracy": r"\input{figures/accuracy-results}",
            "Runtime": r"\input{figures/runtime-results}",
            "Throughput": r"\input{figures/throughput-results}",
            "Cost and stability of the choice": r"\input{figures/choice-cost}",
        }
        subsection_names = "|".join(re.escape(name) for name in evidence)
        matches = list(
            re.finditer(
                rf"\\subsection\{{({subsection_names})\}}(.*?)(?="
                rf"\\subsection\{{(?:{subsection_names})\}}|\Z)",
                evaluation,
                flags=re.DOTALL,
            )
        )
        self.assertEqual([match.group(1) for match in matches], list(evidence))
        for match in matches:
            metric = match.group(1)
            body = match.group(2)
            question = body.find(r"\noindent\textbf{Question.}")
            visual = body.find(evidence[metric])
            answer = body.find(r"\noindent\textbf{Answer.}")
            self.assertGreaterEqual(question, 0)
            self.assertGreater(visual, question)
            self.assertGreater(answer, visual)

    def test_reader_facing_prose_uses_small_vocabulary(self) -> None:
        active = reader_facing_paper()
        for banned in (
            "certificate",
            "oracle",
            "regret",
            "promotion",
            "HOLD",
            "conversion",
            "online switch",
            "Hybrid",
            "Adverse",
            "wire layout",
            "finalization",
            "support trace",
            "wrapper",
            "fixed-path",
            "nearest-rank",
            "MAXN",
            "permutation/phase",
        ):
            pattern = rf"(?<![A-Za-z]){re.escape(banned)}(?![A-Za-z])"
            self.assertIsNone(re.search(pattern, active), banned)
        for required in (
            "Accuracy",
            "Runtime",
            "Throughput",
            "nonzero block",
            "sparse path",
            "cuStateVec",
            "automatic choice",
        ):
            self.assertIn(required, active)


if __name__ == "__main__":
    unittest.main()
