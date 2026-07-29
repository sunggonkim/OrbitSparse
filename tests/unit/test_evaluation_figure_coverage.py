#!/usr/bin/env python3
"""Enforce the single-paper visual, evidence, and vocabulary contract."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PAPER = REPOSITORY_ROOT / "paper"
SECTIONS = PAPER / "sections"
FIGURES = PAPER / "figures"
TABLES = PAPER / "tables"

SECTION_FILES = (
    "00-abstract.tex",
    "01-introduction.tex",
    "02-background.tex",
    "03-design.tex",
    "04-implementation.tex",
    "05-evaluation.tex",
    "06-discussion-limitations.tex",
    "07-related-work.tex",
    "08-conclusion.tex",
)

ACTIVE_INPUTS = (
    r"\input{figures/correctness-counterexample}",
    r"\input{figures/authority-overview}",
    r"\input{figures/orbit-publication}",
    r"\input{figures/gpu-layout-frame}",
    r"\input{tables/evaluation-scope}",
    r"\input{figures/accuracy-summary}",
    r"\input{figures/exact-crossover}",
    r"\input{figures/workload-support}",
    r"\input{figures/mechanism-ablation}",
    r"\input{tables/prior-work-positioning}",
)

ACTIVE_FIGURES = (
    "correctness-counterexample.tex",
    "authority-overview.tex",
    "orbit-publication.tex",
    "gpu-layout-frame.tex",
    "accuracy-summary.tex",
    "exact-crossover.tex",
    "workload-support.tex",
    "mechanism-ablation.tex",
)

ACTIVE_TABLES = (
    "evaluation-scope.tex",
    "prior-work-positioning.tex",
)


def reader_facing_paper() -> str:
    return "\n".join(
        (SECTIONS / name).read_text(encoding="utf-8") for name in SECTION_FILES
    )


class EvaluationFigureCoverageTest(unittest.TestCase):
    def test_single_canonical_paper_has_eight_figures_and_two_tables(self) -> None:
        main = (PAPER / "main.tex").read_text(encoding="utf-8")
        normalized = re.sub(r"\s+", " ", main)
        self.assertIn(
            r"\title{OrbitSparse: Semantics-Aware Exact Block-Sparse Quantum "
            r"State-Vector Simulation on GPUs}",
            normalized,
        )

        rendered_inputs = re.findall(
            r"\\input\{(?:figures|tables)/[^}]+\}", reader_facing_paper()
        )
        self.assertEqual(rendered_inputs, list(ACTIVE_INPUTS))

        for name in ACTIVE_FIGURES:
            figure = (FIGURES / name).read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"\\begin\{figure\*?\}", figure)), 1)
            self.assertEqual(len(re.findall(r"\\label\{fig:[^}]+\}", figure)), 1)

        for name in ACTIVE_TABLES:
            table = (TABLES / name).read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"\\begin\{table\*?\}", table)), 1)
            self.assertEqual(len(re.findall(r"\\label\{tab:[^}]+\}", table)), 1)

    def test_authority_diagram_encodes_the_paper_thesis(self) -> None:
        figure = (FIGURES / "authority-overview.tex").read_text(encoding="utf-8")
        for phrase in (
            "Correctness authority",
            "Profitability only",
            "complete",
            "only semantic evidence may omit a block",
            "a wrong choice changes time, never state",
        ):
            self.assertIn(phrase, figure)

    def test_plots_use_direct_accuracy_runtime_throughput_and_memory_units(self) -> None:
        accuracy = (FIGURES / "accuracy-summary.tex").read_text(encoding="utf-8")
        self.assertIn(r"Maximum relative \(L_2\) error", accuracy)
        self.assertIn(r"\CExactMaxRelativeLTwo", accuracy)
        self.assertIn(r"\ConfirmationMaxRelativeLTwo", accuracy)

        crossover = (FIGURES / "exact-crossover.tex").read_text(encoding="utf-8")
        self.assertIn("Speedup over cuStateVec", crossover)
        self.assertIn(r"Reduction vs. dense (\%)", crossover)
        self.assertIn(r"\CExactFullPeakReduction", crossover)

        circuits = (FIGURES / "workload-support.tex").read_text(encoding="utf-8")
        self.assertIn("Runtime (ms)", circuits)
        self.assertIn("Thousand gates/s", circuits)
        self.assertIn("Active blocks", circuits)
        self.assertIn(r"\ConfirmationAdverseSparseRuntimeMs", circuits)

        ablation = (FIGURES / "mechanism-ablation.tex").read_text(encoding="utf-8")
        self.assertIn("Exploratory", ablation)
        self.assertIn(r"\SupportAbOffMedianMs", ablation)
        self.assertIn(r"\DirectPublicationFullPairedMedian", ablation)

    def test_each_rq_places_evidence_before_its_answer(self) -> None:
        evaluation = (SECTIONS / "05-evaluation.tex").read_text(encoding="utf-8")
        evidence = {
            "RQ1: Is omission exact?": r"\input{figures/accuracy-summary}",
            "RQ2: When does sparse execution win?": r"\input{figures/exact-crossover}",
            "RQ3: What happens on complete circuits?": r"\input{figures/workload-support}",
            "RQ4: What creates overhead?": r"\input{figures/mechanism-ablation}",
        }
        names = "|".join(re.escape(name) for name in evidence)
        matches = list(
            re.finditer(
                rf"\\subsection\{{({names})\}}(.*?)(?=\\subsection\{{(?:{names})\}}|\Z)",
                evaluation,
                flags=re.DOTALL,
            )
        )
        self.assertEqual([match.group(1) for match in matches], list(evidence))
        for match in matches:
            body = match.group(2)
            visual = body.find(evidence[match.group(1)])
            answer = body.find(r"\noindent\textbf{Answer.}")
            self.assertGreaterEqual(visual, 0)
            self.assertGreater(answer, visual)

    def test_reader_facing_prose_uses_one_public_vocabulary(self) -> None:
        active = reader_facing_paper()
        for banned in (
            "C8",
            "C9",
            "CP4",
            "CP6",
            "CP10",
            "HOLD",
            "claim eligible",
            "checkpoint DAG",
            "promotion gate",
            "first GPU sparse",
            "first exact sparse",
        ):
            self.assertNotIn(banned, active)
        for required in (
            "complete gate-orbit",
            "correctness authority",
            "profitability",
            "accuracy",
            "runtime",
            "throughput",
            "cuStateVec",
        ):
            self.assertIn(required, active)


if __name__ == "__main__":
    unittest.main()
