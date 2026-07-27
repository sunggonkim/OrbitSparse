#!/usr/bin/env python3
"""Enforce the paper's question-to-evidence grammar for every Evaluation RQ."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
EVALUATION = REPOSITORY_ROOT / "paper/sections/05-evaluation.tex"
FIGURES = REPOSITORY_ROOT / "paper/figures"
EXPECTED_FIGURES = {
    "1": "rq1-correctness",
    "2": "rq2-crossover",
    "3": "confirmation",
    "4": "rq4-transfer",
    "5": "rq5-controller",
}


class EvaluationFigureCoverageTest(unittest.TestCase):
    def test_every_rq_places_data_figure_between_question_and_answer(self) -> None:
        text = EVALUATION.read_text(encoding="utf-8")
        matches = list(
            re.finditer(
                r"\\subsection\{RQ([1-5]):[^}]+\}(.*?)(?="
                r"\\subsection\{RQ[1-5]:|\\FloatBarrier)",
                text,
                flags=re.DOTALL,
            )
        )
        self.assertEqual(
            [match.group(1) for match in matches],
            list(EXPECTED_FIGURES),
            "Evaluation must contain RQ1--RQ5 exactly once and in order",
        )

        for match in matches:
            rq = match.group(1)
            body = match.group(2)
            figure = EXPECTED_FIGURES[rq]
            question = body.find(r"\noindent\textbf{Question.}")
            figure_input = body.find(rf"\input{{figures/{figure}}}")
            answer = body.find(r"\noindent\textbf{Answer.}")
            self.assertGreaterEqual(question, 0, f"RQ{rq} has no Question")
            self.assertGreater(
                figure_input,
                question,
                f"RQ{rq} must place its figure after the Question",
            )
            self.assertGreater(
                answer,
                figure_input,
                f"RQ{rq} must answer after presenting its figure",
            )
            figure_text = (FIGURES / f"{figure}.tex").read_text(
                encoding="utf-8"
            )
            self.assertIn(r"\begin{figure}", figure_text)
            self.assertIn(r"\caption{", figure_text)
            self.assertIn(r"\label{", figure_text)


if __name__ == "__main__":
    unittest.main()
