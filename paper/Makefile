SHELL := /bin/sh

PYTHON := python3
JQ := jq
LATEX := pdflatex
BIBTEX := bibtex
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error -file-line-error
RUNTIME_PLOT_MAX := 30
THROUGHPUT_PLOT_MAX := 140

TEX_SOURCES := $(wildcard *.tex sections/*.tex figures/*.tex tables/*.tex)
AUTO_POLICY_SUMMARY := ../data/processed/jetson/auto_policy_confirmation_20260729_final_v7_r2.json
AUTO_PAPER_METRICS := ../data/processed/jetson/auto_policy_paper_metrics_20260729_final_v7_r2.json
AUTO_POLICY_TEX := generated/auto-policy-confirmation.tex
AUTO_PAPER_METRICS_TEX := generated/auto-policy-paper-metrics.tex
FINAL_V7_FIGURE_DATA_TEX := generated/final-v7-figure-data.tex
AUX_FILES := main.aux main.bbl main.blg main.log main.out main.toc \
             main.fdb_latexmk main.fls main.synctex.gz

.PHONY: all check check-rebuild clean distclean

all: main.pdf

$(AUTO_PAPER_METRICS): $(AUTO_POLICY_SUMMARY) ../scripts/summarize_auto_policy_paper_metrics.py
	$(PYTHON) ../scripts/summarize_auto_policy_paper_metrics.py \
	  --summary $(AUTO_POLICY_SUMMARY) --output $@

$(AUTO_POLICY_TEX): $(AUTO_POLICY_SUMMARY) ../scripts/generate_auto_policy_confirmation_tex.py
	$(PYTHON) ../scripts/generate_auto_policy_confirmation_tex.py \
	  --summary $(AUTO_POLICY_SUMMARY) --output $@

$(AUTO_PAPER_METRICS_TEX): $(AUTO_PAPER_METRICS) ../scripts/generate_auto_policy_paper_metrics_tex.py
	$(PYTHON) ../scripts/generate_auto_policy_paper_metrics_tex.py \
	  --metrics $(AUTO_PAPER_METRICS) --output $@

$(FINAL_V7_FIGURE_DATA_TEX): $(AUTO_POLICY_SUMMARY) ../scripts/generate_final_v7_figure_data.py
	$(PYTHON) ../scripts/generate_final_v7_figure_data.py \
	  --summary $(AUTO_POLICY_SUMMARY) --output $@

main.pdf: $(TEX_SOURCES) $(AUTO_POLICY_TEX) $(AUTO_PAPER_METRICS_TEX) $(FINAL_V7_FIGURE_DATA_TEX) references.bib usenix-2020-09.sty
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(BIBTEX) main
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex

check-rebuild:
	@$(MAKE) --no-print-directory -B main.pdf

check: check-rebuild
	@$(PYTHON) ../tests/unit/test_auto_policy_confirmation_summary.py
	@$(PYTHON) ../tests/unit/test_auto_policy_confirmation_tex_generator.py
	@$(PYTHON) ../tests/unit/test_auto_policy_paper_metrics_summary.py
	@$(PYTHON) ../tests/unit/test_auto_policy_paper_metrics_tex_generator.py
	@$(PYTHON) ../tests/unit/test_final_v7_figure_data_generator.py
	@$(PYTHON) ../tests/unit/test_evaluation_figure_coverage.py
	@grep -Fq '\newcommand{\AutoPaperClaimEligible}{1}' $(AUTO_PAPER_METRICS_TEX)
	@$(JQ) -e '.source_artifacts_verified == true and .source_qualification == "claim_eligible" and all(.families[]; if (.family == "reversible" or .family == "hybrid") then .absolute_runtime_ns.certificate.median <= .absolute_runtime_ns.dense.median else .absolute_runtime_ns.dense.median <= .absolute_runtime_ns.certificate.median end)' $(AUTO_POLICY_SUMMARY) >/dev/null
	@grep -Fq 'ymax=$(RUNTIME_PLOT_MAX)' figures/runtime-results.tex
	@grep -Fq 'xmax=$(THROUGHPUT_PLOT_MAX)' figures/throughput-results.tex
	@$(JQ) -e 'all(.families[]; .automatic.runtime_ms.p95 <= $(RUNTIME_PLOT_MAX) and .cuStateVec.runtime_ms.p95 <= $(RUNTIME_PLOT_MAX) and .automatic.throughput_million_gates_per_second.p95 * 1000 <= $(THROUGHPUT_PLOT_MAX) and .cuStateVec.throughput_million_gates_per_second.p95 * 1000 <= $(THROUGHPUT_PLOT_MAX))' $(AUTO_PAPER_METRICS) >/dev/null
	@! grep -Eq 'Citation .* undefined|Reference .* undefined|There were undefined references|There were multiply-defined labels' main.log
	@! grep -Eq 'Overfull \(hbox|vbox)' main.log
	@pdftotext main.pdf - | grep -Fq 'OrbitScale: Choosing a Sparse or Full-State GPU Path for Quantum Simulation'
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  test -n "$$body_pages" && test "$$body_pages" -eq 12
	@reference_page=$$(sed -n 's/.*newlabel{paper-references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  test -n "$$reference_page" && test "$$reference_page" -eq 13
	@test "$$(pdftotext -f 1 -l 12 main.pdf - | grep -o 'Figure [0-9][0-9]*' | sort -u | wc -l)" -eq 10
	@test "$$(pdftotext -f 1 -l 12 main.pdf - | grep -o 'Table [0-9][0-9]*' | sort -u | wc -l)" -eq 1
	@pdfinfo main.pdf | grep -Eq '^Page size:[[:space:]]+612 x 792 pts \(letter\)'
	@test -z "$$(pdffonts main.pdf | tail -n +3 | grep -Ev ' yes ')"
	@! grep -Eq '\\(tiny|scriptsize)' \
	  figures/teaser.tex figures/motivation-runtime.tex \
	  figures/system-overview.tex figures/selection-rule.tex \
	  figures/sparse-path.tex figures/timing-boundary.tex \
	  figures/accuracy-results.tex figures/runtime-results.tex \
	  figures/throughput-results.tex figures/choice-cost.tex
	@for source in sections/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" main.tex || exit 1; \
	done
	@for source in figures/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" main.tex sections/*.tex || exit 1; \
	done
	@for source in tables/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" main.tex sections/*.tex || exit 1; \
	done
	@active_start=$$(grep -n '^\\section{Evaluation}' sections/05-evaluation.tex | tail -1 | cut -d: -f1); \
	  test -n "$$active_start" && \
	  ! tail -n +$$active_start sections/05-evaluation.tex | grep -Fq '\FloatBarrier'
	@grep -Fq '\FloatBarrier' main.tex
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  reference_page=$$(sed -n 's/.*newlabel{paper-references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  total_pages=$$(pdfinfo main.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "paper check passed: $$body_pages body pages, references start on $$reference_page, $$total_pages total pages"

clean:
	rm -f $(AUX_FILES)

distclean: clean
	rm -f main.pdf
