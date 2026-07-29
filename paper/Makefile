SHELL := /bin/sh

PYTHON := python3
LATEX := pdflatex
BIBTEX := bibtex
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error -file-line-error

TEX_SOURCES := $(wildcard *.tex sections/*.tex figures/*.tex tables/*.tex)
EVIDENCE_TEX := generated/confirmation.tex generated/c8-exact.tex \
                generated/direct-publication.tex generated/support-only-ab.tex
AUX_FILES := main.aux main.bbl main.blg main.log main.out main.toc \
             main.fdb_latexmk main.fls main.synctex.gz

.PHONY: all check check-rebuild clean distclean

all: main.pdf

main.pdf: $(TEX_SOURCES) $(EVIDENCE_TEX) references.bib usenix-2020-09.sty
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(BIBTEX) main
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex

check-rebuild:
	@$(MAKE) --no-print-directory -B main.pdf

check: check-rebuild
	@$(PYTHON) ../tests/unit/test_c8_exact_tex_generator.py
	@$(PYTHON) ../tests/unit/test_direct_publication_tex_generator.py
	@$(PYTHON) ../tests/unit/test_support_only_ab.py
	@$(PYTHON) ../tests/unit/test_evaluation_figure_coverage.py
	@! grep -Eq 'Citation .* undefined|Reference .* undefined|There were undefined references|There were multiply-defined labels' main.log
	@! grep -Eq 'Overfull \(hbox|vbox\)' main.log
	@pdftotext main.pdf - | tr '\n' ' ' | grep -Fq 'OrbitSparse: Semantics-Aware Exact Block-Sparse Quantum State-Vector Simulation on GPUs'
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  test -n "$$body_pages" && test "$$body_pages" -eq 12
	@reference_page=$$(sed -n 's/.*newlabel{paper-references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  test -n "$$reference_page" && test "$$reference_page" -eq 13
	@test "$$(pdftotext -f 1 -l 12 main.pdf - | grep -o 'Figure [0-9][0-9]*' | sort -u | wc -l)" -eq 8
	@test "$$(pdftotext -f 1 -l 12 main.pdf - | grep -o 'Table [0-9][0-9]*' | sort -u | wc -l)" -eq 2
	@pdfinfo main.pdf | grep -Eq '^Page size:[[:space:]]+612 x 792 pts \(letter\)'
	@test -z "$$(pdffonts main.pdf | tail -n +3 | grep -Ev ' yes ')"
	@! grep -Eq '\\tiny' figures/correctness-counterexample.tex \
	  figures/authority-overview.tex figures/orbit-publication.tex \
	  figures/gpu-layout-frame.tex figures/accuracy-summary.tex \
	  figures/exact-crossover.tex figures/workload-support.tex \
	  figures/mechanism-ablation.tex
	@grep -Fq '\FloatBarrier' main.tex
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  reference_page=$$(sed -n 's/.*newlabel{paper-references-start}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  total_pages=$$(pdfinfo main.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "paper check passed: $$body_pages body pages, references start on $$reference_page, $$total_pages total pages"

clean:
	rm -f $(AUX_FILES)

distclean: clean
	rm -f main.pdf
