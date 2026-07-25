SHELL := /bin/sh

LATEX := pdflatex
BIBTEX := bibtex
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error -file-line-error
TEX_SOURCES := $(wildcard *.tex sections/*.tex figures/*.tex)
SCREENING_SUMMARY := ../data/processed/jetson/paper_a_screening_20260725T_v8_external_direct_commit.json
SCREENING_MANIFEST := ../data/raw/jetson/paper-a-screening/20260725T-paper-a-v8-external-direct-commit/manifest.json
SCREENING_TEX := generated/screening.tex
CONFIRMATION_SUMMARY := ../data/processed/jetson/paper_a_confirmation_20260726T_locked_current_source_v1.json
CONFIRMATION_MANIFEST := ../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/manifest.json
CONFIRMATION_RECORDS := ../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/records.json
CONFIRMATION_TEX := generated/confirmation.tex
ARTIFACT_SUMMARY := ../data/processed/jetson/gate_summary_20260722T231337Z.json
ARTIFACT_CALIBRATION := ../data/processed/jetson/auto_q22_b12_t11_fp32_20260722T231337Z.json
ARTIFACT_CPU_RAW := ../data/raw/jetson/benchmarks/cpu_gate_20260722T231337Z.jsonl
ARTIFACT_CUDA_RAW := ../data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl
ARTIFACT_CORRECTNESS := ../data/raw/jetson/correctness/correctness_20260722T231337Z.jsonl
ARTIFACT_AUTO_CORRECTNESS := ../data/raw/jetson/correctness/auto_cuda_20260722T231337Z.jsonl
ARTIFACT_TEX := artifact-values.tex
AUX_FILES := main.aux main.bbl main.blg main.log main.out main.toc \
             main.fdb_latexmk main.fls main.synctex.gz

.PHONY: all check clean distclean

all: main.pdf

$(SCREENING_TEX): $(SCREENING_SUMMARY) $(SCREENING_MANIFEST) ../scripts/generate_paper_screening_tex.py
	python3 ../scripts/generate_paper_screening_tex.py --summary $(SCREENING_SUMMARY) --manifest $(SCREENING_MANIFEST) --output $@

$(CONFIRMATION_TEX): $(CONFIRMATION_SUMMARY) $(CONFIRMATION_MANIFEST) $(CONFIRMATION_RECORDS) ../scripts/generate_paper_confirmation_tex.py
	python3 ../scripts/generate_paper_confirmation_tex.py --records $(CONFIRMATION_RECORDS) --summary $(CONFIRMATION_SUMMARY) --manifest $(CONFIRMATION_MANIFEST) --output $@

$(ARTIFACT_TEX): $(ARTIFACT_SUMMARY) $(ARTIFACT_CALIBRATION) $(ARTIFACT_CPU_RAW) $(ARTIFACT_CUDA_RAW) $(ARTIFACT_CORRECTNESS) $(ARTIFACT_AUTO_CORRECTNESS) ../scripts/generate_paper_artifact_values_tex.py
	python3 ../scripts/generate_paper_artifact_values_tex.py --summary $(ARTIFACT_SUMMARY) --calibration $(ARTIFACT_CALIBRATION) --cpu-raw $(ARTIFACT_CPU_RAW) --cuda-raw $(ARTIFACT_CUDA_RAW) --correctness $(ARTIFACT_CORRECTNESS) --auto-correctness $(ARTIFACT_AUTO_CORRECTNESS) --output $@

main.pdf: $(TEX_SOURCES) $(SCREENING_TEX) $(CONFIRMATION_TEX) $(ARTIFACT_TEX) references.bib usenix-2020-09.sty
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(BIBTEX) main
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex

check:
	@$(MAKE) --no-print-directory -B main.pdf
	@! grep -Eq 'Citation .* undefined|Reference .* undefined|There were undefined references|There were multiply-defined labels' main.log
	@! grep -Fq 'Overfull \hbox' main.log
	@pdftotext main.pdf - | grep -Fq 'Exact and Accuracy-Budgeted Sparse'
	@pages=$$(pdfinfo main.pdf | awk '/^Pages:/ {print $$2}'); \
	  test -n "$$pages" && test "$$pages" -le 12
	@pdfinfo main.pdf | grep -Eq '^Page size:[[:space:]]+612 x 792 pts \(letter\)'
	@test -z "$$(pdffonts main.pdf | tail -n +3 | grep -Ev ' yes ')"
	@! grep -R -Eq '\\(tiny|scriptsize)' figures
	@for source in sections/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" main.tex || exit 1; \
	done
	@for source in figures/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" sections/*.tex || exit 1; \
	done
	@echo "paper check passed: $$(pdfinfo main.pdf | awk '/^Pages:/ {print $$2}') pages"
	@$(MAKE) --no-print-directory clean >/dev/null

clean:
	rm -f $(AUX_FILES)

distclean: clean
	rm -f main.pdf
