SHELL := /bin/sh

LATEX := pdflatex
BIBTEX := bibtex
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error -file-line-error
TEX_SOURCES := $(wildcard *.tex sections/*.tex figures/*.tex tables/*.tex)
SCREENING_SUMMARY := ../data/processed/jetson/paper_a_screening_20260725T_v8_external_direct_commit.json
SCREENING_MANIFEST := ../data/raw/jetson/paper-a-screening/20260725T-paper-a-v8-external-direct-commit/manifest.json
SCREENING_TEX := generated/screening.tex
CONFIRMATION_SUMMARY := ../data/processed/jetson/paper_a_confirmation_20260726T_locked_current_source_v1.json
CONFIRMATION_MANIFEST := ../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/manifest.json
CONFIRMATION_RECORDS := ../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/records.json
CONFIRMATION_TEX := generated/confirmation.tex
FIDELITY_SUMMARY := ../data/processed/jetson/fidelity_frontier_20260726T_controller_mass256_v2_static_preflight_exploratory.json
FIDELITY_RAW_DIR := ../data/raw/jetson/fidelity-frontier/20260726T-controller-mass256-v2-static-preflight-exploratory
FIDELITY_RAW_FILES := $(shell find $(FIDELITY_RAW_DIR) -type f ! -name '*.tmp' -print)
FIDELITY_TEX := generated/fidelity-smoke.tex
FIDELITY_TABLE := generated/fidelity-summary-table.tex
FIDELITY_MATRIX_ARTIFACT := generated/fidelity-tier-matrix-artifact.tex
INTRO_TEASER_TEX := generated/crossover-current.tex
C8_EXACT_SUMMARY := ../data/processed/jetson/diagonal_support_ab_20260726_3ee7720_c8_v4_production.json
C8_EXACT_MANIFEST := ../data/raw/jetson/diagonal-support-ab/20260726-3ee7720-c8-v4-production/manifest.json
C8_EXACT_TEX := generated/c8-exact.tex
CONTROLLER_SUMMARY := ../data/processed/jetson/projection_controller_ab_20260726T_static_preflight_v2_exploratory.json
CONTROLLER_TEX := generated/projection-controller.tex
DIRECT_SUMMARY := ../data/processed/jetson/direct_publication_ab_20260726T_same_binary_v1_exploratory.json
DIRECT_RAW_DIR := ../data/raw/jetson/direct-publication-ab/20260726T-same-binary-v1-exploratory
DIRECT_RAW_FILES := $(shell find $(DIRECT_RAW_DIR) -type f -print)
DIRECT_CONFIG := ../configs/experiments/jetson-direct-publication-ab.json
DIRECT_PROFILE_SUMMARY := ../data/processed/jetson/direct_publication_profile_pair_20260726T_v1_exploratory.json
DIRECT_PROFILE_OFF_MANIFEST := ../data/raw/jetson/profiles/20260726T-direct-publication-off-v1/manifest.json
DIRECT_PROFILE_ON_MANIFEST := ../data/raw/jetson/profiles/20260726T-direct-publication-on-v1/manifest.json
DIRECT_TEX := generated/direct-publication.tex
SUPPORT_AB_SUMMARY := ../data/processed/jetson/support_only_ab_20260726T_same_binary_v2_paired.json
SUPPORT_AB_RAW_DIR := ../data/raw/jetson/support-only-ab/20260726T-same-binary-v2-paired
SUPPORT_AB_RAW_FILES := $(shell find $(SUPPORT_AB_RAW_DIR) -type f ! -name '*.tmp' -print)
SUPPORT_AB_TEX := generated/support-only-ab.tex
C5_REORDERING_DIRECTORY := ../data/raw/jetson/c5-reordering/20260726T-exploratory-smoke-v1
C5_REORDERING_SUMMARY := $(C5_REORDERING_DIRECTORY)/summary.json
C5_REORDERING_MANIFEST := $(C5_REORDERING_DIRECTORY)/manifest.json
C5_REORDERING_TEX := generated/c5-reordering.tex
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

$(FIDELITY_TEX) $(FIDELITY_TABLE) $(FIDELITY_MATRIX_ARTIFACT) &: $(FIDELITY_SUMMARY) $(FIDELITY_RAW_DIR) $(FIDELITY_RAW_DIR)/thermal $(FIDELITY_RAW_FILES) ../scripts/generate_fidelity_frontier_tex.py ../scripts/summarize_fidelity_frontier.py
	python3 ../scripts/generate_fidelity_frontier_tex.py --summary $(FIDELITY_SUMMARY) --raw-dir $(FIDELITY_RAW_DIR) --output $(FIDELITY_TEX) --table-output $(FIDELITY_TABLE) --artifact-output $(FIDELITY_MATRIX_ARTIFACT)

$(INTRO_TEASER_TEX): $(FIDELITY_SUMMARY) $(FIDELITY_RAW_DIR) $(FIDELITY_RAW_DIR)/thermal $(FIDELITY_RAW_FILES) ../scripts/generate_intro_teaser_tex.py ../scripts/generate_fidelity_frontier_tex.py ../scripts/summarize_fidelity_frontier.py
	python3 ../scripts/generate_intro_teaser_tex.py --summary $(FIDELITY_SUMMARY) --raw-dir $(FIDELITY_RAW_DIR) --output $@

$(C8_EXACT_TEX): $(C8_EXACT_SUMMARY) $(C8_EXACT_MANIFEST) ../scripts/generate_c8_exact_tex.py
	python3 ../scripts/generate_c8_exact_tex.py --summary $(C8_EXACT_SUMMARY) --manifest $(C8_EXACT_MANIFEST) --output $@

$(CONTROLLER_TEX): $(CONTROLLER_SUMMARY) ../scripts/generate_projection_controller_tex.py
	python3 ../scripts/generate_projection_controller_tex.py --summary $(CONTROLLER_SUMMARY) --output $@

$(DIRECT_TEX): $(DIRECT_SUMMARY) $(DIRECT_RAW_DIR) $(DIRECT_RAW_FILES) $(DIRECT_CONFIG) $(DIRECT_PROFILE_SUMMARY) $(DIRECT_PROFILE_OFF_MANIFEST) $(DIRECT_PROFILE_ON_MANIFEST) ../scripts/generate_direct_publication_tex.py ../scripts/run_direct_publication_ab.py ../scripts/summarize_direct_publication_profile_pair.py
	python3 ../scripts/generate_direct_publication_tex.py --summary $(DIRECT_SUMMARY) --raw-dir $(DIRECT_RAW_DIR) --config $(DIRECT_CONFIG) --profile-summary $(DIRECT_PROFILE_SUMMARY) --profile-off-manifest $(DIRECT_PROFILE_OFF_MANIFEST) --profile-on-manifest $(DIRECT_PROFILE_ON_MANIFEST) --output $@

$(SUPPORT_AB_TEX): $(SUPPORT_AB_SUMMARY) $(SUPPORT_AB_RAW_DIR) $(SUPPORT_AB_RAW_FILES) ../scripts/generate_support_only_ab_tex.py ../scripts/run_support_only_ab.py
	python3 ../scripts/generate_support_only_ab_tex.py --summary $(SUPPORT_AB_SUMMARY) --raw-dir $(SUPPORT_AB_RAW_DIR) --output $@

$(C5_REORDERING_TEX): $(C5_REORDERING_SUMMARY) $(C5_REORDERING_MANIFEST) ../scripts/generate_c5_reordering_tex.py
	python3 ../scripts/generate_c5_reordering_tex.py --summary $(C5_REORDERING_SUMMARY) --manifest $(C5_REORDERING_MANIFEST) --output $@

$(ARTIFACT_TEX): $(ARTIFACT_SUMMARY) $(ARTIFACT_CALIBRATION) $(ARTIFACT_CPU_RAW) $(ARTIFACT_CUDA_RAW) $(ARTIFACT_CORRECTNESS) $(ARTIFACT_AUTO_CORRECTNESS) ../scripts/generate_paper_artifact_values_tex.py
	python3 ../scripts/generate_paper_artifact_values_tex.py --summary $(ARTIFACT_SUMMARY) --calibration $(ARTIFACT_CALIBRATION) --cpu-raw $(ARTIFACT_CPU_RAW) --cuda-raw $(ARTIFACT_CUDA_RAW) --correctness $(ARTIFACT_CORRECTNESS) --auto-correctness $(ARTIFACT_AUTO_CORRECTNESS) --output $@

main.pdf: $(TEX_SOURCES) $(SCREENING_TEX) $(CONFIRMATION_TEX) $(FIDELITY_TEX) $(FIDELITY_TABLE) $(FIDELITY_MATRIX_ARTIFACT) $(INTRO_TEASER_TEX) $(C8_EXACT_TEX) $(CONTROLLER_TEX) $(DIRECT_TEX) $(SUPPORT_AB_TEX) $(C5_REORDERING_TEX) $(ARTIFACT_TEX) references.bib usenix-2020-09.sty
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(BIBTEX) main
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex
	$(LATEX) $(LATEX_FLAGS) main.tex

check:
	@$(MAKE) --no-print-directory -B main.pdf
	@python3 ../tests/unit/test_intro_teaser_generator.py
	@python3 ../tests/unit/test_c8_exact_tex_generator.py
	@python3 ../tests/unit/test_projection_controller_tex_generator.py
	@python3 ../tests/unit/test_direct_publication_tex_generator.py
	@python3 ../tests/unit/test_c5_reordering_tex_generator.py
	@python3 ../tests/unit/test_evaluation_figure_coverage.py
	@! grep -Eq 'Citation .* undefined|Reference .* undefined|There were undefined references|There were multiply-defined labels' main.log
	@! grep -Eq 'Overfull \\(hbox|vbox)' main.log
	@pdftotext main.pdf - | grep -Fq 'Exact and Accuracy-Budgeted Sparse'
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  test -n "$$body_pages" && test "$$body_pages" -le 12
	@pdfinfo main.pdf | grep -Eq '^Page size:[[:space:]]+612 x 792 pts \(letter\)'
	@test -z "$$(pdffonts main.pdf | tail -n +3 | grep -Ev ' yes ')"
	@! grep -R -Eq '\\(tiny|scriptsize)' figures tables generated
	@for source in sections/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" main.tex || exit 1; \
	done
	@for source in figures/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" sections/*.tex || exit 1; \
	done
	@for source in tables/*.tex; do \
	  stem=$${source%.tex}; grep -Fq "\\input{$$stem}" sections/*.tex || exit 1; \
	done
	@awk 'NF { last = $$0 } END { exit(last != "\\FloatBarrier") }' sections/05-evaluation.tex
	@test "$$(grep -nF '\input{figures/crossover}' sections/01-introduction.tex | cut -d: -f1)" \
	  -lt "$$(grep -nF '\input{tables/intro-comparison}' sections/01-introduction.tex | cut -d: -f1)"
	@body_pages=$$(sed -n 's/.*newlabel{paper-body-end}{{[^}]*}{\([0-9][0-9]*\)}.*/\1/p' main.aux | tail -1); \
	  total_pages=$$(pdfinfo main.pdf | awk '/^Pages:/ {print $$2}'); \
	  echo "paper check passed: $$body_pages body pages, $$total_pages total pages with references"
	@$(MAKE) --no-print-directory clean >/dev/null

clean:
	rm -f $(AUX_FILES)

distclean: clean
	rm -f main.pdf
