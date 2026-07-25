# sparseQ USENIX paper

이 디렉터리는 DeepVis 논문의 유용한 패턴인 section별 TeX와 분리된 figure
source를 따르되, 그 저장소의 backup, 미사용 asset, 절대경로 plot script와 LaTeX
생성물 혼재는 반복하지 않는다. 형식은 DeepVis의 IEEEtran이 아니라 공식 USENIX
style을 유지한다.

```text
paper/
├── main.tex                    # 문서 순서와 bibliography만 정의
├── preamble.tex                # package, TikZ/PGFPlots 설정, 공통 macro
├── artifact-values.tex         # frozen microbenchmark 값의 주입 지점
├── generated/
│   ├── screening.tex           # checked macro-screening artifact에서 생성
│   └── confirmation.tex        # qualified crossed confirmation에서 생성
├── sections/
│   ├── 00-abstract.tex
│   ├── 01-introduction.tex
│   ├── 02-background.tex
│   ├── 03-design.tex
│   ├── 04-implementation.tex
│   ├── 05-evaluation.tex
│   ├── 06-discussion-limitations.tex
│   ├── 07-related-work.tex
│   └── 08-conclusion.tex
├── figures/
│   ├── strategy-overview.tex   # Previous Papers식 4-panel 연구 구조
│   ├── architecture.tex        # exact lane 확대 TikZ 논리 구조도
│   ├── orbit-safety.tex        # complete-orbit pruning 불변식
│   ├── crossover.tex           # legacy micro artifact PGFPlots
│   └── confirmation.tex        # current locked crossed-CI 결과
├── literature-ledger.md        # bounded primary-source novelty audit
├── references.bib
├── usenix-2020-09.sty
├── Makefile
└── main.pdf
```

Introduction은 teaser graph 다음에 AI/quantum sparse capability table,
semantic gap, 정확도 contract, contribution 순서로 전개한다. Design의
`strategy-overview.tex` 네 panel은 Accuracy Contract, Gate-Semantic Planner,
Execution Portfolio, Density/Accuracy Controller subsection과 1:1로 대응한다.
Exact와 F99.99/F99/F95/F90은 하나의 Pareto 연구축이지만 결과 schema와
삭제 권한은 분리하며, 측정 전 fidelity tier를 성능 결과로 서술하지 않는다.

현재 measured result는 두 종류로 분리한다. `artifact-values.tex`는 frozen Jetson
microbenchmark run `20260722T231337Z`의 값만 제공한다. RQ3 macro-screening 값은
`generated/screening.tex`로 제공하며, Makefile이
`scripts/generate_paper_screening_tex.py`를 실행해 processed summary, raw manifest,
record SHA-256 및 family coverage를 함께 검증한 뒤에만 재생성한다. 따라서
`generated/screening.tex`는 직접 수정하지 않는다. 이 screening은 clock-unlocked
mechanism diagnostic이며 headline claim이 아니다. cuStateVec, NVMe, MPI, Perlmutter
수치는 아직 결과로 쓰지 않는다.
`generated/confirmation.tex`도 Makefile이 locked current-source q18
confirmation의 processed summary, raw manifest hash, raw `records.json`
SHA-256, 200-record coverage, 네 workload family의 5 circuit instance ×
5 thermal epoch crossing과 crossed-bootstrap CI를 검증한 뒤 생성한다. 이
artifact는 측정 계약상 `claim_eligible`이지만 hybrid median이 사전 1.5×
system gate에 미달하고 나머지 family가 모두 손실이므로 broad success로
서술하지 않는다. 두 generated 파일 모두 직접 수정하지 않는다.
별도로 `scripts/summarize_gate_algebra.py`는 sealed gate-algebra raw run의
`seal.sha256`, campaign의 records/correctness hash, post-timing dense replay와
deferred-work boundary를 재검증한 뒤 processed JSON을 만든다. 이 단계는 mutation을
거부하고 qualification을 그대로 전파한다. 현재 q12 smoke summary는
`exploratory_only`이므로 paper macro/figure 입력이 아니며, future qualified q18 run의
raw-to-processed 경로를 검증하기 위한 artifact다.
직접 선행연구의 version, mechanism, artifact와 claim 충돌 판정은
`literature-ledger.md`에 cutoff와 검색 한계를 함께 기록한다.

근거 artifact:

- `../data/raw/jetson/correctness/correctness_20260722T231337Z.jsonl`
- `../data/raw/jetson/correctness/auto_cuda_20260722T231337Z.jsonl`
- `../data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl`
- `../data/raw/jetson/benchmarks/cpu_gate_20260722T231337Z.jsonl`
- `../data/processed/jetson/gate_summary_20260722T231337Z.json`
- `../data/processed/jetson/auto_q22_b12_t11_fp32_20260722T231337Z.json`
- `../data/processed/jetson/paper_a_screening_20260725T_v8_external_direct_commit.json`
- `../data/raw/jetson/paper-a-screening/20260725T-paper-a-v8-external-direct-commit/manifest.json`
- `../data/processed/jetson/paper_a_confirmation_20260726T_locked_current_source_v1.json`
- `../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/manifest.json`
- `../data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1/records.json`
- `../data/raw/jetson/gate-algebra/20260725T-fixed-prestate-v1/SEALED.json`
- `../data/processed/jetson/gate_algebra_20260725T_fixed_prestate_v1.json`
- `../data/raw/jetson/gate-algebra/20260725T-warp-classifier-v1/SEALED.json`
- `../data/processed/jetson/gate_algebra_20260725T_warp_classifier_v1.json`

빌드와 citation/reference/layout, US-Letter/embedded-font, 최소 figure font와
미참조 section/figure 감사를 함께 실행한다.

```bash
make -C paper check
```

`make clean`은 LaTeX auxiliary 파일만 제거하고 `main.pdf`는 남긴다.
`make distclean`은 PDF도 제거한다. section과 figure source는 Makefile 의존성으로
자동 추적된다.

USENIX style 원본:
<https://www.usenix.org/sites/default/files/usenix-2020-09.sty>
