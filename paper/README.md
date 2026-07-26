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
│   ├── confirmation.tex        # qualified crossed confirmation에서 생성
│   ├── fidelity-smoke.tex      # sealed mass-epoch/ROI-v2 frontier에서 생성
│   ├── fidelity-summary-table.tex # 본문용 6-workload 핵심 요약
│   ├── fidelity-tier-matrix-artifact.tex # 전체 6×5 tier artifact
│   ├── crossover-current.tex   # current mass-epoch Introduction teaser 값
│   ├── c8-exact.tex            # hash-bound qualified C8 single-cell 값
│   ├── projection-controller.tex # same-binary 3-policy A/B에서 생성
│   ├── direct-publication.tex  # sealed direct A/B와 profile pair에서 생성
│   ├── support-only-ab.tex     # sealed same-binary A/B에서 생성
│   └── prior-work-capability-matrix.tex # 상세 문헌 matrix 보관본(본문 미입력)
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
│   ├── state-layout.tex        # planner-on packed state 확대도
│   ├── reordering.tex          # wire/schedule transform 확대도
│   ├── accuracy-controller.tex # receipt/controller 확대도
│   ├── orbit-safety.tex        # complete-orbit pruning 불변식
│   ├── crossover.tex           # measured mass-epoch density/fidelity teaser
│   └── confirmation.tex        # current locked crossed-CI 결과
├── tables/
│   ├── intro-comparison.tex    # 대표 AI/quantum system authority·fallback 표
│   └── density-strategy.tex    # density/gate별 실행 전략과 전환 조건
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
논문 표기는 provisional `OrbitSparse`를 사용하고 저장소 codename은 `sparseQ`를
유지한다. 공개 제출 전 논문·저장소·package·domain의 final exact-name audit를
다시 수행한다.

현재 measured result는 두 종류로 분리한다. `artifact-values.tex`는 frozen Jetson
microbenchmark run `20260722T231337Z`의 값만 제공한다. RQ3 macro-screening 값은
`generated/screening.tex`로 제공하며, Makefile이
`scripts/generate_paper_screening_tex.py`를 실행해 processed summary, raw manifest,
record SHA-256 및 family coverage를 함께 검증한 뒤에만 재생성한다. 따라서
`generated/screening.tex`는 직접 수정하지 않는다. 이 screening은 clock-unlocked
mechanism diagnostic이며 headline claim이 아니다.
`generated/confirmation.tex`도 Makefile이 locked current-source q18
confirmation의 processed summary, raw manifest hash, raw `records.json`
SHA-256, 200-record coverage, 네 workload family의 5 circuit instance ×
5 thermal epoch crossing과 crossed-bootstrap CI를 검증한 뒤 생성한다. 이
artifact는 측정 계약상 `claim_eligible`이지만 hybrid median이 사전 1.5×
system gate에 미달하고 나머지 family가 모두 손실이므로 broad success로
서술하지 않는다. 두 generated 파일 모두 직접 수정하지 않는다.

`generated/fidelity-smoke.tex`의 현재 탐색 정본은 Jetson q18 FP64,
block-bits 8의 `mass_epoch_scoped`/ROI-v2 run이다. dense cuStateVec을 동일
circuit digest/seed/block geometry/repetition/thermal block의 분모로 사용하며,
6 workload × 6 variant × 2 timed record 72개와 timer-external full-state
replay 36개를 포함한다. 단 하나의 seed/thermal block과 두 timed repeat,
unlocked clocks이고 trace-v1 receipt이므로 `exploratory_only`다. 여기서
ROI-v2는 controller version이지 trace-v2 accuracy contract가 아니다. 네
floor의 최소 achieved squared
fidelity는 0.999900/0.990035/0.950195/0.900391이고 false event/veto는 0이다.
Affine의 F99.99/F99/F95/F90 speedup은
3.7011/3.9975/3.9651/3.7054×지만 모두 \(F=1\), approximate deletion 0건이다.
따라서 accuracy relaxation의 인과 효과가 아니라 projection materialization을
사전 veto한 controller 효과로만 해석한다.

Production C9 evidence contract는 구현되었지만 결과는 아직 `OPEN`이다.
Timed trial은 verification과 state export를 모두 끈다. 별도 correctness
trial은 \(q\le24\)에서 모든 gate를 CPU dense와 differential replay하고,
최종 상태를 다시 독립 비교한다. Timer 밖에서 정규화한 computational-basis
Born distribution의 total-variation distance, 최대 single-qubit \(Z\)
expectation error, Hamming-weight expectation error를 계산한다. 이는 export한
전체 상태에서 계산한 exact distribution metric이며 empirical sampling
실험이 아니다. Sampling accuracy validation은 아직 구현되지 않았다.

현재 mass-epoch timed+replay budgeted records는 86,202개 structural-zero
decision을 독립 payload witness로 검증하고, witness 353,083,392 byte,
support scan 20,214회와 mass measurement 2,910회를 기록한다. V6의 fidelity
replay는 유효하지만 당시 false-zero counter는 독립 witness가 없으므로
structural claim에는 사용하지 않는다.

`generated/projection-controller.tex`는 같은 runner/build identity의
`legacy_fixed_retain`, `fixed_scoped`, `mass_epoch_scoped_v2` 세 campaign을
repeat-level로 교차 검증한다. 총 432 task가 PASS했고 budgeted pair key는
48개다. Mass-epoch는 8,292 opportunity 중 5,382개를 mass 측정 전에 veto하고,
2,910번 측정한 뒤 294 proposal을 평가해 48개 admit/246개 veto했다.
Fixed-scoped 대비 favorable runtime/peak/persistent geometric mean은
1.688798/1.569945/1.029304×, adverse는
1.070459/1.127949/1.000170×다. Random runtime 0.979995×와 heavy-tail
persistent memory 0.897434×의 음성 결과도 보존한다. Production thermal
qualification만 실패해 promotion은 `HOLD`다.

Canonical mass-v2 processed/raw aggregate SHA-256은 각각
`7fbc6328214df95c277414fa95791318a34d8f9fa3913ee4e5d251c5de684399`와
`591f8f42ac8a20eeea6c422eb6e982fddf8ceda7bb055b03128bccaea4c876e7`다.
Cross-campaign authority
`projection_controller_ab_20260726T_static_preflight_v2_exploratory.json`의
SHA-256은
`c1158684d342e05afe62a10d6cc6b8b03781d9d1e0256b137d00577f982f1f8c`다.
Introduction의 `generated/crossover-current.tex`는 이 mass-v2 artifact만
사용한다. Panel (a)는 exact final-block density/speed/memory를, panel (b)는
achieved fidelity와 speedup을 표시하며 4× affine point까지 축 안에서
렌더링한다.

External all-active direct publication은 동일 SHA-256 바이너리로 3개 warm-up과
20개 alternating on/off pair를 1/64, 1/16, 1/4, 1 block density에서 실행한
별도 exploratory mechanism A/B다. Paired off/on median은
1.160/1.045/1.023/0.970×, peak-allocation reduction은
1.677/1.668/1.644/1.499×이며 density별 median의 geometric mean은 1.047×다.
연결된 Nsight pair는 kernel time 19.03% 감소와 CUDA API time 5.46% 증가를
동시에 보여 전체 성능 인과로 일반화하지 않는다.
`generated/direct-publication.tex`는 processed summary
`882faa41d9ebdd4b4bf73125bc2d50ad7de467ead8e57834250cb4b74cd6913b`,
raw aggregate
`29e5c1b32b0367080978bbf7ef0dca3a1f474eb2304b4d24fa41915d18350587`,
profile summary
`56f1057baa4ba00155ed137d68f372042338fbd6972baf890aa8445404c9df27`,
그리고 두 profile manifest hash를 모두 고정한다. 생성기는 raw 48개 파일을
다시 검증·요약하고 profile pair도 두 manifest에서 재계산한다.

Support-only on/off 비교는 동일 바이너리에서 3회 warm-up 뒤 20개 alternating
pair를 실행한 별도 sealed exploratory mechanism micro다. 주변분포 median은
18,590,365/21,846,621 ns이고 ratio-of-medians는 1.175158×다. 짝별
off/on ratio median/P90은 1.178145×/1.333230×이고, 주변분포 P90은
20,653,138/24,709,371 ns(비율 1.196398×)다. On은 run당 mass/support
16/112회, off는 128/0회이며 둘 다 1,048개 결정을 witness하고 false event는
0이다. 단일 fixed-Hamming workload이므로 headline이나 일반적 speedup 근거가
아니다. Canonical raw aggregate SHA-256은
`95bed942f146237f2d4a7251aff8c6f225bfcf315ee40e715b3664fa1885f65f`이다.
본문 수치는 `generated/support-only-ab.tex`에서만 주입한다. 생성기는 raw
file set/size/hash와 config digest를 확인하고, 같은 circuit/build/hardware,
서로 다른 on/off policy digest, 독립 witness 및 mechanism counter를 다시
검증한다.

Diagonal support의 qualified 정본은 q22/FP32, block-bits 12, external RZ의
clean-source C8 V4 production artifact다. 다섯 crossed launch block,
10 warm-up/100 sample, timer-external replay, trusted telemetry와 source
cleanliness를 봉인한다. 모든 launch가
`--active-id-orbit-planner off`이므로 본문과 generated macro는 이 결과를
planner-off diagonal-path isolation로만 사용한다. Planner-on sparse-inverse
system이나 multi-gate calibration의 성능 증거가 아니다. 선행
`v3-auditable-exploratory`는 pipeline 역사로만 보존한다.

Makefile은 fidelity macro를 만들 때 raw run 디렉터리를 생성기에 전달한다.
생성기는 `raw-hash-manifest.json`에 열거된 모든 regular file의 byte 수와
SHA-256을 다시 계산하고, 임시 파일 정책 외의 미열거 파일을 거부하며,
summarizer와 동일한 canonical aggregate를 processed summary에 결박한다.
또한 complete/exploratory manifest, 1 seed × 1 thermal block × 2 repetition,
72/36 record cardinality와 workload/variant crossing을 확인하므로 raw mutation
후에는 TeX를 생성하지 않는다. 이 파일도 직접 수정하지 않는다.
같은 생성기가 본문용 `generated/fidelity-summary-table.tex`와 artifact용
`generated/fidelity-tier-matrix-artifact.tex`를 함께 만든다. 본문 표는
workload별 exact speed/peak/persistent/final density와 budgeted speed range만
보여 주고, exact/F99.99/F99/F95/F90 전체 6×5 fidelity/deletion/density
matrix는 artifact에 보존한다.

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
- `../data/raw/jetson/fidelity-frontier/20260726T-controller-mass256-v2-static-preflight-exploratory/`
- `../data/processed/jetson/fidelity_frontier_20260726T_controller_mass256_v2_static_preflight_exploratory.json`
- `../data/raw/jetson/fidelity-frontier/20260726T-controller-fixed-v2-static-preflight-binary-exploratory/`
- `../data/raw/jetson/fidelity-frontier/20260726T-controller-legacy-v2-static-preflight-binary-exploratory/`
- `../data/processed/jetson/projection_controller_ab_20260726T_static_preflight_v2_exploratory.json`
- `../data/raw/jetson/direct-publication-ab/20260726T-same-binary-v1-exploratory/`
- `../data/processed/jetson/direct_publication_ab_20260726T_same_binary_v1_exploratory.json`
- `../data/processed/jetson/direct_publication_profile_pair_20260726T_v1_exploratory.json`
- `../data/raw/jetson/support-only-ab/20260726T-same-binary-v2-paired/`
- `../data/processed/jetson/support_only_ab_20260726T_same_binary_v2_paired.json`
- `../data/raw/jetson/diagonal-support-ab/20260726T193900Z-v3-auditable-exploratory/`
- `../data/processed/jetson/diagonal-support-ab/20260726T193900Z-v3-auditable-exploratory-summary-v1.json`
- `../data/raw/jetson/diagonal-support-ab/20260726-3ee7720-c8-v4-production/`
- `../data/processed/jetson/diagonal_support_ab_20260726_3ee7720_c8_v4_production.json`
- `../data/raw/jetson/gate-algebra/20260725T-fixed-prestate-v1/SEALED.json`
- `../data/processed/jetson/gate_algebra_20260725T_fixed_prestate_v1.json`
- `../data/raw/jetson/gate-algebra/20260725T-warp-classifier-v1/SEALED.json`
- `../data/processed/jetson/gate_algebra_20260725T_warp_classifier_v1.json`

빌드와 citation/reference/layout, US-Letter/embedded-font, 최소 figure font와
미참조 section/figure 감사를 함께 실행한다. OSDI 규정대로 본문·그림·표는
12쪽 이하이고 reference page는 별도 허용한다. 검사기는
`paper-body-end` label로 본문 페이지를 직접 확인한다.

```bash
make -C paper check
```

`make clean`은 LaTeX auxiliary 파일만 제거하고 `main.pdf`는 남긴다.
`make distclean`은 PDF도 제거한다. section과 figure source는 Makefile 의존성으로
자동 추적된다.

USENIX style 원본:
<https://www.usenix.org/sites/default/files/usenix-2020-09.sty>
