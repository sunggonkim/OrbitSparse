# sparseQ master contract — checkpoint-first Jetson 연구·구현 계획

> 기준일: 2026-07-27
> 문서 역할: 구현, 실험, 논문 claim을 묶는 단일 실행 계약
> 로컬 목표: Jetson AGX Thor에서 작은 회로를 dense oracle과 끝까지 대조해
> computation skip, memory saving, accuracy cost를 실제로 측정한다.
> 장기 목표: 로컬 gate를 통과한 기법만 Perlmutter에서 다시 calibration한 뒤
> 분산 평가한다.
> 명칭: 저장소 codename은 `sparseQ`, 논문 working name은 `OrbitSparse`다.
> 둘 다 최종 name/trademark audit 전에는 공개 명칭으로 확정하지 않는다.

> 2026-07-27 방향 분리: `OrbitSparse`는 state support와 fidelity의 **semantic
> authority**, `OrbitScale`은 committed support를 residency/I/O/network
> lifecycle로 번역하는 future runtime working name이다. fresh J1–J5 artifact
> 전에는 두 이름의 성능 claim을 합치지 않는다.

이 문서는 일정표가 아니라 **claim을 얻기 위한 checkpoint DAG**다. 구현했다는
사실, artifact가 정상이라는 사실, 논문에서 일반화해 주장할 수 있다는 사실을
서로 분리한다. 아래 CP0–CP12의 상태표와 acceptance condition이 이후의 긴
설명보다 우선한다.

---

## 1. 연구 contract와 현재 결론

### 1.0 두 research track과 venue gate

두 track은 같은 semantic core를 쓰지만 claim과 evidence를 섞지 않는다.

| Track | 핵심 thesis | 현재 evidence | publication gate |
|---|---|---|---|
| `OrbitSparse` | complete-orbit exact omission과 receipt-bound approximation의 time–memory–accuracy boundary | C8 exact path와 exploratory tier artifacts | CP0–CP11-R; 현재 USENIX-style draft |
| `OrbitScale` | **verified sparse support is a resource-management primitive**: certified absence에는 payload/cache/storage/network/prefetch lifecycle 자체가 없다 | architecture-only, J0 OPEN | J0–J5 뒤 SC/HPCA 우선; SOSP는 released GPU 재할당과 cluster JCT/throughput 개선까지 측정한 경우만 |

`AbsentExactZero`와 lower tier에 존재하는 `Present` block은 절대 같은 상태가
아니다. cache/storage miss는 zero certificate가 아니며 zero-filled payload를
만들 권한이 없다. OrbitScale의 central claim 후보는
“we turn verified absence into a resource-management signal” 하나다. fresh J5
artifact 전에는 tiering speedup, capacity, recovery, Perlmutter 수치를 쓰지
않는다.

기존 exact/F99.99/F99/F95/F90 연구는 폐기하지 않지만 OrbitScale J1–J5
integration의 deletion policy에는 넣지 않는다. J track은 exact committed
generation만 이동한다. accuracy-budgeted pruning은 별도 CP6–CP10 track으로
유지하고, 두 track을 한 headline으로 합치려면 각각의 production gate와
cross-product overhead를 새 artifact에서 다시 닫아야 한다.

### 1.1 핵심 연구 질문

같은 회로, 같은 precision, 같은 GPU, 같은 timing scope에서 다음을 답한다.

1. 어떤 gate semantics와 density에서 exact zero orbit의 연산과 payload를
   안전하게 생략할 수 있는가?
2. exact support가 충분히 작지 않을 때, 허용된 fidelity budget으로 어떤
   block/subtile/amplitude를 버려야 future compute와 memory가 가장 많이
   줄어드는가?
3. `exact`, F99.99, F99, F95, F90에서 각 scheme의 gate-path와
   process-wall end-to-end time–peak-memory–accuracy Pareto frontier는
   각각 무엇인가?
4. wire/schedule/physical-slot/basis transform이 sparse lifetime을 늘리는가,
   아니면 transform·restore 비용 때문에 손해인가?
5. density와 gate algebra를 보는 controller가 strongest fixed policy보다
   나은가? OOD에서는 안전하게 dense/exact로 돌아가는가?

목표는 “가장 큰 qubit”이나 “항상 가장 빠른 sparse simulator”가 아니다.
favorable, transitional, adverse workload와 음성 결과를 모두 포함해 **언제,
왜, 얼마나 skip 가능한지**를 밝히는 것이 목표다.

### 1.2 Accuracy contract

`99% accuracy`처럼 metric을 생략한 표현은 금지한다. 모든 tier는 정규화한
pure-state squared overlap

\[
F(\psi,\widehat\psi)=
\frac{|\langle\psi|\widehat\psi\rangle|^2}
{\|\psi\|_2^2\|\widehat\psi\|_2^2}
\]

를 뜻한다.

| Contract | exact rational \(F_{\min}\) | pure-state distance budget \(D_{\max}=\sqrt{1-F_{\min}}\) | deliberate deletion |
|---|---:|---:|---|
| `exact` | \(10000/10000\) | 0 | 없음 |
| `f9999` | \(9999/10000\) | 0.01 | receipt-bound |
| `f99` | \(9900/10000\) | 0.10 | receipt-bound |
| `f95` | \(9500/10000\) | \(\sqrt{0.05}\) | receipt-bound |
| `f90` | \(9000/10000\) | \(\sqrt{0.10}\) | receipt-bound |

- contract authority는 decimal `double`이 아니라 numerator/denominator다.
- `exact`는 deliberate deletion이 없다는 뜻이다. FP32/FP64가 실수 산술과
  bitwise 같다는 뜻이 아니다.
- requested tier가 아니라 **achieved squared fidelity**로 표와 plot을 정렬한다.
- 현재 production authority는
  `accuracy_composition_rule=pure_state_trace_distance_sum_v2`와 schema-v2
  receipt다. trace-v1 artifact는 v2로 재해석하지 않는다.

### 1.3 Prefix-safe와 final-only semantics

approximation의 의미를 다음 두 종류로 분리한다.

| Semantics | 보장 | 허용 사용 | 금지/한계 |
|---|---|---|---|
| `prefix_safe` | 모든 destructive step의 누적 ledger가 모든 prefix에서 target budget 이하 | main production, final state, sampling, 미래 mid-circuit 확장 | conservative해서 final-only oracle보다 덜 prune할 수 있음 |
| `final_only` | 회로 끝 dense overlap만 target 이상 | small-q offline upper-bound, sensitivity analysis | 중간 상태, mid-circuit measurement, adaptive control, production guarantee에 사용 금지 |

mainline C9/C10은 `prefix_safe`다. final-only policy가 중간 error cancellation이나
후속 projection recovery로 더 좋은 frontier를 보여도 **offline oracle
upper bound**로만 표기한다. final state 하나가 target을 통과했다고 prefix-safe
ledger violation을 덮지 않는다.

정규화 상태에서 projection \(i\)가 squared norm mass \(\delta_i\)를 제거하고
renormalize하면 local squared fidelity는 \(1-\delta_i\)다. main ledger는

\[
\sqrt{1-F_{\mathrm{final}}}\le\sum_i\sqrt{\delta_i}
\]

를 outward rounding으로 누적한다. target budget은 exact rational에서 구한
binary64 lower bound, removed mass/fraction/debit/cumulative sum은 upper
bound, local overlap/fidelity는 lower bound로 serialization한다. 별도
Fubini–Study ablation은

\[
\sum_i\arcsin\sqrt{\delta_i}\le\arccos\sqrt{F_{\min}}
\]

를 사용하되 method/digest/receipt를 trace-v2와 섞지 않는다.

### 1.4 Measurement와 observable contract

현재 correctness replay는 두 final state를 각각 정규화하고 computational-basis
Born probability를 전부 열거한다. 이는 finite-shot empirical sampling이
아니다. shot count/seed/CI가 있는 sampling campaign은 별도 OPEN 항목이다.

pure-state distance \(D=\sqrt{1-F}\), computational-basis distribution TV
\(T_{\mathrm{Born}}\)에 대해 다음을 validation과 paper 양쪽에서 고정한다.

\[
T_{\mathrm{Born}}\le D,\qquad
\frac{|\Delta\langle O\rangle|}{2\|O\|_\infty}\le D.
\]

diagonal observable에는 더 직접적인 TV bound를 같이 쓴다.

| Metric | raw bound | paper normalized metric |
|---|---:|---:|
| Born distribution TV | \(T_{\mathrm{Born}}\le D\) | \(T_{\mathrm{Born}}\) |
| maximum single-qubit \(Z\) error | \(|\Delta\langle Z_i\rangle|\le2T_{\mathrm{Born}}\) | \(\max_i|\Delta\langle Z_i\rangle|/2\le T_{\mathrm{Born}}\) |
| Hamming-weight expectation error | \(|\Delta\langle H\rangle|\le qT_{\mathrm{Born}}\) | \(|\Delta\langle H\rangle|/q\le T_{\mathrm{Born}}\) |
| general Hermitian observable | \(|\Delta\langle O\rangle|\le2\|O\|_\infty D\) | divide by \(2\|O\|_\infty\) |

raw와 normalized 값을 함께 기록한다. 서로 다른 qubit 수의 raw Hamming error를
직접 비교하지 않는다. energy/success probability는 해당 workload의 observable
정의와 norm을 봉인한 뒤에만 추가한다.

---

## 2. 증거 등급과 현재 evidence freeze

### 2.1 세 등급

| 등급 | 의미 | 논문 사용 |
|---|---|---|
| `exploratory` | dirty/unlocked/single-seed/smoke/mechanism isolation 중 하나 이상 | 설계 동기, 음성 결과, 다음 checkpoint 결정만 |
| `artifact_qualified` | clean embedded SHA, read-only copied·inode-pinned config/binary, fixed clocks·telemetry, complete hash manifest, independent processor, correctness join 통과 | 정확히 등록된 cell과 scope 안에서 measured result로 사용 |
| `claim_promoted` | artifact-qualified + preregistered statistical count + held-out/natural coverage + strongest fair baseline + claim manifest | abstract/contribution/headline 및 제한된 일반화 |

`artifact_qualified`가 자동으로 `claim_promoted`가 되지 않는다. path-isolation
artifact는 해당 path의 mechanism claim만 가능하며 full-system claim으로
승격하지 않는다. 모든 figure/table row는 evidence level과 artifact hash를
가진다.

### 2.2 현재 완료된 정본

1. **C8 artifact-qualified exact path isolation**
   clean commit `3ee7720df4b5ae2d16951c847ee216f28d988bd6`,
   raw
   `data/raw/jetson/diagonal-support-ab/20260726-3ee7720-c8-v4-production`,
   processed
   `data/processed/jetson/diagonal_support_ab_20260726_3ee7720_c8_v4_production.json`.
   이는 q22/FP32/\(b=12\), planner-off external-RZ scan-inclusive path만
   뜻한다.

   | block density | cuStateVec / sparse GM [95% CI] | current / peak reduction |
   |---:|---:|---:|
   | 1.5625% | 4.220808 [4.068463, 4.388575]× | 98.4079% / 96.8454% |
   | 6.25% | 3.618371 [3.460382, 3.783573]× | 93.7072% / 87.4572% |
   | 25% | 2.341772 [2.183774, 2.504926]× | 74.9046% / 49.9046% |
   | 100% | 0.352198 [0.327229, 0.385779]× | -0.3060% / -100.3060% |

   40 differential replay의 최대 relative-\(L_2\)는
   \(3.5278\times10^{-8}\), 최소 squared fidelity는
   \(0.9999999999999988\), false-zero는 0이다. 이 결과는 planner-on packed
   active-ID system이나 multi-gate natural workload claim이 아니다.

2. **C6 implementation authority**
   commit `da1838188e5705f3430efb9b28321c58f2d02e94`에서 exact-rational
   target, directed trace-v2 receipt, q≤24 every-gate CPU dense replay,
   separate final-state differential, normalized-distribution/observable
   validation, timed/replay 분리가 build/test를 통과했다.

3. **C9 pre-mass-trace trace-v2 sealed smoke only**
   - q22 production config의 **q8 smoke override**:
     raw
     `data/raw/jetson/fidelity-frontier/20260726-da18381-c9-q22-trace-v2-smoke`,
     processed
     `data/processed/jetson/fidelity_frontier_20260726_da18381_c9_q22_trace_v2_smoke.json`.
     6 timed + 6 correctness record이며 raw inventory aggregate SHA-256은
     `cdaa66f9080f2b33a0b79afa9ef668280b22d68087bf8aa9db832376af123f97`,
     processed SHA-256은
     `4049e7ba8256b750ca8a77e725ebdfd22150ca3dc062408bfa17ea4e4b6235a5`다.
   - natural config의 **q8 smoke override**:
     raw
     `data/raw/jetson/fidelity-frontier/20260726-da18381-c9-natural-trace-v2-smoke`,
     processed
     `data/processed/jetson/fidelity_frontier_20260726_da18381_c9_natural_trace_v2_smoke.json`.
     favorable/transitional/adverse 세 workload의 18 timed + 18 correctness
     record이며 raw inventory aggregate SHA-256은
     `977d377e794528e910107c6cf6d6ac742987687c697819a213b2194d6dff4be0`,
     processed SHA-256은
     `f0f6a40a97938b2b2193b21d1ec162ca85788b65270d8b27f95766ae955c35c1`다.

   두 directory 모두 clean source `da18381`, sealed manifest, campaign status,
   hardware qualification이 PASS다. 그러나 `production=false`이고
   `paper_promotion_eligible=false`이므로 evidence 등급은 exploratory smoke다.
   또한 두 artifact는
   `reference_block_mass_concentration_trace`와 그 validator/processor
   contract가 들어오기 **전**에 봉인됐다. 현재 validator로 재해석하거나
   CP3 mass-concentration evidence로 사용하는 것을 금지한다.

4. **C9 current-mass-schema clean sealed smoke**
   clean commit `e2d5c499d4a8ea5e3666bf12de23703e7e91a6d6`의 fresh
   CUDA 13/cuQuantum build에서 다음 두 campaign을 완료했다.

   - q22 config의 q8/\(b=8\) schema smoke:
     raw
     `data/raw/jetson/fidelity-frontier/20260726T175610Z-e2d5c499-mass-schema-v1-c9-q22-smoke`,
     processed
     `data/processed/jetson/fidelity_frontier_20260726T175610Z_e2d5c499_mass_schema_v1_c9_q22_smoke.json`.
     6 timed + 6 correctness, 40-file raw inventory,
     raw aggregate SHA-256
     `220071ee4bcb64cb4bde52bf5189abeb9e352ef4f2815819b8b778028cc31c34`,
     processed SHA-256
     `552fc3740608436f4ab059ddb9e52c5ec9d43ec5857c8d02d582d816ae0f51b8`다.
     logical block이 하나뿐이므로 모든 gate/tier의 \(K_F^{(b)}=1\)이고,
     이 결과는 schema와 certificate/digest pipeline 검증 외의 density
     결론에 사용하지 않는다.

   - natural config의 q10/\(b=8\), four-logical-block smoke:
     raw
     `data/raw/jetson/fidelity-frontier/20260726T175610Z-e2d5c499-mass-schema-v1-c9-natural-smoke`,
     processed
     `data/processed/jetson/fidelity_frontier_20260726T175610Z_e2d5c499_mass_schema_v1_c9_natural_smoke.json`.
     18 timed + 18 correctness, 40-file raw inventory,
     raw aggregate SHA-256
     `e2609fadbcec3fddb25f8863b1dceb9e60f3ca25196f38433b43bb3238168655`,
     processed SHA-256
     `090b260a356b10b29cabd87b38eafe539e176f07dd8f2af12414a9cc4626a848`다.
     one-step exact-reference mean
     \((K_F^{(b)},\kappa_F^{(b)})\)는 fixed-Hamming
     \((1.353,0.338)\), QAOA \((3.48,0.87)\), QFT
     \((1.303,0.326)\)이다. 이 작은 \(L=4\) geometry에서는 exact부터
     F90까지 다섯 curve가 모두 동일했고 timed approximate variant도
     deleted block/receipt가 0이었다. 따라서 이는 “낮은 fidelity가
     빨라진다”는 결과가 아니라 coarse block granularity와 no-delete
     overhead isolation이 다음 핵심 변수라는 음성 결과다.

   두 campaign 모두 independent `--verify-run`, processor,
   six-variant reference payload digest/boundary agreement, hardware
   qualification, clean-source binding이 PASS다. 그러나 smoke
   `production=false`, single seed/repetition이고
   `paper_promotion_eligible=false`이므로 증거 등급은 exploratory다. q22
   heavy-tail production과 q18 natural production은 A2/A3 no-delete isolation
   및 operational-cost gate 전까지 **OPEN**이다.

5. **Exploratory mechanism evidence**
   exact q18–q26 bounded-support scaling, sorted inverse, direct publication,
   support-only classifier, mass-epoch controller, R0/R1/R2/R4 transform
   결과는 구현 선택과 KILL 결정을 위한 exploratory evidence로 보존한다.
   q18에서 exact sparse가 느렸던 cell, heavy-tail q20의 peak expansion,
   random/controller regression을 삭제하지 않는다.

### 2.3 사용 금지 evidence

`data/raw/jetson/fidelity-frontier/20260726-3ee7720-c9-q22-production-v2`는
1,068 timed record 뒤 중단한 trace-v1 failure checkpoint다. manifest가 없고
rounding contract도 v2와 다르므로 resume, merge, promotion, v2 reinterpretation을
모두 금지한다.

---

## 3. CP0–CP12 master DAG

### 3.1 의존성

```text
CP0 scope/literature/paper grammar
 └─▶ CP1 clean reproducible source
      ├─▶ CP2 exact correctness ─▶ CP3 observability ─▶ CP4 exact engine
      │                              │                    ├─▶ CP5 transforms (optional PASS/KILL)
      │                              │                    └─▶ CP5D sharing (optional PASS/KILL)
      │                              └─▶ CP6 accuracy ledger ─▶ CP7 approximate schemes
      └───────────────────────────────────────────────────────▶ CP8 Jetson calibration

CP4 + CP6 + CP7 + CP8 ─▶ CP9 scheme-isolated five-tier campaign
CP8 + CP9 ─▶ CP10 controller
CP0 + CP1 + promoted(CP4/CP9/CP10) ─▶ CP11-R reviewer closure ─▶ CP11 paper freeze
CP1–CP4 + CP6 + CP9 + mandatory(CP11-R) ─▶ CP12/PM0 Perlmutter eligibility

CP1–CP4 semantic authority ─▶ J0 architecture/provenance
                              └─▶ J1 trace-only opportunity
                                   └─▶ J2 exact logical residency
                                        └─▶ J3 generation-bound NVMe
                                             └─▶ J4 support lifecycle controller
                                                  └─▶ J5 Jetson qualification
                                                       └─▶ CP12/PM0 OrbitScale eligibility
```

CP5, CP5D, basis adaptation, codec, NVMe는 optional `PASS-or-KILL` branch다.
기한 내 gate를 못 넘으면 main controller와 paper contribution에서 제거하고
future work로 남긴다. optional branch 실패가 core exact/retained-mass paper를
막지는 않는다.

### 3.2 상태표

| CP | 산출물 | 상태 (2026-07-27) | pass/kill 요약 |
|---|---|---|---|
| CP0 | scope, literature, Previous Papers grammar | **PASS; submission refresh OPEN** | bounded ledger, intro table, A–D figure, paper build |
| CP1 | clean source/baselines | **PASS at `e2d5c499`; production manifests ongoing** | strict build/tests, clean embedded SHA, versioned denominator |
| CP2 | exact correctness authority | **IMPLEMENTED/PASS locally** | false-zero 0, q≤20 randomized/adversarial differential |
| CP3 | density/cost/accuracy observability | **intrinsic/reference와 realized density 분리 구현; clean A0–A4 seal OPEN** | per-gate block \(K_F\)/density/AUC; amplitude \(k_F\), total-process/GPU memory와 metadata/DRAM byte accounting OPEN |
| CP4 | production exact sparse engine | **PARTIAL** | natural favorable ≥1.5×; adverse auto overhead ≤10% |
| CP5 | exact transforms | **R1 exploratory; R2/R4 one-shot KILL; R3 OPEN** | invariance + charged net Pareto improvement |
| CP5D | exact payload sharing | **OPTIONAL OPEN** | collision-proof interning/COW or KILL dedup claim |
| CP6 | prefix-safe approximation ledger | **IMPLEMENTED/PASS locally; production reseal OPEN** | rational/directed receipt, every-gate/final violation 0 |
| CP7 | isolated approximate schemes | **A0–A4 IMPLEMENTED/PASS locally; clean smoke seal OPEN** | A1↔A2 whole-engine, A2→A3 charged proxy, A3/A4 first-selection join |
| CP8 | Jetson calibration | **one exact path artifact-qualified; full table OPEN** | held-out, planner-on, multi-gate, multi-q calibration |
| CP9 | five-tier frontier | **current-schema q8/q10 smoke PASS; production OPEN** | q22 heavy-tail + q18 natural production, scheme-isolated |
| CP10 | joint controller | **analytic exploratory; calibrated/learned OPEN** | numeric regret/overhead/OOD gates |
| CP11-R | SOSP reviewer closure | **OPEN; 아래 RC1–RC12가 정본** | mandatory row는 모두 PASS, optional row는 명시적 PASS-or-KILL |
| CP11 | paper artifact freeze | **DRAFT STRICT BUILD PASS; promoted-result freeze OPEN** | every claim→hash, RQ별 data figure, visual/citation/page/release audit |
| CP12 | Perlmutter | **PM0 GATED** | A100 재보정, 2/4-rank semantic preflight, 4→16→64 GPU 승격 |
| J0 | OrbitScale architecture/provenance | **PARTIAL: docs + presets + reference pins present** | machine-readable capability probe/schema, OrbitSparse license decision, adapter file audit OPEN |
| J1 | trace-only opportunity | **OPEN** | virtual capacity, lifetime/churn/reuse; no payload movement |
| J2 | exact logical residency | **OPEN** | Jetson logical Device↔Host class, transactional stage/evict/fault tests |
| J3 | generation-bound local NVMe | **OPEN optional after J2** | checksum/recovery/async I/O; no GDS claim without evidence |
| J4 | support lifecycle controller | **OPEN** | LFU/reuse/static/full/oracle/fallback, every transfer cost charged |
| J5 | Jetson OrbitScale qualification | **GATED by J1–J4** | exact/fault PASS + held-out opportunity law + fresh reproducible artifact |

### 3.3 CP11-R — SOSP reviewer-closure matrix

제공된 리뷰의 질문을 “향후 답변”으로 두지 않는다. 아래 각 행은 artifact,
그림, pass/kill decision을 가진 **submission-blocking register**다. `mandatory`
행이 하나라도 OPEN이면 CP11은 paper build가 성공해도 PASS가 아니다. optional
mechanism은 무기한 미루지 않고 deadline에서 `future / not evaluated`로 KILL한다.

| RC | 리뷰 blocker | 필요한 Jetson evidence와 필수 그림 | 정량 PASS / 실패 시 claim |
|---|---|---|---|
| RC1 `mandatory` | certificate coverage와 widening | frozen QASMBench+SuperMarQ manifest; gate별 attempt/accept/widen reason/frame depth; count·charged-time·payload-byte 가중 stacked coverage plot | registered gate 100%가 certificate 또는 named fallback으로 분류, false-zero 0. arbitrary-circuit coverage나 planner benefit은 실제 net KEEP workload 범위로만 제한 |
| RC2 `mandatory` | block size \(b\) 민감도와 autotuning | 최소 3개 \(b\) × q/gate/\(\rho_b,\rho_{\mathrm{in}},\rho_o\); time/current/transactional peak/metadata/orbit multi-panel; calibration/test disjoint | autotuner median/P95 regret ≤5%/10%, selector median/P99 ≤2%/5%. 미달이면 autotune claim KILL 후 platform별 fixed \(b\) 봉인 |
| RC3 `mandatory` | closest baseline 부재 | commit/submodule/compiler/CUDA/flags/parser/timer/output lockfile; qblaze native CPU, qstvec/Ferreira retained-mass, Q-GPU·DD supported subset 또는 reproducible exclusion; same-circuit graph | closest exact와 approximate category를 둘 다 runnable 또는 재현 가능한 exclusion으로 닫기. published speedup 차용 금지; Perlmutter에는 cuStateVec Ex·ScaleQsim·Atlas scope 추가 |
| RC4 `mandatory` | production approximate frontier 부재 | A0–A4 × exact/F99.99/F99/F95/F90 × 5 seeds × 5 thermal blocks; achieved-\(F\)–time–peak–regrowth Pareto plot | target/ledger/observable violation 0 + §8.3 same-\(F\) KEEP + adverse ≤10%. 전 scheme이 지면 음성 결과는 보존하되 approximate-speedup contribution KILL |
| RC5 `mandatory` | ledger가 얼마나 conservative한가 | cumulative bound 대 achieved trace distance scatter/CDF; budget utilization/slack; opportunity→veto→commit denominator; final-only/offline oracle counterfactual | bound violation 0, 모든 veto denominator 완전. 임의 tightness threshold는 두지 않고 RC4 net utility로 채택 여부 결정 |
| RC6 `mandatory` | receipt end-to-end overhead | same-state receipt on/off microbenchmark; scan/select/round/H2D-D2H/commit/rollback breakdown과 opportunity frequency별 P50/P99 plot | RC4에는 항상 전 비용 charge. `low overhead` 표현은 median ≤5%, P99 ≤10%일 때만 허용 |
| RC7 `mandatory` | planner-on replication·attribution | locked all-off/all-on + leave-one-component-out: certificate, affine frame, wire/slot map, publication, fallback; C8 density와 natural circuits | exact semantics, planner-on production default, adverse ≤10%. component claim은 speed CI lower ≥1.05 또는 memory lower ≥10%일 때만 |
| RC8 `mandatory` | fallback drift/OOD/held-out regret | disjoint best-fixed와 offline suffix oracle; unseen q/\(b\)/gate mix/density transition/family/platform drift; regret/OOD/fallback graph | CP10 §11.3 numeric gate 전부 PASS. 실패하면 learned selector KILL하고 fixed/table policy 사용 |
| RC9 `mandatory` | structural witness overhead와 detection latency | witness on/off no-fault microbench; ID/payload/bitmap/generation fault injection; detection-latency CDF | false positive/negative 0, commit 전 탐지. mainline `low overhead`는 median ≤5%, P99 ≤10%; 아니면 debug/audit-only |
| RC10 `optional PASS-or-KILL` | BASS/codecs/sharing 등 미구현 포트폴리오 | BASS: RDM/eigensolve/conjugation/materialization/select/restore/receipt; codec: encode/decode/temp peak/I/O; sharing: hash/equality/COW | 각 scheme same-\(F\) KEEP 또는 KILL. 미구현 mode는 capability checkmark·plot series·headline에서 제거 |
| RC11 `mandatory` | artifact release | anonymous fresh-clone bundle: source lock, configs, raw/processed hashes, plot scripts, C8 재현, trace-v2 smoke, license, secret scan | 독립 machine/container에서 tests, paper check, registered hashes/figures 재현. release 전에는 `artifact available` claim 금지 |
| RC12 `mandatory` | 복잡한 서술과 figure/evidence mismatch | 모든 RQ에 processed artifact 기반 graph; caption에 evidence level/hash scope; parity/fidelity line; missing cell 명시; terminology map | `Question → Figure → Mechanism → Negative condition → Answer` 자동 검사 PASS, future series 0, 본문 12쪽·8pt·grayscale PASS |

RC1–RC9와 RC11–RC12는 Perlmutter PM0의 전제다. RC10은 core contribution의
전제가 아니지만, PASS/KILL 없이 “future mechanism” 표식을 여러 section에
남기는 것은 금지한다. Perlmutter는 RC3의 distributed baseline과 RC8의
platform-shift OOD를 다시 여는 새 evidence domain이지 Jetson result의 확대판이
아니다.

---

## 4. CP0 — Literature, novelty, paper grammar

### 4.1 AI sparse-computation transfer

AI의 발전을 그대로 복제하지 않고 quantum-specific authority로 번역한다.

| AI family | 가져올 systems idea | sparseQ 적용 | quantum 경계 |
|---|---|---|---|
| Cnvlutin/SCNN/NullHop | known-zero bitmap, packed payload | exact zero-block suppression | observed/certified zero만 exact |
| SnaPEA exact | proof-carrying bound | gate structural certificate hierarchy | ReLU sign proof를 unitary에 재사용 불가 |
| SparseInfer/Grasp/SeerNet | cheap shadow predictor | cost-only attempt/ranking | 삭제 권한 없음 |
| Spartan | density monitor와 format crossover | gate-signature calibration, sparse/dense switch | conversion 포함 |
| ExTensor/SIGMA/SpArch/GAMMA | sparse join/merge locality | sorted active-ID complete-orbit join | actual index만 authority |
| GMR/oFFN | static grouping/reordering | state·gate·control·I/O 전체에 전파한 wire/index/physical-slot bijection | \(U'=PUP^\dagger\)와 inverse map을 함께 적용할 때만 exact; 한쪽 row/column reorder는 다른 unitary |
| DejaVu/ShadowLLM | async mask, global-vs-layer budget | horizon proposal, global-vs-gate ledger ablation | predicted mask로 state 삭제 금지 |
| DAWS/WAS/Sparsing Law | multi-tier routing, sensitivity allocation, quality-floor curve | scheme portfolio, gate-aware debit allocation, \(k_F\) curve | task quality를 fidelity로 바꿔 부르지 않음 |
| CATS/TEAL/WINA/LaRoSA | magnitude/rotation/top-\(k\) | fixed threshold, mass, basis ablation | unitary column-norm saliency는 magnitude로 퇴화 |
| MInference/SpAtten | pattern portfolio, cascading screen | gate-algebra kernel portfolio, multi-stage cost screen | attention accuracy는 state fidelity가 아님 |
| S2O | online priority permutation, error-controlled early stop | charged block priority; early-stop ablation | permutation은 exact 가능, nonzero omission은 receipt 필요 |
| flexible/neuronal N:M, moderate SpMM | regular core + residual, expert grouping/permutation, sparse/dense phase mix | exact-natural-zero subtile + residual, charged legal slot/wire grouping | nonzero를 구조에 맞춰 지우거나 sparse phase에서 바꾼 model quality는 quantum fidelity가 아니며 receipt 없이 approximate |

oFFN DOI `10.1145/3779212.3790194`는 official metadata와 저자/기관 공개
설명으로 확인한 static activity/outlier grouping까지만 인용한다. ACM full
text에서 검증하지 못한 layout·restore·runtime-switch 세부를 추론해 채우지
않는다. primary-source 접근 상태와 cutoff는
[`paper/literature-ledger.md`](paper/literature-ledger.md)에 기록한다.
“웹 전체 조사 완료”라고 주장하지 않는다.

### 4.2 Direct quantum baselines

| Family | 이미 차지한 scope | sparseQ가 반드시 비교할 축 |
|---|---|---|
| qblaze, Jaques–Häner | native multicore-CPU sparse array, phase/permutation queue; qblaze의 sampled support-change estimate에 따른 eager-flush 시점 선택 | native CPU common-circuit 결과와 GPU mechanism-matched queue/flush/materialization을 분리; sample은 cost/schedule policy일 뿐 deletion authority가 아님 |
| Q-GPU | zero chunk, qubit involvement, reorder, compression | structural interval vs runtime support |
| GraFeyn/SparQSim/QPlayer | exact sparse/hybrid state simulation | common-circuit time, peak, gate coverage |
| QuIDD/QMDD/MQT DDSIM/FlatDD/LIMDD; BQSim | canonical sharing, variable order; circuit/gate-DD GPU batch task graph | payload interning/COW와 uniqueness cost; operator/circuit structure를 runtime state support와 분리 |
| Lazy Qubit Reordering | dependency-preserving distributed reorder | Perlmutter communication baseline |
| Ferreira/qstvec, TruSTS | retained-mass/top-\(k\) sparse state/tensor; 현재 paper-matched GPU substrate 미확정 | achieved-\(F\), vectorization/accelerator mode, sort/temp support를 artifact가 실제 제공하는 substrate별 비교 |
| Qrack | exact/approximate representation switching, SDRP/TruSTS 인접 truncation | exact/approx mode를 분리한 same-circuit fallback·accuracy baseline |
| QDAO/SnuQS | dense state의 storage traversal/tiering | zero suppression과 무관한 I/O traversal denominator |
| Atlas/ScaleQsim | distributed dense staging, mapping, kernel/communication optimization | Perlmutter mapping·communication·cuStateVec Ex denominator; runnable artifact 또는 explicit exclusion |
| Randomized truncation | deterministic pure-state top-\(k\)와 randomized mixed-state trace-distance bound | pure-state fidelity oracle와 mixed-state baseline을 분리 |
| Schwarz–Van den Nest sparse-output theory | selected circuit family의 approximately sparse final measurement distribution promise | final output sparsity를 every-gate state-vector support/lifetime과 분리 |
| BASS | local basis adaptation + top-\(k\) | RDM/conjugation/restore charged cost |
| AALC/SC19/BMQSim | lossy state compression | iso-fidelity/iso-memory codec cost |
| Maestro/affine tracker | support/backend prediction | cost-only selector regret |
| cuStateVec/cuStateVec Ex | dense single/distributed GPU | fastest validated dense denominator |

qblaze의 작은 state sample은 queued single-qubit work를 eager flush했을 때
destructive interference로 support가 바뀔 가능성을 추정해 **flush timing**을
선택한다. 이는 실행 비용을 고르는 sampled policy이며 amplitude/block 삭제,
zero certification, approximation receipt 권한이 아니다. sparseQ predictor도
같은 경계를 가져 proposal/attempt만 만들고 exact witness 또는 receipt만
publication을 승인한다.

가장 가까운 exact sparse baseline qblaze는 우선 **native CPU baseline**으로
봉인하고, 그 queue/flush 아이디어를 GPU에 옮긴 경우에는
`mechanism_matched_reimplementation`으로 별도 표기한다. Ferreira/qstvec는
retained-mass sparse-state baseline이지만 paper-matched accelerator와 immutable
ref를 확인하기 전에는 “GPU baseline”으로 부르지 않는다. 각 공개 artifact의
commit, submodule, compiler/CUDA, build flag, circuit 변환, gate coverage,
output contract와 timing scope를 고정한다. 같은 substrate가 아니면 hardware
절대시간 승패가 아니라 mechanism/algorithm comparison으로 분리한다. 현재
parser/semantics와 공정하게 맞출 수 없으면 재현 가능한 build log와 구체적
incompatibility를 남겨 해당 cell을 `excluded_with_reason`으로 표시한다.
published speedup을 sparseQ denominator로 복사하지 않는다.

### 4.3 Paper format

publisher class는 복사하지 않는다. USENIX style을 유지하고
`paper/PreviousPapers`의 논리·시각 문법을 따른다.

Introduction 순서:

1. exact state-vector capacity law
2. transient sparsity와 unsafe current-block skip
3. density·gate-semantics cost
4. opening-spread measured teaser
5. AI + quantum capability table
6. semantic gap과 five-tier contract
7. system idea와 3–4개 contribution
8. measured/unmeasured boundary

Design은 A–D overview와 subsection을 1:1로 유지한다.

- A. Accuracy Contract and Sparse State
- B. Gate-Semantic Transformation Planner
- C. Sparse Execution Portfolio
- D. Density- and Accuracy-Aware Controller

실선은 data, 점선은 proof/control, 검은 원 번호는 procedure order다. 각
panel은 code-native TikZ/PGFPlots zoom figure를 가진다. Evaluation subsection은
질문 → 핵심 수치 → baseline → mechanism → 반대 조건/한계 순서로 쓴다.

---

## 5. CP1–CP3 — Reproducibility, exact authority, observability

### 5.1 Repository와 interface

```text
sparseQ/
├── CMakeLists.txt
├── include/sparseq/
├── src/{core,cuda,backends}/
├── apps/
├── tests/{unit,differential,integration}/
├── benchmarks/{micro,workloads}/
├── configs/{platforms,experiments}/
├── scripts/{env,run,summarize,plot,audit}/
├── data/{fixtures,raw,processed}/
├── jobs/perlmutter/
├── paper/
├── README.md
└── plan.md
```

storage/distributed source hierarchy는 실제 CP12 branch를 시작할 때만 추가한다.

`Circuit`/`Gate`는 row-major complex 2×2/4×4 matrix, ordered target, positive/
negative control, precision, semantic digest를 가진다. v1은 unitary state-vector,
final export/sample만 지원하고 noise와 mid-circuit measurement는 제외한다.

공통 backend는 `initialize`, `import_state`, `apply_gate`, `finalize`, `sample`,
`export_state`, `stats`를 제공한다. 구현군은 CPU reference, custom dense CUDA,
dense cuStateVec, exact block sparse, budgeted block sparse, auto다.

```text
sparseq-run --circuit <file>
            --backend cpu_reference|dense_cuda|dense_cuquantum|block_sparse|auto
            --accuracy exact|f9999|f99|f95|f90
            --strategy fixed|portfolio
            --transform none|wire|schedule|block|basis
            --precision fp32|fp64
            --platform <profile>
            --output <jsonl>
```

### 5.2 Exact zero authority

- prune 단위는 target bit로 연결된 complete 1–2 qubit orbit이다.
- 모든 input block이 exact zero일 때만 orbit을 실행 전 skip한다.
- `+0/-0`만 zero다. subnormal, `NaN`, `Inf`는 active다.
- unknown/stale/nonfinite/unsupported metadata는 generic complete-orbit로 widen한다.
- output reclaim은 actual candidate payload의 exact nonzero reduction 뒤에만 한다.
- signed-monomial structural proof를 제외한 삭제 후보는 독립 second-pass payload
  witness를 통과한다.
- false-zero 1건이면 CP3 이후 campaign을 즉시 중단한다.

### 5.3 Approximation receipt

```text
ApproximationReceipt {
  schema_version, receipt_id, contract_id,
  gate_index, operation_index,
  pre_semantic_generation, post_semantic_generation,
  method,
  candidate_pre_norm2_lower,
  removed_norm2_upper,
  removed_mass_fraction_upper,
  local_overlap_abs_lower,
  local_fidelity_squared_lower,
  trace_distance_debit_upper,
  cumulative_debit_before, cumulative_debit_after,
  policy_digest
}
```

predictor output은 receipt가 아니다. actual value에서 mass/error를 측정하고
budget이 부족하면 exact candidate를 유지한다. state generation과 ledger는
한 transaction으로 publish/rollback한다.

### 5.4 Density, retained support, lifetime

한 density로 결과를 설명하지 않는다.

\[
\rho_b=A/L,\quad
\rho_a=\mathrm{nnz}(\psi)/2^q,\quad
\rho_{\mathrm{in}}=\rho_a/\rho_b,\quad
\rho_o=O_{\mathrm{active}}/O_{\mathrm{logical}},\quad
\chi=C/A.
\]

- \(\rho_b\): active block density
- \(\rho_a\): amplitude density
- \(\rho_{\mathrm{in}}\): active block 내부 occupancy
- \(\rho_o\): 실행해야 하는 complete-orbit density
- \(\chi\): candidate expansion
- 선택 CP5D에서는 \(\rho_u=U/A\): collision-verified unique payload ratio

accuracy tier별 **mass concentration curve**를 추가한다. 정규화 probability를
\(p_{(1)}\ge p_{(2)}\ge\cdots\)로 정렬할 때

\[
k_F(g)=\min\left\{k:\sum_{i=1}^{k}p_{(i)}(g)\ge F\right\},
\qquad
\kappa_F(g)=k_F(g)/2^q.
\]

block에도 block mass를 정렬한 \(K_F^{(b)}(g)\), normalized
\(\kappa_F^{(b)}=K_F^{(b)}/L\)를 정의한다. 반드시
F99.99/F99/F95/F90의 curve를 모두 기록한다. `actual retained support`와
`minimum support sufficient for retained mass`를 혼용하지 않는다.
또한 CPU dense exact trajectory의 intrinsic reference density, 각 backend의
realized representation density, A4의 post-projection approximate density를
서로 다른 필드와 plot 축으로 유지한다. 특히 A0의 dense representation
density 100%를 workload 자체가 dense하다는 근거로 사용하지 않는다.

sparse lifetime은 한 시점의 density가 아니라 gate prefix 전체의 normalized
area로 보고한다.

\[
\mathrm{AUC}_{\rho_b}=\frac1G\sum_{g=1}^G\rho_b(g),\quad
\mathrm{AUC}_{\rho_o}=\frac1G\sum_g\rho_o(g),\quad
\mathrm{AUC}_{\kappa_F}=\frac1G\sum_g\kappa_F(g).
\]

추가로 target density를 처음 넘는 gate, dense fallback gate, low-density
longest run과 projection 뒤 saved-orbit lifetime을 기록한다. reordering과
approximation의 주효과는 이 AUC/first-crossing이 실제 time/byte 감소로 이어질
때만 인정한다.

**현재 구현 상태:** 작업트리의 runner는 `--verify-each-gate` CPU dense
replay에 한해 optional root key
`reference_block_mass_concentration_trace`를 생성한다. post-layout physical
block mass를 대상으로 exact nonzero block 수/비율과 exact, F99.99, F99,
F95, F90의 최소 retained-block count 및 ratio, gate-lifetime AUC를
결정론적 mass-descending/block-ID-ascending 순서로 기록한다. JSON의 `k_f`는
이 v1 block trace 안에서는 block count이며, 위 수식의
\(K_F^{(b)}\)에 해당한다. approximate tier마다 retained prefix가 rational
target을 넘고 직전 prefix는 못 넘는다는 long-double decimal boundary
certificate를 남기며, mass-sorted nonzero block ID와 canonical-zero
binary64 payload의 SHA-256을 gate마다 봉인한다. validator는 제공된 boundary
certificate의 decimal product와 두 부등식 self-consistency 및 digest의
six-variant 동일성을 검사한다. raw state나 per-block mass에서 최소 \(K\)를
독립 재구성하지 않으며, digest는 standalone proof가 아니라 cross-variant
fingerprint다. rational인 것은
target ID이고 mass arithmetic 자체는 round-to-nearest `long double`이므로
이 curve를 directed-rounding fidelity receipt로 부르지 않는다. 이 trace는
`deletion_authority=none`, `realized_performance=false`인 descriptive oracle
headroom이고 분석 시간은 top-level elapsed에서 제외되며 backend timing에
포함되지 않는다. timed/no-verify record에는 이 key가 없어야 한다.

runner, campaign validator, processor의 local integration은 PASS다. 테스트는
timed-record absence, correctness-record geometry와 rational target,
제공된 boundary product/부등식 self-consistency,
\(K_F^{(b)}\)/\(\kappa_F^{(b)}\) monotonicity, AUC recomputation, 같은
circuit/seed에 대한 six-variant reference-trace/digest agreement, equal-mass
tie의 ascending-ID digest, signed-zero canonicalization을 검사한다.
각 gate의 exact reference state에서 독립적으로 얻은
one-step curve의 AUC는 projection이 누적된 하나의 실현 trajectory가 아니다.
clean-SHA smoke seal과 production qualification은 아직 OPEN이고,
amplitude-level \(k_F\)와 그 AUC도 구현되지 않았으므로 local trace를
production frontier, realized speedup, prefix-safe fidelity 근거로 사용하지
않는다.

### 5.5 Cost와 memory model

\[
T_{\mathrm{sparse}} =
T_{\mathrm{plan}}+T_{\mathrm{join/orbit}}+T_{\mathrm{payload}}+
T_{\mathrm{classify}}+T_{\mathrm{select}}+T_{\mathrm{compact}}+
T_{\mathrm{allocate}}+T_{\mathrm{convert}}.
\]

memory는 항상 다음을 같이 보고한다.

1. logical payload/metadata bytes
2. backend requested persistent current
3. backend requested transactional peak
4. CUDA pool used/reserved high-water
5. process RSS/HWM와 system memory telemetry
6. profiler-observed DRAM bytes가 있는 경우 별도

zero block 미할당은 persistent memory를 줄여도 candidate/select workspace가
peak를 dense보다 키울 수 있다. requested bytes를 physical GPU residency나
system RAM saving으로 부르지 않는다.

### 5.6 Evidence roles

동일 circuit/policy/schedule digest에 세 record를 join한다.

- `timed`: trace, verification, export off
- `correctness_replay`: q≤24 every-gate CPU dense + separate final state +
  distribution/observable metric
- `support_trace_replay`: density, \(k_F\), orbit, certificate, AUC 수집; timing 불가

q>24에서 full replay가 불가능하면 registered checkpoint replay를 사용하고
`bounded`, `estimated`, `not_measured`를 구분한다.

### 5.7 Certificate coverage와 widening schema

“지원 gate 수”만으로 certificate 적용성을 주장하지 않는다. 모든
`support_trace_replay` gate는 다음 mutually exclusive terminal outcome을
가진다.

1. `certified_payload_stationary`
2. `certified_sparse_payload`
3. `materialized_complete_orbit`
4. `generic_sparse`
5. `converted_dense`
6. `unsupported_with_reason`

각 record는 gate semantic digest, target/control locality, frame depth,
candidate/eligible/skipped orbit, widening reason, materialized payload byte,
charged ns, 다음 certificate까지의 lifetime을 가진다. coverage는 다음 세
분모를 모두 보고하며 서로 대체하지 않는다.

\[
C_{\mathrm{count}}=\frac{\#\mathrm{certified\ gates}}{\#\mathrm{registered\ gates}},
\quad
C_{\mathrm{time}}=\frac{\sum T_{\mathrm{certified}}}{\sum T_{\mathrm{all}}},
\quad
C_{\mathrm{byte}}=\frac{\sum B_{\mathrm{avoided}}}{\sum B_{\mathrm{dense}}}.
\]

QASMBench와 SuperMarQ의 frozen subset에는 family/circuit/gate count와
`excluded_with_reason`을 manifest로 먼저 봉인한다. favorable circuit만 골라
coverage를 계산하지 않는다. RC1 figure는 count/time/byte stacked panel과
widening-reason panel을 함께 가지며 false-zero 1건이면 이후 성능 campaign을
즉시 중단한다.

---

## 6. CP4 — Exact GPU engine

### 6.1 Representation

`logical_block_id → physical_slot` sparse directory가 정본이다. zero block은
sentinel이고 payload를 할당하지 않는다. sorted active ID, sparse inverse,
payload generation과 frame metadata는 transactional commit한다.

완료된 exact optimization:

- sorted publication의 redundant inverse radix sort 제거
- all-active external candidate direct publication
- deterministic compaction metadata와 gate-orbit/audit workspace 재사용
- signed-monomial path와 support-only classifier
- sparse→cuStateVec one-way fallback

candidate payload/ID/phase 및 committed sparse-inverse를 resident pool이
소유하게 하는 설계는 old/new generation 공존으로 peak가 악화되어 **KILL**이다.
향후 allocator 개선은 ownership을 바꾸지 않는 stream-ordered arena가
time/peak 둘 다 개선할 때만 재개한다.

### 6.2 Gate mass-stability와 fusion taxonomy

mass 측정과 projection을 매 gate 반복하지 않는다. fusion/admission boundary는
아래 semantics로 정한다.

| Gate/epoch | invariant | 안전하게 fuse/skip 가능한 일 | boundary/주의 |
|---|---|---|---|
| diagonal | amplitude별 magnitude와 block mass 보존 | phase update, mass 재측정 생략 | nonfinite certificate invalidation |
| signed monomial/permutation | amplitude-mass multiset과 global support cardinality 보존 | affine/phase frame, payload pass 지연 | wire/block mapping 변화 시 ID remap |
| block-internal unitary | 각 active block의 total norm 보존 | block-mass cache 유지, internal gate fusion | intra-block \(k_F\)는 변할 수 있음 |
| block-uniform controlled internal | 증명된 block subspace의 norm 보존 | proof scope 안에서 cache 유지 | control이 block을 split하면 widen |
| external 1-target mixing | 2-block orbit total mass만 보존 | complete 2-block orbit fusion | 개별 block mass/support는 최대 2× 변화 |
| external 2-target mixing | 4-block orbit total mass만 보존 | complete 4-block orbit fusion | candidate expansion/peak 최대 4× |
| interference-heavy mixing | global norm만 보존, exact zero 생성 가능 | actual post-gate classification | predictor로 zero 결정 금지 |
| projection/codec/basis truncation | mass와 ledger 변경 | 새 semantic generation 시작 | receipt/restore 후 cache invalidation |
| unknown/nonunitary/nonfinite | invariant 없음 | 없음; generic/dense | fail closed |

fusion은 launch 수만 줄였다는 이유로 채택하지 않는다. fused epoch 전후
state digest, cache-generation validity, register/shared-memory pressure,
compile time, wall time과 peak를 측정한다.

### 6.3 Exact acceptance

- false-zero 0, FP32 relative-\(L_2\le10^{-5}\), FP64 \(\le10^{-12}\)
- strongest same-scope dense 대비 natural favorable GM ≥1.5×
- adverse workload auto fallback overhead ≤10%
- persistent와 transactional/physical peak 모두 보고
- q18 음성 cell과 high-density memory expansion을 포함

현재 full-system CP4는 **OPEN**이다. C8 external-RZ path isolation의 4.22×를
CP4 planner-on natural speedup으로 사용하지 않는다.

### 6.4 “maximum skip” causal decomposition

현재 block packing은 zero block의 payload와 block-level arithmetic을
제거하지만, active block 내부의 natural zero를 모두 건너뛴다는 뜻은 아니다.
\(\rho_{\mathrm{in}}\)을 측정만 하고 실행에 쓰지 않으면 “최대한 많은 연산을
skip한다”는 claim은 금지한다. 같은 gate/circuit/density에서 다음 exact
baseline을 순서대로 격리한다.

| ID | exact variant | 제거하는 일 | 반드시 charge할 비용 |
|---|---|---|---|
| E0 | cuStateVec/custom dense | 없음 | vendor/custom dense 전체 |
| E1 | dense + naïve in-kernel zero branch | zero arithmetic 일부 | branch divergence, zero load, full dense payload |
| E2 | exact block sparse | absent block payload/launch | directory, orbit join, allocation, compaction |
| E3 | exact natural-zero subtile bitmap + residual | active block 내부 certified-zero subtile load/arithmetic | subtile bitmap/classify, regular-core/residual kernels, imbalance |
| E4 | exact amplitude-index sparse oracle | 모든 represented exact zero | index join/sort/hash와 irregular memory; CPU/small-q oracle부터 |

E3/E4는 A7/A6과 다르다. 여기서는 nonzero를 지우지 않으므로 fidelity receipt가
없고, complete gate orbit에서 실제 exact zero만 생략한다. arbitrary mixing
gate가 subtile을 채울 수 있으면 먼저 complete output을 만들고 exact
classification한 뒤에만 다음 gate의 E3 representation을 publish한다.

필수 plot은 `arithmetic operations`, payload/DRAM byte, active warp/branch
efficiency, metadata ns, persistent/transactional peak를
\(\rho_b\times\rho_{\mathrm{in}}\times\rho_o\times\)gate class로 분해한다. E3가
E2보다 same-scope speed와 peak 모두 개선하지 못하면 exact subtile path는
KILL하되, \(\rho_{\mathrm{in}}\) trace는 controller explanatory feature로
보존한다.

---

## 7. CP5/CP5D — Reordering과 exact sharing

### 7.1 Reordering invariance table

Hilbert-space wire/index transform은 단순한 배열 shuffle이 아니다. logical
bijection \(\pi\)가 만드는 permutation \(P_\pi\)에 대해 transformed
representation은 initial state \(P_\pi|\psi_0\rangle\), 각 gate
\(U'_g=P_\pi U_gP_\pi^\dagger\), observable
\(O'=P_\pi OP_\pi^\dagger\)를 일관되게 사용하고 final state/sample/export에는
\(P_\pi^\dagger\)를 적용한다. target과 control qubit뿐 아니라 control value,
classical output bit, registered observable의 wire도 같은 \(\pi\)로 rewrite한다.
R3 physical-slot transform은 Hilbert-space operator를 바꾸지 않지만 모든
logical-block lookup과 inverse directory가 같은 storage bijection을 사용해야
한다.

| Transform | exact invariance 조건 | 보존해야 할 것 | charge할 비용 | 현재 판정 |
|---|---|---|---|---|
| R0 original | identity | circuit/state/output | 없음 | denominator |
| R1 wire placement | 모든 gate target/control, initial state, observable/export에 같은 qubit bijection | logical semantics, final inverse map | planner, rewrite, initial/final map | exploratory KEEP 후보 |
| R2 gate schedule | dependency DAG에서 commute/independent proof | unitary product; FP bitwise order는 별도 | proof, schedule, changed FP order audit | one-shot KILL; 새 planner 전 재개 금지 |
| R3 physical slot | logical ID와 inverse를 보존하는 storage bijection | amplitude-to-logical-ID map | reorder, inverse rebuild, restore | OPEN |
| R4 wire+schedule | R1과 R2 조건 모두 | 두 invariance의 합성 | 합산 비용 | current one-shot KILL |
| R5 exact basis frame | 모든 후속 gate/observable을 conjugate하고 최종 inverse | represented physical state | RDM/basis, conjugation, materialization | optional OPEN |
| R5 approximate basis+top-\(k\) | R5 exact transform + truncation receipt | fidelity ledger | 위 비용 + select/receipt | CP7 optional |
| value-sorted amplitude reorder | gate operator 전체를 같은 permutation으로 변환 | full operator semantics | giant map/operator locality loss | mainline KILL |

small 2×2/4×4 gate matrix만 임의 row/column reorder하면 다른 unitary다.
GMR이 이미 표현된 sparse matrix의 row/column layout을 함께 바꾸는 것과 달리,
quantum gate의 한쪽 축만 바꾸거나 state map을 gate에 전파하지 않는 transform은
exact가 아니다. oFFN식 아이디어의 quantum 대응은 weight-matrix reorder가
아니라 위 일관된 wire/index/physical-slot activity grouping이다.

CP5 correctness acceptance는 final vector 한 번의 우연한 equality로 닫지 않는다.
각 transform artifact는 다음 mapping field와 검사를 모두 가져야 한다.

- `state_index_map`, `inverse_state_index_map`, `physical_slot_map`과 digest
- initial basis index 또는 전체 initial amplitudes의 forward map
- 모든 gate의 target 순서, control qubit, control value, gate matrix convention
- 매 gate 뒤 transformed state를 inverse-map한 dense differential
- final state inverse map, sample bit order, exported amplitude index
- 등록된 observable마다 \(O'=P_\pi OP_\pi^\dagger\), expectation과 output
  distribution의 inverse-map differential
- forward/inverse round trip, composition, repeated controls, target/control swap,
  nonzero initial state, asymmetric observable를 포함한 adversarial test

위 항목 중 하나라도 누락되면 density나 speed가 좋아도 R1/R3/R5의 exact
acceptance는 FAIL이다.

R1/R3/R5를 KEEP하려면 다음을 모두 만족한다.

- dense full-state differential 또는 registered fidelity contract
- \(\rho_b,\rho_o,\chi,\kappa_F\) 또는 lifetime AUC의 실제 변화
- transform byte보다 avoided payload/DRAM byte가 큼
- preprocessing/restore 포함 time 또는 peak에서 Pareto improvement
- held-out adverse regression을 fallback으로 제한

### 7.2 Optional exact payload sharing

CP5D는 zero suppression이나 candidate-ID dedup과 다르다.

- strong hash candidate lookup 뒤 full bytewise equality
- normalized phase tag
- immutable payload interning, refcount, copy-on-write
- generation-bound transactional rollback
- collision, signed zero, subnormal, NaN/Inf, stale reference fault test
- \(\rho_u\), equality/hash/COW time, persistent/peak frontier

통과하지 못하면 title/abstract에서 `deduplication` claim을 **KILL**한다.
near-duplicate merge는 CP5D가 아니라 CP6 receipt가 필요한 approximate scheme다.

---

## 8. CP6–CP7 — Approximation portfolio

### 8.1 Scheme-isolated frontier

현재 retained-mass tier campaign은 “각 accuracy tier의 최종 portfolio
frontier”가 아니다. 같은 block retained-mass backend/controller의 tier sweep에
불과하다. CP9 전에는 아래 variant를 각각 독립 digest와 binary/config flag로
실행한다.

| ID | Variant | 목적 | 상태 |
|---|---|---|---|
| A0 | dense cuStateVec exact | strongest dense denominator | implemented |
| A1 | exact block sparse | exact sparse denominator | implemented |
| A2 | budgeted backend + exact/no-delete | A3/A4와 같은 engine의 exact control; A2→A3 controller+shadow-restore charged proxy | implemented/tested locally; clean production OPEN |
| A3 | F-tier + no-delete | tier decision+selection+shadow-restore charged proxy without deletion | implemented/tested locally; clean production OPEN |
| A4 | block retained-mass + trace-v2 | current main approximate scheme | implemented, production OPEN |
| A5 | block retained-mass + angle ledger | composition-rule isolation | OPEN optional |
| A6 | global amplitude retained-mass top-\(k\) | granularity effect | CPU oracle only |
| A7 | subtile/segmented retained-mass | regular core + residual | OPEN |
| A8 | fixed threshold / fixed \(k\) | simple AI-style baselines | OPEN GPU |
| A9 | basis-adaptive retained-mass | BASS-style transform effect | optional PASS/KILL |
| A10 | lossy codec | memory/I/O iso-fidelity | optional PASS/KILL |
| A11 | final-only offline oracle | prefix-safe conservatism upper bound | small-q only |

CP7 registry는 variant 이름만 기록하지 않는다. config, raw JSONL, processed
summary에 `scheme_id`, `source_precedent`, `deletion_authority`,
`applicable_gate_classes`, `inapplicable_reason`, `charged_stages`,
`accuracy_semantics`, `publication_mode`, `keep_kill_status`를 봉인한다. source
precedent는 아이디어 출처이지 그 논문의 accuracy contract나 성능 수치를
가져왔다는 뜻이 아니다.

| ID | source precedent / 비교 이유 | deletion authority | applicable gate/epoch | 반드시 charge할 overhead | scheme-specific KILL |
|---|---|---|---|---|---|
| A0 | cuStateVec/custom dense | 없음 | backend가 지원하는 모든 unitary | init, workspace, gate sync, output contract | denominator 오류/coverage mismatch면 campaign FAIL |
| A1 | qblaze, Jaques–Häner, GraFeyn, SparQSim | actual exact-zero witness만; nonzero deletion 없음 | exact kernel이 지원하는 gate, 나머지는 generic/dense | ID/orbit join, classify, allocate, compact, conversion | false-zero 1건 또는 strongest exact sparse로서 재현 불가 |
| A2 | 내부 same-engine causal control | 없음; exact/no-delete 고정 | A3/A4와 동일한 gate/parser/backend scope | budget wrapper, ledger check, finalize, digest | A3 대비 actual state/semantic generation 불일치 1건 또는 비용 누락 |
| A3 | qblaze cost prediction, SnaPEA/SeerNet식 proposal-vs-authority 분리 | 없음; F-tier proposal도 publish 금지 | complete finite post-gate candidate가 있는 A4-attempt scope; unsupported는 decline | mass/select, admission, controller, shadow restore와 sync | actual receipt/debit/delete 1건, exact state 변화, uncharged shadow restore |
| A4 | Ferreira retained-mass, deterministic top-\(k\) | trace-v2 prefix receipt가 승인한 block만 | complete finite post-gate state; gate-class별 regrowth를 별도 기록 | mass, select/sort, temporary support, publication, renorm, receipt, compaction, downstream trajectory | target/receipt violation, same-\(F\) Pareto domination, adverse overhead gate 실패 |
| A5 | trace-distance sum 대 Fubini–Study composition 비교 | 별도 angle-ledger receipt만 | A4와 같은 scope, ledger schema를 섞지 않음 | A4 비용 + angle/debit 계산 | trace-v2와 receipt 혼용 또는 유의한 frontier 개선 없음 |
| A6 | deterministic pure-state top-\(k\), Ferreira | receipt-bound amplitude deletion | small-q complete state; GPU 구현 전 offline oracle | global sort/select, dense temporary, publish, renorm | timer/peak에서 oracle work 제외 또는 block/subtile 대비 무의미 |
| A7 | flexible N:M, moderate SpMM의 regular-core/residual | receipt-bound subtile deletion | finite post-gate tile; arbitrary gate는 complete orbit 후 | segmented selection, residual metadata/kernel, compaction | false regularity, fidelity violation, A4/A6에 Pareto dominated |
| A8 | CATS/TEAL류 threshold와 fixed-\(k\) baseline | actual mass를 재측정해 receipt가 승인할 때만 | registered finite gate output; prediction alone은 불가 | threshold scan, count/select, publish, renorm | threshold를 accuracy authority로 사용하거나 stronger simple baseline에 dominated |
| A9 | BASS/LaRoSA basis-then-top-\(k\) | exact conjugation 뒤 receipt-bound truncation | 모든 후속 gate/control/observable을 conjugate하거나 restore 가능한 epoch | RDM, eigensolve, basis choice, gate conjugation, select, restore | CP5 mapping FAIL 또는 charged net Pareto improvement 없음 |
| A10 | AALC/SC19/BMQSim codec | codec-specific measured error/receipt; exact row와 분리 | checkpoint/storage/materialization boundary | encode/decode, temporary peak, I/O, checksum, restore | target 위반, iso-fidelity/iso-memory 이득 없음 |
| A11 | final-only oracle와 sparse-output theory | final-only; production deletion authority 없음 | q가 작은 complete circuit의 final state만 | dense reference, search/optimization, overlap 계산 | prefix-safe/production row로 오표기하면 즉시 KILL |

각 scheme은 selection/sort/RDM/codec/temporary support/publication/conversion을
timed scope와 peak에 포함한다. 한 scheme이 같은 achieved fidelity에서 speed와
peak 모두 지면 KILL한다.

A1은 별도 exact sparse engine이고 A2는 budgeted engine의 exact control이다.
따라서 A1↔A2는 implementation 전체가 다른 **whole-engine comparison**일 뿐
approximation machinery의 causal overhead가 아니다. 같은 engine의
A2→A3는 같은 engine에서 controller+selection+shadow restoration이 추가된
charged path를 비교하지만 allocator/cache/overlap과 측정 잡음 때문에
순수 controller overhead나 수학적 upper bound로 부르지 않는다. A3→A4는
correctness replay에서 첫 admission보다 **앞선** post-gate raw-state prefix와
첫 receipt 수치·selected-ID 집합이 모두 같을 때만 local contrast다. admission이
없으면 `not_exercised`이며 일치 성공으로 세지 않는다. 첫 실제 deletion 뒤
full-run 차이는 서로 다른 downstream trajectory의 whole-policy effect다.

causal join은 tolerance만으로 닫지 않는다. correctness replay에서 A2와 모든
A3의 canonical raw-state digest가 **매 gate** 같아야 하며 final-state digest도
같아야 한다. A3/A4의 첫 admitted selection은 receipt identity와 mass뿐 아니라
삭제 대상으로 선택한 sorted logical-block ID 집합의 count와 SHA-256 digest가
같아야 한다. 동일 removed mass나 fidelity/debit만으로는 equal-mass tie의 다른
선택을 구별할 수 없으므로 shared selection 증거로 인정하지 않는다.
selection binding digest는 receipt coordinate/policy와 selected-ID 집합을
묶으며 receipt의 mass/debit 전체를 한 digest에 넣었다고 주장하지 않는다.
processor가 canonical receipt 수치와 coordinate-bound selection을 각각
검증한다.

### 8.2 Approximation allocation

비교 순서:

1. fixed value threshold
2. fixed global \(k\)
3. measured retained-mass \(k_F\)
4. block/subtile/amplitude granularity
5. uniform per-gate debit
6. gate/epoch-aware debit
7. online benefit/debit allocation
8. small-q prefix-safe offline knapsack
9. small-q final-only oracle

unitary \(U\)의 모든 column은 norm 1이므로 WINA식
\(|\psi_i|\|U_{:,i}\|_2\)는 \(|\psi_i|\)로 퇴화한다. state-global fidelity의
semantic saliency는 removed mass다. gate-aware score가 추가할 수 있는 것은
그 mass를 버려 앞으로 피할 orbit, byte, allocation과 conversion 비용뿐이다.

### 8.3 Numeric approximate KEEP/KILL gates

모든 threshold는 production config에 결과를 보기 전에 봉인한다.

필수 correctness:

- dense-oracle scope에서 achieved target violation 0
- prefix ledger/serialized endpoint/receipt-chain violation 0
- false-zero 0
- Born TV와 normalized observable bound violation 0
- five-tier 모두 보고; f90-only 승리를 high-fidelity claim으로 금지

scheme KEEP 조건은 held-out natural workload와 같은 achieved-\(F\) 비교에서
다음 중 하나다.

1. paired speedup 95% CI lower bound ≥1.05이고 peak-memory regression ≤5%, 또는
2. peak-memory reduction 95% CI lower bound ≥10%이고 time overhead ≤5%.

동시에 adverse family의 time overhead가 10%를 넘으면 auto exclusion rule을
추가하거나 scheme을 KILL한다. transform/select/convert를 timer/peak에서 빼야
통과하는 scheme은 자동 KILL이다.

### 8.4 Ledger tightness, receipt, witness microbenchmarks

RC5/RC6/RC9는 macro frontier의 부록 숫자가 아니라 독립 causal experiment다.

- **tightness:** gate prefix마다 serialized cumulative bound, dense replay의
  achieved trace distance, slack, budget utilization을 join한다. opportunity,
  static/preflight veto, mass-measured veto, commit을 하나의 flow denominator로
  기록한다. final-only/offline oracle는 upper bound일 뿐 production row가 아니다.
- **receipt A/B:** 동일 state와 selected-ID에서 receipt off는 state를
  publish하지 않는 measurement-only control이어야 한다. mass scan, select,
  directed rounding, host/device scalar, append, transaction commit, rollback을
  분리하고 frequency를 1/2/4/8/16 gate 및 natural opportunity trace로 sweep한다.
- **witness A/B:** no-fault on/off overhead와 ID/payload/bitmap/generation
  corruption을 주입한다. false positive/negative, injection→detection,
  detection→abort, commit-before-detection 여부를 P50/P99/CDF로 보고한다.

receipt와 witness 비용은 CP9 production time/peak에도 다시 포함한다.
median ≤5%, P99 ≤10%가 아니면 `low overhead` 표현을 삭제한다. witness가
commit 전에 fault를 잡지 못하거나 ledger bound violation이 한 건이라도
있으면 해당 mainline mode를 KILL하고 원인을 고칠 때까지 frontier를 재실행한다.

---

## 9. CP8 — Jetson calibration contract

### 9.1 Environment

- Jetson MAXN, CPU/GPU/EMC fixed clocks, fan/thermal/throttle telemetry
- CUDA/compiler/cuQuantum/CUB/CMake/Ninja/binary/config/source hash
- root 권한 없이 versioned non-root cuQuantum prefix
- clock/telemetry/source-cleanliness gap은 `exploratory`
- password와 credential은 문서, source, script, config, command artifact에
  기록하지 않는다.

### 9.2 Calibration domain

evaluation과 disjoint한 circuit family/seed로 다음 table을 만든다.

- q: 18, 20, 22, 24, 26; q28은 preflight 후 optional
- precision: FP32/FP64
- block bits: screening 뒤 최소 3개
- gate: diagonal, monomial, internal/external 1-target, controlled, 2-target
- \(\rho_b\): 1.5625, 3.125, 6.25, 12.5, 25, 50, 100%
- \(\rho_{\mathrm{in}}\): low/mid/high
- \(\rho_o,\chi\), \(k_F/K_F\), remaining horizon
- cold/warm allocator, known-finite/runtime-scan precondition
- original/wire/physical layout

Jetson table을 A100에 복사하지 않는다. table lookup key가 하나라도 OOD이면
generic exact/dense로 fail closed한다.

### 9.3 Cost-only predictor contract

predictor는 zero/nonzero나 삭제 mask가 아니라 다음 epoch의
\(\rho_o,\chi,\kappa_F\), selection cost, avoided time/byte, conversion cost를
예측한다. 권한은 `attempt / decline / prefetch / reserve / backend proposal`
뿐이다. actual mass + ledger만 deletion을 commit한다.

dataset split:

1. train: calibration family/seed/q signature
2. calibration: disjoint seed와 thermal block; conformal/uncertainty fit
3. validation: disjoint circuits from same registered domain
4. OOD: unseen q, block size, gate mixture, density transition, workload family,
   clock/platform shift
5. test: production evaluation family; model freeze 뒤 한 번만 사용

기록 metric:

- survivor/orbit-density MAE와 calibrated interval coverage/width
- net saved-time/byte sign accuracy, Brier score 또는 calibration error
- selector median/P99 latency와 total overhead
- OOD AUROC/AUPRC, registered OOD recall, fallback rate
- best fixed 및 offline oracle 대비 median/P95 regret
- wrong-attempt cost와 wrong-decline missed opportunity

numeric admission:

- 95% prediction interval empirical coverage ≥95% on calibration/validation
- registered dangerous OOD recall와 exact/dense fallback =100%
- selector median overhead ≤2%, P99 overhead ≤5% of gate/epoch time
- attempt는 conservative lower confidence bound of net saving \(>0\)일 때만
- uncertainty interval이 0을 가로지르면 decline/fallback

learned predictor가 lookup/analytic model보다 controller gate를 개선하지 못하면
KILL하고 table controller를 사용한다.

### 9.4 Block-geometry autotuning

block bits \(b\)는 sparse format 상수가 아니라 platform/gate/density별 선택이다.
calibration에는 최소 3개 \(b\)를 넣고 production test와 circuit family,
seed, thermal block을 분리한다. 각 \(b\)에 대해 payload utilization,
\(\rho_{\mathrm{in}}\), orbit launch, candidate expansion, directory/bitmap,
scan/sort/compaction, current와 transactional peak를 모두 기록한다.

autotuner는 `argmin` training cell을 test에 복사하지 않는다. held-out에서
oracle-best \(b\) 대비

\[
\mathrm{regret}_b =
\frac{T_{\mathrm{chosen}}-T_{\mathrm{oracle}}}
     {T_{\mathrm{oracle}}}
\]

의 median/P95가 5%/10% 이하이고 selector median/P99가 epoch time의 2%/5%
이하일 때만 KEEP한다. memory-constrained mode는 time oracle과 별도이며
transactional peak hard limit 아래에서 time을 최소화한다. 실패하면
platform별 fixed \(b\)를 preregister하고 autotuning contribution을 KILL한다.

---

## 10. CP9 — Jetson five-tier production campaign

### 10.1 Correctness q sweep

| q range | validation |
|---|---|
| q4–q12 | exhaustive small gate/control/zero/nonfinite/adversarial cases |
| q13–q20 | randomized circuits, every-gate CPU dense, final state |
| q21–q24 | registered production circuits, every-gate CPU dense + separate final |
| q25–q26 | final dense + registered checkpoints when runtime permits |
| q27–q30 optional | checkpoint/ledger validation; unavailable overlap은 `not_measured` |

FP32 relative-\(L_2\le10^{-5}\), FP64 \(\le10^{-12}\)다. allocation failure,
stale generation, signed zero, subnormal, NaN/Inf, internal/external/controlled/
2-target arbitrary unitary를 포함한다.

### 10.2 Workloads

favorable:

- affine/reversible basis-state
- GHZ, W
- fixed-Hamming/number-conserving
- sparse imported non-stabilizer

transitional:

- heavy-tail monomial/mixing
- local mixing + long monomial epoch
- tunable support-growth
- sparse-to-dense transition

adverse:

- QFT, Grover, QAOA
- random/supremacy
- dense Ising/brickwork

QASMBench/SupermarQ family를 사용하되 favorable만 고르지 않는다. Clifford/
reversible에는 stabilizer/DD scoped baseline을 별도로 붙인다.

### 10.3 Baseline fairness

모든 성능 비교는 다음을 만족해야 한다.

- 동일 circuit digest, initial state, precision, gate semantics와 output contract
- 같은 GPU clock/thermal qualification과 pair-contiguous randomized order
- strongest validated cuStateVec 및 custom dense 중 빠른 same-scope denominator
- timed record에서 trace/verification/export off
- transform/planner/selection/conversion/restore를 해당 scheme time에 포함
- warm/cold allocator를 섞지 않고 각각 표기
- 같은 CUDA stream/synchronization boundary와 compiler optimization
- sparse specialized monomial path는 cuStateVec뿐 아니라 general exact sparse와
  함께 비교하고 bounded-support mechanism으로 표기
- 외부 system artifact가 없으면 mechanism-matched reimplementation이라고 명시
- 서로 다른 fidelity 정의, gate coverage, timing scope의 published speedup을
  denominator로 재사용 금지

성능 artifact는 서로 바꿔 부를 수 없는 두 시간을 함께 기록한다.

- `charged_gate_path_ns`: backend gate loop + explicit finalization +
  scheme에 필요한 planner/selection/restore preprocessing. Backend
  construction/initialize, process launch, final validation과 record write는 제외한다.
- `process_wall_ns`: sealed runner process launch부터 JSONL write와 정상 종료까지.
  parse, backend construction/initialize, workspace, gate path, record
  materialization/write를 포함한다. correctness replay의 process wall은
  per-gate observer/reference work가 추가되므로 timed record와 성능 비교하지 않는다.

본문의 “end-to-end”는 두 번째 metric에만 사용한다. 첫 번째 metric은
mechanism gate-path speedup으로만 부른다. output을 한 JSON record 안에서
self-time한 값은 record write 완료를 포함할 수 없으므로 process parent의
monotonic clock을 authority로 사용하고, child elapsed와 별도 필드·scope로
봉인한다.

timed run과 correctness replay는 동일 state-evolution policy digest와
observer-neutral receipt/counter를 join하지만 correctness observer가 추가된
별도 deterministic replay다. timed trajectory의 raw state나 selected-ID를
직접 증명했다고 쓰지 않는다. paper-promoted accuracy linkage에는 charged
device-side selection commitment 또는 별도 determinism proof가 필요하다.

`peak_allocated_bytes` raw 값은 backend가 추적하는 explicit state,
payload/metadata/workspace/transactional peak일 뿐 CUDA context, driver,
library 내부 allocator, process RSS와 system memory를 포함하지 않는다.
processed 필드는 `backend_reported_peak_allocated_bytes`로 부르고, 총 GPU
memory 절감 claim에는 `cudaMemGetInfo`/NVML/process telemetry를 별도 join한다.

### 10.4 Statistical contract

screening:

- 10 warm-up + 30 measured, 명백한 loser만 제거

production:

- 10 warm-up + 100 measured
- 5 independent circuit seeds × 5 thermal blocks crossed
- block/seed가 추론 단위이며 gate 반복을 independent sample로 세지 않음
- paired geometric mean, hierarchical/crossed bootstrap 95% CI
- family와 전체를 모두 보고 negative cell을 보존

scheme-isolation smoke는 variant 수와 같은 \(11\times11\) 한 개의
position-balanced square(총 121 launches, variant마다 각 실행 위치를 정확히
한 번 점유)만 사용한다. 각 variant \(s\)의 primary speedup은 A0의 11개
latency와 \(s\)의 11개 latency로 계산한 marginal
\(\exp(\overline{\log T_{A0}}-\overline{\log T_s})\) 하나다. variant별
P50/P90 latency는 기술 통계일 뿐이며 한 square에서 P90 speedup이나 bootstrap
CI를 만들지 않는다. cyclic square는 launch position만 balance하고 predecessor
cache/thermal carry-over는 balance하지 않으므로 smoke에는
`first_order_carryover_balanced=false`, `statistical_inference=false`를
기록한다. 통계적 추론에는 Williams/carry-over-balanced order와 독립
seed/thermal block별 complete square 반복이 필요하다.

tail:

- P50/P99는 production에서 report 가능
- P99.9 headline은 survivor cell당 최소 10,000 timed observation의 별도
  preregistered tail run에서만 claim-promoted
- 그보다 적은 P99.9는 descriptive/artifact-only로 표시

여러 scheme/tier의 확인적 pairwise test를 할 때 Holm correction과 adjusted
\(p\), CI/effect size를 함께 보고한다. 통계적 유의성만으로 1.05× KEEP gate를
대체하지 않는다.

### 10.5 두 필수 production slice

1. q22/FP64/\(b=8\) heavy-tail-monomial
2. q18/FP64/\(b=8\) natural favorable/transitional/adverse suite

각 slice는 A0/A1/A2/A3/A4를 최소 공통 variant로 포함하고, 구현 완료된
A5–A10은 scheme-isolated row로만 추가한다. 각 circuit/seed에서 exact,
F99.99/F99/F95/F90을 같은 thermal block 안에 배치한다.

필수 output:

- target/achieved fidelity와 prefix receipt
- \(k_F,K_F\), retained support, density/orbit/lifetime AUC
- iso-fidelity time/peak-memory frontier
- iso-memory achieved fidelity
- Born TV, normalized \(Z\), normalized Hamming error
- per-stage time, payload/metadata/DRAM byte
- backend-reported peak와 total GPU/process/system memory accounting levels
- exact/no-delete/scheme/controller causal isolation

### 10.6 Post-projection regrowth surface

accuracy tier 하나의 final point만으로 projection이 compute를 얼마나 오래
줄였는지 설명하지 않는다. A4의 각 destructive receipt 직후를 origin으로 잡고,
뒤따르는 gate를 Section 6.2의 `diagonal`, `signed-monomial/permutation`,
`block-internal`, `controlled split`, `external-1-target`,
`external-2-target`, `interference-heavy` class로 tag한다. horizon
\(h\in\{1,2,4,8,16\}\), 다음 projection, dense fallback까지 다음을 기록한다.

\[
R_b(h)=\frac{A_{g+h}^{\mathrm{A4}}}
             {\max(1,A_{g^+}^{\mathrm{A4}})},\qquad
S_o(h)=1-\frac{O_{g+h}^{\mathrm{A4}}}
                 {\max(1,O_{g+h}^{\mathrm{A3}})}.
\]

\(R_b\)는 projection 뒤 active-block regrowth, \(S_o\)는 paired no-delete
trajectory 대비 avoided-orbit fraction이다. amplitude/subtile/block support,
\(\rho_b,\rho_a,\rho_{\mathrm{in}},\rho_o,\chi\), payload/DRAM byte에도 같은
curve를 남긴다. `saved_orbit_lifetime`은 \(S_o>0\)가 연속 유지된 gate 수,
`density_crossing_gate`는 calibrated sparse/dense crossover를 처음 넘은
gate다.

필수 acceptance:

- tier `exact`, F99.99, F99, F95, F90 × pre-projection density bin × next-gate
  class의 density–fidelity surface를 만들고 빈 cell은 0이 아니라
  `not_measured`/`no_receipt`로 표시한다.
- A3와 A4가 같은 pre-projection state/policy digest를 가진 첫 admission까지의
  비교만 local publication causal contrast다. 첫 실제 deletion 뒤 전체
  A4–A3 차이는 downstream policy-trajectory effect로 별도 표기한다.
- control value, internal/external target, 1/2-target, diagonal/monomial/mixing을
  합치지 않고 receipt count와 circuit/seed coverage를 공개한다.
- per-class support-regrowth P50/P99, saved-orbit lifetime, avoided byte,
  achieved fidelity/Born TV를 join한다. gate 하나의 일시적 support 감소를
  지속 compute saving으로 부르지 않는다.
- high-mixing class가 calibrated horizon 안에 이득을 지우면 controller의
  class-transition exclusion rule을 추가한다. 제외 후에도 Section 8.3의
  same-\(F\) KEEP gate를 못 넘으면 해당 projection scheme을 KILL한다.

**현재 C9 상태는 pre-mass-trace q22-config와 natural-config q8 smoke 두 개가
sealed PASS인 것뿐이다.** 두 artifact를 current mass schema로 재해석하지
않는다. clean SHA에서 current-schema q22-config q8와 natural-config q10
smoke를 reseal하고, 이후 q22와 q18 natural production artifact가 모두
artifact-qualified되어
scheme-isolated summary가 생기기 전에는 C9를 PASS로 바꾸거나 paper headline을
갱신하지 않는다.

---

## 11. CP10 — Joint controller

### 11.1 Legal decision

입력:

- gate algebra/locality/control과 mass-stability epoch
- \(\rho_a,\rho_b,\rho_{\mathrm{in}},\rho_o,\chi,\kappa_F\)
- certificate coverage/frame depth
- recent time/byte/high-water
- remaining prefix-safe budget/horizon
- platform calibration domain/OOD

출력:

- exact frame/block sparse
- legal approximate scheme의 `attempt`
- dense conversion
- prefetch/reserve/layout proposal

predictor/controller는 state 삭제 권한이 없다.

### 11.2 Cost gate

scheme \(s\)는 conservative uncertainty \(U_s\)를 포함해

\[
T_{\mathrm{select}}^{(s)}+T_{\mathrm{publish}}^{(s)}
+T_{\mathrm{convert}}^{(s)}+U_s
<
\sum_{j=g+1}^{g+H}
\left(\widehat T_j^{\mathrm{without}\ s}
-\widehat T_j^{\mathrm{with}\ s}\right)
\]

일 때만 attempt한다. dense switch도 같은 horizon inequality, hysteresis와
minimum residence를 사용한다. v1은 sparse→dense one-way다.

### 11.3 Numeric controller gate

held-out production workload에서:

- approximate target/ledger/observable violation 0
- exact mode semantic/state digest change 0
- registered OOD fallback coverage 100%
- selector median/P99 overhead ≤2%/5%
- best fixed legal policy 대비 paired GM speedup 95% CI lower bound ≥1.05,
  또는 같은 time에서 peak reduction lower bound ≥10%
- best fixed 대비 median regret ≤5%, P95 regret ≤10%
- adverse family end-to-end overhead ≤10%
- offline oracle gap, conversion count/byte, wrong-attempt/decline cost 공개

못 넘으면 learned joint controller는 KILL하고 best fixed/table policy를
paper system으로 사용한다. controller가 없어도 A0–A4 scheme frontier는
독립 contribution으로 유지할 수 있다.

---

## 12. CP11 — Paper artifact freeze

pipeline:

```text
raw JSONL
  → hash-sealed inventory + SHA-256 manifest
  → same-run fail-closed processed JSON/CSV validation
  → portable same-run summary integrity manifest (`*.sha256.json`)
  → separate-process independent verifier (production promotion only)
  → generated TeX macros/PGFPlots
  → externally retained claim manifest/anchor
  → paper PDF
```

같은 runner가 쓰는 summary sidecar는 독립 검증이나 외부 anchor가 아니다.
`independent_validation=false`, `external_anchor_present=false`를 명시하고
summary, raw manifest, raw-hash manifest의 상대경로·크기·SHA-256만 보존한다.
별도 verifier와 불변 저장소에 claim manifest를 적재하기 전에는
`same-run integrity` 이상의 표현을 사용하지 않는다.

claim manifest는 문장/표/그림마다 다음을 가진다.

- claim text와 scope
- evidence level (`exploratory`, `artifact_qualified`, `claim_promoted`)
- raw/processed hash
- denominator와 timing scope
- accuracy semantics (`exact`, `prefix_safe`, `final_only`)
- measured/model/extrapolated
- known negative cell/limitation

### 12.1 PreviousPapers evaluation grammar와 RQ figure ledger

`paper/PreviousPapers/icdcs/4.Evaluation.tex`와
`paper/PreviousPapers/sigmetrics/4.Evaluation.tex`의 시각 문법을 따른다.
setup/baseline을 먼저 고정하고, 각 empirical question 바로 뒤에 수치 기반
figure를 둔 다음 mechanism, negative condition, answer로 닫는다. table만 있는
RQ는 FAIL이다.

| RQ | 현재/필수 graph | reference line과 evidence boundary |
|---|---|---|
| RQ1 correctness | exact FP32/FP64 error + F99.99/F99/F95/F90 observed infidelity 대 ceiling | tier ceiling; exact false-zero/witness는 caption; legacy tier는 exploratory |
| RQ2 density/crossover | runtime/current/transactional peak의 common dense/sparse benefit 대 \(\rho_b\); 후속 \(b\)/coverage panel | 1× parity, runtime CI; C8 planner-off path isolation 표기 |
| RQ3 workload utility | runtime + dense/sparse peak/persistent benefit; production 뒤 achieved-\(F\)–time–memory Pareto로 교체 | 1× parity; planner-off exact와 pending trace-v2를 분리 |
| RQ4 AI transfer | support/direct publication + reordering execution-only 대 charged result | 1× parity; R3/R5 future series 금지, unlocked C5 exploratory 표기 |
| RQ5 controller | favorable/adverse/stress ratio; 후속 held-out regret/OOD/fallback | 1× parity; current one-seed HOLD를 promotion으로 보이지 않음 |

모든 plot point는 generated macro/CSV와 raw/processed hash로 역추적 가능해야
한다. hand-entered measured coordinate, future/unimplemented line, 빈 cell을 0으로
표시하는 행위는 금지한다. caption은 evidence level, hardware/q/precision,
timing denominator, CI 또는 `descriptive only`, known limitation을 포함한다.
`tests/unit/test_evaluation_figure_coverage.py`가 RQ1–RQ5 각각
`Question → \input{figures/...} → Answer` 순서를 검사한다. PDF freeze에는
page별 raster render, 8pt/grayscale/marker-shape/label collision audit를
추가한다.

paper acceptance:

- `make -C paper check`
- undefined citation/reference, duplicate label, overfull box 0
- US Letter, embedded font, 본문 12 pages 이하
- reference를 임의 축소하지 않은 template 10pt/12pt leading; 현재 draft는
  본문 12 pages + reference 4 pages로 strict build PASS
- figure text 8pt 이상, grayscale/readability audit
- intro capability table와 A–D design narrative 일치
- primary-source citation과 immutable LaTeX citation 보존
- placeholder speedup/fidelity/Perlmutter point 0
- C9 legacy retained-mass plot을 scheme-isolated production frontier로 교체
- artifact-qualified path-isolation과 claim-promoted full-system 결과를 시각적으로
  구분
- RQ1–RQ5 각각 data-backed graph와 automated coverage test PASS
- fresh-clone artifact bundle에서 paper figure와 hash 재생성

---

## 13. OrbitScale J0–J5 — certified support lifecycle

### 13.1 Ownership과 상태 machine

OrbitSparse만 amplitude support, gate semantics, exact witness, sparse generation,
publication의 authority다. OrbitScale residency layer는 committed generation
옆에 붙으며 semantic state를 대신 publish하지 않는다.

```text
SparseSupportDirectory
  BlockKey  = {logical_block_id, semantic_generation}
  Presence  = AbsentExactZero | Present | InFlight
  Metadata  = {owner, payload_version, certificate, checksum,
               dirty, pin, residency, last_use, next_use_hint}

TieredBlockStore
  Jetson     = DeviceResident | HostPinnedOrManaged | LocalNVMe
  Perlmutter = HBM | HostDRAM | Lustre
  API        = Stage | Prefetch | Evict | Commit | Recover

TransferEngine
  prepare -> transfer -> checksum/validate -> publish residency version
          -> retire old copy

DenseBackend
  custom_dense_cuda | direct_cuStateVec |
  cuStateVec_Ex(capability-gated) |
  ScaleQsimDenseAdapter(Perlmutter-only)
```

semantic generation과 residency version은 다른 counter다. transfer completion은
residency metadata만 바꾸며 gate generation을 advance하지 않는다.
candidate payload는 witness, directory validation, semantic publication이
끝날 때까지 pinned다. 다음은 즉시 fatal/rollback 대상이다.

- absent directory entry를 lower-tier cache miss와 혼동
- miss에서 zero-filled payload 생성
- `InFlight` candidate eviction
- stale/duplicate completion의 version publish
- checksum/owner/generation이 다른 payload의 promotion
- transfer success를 semantic commit으로 기록

Jetson의 device와 host는 물리적으로 같은 SoC DRAM이므로
`DeviceResident`/`HostPinnedOrManaged`는 **logical residency class**다.
Jetson 결과를 HBM–DRAM tiering, PCIe transfer, GDS result라고 부르지 않는다.

### 13.2 Reference provenance와 adapter boundary

- OrbitSparse: sole semantic authority; packed payload, active ID, directory,
  phase frame, witness, generation, publication을 재사용
- AURORA-Q: ownership/residency 분리, async staging, admission/eviction,
  double buffering, telemetry의 policy/data-plane reference만 사용
- ScaleQsim: Perlmutter dense distributed/topology reference와 future narrow
  `DenseBackend` adapter만 사용

Qsim fork, AURORA-Q의 fixed dense-subset ownership, hard-coded topology/path,
storage miss→zero behavior, ScaleQsim의 rank-0 broadcast/static dense
partitioning을 복사하지 않는다. reference repository commit, license, 읽은
file, 가져온 concept, copied code `none`을 provenance note에 기록한다.

### 13.3 Platform capability contract

`Capability` record는 architecture, OS, CUDA, cuQuantum/cuStateVec, memory
model, MPI ABI, P2P, storage/filesystem, topology, build/source fingerprint를
가진다.

| preset | architecture | CUDA/cuQuantum | MPI | 허용 scope |
|---|---|---|---|---|
| `jetson-thor` | ARM64/SBSA, `sm_110` | CUDA 13, validated SDK 26.06/cuStateVec 1.14 exact pin | OFF | single-process logical residency |
| `perlmutter-a100` | x86_64, `sm_80` | site-matched pinned modules | capability-gated Cray MPICH | HBM/DRAM/Lustre + distributed |

repository의 `CMakePresets.json`은 두 이름을 실제 configure/build/test
preset으로 제공한다. 2026-07-27 `jetson-thor` preset은 이 장비에서 CUDA
13.0.48, `sm_110`, cuQuantum 26.06/cuStateVec 1.14 root로 configure/build되고
55/55 CTest를 통과했다. `perlmutter-a100`은 로컬에서 schema/list만
검증했으며 MPI와 cuStateVec Ex를 지원한다고 주장하지 않는다. preset은
architecture와 build option을 고정할 뿐 실제 SDK/ABI를 스스로 증명하지
않으므로, J0 PASS에는 version/hash/MPI capability probe와 fail-closed
machine-readable record가 여전히 필요하다.

source IR, circuit trace, correctness vector, trace schema와 certificate는
portable하다. binary, calibration, preset, threshold는 platform-specific다.
cuStateVec direct API는 dense exact oracle/fallback이다. Ex는 dense
multi-device/process fallback이며 sparse store가 아니다. MVP sparse→dense는
canonical wire order, versioned one-way transaction이다. Ex bundled MPI ABI가
site MPI와 다르면 custom communicator adapter를 구현하고, silent
single-process fallback을 금지한다.

### 13.4 J0–J5 phase gates

| Phase | 구현/실험 | PASS gate와 stop condition |
|---|---|---|
| J0 architecture first | `docs/orbitscale-architecture.md`, provenance note, capability/preset schema | ownership/state machine/recovery invariant review PASS; 기존 claim 변경 없음 |
| J1 trace-only | active density/lifetime/churn/reuse distance/orbit size/anticipated stage byte/conversion/support expansion/planner overhead; `--virtual-device-block-cap` | persistent-sparse, sparse→dense, adverse held-out trace에서 staging+metadata를 상각할 reproducible opportunity law. 없으면 J2 STOP |
| J2 exact logical residency | DeviceResident↔HostPinnedOrManaged, CUDA event ordering, prepare/publish/retire | stale/duplicate/failed promote-demote/checksum/rollback fault tests + false-zero 0 |
| J3 local NVMe | `{state UUID,generation,block ID,length,checksum,version}` record; async I/O는 J2 뒤 | reopen/recover/partial commit PASS; byte/op/queue/stall report. Nsight 없이 GDS/overlap claim 금지 |
| J4 semantic controller | exact-no-tier, LFU, reuse-score, support-aware, cuStateVec fallback | keep/prefetch/demote/evict/sparse/densify 전 비용 charge; held-out oracle regret와 adverse dense fallback |
| J5 Jetson qualification | CPU/custom dense/cuStateVec/sparse differential + migration/fault + fresh artifact | false-zero 0, canonical densify PASS, opportunity law 재현, adverse silent regression 0, platform/build/source/version/policy/timer/memory/transfer/correctness complete |

J1은 payload를 움직이지 않는다. virtual cap 아래에서 policy가 예상한
stage/evict byte, stall lower bound, metadata와 support lifetime을 계산하고
capacity sweep을 그린다. locality/lifetime이 transfer와 metadata를 상각하지
못하면 positive system을 만들려고 eviction을 구현하지 않고 음성 결과와
STOP decision을 남긴다.

J4는 approximation/fidelity deletion을 사용하지 않는다. lower tier eviction은
payload를 보존하는 exact residency action이다. CP6–CP10 code가 같은 binary에
남아도 OrbitScale experiment config는 deliberate deletion을 disable하고
receipt count 0을 검증한다.

### 13.5 OrbitScale evaluation graph contract

fresh J5 전에는 아래 panel에 수치를 넣지 않는다.

1. support density/lifetime/churn/reuse-distance CDF와 virtual-cap opportunity
2. policy별 runtime–logical residency current/peak–stage byte Pareto
3. avoided zero-block payload/cache/storage operations와 nonzero eviction byte
4. metadata/transfer/checksum/commit/fallback breakdown, P50/P99 epoch latency
5. oracle regret, OOD/adverse densification, fault detection/recovery latency

각 figure는 `AbsentExactZero`, `Present lower-tier`, `InFlight`를 다른 색과
marker로 표시한다. “avoided zero byte”와 “evicted present byte”를 하나의
compression/savings 수치로 합치지 않는다.

---

## 14. CP12 — Perlmutter promotion

### 14.1 Promotion precondition

CP1–CP4 local correctness/observability와 CP9 두 production slice가 닫히기 전에는
OrbitSparse accuracy-track Perlmutter claim을 시작하지 않는다. OrbitScale은
J5와 mandatory RC1–RC3/RC7–RC9/RC11–RC12가 별도로 PASS해야 PM0에 진입한다.
account, QOS, constraint, scratch는 environment variable로 받고 절대경로로
하드코딩하지 않는다.

### 14.2 A100 재calibration

Jetson의 density threshold, block size, controller coefficient를 복사하지 않는다.
Perlmutter A100에서 다음 순서로 새 table을 만든다.

1. software/MPI/cuQuantum/compiler/env manifest
2. 1 GPU exact correctness와 Jetson circuit digest replay
3. A100 block-size/gate-signature/density/precision calibration
4. dense cuStateVec와 sparse crossover
5. HBM current/peak, CUDA pool, profiler DRAM byte accounting
6. predictor uncertainty와 OOD 재calibration

Jetson과 A100의 방향이 같은지 비교하되 absolute speedup 재현을 요구하거나
가정하지 않는다.

### 14.3 PM0–PM6 scaling ladder

| PM | 단계 | dense/lifecycle baseline | 필수 gate |
|---|---|---|---|
| PM0 | local eligibility | Jetson exact/no-tier | J5, required RC, artifact candidate PASS; 아니면 allocation 금지 |
| PM1 | 1×A100 | direct cuStateVec, exact sparse/no-tier | `sm_80` clean manifest, small-q replay, A100-only \(b\)/density/gate calibration; false-zero 0 |
| PM2 | 2/4-rank semantic preflight | cuStateVec Ex + custom exact | cross-shard target/control, generation-bound directory route, retry/fault; distributed approximation은 global rounded receipt 전까지 disabled |
| PM3 | 1 node / 4 GPU | cuStateVec Ex, ScaleQsim dense, static sparse tier | rank당 GPU 1, strong efficiency ≥60%, correctness 0 violation |
| PM4 | 4 node / 16 GPU | + topology-blind/full support policy | efficiency ≥50%, bitmap/payload/MPI/sync/imbalance accounting complete |
| PM5 | 16 node / 64 GPU | + AURORA-like LFU/reuse when reproducible | efficiency ≥40%, adverse overhead ≤15%, correctness/retry violation 0 |
| PM6 | 256 GPU optional | validated PM5 set | PM5 PASS와 preregistered allocation/statistics 필요 |

strong efficiency는 같은 circuit과 validated \(p_0\)에 대해
\(E(p;p_0)=T(p_0)p_0/(T(p)p)\)로 고정한다. \(p_0\)에 문제 자체가 들어가지
않으면 strong scaling이라 부르지 않고 capacity/weak scaling으로 분리한다.
fixed-circuit strong scaling, GPU당 amplitude를 일정하게 하는 weak/capacity
scaling, independent-case throughput을 서로 다른 plot과 denominator로
보고한다.

효율 기준은 해당 단계 직전의 validated baseline과 single-circuit strong scaling에
적용한다. independent-case throughput은 별도 plot과 denominator로 보고한다.
gate 미달이면 다음 규모를 **KILL**하고 원인을 payload imbalance, bitmap summary,
MPI latency/bandwidth, conversion, HBM pressure로 분해한다.

분산 설계:

- rank당 GPU 1개, rank-local bitmap/active-ID가 정본
- global target gate는 partner bitmap summary를 먼저 교환
- 필요한 active payload만 CUDA-aware Cray MPICH로 전송
- global affected-index broadcast와 rank-0 full-directory broadcast 금지
- compute/communication overlap과 temporary receive peak를 계측
- topology/GPU count마다 controller를 재calibration
- HBM/host DRAM/Lustre에서 absent zero block의 transfer/read/write 0을 별도 검증
- PM plot: strong/weak scaling, sparse-vs-dense network byte,
  compute/MPI/stage/checksum/commit breakdown, HBM current/peak, imbalance와
  P99 gate epoch
- NVMe/Lustre store는 분산 compute와 분리된 optional branch이며 storage
  claim이 없으면 exact distributed compute row를 막지 않음

---

## 15. 즉시 실행 순서

1. **DONE at clean baseline `da18381`:** trace-v2 receipt와 q≤24
   every-gate/final-state correctness path를 봉인했다.
2. **DONE, pre-mass-trace smoke only:** q22 config의 q8 trace-v2 six-variant
   smoke를 검증했다.
3. **DONE, pre-mass-trace smoke only:** natural config의 q8 trace-v2 three-workload
   six-variant smoke를 별도 directory에서 완료했고 summary endpoint,
   normalized observable bound, sealed manifest를 재검증했다.
4. **DONE at clean `e2d5c499`:** mass-concentration runner, validator,
   processor와 timed-absence/correctness-schema/cross-variant tests를 통과했다.
5. **DONE at clean `e2d5c499`:** q22-config q8 one-block schema smoke와
   natural-config q10 four-block mass-curve smoke를 새 directory에 봉인했다.
   independent verify/summary, hardware, source, six-variant digest/boundary
   agreement가 PASS했고 paper promotion은 false다.
6. **DONE locally, clean seal OPEN:** A2 exact/no-delete, A3 F-tier/no-delete,
   A4 retained-mass를 같은 binary에 구현했다. A2/A3 every-gate raw digest,
   A3/A4 pre-admission state prefix·receipt·selected-ID join, intrinsic-reference
   density/realized density 분리, failure/fidelity/timing/verification-state/final
   density alias fail-closed와 11×11 estimator validator가 local tests를
   통과했다. dirty-tree attestation probe에서 공격형 Python test 44개,
   fresh CUDA/cuQuantum CTest 55/55(no skip), A0–A4 timed/correctness 실제
   schema record 22/22를 통과했지만 이는 clean-source evidence가 아니다.
   이제 같은 계약을 새 clean SHA에서 봉인한다.
7. q22 every-gate CPU replay의 실제 operational cost를 측정해 production wall-time
   budget과 telemetry monitoring interval을 고정한다.
8. A2/A3 isolation과 cost gate를 통과한 그 clean SHA에서
   q22 heavy-tail production을 실행한다.
9. 같은 SHA에서 q18 natural favorable/transitional/adverse production을 실행한다.
   구현되지 않은 A5–A10을 현재 frontier처럼 보이지 않게 유지한다.
10. processed artifact에 \(k_F/K_F\), density/orbit/lifetime AUC, full memory
   accounting이 없으면 CP3/CP9를 닫지 않고 schema를 새 clean campaign 전에
   고친다.
11. CP9 뒤 analytic/table controller를 best fixed와 비교한다. numeric gate를
   넘기 전 learned predictor를 headline에 넣지 않는다.
12. promoted result만 paper plot/table/claim manifest에 연결하고 전체
    build/test/visual/citation/secret audit를 다시 수행한다.
13. **OrbitScale J0:** architecture/provenance/capability/preset contract를
    source edit보다 먼저 봉인한다.
14. **OrbitScale J1:** virtual capacity trace로 support lifetime/churn/reuse와
    anticipated transfer byte를 측정한다. opportunity law가 없으면 J2를 STOP한다.
15. J1이 PASS한 경우에만 J2 logical residency와 fault-injected transaction을
    구현하고, 그 뒤에만 J3 NVMe를 연다.
16. J4 policy는 exact-no-tier/LFU/reuse/static/support-aware/dense fallback/trace
    oracle를 같은 cost scope에서 비교한다. approximation은 disable한다.
17. J5 fresh Jetson artifact가 exact/fault/opportunity/adverse gate를 모두 닫은
    뒤에만 OrbitScale PM1 1-GPU A100 recalibration을 시작한다.
18. OrbitSparse accuracy track은 별도로 CP9/CP10/CP11-R를 닫은 뒤에만
    Perlmutter accuracy experiment를 연다.

sealed q10 build는 기존 CMake cache를 재사용하지 않는다. repository `build/`
아래 존재하지 않는 새 directory만 받아 explicit Ninja/Release/CUDA
architecture 110/CUDA+cuQuantum/tests+benchmarks ON으로 configure하고, cuStateVec
root는 CMake가 실제 읽는 `CUSTATEVEC_ROOT` 또는 `CUQUANTUM_ROOT` 환경
변수로 받는다. CMake/CTest/Ninja,
C++/NVCC/host compiler, linker/ar/ranlib, Python, Git, pkg-config, ripgrep,
`ldd`는 절대경로와 file hash/version을 build 전후에 고정한다. 부모 환경은
상속하지 않고 CXX/CUDA/linker flags, launcher, toolchain file, IPO/LTO를
명시적으로 pin/disable한다.

모든 target build 뒤 preregistered name-set digest와 정확히 일치하는 55개
CTest를 실행한다. JUnit의 failures/errors/skipped/disabled가 모두 0이고
모든 testcase가 `status=run`이어야 한다. configure/build/inventory/CTest의
stdout·stderr 원문, CMake cache, JUnit, build attestation을 raw
`attested-inputs/build-evidence/`에 read-only로 복사한다. 이 build directory가
이미 존재하거나 cache/도구/환경/test inventory가 다르면 campaign을
시작하지 않는다.

각 child는 secret 없는 최소 runtime environment만 받고 command/environment
digest를 process-wall evidence에 결합한다. 실행할 descriptor에 대해 `ldd`가
보고한 ELF loader의 direct+transitive `DT_NEEDED` closure와 interpreter를
start/end에 path/size/SHA로 비교한다. 이는 `dlopen`으로 불러오는 CUDA driver,
kernel/firmware/device state를 포함하지 않으므로 “complete runtime image가
pin되었다”고 주장하지 않는다.

---

## 16. 보안과 claim boundary

- complex64 dense state는 40 qubit 8 TiB, 50 qubit 8 PiB이며 complex128은
  두 배다.
- 50-qubit 달성, I/O 90% 감소, 특정 speedup, multi-node efficiency는 측정 전
  가설이다.
- password/credential은 이 문서, source, script, config, shell history용
  command, artifact에 기록하지 않는다.
- local seal은 read-only copy, `O_NOFOLLOW`, retained file descriptor,
  path/inode/size/SHA-256 재검사로 accidental mutation과 pathname replacement를
  탐지한다. 같은 Unix 사용자가 실행 중 열린 inode의 bytes를 고의로
  덮어쓰는 공격까지 막는 cryptographic immutability는 주장하지 않는다.
- 공개 전 secret scan을 실행하고 발견된 credential은 교체한다.
- source가 없는 AURORA-Q component를 직접 통합했다고 주장하지 않는다.
- oFFN full text에서 검증하지 못한 세부를 추론으로 채우지 않는다.
- exact zero suppression을 payload deduplication으로 부르지 않는다.
- C8 planner-off external-RZ result를 planner-on full system이나 natural
  workload 결과로 부르지 않는다.
- current C9 q8 smoke를 production, Pareto frontier 또는 paper-promoted
  accuracy result로 부르지 않는다.
- measured, modelled, extrapolated result를 한 curve에서 명확히 구분한다.
