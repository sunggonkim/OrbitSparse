# sparseQ 연구·구현 계획 — Jetson-first accuracy-budgeted sparse simulation

> 기준일: 2026-07-26  
> 문서 역할: 구현, 실험, 논문 claim을 묶는 단일 checkpoint 계약  
> 로컬 우선순위: Jetson AGX Thor에서 작은 회로를 dense oracle과 끝까지 대조  
> 장기 우선순위: 로컬 gate 통과 후에만 Perlmutter와 storage/distributed 확장  
> 공개 명칭: `sparseQ`는 기존 SparQ/SparQSim과 충돌하므로 내부 codename이다.

## 0. 이번 재설계의 결론

연구 질문을 exact-only와 approximate 후속 연구로 갈라놓지 않는다. 하나의
systems research program 안에서 다음 다섯 계약을 같은 회로, 같은 Jetson,
같은 timing scope로 비교한다.

| Contract | 의미 | deliberate deletion | canonical acceptance |
|---|---|---:|---|
| `exact` | exact-zero와 증명된 permutation/frame만 사용 | 0 | false-zero 0, dense differential 통과 |
| `f9999` | squared state fidelity 최소 0.9999 | budgeted | achieved \(F\ge0.9999\) |
| `f99` | squared state fidelity 최소 0.99 | budgeted | achieved \(F\ge0.99\) |
| `f95` | squared state fidelity 최소 0.95 | budgeted | achieved \(F\ge0.95\) |
| `f90` | squared state fidelity 최소 0.90 | budgeted | achieved \(F\ge0.90\) |

`99.99% accuracy`처럼 metric을 생략한 표현은 쓰지 않는다. 위 표의 수치는
정규화한 pure-state squared overlap

\[
F(\psi,\widehat\psi)=
\frac{|\langle\psi|\widehat\psi\rangle|^2}
{\|\psi\|_2^2\|\widehat\psi\|_2^2}
\]

를 뜻한다. sampling distribution, observable, energy, success probability는
별도 metric이다. requested target은 결과가 아니며, 모든 plot과 표는
**achieved fidelity**를 사용한다.

당면 목표는 “가장 큰 qubit”이나 “항상 가장 빠른 sparse simulator”가 아니다.
Jetson에서 다음을 재현 가능하게 밝히는 것이 목표다.

1. 어떤 gate 의미와 density에서 exact 연산·payload를 실제로 생략할 수 있는가.
2. exact만으로 이득이 안 나는 구간에서 작은 norm mass를 버리면 compute와
   memory가 얼마나 더 줄어드는가.
3. `exact`, 0.9999, 0.99, 0.95, 0.90의 각 지점에서 어떤 scheme이 Pareto-optimal인가.
4. wire/gate/block/basis 재배열이 sparsity lifetime과 GPU regularity를 얼마나
   바꾸며, 그 변환 비용을 포함해도 이득인가.
5. density, gate algebra, target locality와 남은 fidelity budget을 함께 보는
   controller가 fixed policy와 offline oracle 사이 어디에 위치하는가.

현재 근거는 이 연구가 필요하다는 사실을 이미 보여준다. legacy q22 FP32
`X` microbenchmark는 active-block density 1.5625%에서 P50 geometric mean
1.831×였지만 empirical P99는 0.956×였고, 6.25%에서는 P50 0.576×로
역전됐다. 한 b12/t11 cell의 보간 crossover는 5.17%였다. 같은 저밀도에서
persistent requested memory는 dense 대비 63.0×, transactional peak까지
포함하면 21.1× 작았다. 그러나 qualified q18 end-to-end campaign에서는
평균 block density가 0.3906%인 reversible workload도 0.387×로 느렸다.
density 하나만으로 성능을 설명할 수 없으며 gate class, target placement,
candidate expansion, metadata, compaction과 publication을 같이 봐야 한다.

현재 qualified 200-record campaign은 planner-off/trace-off다. hybrid median
1.469×는 사전 등록한 1.5× gate에 미달했고 reversible/QFT/adverse는 각각
0.387×/0.344×/0.162×였다. 따라서 이는 production planner의 성공 결과가
아니라 재설계의 출발점이다. approximate tier의 measured 결과는 아직 0개다.

### 0.1 네 문장 paper contract

1. **Problem.** Dense state-vector simulation은 sparse interval에서도 모든
   amplitude를 저장하고 읽으며, 기존 sparse path는 density가 높아지거나
   metadata가 커지면 dense보다 느리고 peak memory도 커질 수 있다.
2. **Gap.** AI의 activation-zero prediction과 matrix reordering은 유용한
   systems idea지만, unitary gate는 zero input에 mass를 만들고 nonzero
   input을 상쇄할 수 있어 predictor 하나로 quantum state를 지울 수 없다.
3. **Idea.** sparseQ는 exact certificate, actual-value classification,
   composable approximation receipt, cost-only prediction을 권한별로 분리하고,
   gate-semantic reordering과 여러 sparse scheme을 density/fidelity controller
   아래 결합한다.
4. **Evidence.** Jetson dense oracle로 exact와 네 fidelity tier를 검증하고,
   achieved-fidelity/iso-memory Pareto frontier, density trace, payload byte,
   peak memory, end-to-end time과 controller regret를 같은 artifact pipeline으로
   보고한다.

### 0.2 방어할 수 있는 강점

다음 넓은 표현은 사용하지 않는다.

- 최초 sparse quantum simulator
- 최초 GPU zero-amplitude pruning
- 최초 gate reordering, sparse/dense selection 또는 activation predictor
- 최초 basis-adaptive/top-\(k\)/lossy quantum simulation
- 최초 affine/phase/permutation frame

방어할 후보는 다음 교집합이다.

> 같은 GPU block-state substrate에서 exact-zero certificate부터 네
> fidelity-budget tier까지를 동일 회로·density trace로 비교하고,
> AI에서 가져온 grouping/reordering/prediction을 quantum gate-orbit 권한에
> 맞게 제한하며, planner/transform/compaction/verification 비용을 포함한
> density–fidelity Pareto frontier와 adaptive strategy regret를 제시한다.

exact affine–phase coordinate frame과 transactional sparse generation은
이 portfolio의 exact anchor다. novelty는 algebra 자체가 아니라 arbitrary
imported block-sparse GPU payload를 stationary하게 두는 조건과 measured
payload/time effect가 strong baseline을 이길 때만 성립한다.

## 1. 정확성, density, 권한 계약

### 1.1 Exact invariant

- prune 단위는 개별 amplitude나 현재 zero block 하나가 아니라 target bit가
  연결하는 전체 1–2 qubit gate orbit이다.
- 모든 input block이 exact zero일 때만 orbit을 실행 전 생략한다.
- `+0`과 `-0`만 zero다. subnormal, `NaN`, `Inf`는 active다.
- matrix/gate metadata가 unknown, stale, nonfinite 또는 unsupported이면
  generic complete-orbit path로 widen한다.
- output block은 실제 payload의 exact `IsNonzero` reduction 뒤에만 reclaim한다.
- structural certificate가 false-zero를 한 번이라도 만들면 correctness failure다.
- exact는 intentional approximation이 없다는 뜻이며 FP32/FP64 bitwise
  재현성을 자동으로 뜻하지 않는다.

### 1.2 Approximation receipt와 누적 budget

정규화한 state에서 projection이 squared norm mass \(\delta_i\)를 제거하고
renormalize하면 그 한 단계의 squared fidelity는 \(1-\delta_i\)다. pure-state
trace distance의 triangle inequality와 unitary invariance를 이용해 다음
conservative ledger를 사용한다.

\[
\sqrt{1-F_{\text{final}}}\le
\sum_i\sqrt{\delta_i}.
\]

따라서 contract별 총 debit 상한은 다음과 같다.

| Contract | \(F_{\min}\) | \(\sqrt{1-F_{\min}}\) |
|---|---:|---:|
| `f9999` | 0.9999 | 0.0100 |
| `f99` | 0.9900 | 0.1000 |
| `f95` | 0.9500 | 0.2236 |
| `f90` | 0.9000 | 0.3162 |

모든 destructive operation은 다음 receipt를 publish 전에 만든다.

```text
ApproximationReceipt {
  contract_id
  pre_generation
  candidate_generation
  method
  pre_norm
  removed_squared_mass
  local_overlap
  local_fidelity
  distance_debit
  cumulative_debit_before
  cumulative_debit_after
  target_fidelity
  verifier_status
}
```

- predictor가 예상한 zero나 predicted norm은 receipt가 아니다.
- 실제 candidate value에서 mass/error를 계산해야 한다.
- budget이 부족하면 threshold를 낮추거나 exact candidate를 유지한다.
- generation, state와 ledger는 한 transaction으로 publish한다.
- rollback은 last verified state와 그 ledger를 함께 복구한다.
- basis transform을 완전하게 표현하고 future gate를 conjugate하면 transform
  자체는 exact일 수 있다. truncation/quantization에서만 debit한다.
- lossy codec은 pre/post decoded state의 local error를 별도 receipt로 만든다.
- 큰 회로에서 dense overlap을 계산할 수 없으면 ledger bound 또는 calibrated
  estimator라고 표시한다. 이를 measured fidelity나 guarantee라고 부르지 않는다.

문헌 숫자는 정의를 정규화한 뒤에만 비교한다. TruSTS/BASS/Qrack 계열은
squared overlap을 쓰지만 AALC/SC19/BMQSim 일부 식은 unsquared overlap을
“fidelity”라고 부른다. Ferreira의 retained probability mass, Maestro의
backend acceptance, chemistry energy convergence도 final-state fidelity와
같지 않다. raw schema는 `overlap_abs`와 `fidelity_squared`를 둘 다 기록한다.

### 1.3 세 density와 candidate expansion

한 density로 sparse 효과를 설명하지 않는다.

\[
\rho_b=A/L,\qquad
\rho_a=\mathrm{nnz}(\psi)/2^n,\qquad
\rho_{\mathrm{in}}=\rho_a/\rho_b.
\]

- \(\rho_b\): active block density. persistent block payload와 active-ID가
  주로 이 값에 비례한다.
- \(\rho_a\): amplitude density. per-amplitude/top-\(k\) scheme의 실제 support다.
- \(\rho_{\mathrm{in}}\): active block 안 occupancy. block 내부 zero 낭비와
  block-size 선택을 설명한다.
- candidate expansion \(\chi=C/A\): 한 gate가 active block 하나당 얼마나
  많은 candidate를 만드는지 나타낸다.

이상적 payload work만 보면 internal gate는 대략
\(\rho_b 2^n\) amplitude를 읽는다. external one-target/two-target gate는
dedup 전 각각 최대 \(2A/4A\) candidate를 만들 수 있다. 실제 비용은

\[
T_{\text{sparse}} =
T_{\text{plan}}+
T_{\text{join/orbit}}+
T_{\text{payload}}+
T_{\text{classify}}+
T_{\text{compact}}+
T_{\text{allocate}}+
T_{\text{convert}}.
\]

메모리도 두 축으로 고정한다.

- persistent: active payload + IDs + inverse + phase/frame + controller state
- peak: persistent + candidates + sort/select + scan + duplicate reduction +
  next inverse + basis/codec workspace + allocator physical residency

zero block 미할당은 persistent memory를 줄이지만 candidate expansion 때문에
peak가 dense를 넘을 수 있다. “memory saving”은 persistent와 peak를 항상
함께 제시한다.

### 1.4 Gate-semantic taxonomy

| Gate/placement | support effect | exact strategy | approximate opportunity |
|---|---|---|---|
| diagonal | support 보존 | phase metadata 또는 active payload only | codec/quantization만 별도 |
| signed monomial/permutation | support cardinality 보존 | wire/block map, affine–phase epoch | 보통 pruning 불필요 |
| internal mixing | block count 보존 가능, 내부 occupancy 증가 | active block kernel | intra-block top-\(k\), block norm |
| external 1-target mixing | block 수 최대 2× | complete 2-block orbit | low-mass block pruning |
| external 2-target mixing | block 수 최대 4× | complete 4-block orbit | top-\(k\)/mass budget 중요 |
| controlled gate | control locality에 따라 block split | block-uniform proof 또는 widen | branch별 budget |
| interference-heavy | zero 생성 가능 | post-gate actual classifier | predictor는 candidate ranking만 |
| unknown/nonfinite | proof 없음 | generic/dense | approximate mode도 fail-closed |

AI의 ReLU는 negative scalar를 many-to-one으로 zero화한다. unitary orbit은
injective하고 complex cancellation을 포함한다. 따라서 SnaPEA/SparseInfer식
sign predictor를 quantum semantic skip에 직접 적용하지 않는다.

### 1.5 권한 분리

| Component | 볼 수 있는 것 | 허용 권한 | 금지 |
|---|---|---|---|
| `SupportCertificate` | gate matrix structure, controls, complete orbit support | exact skip, metadata-only transition | 추측으로 zero publish |
| exact post-gate classifier | 실제 candidate payload | exact reclaim | tolerance zero |
| nonzero witness | generation-bound 실제 offset | proven-active classification elision | zero 판정 |
| `ApproximationVerifier` | 실제 norm/error와 contract ledger | budgeted deletion/codec publish | budget 초과 |
| `CostPredictor` | density, gate class, history, hardware | prefetch, reserve, ordering, scheme/backend proposal | state 삭제 |
| controller | proof, receipt, measured cost | legal option 중 선택/fallback | authority 우회 |

adversarial test는 predictor를 all-zero/all-active/random/OOD로 강제해도 exact
mode의 state/support/sample digest가 같고 path/time/allocation만 달라지는지 본다.

## 2. AI와 quantum 선행연구에서 채택할 것

primary-source cutoff와 접근 상태는
[`paper/literature-ledger.md`](paper/literature-ledger.md)에 기록한다. 현재
bounded registry는 research work 61편, vendor baseline 1개, patent disclosure
3개다. 이는 “웹 전체 조사 완료”가 아니라 named seed와 한정된 snowball의
재현 가능한 checkpoint다.

### 2.1 AI sparse-computation transfer

| AI work family | 확인된 idea | sparseQ 적용 | exact authority |
|---|---|---|---|
| Cnvlutin/SCNN/NullHop | known-zero bitmap, packed payload, zero work 제거 | exact bitmap + compact GPU payload | certificate/observed zero에만 있음 |
| EIE/Gist/cDMA | compressed lifetime, transfer 절감, decode 비용 | persistent/peak/codec/I/O 비용 분리 | encoded exact zero만 |
| SnaPEA exact | proof-carrying sign bound | gate structural proof hierarchy | quantum-specific proof 필요 |
| SnaPEA predictive/ZAP/SeerNet | cheap shadow prediction | cost proposal, verification order | 없음 |
| Spartan | density monitor, format conversion, sparse/dense crossover | per-gate density calibration과 conversion gate | observed zero만; FP16 payload path는 approximate |
| ExTensor/SIGMA/SpArch/GAMMA | sparse join, merge locality, irregular reduction | sorted active-ID orbit join, duplicate reduction | 실제 index에만 |
| PowerInfer | hot/cold placement, async prediction, heterogeneous paths | hot gate/layout cache, async metadata prep | 없음 |
| SparseInfer | packed sign predictor, tunable conservativeness | cheap cost shadow/negative control | 없음; semantic skip은 approximate |
| Grasp | magnitude group와 outlier-aware predictor | block/group feature, irregular cleanup | 없음 |
| oFFN | FFN row/column static reorder, activity/outlier clustering, hot/cold path | qubit/index/block layout과 regular/irregular CUDA split | 일관된 permutation만 exact |
| R-Sparse | sparse/low-rank per-layer recipe | gate/phase별 scheme recipe의 평가 형식 | tiny full-rank unitary에 low-rank residual을 직접 적용하지 않음 |
| WiSparse | saliency와 mixed-granularity sparsity allocation | uniform threshold 대신 gate/phase-sensitive budget allocation | 없음 |
| SVD contextual predictor | calibrated low-rank activation prediction | predictor latency/OOD/held-out violation audit | statistical prediction은 exact proof가 아님 |
| DAC'26 moderate sparse GPU | regular sparse core + irregular residual, density crossover | moderate density의 regular CUDA core/cleanup 분리 | pruning이 만든 sparsity는 approximate |
| Sparse Tensor Core | deliberate structured pruning + hardware | later approximate operator baseline | state exactness 없음 |

사용자가 제시한
[oFFN](https://doi.org/10.1145/3779212.3790194)은 ASPLOS 2026 논문이다.
공식 metadata/프로그램/기관 설명으로 row/column static reordering,
activity/outlier clustering, hot/cold execution과 batch 변화 대응을 확인했다.
이 환경에서는 ACM full text가 access-control로 열리지 않았고 공개 author
PDF/artifact도 찾지 못했다. 따라서 세부 layout, restore, metadata와 compaction
비용은 `not_verified`로 남긴다.

추가 recent delta는
[R-Sparse](https://arxiv.org/abs/2504.19449),
[WiSparse](https://arxiv.org/html/2602.14452),
[SVD contextual predictors](https://arxiv.org/html/2603.14110),
[moderately unstructured sparse GPU kernels](https://arxiv.org/abs/2607.08786)다.
이들은 sensitivity-aware budget, predictor calibration, regular core +
irregular residual과 moderate-density crossover를 강화하지만 모두
quantum exact deletion authority와는 무관하다.

quantum에 옮길 핵심은 “gate matrix를 AI weight matrix처럼 reorder”가 아니다.
1–2 target gate matrix는 2×2/4×4로 작다. 옮길 대상은 다음이다.

1. logical qubit → state-index bit의 static placement
2. proof-valid gate scheduling과 monomial epoch grouping
3. logical block ID → physical slot ordering
4. regular dense/subtile path와 irregular sparse cleanup 분리
5. density union, prediction overhead와 conversion break-even 측정

### 2.2 Direct quantum baselines

| Work | 이미 차지한 scope | sparseQ 비교 축 |
|---|---|---|
| Jaques–Häner, qblaze | exact sparse arrays, phase/permutation queue, sampled cost policy | same-GPU queue/flush/materialization |
| Q-GPU | GPU zero chunk, qubit involvement, gate reorder, compression | runtime block support와 planner cost |
| GraFeyn | exact parallel sparse/hybrid simulation과 density crossover | common circuit의 end-to-end time/memory |
| SparQSim/QPlayer | realized/nonzero sparse state | representation and gate coverage |
| affine tracker, Maestro | support/backend prediction | cost-only selector regret |
| cuStateVec | dense GPU matrix/permutation/distributed baseline | fastest dense denominator |
| AALC, SC19 compression, BMQSim | lossy state compression | iso-fidelity/iso-memory codec cost |
| Ferreira, TruSTS | top-\(k\), retained mass, sparse tensor | sort/temporary support/achieved fidelity |
| BASS | local basis adaptation + top-\(k\) | RDM/basis/gate-conjugation cost |
| Qrack SDRP | approximate representation switching | fidelity and conversion baseline |
| Sparse VQE/SWCS | cutoff/energy-oriented chemistry sparse states | task metric, not generic fidelity |

### 2.3 Scheme portfolio

| ID | Scheme | Contract | expected saving | mandatory cost |
|---|---|---|---|---|
| S0 | dense custom/cuStateVec | exact | baseline | full payload |
| S1 | exact complete-orbit zero skip | exact | compute + persistent payload | orbit join, metadata |
| S2 | exact monomial frame/queue | exact | payload pass 제거/지연 | proof, frame boundary |
| S3 | exact wire/gate/block reorder | exact | locality, longer sparse epoch | planner, transpose/restore |
| S4 | exact sparse + dense fallback | exact | adverse loss 제한 | conversion + regret |
| S5 | block-norm pruning | fidelity tiers | block payload와 future orbit 제거 | norm scan, conservative budget |
| S6 | amplitude/block top-\(k\) or retained mass | fidelity tiers | 더 높은 sparsity | selection, sort, duplicate sum |
| S7 | basis-adaptive top-\(k\) | fidelity tiers | fixed basis보다 support 집중 | RDM, basis update, conjugation |
| S8 | lossy block codec | fidelity tiers | memory/I/O | encode/decode, error receipt |
| S9 | joint controller | all | Pareto path 선택 | feature, policy, OOD, conversion |

2:4 Tensor Core state sparsity는 초기 mainline이 아니다. 2×2/4×4 gate matrix와
unstructured runtime state support에 바로 맞지 않으며 deliberate structure
creation이 필요하다. S5–S9를 닫은 뒤 별도 checkpoint에서만 검토한다.

## 3. Quantum-specific reordering strategy

### 3.1 Exact static qubit placement

block bits가 \(b\)일 때 planner는 circuit DAG와 calibration table을 보고
logical qubit을 state-index bit에 배치한다.

- mixing frequency가 높고 support를 늘리는 target은 가능하면 block 내부 bit에 둔다.
- signed-monomial/diagonal target은 block 외부 bit에 두어 metadata epoch를
  길게 만들 수 있다.
- control은 block-uniform proof가 가능하도록 target/control locality를 같이 본다.
- initial state와 final observable/sample bit mapping을 같은 permutation으로
  변환해 semantics를 보존한다.

objective는 단순 external-gate 수가 아니다.

\[
\min_\pi \left[
\sum_g \widehat T(
\text{algebra}_g,\text{locality}_\pi(g),\widehat\rho_g,\chi_g)
+C_{\text{initial map}}+C_{\text{final inverse}}
\right].
\]

greedy, simulated annealing/beam search, ILP-small-circuit oracle를 비교한다.
offline oracle는 upper bound이며 runtime policy 결과로 쓰지 않는다.

### 3.2 Proof-valid gate scheduling

- circuit dependency DAG에서 commuting/independent gate만 reorder한다.
- original, Q-GPU-style delayed-involvement greedy, qblaze queue,
  monomial-epoch greedy, density-lookahead, offline oracle를 비교한다.
- gate order 변화가 FP reduction order를 바꾸면 semantic exactness와 bitwise
  reproducibility를 따로 보고한다.
- scheduler가 만든 순서는 dense oracle와 full-state differential을 통과해야 한다.
- scheduling time과 circuit preprocessing memory를 end-to-end에 포함한다.

### 3.3 Block/physical layout

- logical ID order와 physical slot order는 분리한다.
- support semantics를 바꾸지 않는 physical compaction/reorder로 coalescing,
  sorted join과 warp balance를 개선한다.
- reorder 전후 payload byte, index build, cache hit, indirect lookup과
  materialization 횟수를 측정한다.
- arbitrary value-sorted state permutation은 gate locality를 파괴할 수 있으므로
  mainline에서 금지한다. inverse gate operator까지 유지하고 net time이
  입증되는 별도 experiment에서만 허용한다.

### 3.4 Basis adaptation

full local-basis change와 conjugated gate execution 자체는 exact하게 표현할 수
있지만, sparsity 이득은 보통 truncation과 결합할 때 생긴다.

- BASS-style one-qubit RDM basis
- fixed computational basis
- periodic basis update
- opportunity-triggered basis update
- offline best-basis oracle

를 비교한다. RDM, eigendecomposition, gate conjugation, transformed matrix
classification, top-\(k\), inverse basis와 checkpoint 비용을 모두 charge한다.
같은 target \(F\)에서 fixed-basis pruning보다 이기지 못하면 S7을 제거한다.

## 4. Architecture와 interface

저장소 구조는 단순하게 유지한다.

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

storage/distributed directory는 M2/M3를 실제 시작할 때만 추가한다. 빈 계층을
미리 늘리지 않는다.

### 4.1 IR와 backend

`Circuit`/`Gate`는 row-major complex 2×2 또는 4×4 matrix, ordered target,
positive/negative control, precision, digest를 가진다. v1은 unitary state-vector,
final export와 sampling만 지원한다. noise와 mid-circuit measurement는 제외한다.

공통 backend:

```text
initialize
import_state
apply_gate
finalize
sample
export_state
stats
```

구현/계획 backend:

- `cpu_reference`
- `dense_cuda`
- `dense_cuquantum`
- `block_sparse_exact`
- `block_sparse_budgeted`
- `auto`

approximate backend는 exact backend의 flag 하나가 아니다. contract, receipt,
result schema와 failure code가 분리된다.

### 4.2 CLI

```text
sparseq-run \
  --circuit <file> \
  --backend cpu_reference|dense_cuda|dense_cuquantum|block_sparse|auto \
  --accuracy exact|f9999|f99|f95|f90 \
  --strategy fixed|portfolio \
  --transform none|wire|schedule|block|basis \
  --precision fp32|fp64 \
  --platform <profile> \
  --output <jsonl>
```

`--accuracy` 생략 시 exact다. approximate result를 exact 파일로 append하지 않는다.

### 4.3 JSONL evidence schema

공통:

- schema version, contract ID, circuit/state digest, seed, Git SHA
- hardware, clocks/thermal, CUDA/cuQuantum/MPI, compiler/build flags
- backend/strategy/transform, timing scope, run role
- terminal status, error/fallback reason

density:

- per-gate \(\rho_a,\rho_b,\rho_{\mathrm{in}}\)
- active/candidate/survivor block, \(\chi=C/A\)
- orbit eligible/skipped, certificate coverage

cost:

- planner/predictor/orbit/payload/classifier/compaction/conversion time
- host wall, device event, P50/P99/P99.9
- logical payload/metadata bytes and profiler-observed DRAM bytes
- persistent requested, transient requested, allocator/process physical peak
- I/O/MPI bytes는 해당 stage에서만

accuracy:

- target and achieved squared fidelity
- absolute overlap, relative \(L_2\), norm drift
- removed squared mass, local/cumulative distance debit
- total variation, Hellinger, observable/energy/success error
- exact structural false-zero counter

authority:

- `certificate`, `actual_exact`, `approximation_receipt`, `cost_only`
- proposal source와 semantic commit source를 따로 기록

### 4.4 Timing roles

하나의 digest에 세 role을 묶는다.

1. `timed`: trace-off, planner/strategy 고정, latency eligible
2. `correctness_replay`: timer 밖 dense oracle 비교
3. `support_trace_replay`: trace-on, density/candidate/certificate 수집,
   timing ineligible

approximate campaign은 네 번째 `accuracy_checkpoint_replay`를 두어 per-gate
또는 registered interval마다 dense overlap을 계산한다. 이 비용은 simulator
time과 validation time을 분리해 보고한다.

## 5. Jetson experiment contract

### 5.1 Environment

- Jetson MAXN, CPU/GPU/EMC fixed clock, fan/throttle/thermal telemetry
- CUDA/compiler/library version과 binary/config hash
- clock preflight 실패나 telemetry gap은 `exploratory_only`
- cuQuantum은 현재 환경에서 다시 탐색하고, 없으면 CUDA 13/SBSA compatible
  archive를 non-root prefix에 version/hash 고정해 설치한다.
- password/credential은 문서, script, config, artifact에 기록하지 않는다.

### 5.2 Correctness scale

- q4–q20: randomized circuit를 매 gate CPU dense와 비교
- 가능한 q21–q26: registered checkpoint와 final state dense 비교
- q27 이상: local memory가 허용하는 범위에서 final/checkpoint 또는 ledger
  validation; full overlap이 없으면 `estimated`, `bounded`, `not_measured` 중 하나
- FP32 relative \(L_2\le10^{-5}\), FP64 \(\le10^{-12}\)
- exact: norm/fidelity + structural false-zero 0
- approximate: achieved \(F\) target, budget violation 0, observable/sampling metric
- `NaN`/`Inf`/signed-zero/subnormal, internal/external/mixed targets, controls,
  1–2 target arbitrary unitary, allocation failure, stale generation 포함

### 5.3 Workloads

favorable:

- reversible basis-state
- GHZ, W
- fixed-Hamming-weight/number-conserving
- sparse imported non-stabilizer state
- chemistry sparse VQE fixture

transitional:

- local mixing + long monomial epoch
- basis-dependent brickwork
- tunable support-growth synthetic circuit
- sparse-to-dense phase transition

adverse:

- QFT
- Grover
- QAOA
- random/supremacy
- dense Ising/brickwork

QASMBench/SupermarQ 회로는 standard family로 쓰되 favorable만 선택하지 않는다.
stabilizer/DD가 더 적합한 Clifford/reversible workload에는 그 baseline을 붙인다.

### 5.4 Baselines

- CPU dense oracle
- custom dense CUDA
- dense cuStateVec
- current generic block sparse
- naïve in-kernel zero branch
- Q-GPU-style involvement/reordering
- qblaze-style queue + sampled cost policy
- exact frame on/off and forced materialization
- block-norm/top-\(k\)/retained-mass
- BASS-style basis adaptation
- AALC/SC19/BMQSim-style codec
- fixed sparse, fixed dense, one-way auto, offline oracle
- stabilizer/DD on intended scope

실제 artifact를 재현할 수 없는 baseline은 mechanism-matched reimplementation과
original system result를 구분한다. 서로 다른 timing scope나 fidelity definition을
한 speedup denominator로 섞지 않는다.

### 5.5 Experiment grid와 staged budget

축:

- accuracy: exact, f9999, f99, f95, f90
- precision: FP32, FP64
- block bits: screening 후 최소 3개
- gate: diagonal, monomial, internal/external mixing, controlled, 2-target
- \(\rho_b\): 최소 1.5625, 3.125, 6.25, 12.5, 25, 50, 100%
- \(\rho_{\mathrm{in}}\): low/mid/high
- transform: none/wire/schedule/block/basis
- scheme: S0–S9 중 legal subset
- circuit family/seed

조합 폭발은 세 단계로 제어한다.

1. **screening:** 10 warm-up + 30 sample, 명백한 loser 제거
2. **confirmation:** 10 warm-up + 100 sample, 5 seed × 5 thermal epoch crossed
3. **tail:** survivor만 독립 1,000 sample 또는 budget이 허용하는 사전 등록 수

micro는 P50/P99/P99.9, bandwidth, stage breakdown을 보고한다. macro는 5개
이상 independent circuit instance와 5 thermal epoch crossed bootstrap 95% CI를
사용한다. 한 circuit의 gate 반복을 independent replicate로 세지 않는다.

### 5.6 Primary plots

1. teaser (a) density별 speedup/peak memory, (b) achieved fidelity별 Pareto
2. \(\rho_b\) x축, \(\rho_{\mathrm{in}}\) facet, gate locality curve의 crossover
3. candidate expansion \(\chi\), orbit skip, classifier/compaction breakdown
4. exact vs f9999/f99/f95/f90 iso-fidelity speedup
5. iso-memory achieved fidelity와 observable error
6. original vs wire/gate/block/basis reordering의 sparsity lifetime
7. scheme ablation과 conversion/materialization 비용
8. controller regret/overhead/OOD fallback
9. persistent/peak/process memory와 payload/metadata/DRAM byte

측정하지 않은 fidelity point나 Perlmutter result를 placeholder로 그리지 않는다.

## 6. Master checkpoints

상위 checkpoint가 유일한 실행 순서다. 과거 21개 세부 TODO는 아래 checkpoint의
subtask로 흡수한다.

| CP | 산출물 | 현재 상태 | pass condition | 실패 시 |
|---|---|---|---|---|
| C0 | scope/literature/paper-format freeze | **PARTIAL — FORMAT/BUILD PASS** | paper build, intro table, four-panel overview, 61-work ledger, contract freeze | claim 축소/문헌 갱신 |
| C1 | clean source + reproducible baseline | **BLOCKED** | Git SHA, strict build/tests, env manifest, cuStateVec denominator | 성능 측정 금지 |
| C2 | exact correctness authority | **PARTIAL** | structural false-zero 0, q≤20 exhaustive/randomized differential | mechanism 수정 |
| C3 | density/evidence observability | **PARTIAL** | planner-on digest-matched timed/replay/trace, three densities와 \(\chi\) | 성능 claim 금지 |
| C4 | production exact sparse engine | **PARTIAL** | no \(O(L)\) planner metadata, exact peak accounting, strong baseline | approximate 구현 보류 |
| C5 | exact transformation planner | **PARTIAL** | wire/schedule/block semantics + net-time ablation | losing transform 제거 |
| C6 | approximation contract/ledger | **NOT STARTED** | transactional receipt, conservative bound, dense checkpoint violation 0 | approximate campaign 중단 |
| C7 | approximate scheme portfolio | **NOT STARTED** | S5–S8 isolated correctness/cost tests | loser scheme 제거 |
| C8 | Jetson calibration | **MEASURED EXACT FAIL; REDESIGN** | disjoint calibration table, stable crossover, natural workloads | controller 보류 |
| C9 | fidelity-tier Pareto campaign | **NOT STARTED** | achieved targets + sealed raw/processed/CI | target별 negative result 보고 |
| C10 | joint controller | **PARTIAL exact auto only** | policy overhead/regret/OOD gate | fixed best policy 사용 |
| C11 | paper artifact freeze | **DRAFT — 12-PAGE CHECK PASS** | all claims trace to raw hash, ≤12 pages, visual/citation audit | 미닫힌 claim 삭제 |
| C12 | Perlmutter promotion | **GATED** | local acceptance + 1 GPU reproduction | M2/M3 중단 |

### C0 — Scope, literature, Previous Papers format

완료된 것:

- section별 TeX와 figure source 분리
- ScaleQsim/AURORA-Q의 논리 순서 감사
- Introduction cross-domain comparison table 추가
- AI/quantum Related Work 확장
- four-panel research architecture 추가
- exact/fidelity contract를 Background/Design/Evaluation에 연결
- oFFN/SparseInfer/Grasp와 AALC/SC19/TruSTS/Maestro primary-source delta
- `make -C paper check` 통과: 12 pages, US-Letter, embedded fonts,
  unresolved citation/reference와 overfull box 0
- full PDF page-image visual audit와 four-panel title/layout 교정

남은 pass:

- intro teaser를 최종 measured two-panel figure로 교체
- public system name freeze
- full evaluation 전과 submission 30일 이내 literature refresh

### C1 — Reproducible source and baselines

1. 사용자 remote를 추정하지 않고 local Git을 초기화하고 clean SHA를 만든다.
2. compiler/CUDA/CMake/Ninja/json/CUB/cuQuantum version과 source hash를 봉인한다.
3. Release `-Wall -Wextra -Werror`, CTest, CPU ASan/UBSan,
   CUDA memcheck/initcheck/racecheck/synccheck를 하나의 manifest로 묶는다.
4. cuStateVec backend를 구현하고 CPU/custom dense/full-state differential을
   통과시킨다.
5. qblaze/Q-GPU/codec/basis baseline version과 timing scope를 registry에 고정한다.

### C2 — Exact correctness

1. backend-internal structural false-zero counter 구현
2. support certificate exhaustive mask test
3. one/two-target, all target placements, controls와 nonfinite test
4. frame/queue/materialization/export/sample boundary test
5. pre-publication rollback과 post-publication poisoned-state fault injection
6. auto conversion의 exact digest test

false-zero 1건이면 C3 이후 실험을 중단한다.

### C3 — Density and evidence

1. planner-on을 production default로 고정
2. timed/correctness/support replay를 동일 digest로 join
3. \(\rho_a,\rho_b,\rho_{\mathrm{in}},C/A\) per-gate trace
4. certificate/orbit/candidate/survivor/skip counter
5. logical/requested/physical peak와 DRAM byte
6. trace-on overhead를 timing result에서 분리

### C4 — Production exact engine

1. canonical owner atomic append를 deterministic owner-flag/scan/scatter로 교체
2. active-ID sorted inverse의 모든 runtime path에서 \(O(L)\) directory 제거
3. reusable candidate/sort/scan workspace와 physical pool residency 계측
4. fused exact any-nonzero classifier와 actual-value nonzero witness 비교
5. q62/b12/A=1→2→1 capacity smoke
6. internal/external/2-target density crossover 재측정
7. exact favorable 1.5×와 adverse auto overhead 10% gate 재평가

### C5 — Exact transformations

1. static qubit placement greedy/beam/ILP oracle
2. proof-valid DAG scheduler
3. payload-stationary frame/queue/forced materialization
4. physical slot/block order
5. original mapping으로 canonical export
6. preprocessing/restore 포함 end-to-end ablation

transform은 dense oracle를 통과해도 net time 또는 peak memory를 개선하지 못하면
main controller option에서 제거한다.

### C6 — Approximation ledger

1. `AccuracyContract`와 `ApproximationReceipt` type
2. projection/codec local error 계산
3. conservative trace-distance budget
4. state+ledger transactional publish/rollback
5. budget-exhausted exact fallback
6. overlap/squared-overlap/retained-mass schema
7. every-gate q≤20 dense checkpoint validator
8. adversarial debit/stale receipt/fault test

한 target violation이라도 나오면 bound/implementation을 수정한 새 clean
campaign 전까지 approximate performance 숫자를 봉인하지 않는다.

### C7 — Approximate primitives

구현 순서:

1. block \(L_2\)-norm pruning
2. global/segmented top-\(k\)와 retained-mass selection
3. duplicate/collision deterministic reduction
4. basis-adaptive RDM/rotation/conjugation
5. lossless zero suppression + lossy codec baseline

각 scheme은 selection/sort/4k·8k temporary support/RDM/codec workspace까지
peak memory에 넣는다. 같은 target에서 exact 또는 단순 top-\(k\)에 speed/memory
둘 다 지면 제거한다.

### C8 — Calibration

calibration seed/family는 evaluation과 분리한다.

- gate semantic signature
- three densities and candidate expansion
- block size/precision/hardware
- transform/strategy cost
- remaining horizon와 conversion cost

현재 schema-v2 한 gate 1-D density curve와 irreversible dense switch는 partial
구현이다. multi-class table이 learned model보다 먼저다. learned selector는
table을 이긴 뒤에만 유지한다.

### C9 — Fidelity-tier campaign

각 circuit/seed에 대해 exact, f9999, f99, f95, f90을 같은 schedule block에서
실행한다.

- target과 achieved fidelity
- iso-fidelity speedup/memory
- iso-memory fidelity/time
- per-gate budget spending과 sparsity lifetime
- sampling/observable/task metric
- five instance × five thermal epoch crossed CI
- favorable/transitional/adverse 모두

target miss는 실패 cell로 남기고 target 값으로 clamp하지 않는다.

### C10 — Joint controller

입력:

- gate algebra/locality/control
- \(\rho_a,\rho_b,\rho_{\mathrm{in}},C/A\)
- certificate coverage/frame depth
- recent stage time/bytes
- remaining fidelity budget/horizon
- model maturity/OOD

선택:

- exact metadata/frame
- exact block sparse
- S5–S8 한 scheme
- dense
- state conversion

baseline:

- fixed dense
- fixed exact sparse
- best fixed approximate per tier
- one-way threshold table
- qblaze sampled cost
- offline oracle

primary metric은 end-to-end regret, selector overhead, target violation,
conversion count/byte다. OOD에서는 table/dense exact로 fail-closed한다.

### C11 — Paper artifact

모든 숫자는 raw JSONL → immutable manifest/SHA-256 → processed JSON/CSV →
generated TeX/figure → claim manifest의 단방향 pipeline을 따른다.

측정, model, extrapolation을 명시적으로 분리한다. target fidelity, ledger bound,
estimated fidelity, achieved dense-overlap을 혼용하지 않는다.

### C12 — Perlmutter

C1–C11 중 local acceptance에 필요한 row가 닫히기 전에는 실행하지 않는다.

순서:

1. Perlmutter A100 1 GPU에서 Jetson artifact 재현
2. 1 node 4 GPU
3. 4 node 16 GPU
4. 16 node 64 GPU
5. 256 GPU는 64 GPU correctness/scaling gate 통과 시에만

rank당 GPU 1개, rank-local bitmap 정본, bitmap summary 뒤 active payload만
CUDA-aware MPI로 전송한다. dense baseline은 cuStateVec Ex다. account/QOS/
constraint/scratch는 environment variable로 받고 절대경로를 넣지 않는다.

## 7. Paper format — Previous Papers를 따라야 하는 규칙

publisher class는 복사하지 않는다. 현재 USENIX style을 유지하되
`paper/Previous Papers`의 논리·시각 문법을 따른다.

### 7.1 Introduction 순서

1. exact state-vector 필요와 capacity law
2. transient sparsity와 unsafe one-block skip
3. density/gate semantic cost
4. first-page teaser
5. AI + quantum sparse capability table
6. cross-domain semantic gap
7. exact/f9999/f99/f95/f90 contract
8. sparseQ가 다른 정확한 이유
9. 3–4개 design contribution
10. measured/unmeasured boundary

### 7.2 Design figure grammar

four-panel overview와 Design subsection을 1:1로 유지한다.

- A. Accuracy Contract and Sparse State
- B. Gate-Semantic Transformation Planner
- C. Sparse Execution Portfolio
- D. Density- and Accuracy-Aware Controller

각 panel은 zoom figure로 확장한다. 실선은 data, 점선은 proof/control,
검은 원 번호는 procedure 순서다. PowerPoint-only source를 복제하지 않고
TikZ/PGFPlots 또는 versioned plot script로 재생성한다.

### 7.3 Evaluation 순서

1. Hardware/Software
2. Workloads
3. Baselines와 excluded baseline 이유
4. feasibility/capacity boundary
5. correctness와 fidelity
6. end-to-end performance
7. density/accuracy scalability
8. breakdown
9. sensitivity
10. controller regret
11. limitations/negative results

각 subsection은 질문 → 핵심 수치 → baseline 차이 → mechanism 원인 →
반대 조건/한계 순서로 쓴다.

### 7.4 Paper acceptance

- `make -C paper check`
- undefined citation/reference, duplicate label, overfull box 0
- US Letter, embedded font, 12 pages 이내
- figure text 8pt 이상, grayscale/readability audit
- intro table와 overview가 first design narrative와 일치
- 모든 citation command 보존 및 primary source 재검증
- 모든 measured number가 raw hash로 역추적
- placeholder accuracy/speedup/Perlmutter point 0

## 8. Acceptance와 kill gates

### 8.1 Exact gate

- false-zero 0
- FP32/FP64 threshold 통과
- natural favorable workload geometric-mean ≥1.5× versus fastest validated
  same-scope dense baseline
- adverse auto overhead ≤10%
- persistent와 peak memory 모두 보고

현재 exact system은 이 gate에 **FAIL**이다. hybrid 1.469×이고 다른 세 family가
loss이므로 redesign 후 새 held-out run이 필요하다.

### 8.2 Approximate gate

최종 numeric threshold는 C6 구현 전에 config에 preregister하고 결과를 본 뒤
낮추지 않는다. 최소 원칙:

- achieved \(F\) target violation 0 on dense-oracle scope
- ledger bound violation 0
- accuracy target마다 exact/dense와 같은 circuit/time scope
- 한 scheme을 유지하려면 natural workload에서 같은 achieved fidelity의
  다른 scheme보다 speed 또는 peak memory 한 축에서 Pareto improvement
- transform/selection/conversion을 제외하면 자동 탈락
- f90에서만 이기는 scheme을 “high-fidelity” 기여로 쓰지 않음

### 8.3 Controller gate

- fixed best policy 대비 held-out regret와 overhead를 별도 보고
- offline oracle gap 보고
- OOD fallback coverage 100%
- exact mode semantic change 0
- approximate target violation 0

### 8.4 Expansion gate

C8 exact/local acceptance와 C9 tier campaign이 닫히기 전 storage/distributed
implementation을 시작하지 않는다. local negative result는 숨기지 않고
Perlmutter extrapolation을 금지한다.

## 9. 즉시 실행 순서

1. paper와 plan build/audit를 닫아 C0를 완료한다.
2. clean Git/environment/evidence freeze와 cuStateVec baseline으로 C1을 닫는다.
3. structural false-zero counter와 production planner-on으로 C2/C3을 닫는다.
4. reversible slowdown의 stage/DRAM 원인을 수정해 C4 exact gate를 다시 본다.
5. static qubit placement + proof-valid scheduling을 C5로 구현한다.
6. `AccuracyContract`/receipt/ledger를 C6으로 먼저 구현한다.
7. block norm → top-\(k\) → basis → codec 순서로 C7을 구현한다.
8. disjoint calibration C8 뒤에만 full five-tier C9 campaign을 실행한다.
9. fixed policy가 충분히 강한 뒤 C10 controller를 학습/평가한다.
10. C11 paper freeze 뒤 C12 Perlmutter로 승격한다.

## 10. 보안과 claim 경계

- complex64 dense state는 40 qubit 8 TiB, 50 qubit 8 PiB이며 complex128은 두 배다.
- 50-qubit 달성, I/O 90% 감소, 특정 speedup과 multi-node efficiency는
  측정 전 가설이다.
- credential은 문서, source, script, config, shell command artifact에 넣지 않는다.
- 공개 저장소로 나가기 전 secret scan을 실행한다.
- source가 없는 AURORA-Q component를 직접 통합했다고 주장하지 않는다.
- oFFN full text가 검증되지 않은 세부는 논문/plan에서 추론으로 채우지 않는다.
- `sparseQ` 공개 명칭은 name-freeze gate 전까지 사용하지 않는다.
