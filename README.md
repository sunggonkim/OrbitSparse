# sparseQ

`sparseQ`는 NVIDIA Jetson AGX Thor에서 먼저 검증하는 C++20/CUDA exact
block-sparse state-vector simulator다. 현재 구현은 amplitude를 근사적으로
버리지 않는다. gate target들이 만드는 전체 orbit의 입력이 exact zero일
때만 orbit을 생략하고, 영 블록은 persistent state에 할당하지 않는다.

현재 범위는 단일 GPU M1 prototype이다. CPU dense oracle, CPU exact
block-sparse, custom dense CUDA, compact block-sparse CUDA, 그리고 보정표 기반
one-way `auto`/`auto_cuda` backend가 구현되어 있다. cuQuantum, NVMe tiering,
MPI/Perlmutter 실행은 아직 구현하지 않았다.

## 구현된 안전성 경계

- FP32/FP64, 1–2 target, positive/negative controls와 target의 block
  내부·경계·외부 배치를 지원한다.
- `+0`/`-0`만 zero이고, state의 `NaN`/`Inf`와 representable subnormal은
  active로 분류한다. gate matrix 자체는 finite unitary여야 한다.
- CPU/CUDA sparse compaction은 candidate allocation, next-index build와
  validation을 publication 앞에서 끝내고 generation을 한 번에 publish한다.
  pre-publication allocation failure는 이전 logical state를 보존한다.
  deferred metadata의 semantics-preserving materialization은 그보다 먼저
  일어날 수 있다. state semantics가 publication된 뒤 trace/telemetry/CUDA
  오류가 관측되면 backend는 `poisoned` terminal state가 된다. 그 상태에서는
  retry·export·sample을 거부하며, 성공한 `Initialize()` 또는 `ImportState()`만
  명시적 복구 경로다. 이 경계는 deterministic post-publication fault injection으로
  검사한다.
- persistent zero block은 없지만, gate 결과를 판정·압축하는 동안 candidate
  payload와 다음 directory가 transient scratch로 존재할 수 있다.
- CUDA backend는 control descriptor, processed-orbit counter 및 optional
  nonzero counter를 `Initialize()` 때 persistent device scratch로 확보한다.
  따라서 common gate path가 매 invocation마다 `cudaMalloc/cudaFree`를 하지
  않는다. external/mixed gate의 owner-orbit count도 processed-orbit counter를
  host-synchronized phase 경계에서 재사용한 뒤 payload phase 전에 exact zeroing
  한다. 이 scratch는 persistent/peak allocation 회계에 포함되며, exact
  reduction·transactional compaction·allocation-failure rollback을 생략하지
  않는다.
- matrix가 exact signed permutation임을 증명할 수 있는 internal gate는
  `signed_permutation` support certificate로 불필요한 exact-zero reduction과
  compaction 및 packed-payload clone을 생략한다. 각 thread가 disjoint pair/four-
  amplitude orbit을 모두 load한 뒤 store하는 in-place kernel을 사용하며, launch
  뒤 오류는 poisoned-state contract로 격리한다. all-external signed-unit monomial은 amplitude payload를
  건드리지 않고 logical block ID와 exact mod-4 phase metadata로 실행한다.
- deferred metadata는 ordered interpreter와 experimental affine--phase
  compiler를 제공한다. compiler는 gate 이름이 아니라 local truth table을
  재검증해 `|x> -> i^p(x)|Mx xor c>`에 닫힌 action만 합성한다.
  controlled-S와 Fredkin처럼 닫히지 않는 action은 ordered exact path로
  fallback한다. compiler는 `--affine-phase-compiler`로 명시적으로 켜며 현재
  default는 off다.
- external epoch가 만든 block-global phase tag는 block-local H/Rz/general
  one/two-target unitary와 commute한다. target/control이 모두 internal이면
  pending ID+phase program도 flush하지 않는다. external/mixed mixing은 각
  orbit의 첫 active phase를 anchor로 삼고 다른 input의 상대 `±1,±i`를 kernel
  load에 exact sign/component swap으로 fuse한다. generic payload kernel 뒤
  exact-zero compaction은 payload/ID/tag를 함께 보존해 별도 full-payload
  rewrite를 피한다. `--no-block-phase-frame`은 eager materialization
  ablation이다.
- `--active-id-orbit-planner`는 active physical slots에서 canonical orbit
  owner를 열거하는 default-off A/B다. partner lookup은 persistent
  `CudaSortedSparseInverseIndex`의 CUB radix-sort 기반 deterministic
  `(logical,slot)[A]`와 binary search를 사용하며 state generation과 함께
  transactional publish한다. 이 보장은 next-index publication에 한정되며
  전체 `ApplyGate()` 예외 envelope의 strong rollback을 뜻하지 않는다.
  planner-on generic compaction은 candidate logical ID radix sort,
  exact-active flag와 exclusive scan 뒤 payload/phase를 logical-ID 순서로
  gather하고, 검증된 sparse inverse와 함께 publish한다. 이 경로에는
  `next_directory[L]`가 없다. planner-on sparse initialize/import,
  trace-enabled external monomial, point lookup과 metadata publication도
  dense directory를 만들지 않으며 stale directory를 즉시 해제한다. dense
  `ImportState`/`ExportState`와 sparse-to-dense conversion의 `O(N)` 데이터
  이동, planner-off directory 경로는 별도 제한으로 남는다. inverse build는
  persistent arrays와 unsorted inputs/CUB workspace/validation word의 requested
  peak를 회계하지만, CUDA allocator-rounded physical peak와 setup/import scope는
  아직 profiler audit 대상이다. 따라서 아직 end-to-end 대규모 확장 성능을
  주장하지 않는다.
- 각 gate JSON trace는 `support_proof`를 기록한다. microbenchmark의
  `--certified-support off`는 동일 binary에서 generic path를 강제하는
  mechanism ablation이며 production default는 `on`이다.
- `--zero-estimator-shadow`는 allocation-free online logistic estimator를
  켠다. estimator는 generic gate를 실행하기 전에 materialized candidate 집합
  내부의 zero-block 비율을 예측하고, publication 뒤 기존 exact classifier가 만든
  `candidate_blocks`/`active_blocks` 관측으로만 갱신된다. 예측의 authority는
  항상 `cost_only`이며 orbit skip, block allocation/reclaim 또는 publication을
  바꾸지 않는다. signed-monomial certificate 경로는 예측·학습 표본에서
  제외된다. JSONL은 input/candidate/output block 수, prediction/observation,
  count-derived `estimator_model_maturity`, pre-update observation count,
  estimator host time와 run-level prequential MAE/RMSE를 분리해 기록한다.
  candidate-scoped ratio는 global density가 아니며, 각 gate trace의
  `active_block_ratio`/`zero_block_ratio`가 전체 logical-block directory를
  분모로 하는 representation density를 별도로 기록한다. 실제 nonzero 값을 읽는
  one-sided witness와 estimator-driven strategy selection은 아직 구현되지 않았다.
  Run JSON의 `backend_timed_region_scope`는
  `backend_timed_region_ns`가 backend gate/CUDA-event 구간이며 별도
  `zero_estimator_total_elapsed_ns`로 보고하는 estimator host shadow 시간을
  제외한다고 명시한다.
- `scripts/summarize_zero_estimator_sequences.py`는 동일한 persistent circuit의
  estimator off/on JSONL을 pair해 final-state/exact-support digest와 gate별
  support trajectory가 완전히 같은지 fail-closed로 검사한다. 그 뒤에만
  pre-gate global-density 및 model-maturity 구간별 candidate-zero MAE/RMSE와
  직접 계측 host overhead를 낸다. 출력은 항상 exploratory이며 paired wall
  time을 speedup으로 해석하지 않는다.
- `auto` calibration은 precision, qubit/block shape, gate name과 arity,
  ordered target signature, ordered control qubit/value signature, algebra
  class, canonical matrix semantic digest, backend pair, certified-support,
  orbit tracing, deferred epoch, affine compiler,
  block-phase frame, active-ID planner, zero-estimator shadow,
  deferred-action cap 정책, GPU·CUDA·hostname·power
  profile·timing scope와 source-aware build fingerprint를 검증한다. 측정과 실제
  circuit 모두 전체 gate trace capacity를 실행 전에 확보해야 calibration을
  사용할 수 있다. file-loaded production calibration은 schema v2의 완전한 gate
  identity를 요구하며 schema-v1 artifact는 legacy evidence로만 남고 실행은
  fail-closed로 거부된다. CUDA
  sparse→dense 변환은 현재 host staged이며 실패하면 유효한 sparse state를
  유지하고 이후 변환을 중단한다. 현재 auto policy는 하나의 exact semantic gate
  signature에 묶인 1차원 density curve만 사용하고 sparse gate가 끝난 뒤 다음
  gate를 위한 streak를 갱신한다. 여러 signature를 포괄하는
  `GateCostClass` registry, measured-range OOD fallback과 estimator-driven
  policy는 후속 항목이지 현재 구현 주장이 아니다.
- 성공과 runtime validation 실패 모두 machine-readable JSONL 종료 상태를
  기록한다.

## Thor 빌드

Thor의 compute capability를 명시해 CUDA toolkit의 잘못된 기본 arch를 피한다.

```bash
cmake -S . -B build/jetson-sm110 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DSPARSEQ_ENABLE_CUDA=ON \
  -DSPARSEQ_BUILD_TESTS=ON \
  -DSPARSEQ_BUILD_BENCHMARKS=ON
cmake --build build/jetson-sm110 --parallel
ctest --test-dir build/jetson-sm110 --output-on-failure
```

CPU-only build는 `-DSPARSEQ_ENABLE_CUDA=OFF`를 사용한다. custom CUDA backend는
cuQuantum 없이 빌드된다.

## 실행과 전체 로컬 검증

```bash
./build/jetson-sm110/sparseq-run \
  --builtin block-monomial-epoch --qubits 12 --depth 64 --seed 41 \
  --backend block_sparse_cuda --precision fp64 --block-bits 8 \
  --no-trace-orbit-activity --affine-phase-compiler \
  --platform configs/platforms/jetson-thor.json \
  --verify-each-gate --output results.jsonl

SPARSEQ_BUILD_DIR="$PWD/build/jetson-sm110" \
SPARSEQ_POWER_PROFILE='MAXN;clocks=unverified' \
  scripts/run_jetson_validation.sh
```

성능 invocation은 `--no-final-state-evidence --no-verify-final-state`로 timer를
오염시키지 않는다. 별도 correctness replay는
`--final-state-evidence --verify-final-state --verification-backend dense_cuda`를
사용해 timer 종료 뒤 raw/signed-zero-semantic state와 exact-support SHA-256을
기록한다. final export만으로 backend 내부 structural false-zero 사건을
귀속할 수 없으므로 그 counter는 `null/not_measured`이며 tolerance 결과에서
0을 추론하지 않는다.

confirmation campaign은 세 역할을 섞지 않는다. `timed`와
`correctness_replay`는 모두 trace-off라 같은 CUDA fast path를 사용한다.
별도 `support_trace_replay`만 orbit/amplitude trace를 켜 density와 skip
evidence를 만들며, manifest에
`execution_path_equivalent_to_timed=false`와
`timing_claim_eligible=false`를 기록한다.

기본 `--numerical-contract strict`는 FP32/FP64 모두 gate-independent norm
drift 기준을 사용한다. 장회로 screening을 위한 명시적
`--numerical-contract accumulated-v1`은 relative-L2 기준은 그대로 두고,
`gamma_{4g}=4g\epsilon/(1-4g\epsilon)`의 gate-count-aware norm envelope만
기록·적용한다. 이 옵션은 strict claim을 대체하지 않으며 artifact에 policy와
두 tolerance를 남긴다.

전체 script는 strict Release CTest, CPU ASan/UBSan, CUDA
memcheck/initcheck/racecheck/synccheck, 4–20 qubit gate별 CPU differential,
10회 warm-up/100회 측정, raw 요약과 auto calibration 생성을 순서대로 수행한다.
benchmark는 trace capacity를 미리 확보해 `Backend::ApplyGate` wall-time에 host
vector allocation이 섞이지 않게 한다.

## Locked Thor confirmation

성능 campaign은 benchmark 자체를 root로 실행하지 않는다. 이미 인증된 root
shell에서 고정된 두 query만 캡처하고, 이후 runner는 일반 사용자로 sysfs의
current/min/max clock과 passive/critical thermal trip을 200\,ms마다 읽는다.
helper는 임의 command나 password 인자를 받지 않는다.

```bash
sudo -s
jetson_clocks --fan
python3 scripts/capture_jetson_preflight.py \
  --output /tmp/sparseq-jetson-preflight.json
exit

SPARSEQ_CLOCKS_VERIFIED=1 \
python3 scripts/run_paper_a_confirmation.py \
  --config configs/experiments/jetson-paper-a-confirmation.json \
  --build-dir build/jetson-sm110 \
  --clock-preflight /tmp/sparseq-jetson-preflight.json \
  --output-dir data/raw/jetson/paper-a-confirmation/<run-id>
```

현재 Thor contract는 MAXN, fan PWM 255, CPU 2601\,MHz, GPU 1575\,MHz,
EMC 4266\,MHz의 `min=max=current`, 10$^\circ$C 이상의 passive/critical
trip margin, task별 telemetry join, 그리고 15분 이내 preflight를 모두
요구한다. 한 항목이라도 빠지면 성능 측정은 보존하되
`exploratory_only`로 강등한다.

## 2026-07-26 locked current-source 결과

`20260726T-locked-current-source-v1`은 4 family × 5 circuit instance ×
5 thermal epoch × 2 variant의 200 records/100 pairs를 봉인했다. 200개
timer-external dense replay가 통과했고, 285개 telemetry sample 모두
CPU/GPU/EMC clock contract를 만족했으며 throttle event는 0건, 최소 thermal
trip margin은 63.782$^\circ$C였다. crossed instance×epoch bootstrap 결과는
다음과 같다.

| Family | Dense/certificate median | 95% CI |
|---|---:|---:|
| Monomial/local-mixing hybrid | 1.469× | [1.350, 1.555] |
| Reversible | 0.387× | [0.356, 0.439] |
| QFT | 0.344× | [0.334, 0.354] |
| Adverse random | 0.162× | [0.159, 0.165] |

측정 artifact는 `claim_eligible`이지만 system acceptance는 실패했다. 유일한
승리인 hybrid median도 사전 1.5× gate에 못 미치며, 나머지는 dense보다
느리다. 따라서 NVMe/Perlmutter 확장은 보류하고 reversible metadata path,
fused output witness, strong baseline과 auto regret를 먼저 닫는다.

## 2026-07-23 Jetson 결과

최종 실행 `20260722T231337Z`에서 correctness 70/70건이 PASS했다. FP32의
최대 relative-L2는 `3.52e-7`, 최대 norm drift는 `2.06e-6`였고, FP64는 각각
`7.81e-16`, `9.49e-15`였다. gate trace의
`skipped <= eligible <= candidate` 위반과 tolerance-visible full-state
differential failure는 0건이었다. 이 frozen schema에는 bitwise structural
false-zero counter가 없으므로 `false-zero=0`으로 해석하지 않는다.
Release CTest 10/10, CPU sanitizer 7/7과 CUDA sanitizer 8개 조합도 모두
통과했다.

22-qubit FP32 X gate microbenchmark의 dense 대비 sparse P50/P99 speedup은
다음과 같다. 각 density에는 block bits 4/8/12와 네 target 위치, 총 12개
cell이 있다.

| Active block density | P50 기하평균 | P50 승리 cell | P99 기하평균 |
|---:|---:|---:|---:|
| 1.5625% | 1.831× | 10/12 | 0.956× |
| 6.25% | 0.576× | 1/12 | 0.267× |
| 25% | 0.276× | 0/12 | 0.182× |
| 100% | 0.129× | 0/12 | 0.106× |

1.5625%에서 block bits 8과 12만 따로 보면 P50 기하평균은 각각 2.648×와
2.594×이며 P99도 각각 1.532×와 1.713×다. 최고 cell은 block bits 8/target
7의 P50 4.288×였고, calibration에 사용한 block bits 12/target 11 cell은
P50 3.271×, P99 3.057×였다. 선형 보간한 P50 crossover는 active-block
density 약 5.17%다. 이 대표
cell의 persistent sparse allocation은 532,608 bytes로 dense 33,554,432
bytes보다 약 63× 작았으며, transactional scratch를 포함한 peak는
1,589,520 bytes였다.

근거 파일:

- [correctness JSONL](data/raw/jetson/correctness/correctness_20260722T231337Z.jsonl)
- [calibrated auto smoke JSONL](data/raw/jetson/correctness/auto_cuda_20260722T231337Z.jsonl)
- [CUDA raw JSONL](data/raw/jetson/benchmarks/cuda_gate_20260722T231337Z.jsonl)
- [CPU raw JSONL](data/raw/jetson/benchmarks/cpu_gate_20260722T231337Z.jsonl)
- [processed summary](data/processed/jetson/gate_summary_20260722T231337Z.json)
- [legacy schema-v1 auto calibration evidence (current loader에서는 실행 불가)](data/processed/jetson/auto_q22_b12_t11_fp32_20260722T231337Z.json)

이후 구현한 certified-support v0의 clock-unlocked exploratory A/B에서는 같은
최종 Release binary의 generic/fast path를 비교했다. q22/b12/FP32에서 internal
X(target 11)는 density 1.5625%/6.25%에서 각각 1.276×/1.608×, external
X(target 12)는 2.149×/7.465× 빨라졌다. 6.25%에서 dense 대비 P50도 internal
X는 0.828×→1.346×, external X는 0.486×→3.629×로 이동했다. 각
9,600-record sweep은 15.61 s→9.16 s였다. 이 수치는 raw를 보존했지만
distinct instance와 최소 5개 independent thermal block의 fully-crossed
locked-clock rerun 전까지 논문 결과가 아닌 engineering evidence다.

- [certified off raw](data/raw/jetson/benchmarks/cuda_gate_certified_off_20260723T034436Z.jsonl)
- [certified on raw](data/raw/jetson/benchmarks/cuda_gate_certified_on_20260723T034436Z.jsonl)
- [off/on processed summary](data/processed/jetson/certified_support_ab_20260723T034436Z.json)

현재 source의 affine--phase compiler는 FP32/FP64 differential, controlled-S와
Fredkin rejection, cap/representation transition, pending point lookup/export/
sampling/finalization과 527-action randomized cap-crossing test 및 CUDA
sanitizer를 통과했다. clock-unlocked one-shot에서
q18/b10, active block 256, `S` 1,024개 finalization은 ordered interpreter
약 1.166 ms에서 compiled descriptor 약 0.057 ms로 줄었다. 이는 thermal 반복과
immutable raw campaign을 거치지 않은 smoke 관찰이므로 논문 speedup으로
사용하지 않는다. 재현 가능한 randomized campaign은
`configs/experiments/jetson-gate-algebra.json`과
`scripts/run_gate_algebra_study.sh`가 ordered/compiled variant를 함께 실행한다.
이 legacy mechanism schedule은 claim 표본이 아니다. 이후 confirmation runner는
[`scripts/confirmation_schedule.py`](scripts/confirmation_schedule.py)의
fully-crossed `instance_seed × layout_seed × system_replicate × thermal_block`
schedule과 backend-pair ID를 소비해야 한다.

이 경로는 이제
[`run_paper_a_confirmation.py`](scripts/run_paper_a_confirmation.py)와
[`jetson-paper-a-confirmation.json`](configs/experiments/jetson-paper-a-confirmation.json)에
구현되어 있다. 실제 builtin seed는 instance/layout/family의 canonical SHA-256
derivation으로 만들어져 serialized circuit semantics에 들어간다. runner는
schedule, timed records, timer-external replays, timestamped telemetry join,
qualification 및 manifest hash를 함께 봉인한다. 20260725T smoke는 2개 paired
task와 5개 telemetry sample을 통과했지만 platform clock contract가 없으므로
의도적으로 `exploratory_only`다.

현재 paper 입력은 위 smoke가 아니라 locked current-source run과
[`paper_a_confirmation_20260726T_locked_current_source_v1.json`](data/processed/jetson/paper_a_confirmation_20260726T_locked_current_source_v1.json)이다.
processor는 circuit instance와 thermal epoch를 독립적으로 resample하는 crossed
bootstrap을 사용하며, 다섯 circuit instance 또는 다섯 epoch가 없으면
promotion을 거부한다.

- [confirmation smoke manifest](data/raw/jetson/paper-a-confirmation-smoke/20260725T-confirmation-smoke-v1/manifest.json)
- [confirmation smoke records](data/raw/jetson/paper-a-confirmation-smoke/20260725T-confirmation-smoke-v1/records.json)
- [checked confirmation smoke summary](data/processed/jetson/paper_a_confirmation_smoke_20260725T_v1.json)

[`summarize_paper_a_confirmation.py`](scripts/summarize_paper_a_confirmation.py)는
manifest SHA-256, pair context와 paired circuit semantic digest를 재검사한다.
각 replay는 dense-CUDA relative-L2/norm/fidelity contract를 이미 통과해야 하며,
processor는 pair 간 exact-support digest/count와 final amplitude count를 강제한다.
FP32 backend 간 final-state semantic digest의 bitwise equality는 요구하지 않는다.
thermal-block nonparametric bootstrap CI는 최소 두 block에서만 산출하며, 논문
promotion에는 source qualification과 family당 최소 다섯 thermal block이 모두
필요하다. smoke의 dense/certificate ratio 0.711×는 이 gate를 통과하지 못한
diagnostic일 뿐 성능 결과가 아니다.

pre-fused block-local phase-frame의 clock-unlocked sanity는 frame on/off
15.721/18.049 ms(`1.148x`)였다. 현재 fused source의 five-process label-seed
sanity에서는 local
hybrid 16.090/18.367 ms(`1.142x`), external-boundary hybrid
5.053/5.456 ms(`1.080x`)를 관측했고 후자의 standalone phase materialization은
40회에서 0회로 줄었다. 모두 raw artifact, locked clock, CI와 profiler traffic이
없는 engineering observation이며 논문 결과가 아니다. 여기서 다섯 seed label은
실제 circuit/state/layout을 바꾸지 않아 독립 workload가 아니라 다섯 process
반복일 뿐이다. 재현 builtin은 각각
`monomial-local-mixing-hybrid`와 `monomial-mixing-hybrid`다.

최신 Paper-A exploratory screening은 q18/FP32/b10에서 reversible, phase,
hybrid, transition, fixed-Hamming/RBS, QFT, QAOA, random 여덟 family를 두
instance와 dense/generic/certificate 세 variant로 교차해 48개 timed/replay pair를
기록했다. manifest의 SHA-256 검증은 통과했다. certificate/custom-dense median은
hybrid에서 2.421$\times$였지만 fixed-Hamming/RBS 0.239$\times$, QFT 0.358$\times$,
QAOA 0.088$\times$, random 0.067$\times$였다. 따라서 ``number-conserving''
구조 자체는 sparse representation win의 증거가 아니며, 이 artifact는 unlocked
clock·두 instance·custom dense baseline이라는 한계 때문에 논문 성능 claim이 아닌
workload-boundary evidence로만 사용한다.

- [Paper-A v8 manifest](data/raw/jetson/paper-a-screening/20260725T-paper-a-v8-external-direct-commit/manifest.json)
- [Paper-A v8 raw records](data/raw/jetson/paper-a-screening/20260725T-paper-a-v8-external-direct-commit/records.json)
- [Paper-A v8 checked processed summary](data/processed/jetson/paper_a_screening_20260725T_v8_external_direct_commit.json)

internal mixing의 exact all-active direct-commit A/B는 block disappearance를
추정하지 않는다. post-gate exact scan 뒤 모든 block이 살아 있을 때만 compact
payload의 두 번째 copy와 inverse rebuild를 생략한다. q18 fixed-Hamming/RBS
clock-unlocked five-pair mechanism screen에서 39.239 ms→30.821 ms(1.273×)였고,
off/on dense replay final-state digest와 relative-L2는 동일했다. 이 결과는
단일 circuit·thermal contract 부재로 논문 claim이 아니다.

- [direct-commit A/B runner](scripts/run_internal_commit_ab.py)
- [direct-commit A/B manifest](data/raw/jetson/internal-direct-commit-ab/20260725T-v1/manifest.json)
- [direct-commit A/B raw records](data/raw/jetson/internal-direct-commit-ab/20260725T-v1/records.json)

external/mixed all-active candidate publish는 ID metadata를 재구축해야 하므로
planner-off QFT q18/FP32/b10 five-pair screening에서 19.418 ms→18.454 ms(1.052×)에
그쳤다. digest와 dense replay relative-L2는 동일했고, 이 역시 unlocked-clock
mechanism evidence다.

- [external direct-commit A/B runner](scripts/run_external_commit_ab.py)
- [external direct-commit A/B manifest](data/raw/jetson/external-direct-commit-ab/20260725T-v1/manifest.json)
- [external direct-commit A/B raw records](data/raw/jetson/external-direct-commit-ab/20260725T-v1/records.json)

## 해석과 다음 gate

이 결과는 “희소도가 충분히 낮고 block이 너무 작지 않으면 P50 향상이
나타난다”는 국소 가설을 지지한다. b12의 6.25% X cell은 crossover 안으로
이동했지만, 작은 block·고밀도 cell과 전체 P99에서는 metadata 비용이 남는다.
따라서 M1 전체 성공이나
Perlmutter 승격을 선언하지 않는다. H/RZ/CX/CZ·2-target, FP64, favorable와
adverse macro workload, distinct circuit/state instances와 최소 5개 thermal
block의 hierarchical CI, auto fallback overhead를 다음 실험에서 통과시켜야
한다.

Paper-A screening manifest는 [jetson-paper-a.json](configs/experiments/jetson-paper-a.json),
runner는 [run_paper_a_screening.py](scripts/run_paper_a_screening.py)다. 첫
screening은 accumulated-v1 contract 하 favorable hybrid에서 custom dense 대비
`2.208×` median을 관측했지만, reversible/phase/transition/QFT/QAOA/adverse random
depth-80에서는 승리하지 못했다. 이 42-record artifact는 timer-external dense
replay를 통과했으나 clock-unlocked exploratory screening이므로 논문 claim이나
headline 평균에는 사용하지 않는다.

측정은 NVIDIA Thor, CUDA runtime/driver 13.0, compiled `sm_110`, MAXN에서
수행했지만 clocks lock은 검증하지 못했다. 저장소가 아직 Git repository가
아니어서 `git_sha`는 `unknown`이며, 대신 결과의 build fingerprint가 실제
core/CUDA source, CLI runner, CMake 설정, benchmark와 calibration/summary
script를 포함한다. processed artifact는 raw와 processor SHA-256 및 저장소
상대 source path만 기록한다.
현재 runner는 200 ms timestamped Jetson clock/temperature/throttle telemetry,
task별 UTC/monotonic join과 sealed qualification을 구현했다. 또한 매 non-dry-run
전에 fixed-argv `jetson_clocks --show` 및 `nvpmodel -q`의 bounded raw output,
return code와 SHA-256을 `thermal/clock-preflight.json`에 seal한다. 권한 부족은
성공으로 해석하지 않고 그대로 evidence에 남기며, 두 query 중 하나라도 실패·timeout·
truncation이면 claim qualification을 자동으로 막는다. 다만 platform
당시 platform profile의 `evidence_clock_contract`가 `null`이었으므로 operator가
`SPARSEQ_CLOCKS_VERIFIED=1`을 설정해도 결과는 `exploratory_only`였다. 현재
profile은 실측 locked-clock/sysfs contract를 포함한다.
장시간 환경에서는 먼저 `--phase timed`를 실행해 `timed.json`을 atomic checkpoint로
고정한 뒤 동일 config/output에 `--resume --phase replay`를 실행한다. replay마다
`replay-progress.json`도 atomic checkpoint로 갱신하며, resume은 schedule이 현재
config와 byte-for-byte 일치할 때만 허용된다.
이 checkpoint path로 수행한 q18 five-block confirmation은 100 paired records와
dense-CUDA replay를 seal했다. hybrid의 dense/certificate median은 2.371x
(thermal-block bootstrap 95% CI 2.248--2.425)였지만, `jetson_clocks --show`가
non-root exit 1이어서 processed summary는 의도적으로 `exploratory_only`이며 논문
headline 또는 promotion input이 아니다. adverse/QFT/reversible median은 각각
0.067x/0.362x/0.484x로, favorable mechanism 외에는 이득을 주장하지 않는다.
기존 top-level provisional 결과는 최종 주장에 사용하지 않는다. 후속
current-source locked campaign은 위 2026-07-26 절의 200-record artifact로
대체됐으며, paper generator와 Makefile도 새 manifest/summary만 quantitative
confirmation 입력으로 사용한다.

자세한 promotion 조건은 [plan.md](plan.md)에 있다. 현재 결과를 경계가 분명한
USENIX 형식으로 정리한 초안은 [paper/main.pdf](paper/main.pdf), 작성·빌드
안내는 [paper/README.md](paper/README.md)에 있다. credential은 문서, script,
config와 결과에 저장하지 않으며 secret scan을 CTest에 포함한다.
