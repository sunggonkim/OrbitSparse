# sparseQ

`sparseQ`는 Jetson AGX Thor에서 먼저 검증하는 C++20/CUDA state-vector
simulator다. 하나의 packed block substrate에서 다음 두 정확도 영역을 분리한다.

- **Exact:** complete gate orbit의 모든 입력이 exact zero일 때만 연산과
  payload를 생략한다.
- **Budgeted:** 실제 GPU/CPU block norm으로 제거 mass를 측정하고,
  `AccuracyLedger`가 허용한 block만 삭제한다.

현재 단계는 단일 Jetson GPU prototype이다. CUDA 13, `sm_110`, NVIDIA
cuStateVec 1.14가 실제 build와 differential test에 포함되어 있다. NVMe
tiering, MPI, Perlmutter 실행은 아직 구현하지 않았다.

## 현재 구현

| Backend | 계약과 역할 |
|---|---|
| `cpu_reference` | CPU dense correctness oracle |
| `block_sparse` | CPU exact block-sparse |
| `dense_cuda` | custom dense CUDA baseline |
| `block_sparse_cuda` | GPU exact block-sparse |
| `dense_cuquantum` | cuStateVec 1.14 dense baseline |
| `block_sparse_budgeted` | CPU retained-mass/block-L2 correctness path |
| `block_sparse_budgeted_cuda` | GPU-resident retained-mass + exact support-only/witness path |
| `auto`, `auto_cuda` | custom dense를 사용하는 calibrated exact transition |
| `auto_cuda_cuquantum` | 한 gate signature의 sparse→cuStateVec exact transition |
| `auto_cuda_cuquantum_portfolio` | 여러 semantic gate signature와 남은 horizon을 묶은 exact portfolio |

공통 IR과 backend API는 FP32/FP64, 1–2 target, positive/negative controls,
initialization/import, gate execution, sampling, export와 statistics를 제공한다.
근사 contract는 projection error와 FP32 quantization을 섞지 않기 위해 현재
FP64만 허용한다.

### Exact sparse authority

- prune 단위는 amplitude나 한쪽 block이 아니라 target bit들이 연결한 complete
  two-/four-input orbit이다.
- `+0`과 `-0`만 zero다. representable subnormal, `NaN`, `Inf`는 active다.
  gate matrix는 finite unitary여야 한다.
- zero logical block은 payload slot을 소유하지 않는다. candidate payload,
  radix-sort, scan, next inverse와 validation workspace는 transient peak memory에
  포함한다.
- output deletion은 actual candidate payload의 exact classifier와
  generation-bound witness가 승인한다. witness는 structural-zero decision과
  false-zero event를 기록하며, nonzero를 발견하면 삭제를 veto한다. fault
  injection으로 이 경계를 검사한다.
- candidate allocation, exact flag/scan/scatter와 inverse validation이 끝난 뒤
  generation을 publish한다. ambiguous post-publication failure는 backend를
  poisoned 상태로 만들며 재사용을 막는다.

### Exact transformation and planner

- certified internal signed permutation은 support-preserving in-place orbit
  kernel을 사용한다.
- all-external signed-unit monomial epoch는 payload를 움직이지 않고 block ID와
  exact mod-4 phase frame을 갱신한다.
- `--deferred-monomial-epoch`, `--block-phase-frame`, proof-valid wire layout과
  gate scheduling이 구현되어 있다.
- `--affine-phase-compiler`는 truth table을 다시 검증한 뒤
  \(|x\rangle\mapsto i^{p(x)}|Mx\oplus c\rangle\)에 닫힌 epoch만 합성한다.
- `--active-id-orbit-planner`는 GPU-resident sorted sparse inverse에서 canonical
  orbit owner를 만든다. **구현되어 있지만 CLI 기본값은 off**이므로 실험
  artifact가 이 flag를 반드시 기록한다.
- finite-sensitive external/mixed diagonal gate는 active payload만 갱신하는
  support-nonexpanding path를 사용한다. cached finiteness certificate가
  없으면 resident payload scan을 먼저 실행하며, calibration은 그 scan을
  타이밍 안에 포함하지 않은 곡선을 재사용할 수 없다.
- `--zero-estimator-shadow`는 candidate-zero cost telemetry만 만든다.
  predictor는 exact state를 삭제할 권한이 없다.

### Fidelity-budgeted block projection

고정된 contract는 normalized squared state fidelity를 사용한다.

| Contract | 최소 \(F=|\langle\psi|\widehat\psi\rangle|^2\) |
|---|---:|
| `exact` | deliberate deletion 없음 |
| `f9999` | 0.9999 |
| `f99` | 0.99 |
| `f95` | 0.95 |
| `f90` | 0.90 |

각 projection은 actual removed squared mass를 측정한다. `AccuracyLedger`는

\[
\sqrt{1-F_{\mathrm{final}}}\leq\sum_i\sqrt{\delta_i}
\]

를 보수적으로 누적하고, immutable `ApproximationReceipt`를 state generation과
함께 commit한다. receipt는 contract, semantic generation, method, measured
mass, local fidelity bound, cumulative debit와 policy digest를 포함한다. budget
부족, nonfinite norm 또는 arithmetic uncertainty는 exact candidate로
fail-closed한다.

GPU path는 scaled block-norm reduction, stable radix selection, compaction과
renormalization을 device에서 수행하고 bounded scalar summary만 host ledger로
보낸다. signed-monomial bypass는 projection point 사이의 support-preserving
gate에서 불필요한 post-gate mass classification을 건너뛰며 fidelity budget을
소비하지 않는다. approximation을 시도할 수 없는 generic gate에서는
support-only path가 norm/sort 대신 exact support classifier를 실행한다.
삭제 후보는 classifier와 독립된 second-pass payload witness가 다시 읽고,
nonzero를 발견하면 publication을 veto한다. 즉 support-only는 norm work만
생략하며 exact-zero 판정이나 witness를 생략하지 않는다. 이 경로는 기본
enabled이고 `--budgeted-support-only-fast-path` /
`--no-budgeted-support-only-fast-path`로 A/B할 수 있으며 그 bit는
CLI/config/policy digest와 evidence scope에 기록된다. CPU budgeted backend는
correctness oracle이며 성능 backend로 해석하지 않는다.

### Dense transition

`auto_cuda_cuquantum_portfolio`는 semantic gate digest별 calibration curve,
planned digest sequence, platform/build policy와 별도로 측정한 host-staged
sparse→cuStateVec conversion을 하나의 artifact로 검증한다. current sparse gate가
정확히 commit된 뒤 남은 horizon에서 conversion이 상환될 때만 한 번
전환하며 다시 sparse로 돌아오지 않는다. signature, schedule, density 또는
horizon OOD는 exact sparse에 남는다. conversion 실패도 sparse state를
보존하고 후속 전환을 중단한다.

대각 support fast path의 보정 도메인은 `none`,
`known_finite_certificate`, `runtime_scan_included`를 구분한다. 마지막 모드는
각 sparse 측정 전에 캐시된 인증서만 지우고, 필수 GPU payload scan을
`Backend::ApplyGate`의 측정 구간 안에서 실행한다. calibration processor는
sparse row에서 실제 scan telemetry가 없거나 dense row에서 scan이 관측되면
artifact 생성을 거부한다. 런타임은 인증서가 없는 상태에서
`known_finite_certificate` 곡선을 사용하지 않으며, 맞는 scan-inclusive 곡선이
없으면 exact sparse에 남는다.

현재 q22/FP32/\(b=12\) external RZ의 `v3-auditable-exploratory` A/B는
다섯 crossed launch block, context당 10 warm-up/100 sample, 8,000개 timed
row와 10개 correctness replay를 봉인했다. 필수 scan은 모두 timed scope 안에
있고 40개 dense/sparse full-state differential의 최대 relative-L2는
\(3.528\times10^{-8}\), 최소 squared fidelity는
\(0.9999999999999988\), false-zero는 0이다.

| Block density | fast-off / fast-on [95% CI] | cuStateVec / fast-on [95% CI] | fast-on current / peak 절감 |
|---:|---:|---:|---:|
| 1.5625% | 1.346 [1.325, 1.368]× | 4.694 [4.302, 5.273]× | 98.41% / 96.85% |
| 6.25% | 1.249 [1.227, 1.265]× | 3.751 [3.563, 4.001]× | 93.71% / 87.46% |
| 25% | 2.445 [2.406, 2.487]× | 2.177 [2.085, 2.290]× | 74.90% / 49.90% |
| 100% | 1.284 [1.216, 1.324]× | 0.353 [0.337, 0.369]× | -0.31% / -100.31% |

따라서 low density에서는 support-nonexpanding sparse path가 계산과 논리
allocation을 함께 줄이지만, full density에서는 cuStateVec이 약 2.83×
빠르고 sparse current/peak allocation도 더 크므로 dense 전환이 필요하다.
절감률은 backend-owned logical allocation이며 CUDA mempool backing이나
process RSS가 아니다. raw에 정확한 FLOP·payload/metadata byte counter가
없으므로 이 값은 추정하지 않는다.

이 run은 fixed-clock read-only preflight는 통과했지만 launch 중 trusted
telemetry를 join하지 않았고 dirty source, 단일 gate/precision이므로
`exploratory_only`이며 paper headline으로 승격하지 않는다. 정본은
[sealed raw manifest](data/raw/jetson/diagonal-support-ab/20260726T193900Z-v3-auditable-exploratory/manifest.json)와
[canonical processed summary](data/processed/jetson/diagonal-support-ab/20260726T193900Z-v3-auditable-exploratory-summary-v1.json)다.
processed SHA-256은
`ff0ffed0fcce428ddf2e1bf3aeaf95e2f650d62b7a1e83489d074c6eb184dd92`다.

이 controller는 **exact sparse/dense 선택기**다. retained-mass, top-\(k\),
basis, codec 사이를 고르는 approximate portfolio controller는 아직 없다.

## Jetson/cuQuantum build

현재 Jetson의 non-root cuQuantum 설치는
`/home/thor/.local/opt/cuquantum/26.06.0.17-cuda13-sbsa`이며
`libcustatevec.so.1.14`를 제공한다. 다른 설치를 쓸 때는 아래 task-specific
변수만 바꾼다.

```bash
SPARSEQ_CUQUANTUM_ROOT=/home/thor/.local/opt/cuquantum/26.06.0.17-cuda13-sbsa

cmake -S . -B build-cuquantum -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=110 \
  -DSPARSEQ_ENABLE_CUDA=ON \
  -DSPARSEQ_ENABLE_CUQUANTUM=ON \
  -DCUSTATEVEC_ROOT="$SPARSEQ_CUQUANTUM_ROOT" \
  -DSPARSEQ_BUILD_TESTS=ON \
  -DSPARSEQ_BUILD_BENCHMARKS=ON
cmake --build build-cuquantum --parallel
ctest --test-dir build-cuquantum --output-on-failure
```

cuQuantum이 필요 없는 custom CUDA build는
`-DSPARSEQ_ENABLE_CUQUANTUM=OFF`, CPU-only build는
`-DSPARSEQ_ENABLE_CUDA=OFF`를 사용한다. 현재 cuQuantum Release 구성에는
46개 CTest가 있으며 CPU/CUDA, retained-mass, cuStateVec, auto/portfolio,
conversion, evidence schema와 secret scan을 포함한다.

## 직접 실행

Planner-on exact sparse와 cuStateVec final-state verification:

```bash
./build-cuquantum/sparseq-run \
  --builtin affine-reversible --qubits 18 --depth 256 --seed 41 \
  --backend block_sparse_cuda --precision fp64 --block-bits 8 \
  --certified-support --deferred-monomial-epoch \
  --affine-phase-compiler --block-phase-frame \
  --active-id-orbit-planner \
  --platform configs/platforms/jetson-thor.json \
  --no-verify-each-gate \
  --verify-final-state --verification-backend dense_cuquantum \
  --final-state-evidence --output exact-result.jsonl
```

GPU retained-mass F99.99 실행:

```bash
./build-cuquantum/sparseq-run \
  --builtin fixed-hamming --qubits 18 --depth 128 --seed 41 \
  --backend block_sparse_budgeted_cuda --precision fp64 --block-bits 8 \
  --accuracy-contract f9999 \
  --approximation-policy retained-mass \
  --minimum-retained-mass 0.0 --approximation-interval 8 \
  --budgeted-projection-mode mass_epoch_scoped \
  --minimum-avoided-block-gate-uses 256 \
  --budgeted-signed-monomial-fast-path \
  --budgeted-support-only-fast-path \
  --platform configs/platforms/jetson-thor.json \
  --numerical-contract accumulated-v1 --no-verify-each-gate \
  --verify-final-state --verification-backend dense_cuquantum \
  --final-state-evidence --output f9999-result.jsonl
```

`f9999`를 `f99`, `f95`, `f90`으로 바꿔 동일한 squared-fidelity grid를
실행한다. 성능 run은 state export와 verification을 timer 밖의 별도 replay로
분리해야 한다.

## Current mass-epoch/ROI-v2 controller evidence

현재 논문 정본은 q18/FP64, block bits 8, 6 workloads ×
{cuStateVec, exact, F99.99, F99, F95, F90} crossing을 같은 current binary에서
세 projection policy로 실행한 exploratory controller suite다.

- `legacy_fixed_retain`: fixed interval마다 mass를 측정하고 workspace를 유지
- `fixed_scoped`: 동일 정책이지만 projection workspace와 publication spare 폐기
- `mass_epoch_scoped`: gate-semantic mass-stable epoch와 ROI preflight 사용

세 campaign의 432 task가 모두 PASS했고 budgeted repeat key 48개가 동일
build identity로 pair됐다. Mass-epoch는 8,292 opportunity 중 5,382개를 mass
측정 전에 veto하고, 2,910번 측정한 뒤 294 proposal을 평가해 48개
admit/246개 veto했다. OOD fallback과 false-zero veto는 0이다.

Fixed-scoped 대비 mass-epoch의 paired geometric mean은 다음과 같다.

| Regime | Runtime | Peak memory | Persistent memory |
|---|---:|---:|---:|
| Favorable | 1.688798× | 1.569945× | 1.029304× |
| Adverse | 1.070459× | 1.127949× | 1.000170× |

음성 결과도 그대로 보존한다. Random runtime은 0.979995×이고 heavy-tail
persistent memory는 0.897434×다. 단일 seed, 두 timed repeats, unlocked
clocks라서 promotion은 `HOLD`이며 production thermal qualification이 남았다.

Mass-v2의 최소 achieved squared fidelity는
`F99.99=0.999900`, `F99=0.990035`, `F95=0.950195`,
`F90=0.900391`이다. Affine 네 tier는 cuStateVec 대비
3.7011/3.9975/3.9651/3.7054×지만 모두 \(F=1\), approximate deletion
0건이므로 accuracy relaxation의 효과로 주장하지 않는다.

Canonical authority:

- [mass-v2 raw directory](data/raw/jetson/fidelity-frontier/20260726T-controller-mass256-v2-static-preflight-exploratory)
- [mass-v2 processed summary](data/processed/jetson/fidelity_frontier_20260726T_controller_mass256_v2_static_preflight_exploratory.json)
- [fixed-v2 raw directory](data/raw/jetson/fidelity-frontier/20260726T-controller-fixed-v2-static-preflight-binary-exploratory)
- [legacy-v2 raw directory](data/raw/jetson/fidelity-frontier/20260726T-controller-legacy-v2-static-preflight-binary-exploratory)
- [repeat-level controller A/B](data/processed/jetson/projection_controller_ab_20260726T_static_preflight_v2_exploratory.json)

Processed mass-v2/raw aggregate/controller-A/B SHA-256은 각각
`7fbc6328214df95c277414fa95791318a34d8f9fa3913ee4e5d251c5de684399`,
`591f8f42ac8a20eeea6c422eb6e982fddf8ceda7bb055b03128bccaea4c876e7`,
`c1158684d342e05afe62a10d6cc6b8b03781d9d1e0256b137d00577f982f1f8c`다.

## Historical v12 fixed-interval support-witness smoke

아래 v12는 current controller의 전신인 q18/FP64, block bits 8, six
workloads, cuStateVec denominator, exact와 네 fidelity tier를 비교한
`20260726T-exploratory-smoke-v12-direct-counter-audit`다. raw aggregate
SHA-256은
`b576b99d4d42a615148a7a0a296a3005e9583e1c61e35bb6e78d17b66a579345`이고
processed summary SHA-256은
`e3bd3f97592a6d7b2bc75e64737a315975c2cdb6819d0eb1792fe0b87d288644`다.

- 72 timed records, 36 timer-external full-state correctness replays
- instance seed 1개, thermal block 1개, repetition 2개
- production 10 warm-up/100 measurement, 5 seed×5 thermal block와 fixed-clock
  gate를 충족하지 않아 `exploratory_only`
- exact variant는 certified/affine-phase/block-phase/deferred/planner-on,
  budgeted variant는 signed-monomial과 support-only bypass를 모두 명시적으로 사용
- 36 correctness replay 모두 requested fidelity floor를 통과
- 네 budget tier의 timed+correctness 72 records 모두
  `backend_internal_prepublication_exact_candidate_payload_witness`를 authority로 기록

72 budgeted records의 합계는 witnessed structural-zero decision 97,608건,
witness payload read 399,802,368 byte, support-only scan 20,904회와 mass
measurement 3,588회다. structural false-zero와 witness veto는 모두 0이다.
veto 0은 witness가 불필요하다는 뜻이 아니다. 별도 fault-injection test는
classifier가 nonzero를 잘못 zero 후보로 제안할 때 witness가 publication을
막는지 검사한다.

paired geometric-mean speedup과 exact peak/persistent allocation reduction은
다음과 같다. speedup
1 미만은 cuStateVec보다 느리고, memory reduction 1 미만은 dense보다 더 많은
메모리를 사용했다는 뜻이다.

| Workload | Exact speedup | Exact peak/persistent reduction | F-tier speedup range |
|---|---:|---:|---:|
| Heavy-tail | 0.530× | 0.563× / 7.75× | 0.673–0.701× |
| Affine reversible | 0.785× | 98.28× / 191.31× | 1.007–1.053× |
| Fixed-Hamming | 0.549× | 10.53× / 78.00× | 0.764–0.779× |
| QAOA ring | 0.341× | 0.493× / 0.991× | 0.336–0.344× |
| QFT | 0.516× | 0.490× / 0.990× | 0.486–0.489× |
| Random | 0.306× | 0.282× / 0.978× | 0.282–0.298× |

approximate tier의 workload 전체 최소 achieved fidelity는
`f9999=0.999900146645407`, `f99=0.9905475407506856`,
`f95=0.953125`, `f90=0.9023448704179661`다. 전체 approximate
speedup 범위는 0.282–1.053×이며 affine-reversible의 네 exploratory
point만 1을 근소하게 넘었다. 그러나 네 점 모두 deliberate approximate
block deletion이 0건이고 fidelity도 1이므로, 이를 accuracy relaxation이
만든 인과적 speedup으로 해석하지 않는다. 다른
workload에는 이기는 retained-mass point가 없으므로 workload 전반의 승리는 아니다. 정확도와
독립 witness 계약은 성공했지만 eager norm measurement, radix sort,
workspace와 publication이 많은 회로에서 이후 skip 이득보다 컸다. 이 결과는
fixed-interval projection의 진단이며 production speedup claim이나 통계적
순위를 지지하지 않는다.

v12는 v8 performance smoke를 supersede하며 같은 독립 payload-witness 계약을
유지한다. v6의 timer-external full-state
fidelity 결과는 유효하지만, 당시 내부 false-zero counter는 독립 second-pass
payload witness로 감사되지 않았다. 따라서 v6를 structural-zero 안전성
증거로 사용하지 않는다.

### Support-only mechanism A/B

fixed-Hamming q18/depth128/F99 same-binary micro에서 3 warm-up 뒤 20쌍을
enabled/disabled 순서를 교차해 실행했다. enabled/disabled 주변분포 median은
18,590,365/21,846,621 ns이고 ratio-of-medians는 1.175158×다. 짝별
disabled/enabled ratio의 median/P90은 1.178145×/1.333230×다. 주변분포
P90은 20,653,138/24,709,371 ns이고 그 비율은 1.196398×다. enabled는 run당 mass
measurement 16회와 support-only scan 112회, disabled는 mass measurement
128회와 support-only scan 0회를 기록했다. enabled의 witness decision은
run당 1,048건이고 false-zero는 0이었다. 이는 support-only가 불필요한 norm
work를 제거하는지 분리한 mechanism micro이며 end-to-end production
speedup claim이 아니다. 이 single-workload exploratory artifact의 raw
aggregate SHA-256은
`95bed942f146237f2d4a7251aff8c6f225bfcf315ee40e715b3664fa1885f65f`이다.

### Exact publication mechanism A/B

sorted publication의 중복 inverse radix sort를 strict-increasing device
validation으로 교체한 same-binary q18 external-H A/B에서는 네 density
paired-median speedup의 geometric mean이 1.171×였다. Nsight pair에서 radix
launch는 416→104, radix time은 7.409→1.863 ms, 전체 kernel time은
10.914→5.360 ms였다. 이는 clock 미고정 single-gate mechanism evidence다.

candidate가 모두 exact active인 external target은 compaction
mark/scan/scatter 없이 candidate payload를 직접 publish할 수 있다. 같은
q18/b10 external-H, 3 warm-up+20 alternating pair에서 density
1/64, 1/16, 1/4, 1의 paired off/on median은 각각
1.160/1.045/1.023/0.970×이고, peak-allocation reduction은
1.677/1.668/1.644/1.499×였다. 모든 dense/sparse/on/off full-state digest가
같고 false-zero는 0이었다. full density에서 시간은 역전되므로
density-aware dispatch가 필요하다.

direct-publication Nsight pair는 compaction stage를 없애 전체 kernel time을
5.373→4.351 ms로 19.03% 줄였지만 CUDA API total은
234.455→247.253 ms로 5.46% 늘었다. allocation/free call은
3,328→2,808회, launch는 1,664→1,144회로 줄었어도 allocation latency
variance가 end-to-end gain을 가렸다. reusable gate-orbit/audit workspace와
deterministic compaction의 5개 planner metadata array를 합친 transactional
high-water workspace는 현재 binary에 적용됐다. cold/warm allocation-fault
sweep은 warm path가 정확히 한 allocation boundary를 줄이고 어떤 실패도
state/trace를 publish하지 않음을 검증한다. candidate payload/ID/phase와
sparse-inverse publication의 gate-local allocation은 다음 exact
optimization이다. 위 수치는 모두 `exploratory_only`다.

### Exact q18–q26 scaling

현재 exact binary를 FP64, block bits 8, affine-reversible/fixed-Hamming/
heavy-tail-monomial의 q18/20/22/24/26에서 cuStateVec과 같은 순서 교차 pair로
비교했다. 15개 cell에서 3 warm-up pair와 10 measured pair, backend별
timer-external full-state replay를 수행해 90 warm-up + 300 timed + 30 replay,
총 420 task를 봉인했다. 150 measured pair와 30 replay가 모두 PASS했고,
exact 계약은 deliberate deletion 없이 `F=1`, structural false-zero 0을
유지했다.

| Family | q18 median | q26 median | q26 peak saved | q26 persistent saved |
|---|---:|---:|---:|---:|
| Affine reversible | 0.723× | 142.671× | 99.996% | 99.998% |
| Fixed-Hamming | 0.594× | 94.458× | 99.932% | 99.992% |
| Heavy-tail monomial | 0.491× | 43.457× | 90.509% | 99.772% |

세 family 모두 q18에서는 느렸고 처음 관측된 median speedup은 q20이다.
q18→q26 median은 각각 0.723→142.671×, 0.594→94.458×,
0.491→43.457×이며 150 pair 전체 geometric mean은 6.578×다. 단,
heavy-tail q20은 runtime이 1.078×로 역전됐어도 peak-memory reduction은
`-255.1%`, 즉 sparse peak가 dense의 약 3.551×였다. 이 음성 memory 결과와
q18의 30개 음성 pair를 그대로 보존했다.

log2 paired-median model의 equal-time crossover는
q=18.586/18.977/19.490이지만 이는 관측 q18–q26을 기술하는 model summary일
뿐 dispatch threshold나 production claim이 아니다. single seed, single
thermal block, unlocked clocks라서 전체 결과는 `exploratory_only`이고
bounded/small support인 이 세 family 밖으로 일반화하지 않는다.

근거:

- [v12 raw directory](data/raw/jetson/fidelity-frontier/20260726T-exploratory-smoke-v12-direct-counter-audit)
- [v12 raw records](data/raw/jetson/fidelity-frontier/20260726T-exploratory-smoke-v12-direct-counter-audit/records.json)
- [v12 manifest](data/raw/jetson/fidelity-frontier/20260726T-exploratory-smoke-v12-direct-counter-audit/manifest.json)
- [v12 processed summary](data/processed/jetson/fidelity_frontier_20260726T_exploratory_smoke_v12_direct_counter_audit.json)
- [support-only A/B raw directory](data/raw/jetson/support-only-ab/20260726T-same-binary-v2-paired)
- [support-only A/B processed summary](data/processed/jetson/support_only_ab_20260726T_same_binary_v2_paired.json)
- [sorted-inverse A/B raw directory](data/raw/jetson/sorted-inverse-ab/20260726T-same-binary-v1-exploratory)
- [sorted-inverse A/B processed summary](data/processed/jetson/sorted_inverse_ab_20260726T_same_binary_v1_exploratory.json)
- [sorted-inverse profiler pair summary](data/processed/jetson/cuda_profile_pair_20260726T_sorted_inverse_fast_path_v1_exploratory.json)
- [direct-publication A/B raw directory](data/raw/jetson/direct-publication-ab/20260726T-same-binary-v1-exploratory)
- [direct-publication A/B processed summary](data/processed/jetson/direct_publication_ab_20260726T_same_binary_v1_exploratory.json)
- [direct-publication profiler pair summary](data/processed/jetson/direct_publication_profile_pair_20260726T_v1_exploratory.json)
- [exact q18–q26 raw directory](data/raw/jetson/exact-qubit-scaling/20260726T-workspace-v2-exploratory)
- [exact q18–q26 processed summary](data/processed/jetson/exact_qubit_scaling_20260726T_workspace_v2_exploratory.json)
- [campaign config](configs/experiments/jetson-fidelity-frontier.json)

새 smoke를 별도 디렉터리에 실행하고 검증하려면:

```bash
SPARSEQ_RUN_ID=local-fidelity-smoke-001
python3 scripts/run_fidelity_frontier.py \
  --config configs/experiments/jetson-fidelity-frontier.json \
  --build-dir build-cuquantum \
  --output-dir "data/raw/jetson/fidelity-frontier/$SPARSEQ_RUN_ID"

python3 scripts/summarize_fidelity_frontier.py \
  --input-dir "data/raw/jetson/fidelity-frontier/$SPARSEQ_RUN_ID" \
  --config configs/experiments/jetson-fidelity-frontier.json \
  --output "data/processed/jetson/fidelity_frontier_${SPARSEQ_RUN_ID}.json"
```

`--production`은 10/100 및 5×5 schedule을 요청한다. fixed-clock/platform
qualification이 없으면 record를 버리지 않고 `exploratory_only`로 강등한다.

## Qualified planner-off baseline

`20260726T-locked-current-source-v1`은 custom dense CUDA 대비 planner-off
certificate path를 5 instances×5 thermal epochs에서 측정한 200-record
`claim_eligible` artifact다.

| Family | Median speedup | 95% crossed-bootstrap CI |
|---|---:|---:|
| Hybrid | 1.469× | [1.350, 1.555] |
| Reversible | 0.387× | [0.356, 0.439] |
| QFT | 0.344× | [0.334, 0.354] |
| Adverse | 0.162× | [0.159, 0.165] |

Hybrid도 등록한 1.5× system gate에 미달했다. 이 baseline은 evidence pipeline을
검증하지만 planner-on, cuStateVec denominator 또는 approximate path의 성능을
검증하지 않는다.

- [qualified raw directory](data/raw/jetson/paper-a-confirmation/20260726T-locked-current-source-v1)
- [qualified processed summary](data/processed/jetson/paper_a_confirmation_20260726T_locked_current_source_v1.json)

## 보안과 provenance

- password, token, credential을 문서, command argument, config, environment
  manifest 또는 artifact에 저장하지 않는다.
- privileged clock setup이 필요하면 저장소 밖에서 operator가 인증한 shell을
  사용한다. runner에는 credential이 아니라 fixed-command preflight JSON만
  전달한다.
- `scripts/capture_jetson_preflight.py`는 임의 command나 credential 인자를
  받지 않는다.
- JSONL은 circuit/semantic digest, seed, Git SHA, source/build fingerprints,
  CUDA/cuQuantum version, policy flags, timing scope, memory, fidelity,
  receipts, structural-zero counters와 terminal status를 기록한다.
- CTest의 `test_secret_scan`은 대표 private-key/token/credential pattern을
  검사한다.

## 아직 구현하지 않은 것

- future skipped work가 selection 비용을 상환할 때만 projection하는
  **opportunity-triggered approximate controller**
- amplitude/subtile top-\(k\), basis-adaptive truncation, lossy codec와
  regular-core/residual scheme
- approximate scheme 사이의 online portfolio와 regret evaluation
- NVMe zero-block store, async prefetch/writeback와 recovery
- CUDA-aware MPI, cuStateVec Ex multi-process baseline와 Perlmutter jobs

이 항목들의 예상 speedup, I/O 절감, qubit 수는 목표가 아니라 검증할
가설이다. 로컬 planner-on/accuracy campaign이 correctness, false-zero 0,
favorable performance와 adverse fallback gate를 통과한 뒤에만 Perlmutter로
승격한다.

상세 checkpoint는 [plan.md](plan.md), USENIX 논문 초안과 빌드 방법은
[paper/main.pdf](paper/main.pdf)와 [paper/README.md](paper/README.md)에 있다.
