# sparseQ 연구·구현 계획 — Jetson-first accuracy-budgeted sparse simulation

> 기준일: 2026-07-26  
> 문서 역할: 구현, 실험, 논문 claim을 묶는 단일 checkpoint 계약  
> 로컬 우선순위: Jetson AGX Thor에서 작은 회로를 dense oracle과 끝까지 대조  
> 장기 우선순위: 로컬 gate 통과 후에만 Perlmutter와 storage/distributed 확장  
> 명칭: 저장소 `sparseQ`는 기존 SparQ/SparQSim과 충돌하는 내부 codename이다.
> 논문 working name은 `OrbitSparse`로 분리하되, 2026-07-26 exact-name web
> screening만 통과했으므로 최종 trademark/domain/name-freeze audit 전에는
> 확정 공개 명칭으로 주장하지 않는다.

## 0. 이번 재설계의 결론

연구 질문을 exact-only와 approximate 후속 연구로 갈라놓지 않는다. 하나의
systems research program 안에서 다음 다섯 계약을 같은 회로, 같은 Jetson,
같은 timing scope로 비교한다.

| Contract | exact rational \(F_{\min}\) | trace/measurement-TV upper bound | deliberate deletion | canonical acceptance |
|---|---:|---:|---:|---|
| `exact` | \(10000/10000\) | 0 | 0 | false-zero 0, dense differential 통과 |
| `f9999` | \(9999/10000\) | 0.01 | budgeted | achieved \(F\ge9999/10000\) |
| `f99` | \(9900/10000\) | 0.10 | budgeted | achieved \(F\ge9900/10000\) |
| `f95` | \(9500/10000\) | \(\sqrt{0.05}\) | budgeted | achieved \(F\ge9500/10000\) |
| `f90` | \(9000/10000\) | \(\sqrt{0.10}\) | budgeted | achieved \(F\ge9000/10000\) |

`99.99% accuracy`처럼 metric을 생략한 표현은 쓰지 않는다. 위 표의 수치는
정규화한 pure-state squared overlap

\[
F(\psi,\widehat\psi)=
\frac{|\langle\psi|\widehat\psi\rangle|^2}
{\|\psi\|_2^2\|\widehat\psi\|_2^2}
\]

를 뜻한다. 현재 C9가 보고하는 measurement metric은 두 final state 전체를
정규화한 뒤 computational-basis Born probability를 전부 열거해 계산하는
결정론적 distribution TV와 그 분포에서 직접 계산한 observable error다.
이는 유한 shot을 뽑아 비교하는 empirical sampling accuracy가 아니다.
여기서 exact distribution metric은 모든 basis outcome을 빠짐없이 합산한다는
뜻이지, floating-point state가 실수 산술과 bitwise 동일하다는 뜻이 아니다.
backend의 `sample` API와 별개로 shot count/seed/CI를 봉인한 empirical
sampling campaign은 아직 future/open이다. energy와 success probability도
별도 metric이다. requested target은 결과가 아니며, 모든 plot과 표는
**achieved fidelity**를 사용한다.

contract authority는 decimal `double`이 아니라 위 numerator/denominator다.
production ledger는 `pure_state_trace_distance_sum_v2`를 사용한다. target
budget은 exact rational에서 구한 binary64 lower bound, removed fraction,
debit와 cumulative sum은 upper bound, local fidelity/overlap은 lower bound로
방향성 반올림한다. `exact`는 deliberate algorithmic deletion이 없다는
뜻이며 FP64가 실수 산술과 bitwise 동일하거나 측정한 \(F\)가 정확히 1이라는
주장이 아니다. 기존 trace-v1 artifact는 v2로 재해석하지 않는다.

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

증거의 우선순위는 다음으로 고정한다. 뒤의 역사적 run 설명이 현재 정본을
덮어쓰지 않는다.

1. qualified exact single-cell 정본:
   `diagonal_support_ab_20260726_3ee7720_c8_v4_production.json`.
   단, planner-off external-RZ diagonal-path isolation로만 해석한다.
2. trace-v2 accuracy authority 정본: source/tests/schema-v2 receipt이며,
   clean planner-on C9 performance artifact는 아직 열려 있다.
3. accuracy/controller 탐색 정본:
   `projection_controller_ab_20260726T_static_preflight_v2_exploratory.json`
   과 같은 바이너리의 legacy/fixed/mass-v2 세 campaign
4. exact scale 탐색 정본:
   `exact_qubit_scaling_20260726T_workspace_v2_exploratory.json`
5. diagonal finite-precondition mechanism 탐색 정본:
   `diagonal-support-ab/20260726T193900Z-v3-auditable-exploratory-summary-v1.json`
6. qualified planner-off 음성 baseline:
   `paper_a_confirmation_20260726T_locked_current_source_v1.json`
7. v12 fixed-interval support-witness smoke: controller가 해결해야 할 비용을
   드러낸 역사적 진단이며 current performance 정본이 아님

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
아니라 재설계의 출발점이다.

선행 v3 auditable q22 external-RZ mechanism campaign은 반대로 density 경계를
명확히 보였다. 1.5625%에서 scan-inclusive sparse는 cuStateVec 대비
4.694×이고 backend-owned current/peak allocation을 98.41%/96.85% 줄였지만,
100%에서는 cuStateVec 대비 0.353×이고 current/peak도 0.31%/100.31% 더
사용했다. 이 run은 launch telemetry와 clean source가 없어 탐색용이지만,
exact sparse와 dense fallback을 같은 controller에 두어야 한다는 설계 근거다.

그 뒤 cuStateVec, planner-on exact sparse, GPU retained-mass backend와
support-only exact classifier를 같은 q18 FP64 회로에 묶었다. 현재 source와
중복 inverse-sort 제거와 external all-active direct publication counter를
포함한 최신 run은
`20260726T-exploratory-smoke-v12-direct-counter-audit`이며 raw aggregate
SHA-256은
`b576b99d4d42a615148a7a0a296a3005e9583e1c61e35bb6e78d17b66a579345`다.
raw/processed authority는 각각
`data/raw/jetson/fidelity-frontier/20260726T-exploratory-smoke-v12-direct-counter-audit`와
`data/processed/jetson/fidelity_frontier_20260726T_exploratory_smoke_v12_direct_counter_audit.json`
(SHA-256
`e3bd3f97592a6d7b2bc75e64737a315975c2cdb6819d0eb1792fe0b87d288644`)이다.
72 timed record와 36 timer-external correctness replay가 있으며 모든
correctness replay가 requested fidelity floor를 통과했다. 네 budget tier의
timed+correctness 72 record는 모두
`backend_internal_prepublication_exact_candidate_payload_witness`를 structural
zero authority로 기록한다. 합계는 witnessed structural-zero decision
97,608건, witness payload read 399,802,368 byte, support-only scan 20,904회,
mass measurement 3,588회이며 false-zero와 witness veto는 모두 0이다.

exact paired geometric-mean speedup과 peak/persistent allocation reduction은
다음과 같다.

| Workload | speedup | peak reduction | persistent reduction |
|---|---:|---:|---:|
| Heavy-tail | 0.530431× | 0.563000× | 7.74989× |
| Affine reversible | 0.785285× | 98.276× | 191.311× |
| Fixed-Hamming | 0.548686× | 10.530× | 78.002× |
| QAOA ring | 0.340790× | 0.492646× | 0.990742× |
| QFT | 0.515903× | 0.490181× | 0.990308× |
| Random | 0.306415× | 0.281678× | 0.977998× |

네 approximate tier의 전체 speedup 범위는 0.282–1.053×다.
affine-reversible의 네 tier가 모두 1을 근소하게 넘었고 최대점도
1.053×였으며, 네 tier 모두 approximate block을 0개 삭제하고 fidelity
1을 유지했으므로 이 차이를 accuracy relaxation의 인과적 이득으로
해석하지 않는다.
workload 전반의 승리는 아니다. workload 전체 minimum achieved squared
fidelity는 f9999 0.999900146645407, f99 0.9905475407506856, f95 0.953125,
f90 0.9023448704179661로 모두 target을 넘었다. 이 run은 seed 1개, thermal
block 1개, timed observation 2개인 **exploratory diagnostic**이며 paper
headline, tail latency 또는 신뢰구간 결과가 아니다. 핵심 결론은 threshold를
더 공격적으로 고르는 것이 아니라, 예상되는 미래 skip 이득이 pruning 비용을
상환할 때만 projection을 실행하는 opportunity-triggered policy가
필요하다는 것이다.

v12는 current-binary performance smoke로 v8을 supersede하고, v7/v8과 동일한
독립 second-pass payload witness contract를 유지한다. v6의 timer-external
full-state fidelity 대조는 유효하지만 당시 내부
`structural_false_zero_events` 값은 독립 witness로 감사되지 않았으므로
false-zero 안전성 증거로 재사용하지 않는다. v7/v8/v12는 각 budgeted record의
authority, measurement method, witness byte와 veto counter를 직접 봉인한다.

v12가 드러낸 fixed-interval 비용을 대상으로, 세 projection mode를 같은
current binary에서 다시 봉인했다.

- `legacy_fixed_retain`: gate interval마다 mass를 재고 큰 scratch/spare를 유지
- `fixed_scoped`: 같은 fixed 정책이되 projection-only workspace와 과대
  publication spare를 commit 뒤 폐기
- `mass_epoch_scoped`: gate semantics로 block-mass가 안정적인 epoch를 정하고,
  실제 삭제 블록 \(D\)와 보수적 future payload horizon \(H\)에 대해
  \(D H > \tau_{\mathrm{ROI}}\)일 때만 ledger admission을 요청

각 mode는 동일한 q18/FP64/\(b=8\), 6 workload×6 variant schedule에서
36 warm-up, 72 timed, 36 timer-external correctness replay를 실행했다.
세 campaign 합계 432 task가 모두 PASS했고, cross-mode 비교의 48개
budgeted repeat key는 circuit/seed/repetition/block geometry와 build
fingerprint가 일치한다. canonical v2 raw aggregate는 legacy/fixed/mass 순서로
`9851d0f157145c8a08c053552d4e62d466dd0cc9bf84453b5337180affe6fa05`,
`050d3be37ad882b8dc091e59f8db1de8030ef38c5649af6482066077803ad949`,
`591f8f42ac8a20eeea6c422eb6e982fddf8ceda7bb055b03128bccaea4c876e7`다.
mass v2 processed authority는
`data/processed/jetson/fidelity_frontier_20260726T_controller_mass256_v2_static_preflight_exploratory.json`
(SHA-256
`7fbc6328214df95c277414fa95791318a34d8f9fa3913ee4e5d251c5de684399`)이고,
repeat-level cross-campaign authority는
`data/processed/jetson/projection_controller_ab_20260726T_static_preflight_v2_exploratory.json`
(SHA-256
`c1158684d342e05afe62a10d6cc6b8b03781d9d1e0256b137d00577f982f1f8c`)이다.
후자는 v2 3-way를 `primary_same_binary`, mass v1→v2를
`secondary_source_change`로 분리한다.

mass-epoch v2는 8,292 opportunity 중 5,382개를 mass 측정 전에 veto했고,
나머지에서 2,910번 mass를 측정해 294개 실제 proposal을 평가했다.
48개를 admit하고 246개를 veto했으며 OOD fallback과 false-zero는 0이었다.
static upper bound
\(LH\le\tau_{\mathrm{ROI}}\)이면 gate payload를
generic projection 경로로 바꾸기 전 fail closed한다. 이 조기 veto로
affine-reversible은 mass measurement/approximate deletion 0, \(F=1\)을
유지하면서 cuStateVec 대비 F99.99/F99/F95/F90
3.701/3.997/3.965/3.705×가 됐다. 이는 accuracy relaxation의 효과가 아니라
불필요한 projection materialization을 제거한 controller 효과다.

paired geometric mean에서 mass v2는 legacy 대비 전체 runtime/peak/persistent
memory를 1.337/1.536/2.569× 개선했고 favorable 세 family는
1.678/1.929/4.537×였다. adverse 세 family runtime도 합계 1.065×였지만
random은 0.990×로 소폭 손해였다. fixed-scoped는 legacy보다 runtime
0.994×로 미세하게 느린 대신 persistent memory를 2.532× 줄였다.
mass v2는 fixed-scoped 대비 runtime/peak/persistent를
1.345/1.331/1.015× 개선했지만 heavy-tail persistent는 0.897×로
악화됐다. negative cell을 숨기지 않는다. 이 campaign도 single seed,
2 timed repetition, unlocked clocks인 `exploratory_only`다. 따라서 현재
결론은 “ROI controller가 완성됐다”가 아니라, semantic epoch+upper-bound가
fixed policy를 크게 이기는 구간을 확인했고 다음 calibration은 candidate
count만이 아니라 selection time, shared CUB high-water, gate byte cost와
random-workload regret까지 포함해야 한다는 것이다.

matrix-semantic signed-monomial fast path는
projection opportunity 사이에서 block norm 측정, radix selection과 compaction을
건너뛴다. q18, 256-gate, single-support affine-reversible 전용 microbenchmark에서
generic budgeted path보다 13.237–14.719× 빨랐고 relative-\(L_2\)는 0이었다.
같은 전용 cell의 cuStateVec 대비 198.47–199.49×는 매우 favorable한
single-support mechanism result일 뿐이며, v12 전체 workload frontier의
0.282–1.053× 결과를 대체하거나 일반 GPU 우위를 뜻하지 않는다.

support-only fast path도 구현되어 CLI/config/policy digest에 봉인됐다. exact
contract, projection 사이 gate, retained mass 1, budget 소진처럼 approximation을
시도할 수 없는 generic gate에서는 norm/sort 대신 exact support classifier를
실행하고, 삭제 후보는 반드시 독립 payload witness를 통과한다. fixed-Hamming
q18/depth128/F99 same-binary mechanism micro에서 3 warm-up 뒤 20쌍을
교차 실행했을 때 enabled/disabled 주변분포 median은
18,590,365/21,846,621 ns이고 ratio-of-medians는 1.175158×다. 짝별
disabled/enabled ratio의 median/P90은 1.178145×/1.333230×다. 주변분포
P90은 20,653,138/24,709,371 ns이고 그 비율은 1.196398×다. enabled는 run당 mass
measurement 16회와 support-only scan 112회, disabled는 128회와 0회였고,
enabled witness decision은 1,048건, false-zero는 0이었다. 이는 norm work를
exact support scan으로 바꾸는 mechanism ablation이며 production speedup
claim이 아니다. 이 single-workload exploratory A/B의 raw aggregate SHA-256은
`95bed942f146237f2d4a7251aff8c6f225bfcf315ee40e715b3664fa1885f65f`이며
`data/raw/jetson/support-only-ab/20260726T-same-binary-v2-paired`와
`data/processed/jetson/support_only_ab_20260726T_same_binary_v2_paired.json`에
봉인했다. 다음 단계는 이 primitive 위에 cost-only opportunity trigger를
올리고 natural workload와 mixing boundary에서 net effect를 측정하는 것이다.

planner-on exact path의 첫 production bottleneck도 분리했다. 기존 Nsight
진단에서 CUB radix sort가 전체 GPU kernel time의 67.92%였고 exact candidate
classifier는 2.73%였다. 원인은 deterministic candidate compaction으로 이미
정렬된 logical ID를 inverse index가 다시 radix-sort한 것이었다. 현재
transactional `BuildFromSortedDevice`는 strictly increasing, duplicate,
out-of-range를 device에서 검증하고 정렬이 증명된 publication에서 두 번째
sort를 생략한다. 정렬을 증명할 수 없는 frame/materialization 경로는 기존
generic sort로 fail closed한다.

q18/b10/external-H, 네 density의 same-binary 20-pair A/B는 fast-path on에서
gate당 inverse radix/validated build가 0/1, off에서 1/0임을 기록하고 모든
dense/sparse/on/off full-state digest가 같으며 false-zero는 0이었다. density별
paired off/on median은 1.028/1.223/1.211/1.234×이고 그 네 median의
geometric mean은 1.171×다. 1.5625% cell의 주변분포 median ratio는 0.993×로
방향이 바뀌므로 그 cell을 독립 승리로 주장하지 않는다. raw aggregate
SHA-256은
`06f9d79097e3722f4c8ff6bc59517aa7678cac2de324cbd6d127619851191069`,
processed SHA-256은
`2e8d4078fa8c43763fa9ee1a851ac8d11b4ec47648305b3adb4c0cf568ad2b3b`이며
`data/raw/jetson/sorted-inverse-ab/20260726T-same-binary-v1-exploratory`와
`data/processed/jetson/sorted_inverse_ab_20260726T_same_binary_v1_exploratory.json`에
봉인했다. clock 미고정 single-gate result이므로 exploratory mechanism
evidence다.

같은 binary/argv의 Nsight on/off profile에서 radix kernel instance는
416→104, radix time은 7.409→1.863 ms, 전체 kernel time은
10.914→5.360 ms로 줄었다. CUDA API time도 255.737→218.871 ms이고
allocation/free call은 각각 4,264→3,328회였다. 즉 다음 C4 우선순위는
classifier tolerance가 아니라 candidate compaction sort와 gate-local
allocation/copy workspace 재사용이다. profiler 자체도 kernel stage와
allocation/free/copy/synchronization 비율을 hash-bound manifest로 기록한다.
paired profile 요약은
`data/processed/jetson/cuda_profile_pair_20260726T_sorted_inverse_fast_path_v1_exploratory.json`
(SHA-256
`2e81b60830e4b74ffa942fd6e037b9f2b6bbf64285e81564cfce1ab2e753055e`)에
봉인했다.

external target에서 candidate가 모두 exact active이면 compaction
mark/scan/scatter를 생략하고 candidate payload와 logical-ID buffer를 그대로
publish하는 두 번째 exact 경로도 구현했다. commit counter는 전체 transaction이
성공한 뒤에만 증가하며, partial-active, toggle-off, overflow와 allocation
failure에서는 0을 유지하고 기존 deterministic compaction 또는 rollback으로
fail closed한다. q18/b10/external-H, 네 density, 같은 binary의 3 warm-up+
20 alternating pair A/B에서 on/off와 dense의 full-state digest가 모두 같고
false-zero는 0이었다. density별 paired off/on median은
1.160/1.045/1.023/0.970×, 네 median의 geometric mean은 1.047×였고,
off/on peak-allocation ratio는 1.677/1.668/1.644/1.499×였다. 즉 이 경로는
낮은 density에서 시간과 transactional peak를 줄이지만, full density에서는
시간상 손해이므로 density-aware 선택이 필요하다. raw aggregate SHA-256은
`29e5c1b32b0367080978bbf7ef0dca3a1f474eb2304b4d24fa41915d18350587`,
processed SHA-256은
`882faa41d9ebdd4b4bf73125bc2d50ad7de467ead8e57834250cb4b74cd6913b`이며
`data/raw/jetson/direct-publication-ab/20260726T-same-binary-v1-exploratory`와
`data/processed/jetson/direct_publication_ab_20260726T_same_binary_v1_exploratory.json`
에 봉인했다.

같은 정책의 Nsight pair는 compaction 관련 4개 kernel stage를 제거하고
전체 kernel time을 5.373→4.351 ms로 19.03% 줄였지만, CUDA API total은
234.455→247.253 ms로 5.46% 늘었다. allocation/free와 launch call은 각각
3,328→2,808, 1,664→1,144로 줄었으나 남은 allocation latency variance가
end-to-end gain을 가렸다. 이 결과는 “kernel 제거=system speedup”으로
해석하지 않으며 reusable workspace가 다음 C4 실험임을 직접 정한다.
profile 요약은
`data/processed/jetson/direct_publication_profile_pair_20260726T_v1_exploratory.json`
(SHA-256
`56f1057baa4ba00155ed137d68f372042338fbd6972baf890aa8445404c9df27`)에
봉인했다. 위 두 A/B 모두 clock 미고정 exploratory mechanism evidence다.

reusable gate-orbit/audit workspace까지 포함한 현재 exact binary는
q18/20/22/24/26, FP64, \(b=8\)에서 affine-reversible, fixed-Hamming,
heavy-tail-monomial을 cuStateVec과 같은 순서 교차 pair로 비교했다. 15개
cell의 3 warm-up pair, 10 measured pair와 backend별 timer-external full-state
replay는 90 warm-up + 300 timed + 30 replay, 총 420 task다. 150개 measured
pair와 30개 replay가 모두 PASS했고, exact 계약은 deliberate deletion 없이
\(F=1\), structural false-zero 0을 유지했다. q18의 family별 paired median은
0.723/0.594/0.491×로 **세 family 모두 음성 결과**였지만, 처음 관측된
median crossover는 모두 q20이었다. q18→q26 median은 각각
0.723→142.671×, 0.594→94.458×, 0.491→43.457×였다. q26의
peak-memory 절감은 99.996/99.932/90.509%, persistent-memory 절감은
99.998/99.992/99.772%였다. 전체 150 pair의 geometric mean은 6.578×다.

이 수치는 bounded/small support인 세 선택 family에서 dense denominator가
qubit 수와 함께 증가할 때의 **exploratory exact scaling**이지 일반 회로
speedup이 아니다. 특히 heavy-tail q20은 runtime median이 1.078×로
역전됐어도 peak-memory reduction은 -255.1%, 즉 sparse peak가 dense의
약 3.551×였다. 음성 q18 pair 30개와 이 memory expansion을 artifact에서
제거하지 않는다. log2 paired-median fit의 equal-time crossover
q=18.586/18.977/19.490도 관측 q18–q26 안의 기술적 model summary일 뿐
production dispatch threshold나 외삽 claim이 아니다. seed 1개, thermal
block 1개, unlocked clocks이므로 `exploratory_only`,
`promotion_eligible=false`다.

raw directory는
`data/raw/jetson/exact-qubit-scaling/20260726T-workspace-v2-exploratory`,
raw inventory SHA-256은
`cc1c2cffc566d6fa1fe88c982cf10944bb1a8c90f36705771048c4d1d5d3ca00`다.
processed authority는
`data/processed/jetson/exact_qubit_scaling_20260726T_workspace_v2_exploratory.json`
(SHA-256
`0a1731be4c16108434bc6aec768ea524044f3fa588aea4ae48f125eac6ded233`)이다.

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
  schema_version
  receipt_id
  gate_index
  operation_index
  contract_id
  pre_semantic_generation
  post_semantic_generation
  method
  candidate_pre_norm2_lower
  removed_norm2_upper
  removed_mass_fraction_upper
  local_overlap_abs_lower
  local_fidelity_squared_lower
  trace_distance_debit_upper
  cumulative_debit_before
  cumulative_debit_after
  policy_digest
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

### 1.3 density, uniqueness와 candidate expansion

한 density로 sparse 효과를 설명하지 않는다.

\[
\rho_b=A/L,\qquad
\rho_a=\mathrm{nnz}(\psi)/2^n,\qquad
\rho_{\mathrm{in}}=\rho_a/\rho_b,\qquad
\rho_o=O_{\mathrm{active}}/O_{\mathrm{logical}},\qquad
\rho_u=U/A.
\]

- \(\rho_b\): active block density. persistent block payload와 active-ID가
  주로 이 값에 비례한다.
- \(\rho_a\): amplitude density. per-amplitude/top-\(k\) scheme의 실제 support다.
- \(\rho_{\mathrm{in}}\): active block 안 occupancy. block 내부 zero 낭비와
  block-size 선택을 설명한다.
- \(\rho_o\): complete gate-orbit density. 실제 launch 가능한 orbit 수와
  exact skip 기회를 설명한다.
- \(\rho_u\): active block 중 bytewise-unique payload 비율. \(U\)는
  collision-verified unique payload 수이며 \(1-\rho_u\)가 structural
  sharing opportunity다. 아직 구현되지 않았으므로 현재 artifact에서는
  측정값이 아니라 open checkpoint다.
- candidate expansion \(\chi=C/A\): 한 gate가 active block 하나당 얼마나
  많은 candidate를 만드는지 나타낸다.

향후 exact payload interning의 persistent memory 모델은 \(ABs\)가 아니라

\[
M_{\mathrm{share}} =
UBs + A M_{\mathrm{ref}} + M_{\mathrm{hash}} + M_{\mathrm{COW}}
\]

이다. hash는 후보 검색일 뿐이고 bytewise equality가 최종 exact authority다.
같은 payload라는 이유만으로 gate 연산 결과를 재사용하지 않는다. output reuse는
complete orbit tuple, controls, gate digest와 normalized phase가 모두 같을
때만 별도 증명을 통해 허용한다.

독립 amplitude 활성 확률이라는 단순 모델에서 \(k\)-target mixing gate의
orbit 크기 \(d=2^k\)에 대해

\[
\rho_o^{\mathrm{iid}}=1-(1-\rho_a)^d
\]

이다. 따라서 one-target은 \(2\rho_a-\rho_a^2\), two-target은
\(4\rho_a-6\rho_a^2+4\rho_a^3-\rho_a^4\)이고, amplitude density보다
실행해야 할 orbit density가 더 빨리 증가한다. 이는 policy authority가
아니라 calibration용 모델이다. 실제 quantum state support는 강한 상관과
대칭을 가지므로 결과에는 measured \(\rho_o\)와 iid prediction error를 모두
기록한다.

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

pruning도 공짜인 주기적 maintenance로 취급하지 않는다. 현재 gate \(g\)에서
scheme \(s\)를 실행할 조건은 calibration uncertainty까지 포함해

\[
T_{\mathrm{select}}^{(s)}+T_{\mathrm{publish}}^{(s)}
+T_{\mathrm{convert}}^{(s)}
<
\sum_{j=g+1}^{g+H}
\left(\widehat T^{\mathrm{without}\ s}_j-
      \widehat T^{\mathrm{with}\ s}_j\right)-U_s
\]

materialization/dense conversion까지의 보수적 horizon이고 \(U_s\)는
calibration/OOD uncertainty다. 즉, projection 직후 한 gate만 빨라지는지가
아니라 앞으로 피할 orbit, payload byte와 allocation이 selection/sort 비용을
상환하는지를 본다. 예측은 이 cost gate에만 관여하며 삭제 권한은 실제
measured mass와 ledger에 있다.

메모리도 두 축으로 고정한다.

- persistent: active payload + IDs + inverse + phase/frame + controller state
- peak: persistent + candidates + sort/select + scan + duplicate reduction +
  next inverse + basis/codec workspace + allocator physical residency

zero block 미할당은 persistent memory를 줄이지만 candidate expansion 때문에
peak가 dense를 넘을 수 있다. “memory saving”은 persistent와 peak를 항상
함께 제시한다.

### 1.4 Density–gate decision map

절대 density threshold를 논문에 하드코딩하지 않는다. block size, gate
signature, precision, conversion cost가 묶인 Jetson calibration table을
기준으로 다음 상대 구간을 판정한다.

| 관측 구간 | 우선 전략 | 실제로 피하는 것 | 전환/중단 조건 |
|---|---|---|---|
| \(\rho_b,\rho_o\) 매우 낮음 | exact complete-orbit sparse | zero orbit compute, payload allocation/read/write | join/launch overhead가 dense payload pass보다 커지기 전 |
| support-preserving gate epoch | exact affine–phase/frame | payload pass 전체 | boundary materialization을 남은 epoch가 상환하지 못할 때 |
| \(\rho_b\) 낮고 \(\rho_{\mathrm{in}}\) 높음 | block sparse + block retained mass | low-mass block과 future orbit | ledger 또는 opportunity cost gate 실패 |
| \(\rho_b\) 높고 \(\rho_{\mathrm{in}}\) 낮음 | amplitude/subtile top-\(k\) 후보 | block 내부 zero work와 over-allocation | selection workspace가 peak/dense를 넘으면 제거 |
| moderate/irregular | regular core + residual cleanup | bulk path divergence와 irregular tail | measured regularization 이득이 reorder/restore보다 작을 때 |
| \(\rho_b,\rho_o\) 높음 또는 support collapse | cuStateVec dense | sparse metadata/compaction 자체 | 아래 amortized dense inequality가 참일 때 |

sparse에서 dense로 전환할 때는 세 gate의 단순 density streak가 아니라 남은
horizon에서

\[
C_{s\rightarrow d}+\sum_{j=g}^{g+H}\widehat T_{d,j}
<
\sum_{j=g}^{g+H}\widehat T_{s,j}-U_{s,d}
\]

를 만족해야 한다. hysteresis와 minimum residence를 두고 v1은 one-way
fallback을 유지한다. 반대로 density가 같아도 monomial/diagonal gate는
payload-stationary frame으로 이길 수 있고, external mixing gate는
\(\chi\), sort와 compaction 때문에 질 수 있다. 따라서 Figure와 결과 표는
density만으로 policy를 설명하지 않고 gate algebra, locality, \(\rho_o\),
\(\chi\), horizon을 함께 기록한다.

opportunity controller는 state 삭제를 직접 결정하지 않는다. immutable
scheduled-circuit digest와 evaluation-disjoint calibration cell을 읽어
`mass/select를 시도할 가치가 있는가`만 제안한다.

```text
candidate orbit/ID construction
        ↓
cost-only opportunity decision
        ├── attempt: actual block mass → selection → ledger admission
        └── decline: support-only exact classifier
                          ↓
                    independent zero witness/veto
                          ↓
              exact-zero compaction or direct publication
```

다음 경우에는 prediction 없이 exact support-only 경로로 fail-closed한다.

- exact contract 또는 `minimum_retained_mass == 1`
- remaining budget/horizon이 0
- planned gate digest가 actual schedule과 불일치
- \(\rho_b,\rho_{\mathrm{in}},\chi\)가 calibration domain 밖
- predicted post-projection support 감소가 0
- conservative future saving이 projection upper cost + uncertainty 이하

support-only는 norm/sort만 생략한다. general mixing gate가 cancellation으로
exact zero를 만들 수 있으므로 actual-value classifier는 생략하지 않는다.
삭제 후보는 classifier와 다른 reduction의 second-pass payload witness가
publication 전에 다시 읽고, nonzero를 하나라도 찾으면 삭제를 veto하고
false-zero event를 증가시킨다. signed-monomial support certificate만 이
post-gate scan 자체를 안전하게 우회할 수 있다.

현재 source에는 support-only classifier, 독립 witness/veto, fault injection,
counter와 CLI/config/policy-digest A/B bit가 구현되어 있다. 또한
`mass_epoch_scoped`는 gate-semantic opportunity, static future-work upper
bound, actual deletion ROI와 OOD exact fallback으로 projection 시도 여부를
결정한다. 다만 이 controller는 현재 analytic exploratory policy다.
evaluation-disjoint calibration table, measured selection/byte model,
uncertainty와 learned/offline-oracle regret 비교는 아직 열려 있다. 따라서
“cost-only opportunity primitive와 analytic controller를 구현했다”까지가
현재 범위이며, “calibrated joint controller를 완성했다”고 주장하지 않는다.

### 1.5 Gate-semantic taxonomy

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

### 1.6 권한 분리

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
bounded registry는 research work 70편 이상, vendor baseline과 patent
disclosure를 함께 추적한다. 이는 “웹 전체 조사 완료”가 아니라 named seed와 한정된 snowball의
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
| GMR | lossless row/column permutation으로 crossbar utilization 향상 | wire/index/physical-slot permutation의 net-cost baseline | 일관된 quantum map만 exact; runtime amplitude zero 권한 없음 |
| PowerInfer | hot/cold placement, async prediction, heterogeneous paths | hot gate/layout cache, async metadata prep | 없음 |
| DejaVu/ShadowLLM | per-layer async mask와 early global shadow, global-vs-layer budget | cost-only gate-horizon proposal, global-vs-local budget ablation | 없음 |
| DAWS | dense/sparse/drop의 3-tier activation--weight routing | exact/full, budgeted sparse, receipt-bound deletion 경로를 분리 | AI local/task error는 squared state fidelity가 아님 |
| WAS | sensitivity-aware nonuniform sparsity scheduling | gate family/epoch별 global ledger 배분 baseline | optimizer는 삭제 권한이 없고 measured mass가 필요 |
| Sparsing Law | quality floor별 realized activation density | fidelity floor별 amplitude/block/orbit density 보고 | perplexity-conditioned sparsity를 \(F\)로 바꿔 부를 수 없음 |
| CATS/TEAL | context/magnitude threshold와 실제 sparse kernel | fixed threshold와 training-free magnitude baseline | dense state 대비 approximate |
| WINA | activation magnitude × downstream weight-column norm | amplitude mass와 gate-aware saliency의 degeneracy test | 없음 |
| LaRoSA | layerwise orthogonal rotation 뒤 top-\(k\) | S7 fixed-basis 대비 rotation+top-\(k\) baseline | truncation은 approximate |
| SparseInfer | packed sign predictor, tunable conservativeness | cheap cost shadow/negative control | 없음; semantic skip은 approximate |
| Grasp | magnitude group와 outlier-aware predictor | block/group feature, irregular cleanup | 없음 |
| MInference | offline sparse-pattern portfolio + runtime index | gate-algebra별 kernel portfolio와 runtime orbit metadata | attention-mask quality는 unitary-state fidelity가 아님 |
| SpAtten | cascade token/head pruning + progressive precision | budgeted multi-stage screening과 regular core/residual ablation | exact mode에서 cascade deletion 금지 |
| oFFN | FFN weight static reorder와 activity/outlier clustering | qubit/index/block의 profile-guided static grouping | 일관된 permutation만 exact |
| R-Sparse | sparse/low-rank per-layer recipe | gate/phase별 scheme recipe의 평가 형식 | tiny full-rank unitary에 low-rank residual을 직접 적용하지 않음 |
| WiSparse | saliency와 mixed-granularity sparsity allocation | uniform threshold 대신 gate/phase-sensitive budget allocation | 없음 |
| SVD contextual predictor | calibrated low-rank activation prediction | predictor latency/OOD/held-out violation audit | statistical prediction은 exact proof가 아님 |
| DAC'26 moderate sparse GPU | regular sparse core + irregular residual, density crossover | moderate density의 regular CUDA core/cleanup 분리 | pruning이 만든 sparsity는 approximate |
| ICLR'25 2:4 activation / ACL'26 flexible N:M activation | intrinsic zero 우선, regular core+residual, 2:4–16:32 accuracy–structure sweep | measured-zero subtile packing과 구조별 fidelity/metadata/net-time ablation | 자연 exact zero만 exact; N:M을 맞추기 위한 nonzero 삭제는 approximate |
| Euro-Par'26 N:M search–kernel co-design | micro-dense Tensor-Core dataflow와 latency-budgeted layerwise sparsity search | regular subtile 후보와 end-to-end budget constrained scheme search | N:M state pruning과 latency search는 approximate |
| Sparse Tensor Core | deliberate structured pruning + hardware | later approximate operator baseline | state exactness 없음 |

사용자가 제시한
[oFFN](https://doi.org/10.1145/3779212.3790194)은 ASPLOS 2026 논문이다.
공식 metadata/프로그램/기관 설명으로 activation-vector outlier dimension과
output-neuron activity를 이용한 static weight-axis grouping, 유사 sparsity
neuron clustering과 Tensor/CUDA 상보 실행을 확인했다.
이 환경에서는 ACM full text가 access-control로 열리지 않았고 공개 author
PDF/artifact도 찾지 못했다. 따라서 세부 layout, restore, metadata와 compaction
비용, runtime hot/cold switching과 batch 적응은 `not_verified`로 남긴다.

추가 recent delta는
[DAWS](https://aclanthology.org/2026.acl-long.378/),
[WAS](https://aclanthology.org/2025.emnlp-main.57/),
[Sparsing Law](https://proceedings.mlr.press/v267/luo25i.html),
[MInference](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5dfbe6f5671e82c76841ba687a8a9ecb-Abstract-Conference.html),
[SpAtten](https://doi.org/10.1109/HPCA51647.2021.00018),
[R-Sparse](https://arxiv.org/abs/2504.19449),
[WiSparse](https://arxiv.org/html/2602.14452),
[SVD contextual predictors](https://arxiv.org/html/2603.14110),
[moderately unstructured sparse GPU kernels](https://arxiv.org/abs/2607.08786),
[2:4 activation sparsity](https://arxiv.org/abs/2503.16672),
[flexible N:M activation sparsity](https://aclanthology.org/2026.acl-industry.17/),
[N:M search–kernel co-design](https://arxiv.org/abs/2607.12505)다.
이들은 sensitivity-aware budget, predictor calibration, regular core +
irregular residual, intrinsic-zero 우선 구조화, 2:4–16:32 granularity sweep,
micro-dense execution, moderate-density crossover와 latency-constrained
sparsity allocation을 강화하지만 모두
quantum exact deletion authority와는 무관하다.

quantum에 옮길 핵심은 “gate matrix를 AI weight matrix처럼 reorder”가 아니다.
1–2 target gate matrix는 2×2/4×4로 작다. 옮길 대상은 다음이다.

1. logical qubit → state-index bit의 static placement
2. proof-valid gate scheduling과 monomial epoch grouping
3. logical block ID → physical slot ordering
4. regular dense/subtile path와 irregular sparse cleanup 분리
5. density union, prediction overhead와 conversion break-even 측정

추가 AI checkpoint는
[DejaVu](https://proceedings.mlr.press/v202/liu23am.html),
[ShadowLLM](https://aclanthology.org/2024.emnlp-main.1068/),
[CATS](https://openreview.net/forum?id=v3w2a7EInO),
[TEAL](https://arxiv.org/abs/2408.14690),
[WINA](https://arxiv.org/abs/2505.19427),
[LaRoSA](https://proceedings.mlr.press/v267/liu25cj.html)다. 이들을 그대로
복제하지 않는다.
unitary \(U\)는 모든 column에 \(\lVert U_{:,i}\rVert_2=1\)이므로 WINA식
\(|\psi_i|\lVert U_{:,i}\rVert_2\) score는 \(|\psi_i|\)로 퇴화하고, 이후
unitary도 \(L_2\) error를 보존한다. 따라서 state-global fidelity에서 semantic
saliency는 실제 removed mass이고, quantum-specific controller가 더해 볼 것은
그 debit으로 앞으로 피할 orbit, payload byte와 allocation뿐이다. 이
degeneracy는 test로 확인하고 gate-column weighting이 mass-only와 다르지 않으면
candidate에서 제거한다.

### 2.2 Direct quantum baselines

| Work | 이미 차지한 scope | sparseQ 비교 축 |
|---|---|---|
| Jaques–Häner, qblaze | exact sparse arrays, phase/permutation queue, sampled cost policy | same-GPU queue/flush/materialization |
| Q-GPU | GPU zero chunk, qubit involvement, gate reorder, compression | structural never-involved interval 대 runtime block support와 planner net cost |
| GraFeyn | exact parallel sparse/hybrid simulation과 density crossover | common circuit의 end-to-end time/memory |
| SparQSim/QPlayer | realized/nonzero sparse state | representation and gate coverage |
| Lazy Qubit Reordering | dependency-preserving dense distributed communication reorder | Perlmutter reorder baseline; sparse arithmetic omission과 분리 |
| QuIDD/QMDD/MQT DDSIM/FlatDD/LIMDD | decision-diagram canonical sharing, variable order와 simulation path | block-payload interning/COW의 uniqueness–time frontier; DD 전체 구조를 새 것으로 주장하지 않음 |
| affine tracker, Maestro | support/backend prediction | cost-only selector regret |
| cuStateVec | dense GPU matrix/permutation/distributed baseline | fastest dense denominator |
| integrated-GPU cache-locality partitioning | dense state partition/reorder for cache locality | block-geometry and q-scaling denominator; state-zero saving으로 오인 금지 |
| empirical GPU selector/fusion/adaptive precision | runtime backend choice, DAG fusion, precision/memory fallback | selector overhead와 exact FP64 sparse advantage 분리 |
| AALC, SC19 compression, BMQSim | lossy state compression | iso-fidelity/iso-memory codec cost |
| Ferreira, TruSTS | top-\(k\), retained mass, sparse tensor | sort/temporary support/achieved fidelity |
| BASS | local basis adaptation + top-\(k\) | RDM/basis/gate-conjugation cost |
| Qrack SDRP | approximate representation switching | fidelity and conversion baseline |
| Sparse VQE/SWCS | cutoff/energy-oriented chemistry sparse states | task metric, not generic fidelity |

### 2.3 Scheme portfolio

| ID | Scheme | Contract | 현재 상태 | expected saving | mandatory cost |
|---|---|---|---|---|---|
| S0 | dense custom/cuStateVec | exact | 구현·차분·측정 | baseline | full payload |
| S1 | exact complete-orbit zero skip | exact | 구현·차분·측정 | compute + persistent payload | orbit join, metadata |
| S2 | exact monomial frame/queue | exact | exact backend 구현; budgeted signed-monomial bypass 구현 | payload pass 제거/지연 | proof, frame boundary |
| S3-W | exact wire placement | exact | 구현·탐색; one-shot R1만 측정 | target locality, longer sparse epoch | planner, circuit rewrite, inverse map |
| S3-S | proof-valid gate scheduling | exact | 구현·탐색; one-shot R2만 측정 | monomial/diagonal epoch 연장 | dependency proof, schedule, FP-order audit |
| S3-P | logical block ID → physical-slot layout | exact | **미구현** | coalescing, warp balance, regular core | reorder, inverse rebuild, restore |
| S3D | collision-verified payload sharing | exact | **미구현** | identical block payload 한 번만 저장 | strong hash, byte equality, refcount, COW |
| S4 | exact sparse + dense fallback | exact | one-way/multi-signature 구현; regret open | adverse loss 제한 | conversion + regret |
| S5-T | block retained mass + trace-v2 | fidelity tiers | CPU/GPU 구현·차분; 방향성 반올림 production reseal 진행 | block payload와 future orbit 제거 | norm interval, selection, trace ledger, witness |
| S5-A | retained mass + Fubini--Study angle ledger | fidelity tiers | **미구현 ablation** | 여러 projection에서 S5-T보다 덜 보수적 | angle bound, 별도 digest/receipt |
| S5-C | benefit/mass global allocation | fidelity tiers | **미구현** | 같은 fidelity debit의 future cost saving 극대화 | offline/online allocation, regret |
| S6 | fixed-threshold/fixed-\(k\)/retained-mass amplitude·subtile top-\(k\) | fidelity tiers | CPU global amplitude retained-mass oracle 구현·테스트; GPU publication 미구현 | 더 높은 intra-block sparsity | selection, sort, duplicate sum |
| S7 | basis-adaptive top-\(k\) | fidelity tiers | 미구현 | fixed basis보다 support 집중 | RDM, basis update, conjugation |
| S8 | lossy block codec | fidelity tiers | 미구현 | memory/I/O | encode/decode, error receipt |
| S9 | joint controller | all | exact portfolio + mass-epoch ROI controller 구현; learned/oracle regret open | Pareto path 선택 | feature, policy, OOD, conversion |

N:M Tensor Core state sparsity는 초기 mainline이 아니다. 2×2/4×4 gate matrix와
unstructured runtime state support에 바로 맞지 않으며 deliberate structure
creation이 필요하다. 다만 ICLR'25 2:4 activation 결과처럼 이미 자연 zero인
subtile은 추가 삭제 없이 exact structured pack 후보가 될 수 있다. 2:4, 4:8,
8:16, 16:32를 모두 sweep하고 natural-exact coverage, 추가 removed mass,
residual payload, pack/restore와 net time을 분리한다. 가져올 것은 N:M 자체의
exact authority가 아니라 regular metadata, micro-dense execution,
regular-core/residual 분리와 permutation/search–kernel co-design이다.
S3D와 S5–S9를 닫은 뒤 별도 checkpoint에서만 검토한다.

### 2.4 Approximation allocation checkpoints

S5–S8은 한 번에 합치지 않고 각 fidelity tier에서 다음 순서로 비교한다.

1. fixed value threshold
2. fixed global \(k\)
3. measured retained-mass top-\(k\)
4. block, subtile, amplitude granularity
5. uniform per-gate budget
6. gate/phase-aware budget
7. online benefit/debit policy
8. small-circuit offline knapsack oracle

online score의 benefit은 horizon 안의 predicted avoided active orbit,
payload byte, allocation과 conversion이고 debit은 실제 measured distance
receipt다. ShadowLLM의 global-vs-layer allocation은 quantum에서는
global-circuit ledger와 per-gate local spending의 ablation으로 옮긴다. 모든
결과는 requested tier가 아니라 achieved squared fidelity로 정렬한다.
매 gate 전후 \(\rho_a,\rho_b,\rho_{\mathrm{in}},\rho_o,\chi\)와

\[
\text{projection-yield} =
\frac{\text{realized future avoided orbit/byte cost}}
     {\text{selection+publication+conversion cost}}
\]

를 기록한다. `projection-yield ≤ 1`이 held-out cell에서 반복되면 해당 scheme
또는 trigger를 제거한다. exact/QPlayer/qblaze/Q-GPU와
approximate SWCS/Ferreira/TruSTS/BASS는 공통 직렬화 회로와 full-state
differential/achieved-fidelity contract를 통과한 경우에만 timing baseline이
된다.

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

oFFN에서 확인해 가져오는 것은 “큰 weight matrix의 값을 재배열한다”는
표면적 연산이 아니라, profile에 따라 activity/outlier group을 정적으로
재배열해 hardware-friendly 실행 형태를 만드는 원리다. regular core와
irregular residual의 분리는 별도 Moderate-SpMM 계열에서 가져온다. 아래 표는
두 아이디어를 혼합 귀속하지 않고 각각 독립 ablation으로 평가한다.

| AI 원리/출처 | quantum 대응 | exact 조건 | 반드시 charge할 비용 |
|---|---|---|---|
| oFFN activity-profiled group | 자주 mixing되는 logical qubit을 low index bit에 배치 | 전 gate/control/output에 동일 wire bijection | circuit rewrite, initial/final map |
| oFFN outlier-aware static group | logical block ID와 physical slot을 warp-balanced order로 배치 | logical ID semantics와 inverse를 보존 | ID sort, inverse rebuild, restore |
| GMR row/column clustering | logical wire/index permutation으로 regular tile 점유율을 높임 | gate/control/sample/export까지 같은 bijection | planner, inverse map, changed locality |
| multi-layer reorder의 joint grouping | commuting gate를 monomial/diagonal epoch로 묶기 | dependency/commutation proof | scheduler, changed FP order audit |
| Moderate-SpMM regular core + residual | common locality kernel + irregular candidate cleanup | 두 경로가 complete orbit을 합쳐 정확히 덮음 | partition, residual launch, merge |

작은 \(2\times2/4\times4\) gate matrix 자체의 row/column을 임의로 정렬하는
것은 mainline 전략이 아니다. 이는 state basis까지 함께 바꾸지 않으면 다른
unitary이며, basis를 함께 바꾸면 모든 후속 gate conjugation과 복원 비용이
생긴다. 따라서 “matrix reordering” 결과는 wire/index/layout/schedule
reordering과 approximate basis adaptation으로 명확히 분리해 보고한다.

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

### 3.5 Reordering comparison and kill matrix

각 회로는 원래 순서를 denominator로 두고 다음을 누적 조합하기 전에 하나씩
분리한다.

1. `R0 original`: identity wire, original gate order, sorted logical IDs
2. `R1 wire`: static qubit placement만
3. `R2 schedule`: proof-valid gate scheduling만
4. `R3 physical-slot`: physical slot/group regularization만; 현재 미구현
5. `R4 wire+schedule`: 현재 구현된 exact 조합; block layout을 포함하지 않음
6. `R5 basis`: 별도 approximate S7; exact C5 조합으로 표기하지 않음
7. `R* offline oracle`: small circuit upper bound, production 결과 아님

각 row는 preprocessing, payload transpose, frame boundary, inverse restore,
peak workspace를 포함한 end-to-end time을 보고한다. 다음 중 하나라도
만족하지 못하면 controller candidate에서 제거한다.

- dense/full-state differential 또는 registered fidelity contract 통과
- transform 후 \(\rho_b,\rho_a,\rho_{\mathrm{in}},\rho_o,\chi\) 변화가
  실제 trace에 관측
- avoided payload/DRAM byte가 transform byte보다 큼
- same-scope wall time 또는 peak memory 중 적어도 한 축 Pareto improvement
- held-out family에서 catastrophic regression을 dense fallback으로 제한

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
- `block_sparse` / `block_sparse_cuda`
- `block_sparse_budgeted` / `block_sparse_budgeted_cuda`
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
- `verification_mode`, `verified_gate_count`, per-gate/final-state 검증 scope
- normalized computational-basis Born-distribution total variation
- maximum single-qubit \(Z\)-expectation error와 Hamming-weight expectation error
- Hellinger, empirical-sampling/energy/success error는 구현된 campaign에서만
- exact structural false-zero counter

authority:

- `certificate`, `actual_exact`, `approximation_receipt`, `cost_only`
- proposal source와 semantic commit source를 따로 기록

### 4.4 Timing roles

하나의 digest에 세 role을 묶는다.

1. `timed`: trace-off, planner/strategy 고정, latency eligible. C9 timed
   record는 gate verification과 final export를 모두 끄고
   `verification_mode=none`, `verified_gate_count=0`만 허용한다.
2. `correctness_replay`: timer 밖 dense oracle 비교. 현재 C9는 q≤24에서
   각 gate 직후 CPU dense differential을 실행하고, 별도의 final-state
   differential/export 뒤 normalized Born-distribution TV, 최대 single-qubit
   \(Z\) expectation error, Hamming-weight expectation error를 계산한다.
3. `support_trace_replay`: trace-on, density/candidate/certificate 수집,
   timing ineligible

q>24에서 메모리 때문에 every-gate CPU replay를 실행할 수 없는 future
approximate campaign은 네 번째 `accuracy_checkpoint_replay`를 두어 registered
interval마다 dense overlap을 계산한다. 현재 C9 q22/q18 production schedule은
이 축약 경로를 쓰지 않는다. 모든 replay/export/distribution/observable 비용은
simulator timed region 밖의 validation time으로 분리한다.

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
- q≤24 C9: `per_gate_cpu_dense_and_final_state_differential`로 모든 gate를
  CPU dense와 대조하고 `verified_gate_count == gates_applied`를 요구한 뒤,
  별도의 final-state differential/export를 수행
- 가능한 q25–q26: registered checkpoint와 final state dense 비교
- q27 이상: local memory가 허용하는 범위에서 final/checkpoint 또는 ledger
  validation; full overlap이 없으면 `estimated`, `bounded`, `not_measured` 중 하나
- FP32 relative \(L_2\le10^{-5}\), FP64 \(\le10^{-12}\)
- exact: norm/fidelity + structural false-zero 0
- approximate: achieved \(F\) target, budget violation 0, normalized Born-distribution
  TV, maximum single-qubit \(Z\) error, Hamming-weight expectation error
- empirical shot sampling accuracy는 sample count/seed/CI contract가 구현될
  때까지 open이며 위 full-distribution metric으로 대체했다고 주장하지 않음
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
| C0 | scope/literature/paper-format freeze | **PASS — CURRENT CONTROLLER/DD/N:M/PREVIOUS-PAPER FORMAT VERIFIED; SUBMISSION REFRESH OPEN** | paper build, readable intro table, four-panel overview + component zooms, literature ledger, contract freeze | claim 축소/문헌 갱신 |
| C1 | clean source + reproducible baseline | **BASELINES IMPLEMENTED; RESEAL OPEN** | clean Git SHA, strict build/tests, env manifest, cuStateVec denominator | production claim 금지 |
| C2 | exact correctness authority | **IMPLEMENTED/TESTED; CLEAN-SHA ACCEPTANCE OPEN** | structural false-zero 0, q≤20 exhaustive/randomized differential | mechanism 수정 |
| C3 | density/evidence observability | **PARTIAL — FOUR-DENSITY A/B + PROFILE + EXPLORATORY q18–q26 BINDING COMPLETE** | planner-on digest-matched timed/replay/trace, four densities와 \(\chi\) | 성능 claim 금지 |
| C4 | production exact sparse engine | **PARTIAL — SORT/DIRECT-PUBLISH/GATE-SCRATCH + EXPLORATORY q18–q26 COMPLETE; STRONG-BASELINE GATE OPEN** | no \(O(L)\) planner metadata, exact peak accounting, strong baseline | production approximate claim 보류 |
| C5 | exact transformation planner | **EXPLORATORY R0/R1/R2/R4(wire+schedule) COMPLETE; S3-P/S7 OPEN** | wire/schedule/physical-slot semantics + net-time ablation | losing transform 제거 |
| C5D | exact payload structural sharing | **NOT IMPLEMENTED — LITERATURE/DESIGN GATE OPEN** | collision-verified equality, refcount/COW rollback, \(\rho_u\) frontier | dedup claim 제거 |
| C6 | approximation contract/ledger | **TRACE-V2 + q≤24 EVERY-GATE/FINAL-STATE C6.4 IMPLEMENTED/TESTED; CLEAN-SHA C9 RESEAL OPEN** | exact rational target, directed bounds, transactional receipt, every-gate dense replay violation 0 | approximate claim 봉인 |
| C7 | approximate scheme portfolio | **RETAINED-MASS + MASS-EPOCH ROI CONTROLLER EXPLORATORY COMPLETE; GPU AMPLITUDE/BASIS/CODEC OPEN** | S5–S8 isolated correctness/cost tests | loser scheme 제거 |
| C8 | Jetson calibration | **CLEAN-SOURCE V4 q22 PLANNER-OFF EXTERNAL-RZ ISOLATION PASS; PLANNER-ON/MULTI-GATE OPEN** | disjoint calibration table, stable crossover, natural workloads | controller 보류 |
| C9 | fidelity-tier Pareto campaign | **TRACE-V1 PRODUCTION ATTEMPT STOPPED/INELIGIBLE; TRACE-V2 FRESH RUN OPEN** | achieved targets + sealed raw/processed/CI | target별 negative result 보고 |
| C10 | joint controller | **EXACT AUTO + ANALYTIC MASS-EPOCH ROI IMPLEMENTED; CALIBRATED/LEARNED/ORACLE REGRET OPEN** | policy overhead/regret/OOD gate | fixed best policy 사용 |
| C11 | paper artifact freeze | **DRAFT — CONTROLLER PIPELINE + 12 BODY-PAGE BUILD PASS; PRODUCTION EVIDENCE OPEN** | all claims trace to raw hash, ≤12 body pages excluding references, visual/citation audit | 미닫힌 claim 삭제 |
| C12 | Perlmutter promotion | **GATED** | local acceptance + 1 GPU reproduction | M2/M3 중단 |

dependency는 단순 직렬이 아니다. C6/C7의 correctness prototype과 C9의
exploratory smoke는 C4 production speed gate 전에 허용한다. 다만 approximate
performance claim, joint controller 학습, NVMe/MPI/Perlmutter 승격은
`C1 clean reseal + C2 + C3 + C4`를 모두 요구한다. 이 구분은 이미 수행한
vertical slice를 숨기지 않으면서도 실패한 exact production path 위에 논문
headline을 쌓지 않게 한다.

### C0 — Scope, literature, Previous Papers format

완료된 것:

- section별 TeX와 figure source 분리
- ScaleQsim/AURORA-Q의 논리 순서 감사
- Introduction cross-domain comparison table 추가
- AI/quantum Related Work 확장
- four-panel research architecture 추가
- exact/fidelity contract를 Background/Design/Evaluation에 연결
- oFFN/SparseInfer/Grasp와 AALC/SC19/TruSTS/Maestro primary-source delta
- multi-layer tensor reorder, Mera operator sparsity, BlkQSim storage-order
  baseline을 state sparsity와 구분
- current-binary mass-epoch/ROI-v2 density–speed–memory 및
  speed–memory–fidelity Introduction teaser로 교체
- exact authority, bounded approximation, DD sharing, AI N:M/reordering,
  activation prediction과 quantum exact/budgeted family를 분리한 intro table
- four-panel research architecture와 numbered exact-lane component zoom
- same-binary controller A/B JSON을 hash-bound TeX macro로 자동 연결
- `make -C paper check` 통과: OSDI 기준 본문/그림/표 12 pages 이하
  (references 별도), US-Letter, embedded fonts,
  unresolved citation/reference와 overfull box 0
- full PDF page-image visual audit와 four-panel title/layout 교정

남은 pass:

- exploratory Table 8은 qualified five-tier campaign 뒤 Pareto plot으로
  교체하고 workload×tier 전체 수치는 artifact CSV/JSON/appendix source에
  유지한다.
- public system name freeze
- full evaluation 전과 submission 30일 이내 literature refresh

### C1 — Reproducible source and baselines

완료:

- 기존 Git baseline과 strict CMake/Ninja build
- CUDA 13용 SBSA cuQuantum 26.06/cuStateVec 1.14 non-root 설치
- cuStateVec backend, sparse→cuStateVec conversion, conversion microbenchmark
- CPU/custom dense/cuStateVec full-state differential과 CLI integration test
- environment capture script와 source/config digest

남음:

1. 현재 worktree의 final source/paper/test audit를 통과한 뒤 한 clean SHA로
   봉인한다.
2. 그 SHA에서 compiler/CUDA/CMake/Ninja/json/CUB/cuQuantum version과 build
   fingerprint를 다시 캡처한다.
3. Release `-Wall -Wextra -Werror`, 전체 CTest, CPU ASan/UBSan,
   CUDA memcheck/initcheck/racecheck/synccheck를 하나의 manifest로 묶는다.
4. qblaze/Q-GPU/codec/basis baseline version과 timing scope를 registry에 고정한다.
5. false `sha256:`처럼 digest algorithm을 잘못 표기하는 evidence field가
   없는지 schema audit를 통과한다.

### C2 — Exact correctness

구현/테스트 완료:

1. backend-internal structural false-zero witness/counter와 fault injection
2. support certificate mask test
3. one/two-target, target placements, controls, signed-zero/subnormal/nonfinite
4. frame/queue/materialization/export/sample boundary
5. pre-publication rollback과 post-publication poisoned-state failure
6. sparse→dense conversion의 exact state/support digest
7. v12 budgeted 72 record의 독립 payload witness authority와
   false-zero/veto 0 계측
8. exact q18–q26 15개 cell의 30개 full-state replay, \(F=1\),
   structural false-zero 0

남은 acceptance는 clean production SHA에서 q4–q20 randomized/exhaustive
matrix를 다시 봉인하는 것이다.

false-zero 1건이면 C3 이후 실험을 중단한다.

### C3 — Density and evidence

완료된 기반은 timed/correctness role 분리, semantic/policy digest join,
gate trace, active/final/peak block density, candidate/support counter와 raw hash
manifest다. 네 density의 sorted-inverse same-binary A/B와 같은 binary/argv의
Nsight pair도 raw manifest와 processed SHA-256으로 묶었으며, profiler 결과는
`exploratory_only`와 `promotion_eligible=false`를 강제한다. 같은 정책으로
q18–q26 exact 420-task schedule도 raw inventory, 150 paired record, 30
timer-external full-state replay와 processed SHA-256까지 봉인했다.

남음:

1. planner-on을 production campaign policy로 명시하고 CLI default 여부를
   paper와 schema에 그대로 기록한다.
2. timed/correctness/support replay를 동일 digest로 join한다.
3. \(\rho_a,\rho_b,\rho_{\mathrm{in}},\rho_o,C/A\)를 per-gate trace로 완성한다.
4. certificate/orbit/candidate/survivor/skip counter를 모든 backend에 맞춘다.
5. logical/requested/allocator physical peak와 profiler DRAM byte를 분리한다.
6. trace-on overhead를 timing result에서 분리한다.

### C4 — Production exact engine

1. canonical owner atomic append를 deterministic owner-flag/scan/scatter로 교체
2. **부분 완료:** sorted publication의 중복 inverse radix sort를
   transactional strictly-increasing validation으로 교체했다. 정렬되지 않은
   경로는 generic radix build로 fail closed한다.
3. **완료:** all-active external candidate의 exact count 뒤 candidate
   payload/logical buffer를 직접 publish한다. partial-active는 기존
   deterministic compaction으로 fallback하고, failure는 rollback한다.
4. **KEEP/KILL 판정 완료:** gate-orbit/audit scratch와 deterministic compaction의
   index/sorted-ID/sorted-index/active-flag/scan-offset 5개 array는 resident
   high-water workspace로 재사용한다. Compaction workspace 증가는 gate
   commit 뒤에만 승격되며 cold/warm allocation-fault sweep, rollback,
   reinitialize와 retained/peak accounting을 FP32/FP64, b1/b3 cancellation
   geometry까지 검증했다. 반면 candidate payload/ID/phase와
   sparse-inverse publication은 **수동 resident pool 대상에서 KILL**한다.
   이 버퍼들은 transactional gate에서 old generation과 candidate generation이
   동시에 살아야 하고, 성공 시 candidate가 곧 committed generation이 되므로
   소유권을 유지한 pool은 losing/old generation을 추가로 붙잡아 peak를
   악화시킨다. 이후 allocator 최적화는 소유권을 바꾸지 않는 stream-ordered
   temporary arena 또는 CUDA allocation-latency 제거가 measured
   time/peak Pareto improvement를 동시에 보일 때만 재개한다.
5. fused exact any-nonzero classifier와 actual-value nonzero witness 비교
6. q62/b12/A=1→2→1 capacity smoke
7. internal/external/2-target density crossover 재측정
8. exact favorable 1.5×와 adverse auto overhead 10% gate 재평가

현재 v12 planner-on exact에서 affine reversible은 0.785×이고 natural
fixed-Hamming은 0.549×이므로 gate는 여전히 닫혀 있다. redundant inverse
sort 제거는 external-H mechanism A/B의 네 density paired-median 기하평균
1.171×, Nsight kernel-time 2.036× 감소로 원인을 확인했다. all-active direct
publication은 같은 네 density에서 geometric-mean 1.047×와 peak-allocation
1.50–1.68× 감소를 보였지만 full-density time은 0.970×였고 paired profile의
CUDA API total은 오히려 5.46% 늘었다. 모두 clock 미고정 single-gate
exploratory result이므로 production 승격 근거가 아니다.

gate scratch reuse를 포함한 q18–q26 exact scaling에서는 세 family 모두
q18 median이 0.723/0.594/0.491×로 느렸고 q20에서 처음 1을 넘었다.
q26 median은 142.671/94.458/43.457×, peak 절감은
99.996/99.932/90.509%였지만, heavy-tail q20 peak는 dense보다 3.551×
컸다. 150 pair의 6.578× geometric mean도 bounded/small-support 세 family,
single seed/block, unlocked clocks의 exploratory 결과다. 그러므로 C4는
production pass가 아니다. 같은 binary의 q20/b8/external-H FP32
gate-scratch reuse A/B(5 warm-up, 50 samples)는 density
1/64, 1/16, 1/4, 1에서 각각 1.004/1.006/0.992/1.023×에 그쳤고 retained
bytes는 증가했다. 따라서 resident metadata/CUB scratch는 allocation churn
제거를 위해 유지하되 이를 headline speedup으로 주장하지 않는다. 다음 C4
gate는 fixed-clock multi-seed/thermal block에서 held-out natural 및 adverse
family, dense-auto overhead를 함께 재측정하고, logical requested capacity와
process-global CUDA default-pool reservation을 분리해 보고하는 것이다.

### C5 — Exact transformations

1. **탐색 완료:** static R1 wire placement, proof-valid R2 DAG schedule,
   R4 wire+schedule과 canonical inverse export의 charged end-to-end ablation
2. static qubit placement greedy/beam/ILP oracle
3. epoch-wide gate–qubit hypergraph planner
4. payload-stationary frame/queue/forced materialization
5. R3 physical slot/block order와 regular-core/residual partition
6. R5 basis adaptation/rotation/conjugation/restore
7. preprocessing/restore 포함 end-to-end ablation

q18 세 family의 12개 R0/R1/R2/R4 correctness cell은 dense final-state 대조와
false-zero 0을 통과했다. R1의 charged speedup은 phase-locality 0.946×,
number-conserving 1.061×, QFT 0.995×였다. phase-locality의 block density는
3.125%→1.5625%, backend peak는 29.14% 줄었지만 변환/복원 비용 때문에 느렸다.
R2는 0.748/0.892/0.782×, R4는 0.744/0.956/0.774×여서 one-shot policy에서
prune한다. raw schedule/records/summary SHA-256은 각각
`a943df76a4504f0de73dd0b3da0e9a2375c920a8e9bb87d0320af09369f2e3a9`,
`9fa5a702fbfa3049ab8950913dddcd362898aafacc9c3f6f52b545aa2d4bc247`,
`abfef4b72b52ef5af3161090e6d16638acc37a8d677d703897426f5d066a10f6`다.
R3는 runtime physical ordering/byte accounting 부재, R5는 basis receipt
부재로 실행하지 않았고 명시적으로 blocked 상태를 기록했다. 모든 결과는
clock 미고정 exploratory smoke다.

transform은 dense oracle를 통과해도 net time 또는 peak memory를 개선하지 못하면
main controller option에서 제거한다.

### C5D — Exact payload structural sharing

기존 candidate-ID deduplication과 zero-block suppression을 “payload
deduplication”이라고 부르지 않는다. 이 checkpoint는 QuIDD/QMDD/MQT
DDSIM/FlatDD/LIMDD의 canonical sharing precedent를 인정하고, packed GPU
block substrate에서 다음의 더 제한된 mechanism을 검증한다.

1. immutable payload interning과 reference count
2. strong hash candidate lookup 뒤 full bytewise equality
3. normalized phase tag를 포함한 canonical identity
4. gate write 전 copy-on-write와 publication/rollback 원자성
5. collision, `+0/-0`, subnormal, `NaN/Inf`, stale reference와 allocation
   failure test
6. identical payload storage와 identical gate-orbit computation reuse를
   분리; 후자는 orbit/control/gate/phase digest가 모두 같을 때만 허용
7. \(\rho_u=U/A\), sharing ratio, hash/equality/COW time, peak/persistent
   memory와 dense/DD baseline 비교

near-duplicate/epsilon merge는 exact C5D가 아니다. 별도의 approximation
receipt로 local error를 측정하고 C6 ledger가 승인해야 한다. C5D가 구현되지
않으면 논문 제목·abstract·contribution에서 “deduplication system”을
주장하지 않고 future portfolio로만 남긴다.

### C6 — Approximation ledger

구현/테스트 완료:

1. immutable `AccuracyContract`, `ApproximationReceipt`, `AccuracyLedger`
2. projection removed-mass interval과 conservative trace-distance debit
3. state+ledger transactional publish/rollback
4. budget-exhausted/nonfinite/arithmetic exact fallback
5. overlap/squared-overlap/retained-mass/relative-\(L_2\)/norm schema
6. CPU/GPU adversarial debit, stale digest, allocation/fault test
7. trace-v2 exact-rational target, downward budget constant, outward projection
   interval, schema-v2 receipt와 policy/config/result digest binding
8. target `nextafter` 양측, 1/2/8/64회 합성, CPU/CUDA parity,
   timer-external dense replay join의 unit/integration/differential test
9. C6.4 q≤24 `per_gate_cpu_dense_and_final_state_differential`: 모든 gate 직후
   CPU dense replay, `verified_gate_count == gates_applied`, 별도 final-state
   comparison/export, normalized Born-distribution TV, maximum single-qubit
   \(Z\)-expectation error와 Hamming-weight expectation error
10. C9 runner/processor의 role boundary: timed record는 verification/export와
    위 accuracy metric을 생성하지 않고, correctness replay만 timer 밖에서
    이를 생성하며 두 record를 circuit/policy/schedule digest로 join

현재 구현 authority는 `apps/sparseq_run.cpp`,
`scripts/run_fidelity_frontier.py`,
`scripts/summarize_fidelity_frontier.py`,
`configs/experiments/jetson-fidelity-frontier-q22-heavy-tail.json`,
`configs/experiments/jetson-fidelity-frontier-natural.json`이다.
`tests/integration/test_cli_evidence.py`,
`tests/unit/test_fidelity_frontier.py`,
`tests/unit/test_natural_fidelity_frontier.py`,
`tests/unit/test_fidelity_frontier_summary_v3.py`가 mode/field/boundary와
timed–replay 분리를 고정한다.

남음:

1. codec pre/post local-error receipt
2. empirical shot sampling의 sample-count/seed/CI contract와 distribution
   goodness-of-fit validator
3. **완료:** CPU SHA-256과 CUDA `fnv1a64x4-v1` algorithm/scope를 정직하게
   serialization하고 receipt/harness가 이를 검증
4. clean-SHA five-tier violation=0 reseal

한 target violation이라도 나오면 bound/implementation을 수정한 새 clean
campaign 전까지 approximate performance 숫자를 봉인하지 않는다.

### C7 — Approximate primitives

구현 순서:

1. **완료:** CPU block \(L_2\)-norm와 CPU/GPU block retained-mass pruning
2. **완료:** signed-monomial bypass와 generic support-only exact
   classifier/witness 구현, 차분·fault-injection·CLI A/B micro 완료
3. **CPU oracle 완료:** global amplitude retained-mass top-\(k\). deterministic
   tie, duplicate/shape reject, NaN fail-closed, signed-zero/subnormal,
   repeated projection과 모든 fidelity tier를 테스트했다.
4. GPU global/segmented amplitude top-\(k\) 및 subtile retained-mass publication
5. duplicate/collision deterministic reduction
6. basis-adaptive RDM/rotation/conjugation
7. lossless zero suppression + lossy codec baseline
8. **탐색 구현/검증:** gate-semantic mass epoch, static ROI upper-bound veto,
   actual-deletion ROI veto, OOD exact fallback와 scoped workspace retirement

각 scheme은 selection/sort/4k·8k temporary support/RDM/codec workspace까지
peak memory에 넣는다. 같은 target에서 exact 또는 단순 top-\(k\)에 speed/memory
둘 다 지면 제거한다.

v12에서 block retained-mass는 fidelity contract를 모두 지켰고 독립
structural-zero witness도 false-zero/veto 0을 기록했다. 그러나 speedup은
0.282–1.053×였고 affine-reversible의 네 exploratory point만 1을
근소하게 넘었다. 그 네 점은 모두 approximate block을
0개 삭제하고 fidelity 1을 유지했으므로 accuracy relaxation의 인과적 승리가
아니다. QAOA/QFT/random 같은 dense화 family는 계속 큰 time/memory 손실을
보였다. 따라서 fixed-interval retained-mass는 현재 production candidate가
아니며 다음 ablation을 통과해야 한다.

- **완료:** signed-monomial gate에서 payload scan, generic no-projection
  gate에서 norm/sort를 우회하되 exact classifier+witness 유지
- **탐색 완료:** legacy fixed-retain, fixed-scoped, mass-epoch-scoped 3-way
  same-binary A/B. mass v2는 legacy 대비 전체/favorable/adverse runtime
  1.337/1.678/1.065×지만 random 0.990×와 heavy-tail fixed 대비 persistent
  0.897×를 남겼다.
- projection interval 1/2/4/8/16/32 전체 sensitivity와 offline epoch oracle
- full sort 대신 histogram/select 또는 segmented/subtile selection
- candidate upper bound, measured selection/byte cost와 uncertainty까지
  포함해 expected future saving이 pruning cost보다 작은 경우 exact 유지
- workspace 재사용 후에도 peak가 dense를 넘으면 해당 density에서 disable

production trace-v2 뒤 다음 causal control을 같은 budgeted backend로
분리한다.

- `budgeted_exact`: 같은 projection backend의 exact contract
- `fXX_no_delete`: 같은 approximate contract이되 retained mass 1.0
- `fXX_trace`: trace-v2 composition
- `fXX_angle`: Fubini--Study angle composition만 바꾼 S5-A

이렇게 해야 exact fast path, controller overhead와 실제 nonzero deletion의
효과를 인과적으로 분리할 수 있다. S5-A는
\(\sum_i\arcsin\sqrt{\delta_i}\le\arccos\sqrt{F_{\min}}\)을 쓰는 별도
receipt/digest ablation이다. 10개 동일 projection에서 trace 대비 허용 local
mass 증가는 F99.99/F99/F95/F90에서 약 0.0033/0.332/1.70/3.49%뿐이므로,
selection granularity를 이기지 못하면 main controller에서 제거한다.

### C8 — Calibration

calibration seed/family는 evaluation과 분리한다.

- gate semantic signature
- four densities and candidate expansion
- block size/precision/hardware
- transform/strategy cost
- remaining horizon와 conversion cost

production curve는 schema-v3 exact-policy digest와 다음
`finiteness_precondition` 중 하나를 함께 봉인한다.

- `none`: 해당 gate/path가 state-finiteness certificate를 요구하지 않는다.
- `known_finite_certificate`: 유효한 cached certificate가 있는 동안만 곡선을
  적용한다. 일반 산술 gate 뒤 certificate가 무효화되면 같은 diagonal
  signature라도 이 곡선은 OOD다.
- `runtime_scan_included`: finite-sensitive diagonal
  support-nonexpanding path가 certificate를 재구축하는 device-wide scan을
  `ApplyGate`의 timed scope 안에서 수행한 곡선이다. benchmark는 timed call
  전에 cached certificate만 무효화하고, 실제 scan 비용은 timer 밖으로
  빼지 않는다.

Gate가 finite certificate를 요구하지 않으면 `none`만 match하고, 요구할 때는
`known_finite_certificate`가 실제 cached certificate와 함께 있거나
`runtime_scan_included` 곡선이어야 한다. 이 두 curve를 평균하거나 fresh-state
known-finite 결과로 steady-state diagonal suffix를 가격하지 않는다.
precondition이 없거나 다르면 selector는 fail closed하고 sparse generic path를
유지한다. production calibration은 cold/fresh certificate와
steady-state scan-inclusive case를 분리해 domain coverage, scan count/byte,
P50/P99/P99.9와 suffix amortization을 보고한다.

현재 schema-v3 one-way switch, cuStateVec conversion benchmark, full gate
signature, multi-signature portfolio, policy-sealed builder와 OOD fail-closed
경로가 구현됐다. planner-off external-RZ scan-inclusive single-cell curve는
clean C8에서 봉인했다. 남은 것은 planner-on 및 multi-gate
evaluation-disjoint 5×5 calibration table, transform/remaining-horizon
feature와 measured uncertainty/hysteresis다. 현재 sealed fidelity,
direct-publication, support-only와 exact q-scaling artifact는 이
finite-precondition campaign보다 먼저 생성됐으므로 diagonal fast-path
성능 근거로 재해석하지 않는다. learned selector는 table을 이긴 뒤에만
유지한다.

2026-07-26 `v3-auditable-exploratory`는 이 경계의 현재
**감사 가능한 mechanism campaign**이다. q22/FP32/\(b=12\)/external RZ,
네 block density와 다섯 crossed process-launch block에서 context당
10 warm-up/100 sample을 수집했다. 실행 전 21개 launch의 argv와
on/off 순서, UTC와 monotonic interval을 manifest에 선언했고, 8,000개 timed
row, 80개 finalize row, 10개 timer-external correctness replay와 40개
dense/sparse full-state differential을 독립 processor가 다시 검증했다.
통계 단위는 개별 gate가 아니라 block-P50이며 다섯 paired ratio의 geometric
mean과 \(5^5=3{,}125\)개 deterministic exhaustive paired-bootstrap 95% CI를
보고한다.

| Block density | fast-off / fast-on GM [95% CI] | cuStateVec / fast-on GM [95% CI] | fast-on current / peak 절감 |
|---:|---:|---:|---:|
| 1.5625% | 1.346 [1.325, 1.368]× | 4.694 [4.302, 5.273]× | 98.41% / 96.85% |
| 6.25% | 1.249 [1.227, 1.265]× | 3.751 [3.563, 4.001]× | 93.71% / 87.46% |
| 25% | 2.445 [2.406, 2.487]× | 2.177 [2.085, 2.290]× | 74.90% / 49.90% |
| 100% | 1.284 [1.216, 1.324]× | 0.353 [0.337, 0.369]× | -0.31% / -100.31% |

여기서 절감률은 backend가 보고한 논리적 current/peak allocation이며 CUDA
context, default mempool backing, process RSS나 시스템 전체 메모리는 아니다.
fast-on은 네 density에서 필수 finiteness scan을 모두 timed scope 안에서
수행하고 support를 확장하지 않는 active payload만 갱신했다. 1.5625%에서
534,232/1,058,520 byte만 사용했지만 full density에서는
33,657,112/67,211,544 byte로 dense의 33,554,432/33,554,432 byte보다
나빴다. 따라서 low-density의 계산/payload 생략과 high-density dense
fallback이 모두 필요하다는 crossover가 확인됐다. 다만 raw schema에는
실행/생략 FLOP, 정확한 payload/metadata traffic, scan byte/분리 시간이 없어
이를 추정하지 않는다.

correctness replay의 최대 FP32 relative-L2는
\(3.528\times10^{-8}\), 최대 norm drift는 \(1.031\times10^{-8}\),
최소 squared fidelity는 \(0.9999999999999988\)이며 finite/shape/semantic
identity, 40개 fast-on/off final-bit digest pair와 false-zero 0건을 모두
통과했다. raw manifest SHA-256은
`04dcf376a235af16085d6f888d49ff2337e72c2f0939d0dc1e10462984ef6d81`,
raw inventory는
`cb5581fff0e22d29d5ef833dbe97eba700b6e96cd6d28a9fd3340649815bdc7d`,
frozen runner/config/binary는 각각
`b7c86ac3bf9d3b9e1df36b4f6e250cc43360e72bf73bea76fb224ba10f9e37b9`,
`6c59df225ae835c9217ce0b31810d5472ea9fae5c5b050ed008de444c63cbcc3`,
`e6b4f0176d98cfccfcc054a7e14059e0f074fb76411536c1d1d6b513d14e0154`다.
canonical processed summary SHA-256은
`ff0ffed0fcce428ddf2e1bf3aeaf95e2f650d62b7a1e83489d074c6eb184dd92`이고,
두 독립 unique output의 byte-identical 재생성을 확인했다.

이 결과는 read-only fixed-clock preflight는 통과했지만 launch 중 trusted
telemetry를 join하지 않았고 source가 dirty이며 한 gate/geometry/precision만
포함하므로 계속 `exploratory_only`, `promotion_eligible=false`다. 따라서
paper headline, C8 pass나 Perlmutter 승격 근거가 아니다. `runtime-scan-v2`는
launch order와 replay가 없는 선행 탐색으로만 보존하고 v3가 mechanism
감사의 정본이다. v3에서 드러난 결손을 닫기 위해 v4는
`/usr/bin/tegrastats` 200 ms sample과 sysfs를 모든 timed/replay interval에
bracket/join하고 preflight, telemetry qualification, source cleanliness와
promotion 결정을 서로 재검증하도록 구현했다. 다음 acceptance는 clean
source에서 FP32/FP64, internal/mixed/external diagonal, 여러 semantic digest와
held-out suffix를 교차하는 것이다.

그 v4 수집기와 fail-closed processor까지 현재 구현·테스트했다.
`/usr/bin/tegrastats`의 root-owned/non-writable executable identity와
SHA-256, 200 ms raw line, 같은 시점의 read-only sysfs clock/thermal 값을
봉인하며 timed/replay 20개 launch 각각에 pre/post sample을 요구한다.
config/platform/binary/runner/helper/dynamic dependency, raw inventory와
source cleanliness도 서로 독립적으로 재검증한다. q22 production-mode
rehearsal은 21/21 launch, 858 sample, 20/20 strict bracket, throttle 0,
최소 thermal-trip margin 59.5°C, 40개 differential과 false-zero 0을
통과했다. hardware qualification은 PASS였지만 dirty source 하나 때문에
paper promotion은 fail-closed했다. processor는 block-P50 GM,
\(5^5=3{,}125\) exhaustive CI, P50/P99/P99.9, backend-owned requested
capacity와 process-global CUDA pool 제외를 byte-identical하게 재생성했다.
이 rehearsal은 clean-source canonical artifact가 아니므로 위 v3 수치의
대체 paper claim으로 쓰지 않는다.

그 뒤 clean source commit `3ee7720df4b5ae2d16951c847ee216f28d988bd6`에서
v4 q22 external-RZ production campaign을 새 디렉터리로 완주했다. raw 정본은
`data/raw/jetson/diagonal-support-ab/20260726-3ee7720-c8-v4-production`,
processed 정본은
`data/processed/jetson/diagonal_support_ab_20260726_3ee7720_c8_v4_production.json`
이며 processed/manifest SHA-256은 각각
`14bd7b19f9e620b71d5505f13cc91fb8bc3764c503b0ecd461564bd190fa1ae5`,
`838ea939f337e13e5f13760715fa96deba8bd59073c1256fc925cd6644857ed7`다.

| Block density | cuStateVec / sparse GM [95% CI] | exact fast-path A/B | current / peak reduction |
|---:|---:|---:|---:|
| 1.5625% | 4.220808 [4.068463, 4.388575]× | 1.3412× | 98.4079% / 96.8454% |
| 6.25% | 3.618371 [3.460382, 3.783573]× | 1.2521× | 93.7072% / 87.4572% |
| 25% | 2.341772 [2.183774, 2.504926]× | 2.5041× | 74.9046% / 49.9046% |
| 100% | 0.352198 [0.327229, 0.385779]× | 1.3677× | -0.3060% / -100.3060% |

40개 full-state differential의 최대 relative-\(L_2\)는
\(3.5278\times10^{-8}\), 최소 squared fidelity는
\(0.9999999999999988\), false-zero는 0이다. 857개 trusted telemetry
sample에서 CPU/GPU/EMC clock qualification이 모두 100%, throttle 0,
최소 thermal margin 60.969°C였고 source cleanliness와 claim eligibility를
통과했다. 따라서 이 artifact는 planner-off dense logical directory를 사용한
external-diagonal \emph{path isolation}의 current paper 정본이다. planner-on
packed active-ID/sparse-inverse system 결과로 부르지 않는다. 하나의 external
diagonal gate/FP32/block geometry에 한정되므로 C8 전체 multi-gate calibration
pass나 natural-workload 일반화도 뜻하지 않는다.

### C9 — Fidelity-tier campaign

각 circuit/seed에 대해 exact, f9999, f99, f95, f90을 같은 schedule block에서
실행한다.

- target과 achieved fidelity
- iso-fidelity speedup/memory
- iso-memory fidelity/time
- per-gate budget spending과 sparsity lifetime
- full-vector normalized Born-distribution TV, maximum single-qubit \(Z\)
  expectation error, Hamming-weight expectation error
- empirical shot sampling과 energy/success task metric은 별도 future/open
- five instance × five thermal epoch crossed CI
- favorable/transitional/adverse 모두

target miss는 실패 cell로 남기고 target 값으로 clamp하지 않는다.

첫 q22 production 시도
`data/raw/jetson/fidelity-frontier/20260726-3ee7720-c9-q22-production-v2`
는 1,068 timed record에서 의도적으로 중단했고 manifest를 만들지 않았다.
trace-distance 합성 정리 자체는 sound하지만, trace-v1의
`sqrt(1-F)` budget과 local fidelity/overlap serialization 일부가
round-to-nearest라 exact rational boundary보다 수 ulp 낙관적일 수 있음을
발견했기 때문이다. 이 디렉터리는 `failure-checkpoint.json`을 가진
historical/ineligible artifact로 보존하며 resume하거나 trace-v2 evidence로
재해석하지 않는다.

trace-v2 production gate는 다음 네 단계다.

1. **구현·테스트 완료:** C6.1 exact rational target, canonical budget lower constant, directed
   proposal/debit/local-bound와 receipt schema 2
2. **구현·테스트 완료:** C6.2 target boundary의 `nextafter` 위/아래와 1/2/8/64 sequential
   projection adversarial composition
3. **구현·테스트 완료:** C6.3 unitary 사이 repeated projection과 CPU/CUDA mass-interval parity
4. **구현·테스트 완료:** C6.4 q≤24 timer-external every-gate CPU dense replay,
   `verified_gate_count == gates_applied`, 별도 final-state differential/export,
   normalized Born-distribution TV, maximum single-qubit \(Z\)-expectation error,
   Hamming-weight expectation error. 이는 empirical shot sampling이 아니다.

새 q22/natural run은 이 네 단계의 새 clean SHA, 새 binary/config digest,
`accuracy_composition_rule=pure_state_trace_distance_sum_v2`, numerator/denominator
정본과 exact rational에서 아래 방향으로 내린 binary64 budget constant,
schema-v2 outward-rounded receipt, 새 run directory만 허용한다.

v12 direct-counter smoke 뒤 같은 바이너리의 legacy/fixed/mass-epoch v2
3-way campaign까지 닫았다. mass v2의 workload 전체 minimum achieved
squared fidelity는 F99.99/F99/F95/F90에서
0.999900/0.990035/0.950195/0.900391이고 false-zero 0이다. 각 mode는
36 warm-up+72 timed+36 correctness task를 완료했지만 one seed, one thermal
block과 2 timed repetition의 exploratory 결과다.
production C9는 10 warm-up/100 measured repetition, 5 seed×5 thermal block,
planner/transform policy freeze, 위 deterministic distribution/observable
metric과 여러 scheme을 요구한다. empirical sampling은 이 C9 acceptance에
포함하지 않으며 별도 open checkpoint다. v12/v2의 degenerate bootstrap
interval과 P99/P99.9는 논문에 쓰지 않는다.

현재 schema-v3 C9 runner와 processor는 두 production slice를 고정한다.

- q22/FP64/\(b=8\) heavy-tail-monomial은 dense cuStateVec, exact sparse,
  F99.99/F99/F95/F90의 6개 scheme을 pair-contiguous random order로
  `1,500 warm-up + 15,000 measured + 30 correctness replay`에 배치한다.
- q18/FP64/\(b=8\) natural suite는 fixed-Hamming, QAOA ring, seeded QFT의
  favorable/transitional/adverse 세 family를 같은 여섯 scheme으로
  `4,500 warm-up + 45,000 measured + 90 correctness replay`에 배치한다.

두 slice 모두 5 seed×5 thermal block×100 measured repetition이며, processor는
suite별 exact cardinality, P50/P99/P99.9, crossed 95% bootstrap,
backend-owned current/peak requested capacity, achieved fidelity와 false-zero
0을 fail-closed 검증한다. correctness replay config는 q≤24 CPU dense
every-gate+separate-final-state mode로 고정하며, processor는 gate count와 세
distribution/observable metric의 finiteness/범위/이론적 TV bound까지 검사한다.
또한 serialized binary64 endpoint를 exact rational로 해석해
removed-mass/fraction/debit/local-fidelity와 semantic-generation receipt chain의
보수성을 다시 증명하고, final fidelity뿐 아니라 worst-per-gate fidelity도
target 이상인지 검사한다. production TeX는 workload/tier별 최대 TV,
single-qubit \(Z\), Hamming-weight error를 macro와 artifact table에 출력한다.
timed record에는 verification/final export가 없음을 반대로 검사한다. 기존 q8
heavy-tail과 q10 natural schema-v3 smoke는 read-only preflight, trusted
telemetry, timed/replay join과 hardware PASS를 통과했지만 trace-v1 및
smoke/dirty-source artifact이므로 promotion은 거부됐다. trace-v2에서는 실제
q8 CUDA F99 per-gate/final-state CLI probe와 fixture 기반 runner/processor
tests만 통과했으며, 새 trace-v2 full-schedule smoke는 clean-SHA reseal 뒤
다시 실행한다. production schedule/replay digest와 immutable
resume/no-clobber도 검증했다. 남은 순서는 clean-SHA에서 두 full run을 봉인하고
processed summary와 paper table을 재생성하는 것이다. **C9는 그 clean-SHA q22
heavy-tail과 q18 natural production artifact가 모두 봉인되기 전까지 OPEN이며,
q22 synthetic slice 하나만으로 PASS 처리하지 않는다.**

### C10 — Joint controller

입력:

- gate algebra/locality/control
- \(\rho_a,\rho_b,\rho_{\mathrm{in}},\rho_o,\rho_u,C/A\)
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

exact multi-signature portfolio와 conversion failure/OOD/provenance test는
완료됐다. analytic mass-epoch controller도 immutable opportunity digest,
static/actual ROI veto, scoped workspace와 OOD exact fallback까지 구현하고
same-binary exploratory A/B를 통과했다. 그러나 현재 score
\(D H\)는 selection time, payload byte, CUB high-water와 gate별 kernel cost를
직접 예측하지 않아 random에서 legacy 대비 0.990×, heavy-tail persistent
memory에서 fixed 대비 0.897×라는 negative cell을 남겼다.

다음 비교는 같은 feature/evidence contract에서 (1) analytic epoch planner,
(2) SeerNet식 low-precision shadow cost predictor, (3) history/table 또는 GBDT,
(4) offline oracle다. predictor label은 zero mask가 아니라 다음 epoch의
survivor/orbit density와 net saved time/byte다. approximate joint selection,
held-out regret, selector overhead와 adverse≤10% production 측정은 아직 열려
있고 predictor는 어느 경우에도 deletion authority를 갖지 않는다.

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
`paper/PreviousPapers`의 논리·시각 문법을 따른다.

### 7.1 Introduction 순서

1. exact state-vector 필요와 capacity law
2. transient sparsity와 unsafe one-block skip
3. density/gate semantic cost
4. opening-spread teaser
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

현재 exact system은 이 gate에 **FAIL**이다. historical hybrid는 1.469×이고,
새 planner-on cuStateVec exploratory smoke에서는 affine reversible도
0.785×였다.
fixed-Hamming과 adverse family는 모두 time loss이므로 redesign 후 새
held-out/production-count run이 필요하다.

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

C1–C4 local acceptance와 C9 production tier campaign이 닫히기 전 storage/distributed
implementation을 시작하지 않는다. local negative result는 숨기지 않고
Perlmutter extrapolation을 금지한다.

## 9. 즉시 실행 순서

1. **완료:** paper/plan을 current-binary v12 support-witness,
   direct-publication A/B와 exact q18–q26 scaling evidence에 맞추고
   build/visual/citation audit를 통과했다. C0의 production C8 measured teaser,
   AI/quantum capability matrix, A–D overview와 component zoom figure를
   연결했다.
2. **완료:** GPU retained-mass signed-monomial/support-only bypass,
   독립 witness/veto, digest algorithm과 두 fast-path enable bit를
   CLI/config/receipt evidence에 봉인했다.
3. **부분 완료:** production planner-on exact path의 중복 inverse sort,
   all-active direct publication, reusable gate scratch와 transactional
   planner-compaction metadata pool을 구현했고 420-task q18–q26 exact
   exploratory campaign을 봉인했다. Candidate payload/ID/phase와
   sparse-inverse publication의 resident pooling은 transactional
   old/new-generation 공존과 peak 증가 때문에 KILL했다. 다음은
   fixed-clock multi-seed natural/adverse+auto campaign으로 C4를 판정하고,
   소유권 보존형 stream-ordered arena는 measured time/peak Pareto 조건을
   만족할 때만 별도 A/B한다.
4. **부분 완료:** R0/R1/R2/R4 reordering smoke로 one-shot R2/R4를 prune했다.
   R3 physical order와 R5 basis는 구현·receipt 뒤에만 측정한다.
5. C6 clean-SHA every-gate acceptance와 병행해 C7의 다음 주 경로는
   fixed-interval retained-mass가 아니라 mass-stable gate epoch당 한 번만
   선택하는 ROI-gated block projection이다. cost predictor에는 삭제 권한을
   주지 않고 actual mass+ledger만 commit하게 하며, GPU amplitude top-\(k\)는
   block-packed representation에서 compute/storage 절감이 생기는 payload
   설계 뒤로 미룬다.
6. evaluation과 분리한 C8 calibration table을 봉인하고 위 ROI trigger와
   dense horizon inequality를 학습 없이 먼저 평가한다.
7. **trace-v2 contract와 q≤24 C6.4 every-gate/final-state
   runner/processor/schedule/smoke 완료:** final audit 뒤 source를 clean SHA로
   봉인하고 그 SHA를 binary에 다시 embed한다. timed record는 verification과
   export를 끈 채 유지하고 timer-external replay만 모든 gate, final state,
   normalized Born-distribution TV와 두 observable error를 검증한다. 그 다음
   10/100, 5 seed×5 thermal block의 q22 heavy-tail six-scheme C9와 q18
   natural favorable/transitional/adverse suite를 각각 production artifact로
   실행·처리한다. 둘 다 끝나기 전에는 C9를 닫지 않는다.
8. clean C8/C9 artifact를 generated TeX/figure와 claim manifest에 연결하고
   full build/test/paper audit로 C1/C11을 다시 봉인한다.
9. fixed policy가 충분히 강한 뒤 C10 approximate controller의 regret/OOD를
   평가하고, local acceptance가 닫힌 뒤에만 C12 Perlmutter로 승격한다.

## 10. 보안과 claim 경계

- complex64 dense state는 40 qubit 8 TiB, 50 qubit 8 PiB이며 complex128은 두 배다.
- 50-qubit 달성, I/O 90% 감소, 특정 speedup과 multi-node efficiency는
  측정 전 가설이다.
- credential은 문서, source, script, config, shell command artifact에 넣지 않는다.
- 공개 저장소로 나가기 전 secret scan을 실행한다.
- source가 없는 AURORA-Q component를 직접 통합했다고 주장하지 않는다.
- oFFN full text가 검증되지 않은 세부는 논문/plan에서 추론으로 채우지 않는다.
- 저장소 codename `sparseQ`는 공개 시스템명으로 쓰지 않는다.
- 논문 working name `OrbitSparse`는 최종 trademark/domain/name-freeze
  audit 전까지 provisional이다.
