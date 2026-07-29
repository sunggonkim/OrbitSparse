# OrbitScale Perlmutter handoff

Status: **JETSON ENTRY GATE PASSED — Perlmutter physical phase `NOT ENTERED`**

The clean `orbitscale-jetson-v2/20260728-evidence-primary-v2` successor
establishes deterministic virtual-rank software correctness, a bounded emulated
traffic-criterion pass for exactly two sustained-sparse families, complete
adverse and false-positive fallback gates, and complete separated local-cost
evidence. It therefore passes the preregistered Jetson entry gate. This is
eligibility for a separately scoped physical phase, not a Perlmutter result:
no MPI implementation, allocation, physical transport, network measurement, or
multi-node speedup is established.

Separately, the historical development-only `correctness-small-v2` profile
contains 2,160 semantic tasks, 4,320 replay cells, and 4,136,832 rows with clean
correctness; its own verdict remains `INCOMPLETE` at 120/144 calibration passes
and a false fallback gate. The immutable
`orbitscale-jetson-v1/20260727-evidence-primary-v4` campaign remains a
historical `NO-GO`. The historical v1 attempts named `evidence-primary-v2` and
`evidence-primary-v3` were stopped before sealing and are excluded. The
successor attempt
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile` is an
audit note only and is not evidence. Sensitivity is `NOT_RUN` and
`network_time=not_measured`.

## 1. Entry gate

The successor Jetson entry gate is met. The operational state advances only
from `BLOCKED` to `ENTRY-ELIGIBLE`: all physical implementation, correctness,
and performance evidence below remains `OPEN`, and the physical phase has not
been entered.

### Historical v4 entry disposition

<!-- BEGIN EVIDENCE-PRIMARY-V4 PERLMUTTER ENTRY PLACEHOLDER -->

```text
evidence-primary-v4 status: SEALED
coverage: 135/135 semantic tasks; 810/810 replay cells;
  3,625,236/3,625,236 policy rows
completeness reasons: none
correctness/fault gate: PASS; zero failures
calibration evidence: COMPLETE; 24/24 cases executed
calibration/local-cost gate: FAIL; 15 pass / 9 adaptive-fallback failures
two-family traffic gate: PASS
  affine-reversible
  monomial-local-mixing-hybrid
adverse fallback gate: FAIL
  hadamard-prefix: 0/90
  qaoa-ring: 0/90
  qft-seeded: 0/90
  random: 0/90
formal Jetson decision: NO-GO
Perlmutter entry decision: BLOCKED
physical phase: NOT ENTERED
network_time: not_measured
sensitivity: NOT_RUN
```

Evidence: [summary](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/summary.json),
[tables](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/tables.csv),
[traffic figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/traffic-ratios.svg),
[cost figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/cost-breakdown.svg),
and [generated report](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md).

<!-- END EVIDENCE-PRIMARY-V4 PERLMUTTER ENTRY PLACEHOLDER -->

The v4 `NO-GO` remains immutable and is mechanically excluded from every
successor aggregate and verdict.

### Controller-v3 successor entry disposition

```text
experiment: orbitscale-jetson-v2
campaign: 20260728-evidence-primary-v2
schema/controller: 2 / orbitscale-certified-owner-controller-v3
status: SEALED
coverage: 135/135 semantic tasks; 810/810 replay cells;
  3,624,264/3,624,264 policy rows
completeness reasons: none
correctness/fault gate: PASS; zero failures
calibration/local-cost gate: PASS; 24/24 explicit-MAXN cases
two-family traffic gate: PASS
  affine-reversible
  monomial-local-mixing-hybrid
adverse fallback gate: PASS
  hadamard-prefix: 90/90
  qaoa-ring: 90/90
  qft-seeded: 90/90
  random: 90/90
sustained-sparse false-positive gate: PASS
  affine-reversible: 90/90 zero-conversion cells
  monomial-local-mixing-hybrid: 90/90 zero-conversion cells
  phase-heavy: 90/90 zero-conversion cells
formal successor Jetson decision: PASS
Perlmutter entry decision: ENTRY-ELIGIBLE
physical phase: NOT ENTERED
network_time: not_measured
sensitivity: NOT_RUN
raw logical digest:
  sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d
raw manifest file SHA-256:
  25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b
processed logical digest:
  sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d
processed manifest file SHA-256:
  d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a
```

Evidence: [raw manifest](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/manifest.json),
[raw inventory](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/raw-inventory.json),
[summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json),
[tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv),
[traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg),
[cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg),
and [generated report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).

Before any physical result can be claimed, the separately scoped phase must
still verify:

- all exactness and fault invariant counters are zero;
- physical ranks match an exact reference;
- CUDA-aware transport, rank/GPU binding, and physical ownership are real and
  fail closed when unavailable;
- actual protocol/network bytes and end-to-end/component times are measured
  against exact physical baselines;
- the distributed dense handoff is exact, source-preserving on failure, and
  fully charged;
- negative workloads, tail latency, resource use, and all preregistered ranks
  and seeds are retained;
- the primary-source distributed-ownership literature delta is closed enough
  to support a bounded claim.

The successor Jetson `PASS` does not convert any virtual-rank quantity into a
physical measurement. All following sections are requirements for a physical
phase; none is marked complete by the Jetson artifact.

## 2. Capability probe

Each allocated node/rank records and validates:

```text
Perlmutter partition and allocation ID
node/GPU model and count
CPU architecture
OS/kernel
CUDA driver/runtime/compiler
GPU compute capability
cuQuantum/cuStateVec/cuStateVec Ex versions and hashes
Cray MPICH implementation and ABI
CUDA-aware MPI capability
rank-to-GPU binding
GPU peer access
NIC/GPU affinity
topology/link classes
clock/power state where available
filesystem and storage scope
compiler/CMake/Ninja
source SHA and dirty digest
build flags and binary hash
```

Capability detection fails closed. A single-process or host-staged fallback
cannot be labeled CUDA-aware or distributed.

## 3. Implementation boundary

Portable from Jetson:

- circuit and typed gate/epoch IR;
- exact support snapshot and witness;
- directory/transaction state machine;
- transaction/message IDs;
- idempotency, owner epoch, and fencing logic;
- controller-v3 interface and trace schema: current representation-footprint
  crossover, bounded gate-geometry lookahead where needed, canonical-owner
  selection, authoritative migration, and symmetric sparse/dense suffix
  comparison;
- deterministic virtual topology tests;
- separately tested local CUDA packed block kernels;
- local cuStateVec conversion seam.

Explicit keep, route-without-migration, co-location, and short-lived
read-replica comparisons remain unimplemented actions. The controller-v3
version name does not make them portable mechanisms.

The bounded epoch builder is not integrated into the runtime, CLI, or evaluated
backend; both v4 and the successor record one gate per epoch. The CPU
virtual-rank ownership data plane is not integrated with the packed CUDA
executor. Per-block
lifetime/reuse/rank-tier traces, tier/nonresident state, and an independently
executing P2 replica are also absent. These mechanisms remain `OPEN` or are
outside the successor claim and cannot be treated as portable physical
components.

New physical work:

- sharded directory service across MPI ranks;
- CUDA device-buffer route engine;
- MPI progress and timeout policy;
- stream/event to MPI completion ordering;
- collective epoch prepare/commit/abort;
- physical owner migration and retirement;
- rank-local capacity/admission;
- distributed dense adapter;
- actual topology-aware cost calibration;
- network, synchronization, and tail-latency counters.

## 4. Correctness sequence

### PM0: build/capability

- configure `sm_80` target;
- validate every capability field;
- compile under fatal warnings;
- run CPU/common tests;
- run single-A100 CUDA/cuStateVec substrate tests.

### PM1: one-A100 calibration

- replay Jetson semantic digests;
- calibrate local block geometries and gate classes;
- measure directory/controller/conversion;
- do not reuse Jetson latency coefficients.

### PM2: physical 2/4-rank correctness

- all gates and transitions from `correctness-small`;
- every fault representable without killing the allocation;
- exact dense reference at tractable size;
- zero false-zero/double-apply/lost-update/owner-conflict/stale-writer events;
- validate actual send/receive bytes against emulator accounting.

### PM3: four-GPU mechanism isolation

- static dense, static sparse, full replica, route-only, reactive, lookahead,
  and fallback;
- do not label the current
  `replicate_complete_active_support` comparator as a physical replica:
  it is a conservative canonical-executor semantic-traffic upper bound, not an
  independently executing zero-synchronization implementation;
- local versus route versus migration versus directory versus barrier time;
- simultaneous migration and dense-conversion peaks;
- cuStateVec Ex/ScaleQsim baseline only after capability/provenance validation.

### PM4: 16-GPU benefit gate

- complete preregistered families/seeds;
- strongest exact static/route-only baseline;
- physical topology-aware controller;
- tail epoch latency, max-rank stall, bytes, messages, imbalance;
- no promotion if benefit depends on one seed or omitted cost.

### PM5: 64-GPU confirmation

- repeat only hypotheses and policies frozen before PM4;
- report scaling efficiency, topology effects, and negative families;
- do not add a new favorable workload to rescue a failed gate.

## 5. Dense distributed handoff

The physical one-way transition must:

1. freeze a complete sparse epoch;
2. agree on dense shard/communicator/wire mappings;
3. allocate every dense shard plus simultaneous conversion peak;
4. scatter every present block in canonical order;
5. zero only ranges excluded by the complete support snapshot;
6. validate rank counts, layout, norm/digest/checkpoint, and backend version;
7. atomically publish one dense generation across ranks;
8. preserve the sparse source on any pre-commit failure;
9. remain dense for v1.

Conversion time, bytes, barriers, validation, and memory are charged.

## 6. Physical evidence schema

Add to the Jetson schema:

```text
MPI rank and communicator generation
GPU UUID and binding
source/destination ranks
message class and MPI tag
device/host staging indicator
actual payload and protocol bytes
MPI and CUDA event timestamps
route/migration/directory/barrier time
per-rank work, memory, send/receive, and stall
epoch P50/P95/P99/P99.9 latency
network/topology-hop bytes where available
collective abort/commit outcome
```

Modeled and measured quantities remain separate.

## 7. Claim gate

Physical results may say only:

- exact tested rank counts and GPU model;
- exact tested workload/seed/geometry matrix;
- measured end-to-end and component time;
- actual semantic/protocol/network bytes where counters support them;
- exact strongest baseline and software version;
- observed negative conditions and fallback behavior.

They may not generalize to other clusters, storage tiers, crash recovery,
elasticity, or scheduler benefit without separate evidence.

## 8. Optional post-core branches

Only after physical ownership value is established:

- HBM/DRAM/Lustre/NVMe/GDS tiering;
- compression;
- approximate/fidelity-budgeted integration;
- process/node crash recovery;
- learned control.

SOSP-level elasticity additionally requires shrinking a real worker/
communicator set, returning GPUs through the scheduler or pilot, running other
jobs on them, reacquiring capacity before support expansion/densification, and
improving cluster throughput or job completion time with fairness and tail
behavior reported. Idle ranks or GPUs are not released resources.
