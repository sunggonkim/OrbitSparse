# OrbitScale paper outline

Working title: **OrbitScale: Certified Gate-Semantic Sparse Execution for
Distributed Quantum Simulation**

This is the outline for the single unified manuscript. OrbitScale is the
system; OrbitSparse is its packed exact local GPU engine, not a separate paper.

Evidence status: the controller-v2 `evidence-primary-v4` result remains an
immutable historical `NO-GO`. The clean controller-v3 successor
`orbitscale-jetson-v2/20260728-evidence-primary-v2` is sealed `PASS` for the
Jetson local/virtual entry gate. Sensitivity is `NOT_RUN`,
`network_time=not_measured`, and the physical phase was not entered.

## 1. Abstract

- dense static state-range problem;
- gap between sparse storage and a sparse ownership graph;
- OrbitSparse packed exact GPU execution as the local OrbitScale engine;
- Gate-Semantic Block Sparsity across local and virtual-rank layers;
- Certified Orbit Ownership in a deterministic virtual-rank emulator;
- controller-v3: representation-footprint invariant, bounded gate-geometry
  lookahead, canonical owner/migration, and symmetric sparse/dense suffixes;
- successor: 135 tasks, 810 replay cells, 3,624,264 rows, zero audited
  semantic failures, two sustained families, 90/90 adverse and false-positive
  audits, and 24/24 explicit-MAXN calibration;
- no network-time, MPI-scaling, or multi-node-performance claim.

<!-- BEGIN EVIDENCE-PRIMARY-V2 SUCCESSOR OUTLINE RESULT -->

- Formal successor result: 135 semantic tasks, 810 replay cells, and
  3,624,264 rows with zero correctness failures. The traffic gate passes
  exactly `affine-reversible` and `monomial-local-mixing-hybrid`.
  `hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` each select
  exactly one conversion in 90/90 cells. `affine-reversible`,
  `monomial-local-mixing-hybrid`, and `phase-heavy` each select zero
  false-positive conversions in 90/90 cells. Explicit-MAXN calibration
  passes 24/24 cases. Decision: `PASS`.
- Canonical evidence: [summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json),
  [tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv),
  [traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg),
  [cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg),
  and [report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).

<!-- END EVIDENCE-PRIMARY-V2 SUCCESSOR OUTLINE RESULT -->

## 2. Introduction

### Context

- exponential state-vector capacity and communication;
- fixed dense ranges remain allocated/exchanged even during sparse epochs;
- local sparse storage alone does not solve evolving inter-rank authority.

### Fundamental limitation

- static dense ownership communicates by allocated universe;
- the v2 full-replica comparator,
  `replicate_complete_active_support`, is a conservative
  canonical-executor semantic-traffic upper bound rather than an
  independently executing zero-synchronization replica;
- static sparse owners route active data but cannot exploit future orbit
  co-location;
- cache/tier misses cannot prove semantic zero.

### Research hypothesis

> Dense simulators partition the state; OrbitScale partitions only the live
> gate orbits.

State the conditional temporal/topology-locality hypothesis and kill rule.

### Key insight

The quantum gate supplies a finite, complete orbit that can be both:

- the exact local execution closure; and
- the atomic distributed ownership/transaction unit.

### Contributions

1. Gate-Semantic Block Sparsity.
2. Certified Orbit Ownership and deterministic semantic-traffic accounting in
   a virtual-rank emulator.
3. Controller-v3 with canonical-owner migration, current-representation
   fallback, and symmetric sparse/dense suffixes, plus a sealed held-out
   evaluation.

### Claim boundary

No first sparse/GPU/distributed/tiering claim. Sealed Jetson evidence currently
supports local exact and deterministic virtual-rank software correctness. The
successor traffic gate is emulated semantic traffic against declared charges,
not multi-node performance; the operational entry result is `PASS`.

## 3. Background and related work

### Dense distributed state vectors

- cuStateVec/cuStateVec Ex;
- ScaleQsim and static state partitioning;
- dense communication/mapping/reordering.

### Sparse and hybrid quantum simulation

- qblaze and exact sparse-state families;
- Q-GPU structural-zero chunks and host/device transfer;
- Hyperion chemistry-specific sparse execution;
- qstvec/retained-mass and Qrack-like switching, kept separate from exact
  support authority.

### Residency, tiering, and compression

- AURORA-Q fixed dense-subset ownership and local tier residency;
- QDAO/SnuQS/BMQSim and storage/compression;
- why lower-tier presence is not exact-zero absence.

### General systems precedents

- versioned directories, task graphs, AMR, migratable objects;
- routing, fencing, idempotence, ownership migration;
- these are techniques, not novelty by themselves.

### Distinction

State a bounded audited conjunction only after primary-source ledger closure.

## 4. Motivation

### Trace questions

- active block lifetime;
- support churn and reuse distance;
- complete-orbit nonempty ratio;
- cross-owner orbit ratio under static mappings;
- full-replica and dense-exchange byte denominators;
- future-interaction predictability.

### Positive and negative examples

- reversible/phase-heavy;
- bounded-support and fixed-Hamming;
- QFT/Hadamard transition;
- random/QAOA adverse.

### Decision

Show both the bounded emulated traffic opportunity and the repaired fallback
before presenting the design. The historical v4 predecessor required
densification but selected none; the held-out controller-v3 successor selects
exactly one charged conversion in every adverse cell without converting any
sustained-family false-positive cell.

## 5. Gate-Semantic Block Sparsity

### Gate taxonomy

- diagonal;
- monomial/permutation;
- mixing;
- generic fallback.

### Epoch construction

- dependency-preserving schedule;
- standalone bounded epoch plan and digest;
- runtime/CLI/backend integration of contiguous/fused symbolic programs is
  `OPEN`; the successor records one gate per epoch;
- bounded program and deterministic digest;
- materialization/observation boundaries.

### Block format

- logical block ID;
- packed dense tile;
- phase/affine frame;
- exact active IDs and sparse inverse;
- support snapshot.

### Mixing closure

- high/low target geometry;
- complete input orbit;
- missing certified members as zero;
- dense tile arithmetic;
- output exact reduction.

### Exactness

- signed zero, subnormal, nonfinite behavior;
- independent payload witness;
- local generation-safe publication;
- sparse-to-dense transition.

## 6. Certified Orbit Ownership

### Directory state machine

- `AbsentExactZero`;
- implemented `Present(owner, generation, handle, version)` virtual state;
- `tier`/nonresident lower-tier state is a future target and remains `OPEN`;
- `InFlight(transaction, source, destination, generation)`;
- `Unknown` as observation failure.

### Canonical execution owner

- deterministic orbit and transaction IDs;
- owner selection separate from semantic support;
- non-authoritative route buffers in the virtual backend;
- short-lived read replicas remain unimplemented future work.

### Transaction protocol

- freeze;
- enumerate;
- plan;
- pin/validate;
- transfer only present members;
- execute once;
- witness;
- prepare;
- atomic commit;
- fence/retire.

### Fault handling

- stale/duplicate/dropped/reordered messages;
- abort/retry;
- migration failure;
- digest mismatch;
- exactly-once ledger.

### Correctness argument

- absence safety;
- single authority;
- complete-orbit safety;
- idempotence;
- atomic generation publication;
- dense fallback preservation.

## 7. Adaptive lifecycle controller

### Inputs and leakage boundary

- known gate schedule;
- committed support and ownership history;
- current owner/topology/capacity plus support-independent future gate
  geometry;
- training-only calibration;
- no future realized support.

### Actions

- select one canonical owner deterministically;
- migrate authority to that owner;
- densify when certified sparse payload plus required metadata is no smaller
  than dense;
- retain a sparse suffix or choose exact one-way densification;
- not implemented in controller-v3: explicit keep, route-without-migration,
  co-location, and short-lived read-replica action comparisons.

### Cost

\[
C = \alpha B_r + \beta N_m + \gamma B_m +
    \delta I + \epsilon M + \zeta C_d.
\]

### Safety

- cost-only authority;
- OOD fail-closed;
- conversion and simultaneous peak charged;
- deterministic tie-breaking.
- controller-v3 decisions use committed state and bounded gate geometry, never future
  realized support.

## 8. Implementation

- C++20/CUDA code and line count;
- compiler plus standalone epoch IR; fused runtime integration remains `OPEN`;
- CPU exact reference;
- packed CUDA payload and sparse inverse;
- CPU virtual network and rank-local stores, separate from the CUDA data plane;
- transaction/directory layout;
- controller-v3 and evidence schema v2;
- local cuStateVec fallback;
- OrbitSparse identified as the packed local engine within OrbitScale;
- Jetson limitations and absence of a physical transport or MPI.

## 9. Evaluation

Use the fixed form:

```text
Question -> data figure/table -> mechanism -> negative condition -> Answer
```

Current evidence disposition:

| RQ | Current evidence | Qualification |
|---|---|---|
| RQ1 | successor: zero exactness, support, and audited semantic failures across 135 tasks and 810 replay cells | `PASS` in the local/virtual scope |
| RQ2 | complete successor six-policy replay plus the qualified planner-off local C8 crossover | exactly two required sustained-sparse families pass the emulated traffic gate; local runtime/memory and virtual traffic remain separate measurements |
| RQ3 | complete successor adverse and false-positive audit | `PASS`: four adverse families convert in 90/90 cells each; three sustained families avoid conversion in 90/90 cells each |
| RQ4 | support-only/direct-publication A/B and charged legal-reordering artifacts | local mechanism evidence only; prediction has no support-deletion authority |
| RQ5 | combined correctness, traffic, fallback, false-positive, and 24/24 explicit-MAXN calibration gates | sealed successor `PASS` for Jetson local/virtual entry; physical phase not entered |

### RQ1: numerical and structural correctness

- arbitrary gates and sparse checkpoints;
- `2/4/8` ranks;
- eight ownership and 21 virtual-backend fault templates per rank count;
- template coverage is not every workload-by-fault cell;
- all violation counters.

### RQ2: certified traffic and local crossover

- six offline replay policies, distinguished from controller-v3 action space;
- routed/replicated/dense-equivalent bytes plus messages, migration, metadata,
  and imbalance;
- static sparse mapping:
  `stable_fnv1a64_logical_block_mapping`;
- full-replica denominator:
  `replicate_complete_active_support`, a conservative canonical-executor
  semantic-traffic upper bound, not an independently executing replica;
- formal successor gate passes exactly `affine-reversible` and
  `monomial-local-mixing-hybrid`;
- phase-heavy has zero certified numerator but only 24/90 positive dense
  denominators and is not promoted as a third passing family;
- qualified q22/FP32 planner-off C8 isolates local runtime and current/peak
  memory crossover from the virtual-rank result;
- the unlocked 150-pair q18--q26 local table is retained as scaling evidence,
  not a dispatch threshold or arbitrary-circuit result;
- neither the traffic replay nor C8 measures a physical network.

### RQ3: adverse fallback and false positives

- QFT/Hadamard/random/QAOA fallback point and complete conversion cost;
- each required adverse family selects exactly one charged conversion in
  90/90 cells;
- `affine-reversible`, `monomial-local-mixing-hybrid`, and `phase-heavy` each
  select zero false-positive conversions in 90/90 cells;
- the sparse source is preserved until atomic dense publication;
- the locked local confirmation retained beside this result is planner-off
  mechanism evidence, not the v2 decision.

### RQ4: transferred sparse-AI mechanisms

- support classification A/B with exact witness and zero false events;
- generation-bound direct publication A/B;
- charged legal reordering with planning and inverse restoration included;
- favorable and losing workload families remain visible;
- all results are local mechanism evidence;
- cost prediction may select legal work but never authorizes amplitude
  deletion.

### RQ5: preregistered decision and scope

- combine correctness, traffic, fallback, false-positive, and local calibration
  gates;
- explicit-MAXN local calibration passes 24/24;
- final successor decision is sealed `PASS` for
  `orbitscale-jetson-v2/20260728-evidence-primary-v2`;
- controller-v2 `evidence-primary-v4` remains immutable historical `NO-GO` and
  contributes no successor rows;
- physical Perlmutter execution has not begun, ranks are virtual, and
  `network_time=not_measured`;
- no MPI performance or multi-node speedup claim.

### Open evidence not promoted as an RQ result

- aggregate successor churn/orbit rows exist, but sufficient per-block
  lifetime/reuse/rank-tier lifecycle distributions remain
  `OPEN/NOT EVALUATED`;
- explicit keep, route-without-migration, co-location, and read-replica action
  comparisons remain unimplemented;
- integrated GPU ownership data plane, tiering, fused runtime epochs, and
  physical network execution remain open.

### Go/no-go

- mechanical two-family 50% gate;
- negative cells;
- formal successor decision `PASS` for sealed
  `orbitscale-jetson-v2/20260728-evidence-primary-v2`;
- correctness, traffic, fallback, false-positive, and local-cost gates all
  `PASS`, with no completeness reasons;
- preserve the controller-v2 v4 predecessor as historical `NO-GO` and exclude
  all predecessor rows from the successor decision;
- sensitivity remains `NOT_RUN`.

## 10. Limitations and Perlmutter plan

- virtual ranks do not model physical latency/progress/contention;
- Jetson does not prove distributed scaling;
- physical CUDA-aware MPI and collective publication remain;
- topology and dense distributed baseline validation;
- optional tiering/compression/approximation excluded;
- elasticity/SOSP scope requires real GPU release and concurrent-job benefit;
- the CPU virtual-rank ownership backend is not integrated with the packed CUDA
  executor;
- fused epochs, per-block lifecycle traces, tiering, the additional controller
  actions, and an independently executing P2 comparator remain `OPEN`;
- Perlmutter work is `ENTRY-ELIGIBLE / OPEN`: the successor passed its entry
  gate, but no MPI/physical phase was entered.

## 11. Conclusion

Restate the measured boundary rather than the ambition. The sealed successor
passes correctness, the formal emulated traffic gate, adverse fallback,
false-positive, and separated local-cost gates, so the Jetson entry decision
is `PASS`. Conclude exact local execution and deterministic virtual-rank
software correctness; do not promote physical ownership, network, tiering,
fused-runtime, or distributed-performance claims.
