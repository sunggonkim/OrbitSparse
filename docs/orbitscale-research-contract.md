# OrbitScale research contract

Project title:

> **OrbitScale: Certified Gate-Semantic Sparse Execution for Distributed
> Quantum Simulation**

Status: Phase 1 `PARTIAL / DEV-PASS`, Phases 2--3 implemented for local and
deterministic virtual-rank scope; sealed historical `evidence-primary-v4`
verdict `NO-GO` and sealed held-out successor `20260728-evidence-primary-v2`
verdict `PASS`, 2026-07-28
Semantic substrate: OrbitSparse exact mode
Local mechanism platform: Jetson AGX Thor
Candidate physical distributed target: Perlmutter A100; operational Jetson
entry decision `GO`, physical phase `NOT ENTERED`

## 1. Thesis

> Dense simulators partition the state; OrbitScale partitions only the live
> gate orbits.

The research hypothesis is deliberately conditional:

> For suitable circuit epochs, gate-induced active support has enough temporal
> and topology locality that a versioned, non-replicated ownership protocol can
> replace full-state replication and static dense-range exchange with
> certified orbit-scoped routing of only live state blocks.

The project must either substantiate this hypothesis on a preregistered
workload matrix or report that it does not hold. Sparse simulation, GPU sparse
simulation, distributed sparse simulation, tiering, and sparse-to-dense
switching are prior-art categories and are not first claims.

## 2. Scope boundary

The implemented local/virtual OrbitScale v1 contains:

- exact gate-semantic block support;
- complete-orbit execution for one- and two-target gates;
- a generation-versioned active-block directory;
- one authoritative owner per present block and generation;
- virtual-rank routing and ownership migration;
- an idempotent, exactly-once orbit transaction;
- a deterministic, auditable placement/routing/densification controller;
- a one-way exact dense fallback;
- fault injection and evidence traces.

Canonical-owner selection, authoritative migration accounting, six-policy
replay, and source-preserving one-way local dense fallback are implemented.
Explicit keep, route-without-migration, co-location, and short-lived
read-replica action candidates, a physical distributed dense handoff, and a
physical transport are not part of the implemented scope and remain `OPEN`.

OrbitScale v1 excludes:

- approximate threshold deletion or fidelity-budgeted pruning;
- generic CSR/COO or AI N:M sparsity as the quantum method;
- NVMe/GDS/storage tiering before the ownership protocol passes;
- learned or reinforcement-learning controllers;
- compression and lossy codecs;
- process/node crash recovery beyond transaction rollback and fail-closed
  message handling;
- a claim of physical multi-node speedup from virtual ranks on Jetson.

The existing OrbitSparse approximation work remains intact but is a separate
research track. Its ledgers and fail-closed patterns may inform engineering;
its deletion policies cannot authorize OrbitScale support changes.

## 3. Shared logical block abstraction

The implemented circuit compiler, local GPU executor, and deterministic
virtual-rank runtime use one logical block key:

```text
BlockKey = {state_uuid, semantic_generation, logical_block_id}
```

The implemented committed or transaction-visible ownership state of a block
is:

```text
AbsentExactZero

Present {
  owner_rank
  generation
  payload_handle
  payload_version
  authoritative = true
}

InFlight {
  transaction_id
  source_owner
  destination_owner
  generation
}
```

This is a shared logical schema, not a shared physical data plane. A future
physical runtime would have to preserve the same key and absence semantics, but
no MPI transport, physical rank-local store, HBM/DRAM/storage tier, or
distributed dense handoff is implemented.

Tier and nonresident location state exist only in the target extension:

```text
OPEN target extension, not implemented in v1 {
  tier
  residency
  nonresident_payload_locator
}
```

Current v1 has no tier field, present-but-nonresident directory state, or
lower-tier data path.

An optional future read replica would be a separate, explicitly
non-authoritative object bound to a source owner epoch and payload version. It
would never satisfy a write, commit, or absence proof. Controller selection of
this action remains `OPEN`.

`AbsentExactZero` is a semantic certificate, not a failed lookup. A timeout,
directory miss, missing current-v1 payload, checksum failure, or stale routing
epoch is `Unknown` and aborts or retries; it can never fabricate a zero block.

## 4. Gate-Semantic Block Sparsity

### 4.1 Diagonal epoch

Examples include `Z`, `S`, `T`, `RZ`, `CZ`, controlled phase, and `ZZ`.
Logical support cardinality and logical block IDs do not change. Accumulating
an exact symbolic phase/frame program and delaying payload materialization until
a mixing boundary is the target design.

Phase-1 development code implements typed gate classification and a standalone,
unit-tested `BuildGateEpochPlan`. That planner is not integrated into the CLI,
execution backends, or campaign path. Consequently, current evidence does not
establish runtime epoch fusion, delayed multi-gate materialization, or bounded
symbolic multi-gate execution. Separate signed-unit phase/affine tests establish
only their local operation semantics; general diagonal gates may still read and
transform payload.

### 4.2 Monomial/permutation epoch

Examples include `X`, `Y`, `CNOT`, `SWAP`, and other exactly classified
monomial one- or two-target unitaries. Logical support cardinality is
preserved. The preferred representation composes logical block-ID mappings,
wire/affine transforms, owner mappings, and exact phase metadata instead of
copying payload.

### 4.3 Mixing epoch

Examples include `H`, general `RX`/`RY`, and arbitrary one- or two-target
unitaries. A mixing gate:

1. enumerates the complete \(2^k\)-member block orbit;
2. skips the orbit only when every input member is certified absent;
3. materializes each present input and implicit exact-zero member;
4. executes the dense tile exactly once;
5. classifies every output block using exact payload values;
6. independently witnesses every proposed zero deletion;
7. publishes support, payload, generation, and ownership atomically.

Floating-point tolerances are allowed only when comparing complete output
states with an independent reference. They cannot delete semantic support.

## 5. Certified Orbit Ownership

The proposed distributed atomic unit, and the implemented virtual-rank atomic
unit, is a complete gate orbit rather than an individual message or block
write:

```text
plan
  -> choose canonical orbit owner
  -> validate input generations and owner epochs
  -> transfer only Present inputs
  -> execute the complete orbit exactly once
  -> witness all outputs
  -> prepare next support and ownership generation
  -> atomically publish
  -> retire the previous generation
```

Every transaction has a stable ID derived from the state, input generation,
gate epoch, canonical orbit ID, and retry attempt. Duplicate delivery returns
the recorded result; stale delivery cannot advance a generation. Before
commit, the source generation remains authoritative. After commit, fencing
tokens reject stale writers.

The implemented Phase-2 mechanism is a deterministic `2/4/8` virtual-rank
emulator. It models logical messages, delays, duplicates, reorderings, aborts,
retries, rank-local payload presence, and owner transitions, with exact comparison
against the single-rank reference. It is protocol-correctness and semantic
communication-topology evidence, not a network-performance benchmark.
Its logical transfers and owner stores are not a physical transport or shared
distributed data plane.

## 6. Deterministic controller

At every epoch, the implemented controller evaluates:

```text
canonical orbit-owner candidates
authoritative migration for the selected owner
sparse suffix cost over the bounded remaining horizon
dense suffix plus conversion cost over the same remaining horizon
source-preserving one-way local densification
```

Explicit keep, route-without-migration, co-location, and short-lived
read-replica candidates remain `OPEN`. The six-policy replay includes declared
baselines; it does not imply that each baseline is an online action candidate.
Physical distributed densification also remains `OPEN`.

Lower-tier staging is `OPEN`, not merely disabled: current v1 has no tier or
nonresident state field and no lower-tier data path. Any future extension must
preserve the exact absence semantics.

The auditable cost function is:

```text
C = alpha   * routed_bytes
  + beta    * message_count
  + gamma   * migration_bytes
  + delta   * load_imbalance
  + epsilon * metadata_cost
  + zeta    * sparse_to_dense_conversion_cost
```

All coefficients, lookahead horizons, topology parameters, and tie-breaking
rules are manifest-bound. The online controller seeds prediction from current
committed support and ownership. Within its fixed horizon, future inputs are
limited to support-independent gate class, semantic digest, target geometry,
and `external_target_mask`; it cannot inspect future input/output support,
future active-orbit lists, realized amplitudes, or a full-trace oracle. Every
implemented decision records its inputs, candidate owner costs, sparse/dense
suffix costs, selected owner or fallback, and reason.

The historical v4 implementation identity is
`orbitscale-certified-owner-controller-v2`. That pre-data semantic repair
requires sparse and dense fallback candidates to cover the same remaining
horizon; its lookahead derives only from gate geometry and committed history.
The evidence records both sparse and dense epoch counts so horizon equality can
be audited.

The sealed held-out successor identity is
`orbitscale-certified-owner-controller-v3`. In addition to the unchanged
equal-horizon comparison, v3 applies the preregistered current-density guard and
current sparse-versus-dense representation-footprint invariant in Section 9.1
of `docs/experiment-matrix.md`. Workload and role labels, seed, future realized
support or amplitudes, held-out outcomes, and measured evaluation time are not
decision inputs.

## 7. Required policy baselines

The same semantic support/orbit trace must be replayable under:

1. dense static range partition;
2. static sparse owner;
3. full-replica sparse;
4. topology-blind active routing;
5. lookahead-aware Certified Orbit Ownership;
6. sparse-to-dense fallback.

Additional contiguous/hash/static-balanced or oracle diagnostics are allowed
only as labeled additive baselines. They do not replace the six required
policies.

The P2 full-replica replay uses the conservative
`replicate_complete_active_support` rule: every present output is charged to
every non-authoritative peer and initial present support is charged once. It is
a canonical-executor traffic upper bound, not an independently executing
zero-synchronization replica.

## 8. Phase gates

### Phase 0: audit and design freeze

- create the five required architecture/evidence documents;
- distinguish existing substrate from new OrbitScale work;
- record the exact worktree and current full test baseline;
- preserve the current exact paths, tests, and user edits.

### Phase 1: gate-semantic local runtime — partial / development-pass

- one typed gate classifier;
- standalone unit tests for `BuildGateEpochPlan`;
- complete-orbit mixing and exact output witness;
- arbitrary one- and two-target unitary differential tests;
- exact sparse-to-dense transition tests.

`BuildGateEpochPlan` is not wired into the CLI, execution backends, or campaign.
Runtime dependency-preserving epoch fusion, delayed materialization, and bounded
symbolic multi-gate execution remain `OPEN`; standalone planner tests do not
constitute runtime or campaign evidence for those mechanisms.

### Phase 2: virtual-rank ownership — implemented

- `2/4/8` ranks, global directory, rank-local stores;
- canonical orbit owner and prepare/commit transaction;
- generation validation, migration, abort, retry;
- delayed, duplicate, dropped, and reordered message injection;
- zero false-zero, double-execution, lost-update, and owner-conflict events;
- exact agreement with the single-rank reference.

### Phase 3: policies and controller — implemented

- all six required policies on identical traces;
- complete communication, metadata, imbalance, conversion, and decision
  telemetry;
- deterministic, bounded, geometry-only lookahead with equal sparse/dense
  horizons;
- exact one-way local dense fallback when selected.

This implementation status is limited to canonical-owner selection,
authoritative migration, six-policy replay, and local fallback under
deterministic virtual ranks. The additional action candidates and physical
dense handoff listed above remain `OPEN`.

### Phase 4: Jetson campaign — historical `NO-GO`, successor `PASS`

- preregistered positive, transitional, conservation-structured, and adverse
  families;
- clean hardware/software manifests and fixed random seeds;
- raw JSONL/CSV, canonical processed data, scripts, tables, and figures;
- local CUDA time/memory separated from modeled virtual-rank traffic.

The sealed `correctness-small-v2` development artifact completed 2,160
semantic tasks, 4,320 topology/horizon cells, and 4,136,832 six-policy epoch
rows with clean exactness. Its raw manifest digest is
`sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71`;
its processed manifest digest is
`sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e`.
The development and smoke reports are both `INCOMPLETE` and cannot decide the
traffic gate. Unsealed experiment-v1 `evidence-primary-v2` and
`evidence-primary-v3` were deliberately stopped during implementation and are
excluded.

The sealed `evidence-primary-v4` completed all 135 semantic tasks, 810
topology/horizon replay cells, and 3,625,236 six-policy epoch rows. Correctness
is `PASS`, with zero exactness failures, support mismatches, or required
semantic-violation counters. Exactly two preregistered sustained-sparse
families pass the traffic gate: `affine-reversible` and
`monomial-local-mixing-hybrid`. The comparison is emulated semantic traffic
against the conservative P2 `replicate_complete_active_support`
canonical-executor upper bound and the P0 dense-static exchange equivalent; it
does not establish a physical replication, dense-exchange, or network result.

The fallback requirement fails in every required adverse family:
`hadamard-prefix`, `qft-seeded`, `random`, and `qaoa-ring` each pass 0/90
cells. Calibration evidence coverage is complete at 24/24 executed cases, but
only 15 passed; the nine `mechanism-adaptive-fallback` cases failed because the
required fallback was not selected. Sensitivity is `NOT_RUN`, and
`network_time=not_measured`.

The primary raw logical/file digests are
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
and
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`.
The processed logical/file digests are
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
and
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`.

The separately frozen controller-v3 successor used held-out seeds
`211, 223, 227, 229, 233` and completed 135/135 semantic tasks, 810/810
topology/horizon replay cells, and 3,624,264/3,624,264 six-policy epoch rows.
Correctness is `PASS`, with zero exactness failures, support mismatches, or
required semantic-violation counters. The same two sustained-sparse families,
`affine-reversible` and `monomial-local-mixing-hybrid`, pass the
50%-of-both-baselines gate. Each required adverse family passes 90/90 fallback
cells, all three sustained-sparse families pass their 90/90 false-positive
audits with zero conversion, and all 24/24 calibration cases pass. Sensitivity
remains `NOT_RUN`, and `network_time=not_measured`.

The successor raw logical/file digests are
`sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d`
and
`25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b`.
Its raw-inventory logical/file digests are
`sha256:3fab6d5466e13ef1e35e49a83d7d0a4837dff716181e067428aaf01f126383c2`
and
`f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d`.
The processed logical/file digests are
`sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d`
and
`d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a`;
the processed summary file SHA-256 is
`5f51834e33ae8e132064701575adf8800bce8e4dd4349c4acfaba93691b392c9`.

The preserved
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile`
directory is an excluded audit trace, not a decision artifact: it has no sealed
manifest and lacks the required explicit power-profile evidence. The clean
successor campaign is `20260728-evidence-primary-v2`.

An initial processed derivation of the clean raw campaign is likewise
preserved only as an excluded audit trace under
`20260728-evidence-primary-v2-nondeterministic-ordering-superseded`. It exposed
a serialization-only ordering defect in `generator_geometries`; the complete
geometry tuple is now sorted, and the corrected canonical bundle reproduced
byte-for-byte. Measurements and gate outcomes did not change.

### Phase 5: decision — successor `PASS`; operational entry `GO`

Advance to a physical Perlmutter implementation only when:

- every semantic invariant has zero violations;
- at least two distinct sustained-sparse workload families have routed state
  bytes at most 50% of both full-replica sparse bytes and dense
  static-exchange-equivalent bytes over the preregistered matrix;
- adverse dense families explicitly trigger densification/fallback;
- local kernel, directory, controller, and conversion overheads are separated;
- negative workloads and every preregistered seed are reported.

Otherwise, `JETSON_EVIDENCE_REPORT.md` records a no-go result without retuning
the workload or controller to manufacture a pass.

Primary-v4 triggers the historical `NO-GO` branch: its fallback and local-cost
gates failed despite clean correctness and the two-family traffic opportunity.
That sealed negative result remains immutable.

The independently preregistered controller-v3 successor passes every listed
gate, so the current operational Jetson entry decision is `GO`. This changes
the forward decision only; it does not relabel v4. The physical Perlmutter
phase is `NOT ENTERED`: no CUDA-aware MPI data plane, physical distributed
dense handoff, network timing, or multi-node speedup has been implemented or
measured by the Jetson campaign. Controller/policy-replay time is modeled or
measured local CPU time, local CUDA calibration is reported separately, and
neither is network timing.

## 9. Reconciliation with the existing architecture draft

The uncommitted `docs/orbitscale-architecture.md` and `plan.md` correctly
separate OrbitSparse semantic authority from OrbitScale distributed ownership
and must be preserved.

This contract resolves two competing acceptance definitions in favor of the
supplied research brief:

- required correctness/emulation coverage is `2/4/8` virtual ranks;
- the required Jetson traffic gate is the two-family 50%-of-both-baselines
  criterion above.

The draft's `4/16/64` trace diagnostics, stronger statistical continuation
tests, and additional static/reactive/oracle policies may remain as additive
experiments. They cannot replace, weaken, or silently redefine the required
gate.

The existing `paper/` tree remains the OrbitSparse manuscript. OrbitScale
planning is written in separate Markdown documents until evidence justifies a
separate manuscript; no distributed claim is inserted into the current
OrbitSparse LaTeX paper.

## 10. Phase-0 baseline record

Repository state at audit:

```text
branch: main
HEAD: c4e613ed3ce40ba78ff86fbdef8505f57a0debc1
pre-existing user edits:
  M docs/orbitscale-architecture.md
  M plan.md
```

Platform:

```text
host: thor, aarch64
kernel: Linux 6.8.12-tegra
CMake: 3.28.3
Ninja: 1.11.1
C++: GCC 13.3.0
CUDA compiler: CUDA 13.0
configured CUDA architecture: sm_110
build type: Release
CUDA/cuStateVec/tests/benchmarks: enabled
```

Commands and results:

```text
cmake --build --preset jetson-thor --parallel
  PASS; strict-warning build current, no work required

ctest --preset jetson-thor
  PASS; 55/55 tests, 0 failed, 69.78 s

make -C paper check
  PASS; no dangling citation/reference check failure,
  12 body pages, 16 pages including references
```

The build uses fatal C++ warnings:
`-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror`; CUDA host warnings
are also fatal. This historical baseline validates the pre-OrbitScale local
substrate only. The subsequent virtual-rank mechanism is bounded by the
Phase-2 status and sealed development evidence above; neither establishes
physical distributed correctness or performance.
