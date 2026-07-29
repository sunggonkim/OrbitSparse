# OrbitScale claim boundaries

Status: Phase 1 `PARTIAL / DEV-PASS`, Phases 2--3 implemented for local and
deterministic virtual-rank scope; sealed
`orbitscale-jetson-v2/20260728-evidence-primary-v2` verdict `PASS`, 2026-07-28.
The immutable `orbitscale-jetson-v1/20260727-evidence-primary-v4` predecessor
remains a historical `NO-GO`. The Jetson entry gate is eligible for a separately
scoped Perlmutter phase, but that physical phase is `NOT ENTERED`: no MPI
implementation, physical measurement, or distributed result exists.
Candidate title: **OrbitScale: Certified Gate-Semantic Sparse Execution for
Distributed Quantum Simulation**

## 1. Claim discipline

OrbitScale is evaluated as a conditional systems hypothesis:

> Dense simulators partition the state; OrbitScale partitions only the live
> gate orbits.

The sentence is a design thesis, not a result. The evidence program asks
whether evolving exact gate-level support exhibits enough temporal and
topology locality for certified active-only routing and versioned ownership to
beat full sparse replication and static dense exchange in suitable epochs.

Every public claim must name:

- the implemented mechanism;
- the platform and rank type (virtual or physical);
- the workload/seed/geometry scope;
- whether time/bytes are measured, emulated, or modeled;
- the exact baseline;
- the correctness result;
- the raw/processed evidence file and figure/table generator.

## 2. Prohibited claims

The project does not claim:

- the first sparse quantum simulator;
- the first exact sparse quantum simulator;
- the first GPU sparse quantum simulator;
- the first multi-GPU or multi-node sparse quantum simulator;
- the first zero-block compute or transfer suppression;
- the first sparse/dense switching simulator;
- the first HBM/DRAM/storage-tiered simulator;
- the first versioned directory or migratable-object runtime;
- a general advantage for sparse quantum simulation;
- multi-node speedup, efficiency, or network performance from Jetson virtual
  ranks;
- physical HBM/DRAM/NVMe/GDS behavior before implementing and measuring it;
- learned-controller benefit before a learned controller exists;
- exactness for any approximate threshold deletion;
- chemistry performance from a conservation-structured gate proxy;
- a Perlmutter result before a clean physical Perlmutter artifact exists.

No broad `first`, “no prior work,” family-envelope checkmark, or exhaustive
novelty statement is allowed from the current bounded literature audit.

## 3. Candidate contribution claims

The following are candidates whose wording remains conditional until the
specified gate passes.

### C1. Gate-Semantic Block Sparsity

Candidate claim:

> OrbitScale classifies finite one- and two-target gates by unitary semantics,
> composes legal diagonal and monomial epochs symbolically, and materializes a
> complete active orbit only at a mixing boundary.

Required evidence:

- typed classifier and deterministic epoch IR;
- dependency-preserving fusion proofs;
- payload-stationary traces for every gate class claimed symbolic;
- complete-orbit and exact-witness tests;
- arbitrary one-/two-target unitary differentials;
- local CUDA timing and memory with negative/full-density cases.

Current status: `PARTIAL / DEV-PASS` for the Phase-1 local scope. Typed gate
classification and the standalone `BuildGateEpochPlan` have unit tests, and
complete-orbit mixing, exact witnessing, and atomic local publication are
tested. `BuildGateEpochPlan` is not integrated into the CLI, execution
backends, or campaign. Runtime dependency-preserving fusion, delayed
materialization, bounded symbolic multi-gate execution, and corresponding
payload-stationary traces remain `OPEN`. Signed-unit phase/affine operation
tests do not close that runtime-integration gap.

### C2. Certified Orbit Ownership

Candidate claim:

> OrbitScale uses the complete mixing-gate orbit as an atomic distributed
> execution unit, routes only certified-present inputs, executes the orbit
> exactly once, and atomically publishes versioned output support and one
> authoritative owner per present block.

Required evidence:

- `2/4/8` virtual-rank directory and rank-local stores;
- transaction IDs, generations, payload versions, owner epochs, fencing;
- delayed/duplicate/dropped/reordered fault injection;
- zero false-zero, double-execution, lost-update, stale-message, and
  owner-conflict violations;
- exact agreement with a single-rank reference;
- later, a physical transport implementation before using the word
  “distributed” for performance.

Current status: `IMPLEMENTED` for deterministic `2/4/8` virtual ranks. The
versioned directory, rank-local stores, exactly-once complete-orbit
transaction, migration fencing, retry/abort paths, fault templates, and exact
single-rank comparison are implemented. This status is protocol-correctness
evidence only: no MPI/CUDA-aware transport, physical rank ownership, network
timing, or distributed speedup is claimed. The CUDA `owner_slot` remains only
a canonical local work-item election.

### C3. Lifecycle controller

Candidate claim:

> A bounded-lookahead controller selects a canonical orbit owner, accounts
> authoritative migration, replays six declared policies, and compares sparse
> and fully charged dense suffixes before a source-preserving one-way local
> dense fallback.

Required evidence:

- deterministic manifest-bound coefficients and horizons;
- all six required policy baselines on one sealed semantic trace;
- equal sparse/dense remaining horizons and no future-support, future-orbit, or
  held-out oracle leakage;
- complete component-cost and regret/decision traces;
- negative/adverse families that choose dense fallback.

Current status: the Phase-3 local/virtual mechanism and
`orbitscale-certified-owner-controller-v3` are `IMPLEMENTED`, and the sealed
successor lifecycle gate is `PASS`. Above the manifest-bound one-half density
guard, controller-v3 compares the current certified sparse representation,
including block and orbit metadata, with the dense payload. It selects the
source-preserving one-way local fallback with typed reason
`sparse_representation_not_smaller` when sparse storage is no smaller;
otherwise it retains the equal-horizon six-term sparse/dense cost comparison.
The decision uses current committed support and ownership plus
support-independent future gate class, digest, target geometry, and
`external_target_mask`; it cannot read workload or role labels, held-out
outcomes, measured evaluation time, future realized amplitudes, future support,
or future active-orbit lists.

The controller-v2 predecessor remains part of the record: its sealed v4
campaign failed the lifecycle gate because every required adverse cell retained
sparse mode. That `NO-GO` is not relabeled by the successor. Explicit keep,
route-without-migration, co-location, short-lived read-replica, and lower-tier
staging actions remain `OPEN`, as does the physical distributed dense handoff.
The six replay policies are baselines, not six implemented online action
choices. Controller and local-mechanism timing are CPU/local measurements or
modeled replay costs, never physical network timing.

### C4. Active-orbit locality

Preregistered threshold claim, now evaluated:

> In at least two preregistered sustained-sparse workload families, certified
> policy replay incurs at most half the emulated semantic state bytes of both
> the conservative P2 full-replica traffic upper bound and the P0 dense-static
> exchange equivalent, with zero semantic violations.

Required evidence:

- the complete `docs/experiment-matrix.md` primary campaign;
- every seed and `2/4/8` rank cell;
- sealed raw and processed bytes;
- exact baseline definitions;
- mechanical go/no-go evaluation.

Current status: `TRAFFIC CRITERION PASS / FORMAL JETSON PASS` for the sealed
controller-v3 successor. The clean
`orbitscale-jetson-v2/20260728-evidence-primary-v2` campaign completed 135
semantic tasks, 810 topology/horizon replay cells, and 3,624,264 six-policy
epoch rows. Correctness is `PASS`, with zero exactness failures, support
mismatches, or required semantic-violation counters. C4's scoped traffic
criterion passes exactly `affine-reversible` and
`monomial-local-mixing-hybrid` within the preregistered sustained-sparse set.

All four required adverse-family audits pass:
`hadamard-prefix`, `qft-seeded`, `random`, and `qaoa-ring` each select exactly
one one-way fallback in 90/90 cells. The separate false-positive audit also
passes: `affine-reversible`, `monomial-local-mixing-hybrid`, and `phase-heavy`
remain sparse in 90/90 cells each. MAXN local calibration and separated-cost
evidence pass 24/24 cases. Sensitivity is `NOT_RUN`, and
`network_time=not_measured`.

The successor raw logical/file digests are
`sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d`
and
`25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b`.
The processed logical/file digests are
`sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d`
and
`d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a`.

The immutable v4 predecessor remains a historical `NO-GO`: it completed the
same 135 tasks and 810 replay cells with clean correctness and the same
two-family traffic opportunity, but each adverse family passed 0/90 fallback
cells and only 15/24 calibration cases passed. Its raw logical/file digests are
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
and
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`;
its processed logical/file digests are
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
and
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`.
The historical unsealed `orbitscale-jetson-v1` attempts named
`evidence-primary-v2` and `evidence-primary-v3` remain excluded. The
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile` successor
attempt is an audit note only and is not evidence.

P2 here is only the sealed `replicate_complete_active_support`
canonical-executor traffic upper bound, not an independent replica data plane;
P0 is an emulated dense-exchange equivalent. The result therefore supports
local exact and deterministic virtual-rank correctness plus a bounded semantic
traffic observation, not physical ownership, tiering, network savings, or
distributed performance.

## 4. Evidence ladder

| Stage | Claims allowed | Claims still forbidden |
|---|---|---|
| Phase 0 architecture | “We define/test the hypothesis”; current code-substrate facts | any OrbitScale result or novelty conclusion |
| Phase 1 local runtime | exact local gate-semantic behavior and measured Jetson local overhead in tested cells | ownership, routing, network, multi-node benefit |
| Phase 2 virtual ranks | emulator protocol correctness under declared faults; emulated semantic traffic | physical network time, MPI scaling, failure recovery beyond modeled faults |
| Phase 3 policy replay | modeled/emulated policy comparison on sealed traces | measured distributed speedup |
| Phase 4 Jetson evidence | local CUDA time/memory plus virtual semantic-traffic opportunity/no-opportunity | physical network savings or Perlmutter performance |
| Perlmutter correctness | physical 2/4-rank protocol correctness and actual bytes on tested topology | larger-scale performance until separately measured |
| Perlmutter evaluation | measured speedup/efficiency/bytes/tail latency at exactly tested scales and workloads | untested cluster, circuit, storage, or elasticity generalization |

An evidence stage may return a negative result. Later-stage wording cannot
retroactively upgrade an earlier modeled quantity into a measurement.

Phase 1 is `PARTIAL / DEV-PASS` with standalone planner tests but no runtime
fusion integration; Phases 2--3 are implemented for their stated local and
deterministic virtual-rank scope. Phase 4 is complete with a formal successor
`PASS`, while the sealed v4 predecessor remains a historical `NO-GO`. The
Jetson entry gate is eligible for a separately scoped Perlmutter phase, but no
physical phase has been entered and no MPI implementation or physical result
exists. The supported result remains local exact execution, deterministic
virtual-rank correctness, bounded semantic-traffic accounting, and separately
measured local mechanism evidence. Any physical work must preserve both the v4
negative result and the successor's exact scope; it cannot upgrade modeled
virtual traffic into measured network behavior.

## 5. Prior-work boundary

The current local bounded audit establishes categories that OrbitScale must not
repackage:

| Prior scope | Boundary for OrbitScale |
|---|---|
| dense distributed state partitioning, including ScaleQsim/cuStateVec paths | dense static range and dense fallback baseline |
| Q-GPU structural-zero chunk pruning, reordering, proactive transfer, buffers, compression, and multi-GPU execution | do not claim zero-transfer or multi-GPU sparsity; test arbitrary runtime support plus fenced evolving ownership |
| Hyperion exact/approximate chemistry sparse execution | do not claim chemistry-specific sparse novelty; compare only after its state-replication scope is verified in the primary ledger |
| AURORA-Q-style fixed dense-subset ownership and local tier residency | ownership migration is distinct from residency; tiering is not a core contribution |
| qblaze and other exact sparse-state simulators | sparse execution and queue/flush ideas are substrate/baselines |
| qstvec, retained-mass, compression, BMQSim, and related approximation | separate OrbitSparse accuracy track; no OrbitScale v1 deletion claim |
| generic versioned directories, task runtimes, AMR, and migratable objects | generic mechanisms are prior systems techniques; quantum gate-orbit safety and measured policy value must supply the contribution |

This table is a boundary checklist, not a completeness or novelty proof.
`paper/literature-ledger.md` currently focuses on OrbitSparse and must receive a
separate primary-source distributed-ownership delta before any stronger
OrbitScale differentiation claim is frozen. In particular, Hyperion
replication, AURORA-Q, and generic runtime comparisons require primary-source
ledger entries rather than relying only on architecture prose or code
provenance notes.

## 6. Existing evidence that may be reused

Existing OrbitSparse artifacts may support only narrowly matching statements:

- local complete-orbit exactness;
- packed active-ID/payload behavior;
- exact payload witness and false-zero veto;
- local generation-safe publication;
- signed-unit phase/affine metadata execution;
- local sparse-to-cuStateVec conversion behavior;
- measured Jetson local crossover and negative full-density behavior.

They may not support:

- rank ownership;
- routed, replicated, or dense-equivalent bytes;
- message count or topology benefit;
- migration correctness;
- distributed exactly-once execution;
- physical multi-GPU or multi-node performance.

The current `paper/` is an OrbitSparse manuscript centered partly on
approximation and sparse-AI transfer. It remains separate and must not be
renamed in place. The implemented local/virtual OrbitScale mechanisms do not
imply a physical distributed system or performance result.

## 7. Required negative statements

The evaluation and abstract must say, when supported by results:

- Jetson virtual ranks validate protocol semantics and communication topology,
  not physical multi-node speed;
- QFT, Hadamard-rich, QAOA, or random circuits can erase sparse benefit;
- one-way local dense fallback is a successful controller outcome only in
  cells that explicitly select it; failure to select it is retained as a
  negative result;
- metadata, routing, migration, and conversion can dominate at high density or
  churn;
- the hypothesis applies only to the workload/epoch region demonstrated by
  the preregistered matrix;
- failure of the two-family 50% traffic gate is a no-go result, not a reason to
  change the workload after observation.

## 8. Language rules

Use:

- “certified exact-zero absence” for semantic support;
- “present but nonresident” only for a future explicitly implemented target
  extension; current v1 has no such state or data path;
- “virtual-rank semantic traffic” for Jetson-emulated bytes;
- “measured local CUDA time” for Jetson kernel/runtime timing;
- “canonical local orbit slot” for the existing CUDA work-item representative;
- “authoritative virtual owner rank” for the implemented directory protocol,
  and “physical owner rank” only after a transport implementation exists;
- “candidate distinction” until the primary-source audit and evidence gates
  pass.

Avoid:

- “zero” for a lookup miss;
- “owner” without saying local slot versus authoritative rank;
- “network savings” for emulated logical bytes;
- “distributed speedup” for virtual ranks;
- “exact” for threshold-pruned support;
- “chemistry result” for fixed-Hamming or UCC-inspired proxy circuits;
- “general” or “universal” beyond tested gates, qubits, ranks, and workloads.

## 9. Claim-to-evidence publication rule

Every manuscript result sentence must map to one row in
`paper/claims-to-evidence.md` containing:

```text
claim ID
exact scoped wording
implementation commit/binary digest
workload matrix cells
raw manifest and aggregate digest
processed summary and digest
table/figure generator
correctness counters
qualification label
known negative/limitation
```

If any field is absent, the sentence remains a hypothesis, design description,
or future-work statement. It cannot appear as an empirical conclusion.
