# OrbitScale distributed-ownership contract

Status: sealed `evidence-primary-v4` is complete with a formal `NO-GO`;
physical MPI/Perlmutter work is `BLOCKED`, with no physical performance claim
Semantic substrate: OrbitSparse  
Working system name: OrbitScale  
Local mechanism target: Jetson AGX Thor, ARM64/SBSA, CUDA 13, `sm_110`
Physical distributed target: Perlmutter A100, x86_64, `sm_80`, site MPI

## 1. Thesis and non-contributions

Sparse simulation is prior art. OrbitScale does not claim the first sparse,
exact-sparse, GPU-sparse, multi-GPU-sparse, distributed-sparse, zero-transfer,
tiered, fidelity-controlled, or sparse/dense-switching quantum simulator.

The bounded research hypothesis is:

> OrbitScale binds every certified-present block to one fenced, versioned
> authoritative inter-node owner at each gate epoch and uses legal circuit
> lookahead to choose local execution, remote routing, owner migration,
> rebalancing, or one-way densification. Certified-absent blocks never enter
> the ownership or payload data plane.

The candidate distinction is the conjunction of:

1. arbitrary runtime exact-support certificates produced from gate semantics;
2. a sharded gate-epoch/versioned authoritative-owner directory;
3. exactly-once complete-orbit execution and atomic epoch publication;
4. topology-aware route-versus-migrate-versus-densify control.

Versioned directories, migratable objects, sparse messages, cache management,
gate lookahead, and zero suppression are individually prior systems
mechanisms. “Verified support is a resource-management primitive” is motivation,
not a novelty claim. The conjunction remains `OPEN` until the literature,
trace, correctness, baseline, and physical multi-rank gates pass.

The implemented scope is deliberately narrower than the complete physical
architecture below. It comprises the implemented Phase-1 classifier,
standalone epoch planner, and exact local execution subset; a deterministic
`2/4/8` virtual-rank owner/transaction reference; canonical-owner selection
with authoritative migration; six-policy replay; and source-preserving one-way
local dense fallback. Explicit keep,
route-without-migration, co-location, short-lived read-replica selection,
physical transport, and distributed dense handoff remain `OPEN`.

`BuildGateEpochPlan` is a unit-tested planning component, not an integrated
CLI/backend/campaign path; the sealed campaign uses one gate per epoch. The
implemented `Present`/ownership state has no tier/nonresident field or data
path. That target extension, per-block lifetime/reuse distributions, and
rank-tier traces remain `OPEN`. CUDA local mechanism calibration and CPU
virtual ownership execute as separate paths rather than one CUDA ownership
data plane.

Approximate deletion, fidelity tiers, codec/tiering, NVMe/Lustre, and full
process/node-crash recovery are not part of OrbitScale v1. Transfer rollback,
idempotence, fencing, and fail-closed behavior remain core correctness.

## 2. Prior-system boundary

| System/family | Existing scope used as boundary | OrbitScale boundary |
|---|---|---|
| qblaze | exact nonzero-only multicore CPU state and queue/flush prediction | sparse execution is substrate, not novelty |
| Q-GPU | structural-zero chunk pruning, proactive transfer, gate reordering, dynamic GPU buffers, lossless compression, multi-GPU execution | arbitrary runtime exact support plus fenced inter-node owner changes |
| Hyperion | exact CUDA sparse SpMSpV and multi-node chemistry; sparse state replicated and Hamiltonian rows distributed | not a sharded sparse-state owner baseline |
| ScaleQsim | full dense state evenly mapped to static node/GPU ranges | dense distributed fallback and static-range baseline |
| AURORA-Q | full-state subset universe, fixed node owner ranges, dynamic node-local GPU/DRAM/Lustre residency, async cache | owner itself changes across nodes; tiering is optional |
| qstvec | public CPU/CuPy GPU top-\(k\)/\(p\)-mass sparse state | OrbitSparse approximation track, not v1 |
| BMQSim | fidelity-controlled compressed full-state blocks, multi-GPU groups, GDS | codec/storage is outside v1 |
| generic AMR/task runtimes | active-box remapping, migratable objects, logical/physical versions | gate-orbit safety and measured quantum policy remain required |

No “first” claim is inferred from this table. Every manuscript mark requires a
primary-source literature-ledger entry. If the strongest static exact-sparse or
route-only baseline matches or beats owner migration after all costs, the
dynamic-owner contribution is killed.

## 3. Authority model

### 3.1 OrbitSparse owns semantic existence

OrbitSparse exclusively owns:

- circuit and gate semantics;
- the exact active logical block set;
- complete-orbit exact witnesses;
- packed payload values and canonical state export;
- phase/affine frame and wire map;
- semantic generation and transactional support publication;
- sparse-to-dense value materialization.

It publishes an immutable, complete snapshot:

```text
SupportSnapshot {
  state_uuid
  semantic_generation
  exact_active_ids
  certificate_digest
  circuit_prefix_digest
  complete
}
```

Only a complete snapshot can certify absence. If `complete=true` and an ID is
not in `exact_active_ids`, every amplitude in that block is exactly zero under
the simulator's exact-zero contract.

### 3.2 OrbitScale owns execution authority and placement

In the target architecture, OrbitScale cannot add or remove semantic support.
For every present block it owns:

- one authoritative execution owner;
- owner epoch and writer fencing token;
- directory shard and routing epoch;
- payload and residency versions;
- route, migration, rebalance, and densification decisions;
- directory/network/migration/conversion telemetry.

The metadata shard home is stable and distinct from the dynamic payload owner:

```text
DirectoryShardHome(logical_block_id, directory_generation)
  = deterministic_hash(...) % directory_rank_count
```

A stable shard prevents directory metadata from following every payload
migration. Shard redistribution is a separate communicator-generation
transaction and is outside v1.

### 3.3 Presence is not a cache result

| Condition | Meaning | Required behavior |
|---|---|---|
| complete snapshot excludes ID | `AbsentExactZero` | no owner, payload, route, cache, tier, or prefetch lifecycle |
| snapshot includes ID and committed directory entry exists | `Present` | locate exactly one authoritative owner |
| snapshot includes ID but lookup/shard/owner is unavailable | `Unknown` | abort/fail closed; never create zero |
| migration/epoch candidate exists but is uncommitted | `InFlight` | source committed owner remains authoritative |

A directory miss, timeout, stale routing epoch, checksum error, or missing
owner is not a zero certificate.

## 4. Consistency model and interfaces

v1 is deliberately gate-synchronous. Gate \(g\) reads one immutable
`SupportSnapshot(g)` and one immutable `OwnershipDirectory(g)`. All output
payload and metadata become visible together at the \(g\rightarrow g+1\)
commit barrier. Asynchronous per-orbit commits are future work.

```text
BlockKey {
  state_uuid
  semantic_generation
  logical_block_id
}

OwnershipEntry {
  directory_shard
  owner_rank
  owner_epoch
  writer_fencing_token
  routing_epoch
  payload_version
  residency_version
  payload_checksum
  status
  placement_reason
}

OwnershipStatus {
  Stable
  RoutePinned
  MigrationPrepared
  CommitPrepared
  Forwarding
  Retired
}

ShardedOwnershipDirectory {
  LookupPresent(BlockKey, routing_epoch)
  PrepareEpoch(next_semantic_generation)
  CompareAndSwapOwner(BlockKey, expected_owner_epoch, candidate)
  PublishEpoch(directory_digest)
  AbortEpoch()
}

RouteEngine {
  RouteOperands(OrbitPlan, input_versions)
  ValidateReceive(RouteToken)
  Acknowledge(RouteToken)
}

OwnerMigrationEngine {
  PrepareTarget(MigrationPlan)
  TransferAndValidate(MigrationToken)
  CommitOwnerCAS(MigrationToken)
  FenceSource(MigrationToken)
  InstallForwarding(MigrationToken)
  RetireSource(MigrationToken)
}

DistributedDenseAdapter {
  DirectCuStateVec                 # one GPU
  CuStateVecEx                     # capability-gated
  ScaleQsimDenseAdapter            # Perlmutter, provenance-gated
}
```

Required invariants:

1. every present block has exactly one write-authoritative owner in a committed
   epoch;
2. read shadows, route buffers, and migration targets have no write authority;
3. owner epochs and fencing tokens increase monotonically and prevent ABA;
4. each complete gate orbit executes exactly once;
5. output payload, support snapshot, and ownership directory publish
   all-or-nothing;
6. a pre-commit failure preserves the complete state at \(g\);
7. stale/duplicate/lost messages cannot publish, double-apply, or fabricate
   zero.

## 5. Gate-epoch transaction

The following is the physical architecture target. The deterministic
virtual-rank reference implements canonical-owner planning, version checks,
present-input semantic routing, exactly-once complete-orbit execution,
authoritative migration, witnessing, atomic publication, abort/retry, and
fencing. Physical collectives, network transfer, and rebalance remain `OPEN`.

Each 1–2 target gate induces disjoint complete block orbits. A canonical orbit
ID and coordinator are deterministic functions of the circuit digest, gate
epoch, and logical orbit ID. Planner nondeterminism cannot change semantic
results.

```text
1. Freeze
   SupportSnapshot(g), OwnershipDirectory(g), routing epoch, topology view.

2. Enumerate
   Complete active/possibly-created gate orbits. Missing inputs are zero only
   when the complete support snapshot excludes them.

3. Plan
   execute_local | route_operands | migrate_owner | rebalance | densify.

4. Pin and validate
   Every input owner epoch, fencing token, payload version, and checksum.

5. Move without publishing
   Route input copies or prepare a migration target. The source remains the
   authoritative writer.

6. Execute once
   One execution owner applies the gate to the complete orbit.

7. Certify
   OrbitSparse exact-reduces every candidate output and creates
   SupportSnapshot(g+1).

8. Prepare
   Build sharded OwnershipDirectory(g+1), including newly present blocks and
   excluding snapshot-certified zeros.

9. Validate and commit
   Collectively validate orbit counts, versions, capacity, support/directory
   digests, and publish one epoch.

10. Fence and retire
    Fence old writers, install bounded forwarding records, release g readers,
    and retire obsolete payload.
```

The linearization point is the collective epoch publication. Gate kernel
completion, byte transfer, target allocation, or a local owner CAS alone does
not advance the quantum state.

## 6. Route and migration protocol

The implemented form of this protocol is deterministic virtual-rank
correctness machinery. Its bytes and messages are semantic emulator counters,
not physical network measurements.

Routing serves one or more gate orbits without changing authority. It records
source version, destination execution owner, payload byte, topology hops,
receive peak, and acknowledgement. A route retry is idempotent by token.

Migration changes the future authoritative writer:

```text
prepare target
  -> allocate candidate version
  -> copy and verify key/version/checksum
  -> CAS {owner_rank, owner_epoch, writer_fencing_token}
  -> publish routing epoch and forwarding record
  -> fence source writer
  -> retire source after all readers of g acknowledge
```

Before the CAS, the source is authoritative. After it, the source rejects
writes and may only forward bounded stale routes. A duplicate completion checks
token identity and returns the committed result. A stale completion cannot
overwrite a newer owner epoch.

Rebalancing is a batch of individually fenced migrations whose new directory
becomes visible only at an epoch commit. v1 does not replicate write authority.

## 7. Lookahead planner

The online planner can inspect:

- current committed exact support;
- current directory/topology/capacity;
- training-only calibration and past committed telemetry;
- within the bounded horizon, support-independent future gate class, semantic
  digest, target geometry, and `external_target_mask`.

It may seed structural prediction from current committed support. It cannot
inspect future input/output support, future active-orbit lists, future realized
amplitudes, held-out actions, or the full-trace oracle. Sparse and dense
candidates cover the same
`min(configured_horizon, remaining_epochs)` suffix, with both horizon counts
recorded in evidence.

Architecture-target actions:

```text
execute_local | route_operands | migrate_owner | rebalance | densify
```

The implemented online action model is canonical-owner selection,
authoritative migration, and one-way local densification. Explicit keep,
route-without-migration, co-location, short-lived read replication, physical
rebalance, and physical densification remain `OPEN`.

Architecture-target and additive baselines:

1. dense DirectCuStateVec / cuStateVec Ex / ScaleQsim;
2. exact sparse contiguous-range owner;
3. exact sparse deterministic-hash owner;
4. exact sparse training-only static-balanced owner;
5. route-only owner-computes;
6. reactive horizon-1 migration;
7. topology-blind rebalance;
8. topology-aware lookahead with fixed horizons;
9. full-trace oracle, evaluation only.

The implemented campaign replays the six preregistered policies: dense static
range, static sparse owner, full-replica sparse, topology-blind active routing,
Certified Orbit Ownership, and sparse-to-dense fallback. P2 uses
`replicate_complete_active_support`, a conservative canonical-executor traffic
upper bound that charges every present output to every non-authoritative peer
plus initial present support once; it is not an independently executing
zero-synchronization replica.

Every architecture-target action charges support/directory/planner time,
messages and bytes, allocation, temporary simultaneous copies, routing,
migration, computation, barrier, max-rank imbalance, commit, and dense
conversion. Migration requires a conservative break-even horizon plus
dwell/hysteresis. OOD or uncertain predictions decline migration and use
route-only or dense.

For the implemented subset, candidate-owner, migration, sparse-suffix,
dense-suffix, and conversion components are charged explicitly. Controller and
policy-replay timing is modeled or measured local CPU time; local CUDA timing
is separate. Neither is physical network time.

## 8. Trace-first gate

J1 moves no physical or network payload. One semantic support/orbit trace is
replayed under virtual owner mappings, with emulated semantic bytes and
messages, so a poor partition cannot create a false opportunity.

Minimum record:

- circuit, seed, gate, epoch, block and canonical orbit IDs;
- support generation/digest, create/delete, lifetime, churn, reuse;
- mapping ID, metadata shard, input owners, proposed output owner;
- interaction edges, cut/fanout, route byte and topology-hop byte;
- per-rank work/memory/send/receive and max/mean, CV, Gini;
- owner stability/change, migration byte, temporary peak and dwell;
- predicted/realized next use, action, cost and horizon;
- directory, commit, fallback and oracle costs.

This is the target trace contract. The sealed v4 campaign has aggregate
support/orbit/policy evidence, but not per-block lifetime/reuse distributions
or rank-tier traces; those records remain `OPEN`.

Held-out classes include persistent sparse, sparse-to-dense transition,
number-conserving/chemistry, and interference-heavy adverse circuits. Horizons,
calibration, workload families, seeds, and stop thresholds are preregistered.

An earlier architecture draft proposed additive J1 continuation thresholds:
a positive paired-bootstrap 95% lower bound, 10% modeled critical-path benefit
in two natural families, 20% topology-weighted byte reduction, 70% of oracle
opportunity, at most 5% adverse modeled overhead, and consistent sign at
4/16/64 virtual ranks and two block sizes. Sealed v4 did not run or adjudicate
that additive matrix; the formal experiment-matrix gate supersedes it for the
current decision. These thresholds are not performance results and cannot
rescue or reinterpret the v4 `NO-GO`.

## 9. Distributed dense handoff

This section specifies the physical handoff target and remains `OPEN`. The
implemented mechanism is a one-way, source-preserving local sparse-to-dense
conversion; failure leaves the committed sparse generation intact.

The one-way v1 transition is:

1. freeze a committed sparse epoch;
2. collectively agree on canonical dense shard and communicator mappings;
3. verify destination capacity, including simultaneous sparse+dense peak;
4. allocate every dense destination shard before freeing sparse payload;
5. scatter every present block in canonical wire order;
6. zero-fill only ranges excluded by the complete support snapshot;
7. validate norm, digest/checkpoint, layout, rank counts, and backend version;
8. atomically switch every rank to one dense generation;
9. remain dense.

Failure before step 8 preserves the sparse state. Conversion time, temporary
peak, network byte, synchronization, and validation are charged. Until the
separate elasticity branch, all allocated ranks stay in the control
communicator; an idle rank is not a released resource.

## 10. Fault matrix

| Fault | Required result |
|---|---|
| missing directory shard or timeout | `Unknown`; epoch abort, never zero |
| stale route/routing epoch | reject or bounded forward; no stale read |
| duplicate route/completion | idempotent token result |
| dropped route/ack | timeout and abort/retry without double apply |
| reordered messages | versions/fencing preserve order |
| stale owner CAS | CAS failure; newer owner preserved |
| source write after owner commit | fencing rejection |
| target failure before owner commit | source remains authoritative |
| checksum/key/generation mismatch | no publication |
| duplicate orbit execution request | exactly one committed output |
| partial epoch prepare | abort; complete state g remains |
| support/directory digest mismatch | no epoch commit |
| densification allocation/collective failure | sparse backend preserved |

Normal and injected-fault runs require zero false-zero, lost-block,
double-apply, stale-writer, and split-brain-owner events.

## 11. Capability and evidence contract

Each artifact records the fields applicable to its declared scope and marks
unavailable quantities explicitly. MPI, physical topology/network, and tail
latency fields are required only for a future physical artifact:

- architecture, compute capability, OS and kernel;
- CUDA driver/runtime/compiler and cuQuantum/cuStateVec versions;
- MPI implementation/ABI, CUDA awareness, rank/GPU binding and P2P;
- topology and link classes;
- memory model, allocator and temporary-peak scope;
- source SHA/dirty state, build flags, binary/config/calibration digests;
- support/directory/owner/routing generations and action tokens;
- compute, metadata, directory, route, migration, barrier and conversion time;
- message/network byte, max-rank memory/work/stall and tail epoch latency;
- correctness replay and fault outcomes;
- raw/processed manifests and figure generator.

| Preset | Evidence contract |
|---|---|
| `jetson-thor` | ARM64/SBSA, CUDA 13, `sm_110`, MPI off; real local CUDA calibration plus a separate CPU virtual-rank trace/transaction path |
| `perlmutter-a100` | x86_64, `sm_80`, site CUDA/cuQuantum/Cray MPICH; physical multi-rank evidence only after capability probe |

The historical Jetson baseline configured, built, and passed all 55 CTests on
2026-07-27 with CUDA 13.0.48 and the validated cuQuantum 26.06/cuStateVec 1.14
root. The Phase-1 classifier/standalone-planner/exact-local subset and the
Phase-2--3 local/virtual mechanisms were subsequently implemented within the
boundaries above.

The sealed `correctness-small-v2` development artifact completed 2,160
semantic tasks, 4,320 topology/horizon cells, and 4,136,832 six-policy epoch
rows with clean exactness. Its raw manifest digest is
`sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71`;
its processed manifest digest is
`sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e`.
This development report and the smoke report are `INCOMPLETE`. Unsealed
`evidence-primary-v2` and `evidence-primary-v3` were deliberately stopped
during implementation and are excluded.

The sealed `evidence-primary-v4` formal matrix completed 135 semantic tasks,
810 replay cells, and 3,625,236 six-policy rows. Correctness is `PASS`.
Exactly the required sustained-sparse families `affine-reversible` and
`monomial-local-mixing-hybrid` pass the traffic gate. The fallback gate fails:
`hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` each convert in
0/90 cells. Calibration evidence coverage is complete at 24/24 executed cases,
with 15 passing and nine adaptive-fallback failures. Sensitivity is `NOT_RUN`,
and `network_time=not_measured`. The mechanically derived verdict is `NO-GO`.

The raw logical manifest is
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
(file SHA-256
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`);
the processed logical manifest is
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
(file SHA-256
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`).

The Perlmutter preset has only been schema/list checked locally and proves
neither MPI nor cuStateVec Ex support.

Capability detection fails closed on architecture, SDK/library hash, MPI ABI,
CUDA-aware transport, topology, or backend mismatch. Silent single-process
fallback cannot be labeled distributed.

Jetson validates separate local CUDA mechanism calibration and CPU virtual
protocol/schema paths, not an integrated CUDA ownership data plane. It is not
evidence for physical network savings, distributed scaling, HBM/DRAM tiering,
GDS, or Perlmutter performance.

## 12. Phase and publication gates

Core order:

```text
J0 bounded thesis/contract
  -> J1 virtual-rank opportunity trace
  -> J2 owner-epoch transaction and faults
  -> J3 static-owner route-only baseline
  -> J4 lookahead migrate/rebalance/densify
  -> J5 Jetson mechanism preflight
  -> PM1 A100 calibration
  -> PM2 physical 2/4-rank correctness
  -> PM3 4-GPU mechanism isolation
  -> PM4 16-GPU benefit gate
  -> PM5 64-GPU confirmation
```

Current checkpoint: implemented local/virtual portions exercise parts of
J1--J4, but J1 per-block lifecycle traces, the unintegrated Phase-1 epoch
runtime, additional J4 actions, physical rebalance, transport, and distributed
densification remain `OPEN`. J5 has a complete sealed primary matrix and a
formal `NO-GO`. PM1--PM5, physical MPI, and the Perlmutter phase are therefore
`BLOCKED` and not authorized by this evidence.

SC/HPCA is the default target if the physical distributed runtime beats the
strongest exact static/route-only baselines with complete cost accounting.

S0–S2 storage/tiering/recovery is an optional branch after distributed-owner
value is shown. Approximation remains in the separate OrbitSparse paper.

SOSP is considered only after E0–E4:

1. compute a safe smaller active-GPU set;
2. fence/migrate owners and shrink a real worker/communicator set;
3. return GPUs through a scheduler or pilot and run another job on them;
4. reacquire/grow before support expansion or dense fallback;
5. improve concurrent-workload cluster throughput or JCT against scheduler
   baselines while reporting fairness and tail behavior.

Idle ranks or GPUs do not count as resource release.

## 13. Paper-structure contract

The existing `paper/` is the OrbitSparse single-GPU exact/accuracy manuscript.
OrbitScale claims do not enter it.

Only after J1 and physical multi-rank evidence, a separate OrbitScale
manuscript follows the logical and visual grammar of
`paper/PreviousPapers/{icdcs,sigmetrics}` and the current USENIX split:

- section-per-file TeX;
- a four-panel design overview:
  `SupportSnapshot → OwnershipDirectory → route/migrate/rebalance →
  epoch commit/densify`;
- an introduction comparison table covering exact support, dynamic universe,
  single owner, epoch transaction, topology lookahead, route/migrate,
  absent-block data-plane elimination, charged densification, and real GPU
  release;
- evaluation subsections in
  `Question → data figure → mechanism → negative condition → Answer` order.

No placeholder distributed graph, future-series number, or family-envelope
mark is promoted. No accuracy tier, NVMe, or crash-recovery mechanism appears
in the OrbitScale core contribution list.

## 14. Exit record

At every phase record:

- architecture decisions and rejected alternatives;
- files and exact commands;
- clean source/build/capability hashes;
- raw/processed artifacts and figure provenance;
- failed/negative cells and fault outcomes;
- claim scope and `PASS`, `KILL`, or `STOP`.

Difficulty, negative evidence, or an unprofitable owner policy is not
permission to weaken support authority, omit costs, change baselines, add
approximation, or invent a positive claim.
