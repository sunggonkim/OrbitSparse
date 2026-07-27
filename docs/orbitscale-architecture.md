# OrbitScale architecture contract

Status: J0 design contract, no OrbitScale performance claim  
Semantic substrate: OrbitSparse  
Working system name: OrbitScale  
Primary local target: Jetson AGX Thor, ARM64/SBSA, CUDA 13, `sm_110`  
Future target: Perlmutter A100, x86_64, `sm_80`, site MPI

## 1. Thesis and boundary

OrbitScale tests one thesis:

> Verified sparse support is a resource-management primitive.

OrbitSparse remains the sole authority for whether a logical block exists in a
committed quantum state. OrbitScale consumes that committed support and decides
where a present block resides, how it is staged, and when exact sparse
execution hands off to a dense backend.

The following states are not interchangeable:

| State | Payload exists? | May execute? | Meaning of a miss |
|---|---:|---:|---|
| `AbsentExactZero` | no | no payload work | absence is authorized only by the committed support directory |
| `Present` | yes, in exactly one authoritative residency generation | after required stage | a cache/storage miss is an error or a request to locate the payload, never zero |
| `InFlight` | source remains authoritative and pinned | only after validated publication | an incomplete transfer cannot change semantic support |

A zero-certified block has no payload, cache line, storage record, network
message, or prefetch lifecycle. A lower-tier block is still present and must
not be reconstructed as zero.

Approximate deletion is not part of J1--J5. Existing fidelity code remains a
separate OrbitSparse research track. OrbitScale experiments set deliberate
deletion off and require zero approximation receipts.

## 2. Ownership

### 2.1 OrbitSparse owns semantics

OrbitSparse exclusively owns:

- circuit and gate semantics;
- active logical block IDs and packed payload;
- logical-to-physical directory;
- phase/affine frame;
- exact witness and false-zero accounting;
- sparse semantic generation;
- candidate validation and transactional publication;
- canonical state export and sparse-to-dense conversion.

No residency policy may add or remove a logical block, advance the semantic
generation, weaken a witness, or fabricate state on a miss.

### 2.2 OrbitScale owns residency

OrbitScale may act only on immutable, committed semantic generations. It owns:

- logical residency metadata;
- stage, prefetch, demote, evict, and recovery requests;
- transfer versions and completion ordering;
- cache admission/eviction policy;
- transfer/checksum/queue/stall telemetry;
- exact sparse versus one-way dense handoff proposals.

Transfer completion publishes a residency version, not a semantic generation.

## 3. Core interfaces

The following names define the contract; J2 may refine the C++ layout without
changing the state machine.

```text
BlockKey {
  logical_block_id
  semantic_generation
}

SparseSupportDirectory {
  Presence = AbsentExactZero | Present | InFlight
  owner
  payload_version
  certificate
  checksum
  dirty
  pin_count
  residency
  last_use_epoch
  next_use_hint
}

TieredBlockStore {
  Stage(BlockKey, destination)
  Prefetch(BlockKey, destination)
  Evict(BlockKey, destination)
  Commit(TransferToken)
  Recover(StateUuid, semantic_generation)
}

TransferEngine {
  Prepare
  Submit
  Validate
  PublishResidency
  RetireOldCopy
}
```

Jetson logical residencies are:

```text
DeviceResident
HostPinnedOrManaged
LocalNVMe
```

Jetson device and host memory are backed by the same SoC DRAM. These labels are
logical access/residency classes, not physical HBM and host-DRAM tiers.

Perlmutter residencies are:

```text
HBM
HostDRAM
Lustre
RemoteRank
```

`RemoteRank` is ownership/routing metadata, not a storage substitute.

## 4. Transfer transaction

Every transfer follows:

```text
prepare
  -> pin committed source
  -> allocate destination version
  -> submit copy or I/O
  -> wait on CUDA event / I/O completion
  -> verify key, generation, length, checksum, owner
  -> atomically publish new residency version
  -> retire old copy when pin/refcount permits
```

The source remains authoritative until publication. Candidate sparse
generations remain pinned until the OrbitSparse witness, directory validation,
and semantic commit all succeed. The residency manager cannot evict them.

Required idempotence:

- a duplicate completion is ignored after validating token identity;
- a stale completion cannot overwrite a newer residency version;
- a failed promotion leaves the old source authoritative;
- a failed demotion retains the upper-tier copy;
- checksum mismatch aborts publication;
- recovery chooses the newest complete manifest whose records all validate.

## 5. Dense handoff

Dense backends are narrow adapters:

```text
custom_dense_cuda
direct_cuStateVec
cuStateVec_Ex             # later, capability-gated
ScaleQsimDenseAdapter     # later, Perlmutter only
```

`direct_cuStateVec` is the local dense exact oracle and fallback.
`cuStateVec_Ex` is a dense multi-device/process backend, never a sparse block
store.

The MVP sparse-to-dense transition is:

1. freeze a committed sparse semantic generation;
2. allocate a dense target with recorded capacity/workspace;
3. materialize every present block in canonical wire order;
4. fill only directory-certified absent blocks with zero;
5. validate norm, digest/checkpoint, and layout;
6. atomically switch the backend;
7. remain dense for the rest of v1.

Failure before step 6 preserves the sparse source. Conversion time, temporary
peak, bytes, and validation are charged.

## 6. Capability and platform contract

Each artifact records:

- architecture, compute capability, OS and kernel;
- CUDA driver/runtime and compiler;
- cuQuantum SDK and cuStateVec versions;
- CPU/compiler/CMake/Ninja fingerprints;
- memory model and allocator mode;
- MPI implementation and ABI, rank/GPU binding, P2P;
- filesystem/storage and topology;
- source SHA, dirty state, build flags, binary hash;
- platform preset and calibration-table digest.

Required presets:

| Preset | Contract |
|---|---|
| `jetson-thor` | ARM64/SBSA, CUDA 13, `sm_110`, MPI off, pinned validated cuQuantum 26.06 / cuStateVec 1.14 |
| `perlmutter-a100` | x86_64, `sm_80`, MPI capability-gated, site-matched CUDA/cuQuantum/Cray MPICH |

`CMakePresets.json` provides configure/build/test presets with these names.
The Jetson preset was configured, built, and exercised through all 55 CTests
on 2026-07-27 with CUDA 13.0.48 and the validated local cuQuantum
26.06/cuStateVec 1.14 root. The Perlmutter preset has only been syntax/list
checked locally; its description explicitly withholds MPI and cuStateVec Ex
support.

Presets select architecture and existing build options. They do not themselves
prove the host architecture, SDK version, library hash, MPI ABI, or topology.
J0 therefore remains partial until a fail-closed, machine-readable Capability
probe records and validates those fields on each target.

Circuit IR, traces, correctness vectors, certificates, and schema are
portable. Binaries, policies, thresholds, and calibration tables are not.

If cuStateVec Ex and the site MPI ABI are incompatible, the Perlmutter path
must use an explicit communicator adapter or fail capability detection. It may
not silently run one process and label the result distributed.

## 7. J1 trace-only schema

J1 moves no payload. `--virtual-device-block-cap` emulates capacity pressure
and records the actions a policy would have taken.

Per gate epoch and block, record:

- active block/amplitude/orbit density;
- support expansion and contraction;
- first/last use and lifetime;
- churn and reuse distance;
- complete-orbit size and target/control locality;
- virtual admission, prefetch, demotion, eviction;
- anticipated transfer/read/write bytes;
- conservative transfer and stall lower bounds;
- sparse-to-dense conversion estimate and measured calibration;
- planner/controller time;
- policy reason and OOD status.

Held-out workload classes:

- persistent sparse support;
- sparse-to-dense transition;
- dense/interference-heavy adverse.

J1 passes only if a preregistered held-out analysis shows a reproducible region
where reuse/lifetime can amortize staging plus metadata. Otherwise J2 stops and
the negative result is retained.

## 8. J4 policy baselines

All policies use the same support authority and cost scope:

1. `exact_sparse_no_tier`
2. `sparse_plus_LFU_baseline`
3. `sparse_plus_reuse_score_baseline`
4. `static_sparse_tiering`
5. `topology_blind_dynamic`
6. `support_aware_tiering`
7. `sparse_to_dense_cuStateVec_fallback`
8. trace oracle, evaluation only

AURORA-like LFU and reuse-score policies are baselines, not copied code.
Every decision charges metadata, allocation, materialization, transfer,
checksum, publication, retirement, stalls, and dense conversion.

The controller may choose:

```text
keep | prefetch | demote | evict | execute_sparse | densify
```

It may not choose support deletion.

## 9. Fault matrix

J2/J3 tests cover at least:

| Fault | Required result |
|---|---|
| stale CUDA/I/O completion | ignored; newer residency preserved |
| duplicate completion | idempotent |
| failed promotion | old source remains authoritative |
| failed demotion | upper copy retained |
| checksum mismatch | no publication |
| wrong block/generation/version | no publication |
| interrupted manifest | recover last complete generation |
| cache/storage miss for present block | explicit error/recovery, never zero |
| attempted in-flight candidate eviction | rejected |
| sparse-to-dense failure | sparse state preserved |

False-zero events must remain zero under normal and injected faults.

## 10. Evidence and claim rules

No J1--J5 performance number enters the paper until a fresh, clean,
hash-sealed artifact includes:

- source/build/platform/capability;
- circuit and semantic digests;
- policy and virtual/physical capacity;
- timing and memory scopes;
- transfer/read/write/network counters;
- support, residency, churn, and fallback traces;
- correctness replay and injected-fault outcome;
- raw/processed manifests and figure generator.

Jetson validates mechanisms and invariants. It is not evidence for physical
HBM/DRAM tiering, PCIe/GDS behavior, Perlmutter capacity, or distributed
scaling.

Target venue is SC/HPCA for the support-lifecycle runtime. SOSP is considered
only after the system reallocates released GPUs to concurrent jobs and
demonstrates cluster-level JCT or throughput improvement with an appropriate
scheduler baseline.

## 11. Phase exit checklist

At the end of J0--J5 record:

- architecture decisions and unresolved alternatives;
- files changed;
- tests run and exact commands;
- artifacts and hashes;
- failed/negative cells;
- claim scope;
- whether the next phase is PASS, KILL, or STOP.

Failure to find a profitable opportunity is a valid result. It is not
permission to weaken support authority, omit costs, or invent a positive
claim.
