# Current OrbitSparse code to OrbitScale map

Historical baseline audit point:
`c4e613ed3ce40ba78ff86fbdef8505f57a0debc1`, 2026-07-27
Current checkpoint: the sealed `evidence-primary-v4` local/virtual matrix is
complete and yields a formal `NO-GO`; physical MPI is `BLOCKED`

This map preserves the original 55-test Jetson baseline and distinguishes it
from the subsequently implemented OrbitScale local/virtual mechanisms and from
physical distributed work that remains open. A design document, trace field,
or similarly named local concept is not counted as an implementation.

## 1. Existing semantic substrate

| Substrate | Existing implementation and tests | Reuse contract |
|---|---|---|
| Gate validation and taxonomy | `Gate::Validate`, `GateAlgebraClass`, `GateIsExactlyDiagonal`, and `GateSemanticDigest` in `src/core/types.cpp`; tests in `tests/unit/test_gate_scheduler.cpp`, `tests/differential/test_randomized_differential.cpp`, and CUDA integration tests | Make the taxonomy a typed, single source of truth. Preserve finite-unitary validation and exact matrix-bit digests. |
| Complete CPU orbit | `BlockSparseBackend::ApplyGate` in `src/core/block_sparse_backend.cpp` constructs target-connected orbit bases from present blocks, reads absent inputs as zero, skips only all-zero complete orbits, and evaluates every \(2^k\) member | Retain as the correctness-first reference for block-orbit semantics. Do not confuse its amplitude-orbit counter with a distributed exactly-once counter. |
| Complete CUDA orbit | `DeviceOrbit`, `DeviceOrbit4`, active-ID/directory orbit builders, `SparseExternalTargetKernel`, and `SparseTwoTargetKernel` in `src/cuda/cuda_backend.cu` | Reuse the dense-tile executor after an OrbitScale transaction has assembled a complete input orbit. |
| CPU block-sparse store | `BlockPool` plus `unordered_map<logical_block, slot>` in `src/core/block_sparse_backend.cpp` | Useful reference store; it is sparse but not a single packed allocation. |
| CUDA active IDs and packed payload | `active_logical_`, contiguous payload state, phase tags, and `CudaSortedSparseInverseIndex` in `src/cuda/cuda_backend.cu` and `src/cuda/cuda_sorted_sparse_inverse.cu` | Use planner-on active-cardinality metadata as the scalable local data plane. Do not use the default-off dense logical directory as the OrbitScale model. |
| Exact output support and witness | `StructuralZeroAuthority::kExactCandidatePayloadWitness` in `include/sparseq/types.hpp`; CPU independent payload rescan in `BlockSparseBackend::ApplyGate`; CUDA `AuditStructuralZeroDecision`; fault tests in `test_block_sparse.cpp` and `test_cuda_backend.cpp` | This remains the only destructive semantic-zero authority. Prediction and cost models cannot bypass it. |
| Generation-safe local publication | CPU cross-block copy-on-write transaction and no-throw pointer commit in `src/core/block_sparse_backend.cpp`; CUDA `NextSparseGeneration` and `CommitSparseGeneration` in `src/cuda/cuda_backend.cu`; stale inverse and post-publication fault tests | Reuse the prepare/validate/commit shape. Current generations are process-local representation generations, not distributed block owner epochs. |
| Signed monomial and affine/phase frame | `DeviceBlockMonomialAction`, `DeviceAffinePhaseProgram`, deferred action accumulation, affine composition, phase-aware mixing, flush, and materialization in `src/cuda/cuda_backend.cu`; flags in `BackendConfig` | Reuse for exact signed-unit external monomial epochs. Extend only with a proof-backed representation for broader diagonal/monomial gates. |
| Legal circuit transformation | `GateScheduler` and commutation proofs in `include/sparseq/gate_scheduler.hpp` / `src/core/gate_scheduler.cpp`; `LayoutPlanner` in `include/sparseq/layout_planner.hpp` / `src/core/layout_planner.cpp` | Reuse dependency proofs and wire transforms as the legality layer for an epoch builder and bounded lookahead. |
| Exact sparse-to-dense transition | `CudaAutoBackend`, `CudaCuStateVecAutoBackend`, and `CudaCuStateVecPortfolioBackend` in `src/cuda` and `src/backends`; failure/OOD tests in the corresponding integration tests | Reuse the one-way, source-preserving conversion boundary and local cuStateVec backend. A distributed dense handoff is new work. |
| Trace/evidence seam | `GateTrace`, `BackendStats`, and CLI JSON serialization in `include/sparseq/types.hpp` and `apps/sparseq_run.cpp`; evidence schema tests in `tests/integration/test_cli_evidence.py` and Python unit tests | Extend with block identity, support lifetime/churn, ownership, transaction, routing, policy, and violation fields without relabeling modeled bytes as measured network bytes. |
| Workloads | Constructors in `include/sparseq/workloads.hpp` / `src/core/workloads.cpp` for reversible, affine, phase-heavy, fixed-Hamming, controlled-mixing, monomial hybrids, QFT, QAOA, and random families | Reuse deterministic constructors and circuit digests. Add a chemistry/UCC-or-ADAPT-inspired manifest only if it remains a generic gate-level test rather than a Hyperion imitation. |

## 2. Existing exactness coverage

The following coverage is already part of the passing baseline:

- basis and imported random sparse states;
- per-gate CPU dense versus CPU block-sparse differential comparison;
- randomized H, X, RZ, CNOT, negative-control, SWAP, and CZ sequences;
- FP32 and FP64 local backends;
- internal, external, and mixed one-/two-target gates;
- hand-authored generic one- and two-target unitaries;
- diagonal/monomial/mixing materialization boundaries;
- exact cancellation and block reclamation;
- signed-zero handling and retention of subnormal/nonfinite payload as active;
- injected false-zero classifier errors and independent witness veto;
- allocation/publication rollback;
- planner-on sparse inverse and affine/phase execution;
- exact sparse-to-dense conversion, OOD behavior, and conversion failure.

Phase 1 added seeded QR-generated arbitrary one-/two-target differential
sampling and a first-class bounded epoch plan with directly tested boundaries
in `tests/differential/test_gate_semantic_exactness.cpp` and
`tests/unit/test_gate_epoch.cpp`. These are OrbitScale additions and were not
part of the 55-test baseline above. `BuildGateEpochPlan` is unit-tested only:
the CLI, CPU/CUDA backend execution paths, and sealed campaign do not consume
the plan, and the campaign records one gate per epoch.

## 3. Partial substrate that must not be overclaimed

### 3.1 Local “canonical orbit owner”

The `owner_slot` elected by CUDA active-ID orbit builders is a local physical
payload slot used to emit one work item. It has:

- no rank;
- no owner epoch;
- no writer fencing token;
- no transaction ID;
- no migration semantics;
- no distributed exactly-once guarantee.

It must be renamed or documented as `canonical_local_orbit_slot` when touched.
It is not Certified Orbit Ownership.

### 3.2 Diagonal symbolic execution

The current code has payload-stationary exact metadata for signed-unit phases
and a support-nonexpanding fast path for general external/mixed diagonal gates.
The latter still transforms and scans active payload. Therefore:

- signed-unit diagonal/monomial metadata execution exists;
- general `RZ`, controlled phase, or `ZZ` epoch metadata execution is not yet
  established;
- “all diagonal epochs avoid payload reads” is not a current claim.

### 3.3 Local generation

CPU copy-on-write publication and CUDA `sparse_generation_` protect one
process-local representation. They do not provide:

- per-block payload versions;
- authoritative owner generations;
- a sharded global directory;
- atomic cross-rank support plus ownership publication;
- stale network-message rejection.

### 3.4 Dense fallback

The current exact fallback host-materializes a full state and imports it into a
local CUDA/cuStateVec backend. It is a useful correctness seam but is neither a
distributed scatter nor a physical cuStateVec Ex/ScaleQsim integration.

## 4. New OrbitScale components

| New component | Required interface or responsibility | Existing seam |
|---|---|---|
| Typed gate-semantic epoch IR | `Diagonal`, `Monomial`, `Mixing`, `GenericFallback`; ordered gate digests, legality proofs, materialization boundary | implemented in `gate_epoch`; general diagonal gates remain support-preserving but are not all payload-stationary |
| Epoch builder | Maximal legal same-class fusion without dependency violation; bounded program size; deterministic output | `BuildGateEpochPlan` is implemented and unit-tested, but is not integrated into the CLI, backend, or campaign |
| Immutable support snapshot | state UUID, semantic generation, complete active IDs, certificate and circuit-prefix digests, completeness bit | implemented for the CPU emulator in `certified_ownership`; CUDA active IDs and exact witness remain the local data-plane seam |
| Versioned active-block directory | `AbsentExactZero`, `Present`, `InFlight`, `Unknown`; owner rank/epoch, payload handle/version, fencing; target-only tier/nonresident extension | CPU virtual-rank ownership/version/fencing metadata is implemented, but its `Present`/ownership state has no tier/nonresident field or data path; that extension and physical sharding remain `OPEN` |
| Rank-local payload store | exact packed blocks keyed by generation and logical ID; authoritative versus replica role | emulator metadata store plus exact payload composition in `VirtualRankBackend`; CUDA binding remains future work |
| Virtual network | deterministic logical send/receive/ack queue; delay/drop/duplicate/reorder injection; byte/message counters | implemented deterministic protocol emulator; not a physical network measurement |
| Certified orbit transaction | canonical rank owner, generation validation, prepare, exactly-once execute, witness, atomic commit, retire, abort/retry | implemented and tested at `2/4/8` virtual ranks in the protocol and exact backend |
| Migration/replica lifecycle | source authority until commit, target validation, fencing, bounded forwarding, explicit non-authoritative replica | authoritative owner migration/fencing is implemented; short-lived read-replica action selection remains `OPEN` |
| Policy replay engine | six required policies on one semantic trace | implemented in `include/sparseq/orbit_policy.hpp` with JSONL/CSV evidence and campaign tooling |
| Ownership controller | bounded lookahead and explicit cost decomposition over route/message/migration/imbalance/metadata/conversion | canonical-owner selection and authoritative-migration accounting implemented; explicit keep, route-without-migration, co-location, and read-replica candidates remain `OPEN` |
| Distributed dense handoff | freeze, allocate all dense shards, scatter present blocks, zero certified absent ranges, collective validate, atomically switch | one-way source-preserving local conversion is implemented; the physical collective handoff remains `OPEN` |
| Ownership evidence schema | per-block life/churn, cross-owner orbit, route/replica/dense-equivalent bytes, messages, migrations, imbalance, decisions, violations | aggregate support/orbit/policy evidence is implemented; per-block lifetime/reuse distributions and rank-tier traces remain `OPEN` |

The controller derives bounded structural lookahead from the current committed
support/ownership state and support-independent future gate class, digest,
target geometry, and `external_target_mask`. It never consumes future realized
support or active-orbit lists, and sparse and dense candidates cover the same
remaining horizon. Policy P2 is the conservative
`replicate_complete_active_support` canonical-executor traffic upper bound, not
an independently executing zero-synchronization replica. Policy replay and
controller timings are modeled CPU costs. CUDA local mechanism calibration and
CPU virtual-ownership replay are separate paths, not an integrated CUDA
ownership data plane. Neither path measures network time.

## 5. Implementation order and remaining gate

1. Stabilize the typed classifier and epoch IR without changing backend
   semantics.
2. Add support-snapshot and block-view interfaces that expose packed exact
   state without forcing `ExportState`.
3. Implement a CPU virtual-rank transaction reference with exhaustive faults.
4. Compose exact payload through the CPU virtual-rank transaction reference;
   binding it to the packed CUDA data plane remains incomplete.
5. Add policies and a deterministic cost model.
6. Extend JSONL/CSV evidence and preregistered campaign scripts.
7. Run Jetson local kernels plus virtual-rank semantic-traffic experiments.
8. Decide go/no-go before adding MPI, storage, learned control, compression, or
   approximation.

The documented portions of steps 1--6 exist, subject to the
boundaries above: the epoch plan is not runtime-integrated, CUDA local
calibration and CPU virtual ownership are separate, and tier/nonresident and
per-block lifecycle traces remain `OPEN`. Step 7 is complete for the sealed
`evidence-primary-v4` matrix. Step 8 evaluates to `NO-GO`, so every physical
MPI/CUDA-aware action and the Perlmutter phase are `BLOCKED`. Unsealed
`evidence-primary-v2` and `evidence-primary-v3` remain excluded.

## 6. Build and test baseline

The existing configured Jetson tree passed:

```text
cmake --build --preset jetson-thor --parallel
ctest --preset jetson-thor
```

Result: 55/55 tests passed in 69.78 seconds. The paper artifact pipeline also
passed `make -C paper check`.

This is the historical pre-OrbitScale baseline. The sealed
`correctness-small-v2` development artifact subsequently completed 2,160
semantic tasks, 4,320 topology/horizon cells, and 4,136,832 six-policy epoch
rows with clean exactness. Its raw manifest digest is
`sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71`
and its processed manifest digest is
`sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e`.
Its report remains development-only, as does the smoke report. The sealed
`evidence-primary-v4` formal matrix completed 135 semantic tasks, 810 replay
cells, and 3,625,236 six-policy rows. Correctness is `PASS`. Exactly
`affine-reversible` and `monomial-local-mixing-hybrid` satisfy the required
sustained-sparse traffic gate, while `hadamard-prefix`, `qaoa-ring`,
`qft-seeded`, and `random` each select fallback in 0/90 cells. Calibration
executed 24/24 cases: 15 pass and nine adaptive-fallback cases fail.
Sensitivity is `NOT_RUN`; `network_time=not_measured`. The formal verdict is
`NO-GO`.

The raw logical/file seals are
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
and
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`.
The processed logical/file seals are
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
and
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`.

Every implementation phase must preserve the historical baseline and add
focused tests.
CUDA-less correctness development may additionally use:

```bash
cmake -S . -B build/orbitscale-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DSPARSEQ_ENABLE_CUDA=OFF \
  -DSPARSEQ_ENABLE_CUQUANTUM=OFF \
  -DSPARSEQ_BUILD_TESTS=ON \
  -DSPARSEQ_BUILD_BENCHMARKS=OFF
cmake --build build/orbitscale-cpu --parallel
ctest --test-dir build/orbitscale-cpu --output-on-failure --no-tests=error
```
