# OrbitScale Jetson experiment matrix

Status: preregistered contract; Phase 1 `PARTIAL / DEV-PASS`, Phases 2--3
implemented for local and deterministic virtual-rank scope; immutable
historical `evidence-primary-v4` verdict `NO-GO` and sealed held-out successor
`20260728-evidence-primary-v2` verdict `PASS`, 2026-07-28
Decision: operational Jetson entry `GO`; physical Perlmutter phase
`NOT ENTERED`

## 1. Research questions

### RQ1: Exactness

Does gate-semantic local and virtual-rank execution match the single-rank dense
reference for every supported gate class, state transition, rank count, and
fault schedule?

### RQ2: Local feasibility

What local CUDA kernel, directory, materialization, controller, conversion, and
memory overhead is incurred by Gate-Semantic Block Sparsity on Jetson?

### RQ3: Active-orbit locality

Across a preregistered circuit matrix, how long do active blocks live, how
often do they churn, how frequently do complete mixing orbits cross owners,
and how much semantic state traffic does active-only routing require?

Primary-v4 and its controller-v3 successor evaluate aggregate support/orbit
counters and emulated semantic traffic, but they do **not** evaluate per-block
lifetime or reuse-distance distributions, per-rank lifecycle distributions, or
any rank-tier distribution. Those RQ3 subquestions are
`NOT EVALUATED / OPEN`; aggregate epoch counters cannot be presented as their
substitute.

### RQ4: Policy comparison

On the identical semantic support/orbit trace, how do static dense ranges,
static sparse ownership, full sparse replication, topology-blind routing, and
lookahead-aware Certified Orbit Ownership compare?

### RQ5: Dense fallback

Does the deterministic controller stop paying sparse routing and conversion
overhead when QFT, Hadamard-rich, or random circuits destroy the sparse
advantage?

## 2. Platforms and evidence labels

### Jetson mechanism run

Required manifest fields:

```text
Jetson model
CPU and GPU configuration
physical memory
OS and kernel
CUDA runtime/driver/compiler
cuQuantum and cuStateVec version
compiler and flags
git commit and dirty paths/digest
binary digest
benchmark command
circuit digest and random seed
precision
block size
virtual rank count
virtual topology
controller horizon and coefficient digest
timing and memory scope
temperature, clocks, throttling status at before/after endpoints
```

The endpoint snapshots detect obvious drift across a long campaign but are not
continuous thermal, clock, or throttling telemetry.

The immutable v4 controller is
`orbitscale-certified-owner-controller-v2`. Version `v2` was a pre-data
semantic repair: sparse and dense fallback predictions cover the same
`min(configured_horizon, remaining_epochs)` suffix. Prediction is seeded by
current committed support and ownership, while future inputs are limited to
support-independent gate class, semantic digest, target geometry, and
`external_target_mask`. It never reads future input/output support, future
active-orbit lists, or future realized amplitudes. Both sparse and dense epoch
counts are recorded for audit.

The sealed held-out successor uses
`orbitscale-certified-owner-controller-v3`. It retains the equal-horizon rule
and adds the preregistered current-density guard and current
sparse-representation-versus-dense-representation footprint invariant in
Section 9.1. Workload/role labels, seed, future realized support or amplitudes,
held-out results, and measured evaluation time are forbidden decision inputs.

Allowed evidence labels:

- `measured_local_cuda_time`;
- `measured_local_requested_memory`;
- `emulated_semantic_state_bytes`;
- `emulated_message_count`;
- `emulated_owner_transition`.

Disallowed labels include `network_time`, `MPI speedup`, `multi-node
efficiency`, and `distributed scaling`.

### Future Perlmutter run

Perlmutter cells are not part of the Jetson decision artifact. They require a
separate capability manifest, CUDA-aware MPI validation, rank/GPU binding,
topology discovery, physical network counters, and dense distributed
baselines.

The sealed primary-v4 result did not pass its preregistered Jetson entry gate
and remains an immutable historical `NO-GO`. The independently preregistered,
held-out controller-v3 successor passes every Jetson gate, so the current
operational entry decision is `GO`. The physical Perlmutter phase is
`NOT ENTERED`: there is no CUDA-aware MPI implementation result, physical
network counter, distributed dense baseline, or physical scaling measurement.
Any future physical result requires its own capability manifest and cannot
reinterpret or discard the primary-v4 negative result.

## 3. Fixed workload families

All generators are deterministic and bind their complete gate trace to the
manifest. Existing constructors are reused where available.

| Family | Workload | Generator/parameters | Expected role, not promised result |
|---|---|---|---|
| sustained sparse | `affine-reversible` | `MakeAffineReversibleCircuit(q, depth, seed)` | one-amplitude support with monomial/affine metadata |
| sustained sparse | `phase-heavy` | `MakePhaseHeavyCircuit(q, depth, active_qubits, seed)` | bounded support plus diagonal epochs |
| sustained sparse | `monomial-local-mixing-hybrid` | `MakeMonomialLocalMixingHybridCircuit(q, block_bits, 16, epochs, active_external_qubits, seed)` | repeated symbolic epochs and bounded local mixing |
| conservation structured | `fixed-hamming` | `MakeFixedHammingWeightCircuit(q, depth, seed)` | number-conserving RBS mixing; chemistry-relevant structure without claiming a chemistry solver |
| bounded-support transition | `controlled-mixing` | `MakeControlledMixingCircuit(q, depth, active_qubits, seed)` | controlled support growth and mixed owner orbits |
| sparse-to-dense | `qft-seeded` | `MakeSeededQftCircuit(q, seed)` | dense-support transition with independent instances |
| sparse-to-dense | `hadamard-prefix` | `MakeHadamardPrefixCircuit(q, active_qubits)` followed by a fixed diagonal suffix in the manifest | controlled density ramp |
| adversarial dense | `random` | `MakeRandomCircuit(q, depth, seed, 0.5)` | interference-heavy adverse case |
| adversarial dense | `qaoa-ring` | `MakeQaoaRingCircuit(q, layers, seed)` | structured but mixing-heavy negative/control case |

A UCC/ADAPT-inspired gate-level workload is optional until its constructor and
provenance are reviewed. It cannot replace `fixed-hamming` in the primary
matrix or be described as a Hyperion reproduction.

## 4. Matrix profiles

### 4.1 `correctness-small`

Purpose: exhaustive per-gate/reference and fault-matrix validation.

```text
qubits:             8, 12
depths:             32, 96
seeds:              11, 41, 73, 101, 149
precision:          FP64 primary; FP32 repeat
block_bits:         4, 6
virtual_ranks:      2, 4, 8
topology:           fully_connected_unit_cost
controller_horizon: 1, 4
workloads:          every family in Section 3, size-adjusted
reference:          CPU dense per gate; cuStateVec final state when available
faults:             every row in docs/correctness-invariants.md
```

For hand-authored and seeded arbitrary unitaries, add:

```text
one-target U draws per seed:  8
two-target U draws per seed:  8
generation method:            seeded complex QR with fixed phase convention
```

The generated matrix and resulting unitary digest are stored in the raw
artifact. QR tolerance validates test construction only; support deletion
remains exact.

### 4.2 `evidence-primary`

Purpose: preregistered policy and traffic decision.

```text
qubits:             18
depth:              256 where generator accepts depth
seeds:              11, 41, 73, 101, 149
precision:          FP64
block_bits:         8
virtual_ranks:      2, 4, 8
topologies:         ring, two_group_hierarchical
controller_horizon: 1, 4, 8
policies:           all six required policies
workloads:          all Section-3 families
timed repeats:      10 after 5 warm-ups for local mechanism timing
policy replay:      one semantic trace per circuit cell, replayed by all policies
```

The full preregistered crossing is reported. Policies do not rerun the quantum
state with policy-specific support; otherwise a placement could manufacture
its own opportunity.

#### Controller-v3 held-out successor

The controller-v3 successor preserves the geometry, precision, rank/topology
crossing, horizons, policies, workloads, depth rules, traffic threshold, and
timing repetitions above. It uses the pre-data controller rule specified in
Section 9.1 and the held-out seeds:

```text
seeds:              211, 223, 227, 229, 233
controller:         orbitscale-certified-owner-controller-v3
evidence schema:    2
```

These seeds are disjoint from v4 and are included in full; no favorable
seed/rank/topology/horizon subset is selected. The required adaptive-fallback
calibration uses the same q18/b8 geometry and covers all 18 qubits under the
default controller.

### 4.3 `sensitivity`

Purpose: determine whether conclusions are an artifact of one geometry.

```text
qubits:             20, 22
depths:             128, 512 where accepted
seeds:              41, 101
precision:          FP32 and FP64
block_bits:         8, 12
virtual_ranks:      2, 4, 8
topology:           ring, two_group_hierarchical
controller_horizon: 4, 8
policies:           all six required policies
```

Optional `4/16/64` virtual-rank and additional block-size trace diagnostics
from the existing architecture draft are labeled `additive-sensitivity`.
They do not replace the required `2/4/8` cells or enter the primary Jetson
50% traffic gate.

## 5. Required policy definitions

### P0. Dense static range

Every rank owns a fixed contiguous dense state range. For every cross-range
gate, compute dense-equivalent exchange from the full shard ranges required by
the baseline algorithm. This is a semantic byte denominator on Jetson, not a
measured ScaleQsim/cuStateVec Ex time.

### P1. Static sparse owner

Each present logical block maps to a fixed owner by the declared static
mapping. Only present blocks consume storage, but ownership never migrates.
Cross-owner complete orbits route present operands to the canonical execution
owner.

The sealed mapping is `stable_fnv1a64_logical_block_mapping`, with domain
`sparseq-static-sparse-logical-block-owner-v1`. Contiguous-range and
static-balanced alternatives are not implemented and are not claimed.

### P2. Full-replica sparse

The sealed conservative rule is `replicate_complete_active_support`: charge
every present output block to every non-authoritative peer and charge the
initial present support once. Replicated bytes, messages, and aggregate/peak
memory are charged. This replay is a canonical-executor traffic upper bound,
not an independently executing zero-synchronization replica implementation.

### P3. Topology-blind active routing

Ownership is static. One canonical orbit owner receives only present input
members. Rank distance and future uses do not influence placement.

### P4. Certified Orbit Ownership

The implemented controller selects a canonical orbit owner and accounts
authoritative migration using the fixed horizon, topology, committed history,
support-independent future gate geometry, and declared cost coefficients.
Sparse and dense candidates cover the same remaining horizon; it cannot inspect
future realized amplitudes, support, or active-orbit lists.
Explicit keep, route-without-migration, co-location, and short-lived
read-replica action candidates remain **OPEN** and are not claimed by this
campaign.

### P5. Sparse-to-dense fallback

The controller includes the fully charged one-way conversion and dense suffix
cost. Controller-v3 additionally applies the frozen current-density guard and
current sparse-versus-dense representation-footprint invariant in Section 9.1.
Once dense, the run remains dense. Allocation/import failure preserves the
exact sparse generation. This is an implemented local fallback; a physical
distributed dense handoff remains **OPEN**.

## 6. Cost-model calibration

Before the primary policy campaign:

1. measure local block/tile kernel times by gate class, block geometry,
   precision, and active-member count;
2. measure directory lookup/update and controller time;
3. measure local sparse-to-cuStateVec conversion, including simultaneous peak;
4. declare logical network alpha/beta/topology parameters for each emulated
   topology;
5. seal coefficients and their digest.

The emulated network coefficients are scenario parameters, not Jetson
measurements. The byte-only decision gate is evaluated independently of
modeled time. No coefficient is retuned after inspecting held-out primary
results.

Policy-replay and controller timings are modeled or measured local CPU costs.
Local CUDA kernel and conversion timing are reported separately. None of these
fields is physical network timing.

## 7. Required trace fields

### Identity and provenance

```text
schema_version
run_id
source/build/binary/config digests
circuit/workload/seed/gate digests
precision, qubits, depth, block_bits
virtual rank count and topology digest
policy, controller version, horizon, coefficient digest
```

### Support and orbit

```text
semantic generation
logical block ID
active block count and density
block create/delete generation
support lifetime, churn, reuse distance
canonical complete orbit ID and size
present input/output member counts
eligible and all-zero skipped orbits
cross-owner orbit indicator and ratio
```

Per-block create/delete, lifetime, churn, and reuse-distance distributions are
target trace fields. Primary-v4 and the controller-v3 successor report
aggregate epoch-level counters, not these distributions.

### Ownership and communication

```text
directory shard and owner rank/epoch
payload version
target tier/nonresident residency fields (OPEN; absent from current v1)
transaction ID and phase
canonical execution owner
routed state bytes
replicated bytes
dense-static-exchange-equivalent bytes
message count
migration count and bytes
replica count and bytes
per-rank send/receive/work/memory
max/mean imbalance and coefficient of variation
```

Current v1 has no tier/nonresident ownership field or HBM/DRAM/storage data
path. Lower-tier staging, physical placement, and rank-tier distributions
remain `OPEN`.

### Local cost and decision

```text
local kernel time
directory time and metadata bytes
controller time
conversion time/bytes/simultaneous peak
implemented canonical-owner and sparse/dense candidate costs
selected implemented owner or fallback decision and reason
dense fallback generation
```

Explicit keep, route-without-migration, co-location, short-lived read-replica,
and lower-tier staging actions remain unimplemented and are not implied by
these fields.

### Correctness

```text
reference backend and tolerance
relative L2, max absolute error, squared fidelity
support mismatch count
false-zero violations/vetoes
double-execution violations
lost updates
authoritative-owner conflicts
stale-message acceptances
exactness result
```

## 8. Analysis rules

- The unit of pairing is one circuit/seed/geometry/rank/topology cell.
- Every policy consumes the same sealed semantic trace.
- Byte ratios use sums within a cell before aggregation.
- Report every seed and cell, not only family medians.
- Primary family summaries report median, range, and paired bootstrap 95%
  confidence intervals when sample count permits.
- A missing cell is a campaign failure until rerun or explicitly reported.
- Fault-injection traffic is reported separately from no-fault policy traffic.
- Warm-up, verification, state export, and trace serialization are outside the
  local kernel timer but remain separate end-to-end costs.
- Metadata, directory, controller, conversion, and simultaneous peak are never
  hidden inside an “other” category.
- Direct committed-directory snapshot timing is reported separately. The
  remaining ownership/directory/protocol/runtime-bookkeeping interval is
  labeled as a combined residual and is never presented as directory time.
- Conversion allocation peaks are accounted/requested allocation-byte sums,
  not measured process RSS or HWM.
- Existing OrbitSparse exploratory results may motivate calibration but cannot
  be relabeled as OrbitScale evidence.

## 9. Current evidence checkpoint

The sealed `correctness-small-v2` development artifact completed 2,160 semantic
tasks, 4,320 topology/horizon replay cells, and 4,136,832 six-policy epoch rows
with clean exactness. Its raw manifest digest is
`sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71`;
its processed manifest digest is
`sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e`.
It is development evidence and its report is `INCOMPLETE`; the sealed smoke
report is also `INCOMPLETE`.

Experiment-v1 `evidence-primary-v2` and `evidence-primary-v3` were deliberately
stopped during implementation, were never sealed, and are excluded from
analysis.

The sealed `evidence-primary-v4` completed the entire preregistered primary
matrix: 135 semantic tasks, 810 topology/horizon replay cells, and 3,625,236
six-policy epoch rows. Correctness is `PASS`: exactness failures, support
mismatches, and every required semantic-violation counter are zero. Within the
preregistered sustained-sparse set, the 50%-of-both-baselines traffic gate
passes exactly `affine-reversible` and
`monomial-local-mixing-hybrid`. These are virtual-rank semantic-byte results:
P2 is the conservative `replicate_complete_active_support` canonical-executor
traffic upper bound, P0 is a dense-static exchange equivalent, and neither is a
shared physical data-plane measurement.

The formal verdict is nevertheless `NO-GO`. Each required adverse family has
zero passing fallback cells: `hadamard-prefix` 0/90, `qft-seeded` 0/90,
`random` 0/90, and `qaoa-ring` 0/90. Calibration evidence coverage is complete
at 24/24 executed cases, but only 15 passed; all nine
`mechanism-adaptive-fallback` cases failed because the required fallback was
not selected. Thus the local-cost/calibration gate also fails. Sensitivity is
`NOT_RUN` and remains only an additive robustness qualifier.

The primary raw logical manifest digest is
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
and its manifest file SHA-256 is
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`.
The processed logical manifest digest is
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
and its manifest file SHA-256 is
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`.
`network_time=not_measured`.

Applying the preregistered rule below to v4, its contemporaneous Perlmutter
entry decision `FAILED` and was `BLOCKED`. That is the immutable historical v4
disposition, not the current successor decision in Section 9.2. A future
controller redesign cannot relabel this sealed result or omit its negative
workloads.

### 9.1 Controller-v3 successor preregistration

The complete v4 `NO-GO` exposed two mechanism defects rather than missing
evidence. First, the replay controller charged the full one-time dense
conversion while omitting sparse local execution and resident-representation
cost, so even a `1024/1024` support could not leave sparse mode within horizons
`1/4/8`. Second, the required q18/b8 adaptive calibration used only six
Hadamard gates and reached at most `64/1024` blocks. Both defects and the v4
negative result remain part of the evidence record.

A separate `orbitscale-jetson-v2` successor is frozen before any held-out
primary row is executed. It uses
`orbitscale-certified-owner-controller-v3` and evidence schema v2. The v3
decision is workload- and seed-independent:

```text
if current_density < 1/2:
    keep sparse
else if current_sparse_representation_bytes
        >= dense_representation_bytes:
    densify with reason sparse_representation_not_smaller
else:
    apply the existing equal-horizon six-term cost comparison

current_sparse_representation_bytes =
    current_active_blocks * block_bytes
    + current_active_blocks * metadata_bytes_per_block
    + current_live_orbits * metadata_bytes_per_orbit

dense_representation_bytes =
    logical_block_count * block_bytes
```

Both representation footprints, both equal-horizon cost candidates, the
one-time conversion volume, simultaneous sparse/dense residency, and the typed
decision reason are recorded. Future realized support, future amplitudes,
workload/role labels, held-out outcomes, and measured evaluation time are not
controller inputs. The representation rule is a lifecycle invariant: once the
certified sparse payload plus its required directory/orbit metadata is no
smaller than the dense payload, sparse storage has lost the property for which
it is retained. It is not a claim that the one-time conversion is amortized
within every short suffix.

The adaptive mechanism calibration covers all 18 qubits at q18/b8 and retains
the default controller; `allow-no-fallback` and force-immediate profiles are
forbidden for the required fallback case. The held-out primary seeds are
`211, 223, 227, 229, 233`, disjoint from v4. Workloads, q18/b8/FP64 geometry,
depth, ranks `2/4/8`, ring/two-group topologies, horizons `1/4/8`, the 0.50
traffic threshold, and all four adverse-family requirements remain unchanged.
The successor additionally fails closed if any sustained-sparse family
densifies.

The v4 raw and processed artifacts are immutable predecessors and are excluded
mechanically from v2 aggregation. Their file hashes at this freeze point are:

```text
v4 raw manifest:
d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84
v4 raw inventory:
20cea9b61a8a366d460f68973516cbd20ed15e6773e0242b75d4dcacd69f4db7
v4 processed manifest:
a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7
v4 processed summary:
08818ee0eb5098e928dae4262f2b8e0480c21a4053bfa159ae48e8a949daacbf
```

Development smoke, calibration, and correctness runs may use only non-held-out
inputs. After strict build/test and tamper checks pass, the v2 primary is run
once and sealed without coefficient, threshold, workload, seed, or gate
replacement based on its outcome. Its result may supersede the operational
Perlmutter decision, but it cannot supersede or relabel v4 as historical
evidence.

### 9.2 Controller-v3 held-out successor result

The clean decision artifact is
`data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2`, with canonical
processed evidence in the matching `data/processed/orbitscale-v2` directory.
The prior
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile`
directory is preserved only as an excluded audit trace: it has no sealed
manifest and lacks the required explicit power-profile evidence.

The initially derived processed bundle is preserved separately as
`20260728-evidence-primary-v2-nondeterministic-ordering-superseded` and is not
decision evidence. It exposed only nondeterministic serialization order in
`generator_geometries`; sorting the complete geometry tuple made the corrected
canonical bundle byte-for-byte reproducible without changing any measurement
or gate outcome.

The successor completed 135/135 semantic tasks, 810/810 topology/horizon
replay cells, and 3,624,264/3,624,264 six-policy epoch rows. Correctness is
`PASS`: exactness failures, support mismatches, and every required
semantic-violation counter are zero. Exactly the required two sustained-sparse
families, `affine-reversible` and `monomial-local-mixing-hybrid`, pass the
50%-of-both-baselines traffic gate.

The fallback audit is complete and passes in every required adverse cell:
`hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` each pass 90/90.
The false-positive audit also passes: `affine-reversible`,
`monomial-local-mixing-hybrid`, and `phase-heavy` each retain sparse execution
in all 90/90 cells. Calibration coverage is complete and all 24/24 cases pass.
Sensitivity remains `NOT_RUN`, and `network_time=not_measured`.

The successor raw logical/file digests are
`sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d`
and
`25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b`.
The raw-inventory logical/file digests are
`sha256:3fab6d5466e13ef1e35e49a83d7d0a4837dff716181e067428aaf01f126383c2`
and
`f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d`.
The processed logical/file digests are
`sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d`
and
`d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a`;
the processed summary file SHA-256 is
`5f51834e33ae8e132064701575adf8800bce8e4dd4349c4acfaba93691b392c9`.

Applying the unchanged rule below, the successor verdict is `PASS` and the
operational Jetson entry decision is `GO`. This forward decision does not
alter the historical v4 `NO-GO`. The physical Perlmutter phase remains
`NOT ENTERED`; virtual ranks are not physical speedup evidence, local CUDA
calibration remains separate from policy replay, and no network time was
measured.

## 10. Go/no-go rule

`JETSON_EVIDENCE_REPORT.md` returns `PASS` only when all conditions hold:

1. every no-fault primary campaign cell has the following zero-violation
   evidence, and both deterministic fault-template suites pass at `2/4/8`
   virtual ranks:

   ```text
   false_zero_violations = 0
   double_execution_violations = 0
   lost_updates = 0
   authoritative_owner_conflicts = 0
   stale_message_acceptances = 0
   exactness = PASS
   ```

   The fault-template suites are `test_certified_ownership` over its eight
   protocol faults and `test_virtual_rank_backend` over all 21 non-`none`
   `VirtualFaultKind` values. They establish deterministic protocol-template
   coverage, not every workload-by-seed campaign fault cell. Fault traffic is
   excluded from the no-fault policy ratios.

2. at least two distinct sustained-sparse families in the preregistered
   primary matrix satisfy:

   ```text
   active_orbit_state_traffic_bytes =
       policy_routed_bytes + policy_migration_bytes
   certified_policy_state_traffic_bytes =
       active_orbit_state_traffic_bytes
       + policy_replica_bytes
       + sparse_to_dense_conversion_bytes
   sum(certified_policy_state_traffic_bytes)
       / sum(full_replica_sparse_state_traffic_bytes) <= 0.50
   sum(certified_policy_state_traffic_bytes)
       / sum(dense_static_exchange_equivalent_bytes) <= 0.50
   ```

   The report includes every seed and rank count and does not select a
   favorable subset. This pre-data accounting clarification makes the original
   routed-state gate stricter: migration, replication, and conversion traffic
   cannot disappear from the Certified-policy numerator.

3. the sparse-to-dense and adversarial families explicitly select dense
   fallback when the sealed controller predicts that sparse routing is not
   beneficial;

4. local sparse kernel, directory, controller, and conversion overhead are
   reported separately;

5. raw data, processed summaries, tables, figures, and hashes reproduce from
   checked-in scripts.

Failure yields `NO-GO`, retains all negative results, and recommends either a
controller/protocol redesign justified by the failed mechanism or a scope
reduction to a local exact sparse-runtime paper. It does not authorize seed,
workload, threshold, baseline, or coefficient cherry-picking.
