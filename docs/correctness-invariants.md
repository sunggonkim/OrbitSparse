# OrbitScale correctness invariants

Status: sealed `evidence-primary-v4` is complete with a formal `NO-GO`;
correctness passes for the documented local and deterministic `2/4/8`
virtual-rank scope
Applies to: exact local execution, virtual ranks, and future physical ranks

The sealed primary matrix completed 135 semantic tasks, 810 replay cells, and
3,625,236 six-policy rows. Its correctness gate is `PASS`: exactness,
support-mismatch, and all required semantic-violation counters are zero. The
formal result is nevertheless `NO-GO`. Exactly the two required
sustained-sparse families, `affine-reversible` and
`monomial-local-mixing-hybrid`, pass the traffic gate, but each of
`hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` selects fallback in
0/90 cells. Local calibration evidence coverage is complete at 24/24 executed
cases, with 15 passing and nine adaptive-fallback failures. Sensitivity is
`NOT_RUN`, and `network_time=not_measured`.

The raw logical manifest is
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
(file SHA-256
`d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`);
the processed logical manifest is
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
(file SHA-256
`a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`).
Unsealed primary-v2/v3 runs remain excluded.

## 1. Semantic model

Let:

- \(g\) be a committed semantic generation;
- \(S_g\) be the immutable complete support snapshot;
- \(D_g\) be the immutable committed ownership directory;
- \(P_g(b)\) be the exact dense payload of logical block \(b\), when present;
- \(O(g, e, o)\) be the complete block orbit for gate epoch \(e\) and canonical
  orbit ID \(o\);
- \(T(g, e, o, a)\) be transaction attempt \(a\) for that orbit.

The logical state represented by generation \(g\) is:

\[
  \lvert\psi_g\rangle =
  \bigoplus_{b \in S_g} P_g(b),
\]

where every block excluded by the complete snapshot is the exact all-zero
block. Directory availability or payload residency does not define \(S_g\).

The exact-zero predicate is component-wise IEEE comparison with zero:

```text
real == 0 && imag == 0
```

Both signs of zero are zero. Representable subnormal values are nonzero.
`NaN` and `Inf` cannot be certified zero. Gates must pass the existing finite
unitary validation.

## 2. State machine

### 2.1 Committed view

The following is the target architecture state. The implemented CPU
virtual-rank `Present`/ownership state has no `tier` or nonresident field;
those fields and their data path remain `OPEN`.

For a block key in a committed generation, exactly one of the following holds:

```text
AbsentExactZero

Present {
  owner_rank
  owner_epoch
  writer_fencing_token
  tier
  payload_handle
  payload_version
}
```

`Unknown` is an observation failure, not a committed semantic state:

```text
Unknown =
  directory timeout
  | missing/incomplete shard
  | stale routing epoch
  | missing resident payload for a Present block
  | checksum/version mismatch
```

Every `Unknown` observation fails closed.

### 2.2 Transaction overlay

An in-flight transaction is an overlay on an intact committed generation:

```text
InFlight {
  transaction_id
  source_owner
  destination_owner
  input_generation
  expected_owner_epoch
  candidate_output_generation
  phase
}
```

Before atomic commit, \(S_g\), \(D_g\), and every source owner remain
authoritative. Candidate payloads, routes, migration targets, and replicas are
non-authoritative. After commit, \(S_{g+1}\) and \(D_{g+1}\) become
authoritative together and stale writers are fenced.

The implementation must never expose a half-published mixture of generations.

## 3. Core invariants

### I1. Certified absence

For every \(b \notin S_g\):

- every amplitude of \(P_g(b)\) is exactly zero by a complete semantic proof;
- \(D_g\) contains no authoritative entry for \(b\);
- no generation-\(g\) authoritative payload, replica, cache entry, storage
  object, or routable message exists for \(b\).

A stale object from an older generation may physically await retirement, but
it remains keyed to that older generation, is fenced, and cannot satisfy a
generation-\(g\) lookup. It must be counted as retirement overhead.

Test oracle:

```text
false_zero_violations == 0
absent_payload_objects == 0
absent_directory_entries == 0
absent_generation_messages == 0
```

### I2. Exactly one authoritative owner

For every \(b \in S_g\), \(D_g\) contains exactly one authoritative owner:

\[
  \sum_r \operatorname{authoritative}(g,b,r) = 1.
\]

Read replicas and route buffers explicitly carry `authoritative=false`, the
source owner epoch, and the source payload version. They cannot execute writes
or publish output.

Test oracle:

```text
authoritative_owner_conflicts == 0
present_without_owner == 0
unfenced_stale_writes == 0
```

### I3. Complete-orbit closure

For a \(k\)-target mixing gate, let \(k_e\) be the number of targets outside
the payload block. The executor operates on a complete logical-block orbit of
\(2^{k_e}\) members and, within those tiles, on amplitude orbits of \(2^k\)
target states. An internal target therefore contributes amplitude states but
does not fabricate a second logical block. The orbit is skipped if and only if
the complete input support snapshot excludes every block member.

If any member is present:

- every present member is loaded at its validated payload version;
- every absent member is supplied as exact zero from \(S_g\), never from a
  failed lookup;
- the full dense tile is evaluated;
- every candidate output member is classified.

No per-member heuristic may skip part of an active orbit.

Test oracle:

```text
planned_block_members == 2^external_target_count
amplitude_target_states == 2^target_count
executed_nonempty_orbits + skipped_all_zero_orbits == eligible_orbits
partial_orbit_executions == 0
```

### I4. Exactly-once orbit execution

For every nonempty logical orbit in a committed gate epoch, exactly one
transaction result is accepted:

\[
  \operatorname{committedExecutions}(g,e,o) = 1.
\]

The canonical execution owner and transaction ID are deterministic. The
receiver maintains an idempotency record:

- the first valid request transitions `Prepared -> Executed`;
- a duplicate request returns the stored result without re-executing;
- a stale or conflicting request is rejected;
- an aborted pre-execution attempt may retry;
- an executed candidate may publish once or be discarded on epoch abort, but
  cannot be applied to the source generation twice.

The trace distinguishes attempted delivery, kernel invocation, prepared
result, and committed execution.

Test oracle:

```text
double_execution_violations == 0
duplicate_kernel_invocations == 0
missing_committed_orbits == 0
```

### I5. Generation and version validation

Every route, migration, execution, acknowledgement, and commit message binds:

```text
state_uuid
input_semantic_generation
candidate_output_generation
gate_epoch
canonical_orbit_id
transaction_id
source_owner_epoch
writer_fencing_token
payload_version
routing_epoch
```

A mismatch cannot mutate state. Generations, owner epochs, payload versions,
and fencing tokens are monotonic and checked for overflow. Tokens prevent ABA
even when a block later returns to a previous rank.

Test oracle:

```text
accepted_stale_messages == 0
accepted_wrong_version_messages == 0
lost_updates == 0
aba_owner_events == 0
```

### I6. Witness-before-publication

Output support is derived from actual candidate payload. A proposed exact-zero
output is independently scanned by the payload witness before the candidate
directory is prepared.

The classifier and witness must not share a fault-injection control path. If
the classifier falsely proposes zero:

- the witness increments `false_zero_vetoes`;
- the block remains present;
- the generation may otherwise commit if all invariants hold.

No threshold, norm, estimator, controller, or communication policy can
authorize deletion.

Test oracle:

```text
unwitnessed_zero_publications == 0
false_zero_vetoes == injected_false_zero_proposals
false_zero_violations == 0
```

### I7. Atomic support/payload/ownership publication

The linearization point is one epoch commit that installs:

- every witnessed output payload;
- \(S_{g+1}\);
- \(D_{g+1}\);
- owner epochs and payload versions;
- the committed exactly-once orbit ledger.

Before the linearization point, readers see the complete generation \(g\).
After it, readers see the complete generation \(g+1\). Validation failure,
capacity failure, missing acknowledgement, or injected prepare fault preserves
generation \(g\).

Test oracle:

```text
partial_epoch_publications == 0
support_directory_digest_mismatches == 0
lost_updates == 0
```

### I8. Migration authority and fencing

Migration follows:

```text
prepare target
  -> transfer candidate
  -> validate key/version/checksum
  -> prepare owner CAS
  -> publish next directory generation
  -> fence source
  -> retire source after old readers drain
```

Before commit, the source is authoritative. After commit, the destination is
authoritative and the source rejects writes. A migration target, forwarding
record, or read replica never creates a second writer.

Failed preparation or transfer leaves the source intact. Retry uses the same
idempotent token or a new attempt explicitly linked to the aborted token.

### I9. Resident versus absent

For a present block, payload residency can be:

```text
Resident(owner_rank, tier, payload_handle, payload_version)
Nonresident(owner_rank, tier, storage_handle, payload_version)
InTransfer(...)
```

All are `Present`. A nonresident or unavailable payload causes staging,
retry, fallback, or a fail-closed error. It never becomes
`AbsentExactZero`.

This is an architecture invariant and future proof obligation. The current
CPU virtual-rank implementation has no tier/nonresident field in its
`Present`/ownership state and no corresponding payload data path. Lower-tier
staging, storage handles, and residency transitions remain `OPEN`.

### I10. Exact dense fallback

Dense fallback is one-way for v1:

1. freeze a complete committed sparse generation;
2. allocate every dense destination and conversion workspace;
3. materialize every present block in canonical logical order;
4. fill only snapshot-certified absent ranges with zero;
5. validate layout, norm/digest, generation, and capacity;
6. atomically switch the backend;
7. retain dense execution for the remaining circuit.

Failure before the switch preserves the sparse generation. Conversion time,
bytes, synchronization, validation, and simultaneous sparse+dense peak memory
are charged.

### I11. Reference equivalence

For every no-fault and successfully retried fault-injection run:

- the virtual-rank final state equals the single-rank exact execution under
  the declared FP precision and comparison tolerance;
- support membership agrees with exact component-wise zero classification of
  the virtual-rank payload;
- all semantic violation counters are zero.

Reference tolerance is used only for comparing floating-point values:

```text
FP64: relative L2 and max-absolute tolerance declared per test
FP32: wider declared comparison tolerance
support: no tolerance
```

Every tolerance is fixed in test source or an experiment manifest before the
result is observed.

## 4. Controller safety invariants

The controller is cost-only.

### C1. Semantic noninterference

Changing an implemented policy replay may alter rank placement, canonical
routing, authoritative migration, conservative replication charges, or the
dense fallback point. It cannot alter:

- gate order except through an existing legality proof;
- support classification;
- payload arithmetic for a selected backend;
- transaction validation;
- witness behavior.

All policies replay the same semantic gate/support trace when comparing
communication topology.

### C2. Bounded lookahead

The online controller may read:

- current committed support and ownership history;
- current topology/capacity;
- training-only calibration artifacts.
- within a fixed horizon, support-independent future gate class, semantic
  digest, target geometry, and `external_target_mask`.

Structural prediction may be seeded from the current committed support. It
cannot read future input or output support, future active-orbit lists, future
realized amplitudes, held-out oracle actions, or evaluation outcomes. Sparse
and dense candidates cover the identical
`min(configured_horizon, remaining_epochs)` suffix, and the evidence records
both epoch counts.

### C3. Complete cost charging

Each implemented policy candidate and sparse/dense suffix records at least:

- routed state bytes;
- message count;
- migration bytes;
- load imbalance;
- metadata time/bytes;
- local kernel time;
- controller time;
- sparse-to-dense conversion cost and simultaneous peak.

Policy P2 is the conservative `replicate_complete_active_support`
canonical-executor traffic upper bound, not an independently executing
zero-synchronization replica. Explicit keep, route-without-migration,
co-location, and short-lived read-replica online candidates remain `OPEN`.

Missing inputs invalidate the candidate or preserve the current sparse
generation according to a manifested rule; they do not silently become zero
cost. Policy-replay/controller time is modeled or measured local CPU time, and
local CUDA kernel/conversion calibration is reported separately. The CUDA
local calibration path and CPU virtual-ownership path are not one integrated
data plane. Neither reports physical network timing.

## 5. Fault-injection matrix

| Injected fault | Required outcome |
|---|---|
| delayed route or acknowledgement | wait within bound, then abort/retry; no partial commit |
| duplicate route/request/completion | idempotent stored result; no second kernel invocation |
| reordered prepare/execute/commit messages | version and phase checks reject illegal order |
| dropped route or acknowledgement | timeout; source generation remains complete |
| stale semantic generation | reject without state mutation |
| stale owner epoch or fencing token | reject; current owner remains authoritative |
| wrong payload version/checksum/block ID | reject and abort candidate |
| target allocation failure | source remains authoritative; no directory change |
| failure during migration | abort or retry; no split-brain owner |
| duplicate orbit execution request | one execution result and one commit |
| classifier false-zero proposal | independent witness veto; output remains present |
| incomplete directory shard | `Unknown`, never absence; abort epoch |
| support/directory digest mismatch | no epoch publication |
| partial epoch prepare | discard candidates; retain complete generation \(g\) |
| dense destination allocation/import failure | preserve sparse backend and disable or retry fallback per manifest |

Fault schedules must be deterministic from a seed and included in the trace.
Every fault template runs at each of `2/4/8` virtual ranks. This is
protocol-template coverage, not a claim that every workload/seed campaign cell
runs every fault.

## 6. Required test layers

### Unit tests

- typed gate classification and semantic digest stability;
- epoch fusion legality and deterministic boundaries;
- block state transition legality;
- transaction/message ID stability;
- owner selection and fencing;
- cost component arithmetic and overflow handling;
- trace serialization round-trip.

`BuildGateEpochPlan` has deterministic unit coverage, but it is not integrated
into the CLI, backend execution path, or sealed campaign. The primary campaign
uses one gate per epoch; unit-tested fusion is not campaign evidence.

### Differential tests

- basis states and seeded random sparse states;
- H, RZ, CZ, CNOT, SWAP, arbitrary one-target U, arbitrary two-target U;
- diagonal to monomial to mixing transitions;
- exact cancellation creating a zero block;
- sparse-to-dense transition;
- per-gate or checkpoint comparison with CPU dense/cuStateVec.

### Virtual-rank tests

- `2/4/8` ranks under every required policy;
- cross-owner and all-local orbits;
- owner migration and retry;
- every injected fault in the table;
- exactly-once and owner-conflict counters;
- final state and support comparison with single rank.

### Campaign validation

- manifest includes all preregistered cells and seeds;
- raw files are immutable/hash-bound before summarization;
- no missing or duplicate cells;
- positive and negative workload families are reported;
- modeled virtual traffic is labeled separately from measured CUDA
  time/memory;
- go/no-go criteria are evaluated mechanically.

The sealed `evidence-primary-v4` matrix is complete and mechanically evaluates
to `NO-GO`, not `INCOMPLETE`. Correctness passes, and the two required
sustained-sparse traffic families pass. The fallback gate fails because all
four required adverse/transition families convert in 0/90 cells, and the local
cost gate fails because nine of 24 fully executed calibration cases fail.
Sensitivity remains the optional `NOT_RUN` qualifier.

This campaign does not supply per-block lifetime/reuse distributions or
rank-tier traces; those trace fields remain `OPEN`. It also keeps measured
local CUDA calibration separate from CPU virtual-rank ownership replay and
records `network_time=not_measured`.

## 7. Proof obligations for future physical ranks

The virtual emulator establishes protocol semantics but not network failure or
performance behavior. An MPI/CUDA-aware implementation must additionally
justify:

- the mapping from emulator message order to the transport memory model;
- progress and timeout assumptions;
- communicator-wide atomic epoch publication;
- device/host buffer lifetime across asynchronous operations;
- CUDA stream/event and MPI completion ordering;
- rank failure scope and fail-stop assumptions;
- actual topology, network bytes, tail latency, and temporary memory.

No virtual-rank proof or Jetson result discharges these physical-system
obligations. Because the sealed primary decision is `NO-GO`, physical MPI and
the Perlmutter phase are `BLOCKED`; they are not authorized by this evidence.
