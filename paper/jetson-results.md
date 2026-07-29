# OrbitScale Jetson results

Status: **SEALED `PASS` — controller-v3 successor satisfies the Jetson gate
within local and deterministic virtual-rank scope**

This file is the canonical human-readable disposition of the Jetson mechanism
and deterministic virtual-rank evidence. The clean
`orbitscale-jetson-v2/20260728-evidence-primary-v2` successor sealed a complete
matrix and returned `PASS`: the two-family emulated traffic gate, adverse
fallback gate, sustained-sparse false-positive gate, correctness gate, and
separated local-cost gate all pass. The immutable
`orbitscale-jetson-v1/20260727-evidence-primary-v4` predecessor remains a
historical `NO-GO`. Neither artifact is a physical distributed-performance
result.

## 1. Baseline

Audit date: 2026-07-27

```text
host: thor
architecture: aarch64
kernel: Linux 6.8.12-tegra
CUDA compiler: CUDA 13.0
configured GPU architecture: sm_110
C++ compiler: GCC 13.3.0
CMake: 3.28.3
Ninja: 1.11.1
source commit: c4e613ed3ce40ba78ff86fbdef8505f57a0debc1
pre-existing dirty files:
  docs/orbitscale-architecture.md
  plan.md
```

Validation:

```text
cmake --build --preset jetson-thor --parallel
  PASS

ctest --preset jetson-thor
  55/55 PASS
  0 failures
  69.78 seconds

make -C paper check
  PASS
  12 body pages
  16 total pages including references
```

This is an OrbitSparse substrate baseline. It includes local CPU/CUDA/
cuStateVec exactness, approximation-track tests, evidence tooling, and the
existing manuscript build. It contains no virtual-rank directory, routing,
migration, or Certified Orbit Ownership test.

## 2. Existing reusable local evidence

Existing artifacts may motivate and calibrate the new campaign:

- exact complete-orbit CPU/CUDA differential tests;
- exact-zero payload witness and injected false-zero veto;
- packed active IDs and sparse inverse;
- signed-unit deferred monomial/affine/phase metadata;
- local generation-safe publication;
- local sparse-to-cuStateVec crossover and failure behavior;
- Jetson environment/telemetry/evidence scripts.

They cannot be relabeled as:

- virtual-rank correctness;
- routed or replicated state bytes;
- dense static exchange;
- migration or owner conflict;
- network time or distributed speedup.

## 2.1 Phase-1 implementation checkpoint

On 2026-07-27 the strict Jetson build and full test suite passed after adding
the shared semantic classifier, bounded epoch IR, CUDA classifier integration,
and arbitrary one-/two-target unitary differential coverage:

```text
configure:
  cmake --preset jetson-thor \
    -DCUSTATEVEC_ROOT=/home/thor/.local/opt/cuquantum/26.06.0.17-cuda13-sbsa
build:
  cmake --build --preset jetson-thor --parallel
  PASS
CTest:
  57/57 PASS
  0 failures
  69.83 seconds
```

The new tests also exercise diagonal-to-monomial-to-mixing transitions and
cross-block exact cancellation with component-wise zero support deletion.
These are development checks rather than timed campaign rows: no local
performance, virtual-rank traffic, or distributed claim is derived from this
checkpoint.

## 2.2 Phase-2 implementation checkpoint

The configured Jetson build now includes a payload-agnostic ownership protocol,
an exact complete-orbit executor, and a `2/4/8` virtual-rank backend. Focused
development validation passes for FP32/FP64, arbitrary one-/two-target
unitaries, exact cancellation, owner migration/retry, and every declared
backend fault kind.

```text
focused CTest: 6/6 PASS
virtual ranks: 2, 4, 8
virtual-backend fault kinds: 21/21 non-none kinds
payload-agnostic protocol fault kinds: 8/8 at every rank count
false-zero violations: 0
duplicate kernel invocations: 0
double-execution violations: 0
accepted stale/wrong-version messages: 0
lost updates: 0
authoritative owner conflicts: 0
partial epoch publications: 0
```

These values originated as deterministic development tests. The independently
sealed correctness profile below supports the same semantic scope, but does
not qualify a primary byte ratio or a physical-network claim.

## 3. Sealed correctness evidence

### 3.1 Correctness-small artifact

The `20260727-correctness-small-v2` profile is sealed by both raw and processed
logical manifests:

```text
raw logical digest:
  sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71
processed logical digest:
  sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e
semantic tasks: 2160
topology/horizon replay cells: 4320
six-policy epoch rows: 4,136,832
correctness/fault gate: PASS
exactness failures: 0
support mismatches: 0
semantic/audited invariant counters: all zero
```

The fault gate covers eight Certified Orbit Ownership templates and 21 virtual
backend templates at each of 2, 4, and 8 virtual ranks. This is template
coverage, not an assertion that every workload-by-seed cell ran under every
fault. Fault-template traffic is excluded from no-fault policy comparisons.

The scope is software correctness in a deterministic virtual-rank emulator.
Its traffic counters describe emulated semantic traffic. They are not physical
transport measurements and support no statement about network time, MPI
scaling, multi-node throughput, or distributed speedup.

### 3.2 Qualification result

```text
profile verdict: INCOMPLETE
calibration cases passed: 120/144
separated local-overhead evidence: incomplete
fallback gate: false
sensitivity profile: NOT_RUN
```

The correctness profile names `affine-reversible` and
`monomial-local-mixing-hybrid` as passing sustained-sparse families. Those
observations are not promoted to a formal traffic result because only a
complete `evidence-primary` profile is decision-eligible, calibration is
incomplete, and the fallback gate is false. In particular, zero ratios in the
correctness report are not headline communication results.

The failed correctness-profile fallback audit is:

| Workload | Audited cells | Passing cells | Gate |
|---|---:|---:|:---:|
| `hadamard-prefix` | 480 | 60 | FAIL |
| `qaoa-ring` | 480 | 60 | FAIL |
| `qft-seeded` | 480 | 20 | FAIL |
| `random` | 480 | 90 | FAIL |

These negative counts explain the historical profile's `INCOMPLETE` verdict.
They did not decide v4; the complete formal result is reported below.

The static sparse mapping is
`stable_fnv1a64_logical_block_mapping`. The full-replica comparator uses
`replicate_complete_active_support`: a conservative canonical-executor
semantic-traffic upper bound, not an independently executing
zero-synchronization replica.

Controller v2, used by the historical v4 campaign, implements bounded
gate-geometry lookahead from committed state, canonical owner selection with
authoritative migration, and a symmetric sparse/dense suffix comparison.
Controller v3 adds a current-representation footprint invariant above the
manifest-bound one-half density guard: it densifies with typed reason
`sparse_representation_not_smaller` when certified sparse payload plus required
block/orbit metadata is no smaller than the dense payload, and otherwise
retains the symmetric suffix comparison. It does not read workload/role labels,
held-out outcomes, measured evaluation time, future realized support, or future
amplitudes.

The controller-v3 version bump does not implement explicit keep,
route-without-migration, co-location, or short-lived read-replica actions.
Those candidates remain `OPEN`.

### 3.3 Smoke artifact

The sealed `20260727-smoke-v2` profile provides only pipeline validation:

```text
raw logical digest:
  sha256:50195f3851cc04226f72c45f7ecce6325bc38c15d728b5bfb5768ff7b0a63233
processed logical digest:
  sha256:dcd8fac888eaad6bde1a0e3c20b53f95459f243dccdac71ffb498ac35f37c31f
semantic tasks: 2
topology/horizon replay cells: 2
six-policy epoch rows: 96
correctness/fault gate: PASS
profile verdict: INCOMPLETE
fallback gate: false
sensitivity profile: NOT_RUN
```

The smoke artifact cannot promote any paper claim.

## 4. Historical v4 formal primary disposition

The historical `orbitscale-jetson-v1` attempts named `evidence-primary-v2` and
`evidence-primary-v3` were stopped before either campaign sealed a manifest.
All partial rows are inadmissible and excluded from summaries, figures, ratios,
and decisions. They must not be combined with v4.

<!-- BEGIN EVIDENCE-PRIMARY-V4 JETSON RESULT PLACEHOLDER -->

```text
campaign: evidence-primary-v4
status: SEALED
raw logical digest:
  sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572
raw manifest file SHA-256:
  d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84
processed logical digest:
  sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808
processed manifest file SHA-256:
  a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7
generated report SHA-256:
  8aaebd78fc38b87fdd51ce973bdd69cb52df2c248d33947c237c2e777021026d
eligible semantic tasks: 135/135
eligible replay cells: 810/810
eligible policy rows: 3,625,236/3,625,236
completeness reasons: none
correctness/fault gate: PASS
exactness/support/audited semantic failures: 0
calibration evidence: COMPLETE, 24/24 cases executed
calibration cases passed: 15/24
sustained-sparse traffic gate: PASS, exactly 2/2 required families
adverse fallback gate: FAIL, 0/90 passing per required family
separated local-cost gate: FAIL, 9 explicit adaptive-fallback failures
sensitivity: NOT_RUN
network_time: not_measured
formal Jetson decision: NO-GO
```

The traffic-gate families are `affine-reversible` and
`monomial-local-mixing-hybrid`. The complete fallback audit reports:

| Workload | Audited cells | Passing cells | Expected conversion | Observed conversion | Gate |
|---|---:|---:|---:|---:|:---:|
| `hadamard-prefix` | 90 | 0 | 1 per cell | 0 per cell | FAIL |
| `qaoa-ring` | 90 | 0 | 1 per cell | 0 per cell | FAIL |
| `qft-seeded` | 90 | 0 | 1 per cell | 0 per cell | FAIL |
| `random` | 90 | 0 | 1 per cell | 0 per cell | FAIL |

All nine failed calibration cases are required adaptive-fallback cases; their
explicit failure is a failed gate, not missing evidence. The campaign has no
completeness reason.

Canonical artifacts:

- [raw manifest](../data/raw/jetson/orbitscale-v1/20260727-evidence-primary-v4/manifest.json);
- [processed manifest](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/manifest.json);
- [processed summary](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/summary.json);
- [tables](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/tables.csv);
- [traffic figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/traffic-ratios.svg);
- [cost figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/cost-breakdown.svg);
- [generated report](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md).

<!-- END EVIDENCE-PRIMARY-V4 JETSON RESULT PLACEHOLDER -->

The v4 `NO-GO` remains immutable and is mechanically excluded from every
successor aggregate and verdict.

## 5. Controller-v3 successor disposition

The clean successor campaign is
`orbitscale-jetson-v2/20260728-evidence-primary-v2`. The earlier
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile` attempt
failed closed before evidence promotion because its power profile was not
explicit. It is retained only as an audit note and contributes no row, ratio,
figure, or decision.

```text
experiment: orbitscale-jetson-v2
campaign: 20260728-evidence-primary-v2
schema: 2
controller: orbitscale-certified-owner-controller-v3
status: SEALED
raw logical digest:
  sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d
raw manifest file SHA-256:
  25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b
raw inventory logical digest:
  sha256:3fab6d5466e13ef1e35e49a83d7d0a4837dff716181e067428aaf01f126383c2
raw inventory file SHA-256:
  f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d
processed logical digest:
  sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d
processed manifest file SHA-256:
  d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a
generated report SHA-256:
  cb96ab6485a94f7345abb17c05647587f6be0f235f12982c88c05ef9ffb5b058
eligible semantic tasks: 135/135
eligible replay cells: 810/810
eligible policy rows: 3,624,264/3,624,264
completeness reasons: none
correctness/fault gate: PASS
exactness/support/audited semantic failures: 0
calibration evidence: COMPLETE, explicit MAXN
calibration cases passed: 24/24
sustained-sparse traffic gate: PASS, exactly 2/2 required families
adverse fallback gate: PASS, 90/90 per required family
sustained-sparse false-positive gate: PASS, 90/90 per audited family
separated local-cost gate: PASS
sensitivity: NOT_RUN
network_time: not_measured
formal Jetson decision: PASS
```

The traffic-gate families are `affine-reversible` and
`monomial-local-mixing-hybrid`. The complete adverse fallback audit reports:

| Workload | Audited cells | Passing cells | Conversions per cell | Conversion epochs | Gate |
|---|---:|---:|---:|---|:---:|
| `hadamard-prefix` | 90 | 90 | 1 | 18 | PASS |
| `qaoa-ring` | 90 | 90 | 1 | 18 | PASS |
| `qft-seeded` | 90 | 90 | 1 | 176 or 178 | PASS |
| `random` | 90 | 90 | 1 | 85, 123, 180, 231, or 341 | PASS |

The separate false-positive audit reports:

| Workload | Audited cells | Zero-conversion cells | Gate |
|---|---:|---:|:---:|
| `affine-reversible` | 90 | 90 | PASS |
| `monomial-local-mixing-hybrid` | 90 | 90 | PASS |
| `phase-heavy` | 90 | 90 | PASS |

The manifest binds the sealed v4 artifact as an excluded predecessor with
`included_in_v2_aggregates=false`. Its raw logical digest
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`
and processed logical digest
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`
remain unchanged.

Canonical successor artifacts:

- [raw manifest](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/manifest.json);
- [raw inventory](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/raw-inventory.json);
- [processed manifest](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/manifest.json);
- [processed summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json);
- [tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv);
- [traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg);
- [cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg);
- [generated report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).

The optional sensitivity campaign is `NOT_RUN`; it is not silently inferred
from the correctness, smoke, invalid, or primary profiles.

## 6. Result interpretation contract

| ID | Deliverable | Source |
|---|---|---|
| J-F1 | support lifetime/churn distributions | `OPEN/NOT EVALUATED`: neither v4 nor successor v2 has a sufficient per-block lifetime/reuse/rank-tier lifecycle trace |
| J-F2 | aggregate nonempty and cross-owner orbit quantities | sealed successor rows and processed tables; not a per-block lifecycle distribution |
| J-F3 | policy semantic-traffic ratios | sealed successor summary/tables; P2 is a conservative charge, not an executing replica |
| J-F4 | separately scoped local kernel/directory/controller/conversion evidence | sealed successor cost figure; explicit-MAXN calibration gate passes 24/24 |
| J-F5 | fallback point on sparse-to-dense/adverse families | sealed controller-v3 audit; 90/90 passing cells in each required adverse family and zero false positives in all three audited sustained-sparse families |
| J-T1 | exactness and fault-template coverage | sealed correctness plus complete successor; correctness/fault gate `PASS` |
| J-T2 | preregistered cell coverage and missing-cell audit | schema-v2 successor manifest validator |
| J-T3 | formal Jetson decision | mechanical controller-v3 successor gate script |

Modeled virtual-CPU time remains distinct from CUDA time. The combined
ownership/directory/protocol residual is not isolated directory time.
`accounted_*_allocation_bytes` are requested/accounted allocation sums, not
measured RSS or HWM. Every promoted output must be linked from
`claims-to-evidence.md`.

The CPU virtual-rank ownership backend and local CUDA calibration are separate
evidence paths; neither v4 nor the successor executes Certified Orbit Ownership
over the packed CUDA data plane. The bounded epoch builder is also not
integrated into the runtime or campaign, which records one gate per epoch.
Tiering, nonresident lower-tier staging, and the extra
keep/route-without-migration/co-location/read-replica actions remain
unimplemented. P2 is only
`replicate_complete_active_support`, a conservative semantic-traffic upper
bound, not an independently executing full-replica implementation.

## 7. Current decision

```text
correctness-small: INCOMPLETE
orbitscale-jetson-v1/evidence-primary-v4: NO-GO (immutable predecessor)
orbitscale-jetson-v2/evidence-primary-v1-invalid-unsealed-missing-power-profile:
  INVALID / UNSEALED / NOT EVIDENCE
orbitscale-jetson-v2/evidence-primary-v2: PASS
sensitivity: NOT_RUN
formal successor Jetson decision: PASS
network_time: not_measured
Perlmutter entry: ELIGIBLE; physical phase NOT ENTERED
```

The successor `PASS` promotes only the scoped Jetson result: local exact
execution, deterministic virtual-rank correctness, bounded semantic-traffic
accounting, controller-v3 lifecycle behavior, and separately measured local
mechanism evidence. The historical v4 `NO-GO` remains part of the record.
Perlmutter eligibility is not a Perlmutter result: the physical phase has not
been entered, and there is no MPI transport, physical owner data plane,
distributed dense handoff, network timing, multi-node scaling, or distributed
speedup evidence. Fused-epoch runtime, lifecycle distributions, tiering,
integrated GPU ownership, the broader controller action set, and an
independently executing P2 replica remain `OPEN`.
