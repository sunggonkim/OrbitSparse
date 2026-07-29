# OrbitScale argument map

Status: **sealed controller-v3 successor: `PASS` for the Jetson entry gate**.
The controller-v2 `evidence-primary-v4` decision remains an immutable
historical `NO-GO`; stopped and unsealed attempts remain excluded. The clean
successor is `orbitscale-jetson-v2/20260728-evidence-primary-v2`.
`network_time=not_measured`, and no physical distributed-performance
proposition is promoted.

## Central question

Does evolving gate-level exact support have enough temporal and topology
locality that a distributed simulator can own and route only live gate-orbit
blocks instead of replicating sparse state or exchanging static dense ranges?

## Argument chain

| Step | Proposition | Required evidence | Current state |
|---|---|---|---|
| A0 | Exact absence can be certified independently of lookup/residency | complete-orbit execution, exact output classifier, independent payload witness | implemented; development and sealed correctness checks pass |
| A1 | Gate algebra exposes stronger structure than generic sparse matrices | typed diagonal/monomial/mixing classifier; legal epoch IR; symbolic-path traces | classifier and standalone epoch planner are `DEV-PASS`; runtime fusion and symbolic-path trace evidence remain `OPEN` |
| A2 | Mixing safety requires complete active-orbit closure | arbitrary-U differential tests, cancellation tests, per-orbit counters | implemented; sealed `correctness-small` exactness passes |
| A3 | A present block can have one versioned owner without making absence a cache result | directory state machine and invariant tests | implemented in the deterministic virtual-rank emulator; no physical directory claim |
| A4 | Complete orbit transactions tolerate duplicate/stale/reordered delivery without double apply or lost update | `2/4/8` virtual ranks and fault-template suites | implementation and deterministic fault-template tests pass; not physical transport evidence |
| A5 | Active support has measurable lifetime/churn/topology locality | sealed per-block/orbit traces over fixed families/seeds | `OPEN/NOT EVALUATED`: the successor has aggregate churn/orbit rows but no sufficient per-block lifetime, reuse, or rank-tier lifecycle trace |
| A6 | Active-only routing beats full replica and dense static exchange in a non-cherry-picked region | six-policy replay; two-family 50% gate | successor emulated traffic gate `PASS` for exactly `affine-reversible` and `monomial-local-mixing-hybrid`; P2 remains a conservative charge, not an executing replica |
| A7 | A bounded online controller captures the opportunity without future-support leakage | fixed horizons/costs, canonical-owner migration, and dense fallback | controller-v3 is audited and `PASS` in the local/virtual scope; keep/route-without-migration/co-location/read-replica actions remain `OPEN` |
| A8 | Negative dense regimes are handled safely | QFT/Hadamard/random/QAOA fallback traces and exact state comparison | `PASS`: `hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` each select exactly one conversion in 90/90 cells; three sustained-sparse families have 0/90 false-positive conversions |
| A9 | The mechanism transfers to physical GPU ranks | Perlmutter capability, CUDA-aware MPI, physical correctness and cost isolation | `ENTRY-ELIGIBLE / OPEN`: the successor Jetson gate passed, but the physical phase was not entered |

## Implemented mechanisms and conditional contributions

### Gate-Semantic Block Sparsity

Mechanism:

- exact semantic gate classification;
- a standalone, dependency-preserving epoch builder;
- symbolic phase/affine/permutation transformations where proven;
- dense tiles inside active blocks, sparse membership between blocks;
- complete mixing-orbit materialization;
- witness-before-publication.

The epoch builder is unit-tested but not consumed by the runtime, CLI, or
primary campaign. The successor records one gate per epoch; fused
diagonal/monomial runtime execution and its performance claim remain `OPEN`.

Reviewer challenge:

> Is this just another sparse matrix format or one more CUDA kernel?

Answer required:

- the method is defined by finite gate algebra and complete-orbit semantics,
  not CSR/COO/N:M structure;
- the compiler and local packed payload use compatible logical block identity,
  while the directory/transaction execute in a separate CPU emulator; binding
  ownership directly to the packed GPU data plane remains `OPEN`;
- ablations isolate symbolic epochs, complete-orbit closure, metadata, and
  dense fallback.

### Certified Orbit Ownership

Mechanism:

- immutable complete support snapshot;
- global/versioned CPU virtual directory; physical sharding remains `OPEN`;
- one fenced writer per present block;
- deterministic canonical orbit executor;
- idempotent route/execute/commit protocol;
- exact output witness and atomic next-generation publication.

This implementation is a deterministic `2/4/8` virtual-rank emulator. It
provides software-correctness and emulated semantic-traffic evidence only; it
does not implement or measure a physical network transport.

Reviewer challenge:

> Is this merely a distributed hash table or migratable-object runtime?

Answer required:

- generic versioning/migration techniques are acknowledged as prior systems
  mechanisms;
- the quantum-specific obligation is complete gate-orbit closure plus exact
  support publication;
- value must be demonstrated against static sparse owner and route-only
  baselines, not asserted from mechanism novelty.

### Adaptive lifecycle controller

Mechanism:

- bounded circuit lookahead;
- committed support and gate-derived topology geometry;
- complete component cost;
- canonical-owner selection with authoritative migration;
- symmetric sparse-suffix versus dense-suffix fallback prediction.

Explicit keep, route-without-migration, co-location, and short-lived
read-replica action comparisons are not implemented in controller-v3 and
remain future work.

Reviewer challenge:

> Is the benefit an oracle artifact or a favorable partition?

Answer required:

- policies replay one identical semantic trace;
- the online policy cannot inspect future realized support;
- the sealed static and topology-blind baselines are reported;
- full-trace oracle is labeled evaluation-only;
- all adverse families and seeds remain in the result.

The `full_replica_sparse` comparator conservatively charges complete active
support replication from one canonical executor. It is a semantic-traffic
upper bound, not an independently executing zero-synchronization replica.

## Kill conditions and recovery

The immutable v4 predecessor passed correctness and the two-family traffic
criterion, but triggered two preregistered kill conditions: every adverse
family selected zero of one required conversions, and nine adaptive-fallback
calibrations failed. Root-cause analysis found that controller-v2 charged
dense conversion but omitted the current sparse-representation footprint.

Controller-v3 restores the symmetric comparison and adds the missing invariant
before it: if certified sparse payload plus required metadata is no smaller
than dense, exact one-way densification is mandatory. The held-out successor
passes the recovered gates without changing v4:

- each of four adverse families selects exactly one conversion in 90/90 cells;
- each of three sustained-sparse families selects zero false-positive
  conversions in 90/90 cells;
- all 24/24 explicit-MAXN local calibration cases pass.

The remaining physical-distribution conditions are promotion gates, not
observed successor failures.

## Evidence lineage

The sealed `correctness-small` artifact covers 2,160 semantic tasks, 4,320
topology/horizon replay cells, and 4,136,832 six-policy rows. Exactness
failures, support mismatches, and all audited semantic-violation counters are
zero. Its raw manifest digest is
`sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71`;
its processed manifest digest is
`sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e`.
The profile verdict is nevertheless `INCOMPLETE`, and its fallback gate is
false. Calibration is also incomplete at 120/144 passing cases. A correctness
profile cannot substitute for the formal primary matrix.

<!-- BEGIN EVIDENCE-PRIMARY-V4 RESULT PLACEHOLDER -->
Historical controller-v2 status: **SEALED — `NO-GO`**.

- Coverage: 135/135 semantic tasks, 810/810 replay cells, and
  3,625,236/3,625,236 policy rows; completeness reasons: none.
- Correctness/fault gate: `PASS`, with zero exactness, support, or audited
  semantic failures.
- Traffic gate: `PASS` for exactly `affine-reversible` and
  `monomial-local-mixing-hybrid`, the required two sustained-sparse families.
- Fallback gate: `FAIL`; all four required adverse families are completely
  audited but each has 0/90 passing cells because the expected conversion count
  is one and the observed count is zero.
- Local calibration evidence coverage: complete at 24/24 cases, with 15
  passing and nine explicit adaptive-fallback failures; separated local-cost
  gate: `FAIL`.
- Raw logical digest:
  `sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`;
  raw manifest file SHA-256:
  `d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84`.
- Processed logical digest:
  `sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`;
  processed manifest file SHA-256:
  `a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7`;
  generated report SHA-256:
  `8aaebd78fc38b87fdd51ce973bdd69cb52df2c248d33947c237c2e777021026d`.

Canonical outputs: [summary](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/summary.json),
[tables](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/tables.csv),
[traffic figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/traffic-ratios.svg),
[cost figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/cost-breakdown.svg),
and [report](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md).
<!-- END EVIDENCE-PRIMARY-V4 RESULT PLACEHOLDER -->

The historical verdict and digests above remain immutable and are excluded
from successor aggregates.

<!-- BEGIN EVIDENCE-PRIMARY-V2 SUCCESSOR RESULT -->
Current successor status: **SEALED — `PASS`**.

- Coverage: 135/135 semantic tasks, 810/810 replay cells, and
  3,624,264/3,624,264 policy rows.
- Correctness/fault gate: `PASS`; all 26 audited semantic counter totals and
  rows, exactness failures, and support mismatches are zero.
- Traffic gate: `PASS` for exactly `affine-reversible` and
  `monomial-local-mixing-hybrid`.
- Fallback gate: `PASS`; Hadamard, QAOA, QFT, and random each select exactly
  one typed, charged conversion in 90/90 cells.
- False-positive gate: `PASS`; `affine-reversible`,
  `monomial-local-mixing-hybrid`, and `phase-heavy` each retain sparse
  execution in 90/90 cells.
- Calibration: `PASS`, 24/24 cases under explicitly recorded `MAXN`.
- Raw logical digest:
  `sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d`.
- Processed logical digest:
  `sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d`.

Canonical outputs: [summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json),
[tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv),
[traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg),
[cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg),
and [report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).
<!-- END EVIDENCE-PRIMARY-V2 SUCCESSOR RESULT -->

Sensitivity is `NOT_RUN` and `network_time=not_measured`; neither is a Jetson
completeness failure. The successor makes the physical phase entry-eligible,
but that phase was not entered. Lifecycle distributions, tiering, fused-epoch
runtime execution, an integrated GPU ownership data plane, the broader action
set, an independently executing P2 replica, and MPI/network execution remain
`OPEN`.
