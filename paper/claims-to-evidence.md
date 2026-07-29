# OrbitScale claims-to-evidence ledger

Status values:

- `SUBSTRATE`: existing OrbitSparse mechanism evidence only;
- `DEV-PASS`: implementation tests pass but are not sealed campaign evidence;
- `SEALED-CORRECTNESS`: the claim is supported only within the deterministic
  virtual-rank correctness scope;
- `OPEN`: implementation/evidence incomplete;
- `PENDING`: the required sealed campaign has not completed;
- `NOT_RUN`: the optional campaign was not run;
- `PASS`: all scoped evidence fields verified;
- `NO-GO`: preregistered gate failed;
- `BLOCKED`: a downstream phase is gated and unauthorized;
- `ENTRY-ELIGIBLE`: an upstream gate passed, but the downstream implementation
  and evidence do not yet exist;
- `WITHDRAWN`: claim removed.

No physical distributed claim is currently `PASS`.

| ID | Scoped claim | Implementation evidence | Required data | Figure/table | Correctness gate | Status |
|---|---|---|---|---|---|---|
| GS-1 | Valid finite one-/two-target gates are classified as diagonal, monomial, mixing, or fallback by one typed semantic authority | typed classifier and trait tests | classifier corpus and digests | taxonomy table | every valid gate classified deterministically; legacy calibration unchanged | DEV-PASS; performance OPEN |
| GS-2 | Legal adjacent diagonal/monomial gates form bounded deterministic epochs without changing order/dependencies | standalone epoch IR/builder and tests | epoch boundary/digest records | epoch construction diagram/table | dense reference equivalence; no reordered dependency | DEV-PASS for builder only; runtime/CLI/backend fusion OPEN and performance claim WITHDRAWN from v4 |
| GS-3 | Certified symbolic monomial/phase epochs avoid payload motion until an observation or mixing boundary | CUDA deferred program, affine/phase frame, trace counters | gate-class local A/B raw data | local data-motion figure | exact state and zero false-zero events | SUBSTRATE |
| GS-4 | Every nonempty mixing orbit is complete and every proposed zero output is independently witnessed | CPU/CUDA complete orbit and witness | arbitrary-U and cancellation differentials | correctness/fault table | zero support mismatch and false-zero violation | SUBSTRATE; broaden tests OPEN |
| GS-5 | Sparse-to-dense conversion is exact, source-preserving on failure, and fully charged | local auto/cuStateVec backend | conversion calibration and fault replay | crossover/fallback figure | exact final state; failure retains sparse state | SUBSTRATE for local conversion |
| CO-1 | Within the deterministic virtual-rank emulator, every present block has exactly one authoritative owner per committed generation | versioned directory and rank-local store | sealed `correctness-small` plus `2/4/8` fault-template tests | state-machine figure, invariant table | zero owner conflict/present-without-owner | SEALED-CORRECTNESS; physical transport OPEN |
| CO-2 | Within the emulator, only certified-present orbit members are routed; a missing shard or unavailable current-v1 payload never fabricates zero | support snapshot, directory, route engine | sealed correctness rows and missing-shard/payload fault templates | routed-members table | zero false-zero/stale acceptance | SEALED-CORRECTNESS; tier/nonresident data path and physical network remain OPEN |
| CO-3 | Within the emulator, each nonempty complete orbit executes exactly once under the tested duplicate, delayed, dropped, stale, and reordered fault templates | idempotency ledger and virtual network | 21 virtual-backend and 8 ownership-protocol fault classes at `2/4/8` ranks | fault-outcome table | zero duplicate kernel invocation/double commit/lost update | SEALED-CORRECTNESS; not every workload-by-fault cell |
| CO-4 | Within the emulator, witnessed output support and ownership publish atomically; abort preserves the prior generation | prepare/commit transaction | sealed correctness plus partial-prepare/checksum/allocation fault templates | transaction timeline | zero partial publication/digest mismatch | SEALED-CORRECTNESS |
| CO-5 | Within the emulator, owner migration fences the source and retries without split brain | migration state machine | migration fault-template traces | migration figure/table | zero stale writer/owner conflict/lost update | SEALED-CORRECTNESS |
| CT-1 | Controller v3 uses committed current support and representation footprints, followed when needed by bounded gate-geometry lookahead, without workload labels or future realized-support leakage | controller implementation, schema-v2 trace, and manifest-bound policy | sealed correctness rows; clean `20260728-evidence-primary-v2` successor | controller-decision figure | typed footprint/cost audit finds no forbidden input and exact one-way fallback remains source-preserving | PASS for local/virtual scope; controller-v2 v4 predecessor remains historical `NO-GO` |
| CT-2 | The implemented canonical-owner/migration and sparse/dense candidate accounting charges routed bytes, messages, migration, imbalance, metadata, representation footprint, and conversion | cost model and schema v2 | component cost and typed decision rows for all policies | stacked cost table/figure | accounting identities, footprint recomputation, and no missing component | PASS at 24/24 MAXN calibration cases; explicit keep/route/co-location/read-replica actions remain OPEN |
| EV-1 | In the deterministic virtual-rank replay, two sustained-sparse families use at most 50% of both the conservative P2 traffic charge and dense-static-equivalent bytes | policy replay engine | complete sealed `orbitscale-jetson-v2/20260728-evidence-primary-v2` matrix | byte-ratio figure and seed appendix | all semantic violations zero | PASS for exactly `affine-reversible` and `monomial-local-mixing-hybrid`; P2 is not an executing replica; v4 traffic sub-gate also passed but its overall verdict remains `NO-GO` |
| EV-2 | Dense/adverse families explicitly select exactly one exact densification, while sustained-sparse families avoid false-positive densification | controller-v3 fallback and schema-v2 audit | sealed successor QFT/Hadamard/random/QAOA cells plus three sustained-sparse families | fallback-point and false-positive tables | exact final state, charged conversion, typed reason, and one-way latch | PASS: each adverse family 90/90 and each sustained-sparse false-positive audit 90/90; historical v4 remains 0/90 per adverse family |
| EV-3 | Jetson local gate-semantic execution has separated kernel/directory/controller/conversion evidence under the declared measurement scopes | separate local CUDA calibration and CPU virtual-rank evidence paths | clean explicit-MAXN timed successor campaign | local overhead breakdown | replay exactness and stable endpoint telemetry | PASS at 24/24 cases; integrated GPU ownership data plane remains OPEN; v4 local-cost gate remains historical FAIL at 15/24 |
| PM-1 | A future physical distributed implementation preserves exact state on tested A100 ranks | no physical transport implementation | future Perlmutter correctness/fault artifact | physical correctness table | all invariants zero | ENTRY-ELIGIBLE / OPEN: successor Jetson gate passed, but physical phase was not entered |
| PM-2 | A future physical implementation improves bytes/time versus exact physical baselines at tested scales | no physical implementation or measurement | future GPU campaign | scaling/traffic/tail figures | capability, exactness, and complete measured costs | ENTRY-ELIGIBLE / OPEN: no MPI/network implementation or measurement |

## Baseline record

Phase-0 existing code baseline:

```text
commit: c4e613ed3ce40ba78ff86fbdef8505f57a0debc1
worktree before OrbitScale files:
  M docs/orbitscale-architecture.md
  M plan.md
build: PASS
CTest: 55/55 PASS, 69.78 s
paper check: PASS, 12 body pages / 16 total
```

This establishes only that the current OrbitSparse substrate was healthy
before OrbitScale implementation.

## Phase-1 implementation checkpoint

The first OrbitScale implementation checkpoint adds one authoritative typed
gate-semantic classifier, a deterministic bounded epoch builder, CUDA lowering
that consumes the shared semantic traits, and seeded arbitrary-unitary plus
exact-cancellation differential tests. The builder remains a standalone tested
component: it is not consumed by the runtime, CLI, or primary campaign, which
records one gate per epoch.

```text
checkpoint date: 2026-07-27
source state: uncommitted OrbitScale working tree
configure:
  cmake --preset jetson-thor \
    -DCUSTATEVEC_ROOT=/home/thor/.local/opt/cuquantum/26.06.0.17-cuda13-sbsa
strict build:
  cmake --build --preset jetson-thor --parallel
  PASS
full CTest:
  ctest --preset jetson-thor
  57/57 PASS
  0 failures
  69.83 seconds
new focused tests:
  test_gate_epoch
  test_gate_semantic_exactness
```

This checkpoint is implementation validation, not a sealed experiment
artifact. GS-1 and GS-2 remain `DEV-PASS`, and the broadened portion of GS-4
remains `OPEN`. Although the later correctness profile serializes relevant
semantic checks, its `INCOMPLETE` qualification cannot promote a formal
performance claim. This checkpoint provides no ownership, routing, migration,
network, or distributed-performance evidence.

## Phase-2 implementation checkpoint

The virtual-rank implementation now contains two independently testable
layers:

- a payload-agnostic Certified Orbit Ownership protocol with immutable
  support/directory/store snapshots, deterministic transaction IDs,
  version/fencing validation, idempotent delivery, migration, and atomic
  prepare/commit/abort;
- an exact FP32/FP64 quantum backend that routes only snapshot-present members,
  executes complete block orbits, witnesses every output member, and publishes
  the next support, payload, and ownership generation together.

Configured focused validation:

```text
ctest --test-dir build/jetson-thor --output-on-failure \
  -R 'test_(gate_epoch|gate_semantic_exactness|exact_orbit_executor|certified_ownership|virtual_rank_backend|orbit_policy)$'
6/6 PASS

virtual-rank differential scope:
  ranks: 2, 4, 8
  precision: FP32, FP64
  gates: H, RZ, CZ, CNOT, SWAP, RBS, seeded arbitrary U1/U2
  state cases: basis, seeded sparse, exact cross-block cancellation
  injected virtual-backend fault kinds: 21/21 non-none kinds
  ownership-protocol fault kinds: 8/8 at each 2/4/8 rank count
  semantic violation counters: all zero
```

This checkpoint promotes implementation readiness. The sealed
`correctness-small` artifact below promotes CO-1 through CO-5 only to
`SEALED-CORRECTNESS` within the deterministic virtual-rank scope. Traffic is
virtual-rank semantic traffic; no physical network timing or distributed
speedup is implied.

## Sealed correctness-small checkpoint

The following immutable correctness artifact is admissible for the scoped CO
and CT correctness claims:

```text
profile: correctness-small-v2
raw logical digest:
  sha256:8997176b1b4e1702daea4f333b47ab08863563d31703d87b11e1369dfd183d71
processed logical digest:
  sha256:207916019853e3b7f9905344a13b1d9fbc11d1c20db6313e511d68a0cc94dc9e
semantic tasks: 2160
replay cells: 4320
rows: 4,136,832
semantic/audited failure counters: all zero
support mismatches: 0
exactness failures: 0
fault coverage:
  certified ownership: 8 templates at 2/4/8 virtual ranks
  virtual backend: 21 templates at 2/4/8 virtual ranks
calibration: 120/144 cases passed
fallback gate: false
profile verdict: INCOMPLETE
```

The fault counts are template coverage; they do not assert that every
workload-by-seed cell was executed under every fault. The profile reports
passing sustained-sparse correctness families for
`affine-reversible` and `monomial-local-mixing-hybrid`, but its incomplete
calibration and failed fallback gate prohibit primary-result promotion.

## Historical v4 formal disposition

The historical `orbitscale-jetson-v1` attempts named `evidence-primary-v2` and
`evidence-primary-v3` were stopped before a manifest was sealed. Their rows are
excluded from every claim, ratio, figure, and decision. The replacement v1
formal campaign was `evidence-primary-v4`.

<!-- BEGIN EVIDENCE-PRIMARY-V4 CLAIM PROMOTION PLACEHOLDER -->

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
semantic/audited failure counters: all zero
correctness/fault gate: PASS
calibration evidence: COMPLETE, 24/24 cases executed
calibration/local-cost gate: FAIL, 15 pass / 9 explicit failures
fallback gate: FAIL, 0/90 passing in each of four required families
traffic gate: PASS, exactly two required sustained-sparse families
formal decision: NO-GO
claim promotions: NONE
```

The two traffic-gate families are `affine-reversible` and
`monomial-local-mixing-hybrid`. `hadamard-prefix`, `qaoa-ring`, `qft-seeded`,
and `random` are fully audited, but each expects one conversion and observes
zero in every cell. All nine failed calibration cases are the required
adaptive-fallback cases.

Canonical outputs:

- [raw manifest](../data/raw/jetson/orbitscale-v1/20260727-evidence-primary-v4/manifest.json);
- [processed manifest](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/manifest.json);
- [processed summary](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/summary.json);
- [tables](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/tables.csv);
- [traffic figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/traffic-ratios.svg);
- [cost figure](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/cost-breakdown.svg);
- [generated report](../data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md).

<!-- END EVIDENCE-PRIMARY-V4 CLAIM PROMOTION PLACEHOLDER -->

The v4 verdict remains immutable. It is not superseded, relabeled, or included
in successor aggregates.

## Sealed controller-v3 successor disposition

The clean successor is
`orbitscale-jetson-v2/20260728-evidence-primary-v2`. The preceding
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile` attempt is
retained only as an audit note; it is not evidence and contributes no row,
ratio, figure, or decision.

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
semantic/audited failure counters: all zero
correctness/fault gate: PASS
calibration/local-cost gate: PASS, 24/24 explicit-MAXN cases
adverse fallback gate: PASS, 90/90 in each of four required families
sustained-sparse false-positive gate: PASS, 90/90 in each of three families
traffic gate: PASS, exactly two required sustained-sparse families
formal decision: PASS
sensitivity: NOT_RUN
network_time: not_measured
```

The traffic-gate families are `affine-reversible` and
`monomial-local-mixing-hybrid`. The adverse conversion epochs are 18 for
`hadamard-prefix` and `qaoa-ring`, 176 or 178 for `qft-seeded`, and
85/123/180/231/341 for `random`, depending on the held-out cell. Each adverse
cell performs exactly one one-way conversion. The false-positive audit observes
zero conversions in every `affine-reversible`,
`monomial-local-mixing-hybrid`, and `phase-heavy` cell.

The successor manifest binds v4 as an excluded predecessor:
`included_in_v2_aggregates=false`, with v4 raw logical digest
`sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572`,
raw-inventory logical digest
`sha256:024c6c4e34edfb5ae8c320b63857bb399481f1c24e3cc361ab2b1aed5b63f56e`,
and processed logical digest
`sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808`.

Canonical successor outputs:

- [raw manifest](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/manifest.json);
- [raw inventory](../data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/raw-inventory.json);
- [processed manifest](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/manifest.json);
- [processed summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json);
- [tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv);
- [traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg);
- [cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg);
- [generated report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).

PM-1 and PM-2 are now entry-eligible but remain `OPEN`: the physical phase was
not entered, and there is no MPI implementation, physical owner data plane,
physical dense handoff, network timing, or Perlmutter result.

The promoted scope is local exact execution, deterministic virtual-rank
correctness, bounded semantic-traffic accounting, controller-v3 lifecycle
behavior, and separately measured local mechanism evidence. Per-block lifecycle
distributions, fused-epoch runtime execution, tiering, an integrated GPU
ownership data plane, the extra keep/route-without-migration/co-location/
read-replica action set, an independently executing P2 replica, and MPI/network
execution remain `OPEN`.

## Row promotion checklist

To change any row to `PASS`, add:

```text
implementation commit
source dirty-state digest
binary/build/capability digest
config and policy digest
complete workload cells and seeds
raw manifest path and SHA-256
processed path and SHA-256
generator path and output path
exactness/fault counters
negative result/limitation
qualification decision
```

Result prose must use the exact scope in the row. A broader sentence requires
a new row and new evidence.
