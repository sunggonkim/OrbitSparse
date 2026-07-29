# OrbitScale abstract draft

Status: unified OrbitScale draft. The immutable predecessor
`evidence-primary-v4` remains a historical `NO-GO`; the clean controller-v3
successor `orbitscale-jetson-v2/20260728-evidence-primary-v2` is sealed
`PASS` for the Jetson local/virtual entry gate.

Dense distributed state-vector simulators allocate and communicate fixed state
ranges even when the evolving logical state has sparse support. Existing sparse
approaches can reduce local storage, avoid structurally zero work, or exploit
domain-specific structure, but these capabilities do not by themselves make
arbitrary evolving gate-level support a non-replicated distributed ownership
primitive.

We develop OrbitScale, one gate-semantic sparse state-vector system that
represents global state as certified active blocks and executes mixing gates
over complete live block orbits. OrbitSparse is its packed exact local GPU
engine, not a separate paper or system. Certified ownership currently runs in
a deterministic virtual-rank emulator; physical transport is not implemented.

First, Gate-Semantic Block Sparsity classifies finite gates as diagonal,
monomial, or mixing. The implemented local substrate supplies complete-orbit
mixing plus proof-scoped signed-unit phase/affine transformations; broader
multi-gate symbolic accumulation is a design target, not an evaluated runtime
path. Exact candidate-payload witnesses, rather than thresholds or predictions,
authorize output-support deletion.

The bounded gate-epoch builder is a standalone, unit-tested planner. It is not
integrated into the runtime, CLI, or evaluated backend: the primary campaign
records one gate per epoch and therefore supplies no fused diagonal/monomial
runtime result. This limitation narrows the implemented optimization, but does
not split OrbitScale into multiple manuscripts.

Second, Certified Orbit Ownership treats a complete gate orbit as an atomic
virtual-rank execution unit. A generation-versioned directory routes only
present inputs to a deterministic execution owner, validates owner and payload
versions, executes each orbit exactly once, and atomically publishes witnessed
outputs and one authoritative owner per present block. A present but
unavailable block is a protocol-level `Unknown`, never certified exact-zero
absence. The emulator exercises present-versus-absent metadata, but the
tier/nonresident payload path itself is not implemented.

Third, controller-v3 charges routed bytes, messages, migration, imbalance,
metadata, representation footprint, and conversion while selecting a
canonical owner with authoritative migration. It first densifies exactly when
the current certified sparse representation is no smaller than dense, then
uses a symmetric sparse/dense suffix comparison from committed state and
support-independent gate geometry. Explicit keep, route-without-migration,
co-location, and short-lived read-replica comparisons remain unimplemented.

Historical development and v4 artifacts remain immutable and excluded from
the successor decision. The controller-v2 `evidence-primary-v4` matrix was
complete but returned `NO-GO` because it failed adverse fallback and local
calibration gates. Its diagnosis led to the representation-footprint invariant
in controller-v3. The successor uses held-out seeds and a versioned raw and
processed schema; it does not relabel or aggregate the predecessor.

<!-- BEGIN EVIDENCE-PRIMARY-V2 SUCCESSOR RESULT -->

The sealed successor contains 135 semantic tasks, 810 topology/horizon replay
cells, and 3,624,264 six-policy rows with zero exactness, support, or audited
protocol failures. Its traffic gate passes exactly `affine-reversible` and
`monomial-local-mixing-hybrid`, the required two sustained-sparse families.
`hadamard-prefix`, `qaoa-ring`, `qft-seeded`, and `random` each select exactly
one charged densification in 90/90 cells. The false-positive audit observes
zero conversions in 90/90 cells for each of `affine-reversible`,
`monomial-local-mixing-hybrid`, and `phase-heavy`. Explicit-MAXN local
calibration passes 24/24 cases. The mechanically generated Jetson entry
verdict is `PASS`.

The result supports exact local execution, deterministic virtual-rank
correctness, and emulated semantic-traffic opportunity. Per-block lifecycle
distributions, fused-epoch runtime execution, tiering, an integrated GPU
ownership data plane, the additional controller action set, an independently
executing P2 replica, and MPI/network execution remain open.

Evidence: [processed summary](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json),
[tables](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv),
[traffic figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg),
[cost figure](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg),
and [generated report](../data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md).

<!-- END EVIDENCE-PRIMARY-V2 SUCCESSOR RESULT -->

## Result insertion contract

No number enters the abstract unless it has:

- a clean source/build/capability manifest;
- all preregistered workload cells;
- zero semantic invariant violations;
- a raw and processed digest;
- a generator-backed table or figure;
- a row in `claims-to-evidence.md`.

The traffic comparison identifies
`replicate_complete_active_support` as a conservative canonical-executor
semantic-traffic upper bound, not an independently executing
zero-synchronization replica. The promoted abstract reports the adverse
fallback result as measured: the held-out successor selected exactly one
conversion in every required adverse-family cell. The immutable v4 predecessor
continues to report zero of the required conversions and remains historical
`NO-GO`.
