# OrbitScale related-work matrix

Status: bounded primary-source refresh; not a complete novelty audit
Primary-source cutoff: 2026-07-27

Manuscript scope: one unified OrbitScale paper. OrbitSparse denotes the local
packed exact GPU engine inside OrbitScale. The sealed controller-v3 successor
passes the Jetson local/virtual entry gate; physical MPI/network evidence
remains absent.

This file scopes comparisons for OrbitScale. Mechanism judgments must be
promoted into `paper/literature-ledger.md` with primary sources before
publication. Repository/provenance notes alone are not novelty evidence.

| Work/family | State representation | Support authority | Distributed state authority | Routing/residency/control | OrbitScale comparison obligation | Ledger status |
|---|---|---|---|---|---|---|
| cuStateVec / cuStateVec Ex | dense state vector | all allocated amplitudes | dense process partition | vendor dense kernels, state migration, and distributed index-bit swaps | exact dense local/distributed backend and fallback denominator | [cuStateVec Ex distribution documentation](https://docs.nvidia.com/cuda/cuquantum/26.06.0/custatevec/overview/ex-statevector-distribution.html) verified; physical capability still gated |
| ScaleQsim | dense distributed state vector | all dense ranges | full state vector evenly partitioned over nodes and GPUs | target mapping, communication, and adaptive kernel configuration | static dense-range exchange and physical Perlmutter baseline | [primary paper, DOI 10.1145/3771577](https://doi.org/10.1145/3771577) verified; local adapter audit open |
| Q-GPU | dense chunks with structural zeros | structural interval/chunk knowledge | multi-GPU execution, not dynamic exact sparse-block authority | reordering, proactive CPU--GPU transfer, zero-amplitude transfer pruning, dynamic buffers, compression | do not claim first zero transfer/reordering/multi-GPU; isolate arbitrary runtime support and fenced owner changes | [HPCA 2022 primary paper, DOI 10.1109/HPCA53966.2022.00059](https://zhaoyilun.org/publication/zhao-2022-qgpu/) verified |
| qblaze / Jaques-Häner-like sparse simulation | sparse nonzero state | exact sparse representation | CPU/shared-memory scope in audited work | queue/flush and support-change prediction | exact sparse execution is substrate; compare mechanism/common circuits where runnable | primary ledger entries exist |
| GraFeyn / SparQSim / QPlayer and exact sparse families | sparse or hybrid state | exact and/or mode-specific | varies | sparse gate execution and representation switching | no first sparse/hybrid claim; gate coverage and exactness boundary | current ledger contains representative entries |
| Hyperion | chemistry-oriented sparse state plus distributed sparse Hamiltonian; separate approximate SV--MPS mode | exact sparse state within a symmetry-restricted configuration space | sparse state fully replicated on every MPI process; Hamiltonian rows uniformly distributed | chemistry/operator-specific SpMspV and one collective reduction/broadcast per operation | compare generic gate-level evolving support only in common scope; do not claim first exact sparse multi-node execution | [arXiv:2604.01176v1, \S II.C](https://arxiv.org/abs/2604.01176) explicitly verifies the replication boundary |
| Sparse VQE / UCC/ADAPT-related sparse work | conservation/domain structure | mode-specific exact or cutoff | varies | chemistry-specific operators/circuits | fixed-Hamming/UCC-inspired tests are structure probes, not a chemistry novelty claim | representative ledger entries exist |
| qstvec / retained-mass sparse state | top-k or retained-mass support | approximate/budgeted | local/GPU paths vary | projection and vectorized/GPU execution | compare against OrbitScale's subordinate accuracy-budgeted path; do not conflate it with exact support deletion | ledger entry exists |
| Qrack and representation-switching simulators | exact/approximate modes and multiple representations | mode-specific | varies | backend/representation switching | sparse/dense switching itself is not novel; compare exact fallback if runnable | ledger entry exists |
| AURORA-Q | reported full-state-vector tiered-memory system | dense presence in the available secondary description | reported fixed dense partition, but primary details are unavailable | reported GPU/DRAM/storage residency and asynchronous caching | do not use as a novelty delimiter until a citable primary artifact is public; tiering remains outside the evaluated OrbitScale scope | ICDCS 2026 acceptance is visible only through an author/institutional announcement; no public primary paper found by the cutoff |
| QDAO / SnuQS | dense storage traversal/tiering | dense state | storage/distributed mapping varies | host/storage I/O optimization | zero suppression is distinct from dense I/O traversal | ledger entries exist |
| BMQSim / compression families | compressed full-state blocks | fidelity/codec contract | multi-GPU grouping varies | compression, GDS/storage lifecycle | compression and tiering are outside the evaluated scope; no repackaging as ownership novelty | ledger entry exists |
| Lazy Qubit Reordering and distributed circuit reordering | dense state | dense | static partition with changed gate/wire order | communication-aware legal reordering | dependency-preserving mapping baseline; not sparse ownership | ledger entry exists |
| Emerald / Charm++ migratable objects | active distributed objects | application/runtime-specific | explicit location, mobility, and runtime remapping are established mechanisms | asynchronous messages, migration, load balance, failure handling | ownership and migration alone are not novel; isolate the gate-orbit semantic certificate and exact publication protocol | [Emerald](https://research.ibm.com/publications/distribution-and-abstract-types-in-emerald) and [Charm++ in Practice](https://charm.cs.illinois.edu/newPapers/14-07/paper.pdf) verified |
| Legion logical regions and distributed task graphs | logical regions with one or more physical instances | privilege/coherence contract | runtime-selected data instances and task placement | distributed scheduling, locality, explicit data movement, read-only replication | acknowledge data-centric placement/coherence precedent; distinguish exact quantum support authority and complete-orbit transactions | [SC 2012 primary paper](https://legion.stanford.edu/pdfs/sc2012.pdf) verified |
| Sparse-AI accelerators and runtimes | sparse weights/activations | known-zero, predicted, or approximate | accelerator/runtime-specific | block layout, scheduling, queues, cost models | use only as layout/scheduling/cost precedent; never as quantum support authority | extensive existing ledger |

## Remaining primary-source delta before claim freeze

1. Obtain and audit the canonical AURORA-Q paper if its proceedings artifact
   becomes public. Until then, remove it from any sentence that depends on a
   verified mechanism comparison.
2. Add a primary source specifically covering version/fencing semantics if
   OrbitScale makes a narrow protocol-level comparison; Emerald, Charm++, and
   Legion establish mobility and placement but do not by themselves establish
   OrbitScale's exact-zero or generation protocol.
3. Audit physical dense baselines available on Perlmutter: cuStateVec Ex,
   ScaleQsim, and any site-supported alternative.
4. Search specifically for evolving non-replicated sparse quantum-state
   ownership and complete gate-orbit transactions.

The search conclusion must remain bounded. Absence from this matrix is not
evidence that no system exists.

## Bounded findings from the refresh

- ScaleQsim and cuStateVec Ex are dense distributed comparators. Their
  partitioning and movement mechanisms do not certify absent sparse support.
- Q-GPU already establishes structural-zero transfer suppression and
  CPU--GPU/multi-GPU data-management precedent. OrbitScale therefore makes no
  first-zero-pruning or first-multi-GPU claim.
- Hyperion is the closest verified sparse multi-node comparison in this
  refresh, but it distributes chemistry Hamiltonian rows while fully
  replicating the symmetry-restricted sparse state. OrbitScale instead asks
  whether a generic gate-level state can remain non-replicated under evolving
  versioned block authority.
- Object mobility, task placement, read-only replication, and dynamic load
  balance are long-established systems techniques. The candidate contribution
  is their quantum-specific composition with complete gate-orbit closure,
  exact-zero support certification, and atomic witnessed publication.
- No public primary AURORA-Q artifact was located by the cutoff. A secondary
  acceptance announcement is not used to support a mechanism or novelty claim.

## Comparison axes used by the unified paper

| Axis | Required distinction |
|---|---|
| state versus operator sparsity | OrbitScale acts on evolving state support; a sparse Hamiltonian/gate is not sparse state |
| exact absence versus lookup miss | only complete semantic support certifies zero |
| static versus evolving ownership | fixed dense/sparse ranges versus versioned present-block owner changes |
| replication versus routing | full live-state copies versus per-orbit present-input transfer |
| routing versus migration | temporary operand copy versus future authoritative writer change |
| residency versus authority | tier/cache location does not choose the writer or support |
| prediction versus proof | prediction controls cost only; payload witness controls deletion |
| local versus physical distributed evidence | Jetson local time and virtual bytes versus MPI/network measurements |
| sparse versus dense regimes | negative high-density/churn cases and exact fallback are mandatory |
