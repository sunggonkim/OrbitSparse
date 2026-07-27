# OrbitScale reference provenance

Audit date: 2026-07-27

This file records architectural references. It does not grant provenance to
copy code, transplant a Qsim fork, or claim an upstream mechanism was
implemented.

| Repository | Role | Pinned ref / access result | License status | Files inspected | Code copied |
|---|---|---|---|---|---|
| `sunggonkim/OrbitSparse` | sole implementation and semantic authority | local and remote HEAD `061fd6f3a35a7fad14ab0ca0f1c81e0ff28652a6` at audit time | no root `LICENSE` was present locally or at the checked GitHub path; distribution review OPEN | current local source tree | n/a; this repository |
| `AURORA-Q-public/AURORAQ` | policy/data-plane architectural reference only | public remote HEAD `ac52d8bc353b4a406b2150d2823274baaf390e23` at audit time | Apache-2.0 text at pinned/default branch | `README.md`, `LICENSE` | none |
| `Bigdata-HPC-Lab/ScaleQsim` | future Perlmutter dense/distributed reference only | connector-visible private repository, default branch `main`, HEAD `e94249aa8fb60eb1188d5815459f42f701d3780f` at audit time | Apache-2.0 text at pinned/default branch | `readme.md`, `LICENSE` | none |

## Permitted conceptual references

From AURORA-Q:

- logical ownership versus physical residency;
- asynchronous stage/prefetch/evict;
- admission and eviction policy;
- double buffering and telemetry;
- LFU/reuse-score policy baselines.

Excluded:

- fixed dense-subset ownership maps;
- hard-coded topology or storage paths;
- storage/cache miss interpreted as a zero-filled state subset;
- copied source or fork integration.

From ScaleQsim:

- dense distributed execution and topology concepts;
- future narrow dense-backend adapter;
- matched Perlmutter dense baseline.

The inspected `readme.md` identifies the dense Qsim substrate, two-phase
state-vector partitioning, target-index mapping, adaptive kernels, and
MPI/CUDA P2P. No ScaleQsim implementation file has been inspected or copied.
The adapter remains blocked on an explicit file-level interface audit at the
pinned commit.

Excluded:

- Qsim fork merge;
- rank-0 global affected-index broadcast;
- static dense partition used as sparse ownership;
- Jetson MPI code;
- unpinned or inaccessible source claims.

## Update rule

Before any adapter implementation:

1. resolve and record an immutable upstream commit and license;
2. list every upstream file inspected;
3. document the interface boundary and independent implementation files;
4. run a provenance diff/secret/license audit;
5. keep `code copied = none` unless a separately reviewed, license-compatible
   import is explicitly approved and attributed.
