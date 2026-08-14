# Current research result

Perlmutter job `56910183` completed on 2026-08-14 UTC in 12 minutes with exit
code 0. It ran q20, block bits 8, 96 gates, five alternating paired repeats per
cell, and an exact correctness companion for each backend. All 40 timing pairs
were valid, the immutable binary check passed, and N2/N4 remote cells recorded
positive inter-node payload bytes.

The ratio below is **OrbitSparse time / baseline time**, so larger is worse.
Intervals are the inverted paired geometric-mean bootstrap intervals.

| Cell | Matched baseline | OrbitSparse slowdown | 95% interval |
|---|---|---:|---:|
| N1 local support | cuStateVec Ex | 9.79x | 9.64–10.04x |
| N2 local support | cuStateVec Ex | 18.13x | 17.42–18.95x |
| N4 local support | cuStateVec Ex | 25.63x | 24.33–26.74x |
| N2 real remote | in-tree dense | 29.09x | 24.24–34.77x |
| N4 real remote | cuStateVec Ex | 66.51x | 57.69–77.18x |
| N1 dense adverse | in-tree dense | 77.06x | 75.89–78.10x |
| N2 dense adverse | in-tree dense | 53.78x | 50.91–56.66x |
| N4 dense adverse | in-tree dense | 30.91x | 28.52–33.78x |

cuStateVec Ex 1.12.0 passed all nine capability probes. Its correctness
companion did not complete successfully in four cells, so those cells used the
separately identified in-tree exact dense fallback. Results from the two
baseline backends are not aggregated.

This is a successful diagnostic and a negative performance result, not a SOTA
claim. The sparse payload remains tiny in local-support cells, yet runtime gets
worse with rank count. That points to fixed per-gate planning, MPI transaction,
witness, and synchronization costs as the first optimization target. More
allocations should wait until a login-node/microbenchmark check shows that this
fixed overhead has materially fallen.

Raw records and the machine-readable summary are retained at
`../evidence/research-matrix-56910183/` in the NERSC workspace. The exact
measured binary SHA-256 values are recorded there; the OrbitSparse binary is
`7ca4c43d9ec174e01fa3d51c52e7824aabcd65615d16ced6f58f222e34537fdd`.
