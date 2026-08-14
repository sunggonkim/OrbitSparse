# OrbitSparse research prototype

OrbitSparse is a deliberately small research prototype for testing when
block-sparse quantum-state evolution beats an exact dense implementation.
The current experiment is a matched q20 matrix on Perlmutter A100 nodes:
N1/N2/N4, local-support/real-remote/dense-adverse circuits, five paired
repeats, and one correctness companion per backend.

This repository does **not** make a production-readiness, SOTA, or universal
cuQuantum performance claim. The current q20 discovery run completed cleanly,
but OrbitSparse lost all eight measured cells. That negative result is now the
starting point for reducing transaction and routing overhead; see
[`RESULTS.md`](RESULTS.md).

## Fast host checks

These checks need no GPU allocation:

```bash
cmake --preset perlmutter-host-tests
cmake --build --preset perlmutter-host-tests -j 4
ctest --preset perlmutter-host-tests
```

## Build on Perlmutter

Load the site CUDA, GCC, and Cray MPICH modules, then build the two small target
sets:

```bash
cmake --preset perlmutter-physical-mvp
cmake --build --preset perlmutter-physical-mvp -j 2

cmake --preset perlmutter-custatevec-ex
cmake --build --preset perlmutter-custatevec-ex -j 2
```

## Run the research matrix

The login-node dry run only checks control flow and prints the planned matrix:

```bash
ORBITSPARSE_DRY_RUN=1 \
  bash jobs/perlmutter/orbitsparse_research_matrix.sbatch
```

Submit one four-node debug allocation:

```bash
sbatch jobs/perlmutter/orbitsparse_research_matrix.sbatch
```

Runs are checkpointed under
`/pscratch/sd/s/sgkim/Skim-orbitSparse/research-prototype-runs`. The normalized
`records.jsonl` and `summary.json` are the primary outputs. The analyzer is
`scripts/summarize_research_matrix.py`; its focused unit test is
`tests/unit/test_research_matrix_summary.py`.

Current validated evidence is retained outside the repository under
`../evidence`, including job 56910183. Legacy runs and paper/Jetson-era
material were moved to the recoverable `../_legacy-quarantine-20260813` tree
so they do not obscure the active experiment.
