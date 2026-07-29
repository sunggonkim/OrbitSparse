# OrbitScale Jetson Evidence Report

## Decision

**Formal successor Jetson verdict: `PASS`. Operational Jetson entry decision:
`GO`.**

The clean, sealed `orbitscale-jetson-v2/20260728-evidence-primary-v2`
successor completed the held-out preregistered matrix:

- 135/135 semantic tasks;
- 810/810 topology/horizon replay cells;
- 3,624,264/3,624,264 six-policy epoch rows;
- zero exactness failures, support mismatches, or audited semantic-invariant
  failures;
- exactly the required two sustained-sparse traffic-gate families,
  `affine-reversible` and `monomial-local-mixing-hybrid`;
- 90/90 passing fallback cells in each of `hadamard-prefix`, `qaoa-ring`,
  `qft-seeded`, and `random`;
- zero fallback conversions in all 90/90 cells of each sustained-sparse
  family, `affine-reversible`, `monomial-local-mixing-hybrid`, and
  `phase-heavy`;
- complete separated local-cost evidence, with 24/24 calibration cases
  executed and passing.

Every successor decision gate passes and there are no completeness failures.
Sensitivity is `NOT_RUN`; it is an additive robustness qualifier and is not
required for the primary verdict.

This `GO` is only the operational Jetson entry decision. The physical
Perlmutter phase is **`NOT ENTERED`**: there is no CUDA-aware MPI run,
physical-network timing, distributed dense baseline, or multi-node speedup
result. The Jetson ranks are deterministic virtual ranks, local CUDA
calibration is reported separately, and `network_time=not_measured`.

## Evidence seals

### Sealed controller-v3 successor

| Artifact | Logical digest | File SHA-256 |
|---|---|---|
| [Raw manifest](data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/manifest.json) | `sha256:96566b9874c3f166069c48bbb765cc8776af175aa3f5fd796ac42fc1e37b705d` | `25028b63fc6bc15cbde88f6d0e368c57d621f95ccec86f85b3eff0bcb651d65b` |
| [Raw inventory](data/raw/jetson/orbitscale-v2/20260728-evidence-primary-v2/raw-inventory.json) | `sha256:3fab6d5466e13ef1e35e49a83d7d0a4837dff716181e067428aaf01f126383c2` | `f437c5b1a9bd4b8f68c1c871726a3662f1090ffe884a515020ed24d7c99a8f2d` |
| [Processed manifest](data/processed/orbitscale-v2/20260728-evidence-primary-v2/manifest.json) | `sha256:8665940c4ca0b998614ecc3adcaaef2c9c2c6fb4de82c384da6b91353d2e1a4d` | `d8dd65a82796bb368a3e9a97edd047e49fa2fe48f44517e8ddc3144d0b01004a` |

The canonical generated successor report is
[data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md](data/processed/orbitscale-v2/20260728-evidence-primary-v2/JETSON_EVIDENCE_REPORT.md)
(19,547 bytes,
`sha256:cb96ab6485a94f7345abb17c05647587f6be0f235f12982c88c05ef9ffb5b058`).
It is intentionally excluded from the processed artifact inventory because it
embeds the processed-manifest seal.

Processed successor evidence:

- [validated summary](data/processed/orbitscale-v2/20260728-evidence-primary-v2/summary.json)
  — `sha256:5f51834e33ae8e132064701575adf8800bce8e4dd4349c4acfaba93691b392c9`;
- [tables](data/processed/orbitscale-v2/20260728-evidence-primary-v2/tables.csv)
  — `sha256:557f2e174dfd9e8f9552c4410e87bb975b1834eb97f493939def34449cd6cb9f`;
- [traffic figure](data/processed/orbitscale-v2/20260728-evidence-primary-v2/traffic-ratios.svg)
  — `sha256:f15895cb3f8813aa0c474a24eef53512056d46d03bf85a8e667caa41a480f162`;
- [separated-cost figure](data/processed/orbitscale-v2/20260728-evidence-primary-v2/cost-breakdown.svg)
  — `sha256:6ac7b649ca94355acf2d6a80547adb30d4d3d7bf7f3e13d1e7aec6e9a4daaec8`.

This root file is a detached convenience index and does not claim its own
hash.

### Immutable historical controller-v2 `NO-GO`

The successor does not relabel or discard
`orbitscale-jetson-v1/20260727-evidence-primary-v4`. That sealed campaign
remains a complete historical `NO-GO` with exactly 135 semantic tasks, 810
replay cells, and 3,625,236 six-policy epoch rows. It had clean correctness and
the same two passing sustained-sparse families, but all four adverse families
passed 0/90 fallback cells and only 15/24 calibration cases passed.

| Artifact | Logical digest | File SHA-256 |
|---|---|---|
| [Raw manifest](data/raw/jetson/orbitscale-v1/20260727-evidence-primary-v4/manifest.json) | `sha256:51ea3c57e64532c083d2718528806c020f6052aa0addb3433b52d89303567572` | `d9adedceebfabd1ee9095077fefbf31c8fbc450556a8a80898dc9246d7b92d84` |
| [Raw inventory](data/raw/jetson/orbitscale-v1/20260727-evidence-primary-v4/raw-inventory.json) | `sha256:024c6c4e34edfb5ae8c320b63857bb399481f1c24e3cc361ab2b1aed5b63f56e` | `20cea9b61a8a366d460f68973516cbd20ed15e6773e0242b75d4dcacd69f4db7` |
| [Processed manifest](data/processed/orbitscale-v1/20260727-evidence-primary-v4/manifest.json) | `sha256:70455470b22db0c89be698d05474c1eb82492eb9068cc786ec3a844fc9bf6808` | `a4b4918873c9ee3e3264cf16e2e85578bf3e663db26af9fe16f95e6c317a56e7` |

The canonical generated report is
[data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md](data/processed/orbitscale-v1/20260727-evidence-primary-v4/JETSON_EVIDENCE_REPORT.md)
(16,517 bytes,
`sha256:8aaebd78fc38b87fdd51ce973bdd69cb52df2c248d33947c237c2e777021026d`).
It is intentionally excluded from the processed artifact inventory because it
embeds the processed-manifest seal; an independent audit reproduced it
byte-for-byte from the sealed manifest and summary. This root file is a
detached convenience index and does not contain or claim its own hash.

Processed evidence:

- [validated summary](data/processed/orbitscale-v1/20260727-evidence-primary-v4/summary.json)
  — `sha256:08818ee0eb5098e928dae4262f2b8e0480c21a4053bfa159ae48e8a949daacbf`;
- [tables](data/processed/orbitscale-v1/20260727-evidence-primary-v4/tables.csv)
  — `sha256:3fb4499dddf98cb4b108394e6feb66098c7c3fcf3c809087907533b1e9c724d5`;
- [traffic figure](data/processed/orbitscale-v1/20260727-evidence-primary-v4/traffic-ratios.svg)
  — `sha256:f15895cb3f8813aa0c474a24eef53512056d46d03bf85a8e667caa41a480f162`;
- [separated-cost figure](data/processed/orbitscale-v1/20260727-evidence-primary-v4/cost-breakdown.svg)
  — `sha256:eab2ea1973eb54296a2580979834639e2d41c6ab76802defb76c1b13ddd4e8b0`.

The old experiment-v1 `evidence-primary-v2` and `evidence-primary-v3` attempts
were stopped before sealing and remain excluded. The separate successor
directory
`20260728-evidence-primary-v1-invalid-unsealed-missing-power-profile` is
preserved as an audit trace only: it contains 109 cell evidence files, has no
sealed manifest, and is excluded because the required explicit power-profile
evidence was absent. The clean successor decision artifact is
`20260728-evidence-primary-v2`.

The first processed derivation of that clean raw campaign exposed a
serialization-only nondeterminism in the ordering of `generator_geometries`.
It is preserved, excluded, and explicitly labeled
`20260728-evidence-primary-v2-nondeterministic-ordering-superseded`
(`manifest_digest=sha256:09268e18df5126826ad656a0e2e815d8da4f2de7a19717271e567eb28fa62168`).
The complete geometry tuple is now the sort key; the corrected canonical
processed directory reproduced byte-for-byte in an independent rerun. This
repair changed ordering and seals, but no measurement or gate outcome.

## Reproduction entry points

The sealed successor bound the following repository inputs:

- [experiment configuration](configs/experiments/orbitscale-jetson.json) —
  `a22bbfc7938e23ba2dc2e0491595153f22def23fb15b6cbab22501787dd544bb`;
- [campaign runner](scripts/run_orbitscale_jetson.py) —
  `291b2c7c6a95b97119dbbea9463b6ad4ee9ececaf089a8f2476308ff6438f81b`;
- [summarizer/report generator](scripts/summarize_orbitscale_jetson.py) —
  `790e177142d7d65b7ff04a3b1d7fa0a96d3fba1baa232c2b43587a18166b3e28`;
- [statistics helper](scripts/orbitscale_statistics.py) —
  `d68577838623a519ca740293fe60eecfee19cf5398d889d50a015c7e101b2d8d`;
- [campaign CLI source](apps/orbitscale_run.cpp), whose sealed binary was
  `db672380d62c1a71050a81e40d0e6c8b16c5545b103c4df0c1f8fc339293ba64`.

The run-time source-tree digest was
`sha256:931117444569e143b98e89ee794e079411dc2cc62e43b7af790740b295d26d9a`;
the build digest was
`sha256:168f10f3ffaea9733db535dde0a9869e9a8a108458b8f32d54dc287f6c897dfe`.
Exact commands, platform identity, build flags, config, runner, binary, and
per-cell paths are recorded in the raw manifest.

For historical audit, the immutable v4 run bound config
`d4ed47dd3480b1c26f224519dfeb4dec820d3841a7fc4ea521cd5855747f62f2`,
runner
`64c911af703a64b6490ed7e0b4dc25011c6341718b30d3034e7078c87be5296e`,
summarizer
`ff1aceedf9fe534a91d01858830ad87f9a239c24040a76bd1bcfa11f5ed1ea0f`,
binary
`529bf2044d52291df032610dac3b8ce4963dd093113303d98790bbff7fc08ee3`,
and source-tree digest
`sha256:f3eb7e1fb5f04f3a87b226499ba507b52958f3b452ad85882eda13ceadfe11b5`.

## Result boundaries

The traffic values are deterministic virtual-rank semantic state bytes, not
physical transport measurements. The Certified numerator is routed state bytes
plus ownership-migration bytes, replica bytes, and conversion bytes charged to
that policy. The full-replica comparator is
`replicate_complete_active_support`, a conservative canonical-executor traffic
upper bound rather than an independently executing synchronized replica.

The successor reports zero Certified state-traffic bytes for the two
passing sustained-sparse families, but this does not establish end-to-end or
network speedup. Metadata and local/controller costs remain separately
reported, and `network_time=not_measured`.

Two family/cell sets contain a zero dense-static denominator:
`controlled-mixing` has 30 defined and 60 undefined paired comparisons, while
`phase-heavy` has 24 defined and 66 undefined comparisons. The undefined cells
remain in each 90-cell inventory and fail that family's strict every-cell
traffic gate; the analysis does not assign an artificial value to `0/0`.
Neither family is needed for the two-family entry criterion.

## Scope disposition

The v4 `NO-GO` remains valid historical evidence. The separately preregistered,
held-out controller-v3 successor repairs the identified local fallback
mechanism and passes the operational Jetson gate without changing the v4
record. This permits entry into a separately manifested physical phase; it is
not itself physical distributed evidence.

The following remain `OPEN`:

- multi-gate diagonal/monomial epoch execution in the CLI/runtime;
- explicit keep, route-without-migration, co-location, and read-replica
  controller actions;
- tier/nonresident payload handling and rank/tier lifecycle traces;
- per-block lifetime and reuse-distance distributions;
- one integrated CUDA ownership data plane;
- an independently executing full-replica comparator;
- CUDA-aware MPI, physical-network timing, multi-node scaling, and
  distributed dense fallback.

Perlmutter entry is operationally **`GO`**, but the physical phase is
**`NOT ENTERED`**. Until that phase implements and measures the missing data
plane, no physical distributed correctness, network-time, or speedup claim is
authorized.

## Final repository verification

The successor artifacts were not retuned after held-out observation. The raw
manifest records a passing warning-fatal build identity, a passing focused
nine-test CTest gate, 135/135 passing semantic tasks, complete 24/24 local
calibration, 462 sealed raw-inventory files, and explicit `MAXN` power-profile
evidence. The processed manifest binds the summary, tables, and both figures
listed above.
