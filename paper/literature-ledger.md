# OrbitScale bounded novelty-audit ledger

```yaml
artifact: orbitscale-bounded-novelty-audit
historical_artifact_alias: sparseq-bounded-novelty-audit
schema_version: 1
audit_cutoff: 2026-07-27
last_delta_pass: 2026-07-27
identity_disposition: 2026-07-28
evidence_policy: primary-source-only
completeness_claim: bounded
registry_counts:
  research_works: 83
  vendor_baselines: 1
  patent_disclosures: 3
next_mandatory_refresh: before-full-evaluation-freeze-and-within-30-days-of-submission
```

This ledger is an auditable checkpoint, not a claim that “the whole web” has
been searched.  The pass verifies the named seed works and their direct
mechanism boundaries against papers, publisher records, official project
pages, author repositories, and vendor documentation.  Search-result snippets,
DBLP, and Crossref were useful for discovery and version deduplication but are
not evidence for the mechanism judgments below.  A missing artifact means “no
public artifact was located in the checked primary source,” not that no
artifact exists.

`exact-semantics` below means no deliberate pruning/truncation changes the
logical result; ordinary floating-point roundoff still applies.  `approximate`
means that a prediction or truncation may change the result.  `cost-only`
authority may select a schedule, backend, prefetch, or verification order, but
may not declare an amplitude zero.

## System identity disposition — 2026-07-28

The single manuscript and public research-system name are **OrbitScale**.
**OrbitSparse** denotes the packed exact local GPU engine within OrbitScale,
not a second system or paper.  The earlier candidate public name `sparseQ`
remains an immutable `KILL` because of the SparQ/SparQSim collisions recorded
below; that rename action is now **closed by selection of OrbitScale**.
Lower-case `sparseq` may remain in historical repository paths, C++ namespaces,
and schema identifiers solely for artifact compatibility and does not denote
the public system.

This entry records the manuscript identity decision without rewriting the
dated search log or collision evidence.  The bounded literature audit is not
legal, trademark, package, or domain clearance; such release checks do not
reopen the resolved paper identity or authorize a novelty claim.

Four denominators are kept disjoint throughout this ledger:

- `state sparsity` is the support of the runtime vector
  \(\{i:\psi_i\ne0\}\);
- `operator sparsity` is the zero/regular structure of a gate or expanded
  unitary and does not imply state sparsity;
- `source-model pruning quality` compares a pruned neural model with the dense
  model from which it was derived, whereas `execution exactness` asks whether
  hardware computes the represented pruned model correctly; and
- OrbitScale's approximation contract uses squared normalized state fidelity
  \(F=|\langle\hat{\psi}|\hat{\phi}\rangle|^2\).  Retained mass, task accuracy,
  pointwise error, and unsquared overlap must not be relabeled as \(F\).

## Audit protocol and search log

| Pass | Sources checked | Reproducible query family | Cutoff/result |
|---|---|---|---|
| Local seed extraction | `plan.md`, `paper/references.bib`, and related-work text | exact titles, DOI/arXiv IDs, project names, and aliases listed below | 2026-07-23; initial registry contained 14 canonical research works plus one vendor baseline |
| ACM | ACM Digital Library publisher records and DOI redirects | `"qblaze"`, `"Leveraging State Sparsity"`, `"SCNN"`, `"Tracking Affine Subspace"` plus exact DOI | records resolved; ACM curl access returns 403, so browser-visible publisher records or author PDFs were used |
| IEEE | IEEE Xplore records and DOI redirects | `"Q-GPU"`, `"SnaPEA"`, `"SparseNN"`, `"PredLM"` plus exact DOI | DOI targets resolved to documents 9773245, 8416863, 8342010, and 11506421 |
| Publisher/author copies | Wiley/ETRI and author-hosted PDFs | exact title plus author name and DOI | QPlayer, SnaPEA, and Q-GPU full texts checked |
| arXiv | arXiv abstract, version history, PDF, and source links | `sparse state vector`, `phase polynomial`, `Pauli frame sparse`, `near-Clifford active state`, exact arXiv IDs | current versions recorded below |
| Official artifacts | paper-linked project sites and author/organization GitHub repositories | exact paper title/project name plus `code`, `artifact`, `repository` | live URLs and repository refs recorded below |
| Vendor baseline | NVIDIA cuQuantum 26.03.2 documentation and official sample repository | `cuStateVec generalized permutation matrix controls Ex` | API semantics and v26.03.2 sample tag verified |
| 2026-07-23 ML activation delta | IEEE/ISCA, CVF, ECVA, and arXiv primary pages or author papers | `Cnvlutin`, `SeerNet feature-map sparsity`, `Mixture-of-Rookies zero activation`, `ZAP zero-valued activations` | four canonical ML works added; known-zero execution, proof-bound early termination, and approximate semantic prediction are kept separate |
| 2026-07-23 simulator delta | arXiv, ACM/IEEE/Nature DOI records, author PDFs, and official repositories | exact titles and aliases for `sparse truncated state vector`, `VQCSim`, `Qrack`, `BQSim`, `BASS`, `GraFeyn`, `phase2`, `quEStab` | eight simulator works added; state vs. operator sparsity and exact vs. approximate modes classified where accessible primary text permits |
| 2026-07-23 scope/patent delta | institutional/publisher records, ScaleQsim repository, and patent publications | `SnuQS storage`, `ScaleQsim exascale`, `WO2023177846A1`, `US20240320532A1` | two scope baselines and two patent disclosures added; registry now has 28 research works, one vendor baseline, and two separately counted patent disclosures |
| 2026-07-23 predictor/name-collision delta | arXiv, ACL Anthology, ACS, and official GitHub repositories | `"PowerInfer" activation predictor`, `"ProSparse" activation predictor`, `"Activation Sparsity Opportunities" prediction prefetch`, `"SparQ" sparse quantum simulator code`, `"SparQ" sparse quantum state analysis` | three ML policy works, SparQSim, and the earlier SparQ chemistry-analysis tool added; registry now has 33 research works. At that date, `sparseQ` was recorded as a provisional internal name because both names predate this project; the candidate was later killed and closed by the OrbitScale selection recorded above |
| 2026-07-23 closest-work one-step snowball | qblaze/Q-GPU/SparQSim full texts and backward references; exact-title/DOI/arXiv citing queries; author/project artifacts | `"qblaze: An Efficient and Scalable Sparse Quantum Simulator"`, `"Q-GPU: A Recipe of Optimizations" sparse`, `"Full State Quantum Circuit Simulation Beyond Memory Limit"`, `"SparQSim"`, `"quantum" GPU "block-sparse" state vector compaction`, `"quantum circuit simulator" GPU compact nonzero amplitudes exact`, `"nonzero witness" quantum state vector`, `"phase frame" sparse quantum simulator`, `"affine phase" sparse quantum simulator GPU` | Added Sparse Simulation of VQE Circuits, SWCS, Atlas, and Q-GPU's direct storage-oriented successor QDAO. qblaze's checked backward references led to already-registered Jaques--Häner/GraFeyn; the checked exact-title citing queries exposed no additional primary work with the two `OPEN` mechanisms. This is one bounded step, not a complete citation-index census. |
| 2026-07-23 backend/ML metric delta | arXiv abstract/version pages and full PDFs; exact-title/author artifact queries | `"GPU-Accelerated Quantum Simulation: Empirical Backend Selection" source code`, `"ReLU^2 Wins" GitHub code` | Added one unreviewed runtime-backend-selection preprint and ReLU\(^{2}\)'s sparsity/performance--predictivity--hardware-affinity framework. Neither checked primary page links public code; the former says code/data are available upon reasonable request and therefore is not yet a reproducible performance denominator. |
| 2026-07-23 patent family/CPC step | publication families, claims, CPC fields, backward citations, and cited-by links around WO2023177846A1 and US20240320532A1 | `site:patents.google.com/patent G06N10/80 quantum simulator sparse state vector GPU`, `G06N10/80 "zero" "state vector" quantum simulation`, `G06N10/20 sparsity quantum circuit simulator`, `"non-zero amplitudes" quantum circuit simulation GPU` | Corrected Q-GPU to include pending U.S. national publication US20250200419A1 and added its examiner-citing CN119005352A/B multi-GPU family. US20240320532A1 had examiner non-patent references but no displayed patent-citation/cited-by family; US20240160979A1 was screened as resource-predicted circuit cutting, not state sparsity. No checked claim disclosed the two `OPEN` GPU publication/frame mechanisms. |
| 2026-07-26 sparse-AI architecture delta | IEEE/ACM DOI records, official arXiv pages, ACM papers, author manuscripts, and institutional publication records | exact titles/DOIs for `EIE`, `Gist`, `cDMA`, `NullHop`, `SparTen`, `ExTensor`, `Sparse Tensor Core`, `SIGMA`, `SpArch`, `GAMMA`, and `Spartan` | Eleven canonical works added. Known-zero execution, lifetime compression, sparse intersection/merge scheduling, deliberate pruning, semantic approximation, and floating-point bitwise reproducibility are now separate axes. None gives a ReLU-style predictor exact quantum skip authority. |
| 2026-07-26 reordering delta | IEEE publisher record and author publication page | exact title/DOI for `Adapting In Situ Accelerators for Sparsity with Granular Matrix Reordering` | GMR added as a lossless represented-matrix row/column permutation precedent. It transfers preprocessing/net-cost and utilization accounting, not exact quantum state-zero authority. |
| 2026-07-26 accuracy/reordering delta | ACM/IEEE publisher metadata, official conference programs, institutional/author publication pages, arXiv abstracts/full texts, and source bundles | exact title/DOI/arXiv for `SparseInfer`, `Grasp`, `oFFN`, `Amplitude-Aware Lossy Compression`, `Full-State ... Data Compression`, `Approximate ... Sparse Tensors`, and `Maestro` | Seven works added. oFFN full text and artifact were not publicly reachable in this environment, so only publisher/official-program/institutional claims are recorded. Squared overlap, unsquared overlap, retained mass, task quality, and backend acceptance are explicitly non-interchangeable. |
| 2026-07-26 recent sparse-layout delta | official arXiv abstract/HTML/source pages and linked artifact metadata | exact arXiv IDs for `R-Sparse`, `WiSparse`, `SVD Contextual Sparsity Predictors`, and `Accelerating GPU Inference ... Moderately Unstructured Sparse Weight Matrices` | Four works added. Sensitivity-aware allocation, calibrated contextual prediction, regular-core/irregular-residual execution, and moderate-density crossover are cost/design precedents; all state/model pruning remains approximate relative to the original dense model. |
| 2026-07-26 contextual/threshold/rotation delta | PMLR, official arXiv pages, OpenReview metadata, and paper-linked repositories | exact titles/IDs for `Deja Vu`, `ShadowLLM`, `CATS`, `TEAL`, `WINA`, and `La RoSA` | Six works added. Layerwise/early prediction, global-vs-local allocation, thresholding, weight-aware saliency, and rotation-before-top-\(k\) are separate approximate mechanisms. For unitary gates, weight-column-norm saliency collapses to amplitude magnitude; prediction remains cost-only and deletion remains measured-mass authority. |
| 2026-07-26 state/operator and reordering delta | IEEE and Wiley publisher records, official arXiv full text, Crossref metadata, and the Wiley correction notice | exact titles/DOIs for `Accelerating Sparse Deep Learning via Multi-Layer Tensor Reordering and Partitioning`, `Mera`, and `Accelerating Quantum Circuit Simulations with Data Compression`/BlkQSim; correction DOI `10.1002/qute.70257` | Three canonical works added. Multi-layer sparse-weight reordering, compressed gate-operator structure, and compressed/tiered state-block scheduling are distinct mechanisms. The BlkQSim correction replaces introductory Fig. 1 and is part of the same canonical work, not a fourth novelty record. |
| 2026-07-26 manuscript-facing reconciliation | local ScaleQsim/AURORA paper sources and writing manual; official QCE/arXiv records for Qrack, Sparse VQE, Hyperion, and ReLU\(^{2}\) Wins | map `known zero`, `proof/prediction`, `reordering`, `compaction/switching`, `exact sparse quantum`, and `budgeted quantum` into a compact introduction table and category-first related work | No registry-count change. The paper cites a representative subset under the 12-page limit; this ledger remains the full bounded audit. Qrack exact/approximate modes, Hyperion's exact sparse core/approximate SV--MPS path, and Sparse VQE's exact/cutoff regimes remain disjoint. |
| 2026-07-26 N:M and dense-locality refresh | official arXiv abstract/version pages and linked artifact metadata | exact IDs `2607.12505`, `2605.15098`, and recheck of `2604.03816` | Added Euro-Par 2026 Realizable N:M and the integrated-GPU cache-locality study; the empirical backend-selection preprint was already registered. Micro-dense Tensor-Core alignment plus layer-wise latency-budgeted sparsity search is an execution/search precedent, not exact-zero authority. State partitioning for cache locality and empirical fusion/backend/precision selection are dense baselines whose gains must remain separate from sparse-state byte avoidance. The oFFN ACM ePDF remained access-controlled, so no new unverified oFFN detail was inferred. |
| 2026-07-26 activation N:M refresh | official arXiv full text, ICLR workshop program, and ACL Anthology paper/BibTeX | exact titles/IDs `2503.16672` and `2026.acl-industry.17` | Added intrinsic Squared-ReLU 2:4 activation execution and the ACL 2026 post-training 2:4/4:8/8:16/16:32 activation study. They motivate natural-zero-first packing, regular-core/residual execution, and an explicit accuracy--structure sweep. Dropping a nonzero to satisfy N:M remains approximate and supplies no exact quantum authority. |
| 2026-07-26 portfolio/budget/reordering refresh | ACL Anthology, PMLR, NeurIPS proceedings, IEEE/ACM DOI records, and the IOP accepted-manuscript record | exact titles/DOIs for `DAWS`, `WAS`, `Sparsing Law`, `MInference`, `SpAtten`, `Lazy Qubit Reordering`, and journal-version `SparQSim` | Six canonical works added and SparQSim's existing record upgraded. The transferable lessons are global versus local budget allocation, pattern portfolios, cascade pruning, and dependency-preserving layout/schedule changes. AI task quality cannot stand in for squared quantum-state fidelity, and lazy dense communication reordering cannot authorize sparse arithmetic omission. |
| 2026-07-27 online-permutation/truncation refresh | ACL Anthology paper/BibTeX and the official arXiv v2 record | exact DOI `10.18653/v1/2026.acl-long.351` and arXiv ID `2510.08518v2` | Added S2O and Randomized Truncation of Quantum States. S2O transfers online importance ordering, indirection-cost accounting, and error-controlled early stopping, but not exact amplitude-zero authority. Deterministic largest-entry truncation is the pure-state fidelity optimum, whereas the randomized result concerns mixtures and trace distance; those contracts remain disjoint. |
| 2026-07-27 neuronal N:M refresh | official arXiv abstract and full text | exact arXiv ID `2602.06183` | Added neuron-level expert grouping, token permutation, 2:4 weight and V:N:M activation sparsity, and mixed sparse/dense training phases. These motivate charged grouping, regular-core/residual execution, and phase-level switching; empirical language-model quality recovery is not a quantum fidelity receipt. |

This pass completed one backward/forward step for the closest named works and
one CPC/family/citation step around the two seed patent disclosures.  It did
not complete snowballing for every registry work, every synonym in every
index, or a comprehensive patent landscape.  Search-index metadata was used
only to discover candidates; mechanism judgments use the primary text.  Patent
translations and bibliographic/legal-status fields are identified as such and
are not a legal opinion.  Those remaining searches are required before a
novelty claim is frozen.

## Canonical work/version registry

The `work_id` is stable within this OrbitScale ledger.  A journal/conference version and its
preprint are one work, not two pieces of novelty evidence.

| work_id | Canonical work and audited version | Deduplication / primary sources |
|---|---|---|
| `ml-cnvlutin-2016` | Cnvlutin, ISCA 2016 | [DOI 10.1109/ISCA.2016.11](https://doi.org/10.1109/ISCA.2016.11); [author PDF](https://people.ece.ubc.ca/aamodt/publications/papers/Cnvlutin.ISCA2016.pdf) |
| `ml-eie-2016` | EIE, ISCA 2016 | [DOI 10.1109/ISCA.2016.30](https://doi.org/10.1109/ISCA.2016.30); [official arXiv:1602.01528v2](https://arxiv.org/abs/1602.01528) |
| `ml-cdma-2017` | Compressing DMA Engine (cDMA), arXiv preprint, 2017 | [official arXiv:1705.01626v1](https://arxiv.org/abs/1705.01626); [NVIDIA Research record](https://research.nvidia.com/publication/2017-05_compressing-dma-engine-leveraging-activation-sparsity-training-deep-neural) |
| `ml-scnn-2017` | SCNN, ISCA 2017 | [DOI 10.1145/3079856.3080254](https://doi.org/10.1145/3079856.3080254); [arXiv:1708.04485v1](https://arxiv.org/abs/1708.04485) is the accessible preprint |
| `ml-gist-2018` | Gist, ISCA 2018 | [DOI 10.1109/ISCA.2018.00070](https://doi.org/10.1109/ISCA.2018.00070); [author PDF](https://www.cs.toronto.edu/~pekhimenko/Papers/ISCA18-Gist.pdf) |
| `ml-snapea-2018` | SnaPEA, ISCA 2018 | [DOI 10.1109/ISCA.2018.00061](https://doi.org/10.1109/ISCA.2018.00061); [author PDF](https://cseweb.ucsd.edu/~vakhlagh/ISCA18-SnaPEA.pdf) |
| `ml-sparsenn-2018` | SparseNN, DATE 2018 | [DOI 10.23919/DATE.2018.8342010](https://doi.org/10.23919/DATE.2018.8342010); [arXiv:1711.01263v1](https://arxiv.org/abs/1711.01263) |
| `ml-nullhop-2019` | NullHop, IEEE TNNLS 30(3), 2019 | [DOI 10.1109/TNNLS.2018.2852335](https://doi.org/10.1109/TNNLS.2018.2852335); [official arXiv:1706.01406](https://arxiv.org/abs/1706.01406) |
| `ml-sparten-2019` | SparTen, MICRO 2019 | [DOI 10.1145/3352460.3358291](https://doi.org/10.1145/3352460.3358291); [author publication record](https://engineering.purdue.edu/~mithuna/pubs.html) |
| `ml-extensor-2019` | ExTensor, MICRO 2019 | [DOI 10.1145/3352460.3358275](https://doi.org/10.1145/3352460.3358275); [NVIDIA Research paper record](https://research.nvidia.com/publication/2019-10_extensor-accelerator-sparse-tensor-algebra) |
| `ml-sparse-tensor-core-2019` | Sparse Tensor Core, MICRO 2019 | [DOI 10.1145/3352460.3358269](https://doi.org/10.1145/3352460.3358269); [NSF-hosted author manuscript](https://par.nsf.gov/servlets/purl/10203997) |
| `ml-seernet-2019` | SeerNet, CVPR 2019 | [CVF primary paper page](https://openaccess.thecvf.com/content_CVPR_2019/html/Cao_SeerNet_Predicting_Convolutional_Neural_Network_Feature-Map_Sparsity_Through_Low-Bit_Quantization_CVPR_2019_paper.html) |
| `ml-zap-2020` | Thanks for Nothing (ZAP), ECCV 2020 | [ECVA proceedings PDF](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123550239.pdf) |
| `ml-sigma-2020` | SIGMA, HPCA 2020 | [DOI 10.1109/HPCA47549.2020.00015](https://doi.org/10.1109/HPCA47549.2020.00015); [author manuscript](https://anands09.github.io/papers/sigma_hpca2020.pdf); [official lab record](https://synergy.ece.gatech.edu/publications/) |
| `ml-gmr-2020` | Granular Matrix Reordering (GMR), IEEE CAL 19(2), 2020 | [DOI 10.1109/LCA.2020.3031907](https://doi.org/10.1109/LCA.2020.3031907); [author paper page](https://bfeinberg.com/papers/cal-2020/) |
| `ml-sparch-2020` | SpArch, HPCA 2020 | [DOI 10.1109/HPCA47549.2020.00030](https://doi.org/10.1109/HPCA47549.2020.00030); [official project and code page](https://www.hanruiwang.com/projects/sparch) |
| `ml-gamma-2021` | GAMMA, ASPLOS 2021 | [DOI 10.1145/3445814.3446702](https://doi.org/10.1145/3445814.3446702); [author PDF](https://people.csail.mit.edu/sanchez/papers/2021.gamma.asplos.pdf) |
| `ml-spartan-2021` | Spartan, IEEE TPDS 32(10), 2021 | [DOI 10.1109/TPDS.2021.3067825](https://doi.org/10.1109/TPDS.2021.3067825); [institutional accepted manuscript](https://eprints.gla.ac.uk/240696/) |
| `ml-mor-2022` | Mixture-of-Rookies, arXiv preprint, 2022 | [arXiv:2202.04990v1](https://arxiv.org/abs/2202.04990) |
| `ml-powerinfer-2023` | PowerInfer, SOSP 2024, pp. 590--606 | [DOI 10.1145/3694715.3695964](https://doi.org/10.1145/3694715.3695964); [arXiv:2312.12456v3](https://arxiv.org/abs/2312.12456); [official repository](https://github.com/SJTU-IPADS/PowerInfer) |
| `ml-dejavu-2023` | Deja Vu, ICML 2023 | [PMLR paper and BibTeX](https://proceedings.mlr.press/v202/liu23am.html); [official repository](https://github.com/FMInference/DejaVu) |
| `ml-shadowllm-2024` | ShadowLLM, EMNLP 2024 | [ACL Anthology paper, DOI 10.18653/v1/2024.emnlp-main.1068](https://aclanthology.org/2024.emnlp-main.1068/); [arXiv:2406.16635v2](https://arxiv.org/abs/2406.16635); [official repository](https://github.com/abdelfattah-lab/shadow_llm/) |
| `ml-minference-2024` | MInference 1.0, NeurIPS 2024 | [official NeurIPS proceedings page](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5dfbe6f5671e82c76841ba687a8a9ecb-Abstract-Conference.html); [DOI 10.52202/079017-1663](https://doi.org/10.52202/079017-1663) |
| `ml-spatten-2021` | SpAtten, HPCA 2021 | [DOI 10.1109/HPCA51647.2021.00018](https://doi.org/10.1109/HPCA51647.2021.00018); [official arXiv:2012.09852](https://arxiv.org/abs/2012.09852) |
| `ml-cats-2024` | CATS, COLM 2024 | [official OpenReview conference paper](https://openreview.net/forum?id=v3w2a7EInO); [arXiv:2404.08763v4](https://arxiv.org/abs/2404.08763); [official repository](https://github.com/ScalingIntelligence/CATS) |
| `ml-teal-2025` | Training-Free Activation Sparsity (TEAL), ICLR 2025 | [arXiv:2408.14690v3](https://arxiv.org/abs/2408.14690) |
| `ml-wina-2025` | WINA, 2025 preprint | [arXiv:2505.19427](https://arxiv.org/abs/2505.19427); [official repository](https://github.com/microsoft/wina) |
| `ml-larosa-2026` | La RoSA, ICML 2025; stable internal ID predates venue correction | [PMLR paper and BibTeX](https://proceedings.mlr.press/v267/liu25cj.html); [arXiv:2507.01299v2](https://arxiv.org/abs/2507.01299) |
| `ml-prosparse-2025` | ProSparse, COLING 2025 | [ACL Anthology paper](https://aclanthology.org/2025.coling-main.180/); [arXiv:2402.13516](https://arxiv.org/abs/2402.13516) |
| `ml-sparseinfer-2025` | SparseInfer, DATE 2025 | [DOI 10.23919/DATE64628.2025.10992997](https://doi.org/10.23919/DATE64628.2025.10992997); [arXiv:2411.12692](https://arxiv.org/abs/2411.12692) |
| `ml-grasp-2025` | Grasp, DAC 2025 | [DOI 10.1109/DAC63849.2025.11132899](https://doi.org/10.1109/DAC63849.2025.11132899); [official DAC presentation](https://62dac.conference-program.com/presentation/?id=RESEARCH2119&sess=sess104) |
| `ml-offn-2026` | oFFN, ASPLOS 2026, Volume 2 | [DOI 10.1145/3779212.3790194](https://doi.org/10.1145/3779212.3790194); [official ASPLOS program](https://www.asplos-conference.org/asplos2026/program/index.html); [author publication page](https://hyang1999.github.io/publications/); [institutional summary](https://cs.sogang.ac.kr/front/cmsboardview.do?bbsConfigFK=1749&pkid=933115&siteId=cs). ACM full text returned access-control errors and no author PDF/artifact was located |
| `ml-was-2025` | Weight-Aware Activation Sparsity (WAS), EMNLP 2025 | [ACL Anthology paper and BibTeX, DOI 10.18653/v1/2025.emnlp-main.57](https://aclanthology.org/2025.emnlp-main.57/) |
| `ml-sparsing-law-2025` | Sparsing Law, ICML 2025 | [PMLR paper and BibTeX](https://proceedings.mlr.press/v267/luo25i.html) |
| `ml-daws-2026` | Dual Activation-Weight Sparsity (DAWS), ACL 2026 | [ACL Anthology paper and BibTeX, DOI 10.18653/v1/2026.acl-long.378](https://aclanthology.org/2026.acl-long.378/) |
| `ml-rsparse-2025` | R-Sparse, ICLR 2025 preprint | [arXiv:2504.19449v1](https://arxiv.org/abs/2504.19449) |
| `ml-wisparse-2026` | WiSparse, arXiv preprint, 2026 | [arXiv:2602.14452v1](https://arxiv.org/abs/2602.14452) |
| `ml-svd-context-2026` | SVD Contextual Sparsity Predictors, arXiv preprint, 2026 | [arXiv:2603.14110v1](https://arxiv.org/abs/2603.14110) |
| `ml-moderate-spmm-2026` | Accelerating GPU Inference of LLMs with Moderately Unstructured Sparse Weight Matrices, 2026 preprint (author comments indicate DAC 2026) | [arXiv:2607.08786v1](https://arxiv.org/abs/2607.08786); an ACM proceedings record and DOI were not independently verified, so the bibliography remains bound to the preprint |
| `ml-activation24-2025` | Accelerating Transformer Inference and Training with 2:4 Activation Sparsity, ICLR Workshop on Sparsity in LLMs, 2025 | [arXiv:2503.16672v1](https://arxiv.org/abs/2503.16672); [official ICLR workshop page](https://iclr.cc/virtual/2025/33527) |
| `ml-flex-activation-nm-2026` | Motivating Next-Gen Accelerators with Flexible N:M Activation Sparsity, ACL 2026 Industry Track | [ACL Anthology paper and BibTeX, DOI 10.18653/v1/2026.acl-industry.17](https://aclanthology.org/2026.acl-industry.17/) |
| `ml-neuron-activation-nm-2026` | To 2:4 Sparsity and Beyond: Neuron-Level Activation Function to Accelerate LLM Pre-Training, 2026 preprint | [arXiv:2602.06183](https://arxiv.org/abs/2602.06183) |
| `ml-realizable-nm-2026` | Realizable N:M Sparse Transformer Inference via Search-Kernel Co-Design, Euro-Par 2026 accepted preprint | [arXiv:2607.12505v2](https://arxiv.org/abs/2607.12505); the official arXiv record links public code and records acceptance at the 32nd Euro-Par |
| `ml-multilayer-reorder-2025` | Accelerating Sparse Deep Learning via Multi-Layer Tensor Reordering and Partitioning, HPEC 2025 | [DOI 10.1109/HPEC67600.2025.11196476](https://doi.org/10.1109/HPEC67600.2025.11196476); IEEE publisher abstract and section outline checked |
| `ml-s2o-2026` | S2O: Early Stopping for Sparse Attention via Online Permutation, ACL 2026 | [ACL Anthology paper and BibTeX, DOI 10.18653/v1/2026.acl-long.351](https://aclanthology.org/2026.acl-long.351/) |
| `ml-activation-opportunities-2024` | Activation Sparsity Opportunities for Compressing General Large Language Models, 2024 preprint | [arXiv:2412.12178v1](https://arxiv.org/abs/2412.12178) |
| `ml-relu2-wins-2024` | ReLU\(^{2}\) Wins, arXiv preprint, 2024 | [arXiv:2402.03804v1](https://arxiv.org/abs/2402.03804) |
| `ml-predlm-2026` | PredLM, IEEE TCAS-II 73(6), 2026 | [DOI 10.1109/TCSII.2026.3690531](https://doi.org/10.1109/TCSII.2026.3690531), resolving to [IEEE document 11506421](https://ieeexplore.ieee.org/document/11506421/) |
| `q-jaques-haner-2022` | Jaques--Häner, ACM TQC 3(3), 2022 | [DOI 10.1145/3491248](https://doi.org/10.1145/3491248); [arXiv:2105.01533v1](https://arxiv.org/abs/2105.01533) |
| `q-qplayer-2023` | QPlayer, ETRI Journal 45, 2023 | [DOI 10.4218/etrij.2021-0442](https://doi.org/10.4218/etrij.2021-0442); [ETRI PDF](https://ksp.etri.re.kr/ksp/article/file/65480.pdf) |
| `q-qgpu-2022` | Q-GPU, HPCA 2022 | [DOI 10.1109/HPCA53966.2022.00059](https://doi.org/10.1109/HPCA53966.2022.00059); [author PDF](https://zhaoyilun.org/publication/zhao-2022-qgpu/zhao-2022-qgpu.pdf) |
| `q-mera-2024` | Mera, ICCD 2024, pp. 525--533 | [DOI 10.1109/ICCD63220.2024.00087](https://doi.org/10.1109/ICCD63220.2024.00087); [arXiv:2411.15332v1](https://arxiv.org/abs/2411.15332) |
| `q-qblaze-2025` | qblaze, OOPSLA 2025 | [DOI 10.1145/3763066](https://doi.org/10.1145/3763066); [paper PDF](https://qblaze.org/oopsla2025.pdf); [official project](https://qblaze.org/); paper-linked [Zenodo archive 16929865](https://doi.org/10.5281/zenodo.16929865) and [archive 16925511](https://doi.org/10.5281/zenodo.16925511) |
| `q-lazy-qubit-reorder-2025` | Lazy Qubit Reordering, ACM TQC 6(4), 2025 | [DOI 10.1145/3748261](https://doi.org/10.1145/3748261); [official arXiv:2410.04252](https://arxiv.org/abs/2410.04252) |
| `q-diaq-2024` | DiaQ, arXiv preprint, 2024 | [arXiv:2405.01250v1](https://arxiv.org/abs/2405.01250) |
| `q-phasepoly-2026` | Deger et al. plus the released PhasePoly.jl backend, 2026 | [arXiv:2607.08396v1](https://arxiv.org/abs/2607.08396); this is distinct from the unrelated optimizer also named PhasePoly |
| `q-hyperion-2026` | Hyperion, arXiv preprint, 2026 | [arXiv:2604.01176v1](https://arxiv.org/abs/2604.01176) |
| `q-clifft-2026` | Clifft, arXiv preprint, 2026 | [arXiv:2604.27058v2](https://arxiv.org/abs/2604.27058) |
| `q-pfsr-2026` | Pauli Frame Sparse Representation, arXiv preprint, 2026 | [arXiv:2603.14670v2](https://arxiv.org/abs/2603.14670) |
| `q-affine-tracker-2026` | Affine-subspace tracker, ACM TQC, accepted 2026 | [DOI 10.1145/3815191](https://doi.org/10.1145/3815191) |
| `q-sparq-analysis-2025` | SparQ sparse-wave-function analysis, J. Phys. Chem. A 129(37), 2025 | [DOI 10.1021/acs.jpca.5c02137](https://doi.org/10.1021/acs.jpca.5c02137); [arXiv:2408.02631v1](https://arxiv.org/abs/2408.02631) |
| `q-sparqsim-2025` | SparQSim, Chinese Physics B, accepted manuscript online 2026 | [IOP record, DOI 10.1088/1674-1056/ae43ce](https://iopscience.iop.org/article/10.1088/1674-1056/ae43ce); [arXiv:2503.15118v2](https://arxiv.org/abs/2503.15118); [official QRAM-Simulator/PySparQ repository](https://github.com/IAI-USTC-Quantum/QRAM-Simulator), tag `v0.1.1` at dereferenced commit `07ca191b6792b9112ba75864d42c2d30f9b64dc5`; [PySparQ 0.1.1](https://pypi.org/project/pysparq/0.1.1/) released 2026-05-01 |
| `q-sparse-vqe-2024` | Sparse Simulation of VQE Circuits, arXiv preprint, 2024/2025 | [arXiv:2404.10047v2](https://arxiv.org/abs/2404.10047) |
| `q-swcs-2025` | Large-scale sparse wavefunction circuit simulator for applications with the variational quantum eigensolver, JCP 162, 074114, 2025 | [DOI 10.1063/5.0251601](https://doi.org/10.1063/5.0251601); [arXiv:2301.05726v1](https://arxiv.org/abs/2301.05726) |
| `q-ferreira-sparse-2026` | A Sparse and Truncated State Vector Simulator for Peaked Circuits, arXiv preprint, 2026 | [arXiv:2607.07816v1](https://arxiv.org/abs/2607.07816) |
| `q-vqcsim-2026` | VQCSim, ICCAD 2026 accepted preprint | [arXiv:2607.11985v2](https://arxiv.org/abs/2607.11985) |
| `q-empirical-backend-2026` | GPU-Accelerated Quantum Simulation: Empirical Backend Selection, Gate Fusion, and Adaptive Precision, arXiv preprint, 2026 | [arXiv:2604.03816v1](https://arxiv.org/abs/2604.03816) |
| `q-integrated-cache-2026` | Accelerating State-Vector Quantum Simulation on Integrated GPUs via Cache Locality Optimization: A Cross-Architecture Evaluation, arXiv preprint, 2026 | [arXiv:2605.15098v1](https://arxiv.org/abs/2605.15098) |
| `q-qrack-2023` | Qrack, QCE 2023 | [arXiv:2304.14969v2](https://arxiv.org/abs/2304.14969); [official repository](https://github.com/unitaryfund/qrack) |
| `q-bqsim-2025` | BQSim, ASPLOS 2025 | [DOI 10.1145/3676641.3715984](https://doi.org/10.1145/3676641.3715984); [author PDF](https://tsung-wei-huang.github.io/papers/2025-asplos.pdf); [official artifact](https://github.com/IDEA-CUHK/BQSim) |
| `q-bass-2026` | Basis-Adaptive Sparse-State Simulation (BASS), arXiv preprint, 2026 | [arXiv:2605.27285v1](https://arxiv.org/abs/2605.27285) |
| `q-randomized-truncation-2025` | Randomized truncation of quantum states, arXiv preprint, 2025; audited revision v2, 2026 | [arXiv:2510.08518v2](https://arxiv.org/abs/2510.08518v2) |
| `q-aalc-2018` | Amplitude-Aware Lossy Compression, DRBSD-4 preprint, 2018 | [arXiv:1811.05140v3](https://arxiv.org/abs/1811.05140) |
| `q-fullstate-compression-2019` | Full-State Quantum Circuit Simulation by Using Data Compression, SC 2019 | [DOI 10.1145/3295500.3356155](https://doi.org/10.1145/3295500.3356155); [arXiv:1911.04034v2](https://arxiv.org/abs/1911.04034) |
| `q-blkqsim-2025` | Accelerating Quantum Circuit Simulations with Data Compression (BlkQSim/HyQSim), Advanced Quantum Technologies 8(10), e2500223, 2025 | [DOI 10.1002/qute.202500223](https://doi.org/10.1002/qute.202500223); publisher [correction DOI 10.1002/qute.70257](https://doi.org/10.1002/qute.70257) replaces introductory Fig. 1 and does not define a separate mechanism |
| `q-trusts-2026` | Approximate simulation of complex quantum circuits using sparse tensors, arXiv preprint, 2026 | [arXiv:2602.04011v1](https://arxiv.org/abs/2602.04011), including linked source and result bundle |
| `q-maestro-2025` | Maestro, arXiv preprint, 2025 | [arXiv:2512.04216v1](https://arxiv.org/abs/2512.04216) |
| `q-grafeyn-2024` | GraFeyn, IEEE QCE 2024 | [DOI 10.1109/QCE60285.2024.00132](https://doi.org/10.1109/QCE60285.2024.00132); [author PDF](https://www.cs.cmu.edu/~swestric/24/qce24-grafeyn.pdf) |
| `q-phase2-2026` | phase2, Communications AI & Computing, 2026 | [DOI 10.1038/s44488-026-00002-2](https://doi.org/10.1038/s44488-026-00002-2); [publisher article](https://www.nature.com/articles/s44488-026-00002-2) |
| `q-questab-2026` | quEStab, ICS 2026 | [DOI 10.1145/3797905.3816723](https://doi.org/10.1145/3797905.3816723) |
| `scope-qdao-2023` | QDAO: Full State Quantum Circuit Simulation Beyond Memory Limit, ICCAD 2023 | [DOI 10.1109/ICCAD57390.2023.10323666](https://doi.org/10.1109/ICCAD57390.2023.10323666); [author PDF](https://zhaoyilun.org/publication/zhao-2023-qdao/zhao-2023-qdao.pdf); [official repository](https://github.com/Zhaoyilunnn/qdao), tag `v0.1.0` at commit `fd2dc544301fe0c67ef1b77b40ba926c03b055e6` |
| `scope-snuqs-2022` | SnuQS, ICS 2022 | [DOI 10.1145/3524059.3532375](https://doi.org/10.1145/3524059.3532375); [institutional publication record](https://snu.elsevierpure.com/en/publications/snuqs-scaling-quantum-circuit-simulation-using-storage-devices/) |
| `scope-scaleqsim-2025` | ScaleQsim, ACM TACO 2025 | [DOI 10.1145/3771577](https://doi.org/10.1145/3771577); [author manuscript](https://scholarworks.bwise.kr/cau/bitstream/2019.sw.cau/89933/1/ScaleQsim%20Highly%20Scalable%20Quantum%20Circuit%20Simulation%20Framework%20for%20Exascale%20HPC%20Systems.pdf); [official repository](https://github.com/Bigdata-HPC-Lab/ScaleQsim) |
| `scope-atlas-2024` | Atlas: Hierarchical Partitioning for Quantum Circuit Simulation on GPUs, SC24 extended version | [arXiv:2408.09055v2](https://arxiv.org/abs/2408.09055); [official repository](https://github.com/quantum-compiler/atlas); [SC24 artifact DOI 10.5281/zenodo.12588145](https://doi.org/10.5281/zenodo.12588145) |
| `patent-qgpu-2023` | GPU quantum-circuit simulation optimization patent family, WO2023177846A1 / US20250200419A1 | [WO publication](https://patents.google.com/patent/WO2023177846A1/en); [U.S. national publication](https://patents.google.com/patent/US20250200419A1/en); priority 2022-03-18 |
| `patent-sparsity-knitting-2024` | State-vector sparsity approximation for circuit knitting patent publication, US20240320532A1 | [full publication record](https://patents.google.com/patent/US20240320532A1/en); filed 2023-03-20, publication 2024-09-26 |
| `patent-multigpu-split-2024` | Dynamic split-qubit planning for multi-GPU state-vector simulation patent family, CN119005352A/B | [published application](https://patents.google.com/patent/CN119005352A/en), 2024-11-22; [grant](https://patents.google.com/patent/CN119005352B/en), 2026-01-06 |
| `vendor-custatevec-26.03.2` | NVIDIA cuStateVec 26.03.2 | [official API](https://docs.nvidia.com/cuda/cuquantum/26.03.2/custatevec/api-reference/custatevec/index.html) |

## Mechanism ledger

| work_id | Exact vs. approximate | CPU/GPU | State/operator representation | Mechanism and prediction authority | Baseline/code availability | Verification status |
|---|---|---|---|---|---|---|
| `ml-cnvlutin-2016` | exact when skipping encoded zero-valued operands; optional threshold broadening is approximate and must be reported separately | custom DNN accelerator | dense logical activations encoded and scheduled so ineffectual values do not occupy multiplier work | Detects values already known to be zero and skips their multiplications; **no learned prediction and no need to infer a future ReLU output** in the lossless mode | No public implementation linked by the checked author paper | `primary-fulltext+doi-live` |
| `ml-eie-2016` | exact execution of an already pruned/quantized model; pruning and quantization change the source dense model | custom DNN inference accelerator | relative-index compressed sparse weights, weight sharing, and sparse ReLU activations | Skips stored zeros and inactive input columns in compressed sparse matrix--vector multiplication; **does not predict a future zero** | No paper-matched implementation linked by the checked primary pages | `primary-fulltext+doi+arxiv-live` |
| `ml-cdma-2017` | lossless zero-value compression for the represented activation stream | proposed GPU DMA/memory-controller extension | zero-mask plus packed nonzero activation payload during GPU--CPU offload | Compresses and decompresses already-produced activation maps on the transfer path; **storage/traffic suppression, not semantic zero creation** | Paper presents a Caffe-based model rather than a public hardware artifact | `primary-fulltext+arxiv+nvidia-record-live` |
| `ml-scnn-2017` | exact with respect to already-zero weights/activations | custom accelerator model | compressed sparse weights and ReLU activations | Known-zero compressed dataflow avoids transfer, storage, and multiply; **no predictor authority** | No public code linked by the checked paper/preprint | `primary-abstract+paper-link-live` |
| `ml-gist-2018` | two layer-specific encodings are lossless; its aggressive mode is lossy, while the evaluated training-accuracy contract is empirical | GPU DNN training software/framework study | encoded feature maps retained between forward and backward uses | Reduces lifetime memory with layer-aware encoding and delayed decode; **encoding a known intermediate is distinct from predicting its future values** | No immutable paper-matched artifact frozen in this pass | `primary-fulltext+doi-live` |
| `ml-snapea-2018` | exact mode and approximate predictive mode are separate | custom accelerator model | reordered convolution weights, partial sums, ReLU output | Exact sign-bound can terminate a convolution with proof authority; predictive threshold may speculate and change classification accuracy, so **only the predictive mode is approximate** | No public code linked by the checked author PDF | `primary-fulltext+doi-live` |
| `ml-sparsenn-2018` | approximate learned prediction with reported negligible accuracy loss | custom accelerator model | sparse input/output activations and distributed PE memories | Lightweight learned output-sparsity predictor can avoid output work; **predictor can affect model output** | No public code linked by the checked preprint | `primary-abstract+doi-live` |
| `ml-nullhop-2019` | exact with respect to already-zero feature-map values | FPGA prototype and synthesized ASIC model | sparsity map plus packed nonzero feature-map values | Decodes known nonzeros to avoid zero activation storage, transfer, and MAC work; **no future-zero predictor** | Primary paper reports an FPGA implementation; no immutable source ref frozen in this pass | `primary-fulltext+doi+arxiv-live` |
| `ml-sparten-2019` | exact execution of supplied sparse weights and activations | FPGA-evaluated custom CNN accelerator | native two-sided sparse streams and inner-join metadata | Matches nonzero coordinates and load-balances filters; directly motivates charging join and imbalance overhead, but **the product-zero law is not a unitary-orbit certificate** | No paper-matched public RTL ref frozen in this pass | `primary-paper+doi+author-record-live` |
| `ml-extensor-2019` | exact sparse tensor algebra for supplied tensors | custom sparse tensor accelerator model | hierarchical compressed tensor fibers and coordinate intersections | Eliminates products through hierarchical nonzero intersection and coordinates data fetch; **metadata intersection is transferable, arithmetic annihilation is not** | NVIDIA Research hosts the published manuscript; no executable artifact frozen in this pass | `primary-fulltext+doi+nvidia-record-live` |
| `ml-sparse-tensor-core-2019` | pruning defines an approximate model transformation whose post-pruning execution is numerically faithful to that model | proposed GPU Tensor Core extensions | vector-wise structured sparse neural-network weights | Co-designs pruning structure, decoder, instructions, and Tensor Core datapath; **sparsity creation and sparse execution are separate contracts** | No paper-matched public simulator/RTL ref frozen in this pass | `primary-fulltext+doi-live` |
| `ml-seernet-2019` | approximate learned mask with reported model-accuracy loss | CPU software prototype in the checked paper | low-bit shadow convolution predicts a binary output feature-map mask; full precision computes predicted nonzeros | The shadow model has **semantic skip authority** over predicted-zero CNN outputs; reported prediction accuracy does not make it an exact certificate | No public implementation linked by the checked CVF paper | `primary-fulltext+cvf-live` |
| `ml-zap-2020` | approximate, with a tunable prediction/accuracy tradeoff | accelerator-oriented CNN method | a computed portion of an output map feeds a lightweight convolutional predictor for the remaining positions | Spatially correlated neighboring activations predict which remaining ReLU outputs to omit; **prediction may change model output** | No public implementation linked by the checked ECVA paper | `primary-fulltext+proceedings-live` |
| `ml-sigma-2020` | exact sparse/irregular GEMM for the supplied operands; DNN sparsification is a separate model-level choice | custom DNN-training accelerator model | bitmap-based sparse fibers plus a flexible distribution/reduction interconnect | Maintains utilization across irregular GEMM shapes and densities; **routing and reduction policy do not establish a quantum state zero** | No paper-matched public artifact frozen in this pass | `primary-fulltext+doi-live` |
| `ml-gmr-2020` | exact execution of the already-pruned represented matrix; pruning is an upstream model transformation | resistive-crossbar DNN accelerator model | offline row/column permutations cluster nonzeros so fewer crossbars are energized | Transfers lossless permutation, utilization, preprocessing, and inverse-map accounting. A consistent quantum wire/index permutation can be exact, but a tiny gate matrix is not the object to reorder and GMR supplies **no runtime amplitude-zero authority** | Author page provides the publication metadata and paper link; no runnable paper-matched artifact was located | `primary-fulltext+doi+author-record-live` |
| `ml-sparch-2020` | exact SpGEMM for supplied sparse matrices | custom accelerator model | condensed outer-product partial matrices plus streaming multiway merge | Optimizes input/output locality, partial-product merge, and prefetch; these are direct metadata/data-motion precedents, **not amplitude prediction** | Official project links paper and code; pin and validate a paper-matched ref before baseline use | `primary-fulltext+doi+official-project-live-unpinned` |
| `ml-gamma-2021` | exact SpGEMM for supplied sparse matrices | custom accelerator model | CSR sparse fibers, high-radix mergers, and explicitly decoupled storage | Uses dynamic scheduling and concurrent row merges to tolerate irregular reuse; transferable lesson is to measure merge/queue traffic and imbalance | No paper-matched executable artifact frozen in this pass | `primary-fulltext+doi-live` |
| `ml-spartan-2021` | zero selection uses observed activations, but the evaluated ELLPACK-DIB path converts FP32 activation payload to FP16 and back; the payload path is mixed-precision with empirical numerical tolerance, not bitwise exact | GPU hardware/software proposal | sparsity monitor, tile-based sparse GEMM, dynamic dense-to-sparse compaction, and FP16 value/16-bit index bundles | Measures runtime density and dispatches compact sparse tiles while accounting for profiling/conversion overhead; closest ML precedent for sparse/dense crossover, but **not exact unitary skip authority** | Institutional accepted manuscript is public; no runnable paper-matched GPU artifact frozen in this pass | `primary-fulltext+doi+institutional-record-live` |
| `ml-mor-2022` | approximate speculative prediction | custom DNN accelerator | one-bit and eight-bit dot-product correlation plus clusters of neurons that tend to zero together | Predicts a ReLU result as zero and skips its full computation; **the speculation has semantic authority in the evaluated DNN mode** | No paper-linked public implementation located | `primary-abstract+preprint-live` |
| `ml-powerinfer-2023` | empirical source-model quality; activation-prediction errors do not provide a mathematical exactness guarantee | heterogeneous CPU--GPU LLM serving | hot neurons are GPU-resident; input-conditioned activation prediction and neuron-aware sparse operators route remaining work | Transfers asynchronous prediction, heterogeneous placement, and predictor-overhead accounting. It supplies **no exact quantum amplitude-zero authority** | [Official PowerInfer repository](https://github.com/SJTU-IPADS/PowerInfer) is public; freeze a paper-matched tag/commit before baseline use | `primary-published-fulltext+doi+official-code-live-unpinned` |
| `ml-dejavu-2023` | approximate contextual masks under empirical model-quality evaluation | GPU LLM inference | one low-cost predictor per layer plus asynchronous hardware-aware execution | Predicts input-dependent attention/MLP activity and overlaps prediction with inference; transfers predictor-latency and async-policy accounting, **not exact deletion authority** | Paper-linked public repository is live; pin a paper-matched ref before baseline use | `primary-published-fulltext+pmlr+official-code-live-unpinned` |
| `ml-shadowllm-2024` | approximate contextual masks under empirical model-quality evaluation | GPU LLM inference | early shadow predictor, alternative importance measures, and global/per-layer sparsity allocation | Transfers early-vs-layerwise prediction and global-vs-local budget ablations. A predicted mask may change dense-model output and cannot publish an exact quantum zero | Paper-linked public repository is live without a release | `primary-published-fulltext+acl+arxiv+official-code-live-unpinned` |
| `ml-cats-2024` | approximate relative to the base activation function | GPU LLM inference | context-aware nonlinear threshold creates output activation sparsity | Thresholding creates zeros and reports downstream task quality; it is an approximate policy baseline, not a unitary analogue | Official COLM paper and public repository are live; no immutable artifact frozen in this pass | `primary-published-fulltext+openreview+arxiv+official-code-live-unpinned` |
| `ml-teal-2025` | approximate magnitude truncation under model-quality evaluation | GPU LLM inference | training-free hidden-state magnitude threshold plus sparse kernels | Supplies a fixed-threshold/magnitude baseline and demonstrates that realized sparsity must be paired with kernel wall time; **no exact semantic authority** | Public arXiv full text/source | `primary-fulltext+arxiv-live` |
| `ml-wina-2025` | approximate activation selection under empirical task quality | GPU LLM inference | activation magnitude multiplied by the next weight matrix's column norm | Supplies weight-aware saliency. For a unitary gate every column norm is one, so the direct quantum transfer collapses to amplitude magnitude and must be killed if it differs only cosmetically | Public arXiv full text and official repository | `primary-fulltext+arxiv+official-code-live-unpinned` |
| `ml-larosa-2026` | approximate rotation plus top-\(k\) activation selection | LLM inference evaluation | layerwise orthogonal activation rotation followed by top-\(k\) | Direct AI analogue for rotation-before-truncation; the quantum path must charge basis/gate conjugation and retain a fidelity ledger | PMLR paper and arXiv full text/source are public; no immutable artifact frozen in this pass | `primary-published-fulltext+pmlr+arxiv-live` |
| `ml-prosparse-2025` | model sparsification and predictor-based acceleration are approximate with respect to the original dense model; accuracy/recall are empirical | GPU/CPU LLM inference evaluation | ReLU substitution, progressive sparsity regularization, and shifted activation thresholds create predictable activation sparsity | Separates accurate sparse kernels from approximate predictor-based execution and reports activation recall/predicted sparsity. This reinforces that learned prediction may tune **cost policy only** in OrbitScale | Public model/predictor artifacts are linked from the paper ecosystem, but no immutable paper artifact was frozen in this pass | `primary-fulltext+acl+arxiv-live` |
| `ml-sparseinfer-2025` | approximate semantic skip; sign prediction can misclassify a nonzero ReLU output and the conservativeness parameter trades skipping for task accuracy | Jetson AGX Orin GPU | packed input/weight sign bits plus predicted/observed activation masks | XOR/popcount sign prediction can return an entire output row before weight loads/MACs. The reusable lesson is cheap shadow metadata and explicit predictor overhead; **prediction alone has no exact quantum deletion authority** | Public preprint; no paper-matched code ref frozen in this pass | `primary-fulltext+doi+arxiv-live` |
| `ml-grasp-2025` | approximate semantic prediction under empirical model-quality evaluation | GPU LLM inference | training-free magnitude groups and outlier-aware activation prediction | Groups vector values by distribution and accounts for statistical outliers to increase useful skipping. Transfers as a grouped cost/layout proposal, not a complex-unitary zero proof | Official DAC program and DOI are live; full paper/artifact was not frozen in this pass | `primary-official-program+publisher-metadata-live` |
| `ml-offn-2026` | official summaries report empirical model quality; a formal exact-zero or error-floor proof was not verified | GPU LLM inference | static FFN weight reordering based on output-neuron activation frequency and outlier occurrence, with similar-sparsity/outlier grouping | Establishes offline layout regularization. The accessible primary sources do **not** establish a dynamic density switch or hot/cold execution policy, so neither is attributed to oFFN | ACM DOI/program and official institutional/author pages are live; full text and public artifact were not located, so kernel-level details and conversion costs remain unverified | `publisher-metadata+official-program+institutional-summary`; no full-text mechanism upgrade |
| `ml-rsparse-2025` | approximate replacement of dense linear layers | GPU LLM inference | selected input channels plus singular-value/rank components | Supplies a per-layer recipe and customized-kernel precedent; tiny full-rank quantum gate orbits do not inherit its low-rank approximation | Public arXiv full text/source | `primary-fulltext+arxiv-live`; no exact quantum authority |
| `ml-wisparse-2026` | approximate activation sparsity with empirical task-quality retention | GPU LLM inference | activation magnitude times weight-column norm, inter-block evolutionary allocation, intra-block refinement | Motivates opportunity/sensitivity-aware allocation of a global error budget rather than a uniform threshold. The quantum debit must still use actual state error | Public arXiv full text/source | `primary-fulltext+arxiv-live`; approximate semantic authority |
| `ml-svd-context-2026` | approximate contextual prediction with calibrated task-quality loss | CUDA/CANN LLM inference | truncated-SVD gate predictor, per-neuron calibration, sparse executors | Motivates explicit predictor latency, calibration, and held-out/OOD audits. Statistical prediction cannot publish an exact quantum zero | Public arXiv full text/source | `primary-fulltext+arxiv-live`; approximate semantic authority |
| `ml-moderate-spmm-2026` | exact execution of the already pruned sparse matrix; model pruning that creates the matrix is approximate | modern GPU | Sparse-TC, slot-filling, and residual layers with Tensor/Core CUDA overlap | Direct evidence that moderate sparsity can lose to dense without a regular-core/irregular-residual format; transfers as a kernel/crossover design, not a state-zero proof | Public arXiv full text/source and linked code | `primary-arxiv-fulltext+artifact-link-live+publication-doi-recorded-unresolved`; represented-matrix cost authority |
| `ml-activation24-2025` | exact only when an activation block already satisfies 2:4; otherwise top-2 deletion is approximate relative to the represented dense model | GPU Transformer training/inference study | Squared-ReLU intrinsic zeros, 2:4 pack/quantize kernel, Sparse Tensor Core GEMM, and dense residual features | Separates naturally conforming zeros from deliberate structure creation and shows that sparse-core plus residual work must be charged. Quantum transfer is a measured-zero structured-pack candidate; dropping any nonzero debits the fidelity ledger | Official arXiv full text and ICLR workshop record are public | `primary-fulltext+arxiv+official-workshop-live`; mixed exact/approximate boundary |
| `ml-flex-activation-nm-2026` | approximate post-training activation pruning with empirical task-quality evaluation | LLM inference and future-accelerator study | compares 2:4, 4:8, 8:16, and 16:32 activation patterns with lightweight correction/selection | Supplies the required granularity sweep and metadata/quality tradeoff; matched 50% sparsity is not a quantum fidelity claim, and N:M deletion has no exact orbit authority | ACL Anthology publishes the paper, BibTeX, and DOI | `primary-published-fulltext+acl+doi-live`; approximate semantic authority |
| `ml-neuron-activation-nm-2026` | approximate sparse training relative to the dense model, with empirical loss/task-quality recovery | H200 LLM pre-training study | 2:4 weights, V:N:M activations, neuron-expert column grouping, token permutation, and mixed sparse/dense training phases | Transfers charged grouping/permutation, format conversion, regular sparse execution, and phase switching. Its recovered benchmark quality is not squared state fidelity, and pruning a nonzero amplitude still requires a receipt | Official arXiv abstract/full text is public; no immutable paper artifact was frozen in this pass | `primary-arxiv-fulltext-live`; approximate semantic authority |
| `ml-multilayer-reorder-2025` | exact execution of supplied sparse weights; any pruning that created them remains an upstream model-quality decision | sparse-aware runtimes and platforms with only dense kernels | joint hypergraph partitioning transforms multiple sparse parameter tensors into singly-bordered block-diagonal sublayers | Concentrates nonzeros into smaller denser sublayers and jointly reorders adjacent layers to remove activation reshuffling. The quantum analogue must be a semantics-preserving wire/index/gate map, not a literal gate-matrix permutation | IEEE publisher record and abstract are public; no paper-matched artifact was located in this pass | `primary-publisher-abstract+doi-live`; represented-model layout authority |
| `ml-s2o-2026` | approximate early stopping under a controlled attention-error budget | long-context sparse-attention inference | online index-guided permutation of non-contiguous tokens into importance-ordered blocks | Loads high-priority blocks first and stops below a score threshold, transferring online indirection and net early-stop accounting. Attention MSE/task quality is not squared state fidelity; skipping a nonzero quantum contribution would require explicit budget authority and cannot certify an exact zero | ACL Anthology publishes the paper, PDF, BibTeX, and DOI; no paper-linked code is exposed on the checked record | `primary-publisher-abstract+acl+doi-live`; approximate semantic authority |
| `ml-activation-opportunities-2024` | approximate relative to the original model because positive thresholds deliberately inject zeros | resource-constrained edge LLM inference study | thresholded FFN activations plus a success predictor for weight prefetch/omission | Relevant transfer is predictor-gated prefetch and cache-pollution reduction. Threshold-created zeros and successor omission have **no exact quantum semantic authority** | No paper-matched executable artifact pinned in this pass | `primary-abstract+preprint-live` |
| `ml-relu2-wins-2024` | approximate relative to the unthresholded model because output-magnitude thresholds define inactive neurons | LLM training/inference study with hardware-oriented analysis | thresholded activation magnitudes plus a two-layer predictor evaluated by recall and predicted sparsity | Contributes a useful three-axis audit--sparsity/performance tradeoff, sparsity predictivity, and hardware affinity--but its predictor may omit model outputs and therefore has **no exact quantum skip authority** | The v1 paper says code will be released, but no paper-linked public artifact was present on the checked arXiv page or located by the exact-title/author query | `primary-fulltext+preprint-live-no-artifact` |
| `ml-predlm-2026` | not classified from accessible primary full text | custom accelerator; process and execution details are not used as evidence here | title identifies sparse LLM decoding and zero-activation prediction | The primary title establishes a zero-activation predictor; its exact authority, features, and error policy remain **unverified in this pass** | No public artifact located in the DOI/IEEE record | `metadata-only`; do not cite this row for a detailed mechanism claim |
| `q-jaques-haner-2022` | exact-semantics | CPU prototype, single- and limited multi-thread evaluation | nonzero amplitude map using a flat hash table | Per-amplitude sparse updates; phase/permutation gates and selected single-qubit gates are queued/rescheduled to amortize map rebuilds; no learned predictor | No paper-linked public implementation located | `primary-fulltext+doi+arxiv-live` |
| `q-qplayer-2023` | exact-semantics as claimed by the paper | CPU/OpenMP; paper explicitly excludes GPU acceleration | selectively tracked realized basis states; absent states represent zero | Reduced state representation applies operations only to realized states; no predictor | [Official QPlayer repository](https://github.com/eQuantumOS/QPlayer), tag `v2.4-Cougar` at `dd2cffee15c3c3da2671103f76da362c31bfc326` | `primary-fulltext+official-code-live` |
| `q-qgpu-2022` | exact-semantics; pruning and compression are described as error-free/lossless | GPU with CPU--GPU streaming; multi-GPU evaluation | dense state partitioned into chunks plus a qubit-involvement bit string | Structurally all-zero chunks are skipped while qubits remain uninvolved; dependency-aware reordering enlarges that interval; nonzero payload uses lossless compression; no amplitude predictor | Paper URL [q-gpu](https://github.com/Zhaoyilunnn/q-gpu) is live but now contains a move notice to QDAO and has no verified paper tag; same-source reproduction is therefore not yet frozen | `primary-fulltext+historical-artifact-url-live` |
| `q-mera-2024` | exact/lossless operator representation in the checked paper; no state truncation rule identified | CPU full-state simulation on personal-computer-scale platforms | full state vector is updated using compressed DAX/DAS representations of sparse expanded gate matrices and an RH representation for repeated Hadamards | Exploits zero entries and regularity in the **gate operator**, avoiding decompression/recompression and using on-demand amplitude updates. It does not certify runtime state amplitudes as zero | Public arXiv full text and IEEE DOI are live; no paper-matched implementation was located | `primary-fulltext+doi+arxiv-live`; operator sparsity only |
| `q-qblaze-2025` | exact-semantics | multicore CPU | sorted arrays of nonzero index--amplitude pairs | Phase/permutation and single-qubit queues amortize sparse-array rebuilds. A small random state sample predicts whether an eager flush may expose destructive-interference zeros, but it has **cost/schedule-only authority** and cannot change the logical state | [Official qblaze repository](https://github.com/insait-institute/qblaze/), tag `v0.1.0` at `78cb9ed8f56f7d255f7660e815a13df7719eb5d7`; paper-linked Zenodo archives `16929865` and `16925511` | `primary-fulltext+official-code+paper-archives-live` |
| `q-diaq-2024` | exact-semantics numerical kernels | CPU/OpenMP/SIMD in the audited paper | gate/operator matrices in a diagonal-sparse format; state vector itself is not a sparse-state claim | Sparse matrix algebra, gate fusion, and SpMV exploit operator diagonals; no prediction | [Author repository](https://github.com/srikarchundury/diaq) is live at `150586a7ba92cd807627c8606de156cb2cf80efb`, but the 2024 preprint does not pin this ref and evaluates the CPU implementation; freeze a paper-matching commit before baseline use | `primary-paper+author-code-live-unpinned` |
| `q-phasepoly-2026` | exact; mid-circuit Hadamards branch exponentially rather than truncate | CPU/Julia | affine GF(2) map and shift plus accumulated phase polynomial; optional sparse materialization | Monomial gates compose symbolically; Pauli expectations use Gauss sums; **no prediction** | [PhasePoly.jl](https://github.com/aydindeger/PhasePoly.jl) at `ff9a2414a25ec05699c77d620e3cf6ad0b4bd4f9`; experimental API, no release tag in the audited ref | `primary-fulltext+paper-linked-code-live` |
| `q-hyperion-2026` | exact sparse-SV core up to the reported regime; controlled-approximation SV--MPS path is separate | multi-node GPU | sparse operator and sparse state vector for chemistry; hybrid SV--MPS beyond the exact core | Custom SpMSpV kernels accelerate exact ADAPT-VQE state evolution; no zero predictor | No public Hyperion source linked in the checked preprint | `primary-fulltext-live`; direct baseline blocked until an artifact or faithful common workload exists |
| `q-clifft-2026` | exact | commodity CPU | offline Clifford frame, online Pauli frame, dynamically sized active state vector | Clifford coordinate changes are factored from active non-Clifford evolution; active dimension expands/contracts; no learned predictor | [Clifft](https://github.com/unitaryfoundation/clifft) tag `v0.6.0` at `a65a7e7d1078280e453c81feaad4babe3e2d32c2`; [paper artifact](https://github.com/unitaryfoundation/clifft-paper) tag `v1.0` at `4061bd29a1fa88b48a471ac8f90cce4ad69da326` | `primary-fulltext+official-code+paper-artifact-live` |
| `q-pfsr-2026` | representation supports exact evolution, while the paper also introduces deliberate truncation and importance sampling | implementation hardware is not established by the checked primary text | stabilizer/Pauli frame plus sparse expansion coefficients | Clifford operations update the reference frame; non-Pauli operations branch the sparse expansion; truncation is an explicitly approximate mode; no ML zero predictor | No public source linked in the checked preprint | `primary-fulltext-live`; exact and truncated results must never be merged |
| `q-affine-tracker-2026` | simulation remains exact; the support estimate selects a backend | host pre-analysis; execution hardware not established by the publisher abstract | GF(2) affine constraints estimating computational-basis support | Gaussian elimination predicts support before simulation and chooses sparse versus full-state execution; **backend-selection-only authority** | No public artifact linked by the checked ACM record | `primary-publisher-abstract+doi-live` |
| `q-sparq-analysis-2025` | exact analysis of the supplied sparse post-Hartree--Fock wave function | CPU scientific analysis tool | sparse chemistry wave function mapped to qubit space for entropy and mutual-information observables | Not a circuit simulator and not a zero-prediction mechanism, but it already uses the public system name **SparQ (Sparse Quantum state analysis)** | No paper-matched source ref was frozen in this pass | `primary-publisher+arxiv-live`; direct public-name collision |
| `q-sparqsim-2025` | exact sparse-state intent for supported register-level operations; ordinary numerical semantics and the current artifact's additional noise functionality must be validated per common workload | current official README and PyPI 0.1.1 state CPU-only while the CUDA path is temporarily disabled | register-level map of only nonzero basis components, with native QRAM and arithmetic operations | Directly kills any broad “first sparse quantum simulator” claim and creates a near-identical system-name collision. It is a CPU/register-level baseline, not evidence for GPU block certificates | [Official repository](https://github.com/IAI-USTC-Quantum/QRAM-Simulator), tag `v0.1.1` at `07ca191b6792b9112ba75864d42c2d30f9b64dc5`; [PyPI 0.1.1](https://pypi.org/project/pysparq/0.1.1/) is a public installable artifact; run a paper-scope differential validation before performance comparison | `primary-abstract+official-artifact+pypi-live`; name collision requires pre-publication rename gate |
| `q-sparse-vqe-2024` | exact when no amplitude cutoff is used and the ansatz has bounded support; the large chemistry experiments use deliberate magnitude cutoffs | CPU C++; gate application is single-threaded and energy measurement uses OpenMP | flat hash map of nonzero amplitudes for Pauli-exponential/iQCC evolution | Bounds possible support by \(2^{\mathrm{rank}(P_{XY})}\), where columns are Pauli \(X/Y\)-flip masks; this is a static algebraic support bound, not a GPU output witness. Evaluated cutoff runs are approximate even though their energies retain a variational upper-bound property | The paper links versioned Hamiltonian/input data, not simulator source; no paper-matched executable simulator was located | `primary-fulltext+preprint-live`; exact and cutoff modes must be separated |
| `q-swcs-2025` | exact only when neither the ansatz nor wave function is truncated; the large reported UCCSD cases are approximate | single computational node; the paper says further HPC optimization is possible | sparse Slater-determinant/amplitude wave function specialized to factorized UCC | After each UCC factor, if determinant count exceeds \(N_{\max}\), orders amplitudes by magnitude and retains \(N_{\mathrm{cut}}\). This is post-operation sparse compaction by deliberate truncation, **not exact-zero GPU publication** | No paper-linked public solver implementation was located in the primary preprint/journal record | `primary-fulltext+doi+preprint-live`; do not use approximate chemistry results as an exact baseline |
| `q-ferreira-sparse-2026` | sparse storage can retain represented terms, but the paper's top-\(k\)/probability-mass truncation deliberately makes the evaluated peaked-circuit mode approximate | vectorized implementation with hardware acceleration discussed; exact execution substrate not frozen in this pass | sparse index--complex-amplitude state vector | Drops low-weight amplitudes under an explicit truncation policy; this is state sparsity, but it is **not an exact-zero certificate or learned semantic zero predictor** | The preprint states that an open-source implementation exists, but a paper-matched repository/ref was not pinned in this pass | `primary-abstract+preprint-live`; do not merge truncated results with exact baselines |
| `q-vqcsim-2026` | intended numerical state-vector semantics for supported compiled circuits; reported semantic-validation coverage is not a proof of universal support | PyTorch-native GPU execution | dense state vector compiled once into vectorized kernels with native autograd | Compilation, batching, and an oracle choose an execution backend to reduce dispatch/traversal overhead; the selector has **cost/backend-only authority** and cannot declare an amplitude zero | The paper names an open-source `vqcsim-oracle`; a paper-matched ref was not pinned in this pass | `primary-fulltext+preprint-live` |
| `q-empirical-backend-2026` | dense numerical simulation; backend choice preserves the selected precision, while adaptive complex64/complex128 selection deliberately changes numerical error bounds | NumPy CPU, CuPy GPU, and PyTorch-CUDA on one A100 in the checked evaluation | dense state vector plus a runtime microbenchmark cache, DAG-fused gates, and GPU-memory monitor | Empirically profiles available backends, projects circuit time, chooses a backend, and falls back to CPU under memory pressure; the controller has **cost/precision-only authority**, not state-zero authority | Unreviewed arXiv v1; code, configurations, and raw timing data are available only upon reasonable request. No public artifact or cuQuantum baseline is provided, so reported speedups are not a reproducible denominator | `primary-fulltext+preprint-live-low-assurance` |
| `q-qrack-2023` | exact and explicitly approximate modes are separate | CPU and GPU/OpenCL-capable framework | Schrödinger state vector combined with factorization, Schmidt decomposition, and stabilizer-related representations | Dynamically changes representation and may approximate only when the approximate mode is enabled; **no exact-zero block predictor matching OrbitScale was identified** | [Official Qrack repository](https://github.com/unitaryfund/qrack) is live but no paper-matched ref was frozen in this pass | `primary-fulltext+official-code-live-unpinned`; exact and approximate results must remain separate |
| `q-bqsim-2025` | exact-semantics numerical simulation in the checked paper; no deliberate state truncation identified | GPU, batch simulation | decision diagrams compress circuit/gate matrices and are converted to a GPU-efficient structure; state support is not the sparse object claimed | Task-graph scheduling overlaps kernels and data movement across batched inputs; **operator/circuit structure, not runtime exact-zero state prediction** | [Official artifact](https://github.com/IDEA-CUHK/BQSim), tag `1.0` at `a5cca9a7f9f651a8e85f6699d27bcb0699dee90e`, includes source, circuits, and comparison scripts | `primary-fulltext+doi+official-artifact-live`; adjacent data-structure/scheduling baseline |
| `q-bass-2026` | approximate | implementation substrate not frozen in this pass | state vector in a per-qubit adaptive basis, followed by top-\(k\) truncation | Rotates each qubit toward an eigenbasis of its one-qubit reduced density matrix to make coefficients more compressible, then deliberately truncates; **no exact-zero authority** | No paper-matched public implementation located | `primary-fulltext+preprint-live`; fidelity/retained-mass controls are mandatory in any comparison |
| `q-randomized-truncation-2025` | approximate; deterministic sparse pure state and randomized mixed-state ensemble are distinct contracts | theory/algorithm work with an MPS truncation demonstration, not a simulator backend benchmark | largest-entry sparse pure states, random mixtures of sparse states, and bounded-Schmidt-rank analogues | Keeping the largest amplitudes is optimal for deterministic pure-state fidelity. Random mixtures can improve trace distance quadratically and can be optimized for trace distance or robustness, but the result is a mixed ensemble, not a single truncated state vector; it therefore cannot be relabeled as a deterministic squared-fidelity guarantee or drop-in unitary evolution | Official arXiv v2 provides PDF and source; no paper-linked implementation is listed on the checked record | `primary-abstract+arxiv-v2-live`; metric and state-semantics normalization required |
| `q-aalc-2018` | approximate compression; the paper calls unsquared overlap ``fidelity'' | CPU/HPC-oriented quantum simulation | amplitude-aware lossy state-vector encoding | Trades codec work and overlap for capacity. Its reported percentage is not directly comparable with squared state fidelity | Public arXiv full text/source | `primary-fulltext+arxiv-live`; fidelity-definition normalization required |
| `q-fullstate-compression-2019` | hybrid lossless/lossy compression; the paper's overlap convention is unsquared | distributed CPU supercomputer | full dense state with adaptive per-step compression bounds | Reduces memory through codecs rather than support-aware gate skipping; encode/decode, error correlation, and I/O are required denominators | SC DOI and public arXiv full text/source | `primary-fulltext+doi+arxiv-live`; fidelity-definition normalization required |
| `q-blkqsim-2025` | exactness and error depend on the selected state-block compressor; the accessible publisher material does not establish one universal fidelity convention | full-state simulation using memory and secondary storage | state vector partitioned into compressed blocks; BlkQSim uses block-oriented simulation order and HyQSim selects simulation algorithms by qubit | Amortizes (de)compression and I/O costs rather than proving zero state support. The 2026 correction replaces introductory Fig. 1, so visual/mechanism audits must use the corrected figure | Wiley article and correction records are live; data are available from the authors on request and no public frozen artifact was located | `primary-publisher-abstract+doi+correction-live`; codec mode must be normalized before comparison |
| `q-trusts-2026` | approximate sparse tensor contraction/truncation using squared overlap in its fidelity studies | CPU reference implementation in linked source bundle | sparsely populated tensors with contraction and top-\(k\)-style truncation | Supplies a direct approximate sparse-tensor and temporary-support baseline; no exact block-orbit authority | arXiv links source, tests, notebooks, and result files | `primary-fulltext+source-bundle-live` |
| `q-maestro-2025` | cost/backend selection; backend-specific approximate acceptance is distinct from state deletion authority | CPU/GPU multi-backend interface | state vector, MPS, tensor-network, stabilizer, GPU, and p-block backends | Predicts runtime and chooses a backend from circuit/hardware features. It is a selector baseline, not a zero predictor, and its MPS acceptance metric is not a universal fidelity floor | Public arXiv preprint; no frozen paper-matched artifact in this pass | `primary-fulltext+arxiv-live`; cost-only authority |
| `q-grafeyn-2024` | exact-semantics | parallel multicore CPU | sparse hash-map state at synchronization boundaries plus Feynman-path execution inside kernels | Gate branching factor drives kernel construction and scheduling; path synchronization/interference can remove exact zeros. The structural branching estimate is **not a learned zero predictor** | No paper-matched public implementation located in the checked author paper | `primary-fulltext+doi-live`; direct sparse-state mechanism, different CPU/hybrid substrate |
| `q-phase2-2026` | exact-semantics numerical full-state simulation | distributed CPU and one-MPI-rank-per-GPU paths | dense state vector; Pauli strings encoded compactly as bit masks and signed-unit phases | Applies Pauli action through XOR and \(\{\pm1,\pm i\}\) phases and groups rotations sharing a suffix to amortize state traversal and communication; **operator/communication structure, not state sparsity prediction** | The publisher paper reports phase2 v0.13.1 source archived in Zenodo; the archive identifier was not independently pinned in this delta pass | `primary-fulltext+publisher-live`; dense distributed scope baseline |
| `q-questab-2026` | unclassified from accessible primary full text | title establishes multi-GPU execution | title establishes an extended-stabilizer representation | Publisher metadata establishes scope only. Approximation/truncation rules and authority are **not inferred from the title** | No public artifact located in the checked DOI record | `metadata-only`; do not cite this row for detailed mechanism or accuracy claims |
| `scope-qdao-2023` | exact-semantics full-state simulation for the represented precision | CPU memory plus SSD/HDD tiering | dense state vector partitioned into memory-sized portions and a dependency-valid circuit partitioned into subcircuits | Applies a legal subcircuit to each state portion so storage traversal occurs per subcircuit rather than per gate; this amortizes dense payload movement but supplies **no runtime state-zero certificate or zero-block suppression** | [Official repository](https://github.com/Zhaoyilunnn/qdao), tag `v0.1.0` at `fd2dc544301fe0c67ef1b77b40ba926c03b055e6` | `primary-fulltext+doi+official-code-frozen`; dense storage-traversal baseline |
| `scope-snuqs-2022` | exact-semantics full-state simulation as described by the primary record | CPU plus multi-GPU, backed by storage | full state vector placed through an overlay memory-management and I/O subsystem | Uses HDD/NVMe capacity to exceed DRAM/HBM limits; **dense/full-state tiering, not zero-block suppression or prediction** | No paper-matched public implementation located in the checked primary record | `primary-publisher-record+doi-live`; storage-tiering scope baseline |
| `scope-scaleqsim-2025` | exact-semantics dense full-state simulation | distributed multi-node/multi-GPU | state vector evenly partitioned across nodes and GPUs | Two-phase inter/intra-node partitioning, adaptive kernel configuration, precomputed indices, and MPI/CUDA peer transfers improve dense scalability; **no state-zero predictor** | [Official repository](https://github.com/Bigdata-HPC-Lab/ScaleQsim) is live, but a paper-matched commit was not frozen in this pass | `primary-fulltext+official-code-live-unpinned`; dense distributed scope baseline |
| `scope-atlas-2024` | exact-semantics dense full-state simulation | distributed multi-node/multi-GPU, with node DRAM offload | dense state vector partitioned into stages, shards, and fused GPU kernels | ILP circuit staging chooses local/regional/global qubit mappings and dynamic programming kernelizes each stage to reduce communication and launch overhead; **no state-zero certificate or sparse payload** | [Official source](https://github.com/quantum-compiler/atlas) and [SC24 artifact](https://doi.org/10.5281/zenodo.12588145) are public; freeze and validate the artifact before a Perlmutter comparison | `primary-fulltext+official-artifact-live`; dense distributed/DRAM-offload scope baseline |
| `patent-qgpu-2023` | disclosure describes lossless/exact pruning and compression paths | CPU--GPU and GPU execution | chunked state vector plus qubit-involvement metadata | Discloses skipping structurally zero chunks, dependency-aware gate reordering, overlapped transfer, and lossless compression; **no learned amplitude predictor** | Patent publication, not a peer-reviewed executable baseline; Q-GPU artifact status is recorded separately above | `primary-patent-disclosure-live`; Google Patents showed the WO application ceased but the U.S. national application pending, which is metadata rather than a legal opinion |
| `patent-sparsity-knitting-2024` | predicted sparsity indices are approximate estimates used in planning | execution hardware is not the claimed novelty in the checked disclosure | learned subcircuit/state-sparsity estimates for circuit knitting | A recurrent model predicts sparsity from circuit/subcircuit features to estimate knitting cost, choose cuts, and order multiplication; **cost/partition authority only in the disclosed workflow, not permission to delete an exact amplitude during evolution** | Patent publication, not peer-reviewed code; no paper-matched artifact located | `primary-patent-disclosure-live`; legal status was not independently adjudicated |
| `patent-multigpu-split-2024` | disclosure describes dense numerical state-vector simulation without a deliberate pruning rule | multi-GPU | dense state vector split evenly according to per-layer split-qubit plans | Claims dynamic split-qubit planning, insertion of GPU data-exchange operations, multi-GPU gate execution, and final rearrangement. It is a distributed partition/schedule boundary and **does not disclose zero support, compaction, or a nonzero witness** in the checked translated abstract/claims | Patent publication/grant, not peer-reviewed code; no executable artifact located | `primary-translated-patent-abstract+claims-live`; legal status and claim scope were not independently adjudicated |
| `vendor-custatevec-26.03.2` | exact-semantics dense numerical state-vector API | NVIDIA GPU, including Ex distributed paths | dense state vector; generalized permutation is represented as `A = D P` plus targets and controls | Official API applies dense matrices, Pauli rotations, controlled generalized permutations, sampling, and index-bit swaps; no sparsity predictor | [Official samples](https://github.com/NVIDIA/cuQuantum), tag `v26.03.2` at `9da0df2fbcafb56d9e1b02998a40d3f11dd402b2` | `official-doc+versioned-samples-live` |

## Manuscript-facing mechanism checkpoint

The USENIX paper cannot reproduce the entire registry without becoming a
survey.  Its introduction table therefore follows the compact capability-table
grammar of the local ScaleQsim and AURORA papers: one row per mechanism family,
then a distinction paragraph that names the systems boundary.  The following
map is the auditable source for that compression.

| Paper mechanism family | Representative audited works | What transfers to OrbitScale | Quantum-specific non-transferability | Required paper evidence |
|---|---|---|---|---|
| Known-zero sparse execution | Cnvlutin, EIE, SCNN, NullHop, SparTen | bitmap/packed-payload separation; omit allocation, transfer, and arithmetic for values already certified zero | a gate output is not an annihilating multiply; an empty amplitude can receive mass from its orbit partner | false-zero count, active payload bytes, orbit density, allocation and compaction time |
| Proof-bound and predicted zero | SnaPEA, SparseNN, ZAP, SparseInfer, Grasp, PowerInfer, ProSparse, ReLU\(^{2}\) Wins | cheap shadow metadata, predictor-overhead accounting, confidence/coverage, hot/cold placement, and hardware-affinity analysis | model-quality tolerance cannot authorize exact amplitude deletion; only a complete-orbit proof or an explicit fidelity debit may change state support | exact-certificate coverage separate from predictor regret; achieved fidelity separate from requested fidelity |
| Reordering and regularization | GMR, oFFN, moderate SpMM, multi-layer HPEC reordering, SIGMA, SpArch, GAMMA | statically cluster irregular work, split regular core from residual cleanup, jointly regularize adjacent layers, and include preprocessing/restoration in net time | permuting \(2\times2\)/\(4\times4\) gate matrices is not the analogue of reordering a large FFN; wire/index maps and gate schedules must preserve controls, samples, exports, and commutation | original-to-planned maps, legality proof count, preprocessing/restoration bytes and time, planned-versus-identity ablation |
| Density-driven representation switching | Spartan, Gist, cDMA | monitor density, charge conversion/compaction, retain a representation across a profitable lifetime, and fall back at crossover | amplitude density alone misses block/orbit density, target locality, candidate expansion, and interference-created zeros | amplitude/block/orbit density traces, conversion cost, three-signature hysteresis, same-device selector regret |
| Exact sparse quantum state execution | Jaques--Häner, qblaze, GraFeyn, SparQSim, Sparse VQE exact mode, Hyperion exact core; Q-GPU only during its never-involved-qubit interval | exact support containers, monomial queues/frames, qubit-involvement structure, branching estimates, and sparse GPU baselines | Q-GPU's structural chunks are not arbitrary runtime support, and every mechanism has a different gate set, synchronization boundary, or chemistry structure | serialized common circuits, full-state differential checks, gate-family breakdown, exact no-truncation configurations |
| Quantum operator and block-storage structure | Mera, DiaQ, BlkQSim/HyQSim, SnuQS | compressed gate operators, block-oriented codec scheduling, and tiered-state lifetime accounting | sparse gate matrices do not imply sparse state amplitudes; storage compression does not itself remove gate arithmetic | state-vs-operator label, logical/physical bytes, codec/I/O time, correction-aware figure audit, and codec-specific accuracy |
| Approximate quantum sparsity/compression | Qrack approximate mode, BMQSim, AALC, SC'19 compression, Ferreira truncation, BASS, sparse tensors, SWCS/cutoff Sparse VQE, Hyperion SV--MPS | top-\(k\), norm/mass pruning, basis adaptation, codec and representation candidates | pointwise error, retained mass, unsquared overlap, squared fidelity, energy error, and task acceptance are not interchangeable | squared normalized fidelity floors \(0.9999/0.99/0.95/0.90\), achieved fidelity, cumulative debit, norm drift, sampling/observable error, codec/conversion time |
| Dense and selector denominators | cuStateVec, QuEST, qsim, ScaleQsim, Maestro, Qrack exact mode | vendor-dense denominator, circuit/hardware features, and representation/backend selection | a cost predictor may select a path but cannot publish a zero; exact and approximate backend outputs require different acceptance schemas | same-GPU dense baseline, identical circuit digest, conversion-amortized net time, OOD fallback, accuracy-contract acceptance |

This map fixes the paper's central strength to a conjunction, not a
first-of-kind claim: one GPU substrate compares exact complete-orbit skipping
and four cumulative squared-fidelity floors while charging transformations,
representation conversion, and dense fallback.  The paper must weaken or
delete that position if the common evidence pipeline does not produce a
speed--memory--accuracy frontier.

### Open literature and baseline checkpoints

- The checked oFFN primary sources establish activity/outlier-aware static
  weight reordering, but the ACM full text and a paper-matched artifact were
  inaccessible.  Do not add kernel-level details beyond the verified public
  claims until the paper or artifact is obtained.
- The moderate-SpMM arXiv source links code and establishes a
  regular-core/slot-filled/residual decomposition near 50% sparsity.  It is an
  architectural analogue, not a runnable quantum baseline.
- The HPEC work establishes joint hypergraph reordering into
  singly-bordered block-diagonal sublayers from the IEEE publisher record.
  Any OrbitScale wire/block analogue must charge planning and inverse mapping and
  prove that controls, samples, and exported state retain their meaning.
- Mera is an operator-sparsity baseline, not a state-sparsity baseline.
  BlkQSim/HyQSim is a compressed-state-block scheduling baseline; its 2026
  correction replaces introductory Fig. 1, and any reproduced logical diagram
  must use that corrected version.
- Hyperion exposes an exact sparse GPU chemistry core and a separate
  approximate SV--MPS regime, but no public paper-matched source was located.
  Compare only after obtaining an artifact or serializing a common workload.
- Qrack has public source, but no paper-matched immutable ref has been pinned.
  Freeze a version and verify that exact and approximate settings are not
  pooled before using it as a performance denominator.
- The four fidelity floors are squared normalized state fidelity.  Retained
  probability mass can support an admission bound, but every plotted point
  must report achieved fidelity; BASS, BMQSim, AALC, SC'19, and SWCS numbers
  require definition-by-definition normalization before comparison.
- Re-run the closest-work, 2026-preprint, and artifact search immediately
  before submission.  In particular, replace metadata-only quEStab coverage
  and the inaccessible oFFN details if primary full text becomes available.

## Claim-collision and required-action matrix

`KILL` means OrbitScale must not make the broad claim.  `ADJACENT` means the prior
mechanism is close enough to require a scoped statement and, where feasible, a
baseline.  `OPEN` is only a candidate differentiation; it is not a novelty
finding.

| Candidate OrbitScale claim | Collision | Status | Permissible scoped position / required evidence |
|---|---|---|---|
| First exact sparse state-vector simulator | Jaques--Häner, QPlayer, qblaze, GraFeyn, SparQSim, and the no-cutoff regimes of Sparse VQE/SWCS; Qrack is an adjacent exact/approximate representation-switching system | `KILL` | Claim neither sparse-state representation nor exact zero omission as new. Compare representation bytes, synchronization/materialization cost, and end-to-end crossover. |
| First GPU zero-amplitude pruning or pruning-aware reordering | Q-GPU and WO2023177846A1 | `KILL` | Reproduce Q-GPU-style qubit-involvement/chunk pruning and ordering on the same GPU substrate. Distinguish runtime exact block support from uninvolved-qubit structure and cite the patent disclosure separately from the peer-reviewed work. |
| First GPU exact sparse quantum simulator | Q-GPU and Hyperion already occupy broad GPU sparse scopes | `KILL` | Restrict any statement to a precisely tested gate/state/workload boundary; Hyperion is directly comparable only on a serializable common chemistry workload. |
| First sparse VQE/chemistry wave-function circuit solver | Sparse VQE, SWCS, Hyperion, and SparQ chemistry analysis occupy exact, approximate, simulator, and analysis portions of this scope | `KILL` | State the exact gate/workload/representation boundary. Keep cutoff/top-\(k\) chemistry results separate from exact-zero execution and compare only through a common serialized circuit or state contract. |
| First sparse/diagonal gate-matrix representation | DiaQ and Mera | `KILL` | Treat their compressed operator execution as an operator-sparsity baseline. OrbitScale's runtime state-support claims are a different axis. |
| First queued phase/permutation execution | Jaques--Häner and qblaze | `KILL` | Same-GPU qblaze-style ordered queue, including flush/sort/index-repair cost, is required. |
| First affine map, shift, or phase-polynomial simulator | PhasePoly.jl and established algebra used by its paper | `KILL` | Describe the affine--phase normal form as prior algebra. Measure only the systems consequence of keeping an arbitrary imported block-sparse GPU payload stationary across eligible epochs. |
| First frame-factored or dynamic-active exact simulator | Clifft and PFSR | `KILL` | Scope OrbitScale to block-sparse arbitrary amplitudes and its GPU/storage/distributed boundary. Use Clifft/PFSR only on their intended near-Clifford/QEC workloads. |
| First activation/output-zero predictor | SeerNet, ZAP, Mixture-of-Rookies, SparseNN, DejaVu, ShadowLLM, PowerInfer, ProSparse, SparseInfer, Grasp, ReLU\(^{2}\) Wins, Activation Sparsity Opportunities, and PredLM; SnaPEA also has a predictive mode | `KILL` | Do not present a learned or training-free predictor as new. These ML precedents do not supply exact unitary skip authority; report any transferred model as a cost-only policy or an explicitly approximate contract. |
| First threshold/saliency/rotation sparse activation | CATS, TEAL, WINA, LaRoSA, and multiple earlier pruning systems | `KILL` | Attribute thresholding, weight-aware scoring, and rotation-before-top-\(k\). In quantum evaluation, prove the unitary column-norm degeneracy, charge basis conjugation/restoration, and compare only at achieved fidelity. |
| First sparsity-aware weight-axis reordering or hot/cold execution | oFFN and multi-layer HPEC reordering cover static layout; PowerInfer covers heterogeneous hot/cold placement | `KILL` | Attribute the mechanisms separately. The accessible oFFN sources do not establish dynamic switching. The quantum question is a measured mapping from gate semantics to wire/index/block layout with transformation and restoration cost. |
| First quantum sparsity predictor or predictive simulator/cutting selector | qblaze, Sparse VQE's rank support bound, the affine tracker, VQCSim's oracle, the empirical backend-selection preprint, and US20240320532A1 | `KILL` | A predictor may be a cost/backend/partition-policy component, not the novelty claim. Report predictor overhead, regret, OOD fallback, and authority separately from exact certificates. |
| First GF(2)/rank analysis of computational-basis support | Sparse VQE bounds nonzero amplitudes using the rank of Pauli \(X/Y\)-flip masks; the affine tracker uses GF(2) constraints for backend selection | `KILL` | Treat support algebra as prior. The candidate contribution must be a measured GPU certificate/publication protocol, including invalidation and materialization cost, rather than the rank bound itself. |
| First use of sampled nonzero amplitudes to estimate post-gate quantum sparsity | qblaze Section 5.2 | `KILL` | Do not describe a sampled amplitude pair, output-nonzero estimate, or eager-flush choice as new. qblaze is the direct policy baseline. |
| First GPU generalized-permutation gate path | cuStateVec | `KILL` | cuStateVec generalized permutation is a required dense GPU baseline after installation and differential validation. |
| First adaptive-basis sparse-state simulator | BASS | `KILL` | Treat basis adaptation plus top-\(k\) truncation as an approximate comparison only; never mix its fidelity/runtime point with exact OrbitScale results. |
| First sparse hybrid Schrödinger--Feynman schedule using branching structure | GraFeyn | `KILL` | Compare only on a common circuit/state-vector contract, and attribute differences to GPU block payload, synchronization frequency, and representation rather than sparse execution in general. |
| First compile-once, batched, adaptive, or empirical backend-selection simulator | VQCSim and the 2026 empirical backend-selection/adaptive-precision preprint | `KILL` | Compilation, batching, autograd, runtime profiling, precision selection, memory fallback, and backend selection are adjacent prior systems. OrbitScale must isolate certificate-driven byte avoidance from ordinary dispatch/fusion savings and compare against the empirical selector only after code/data become reproducible. |
| First GPU decision-diagram batch simulator | BQSim | `KILL` | BQSim is an operator/circuit-DD and task-scheduling precedent. Any comparison must keep operator sparsity distinct from runtime state support. |
| First storage-backed or block-oriented compressed full-state simulator | SnuQS and BlkQSim/HyQSim | `KILL` | Position zero-block omission as a storage-format and traffic difference, not storage tiering or block scheduling itself; compare logical bytes, physical bytes, codec time, I/O amplification, and recovery semantics. |
| First scalable dense distributed GPU state-vector simulator | ScaleQsim, phase2, and Atlas; quEStab establishes an adjacent multi-GPU extended-stabilizer scope from metadata, and CN119005352A/B discloses dynamic split-qubit multi-GPU planning | `KILL` | Use ScaleQsim/phase2/Atlas as scope baselines where runnable and treat the patent separately. Do not infer quEStab's accuracy mechanism until its full primary text is available. |
| Exact block-sparse GPU payload plus a signed-unit phase frame that survives arbitrary block-local gates and is reconciled at support-changing orbit boundaries | No identical mechanism was established in this bounded closest-work/CPC pass | `OPEN` | Candidate differentiation only. It requires direct comparison to qblaze-style queue, PhasePoly.jl, cuStateVec generalized permutation, forced eager materialization, and measured payload/metadata bytes. A later search may still kill it. |
| Generation-bound per-block nonzero offset probes the actual stored GPU gate output and authorizes direct publication only when every candidate is witnessed active | qblaze samples predicted gate outputs for a cost decision, while Q-GPU/GraFeyn already cover broad zero pruning | `OPEN` | This is an exact publication protocol candidate, not zero prediction. It must beat a gate-kernel-fused exact any-nonzero/min-offset denominator, prove stale-generation safety, and be deleted if its gain exists only in synthetic one-sided cases. A later search may still kill it. |
| Proof-carrying speculation where prediction proposes only cost actions and an exact gate-orbit certificate controls publication | qblaze already has exact-semantics cost prediction; ML has proposal/skip predictors | `ADJACENT` | Novelty cannot be “prediction.” Evaluate whether the verifier/allocator/orbit co-design yields a new measured systems result, with adversarial predictor outputs proving state invariance. |
| Historical candidate public system name `sparseQ` | SparQ already names a sparse-wave-function chemistry analysis tool; SparQSim/PySparQ name a sparse quantum simulator and binding. SparQSim's own v2 notes that it abandoned `SparQ` because of the first collision | `KILL (CLOSED BY RENAME)` | The collision finding remains immutable. `sparseQ` is not the public paper/system name; OrbitScale was selected on 2026-07-28, while lower-case compatibility identifiers remain historical implementation detail. |
| Selected public system name `OrbitScale` | No mechanism-novelty inference follows from a name choice; this bounded ledger is not legal, trademark, package, or domain clearance | `SELECTED` | Use OrbitScale consistently for the single system and OrbitSparse only for its packed exact local GPU engine. Preserve the separate pre-release clearance obligation without reopening the resolved manuscript identity. |

## Dated delta outcome — 2026-07-26

Across the 81 canonical research works, one vendor baseline, and three patent
disclosures in this bounded registry, this pass did **not establish an
identical prior mechanism** for the complete conjunction of:

1. an exact GPU block-sparse state payload with zero blocks physically absent;
2. a signed-unit phase/permutation frame that can leave eligible payload
   stationary across multiple gates;
3. exact gate-orbit certificates that alone authorize skip/allocation and
   reconcile the frame at support-changing boundaries; and
4. an end-to-end sparse/dense crossover policy whose learned component has
   cost-only authority.

This is a dated search outcome, not proof of novelty or exhaustive coverage.
The closest collisions partition the conjunction: SparQ and SparQSim occupy
the near-identical naming space, while SparQSim also occupies the register-level
sparse simulator space; Sparse VQE and SWCS add static rank-bounded and
post-factor compacted chemistry sparse-wave-function precedents; Q-GPU and its
patent family cover GPU zero-chunk suppression/reordering; qblaze and
Jaques--Häner cover sparse queued phase/permutation execution; PhasePoly.jl and
phase2 cover algebraic phase/permutation amortization; GraFeyn covers exact
sparse hybrid execution; BASS and Ferreira cover approximate sparse/truncated
states; Mera covers compressed sparse gate operators; BlkQSim/HyQSim covers
compressed state-block scheduling; the 2026 empirical preprint covers runtime backend profiling, adaptive
precision, and memory fallback; Atlas and CN119005352A/B cover dense
multi-GPU partition/schedule scope; the integrated-GPU study covers dense
state partitioning for cache locality; Realizable N:M covers micro-dense
Tensor-Core-aligned sparse execution plus latency-budgeted structure search;
and US20240320532A1 covers learned
state-sparsity estimation for cost/partition planning.  Broader snowballing,
patent-landscape search, and same-scope artifact evaluation can still turn
this `OPEN` conjunction into `ADJACENT` or `KILL`.

The same bounded pass also did not establish an identical persistent
per-block nonzero-offset protocol that probes the actual stored GPU gate
output and skips classification/compaction only after constructively witnessing
every candidate as active.  qblaze is nevertheless close enough to kill any
broader sampled-output-prediction claim.  The narrower protocol remains
`OPEN` only until broader citation snowballing and a comparison against fused
exact classification are complete.

## ML-to-quantum transfer boundary

The ML mechanisms do not justify a semantic quantum zero predictor:

- ReLU is many-to-one: every negative scalar maps to zero.  A unitary quantum
  gate is injective on its full orbit, and a one- or two-target gate combines
  only two or four complex inputs per output.
- Cnvlutin and SCNN supply the safe, lossless systems lesson: encode values
  already known to be zero, compact the payload, and avoid their data movement
  and arithmetic.  This maps to OrbitScale's exact support bitmap; it is not
  future-zero prediction.
- EIE, NullHop, and SparTen reinforce the known-zero execution boundary:
  compressed sparse streams can suppress storage, transfer, and annihilating
  multiply work only after operand support is available.  Their joins do not
  prove the support of a complex unitary output.
- Gist and cDMA show that representation lifetime matters: compress a produced
  intermediate while it crosses a long reuse or PCIe boundary, then charge
  encode/decode and transfer costs.  Spartan adds the closest GPU precedent
  for online sparsity monitoring, dense-to-sparse conversion, tile dispatch,
  and compaction overhead.
- SnaPEA's sign-bound mode is a proof-carrying early-termination precedent.
  Its lesson transfers only if OrbitScale derives a sound certificate over the
  complete complex gate orbit.  A ReLU partial-sum sign bound cannot simply be
  reused for a reversible complex-valued unitary.
- SeerNet's low-bit shadow mask, Mixture-of-Rookies' correlation predictor,
  ZAP's spatial predictor, and SparseNN/PredLM-style predictors deliberately
  let an estimate suppress DNN work.  Their reported classification tolerance
  does not provide exact quantum semantics.  In OrbitScale, analogous history,
  low-precision, or neighboring-block features may rank backends, prefetches,
  compaction, or verification order, but may not publish a zero.
- PowerInfer contributes hot/cold placement, asynchronous predictor execution,
  and sparse-operator co-design; ProSparse contributes recall/predicted-sparsity
  accounting; Activation Sparsity Opportunities contributes predictor-gated
  prefetch and cache-pollution analysis.  These are useful cost-policy and
  telemetry precedents, but all depend on model-level tolerance or
  deliberately injected activation zeros rather than an exact unitary proof.
- SparseInfer and Grasp add training-free sign/magnitude-group predictors.
  The accessible oFFN sources establish static FFN weight permutation and
  outlier/activity grouping, but not dynamic switching or hot/cold paths;
  PowerInfer is the heterogeneous hot/cold-placement precedent.  The HPEC
  work adds joint multi-layer hypergraph reordering that avoids activation
  reshuffling.  OrbitScale may transfer grouping and layout regularization, but
  the literal transform must preserve qubit/index semantics and charge both
  planning and restoration; any predicted state deletion must debit the
  approximate contract.
- DejaVu and ShadowLLM separate per-layer asynchronous prediction from an
  early shadow predictor and compare local with global sparsity allocation.
  CATS and TEAL create threshold/magnitude sparsity; WINA multiplies activation
  magnitude by a downstream weight-column norm; LaRoSA rotates activations
  before top-\(k\).  These become cost/budget baselines only.  For unitary
  \(U\), every \(\lVert U_{:,i}\rVert_2=1\), so WINA's score collapses to
  amplitude magnitude, and later unitaries preserve \(L_2\) error.  OrbitScale
  must therefore debit actual removed mass and use a predictor only for the
  future avoided-orbit/byte benefit; a gate-column score with no measurable
  difference from mass-only is removed.
- ReLU\(^{2}\) Wins supplies a useful evaluation discipline--jointly report
  sparsity/performance, predictor recall plus predicted sparsity, and hardware
  affinity--rather than a transferable zero proof.  OrbitScale maps those axes to
  end-to-end speedup/accuracy contract, selection regret/coverage, and measured
  device data motion; its magnitude threshold is confined to an explicitly
  approximate follow-on mode.
- Realizable N:M adds a stricter deployment lesson: a nominally sparse
  representation wins only when its structure is mapped into micro-dense,
  Tensor-Core-aligned work and the layer-wise sparsity allocation is searched
  under an end-to-end latency budget.  OrbitScale may transfer the
  search--kernel co-design and density-dependent crossover methodology, but
  N:M pruning remains approximate relative to the dense transformer and gives
  no authority to delete a complex quantum gate orbit.
- The 2:4 activation and flexible N:M studies sharpen that boundary.  Values
  already zero may be packed into a structured exact execution path; selecting
  top-2 or otherwise deleting nonzeros to satisfy 2:4--16:32 is an
  approximation.  OrbitScale therefore records natural-exact coverage, removed
  mass, residual work, metadata, and net time separately for every N:M
  candidate instead of reporting nominal structured density alone.
- A whole quantum gate orbit is safely skipped when all of its input blocks
  are exactly zero.  Destructive interference can create new zeros, but a
  guess cannot publish that fact.  qblaze is the direct quantum precedent:
  sampling influences eager-flush timing while the exact update still
  determines the state.
- US20240320532A1 is a direct warning against claiming the quantum transfer
  itself: it already discloses learned state-sparsity estimates for
  circuit-knitting cost and partition decisions.  That cost/partition
  authority remains categorically different from exact amplitude-deletion
  authority.
- DiaQ, Mera, and BQSim further show why the object being predicted or
  compressed must be named: sparse gate/operator structure does not certify
  sparse runtime state support.  BlkQSim/HyQSim instead schedules compressed
  state blocks, which still does not prove that a gate orbit is zero.
- ExTensor, SIGMA, SpArch, and GAMMA establish coordinate intersection,
  irregular reduction, merge locality, prefetch, and dynamic scheduling as
  sparse-algebra prior art.  Sparse Tensor Core additionally co-designs a
  deliberately pruned structure with execution hardware.  OrbitScale may borrow
  these cost mechanisms, but neither \(0\times x=0\) nor pruning supplies the
  complete-orbit proof required by a reversible unitary.

The audit records three independent correctness axes.  `semantic exactness`
forbids intentional omission of a nonzero amplitude.  `sparsity creation`
through pruning, thresholds, or a predictor is an explicitly approximate
mode.  `floating-point bitwise reproducibility` is stricter still: an exact
semantic schedule may change low bits when reduction order changes.  All
evaluation and manifests must report these axes separately.

Therefore OrbitScale must maintain two disjoint authorities:

1. `SupportCertificate`: exact transition/skip/allocation authority, with zero
   false negatives and widening to the generic path on uncertainty.
2. `CostPredictor`: backend, queue, prefetch, workspace, or verification-order
   authority only; errors may cost time but may not alter a final-state digest.

## Link-verification notes

The primary pages used for the mechanism judgments were reachable on their
2026-07-23 or 2026-07-26 audit date.  IEEE DOI targets resolved to their Xplore
document IDs with HTTP 202.  ACM, Wiley, and the AIP/JCP DOI targets resolved
to the expected publisher pages but may reject non-browser curl access with
HTTP 403; this is recorded as access control, not a dead link.  The added
sparse-AI arXiv, author, official-lab, and institutional pages returned HTTP
200 on 2026-07-26.  The matching arXiv full text was used for the SWCS
mechanism judgment.  Rows marked `metadata-only` were not upgraded using
search snippets or an inaccessible full text.  Repository refs were checked
with `git ls-remote` where a ref is shown; a live repository is not a
reproducibility guarantee unless the row identifies a paper-matched tag or
commit.  The moderate-SpMM publication DOI recorded in the DAC metadata
returned 404 from both the DOI resolver and Crossref during this delta pass;
the arXiv full text/source remains the mechanism authority, and the DOI must be
revalidated before submission.  Wiley's correction record for BlkQSim was
reachable and explicitly replaces only the paper's introductory Fig. 1.

The patent links expose the published disclosures.  Google Patents displayed
the Q-GPU PCT application WO2023177846A1 as “Ceased,” its U.S. national
application US20250200419A1 as “Pending,” US20240320532A1 as “Pending,” and
CN119005352B as an active grant on the cutoff date.  Those aggregator labels
and translated claims are **not** a legal-status opinion, freedom-to-operate
analysis, claim-construction exercise, or validity judgment.  The ledger uses
the publications only as technical disclosure evidence and keeps them separate
from peer-reviewed research works.

Before freezing a paper claim, rerun this ledger's query families, extend
one-step backward/forward snowballing from the closest seeds to every `q-*`
work, broaden the CPC/class/citation patent search beyond the audited seed
families, check new 2026+ preprints, pin every executable baseline, and change
an `OPEN` row only after both literature and same-scope experimental audits
pass.
