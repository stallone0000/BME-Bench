# Role C independent audit

**ready_for_luna · 96/100 · zero real defects**

Task `bme-104-ieeetmi-landmark-free-preoperative` | T03_MIC | imaging-gpu

## 1. Paper and official code — 20/20

- The seed gives 2025. Both paper links resolve. The PDF parses as 13 pages and the text contains 71,172 characters. The title, authors and April 2025 manuscript identifier agree with the official checkout README. The PDF's page-one link points directly to junzastar/Self-P2IR. Origin matches the seed and the clean checkout HEAD is `60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079`.
- PROVENANCE.md traces IV-C (1–2) to lib/geometry.py, IV-D (7–9) to models/lepard/{matching,procrustes}.py, IV-D (10–12) to models/NDP_base.py and rigid_body.py, and IV-E (13–14) to rendering and loss code. I regenerated models/operators.py from the pinned source in a temporary directory and obtained a byte-identical file.
- Both estimation and trusted replay use depth lifting, dual normalization, determinant-corrected weighted SVD, Euler composition and hierarchical warp. The reference also uses structure attention. Synthetic descriptors and reduced displacement fields replace learned components. This tests registration on phantoms and makes no clinical validation claim.

## 2. Anonymity — 15/15

The instruction and entire environment contain no title, authors, venue, paper identifier, DOI or source URL. There is no root README. The whole task tree passed the requested username, host, group, path and mirror scan. The TOML author is BME-Bench and there is no verifier.environment section.

## 3. Execution and authenticity — 18/20

- Docker inspection confirms the requested bmebench-base-imaging-gpu:arm64 image and inherited root. The task uses two CPUs, zero GPUs and no internet. GPU Compose is inapplicable. The worker drops privileges. The generator and reference use fixed seeds and single-threaded numerical libraries. The repeated oracle case records agree exactly.
- The 4096 MiB container allocation includes overhead. The separate 3 GiB working-memory check samples anonymous, shared and kernel memory every 40 ms and checks again after replay. Oracle sampled peak was 523,870,208 bytes with no GPU use. Sampling cannot certify every transient peak.
- solve.sh installs only the two method bodies and fit.py. No solution file accesses tests or hidden answers. Robust similarity estimation, iterative triangle projection, normal residuals, descriptor gradients and gated deformation fitting constitute substantive imaging work. The public forward model leaves correspondence rejection and inverse estimation open. Neither a closed-form recipe nor a generic model fit solves the grading problem.

## 4. Fairness and ground truth — 25/25

The instruction and contract cover staging, immutable sources, method calls, read-only frames, output shapes and ranges, coordinate conventions, the six metrics, all 18 limits and local safety checks. The 480 s worker and 600 s verifier limits carry no speed score. The native oracle worker took 14.81 s. The generator checks observability and measurement bounds. Role B's frame audit recorded minima of 327 jointly reliable samples, 10.73 mm anchor distance and 0.02191 normalized singular value, above 300, 1.5 mm and 0.0018.

Three direct code checks against CONTRACT.md follow.

1. engine.pose counts distinct positive-weight vertices, requires at least 12 and weight sum at least one, and accepts SVD condition ratios up to 100000. The initial error uses the undeformed mesh in both poses.
2. acquire.render accepts projected barycentrics down to −1e−10, divides by vertex Z and resolves the nearest axial hit. measure uses both directions of squared nearest distances before taking the square root and computes percentage Dice loss on complete clean masks.
3. acquire.edges sorts and deduplicates undirected edges. Strain divides each length difference by its original length before RMS and percentage conversion. Safety compares consistently ordered normals after rotating the original normal, with inclusive cosine 0.59, edge ratios 0.52–1.64 and minimum Z of 105 mm.

I recomputed all group and pooled means from 36 native frame records. Differences from recorded means were below 5e−16. Headroom equals 100 × (limit − error) / limit, taking the largest group and frame errors separately.

| Metric | Pooled | Worst group | Worst frame |
|---|---:|---:|---:|
| Initial pose | 30.12% | 20.76% | 18.05% |
| Material | 58.64% | 65.73% | 70.86% |
| Visible | 61.58% | 77.14% | 76.74% |
| Silhouette | 37.49% | 54.11% | 24.91% |
| Strain | 36.80% | 44.11% | 60.37% |
| Scale | 70.27% | 79.03% | 77.62% |

## 5. Receipts and discrimination — 18/20

I inspected the existing task-specific oracle and nop jobs under synth/b-verify-jobs. The launcher environment reports Harbor 0.28.0. Both jobs have zero errors, the same task checksum and null trial exception_info. Trial rewards agree with verifier/reward.txt. All four current verifier files match b-controls/freeze.sha256. The public and solution files match A's repair manifest, whose earlier tests B replaced. No Harbor rerun was needed.

| Trial suffix | Reward | Evidence in verifier/results.json and stdout |
|---|---:|---|
| SU7HsBH | 1.0 | 57/57 passed across 36 frames, 12 group means, six pooled metrics and three operational checks |
| J8P7trh | 0.0 | Source passed, then Matching.forward raised the starter NotImplementedError. Only two checks were recorded. |

Full numerical coverage is evidenced by the oracle and complete baseline runs. Nop terminates by design before scoring because the worker cannot produce a batch. This is consistent with the contract and B's report. A single batch also cannot prove independence against every possible submission.

I checked the control scripts, logs and JSON. The standalone replacement failed the engine.py digest gate at 0.0. The strong baseline performs quartet similarity estimation, robust reweighting, triangle blend inference and a bounded 29-variable Cauchy fit. It completed 57 checks, passed 21 and failed 11 of 12 families including decoys, local-load and combined, earning 0.0. The archived classical.py matches the prior copy byte for byte. It and the static control each passed only 4/57, failed all 12 families and earned 0.0.

**Decision** — Approve. The evidence limitations above do not change any pass criterion.
