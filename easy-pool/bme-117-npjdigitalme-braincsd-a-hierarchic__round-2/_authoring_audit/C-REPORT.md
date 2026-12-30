# Role C independent audit, Round 3

**ready_for_luna · 96/100 · No blocking or other confirmed defects**

Task `bme-117-npjdigitalme-braincsd-a-hierarchic`. I checked the current nine public files and three solution files against the Round 3 freeze and the seven replacement verifier files against B-FREEZE.sha256. All 19 matched their respective manifests.

## 1. Paper and official implementation

- The seed records 2026 and DOI 10.1038/s41746-026-03237-6. The local full text is the November 2025 preprint, arXiv 2511.05630v1. Both links resolve. pdfinfo parsed a 10-page, 4,846,863-byte PDF and the text contains 51,859 characters. The title, authors and preprint version agree with PROVENANCE.md.
- The [publisher's code availability statement](https://www.nature.com/articles/s41746-026-03237-6_reference.pdf#page=30) identifies [SXR3015/BrainCSD](https://github.com/SXR3015/BrainCSD). The clean checkout's origin matches and HEAD equals seed SHA `1f42c85d8d8dc5ad2263b9036b2f60063d1b4515`.
- PROVENANCE.md maps III-A to the six atlas banks in foundation_f.py, III-B equations 9–12 to temporal routing and Pearson recovery in Connect_gen.py, and III-C equations 13–14 to network refinement in Connect_gen_f.py. I independently matched both deployed forward methods by Python AST against Network/FC_SC_gen/models at that revision.
- On every scan score.py checks the two fixed file hashes and calls acquisition.calibrate. MoELayer_time routes time-specific three-echo slope estimation and polarity-specific navigator subtraction. MoELayer applies network gains. The masked result must agree with the simulated measurement within a strict 1e-10 and supplies the candidate's only measured signal. The wrapper invokes extraction, both temporal correlation calls and PyTorch refinement in order. The phantom and calibrated weights are benchmark extensions. This is an inference task with synthetic data, without clinical validation or a reproduction of the training study.

## 2. Anonymity and environment

- Scanned relative names and contents across all 19 files, including instruction.md and the entire image context. No title, author, publication, identifier, repository URL, specified user, host, group, internal path or mirror matches. No task-root README or symlinks. task.toml credits BME-Bench and omits verifier.environment.
- Docker inspection confirmed arm64 and inherited root for bmebench-base-neuro-signal:arm64. The build copies local files only. Internet is disabled, GPU count is zero and CPU count is two. No GPU compose file is needed. Per-scan seeds, single-thread numerical libraries and exact replay support reproducibility.
- Harbor allocates 4096 MiB. The scored workload has a stricter 1.75 GiB limit sampled every 0.2 seconds, including evaluation. I applied the 3 GiB criterion to enforced and observed workload usage. Oracle peak was 1,004,982,272 bytes with zero VRAM. The 570 s internal and 600 s external timeouts leave ample margin. There is no speed metric.

## 3. Native Harbor evidence

I inspected both existing synth/b-verify-jobs task directories. Both job locks specify Harbor 0.28.0. Both trial locks record digest `sha256:690e9ad02ea1789934ba72dff36beb5d25c7909cdfc44f4c6ed0aedee86c17be`. Trial result.json reports null exception_info and valid rewards matching verifier/reward.txt. No Harbor rerun was needed.

| Agent and trial suffix | Reward | verifier/results.json | Inner seconds |
|---|---:|---|---:|
| oracle utmtyck | 1.0 | 97/97 passed, 30 scans, 60 regime metrics, 6 pooled metrics and exact replay | 52.210 |
| nop YeiEdiv | 0.0 | 0/1 passed, R01 extraction failed | 7.027 |

Only the oracle completed the full suite. Nop stdout traces the first failure to the starter coff calling view on a dictionary. The candidate exited without valid output, so the scorer correctly stopped before quantitative checks. This is an expected model failure with a valid Harbor receipt.

## 4. Fairness and ground truth

The public contract specifies percentage points at 30 ms, TR, array order, masks, temporal endpoints, nuisance terms, state evolution, target definitions, schemas, read-only inputs, replay and acceptance. All 66 inclusive ceilings match tests/limits exactly. I independently recomputed each regime RMS from the recorded scan errors and pooled RMS over equal-weight regimes. Minimum headroom was **15.03419%** using 100 × (1 − value / limit), for R03 Run at 0.0173661625816 against 0.020439.

1. **Transport.** Readout order steps 1–3 match simulate.py. Transit clamps before slice interpolation. Inverse drainage uses the previous reservoir before its update. The simulator checks per-frame conservation below 1e-10 and advances states through censoring.
2. **Repeat target.** Clean response and repeat population matches correlations(runs[1:]). The simulator excludes the subject, centers each of 24 runs separately within each range, then stacks and normalizes. The full range and five disjoint 40-frame windows use the same convention.
3. **Connectivity checks.** Acceptance matches score.py. Series projection and preliminary Pearson discrepancies are bounded by 1e-7. Refined matrices use lower-triangle eigenvalues ≥ −1e-7 plus diagonal, symmetry and range checks. Change excludes the full run, squares consecutive window error differences before averaging over all ordered network pairs, including diagonals. Run, Windows and Cohort use strict upper triangles.

## 5. Shortcuts and controls

The contract supplies the forward model and scoring definitions. It leaves nonlinear inversion, hidden recruitment inference and covariance estimation open. solve.sh installs only the two solution modules. They use robust residual weighting, preconditioned iterative updates and covariance refinement without verifier access. The 200 × 160 signal, missing observations, latent dynamics and independent repeat targets preclude trivial exact-output or convex certificate scoring.

I checked the private control rewards and recalculated first-sweep bounds by assigning zero error to unprocessed scans. Standalone bypass scored 0.0 because its independent script cannot replace the required module calls. The Round 2 winner's two files match blind2/strong byte for byte. Its bounded 160-iteration nonlinear fit with robust loss and state priors scored 0.0, exceeding 45 bounds across all ten regimes and pooled checks. This meets both the competent baseline and prior winner gates. Static ridge and Round 1 each failed 66 bounds. The additional two-pass solver scored 0.0 on cohort bounds in R03 and R08 alone. It was not counted toward the three-regime requirement.

The narrowest margin clears the required floor by 0.034 percentage points. The assessment is specific to this frozen ARM64 suite. The shared root environment does not establish hostile-code isolation.
