# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-208-neurips-spera-spherical-prior-eeg`

## Verdict
- **Status**: `ready_for_luna`
- **Score**: `96 / 100`
- **Defects**: `0`
- **Harbor 0.28.0 Receipts Verified**: `oracle = 1.0` (`90/90`, `103.89 s`, `610.2 MiB`), `nop = 0.0` (`7/8`, `0.06 s`), `exception_info = null` on both.

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Year**: `pub_year = 2026` in `seed_spec.json` (`in (2025, 2026)`).
- **Full-Text Paper Assets on Disk**:
  - `paper.txt`: `169,322` bytes (`>= 14,000` chars requirement satisfied).
  - `paper.pdf`: valid PDF 1.7 (`48` pages, `14,618,033` bytes; metadata matches title *"SPERA: Spherical Prior EEG Foundation Model with Geometry- and Frequency-Aware Latent Prediction"* and authors Minsu Kim et al.).
- **Official Upstream Repository**:
  - `upstream-repo/` exists on disk and `git rev-parse HEAD` resolves to exact `8fcefeda3d5021148376ac82599f6219a6f5f732`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Provenance Mapping (`PROVENANCE.md`)**:
  - Concretely maps paper sections, equations, and tables (§3.1 Fig 1, Eq 1; §3.2; §3.3 Eqs 2–4, App F.2–4 Eqs 7–8, Table 25; §3.4 Eqs 5–6; §4.1–4.3, App H.1–2) to upstream modules (`spera/encoder.py`, `spera/layers.py`, `spera/spatial.py`, `spera/config.py`, `spera/rsreg.py`, `spera/pretrain/utils.py`) and records PolyForm Noncommercial 1.0.0 attribution separately from the blind solver workspace.
- **Substantive Critical-Path Integration**:
  - Direct `diff -u` inspection confirms `environment/eeg/{config,layers,spatial,encoder,views}.py` directly vendors the upstream `EEGModelConfig`, `TimePatchEmbed`, `SwiGLU`, `MultiheadSelfAttentionRoPE`, `CoordMLPEmbedding`, `LegendreAnchor`, `PairwiseLegendreBias`, `DividedSpatiotemporalBlock`, `FullAttentionBlock`, `EEGEncoder`, `compute_logspec_view`, and `encode_teacher_targets` (removing only training/checkpoint code and identifying comments).
  - `verify.py` verifies exact SHA-256 digests and byte lengths for all four fixed modules (`__init__.py`, `config.py`, `layers.py`, `views.py`) and exact prefix bytes through `# BEGIN EXTENSION\n` in `spatial.py` and `encoder.py`. All 6 hashes match disk files verbatim.
  - `standalone-bypass` fails `0.0` (`10/133`, failing both `anti_bypass.lead_field_degree8` and all 120 recordings), proving genuine critical-path dependence on `PairwiseLegendreBias`.

---

## 2. Day-1 Anonymity & Environment Hygiene Check (PASS)
- **Zero Provenance / Paper / Repo Leaks**: Deep case-insensitive grep across all of `tasks/bme-208-neurips-spera-spherical-prior-eeg/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) confirmed zero occurrences of paper title, author names (`Minsu`, `Ye-Sung`, `Hyeseong`, `Wooseok`, `Joshua Lee`, `Chang-Hwan`), venue (`NeurIPS`), acronym (`SPERA`), `arXiv`/`2610.10571`, `bioRxiv`, DOI, `GitHub`/`GitLab`/`sees4321`, `PolyForm`, or task-ID leaks in agent-visible files.
- **Zero Host / Infrastructure / Mirror Leaks**: Zero occurrences of local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity Gate (PASS)
- **Biomedical Engineering Authenticity**: Authentic neuro-signal inverse problem built on the upstream spherical-prior Legendre EEG architecture (`PairwiseLegendreBias`, `LegendreAnchor`, `EEGEncoder`, `compute_logspec_view`). The solver must recover calibrated posterior ensembles of clean common-average scalp EEG waveforms and discrete joint posteriors over split-bank burst start offsets and electrode-level AR(1) contact faults from dynamically rewired bipolar incidence trees under ocular dipole interference and persistently absent scalp sites, evaluated on waveform accuracy, frozen spherical-prior transformer latent features, spectral-relation KL divergence, 1–45 Hz log-power CRPS, and diagnostic NLL/Brier scores.
- **Container & Resource Compliance**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread CPU pins (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`), and runs 100% offline deterministically on CPU.
  - Peak RSS measured at `610.2 MiB` (`<= 3072 MiB` limit).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **Anti-Shortcut & No Recipe Leakage**: The problem is a coupled switching linear-Gaussian dynamical system (SLDS) with cross-gate continuous oscillator dynamics, split-bank unknown burst offsets, correlated AR(1) contact faults, ocular dipole artifacts, and nonlinear frozen-probe ensemble evaluation. `CONTRACT.md` specifies the physical generative law ("Phantom law"), interfaces, hard bounds, and metric definitions without leaking solver recipes (e.g., Schur complement marginalization, banded Cholesky precision smoothing, or antithetic sampling).
- **100% Contract Fairness**: Every hard invariant, unit convention, metric formula, and threshold in `tests/verify.py` is explicitly specified in `instruction.md` and `environment/CONTRACT.md`.
- **Oracle Headroom**: Minimum headroom across all 78 continuous SLA checks (6 pooled + 72 per-regime) is **`16.07%`** (`pooled.latent`: `0.281166 <= 0.335`), exceeding the `>= 15%` fair oracle headroom bar with zero flaky timing microbenchmarks.
- **Wrong-Control Discrimination (Independently Verified in `b-controls/logs/`)**:
  - `nop`: `0.0` (`7/8`, fails `anti_bypass.lead_field_degree8`)
  - `standalone-bypass`: `0.0` (`10/133`, fails all 14 families)
  - `decoupled-static`: `0.0` (`12/90`, fails 13 families — all 12 regimes + pooled)
  - `competent-rts-point` (competent classical RTS smoother, `S=1`): `0.0` (`68/90`, fails 12 families — 11/12 regimes + pooled on `latent`, `power`, `clock`, `contact`)
  - `competent-decoupled-kf-ffbs` (strong decoupled per-gate KF + Carter-Kohn FFBS, `S=16`): `0.0` (`88/90`, fails `R07_severe_bridge_fault` and `pooled_suite_slas` on `clock`)
- **Solution Integrity**: `solution/solve.sh`, `solution/field.inc`, `solution/recover.inc`, and `solution/inference.py` contain zero test-reading, caching, or cheating; `solve.sh` cleanly appends below `# BEGIN EXTENSION` and installs `inference.py`.

---

## 5. Verified Native Harbor 0.28.0 Receipts (NO Redundant Re-Run)
Inspected artifacts directly in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle (`bme-208-neurips-spera-spherical-prior-eeg-oracle/bme-208-neurips-spera-spherical__GSvsKiz`)**:
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info = null`, `reward_valid = true`, `task_checksum = 984d7d679550a5f86700dbac945bb1142b5756869661491d81a3007477c15c65`
  - `verifier/results.json`: `90 / 90` passed, `120` recordings evaluated across 12 independent regimes, `elapsed_sec = 103.89` (`5.78×` timeout margin vs `600 s`), `peak_rss_mib = 610.2`.
- **Nop (`bme-208-neurips-spera-spherical-prior-eeg-nop/bme-208-neurips-spera-spherical__Z8eiZwR`)**:
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info = null`, `reward_valid = true`, identical `task_checksum = 984d7d679550a5f86700dbac945bb1142b5756869661491d81a3007477c15c65`
  - `verifier/results.json`: `7 / 8` passed (`anti_bypass.lead_field_degree8` fails with `NotImplementedError`).

---

## 6. Direct Ground-Truth Spot-Check (`tests/verify.py` vs `CONTRACT.md`)
1. **`lead_field` Standardization & Precision (`verify.py` L129–138 vs `CONTRACT.md` Integration §1)**: Confirmed exact sensor-then-pole concatenation `[xyz, poles]` with leading batch dim, native float32 forward pass through an isolated `_ref_eeg` `PairwiseLegendreBias`, float64 column mean subtraction and population std (`ddof=0`) division, and `<= 2e-5` max absolute error check plus adversarial pure degree-8 Legendre calibration check.
2. **Phantom Law Generative Model & Domain Bounds (`verify.py` L232–549 vs `CONTRACT.md` Recording/Phantom Law)**: Confirmed exact counterclockwise rotation dynamics $u_t = d R(2\pi f/200) u_{t-1} + \sqrt{1-d^2}\epsilon_t$, clean $X$ excluding ocular maps, exact tree-structured incidence matrices (`M` rows over `M+1` electrodes), AR(1) electrode-level contact artifact added prior to differencing, exact split-bank shift/zero-padding (`:M//2` full vs `M//2:` shifted by `d in [0, g]`), and all 12 regimes strictly within domain bounds (`C in [10,32]`, `K in [4,10]`, `M in [4,10]`, `L in [10,25]`, `P in [1,6]`, exact `200*P % L == 0`).
3. **Frozen Probe Metrics — Relation KL, Power CRPS & Diagnostics (`verify.py` L601–668 vs `CONTRACT.md` Measurement §§1–6)**: Confirmed exact `encode_teacher_targets` float32 evaluation, exact `compute_logspec_view(..., fs=200)` temperature `0.1` off-diagonal softmax KL with `1e-30` floor, exact periodic Hann length-200 unnormalized rFFT natural log power over integer bins `1..45 Hz` inclusive (`[:, 1:46]`) with exact $O(S \log S)$ sorted identity for CRPS pairwise term $\frac{2}{S^2}\sum_k (2k-S+1)u_{(k)}$, and exact NLL (pooled) / RMSE-Brier (regime) diagnostic aggregations matching all 12 ceilings in `CONTRACT.md`.
