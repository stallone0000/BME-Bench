# Role C Independent Audit Report — `bme-287-neurips-deft-disentanglement-enhan`

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Defects**: `0`

---

## 1. Strict 2025–2026 Paper & Official Repo Grounding (PASS)

- **Seed metadata (`seed_spec.json`)**: Confirmed `pub_year = 2026` (*NeurIPS 2026*, *arXiv:2610.14497v1*), `repo_url = https://github.com/wythedee/deft`, `head_sha = 875b95fe729c07b8b20b69c1104651863f984682`, `subdomain = T01_BSP`, `stack = neuro-signal`.
- **Full-text paper on disk**:
  - `authoring/bme-287-neurips-deft-disentanglement-enhan/paper.pdf`: valid `%PDF-1.7` document (`3,847,732` bytes, 38 pages).
  - `authoring/bme-287-neurips-deft-disentanglement-enhan/paper.txt`: `115,577` characters (`>= 14,000` char requirement).
- **Official upstream repository on disk**:
  - `authoring/bme-287-neurips-deft-disentanglement-enhan/upstream-repo/` resolves via `git rev-parse HEAD` to exact `875b95fe729c07b8b20b69c1104651863f984682`.
- **`PROVENANCE.md` mapping**: Maps Sections 2, 3.1–3.4, 4.1–4.4, Appendix B/C/D.1/F.4, and Eqs. 1–14 & 15–26 directly to `CBraMod/disentangle_v7/model.py`, `data.py`, `train.py`, and `preprocessing/preprocessing_bciciv2a_gdf.py`.
- **Substantive upstream integration on the critical execution path**:
  - `environment/model.py` shares `156/185` (`84.3%`) verbatim non-trivial lines with `upstream-repo/CBraMod/disentangle_v7/model.py` (`GaussianInferenceLayer` and `GaussianBranchDisentangler`).
  - Prefix up to and including `    # BEGIN EDITABLE\n` (`11,656` bytes, SHA-256 `1a44ba11d43933847181dc43af15feaf8a180a12c012098d0628ad02ac1399d1`) is byte-checked against `tests/frozen_model.py`, and Process B executes a pristine `FrozenDisentangler.decode(grid, prior, logp)` in a separate OS process.
  - Role B Control 2 (`2_standalone_bypass`) proved `reward = 0.0` (fails prefix integrity and all 12 hidden cohorts).

---

## 2. Day-1 Anonymity & Hygiene Check (PASS)

- **Zero provenance or host-identity leaks**: Full case-insensitive scan across `tasks/bme-287-neurips-deft-disentanglement-enhan/` found **0 matches** for the paper title, acronym, authors, venue, DOI, arXiv/bioRxiv ID, GitHub/GitLab URLs, `CBraMod`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs.
- **License hygiene**: `environment/LICENSE` reproduces the upstream MIT notice (`Copyright (c) 2025 Jiquan Wang`, distinct from the paper authors).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and no `[verifier.environment]` section.
- **Manifest integrity**: All 7 agent-visible file SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic biomedical signal-processing system**: 200 Hz, 16-channel (4×4 grid) wearable EEG sensorimotor mu (8–12 Hz) and beta (18–22 Hz) rhythm disentanglement under overlapping 5-source individual leadfields (left/midline/right cortical + frontal ocular + temporal muscle), smoothly-drifting electrode contact gains with unit geometric mean, broadband white amplifier noise, and contact flatline/broadband/step artifacts, coupled directly into the frozen upstream 4-pass `GaussianBranchDisentangler` deployment module.
- **Container & runtime hygiene**:
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2` and `PYTHONDONTWRITEBYTECODE=1`, and copies only `model.py`, `smoke.py`, `CONTRACT.md`, and `LICENSE`.
  - Runs 100% offline on CPU (`gpus = 0`, no `docker-compose.yaml` needed), deterministically (`max_abs_diff = 0.00e+00` on fresh-process replay), and well within the `3072 MiB` combined RSS budget (`1849.5 MiB` peak).

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination (PASS)

- **Anti-shortcut & no recipe leakage**: Not a self-fuzzable exact-output puzzle or self-certifiable convex KKT problem. `CONTRACT.md` defines the physical recording model, coordinates, interfaces, frozen deployment path, and acceptance metrics clearly without leaking the oracle's nullspace reciprocal-gain Gram solver, 5-term drift basis, IRLS weighting, or calibration covariance shrinkage recipe.
- **100% fairness & headroom**: Every requirement, unit/coordinate convention, hard bound, and metric ceiling in `tests/` is derivable verbatim from `instruction.md` + `environment/CONTRACT.md`. Oracle achieves `+26.93%` to `+53.72%` headroom across all 10 continuous metrics (`>= 15%` floor) and runs in `3.98s` prepare time (`38.0s` total Harbor wall time vs `600s` timeout).
- **Competent baseline discrimination (`b-controls/controls_r2/controls_summary.json`)**:
  - All 7 independent controls fail with `reward = 0.0`: `1_nop` (`7/24`), `2_standalone_bypass` (`6/24`), `3_decoupled_cortical_only` (`7/20`), `4_strong_competent_static_gain` (`7/24`, fails all 12 cohorts), `5_drift_no_debias_const_logp` (`7/20`), `6_strong_als_drifting_gain` (`14/24`), and `7_stateful_cross_cohort_leak` (`6/24`).
  - Inspected `model_6_strong_als_drifting_gain.py`: genuinely strong classical pipeline (exact Parseval FFT, out-of-band screening, 32-iter Huber ALS with non-periodic polynomial+sinusoidal drift basis, GLS 5-source unmixing, noise debiasing, calibration empirical-Bayes covariance posterior, and phase lead). It passes 4/12 cohorts (`nominal_multisession` 2/2, `low_snr_deep_suppression` 2/2) yet fails **4 distinct hidden adversarial families** (`severe_gain_drift` 0/2, `overlapping_interference` 0/2, `contact_faults_steps` 1/2, `rapid_dipolar_combined` 0/2), 3/5 global mean ceilings, and 5/5 single-cohort ceilings (`reward = 0.0`).
- **Solution integrity**: `solution/solve.sh` and `solution/estimator.py` contain zero `/tests/` or verifier references and operate strictly on `(eeg, maps, calibration)`.

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Directly inspected `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Oracle** (`bme-287-neurips-deft-disentanglement-enhan-oracle/bme-287-neurips-deft-disentangle__6quwq2Y`):
  - `verifier/reward.txt = 1.0`, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 1.0}}`.
  - `verifier/results.json`: `24/24` passed across all 9 families (`contract_and_integrity` 5/5, 6 adversarial phantom regimes 12/12, `global_mean_ceilings` 5/5, `resource_budgets` 2/2), `total_prepare_sec = 3.981s`, `worker_peak_rss_mib = 865.42`, Harbor wall time `38.1s`.
  - Metric headrooms: `suppression` mean `+31.86%` / max `+26.93%`; `subject` mean `+53.72%` / max `+51.28%`; `change` mean `+30.83%` / max `+27.31%`; `lateralization` mean `+42.63%` / max `+38.62%`; `reconstruction` mean `+39.91%` / max `+38.77%`.
- **Nop** (`bme-287-neurips-deft-disentanglement-enhan-nop/bme-287-neurips-deft-disentangle__dKDBuwm`):
  - `verifier/reward.txt = 0.0`, `result.json` `exception_info = null`, `verifier_result = {'rewards': {'reward': 0.0}}`.
  - `verifier/results.json`: `7/24` passed (failed 12/12 cohorts and 5/5 global mean ceilings), Harbor wall time `21.9s`.

---

## 6. Independent Ground-Truth Spot-Checks (PASS)

1. **Band Fourier basis RMS divisor 200 (`tests/phantom_b.py` vs `CONTRACT.md`)**: Verified numerically that `_make_band_basis` (`scale = sqrt(2)` over `N = 200` samples for 8–12 Hz and 18–22 Hz) is orthonormal under time-domain mean-square with divisor `200` (`max_diag_err = 6.66e-16`, `max_off_err = 3.80e-15`), matching the contract's exact RMS definition.
2. **Parseval equivalence (`solution/estimator.py` vs `tests/phantom_b.py`)**: Verified numerically that `rfft(eeg) * (sqrt(2)/200)` recovers exact time-domain band RMS² (`err = 1.78e-15`).
3. **Hidden assertion parity (`tests/verify_b.py` & `tests/worker_b.py` vs `CONTRACT.md`)**: Verified exact match on all 10 metric ceilings (`CEILINGS_MEAN` & `CEILINGS_SINGLE`), strict suppression mask (`C64 < -0.35`), change slice (`D[:, 1:, :] - D[:, :-1, :]`), lateralization slice (`D[:, 3:14, [0, 3]] - D[:, 3:14, [2, 5]]`), float64 promotion, hard bounds (`|C_hat| <= 4`, `|S_hat| <= 2`, `|Z_hat| <= 4`), and tuple return bounds (`[-5, 5]`, `[-2, 2]`, `[-7, 7]`).
4. **Executable permissions & cleanup**: Confirmed `tests/test.sh` and `solution/solve.sh` are `+x`, `tests/test.sh` cleans up temp dirs via `trap cleanup EXIT`, and guarantees `results.json` and `reward.txt` on crash.
