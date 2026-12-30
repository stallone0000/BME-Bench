# Role C Independent Quality, Real-BME-Systems & Anonymity Audit Report

- **Task ID**: `bme-176-iclr-autoregressive-visual-decodin` (Round 2)
- **Theme / Stack**: `T07_NRE` / `neuro-signal` (`linux/arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026`, venue `ICLR`, paper *Autoregressive Visual Decoding from EEG Signals* (`arXiv:2602.22555v2`), official repository `https://github.com/ddicee/avde`, pinned commit `3be06a90ae69932c203bf4ae45d90803d8e752ed`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.pdf`: exists on disk (20 MiB, valid PDF v1.7 document).
  - `authoring/bme-176-iclr-autoregressive-visual-decodin/paper.txt`: exists on disk (**60,232 bytes**, well above the 14,000-char minimum), verified full text of the ICLR 2026 paper.
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping of paper sections/equations (§2.1 (1)–(3), §2.2 (4)–(5), §2.3 (6)–(8), §§3.1–3.5, Appendix B–E) to upstream repo files (`models/var_eeg.py`, `models/basic_var.py`, `models/quant.py`, `models/helpers.py`, `models/labram.py`, `eeg_data/preprocess_utils.py`, etc.) with exact extracted line ranges and calibration reproducibility details.
- **Upstream Repo & Critical-Path Integration**:
  - `upstream-repo/` exists on disk with exact `git rev-parse HEAD` == `3be06a90ae69932c203bf4ae45d90803d8e752ed`.
  - Independent execution of `check_upstream.py` confirmed: `"Clean source extraction and all frozen files match the archived starter."`
  - All 6 frozen files in `tasks/bme-176-iclr-autoregressive-visual-decodin/environment/` and the 6,448-byte frozen prefix of `models/var_eeg.py` match the SHA-256 digests enforced by `tests/run_verify.py` byte-for-byte.
  - Substantive execution on the critical path is proven by `ctrl2_standalone_bypass == 0.0` (blocked by block forward hooks, masked teacher-forcing consistency, `head.bias` perturbation, and quantizer reconstruction-path perturbation).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)

- **Agent-Visible & Task-Tree Scan (`tasks/bme-176-iclr-autoregressive-visual-decodin/`)**:
  - Recursive case-insensitive scan across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`, plus `strings` inspection of `environment/instrument.npy`, confirmed **zero leaks** of:
    - Paper title, authors (`Sicheng Dai`, `Hongwang Xiao`, `Shan Yu`, `Qiwei Ye`), venue (`ICLR`), DOI, arXiv/bioRxiv ID (`2602.22555`), repo slug/URL (`ddicee/avde`, GitHub/GitLab URLs), or external model/dataset names (`LaBraM`, `THINGS-EEG`).
    - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **`task.toml` Hygiene**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Dockerfile (`environment/Dockerfile`)**: Uses authorized base image `bmebench-base-neuro-signal:arm64`, preserves default root user, sets single-threaded deterministic BLAS/OMP variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), requires no GPU (`gpus = 0`), and executes 100% offline.
- **Authentic Biomedical Engineering Computation**:
  - Couples a multi-run 12-lead 200 Hz counterphase visual RSVP EEG + optical monitor diode acquisition model (spatially correlated AR(1) background noise, 29 physiological nuisance modes, command-locked 4D shared electrical pickup/mixing, within-run neural adaptation, recurring foil confusion, counterphase buffer reversals, and irrevocable two-deadline releases at `seen=4` and `seen=6`) directly into the upstream multi-scale block-causal autoregressive visual decoder (`VAREEG` + `VectorQuantizer2` residual quantization with frozen 76,049-parameter calibrated `instrument.npy`).
- **Resource Envelope**: Peak RSS `1672.76 MiB <= 3072 MiB` (well within `<= 3 GiB`), verifier runtime `69.50 s` (8.6x headroom under 600s timeout).

---

## 4. Anti-Shortcut, Fairness & Control Discrimination Audit (PASS)

- **No Recipe Leakage / Non-Triviality**: `environment/CONTRACT.md` specifies the physical generative law (Phantom Law), input/output contracts, gauge symmetry, masked render consistency, and grading ceilings without leaking any closed-form inference recipe. The problem requires joint discrete-continuous Bayesian inference over 60-state hidden Markov chains `(Z[r], F[r], g[r])` coupled by persistent latent vectors `(e, f, z)` plus KV-cached deterministic multi-scale autoregressive decoding.
- **Solution Integrity**: Audited `solution/solve.sh`, `solution/inverse.py`, and `solution/render.py`. Clean, self-contained reference implementation with zero reads of `/tests/`, zero environment tampering, and full adherence to input immutability and instrument hygiene.
- **Fairness & Oracle Headroom**: Every per-regime and pooled SLA meets or exceeds the `>= 15%` fair headroom bar (minimum individual regime headroom `+18.5%` on `R5` localized contrast; pooled headrooms `+19.9%` to `+26.4%`; zero flaky host-load timing microbenchmarks).
- **Wrong-Control Discrimination (Verified on Disk in `b-controls/r2_controls/out/`)**:
  - `ctrl1_nop` (Harbor `nop`): **0.0** (`5/34` passed)
  - `ctrl2_standalone_bypass`: **0.0** (`26/40` passed)
  - `ctrl3_decoupled_naive`: **0.0** (`39/81` passed; fails all 6 regimes + pooled)
  - `ctrl4_round1_winning_strategy`: **0.0** (`38/81` passed; fails gauge invariance + all 6 regimes + pooled)
  - `ctrl5_strong_no_pickup_z`: **0.0** (`39/81` passed; fails all 6 regimes + pooled)
  - `ctrl6_strong_unimodal_vi` (strong competent baseline with full physics): **0.0** (`42/81` passed; fails all 6 regimes + pooled)
  - `ctrl7_strong_2step_no_foil` (strong competent baseline): **0.0** (`42/81` passed; fails all 6 regimes + pooled)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Needed)

Inspected actual Harbor 0.28.0 trial outputs in `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-176-iclr-autoregressive-visual-decodin-oracle/bme-176-iclr-autoregressive-visu__5SvMg7N`)**:
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward == 1.0`
  - `verifier/results.json`: `81/81` passed across all 10 families (`F0_submission_boundary`, `F1_render_contract`, `F2_interface_symmetry_probes`, `F_regime_R0`–`R5`, `F9_pooled_and_resources`), `elapsed_sec = 69.5`, `peak_rss_mib = 1672.76`.
- **Nop (`bme-176-iclr-autoregressive-visual-decodin-nop/bme-176-iclr-autoregressive-visu__FD73kfm`)**:
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `verifier_result.rewards.reward == 0.0`
  - `verifier/results.json`: `5/34` passed (boundary + memory pass; all functional, render, symmetry, and regime suites fail), `elapsed_sec = 22.64`, `peak_rss_mib = 1278.98`.

---

## 6. Ground-Truth Spot-Checks (`tests/run_verify.py` vs `environment/CONTRACT.md`)

1. **Within-Run Neural Adaptation & Signal Scaling (`sample_observations` vs `CONTRACT.md`)**: Confirmed `A_adapt[j, m] = -depth * decay^(j - 1 - m)` for `m < j` exactly reproduces `d[j] = v[j] - depth * b[j]`, `b[j+1] = decay * b[j] + v[j]`, with `gain[r]` scaling `h` and `attention` (without `g[r]`/`polarity` on `attention`) and leaving `pickup` and `nuisance` unscaled. Exact match.
2. **Stationary AR(1) Background Noise Covariance (`sample_observations` vs `CONTRACT.md`)**: Confirmed `bg[:,:,0] = innov[:,:,0] / sqrt(1 - rho^2)` and `bg[:,:,t] = rho * bg[:,:,t-1] + innov[:,:,t]` yields exact stationary covariance `cov[c,d] * rho^|t-u| / (1 - rho^2)` including `rho = 0` (`rho^0 = 1`). Exact match.
3. **Counterphase Gauge-Invariance Probe (`run_interface_probes_family` vs `CONTRACT.md`)**: Confirmed relabeling by `l = (+1, -1, -1, +1, -1, +1)` flips signs of `polarity[r]`, `mixing[r]`, `diode[r]`, replaces `flip[r]` by `1 - flip[r]` where `l[r] != l[r+1]`, preserves `pickup`, and enforces `max(|dP|, |dM|) <= 1e-5` at both `seen=4` and `seen=6`. Exact match.
4. **Masked Render Consistency & SLA Tables (`verify_masked_consistency`, `REGIME_LIMITS`, `POOLED_LIMITS`, `evaluate_regime` vs `CONTRACT.md`)**: Confirmed area-interpolated context construction, softmax token barycenter via `q.embedding.weight`, `q.embed_to_fhat(..., all_to_max_scale=True, last_one=False)`, `0.0002` tolerance, exact regime classification hierarchy (`Dropout` -> `Restricted` -> `Low scatter` -> `Standard`), all 30 numeric ceilings, and float64 localized-contrast/root-Brier/pooled formulas match `CONTRACT.md` verbatim.

---

## Verdict

All authenticity, provenance, anonymity, fairness, Harbor 0.28.0 receipt, and control-discrimination gates pass with zero defects. Approved as **`ready_for_luna`** (score **97/100**).
