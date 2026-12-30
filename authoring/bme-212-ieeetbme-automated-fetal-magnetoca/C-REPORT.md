# Role C Independent Quality, Real-BME-Systems Authenticity & Anonymity Audit — `bme-212-ieeetbme-automated-fetal-magnetoca`

- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`96 / 100`**
- **Real Defects**: **0**
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (CPU, `bmebench-base-neuro-signal:arm64`)

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification (PASS)
- **`seed_spec.json`**: Confirmed `pub_year = 2026` (IEEE TBME 2026, DOI `10.1109/tbme.2026.3745242`, `arXiv:2610.32682v1`), `repo_url = https://github.com/mli-lab/fetal_magnetocardiography`, `head_sha = fad13fa8099e3bbdd00e4aa9901e79d5fba668ba`.
- **Full-Text Paper Artifacts**:
  - `authoring/bme-212-ieeetbme-automated-fetal-magnetoca/paper.txt` exists on disk (**85,215 bytes**, well above the 14,000-char minimum) with authentic full paper text.
  - `authoring/bme-212-ieeetbme-automated-fetal-magnetoca/paper.pdf` exists on disk and is a valid PDF 1.7 document (`%PDF-`, 29 pages).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete section/equation/figure-level mapping (§2.1 Fig. 1, §2.2 S1–S3, §2.2.4 Eq. 1, §2.3 Eqs. 2–4, §2.4 Eqs. 5–6 & S6, §2.4.1 Eqs. 7–9 & S3, §2.5/§§3.2–3.6, §3.1 Fig. 3 & S5) directly to upstream repo modules (`fmcg/fitting/field_model.py`, `fmcg/signal/whitening.py`, `fmcg/fitting/inverse_solver.py`, `fmcg/fitting/_inverse_utils.py`, etc.).
- **Upstream Repo & Source Integration**:
  - `authoring/bme-212-ieeetbme-automated-fetal-magnetoca/upstream-repo/` exists on disk; `git rev-parse HEAD` independently verified as `fad13fa8099e3bbdd00e4aa9901e79d5fba668ba`.
  - `diff -u` confirmed `environment/fmcg/fitting/field_model.py` (`ForwardModel.forward_linear`, `forward_temporal`) and `environment/fmcg/signal/whitening.py` (`get_whitening_matrix`) are genuine trimmed CPU extractions from the upstream repository (omitting only `matplotlib`/plotting dependencies) executing on the critical reconstruction path (`reconstruct.py` → `InverseSolver` → `solver.lead` → `ForwardModel.forward_linear` → `recover`).
  - Role B's `ctrl2_standalone_bypass` failed `upstream_forward_model_executed` (`calls={'forward_linear': 0, 'lead': 4, 'recover': 4}`) and all 78 scoring checks (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)
- Ran a full recursive case-insensitive scan over the entire `tasks/bme-212-ieeetbme-automated-fetal-magnetoca/` tree for paper title, all 10 author surnames, venue/IEEE/TBME, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, repo/lab names, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), internal group (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`): **0 matches (100% clean)**.
- Confirmed zero symlinks and zero archive files inside `tasks/bme-212-ieeetbme-automated-fetal-magnetoca/`.
- `task.toml`: Confirmed `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `verifier.timeout_sec = 600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, and no `[verifier.environment]`.
- GPLv3 `environment/COPYING` and anonymous `environment/NOTICE` preserved cleanly.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic BME Physics & Signal Processing**: Genuine two-source moving fetal/maternal magnetocardiography (fMCG) Biot-Savart magnetic dipole inverse reconstruction problem grounded in the upstream `fmcg` forward operator and empty-device noise whitening. Requires coupled 12-block moving-dipole localization, unflagged single-channel transient rejection, spatially correlated/colored background suppression, and signed 3D vectorcardiogram moment recovery generalizing to withheld unobserved magnetometer axes (`~mask`) while preventing maternal-to-fetal beat leakage on maternal R-peak event windows (`E`).
- **Container & Resource Hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps default `root` user, enforces 2-thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline deterministically on CPU, and peaks at `586.8 MiB` RSS (`<= 3072 MiB` limit). Zero stray Docker containers or temporary verify images remain.

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **No Recipe Leakage / Non-Triviality**: `instruction.md` and `environment/CONTRACT.md` specify all physical conventions, data shapes, validity bounds, and scoring formulas without leaking closed-form solution recipes (no mention of projected Gauss-Newton variable projection, conditional-innovation Cholesky downdating, 4-band local Wiener cutoffs, or 5-wave Gaussian VCG beat-template Gauss-Newton posteriors).
- **100% Fairness & Oracle Headroom**:
  - Every validity bound, unit conversion, formula, and ceiling in `tests/verify.py` matches `CONTRACT.md` verbatim.
  - All 6 pooled metrics achieve **`22.85%–28.22%`** fair oracle headroom (`>= 15%`), and all 72 regime metrics achieve **`>= 21.34%`** headroom (minimum: `R11_boundary_distant` `location` at `0.881040 <= 1.1200`, `21.34%` headroom). Zero flaky host-load timing gates.
- **Discrimination Controls (Verified in `b-controls/controls_summary.json` & `run_controls.py`)**:
  - `ctrl1_nop`: **`0.0`** (12/14 pass)
  - `ctrl2_standalone_bypass`: **`0.0`** (27/106 pass; fails `upstream_forward_model_executed` + all 78 metric checks)
  - `ctrl3_decoupled_static`: **`0.0`** (28/106 pass; fails all 6 pooled + all 72 regime checks)
  - `ctrl4_strong_competent_baseline` (median-MAD despiking + static `W` + multi-start L-BFGS-B per-block VarPro + GLS + Butterworth LP45): **`0.0`** (28/106 pass; fails all 6 pooled + all 72 regime checks across all 12 regimes)
  - `ctrl5_ultra_strong_multiband_wiener` (projected Gauss-Newton + conditional-innovation channel rejection + 4-band noise-calibrated local Wiener on both sources): **`0.0`** (64/106 pass; fails 4/6 pooled axes and 38 regime checks across all 12 regimes)
- **Oracle Integrity (`solution/`)**: Inspected `solution/solve.sh`, `solution/positions.py`, and `solution/moments.py` — zero `/tests/` access, zero hardcoded seeds/tables, preserves exact 1,793-byte prefix before `    def solve(`.

---

## 5. Role B Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Check (PASS)
- **Harbor `oracle` (`synth/b-verify-jobs/bme-212-ieeetbme-automated-fetal-magnetoca-oracle/bme-212-ieeetbme-automated-fetal__UrkUYur`)**:
  - `verifier/reward.txt == 1.0`
  - `result.json`: `exception_info == null`, `verifier_result == {"rewards": {"reward": 1.0}}`
  - `verifier/results.json`: **106 / 106 checks passed**, **480 / 480 recordings scored**, `elapsed_sec = 25.754 s` (`23.3×` headroom vs `600 s` timeout), `peak_rss_mib = 586.8 MiB`.
- **Harbor `nop` (`synth/b-verify-jobs/bme-212-ieeetbme-automated-fetal-magnetoca-nop/bme-212-ieeetbme-automated-fetal__5VNZtFS`)**:
  - `verifier/reward.txt == 0.0`
  - `result.json`: `exception_info == null`, `verifier_result == {"rewards": {"reward": 0.0}}`
  - `verifier/results.json`: **12 / 14 checks passed (2 failed)**, `elapsed_sec = 0.763 s`.
- **Direct Ground-Truth Spot-Checks Executed**:
  1. **Biot-Savart Forward Leadfield Identity**: Executed inside `bmebench-base-neuro-signal:arm64` on perturbed/permuted sensors with dropped sites and channels; `verify.forward_lead_full_np` matches upstream `InverseSolver.lead` (`ForwardModel.forward_linear * 1e-3`) to `max_abs_diff = 1.110e-16` (`rel_diff = 3.395e-16`) on observed channels (`mask`) and `1.110e-16` on withheld unobserved fetal axes (`~mask`).
  2. **Fixed-File & Prefix SHA-256 Hashes**: Independently hashed all 6 fixed files plus the exact 1,793-byte prefix of `environment/fmcg/fitting/inverse_solver.py` before `    def solve(` — 100% exact match to `tests/verify.py` constants.
  3. **Maternal Event Set `E` & Forward-Difference `D`**: Verified `tests/verify.py` implements IEEE round-half-to-even (`round(tr * 250.0)`), discards out-of-range centers, takes the boolean union of `[idx-4, idx+4]` clipped to `[0, 2999]` (overlapping windows counted once), and applies `np.diff(..., axis=0)` across all `T=3000` chronologically flattened samples including block boundaries — matching `CONTRACT.md` verbatim.
