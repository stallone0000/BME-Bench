# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-161-iclr-se-diff-simulator-and-experie` (Round 1)

- **Task ID**: `bme-161-iclr-se-diff-simulator-and-experie` (`T01_BSP`, stack `neuro-signal`, Round 1)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects Found**: **0**

---

## 1. Iron Law — Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, venue `ICLR` (arXiv `2511.09895v2`). |
| `paper.txt` exists & `>= 14,000` chars | PASS | `authoring/.../paper.txt` exists (`81,585` bytes), SHA-256 matches `PROVENANCE.md`. |
| `paper.pdf` exists & valid PDF | PASS | `authoring/.../paper.pdf` is a valid PDF 1.7 document (`22` pages, `3,294,988` bytes); title and authors match `seed_spec.json` and `PROVENANCE.md`. |
| `PROVENANCE.md` section-to-code map | PASS | Maps Paper §§2.1–2.2, 3.1–3.3, 3.5, Appendices B, C, F (with equation numbers) to exact `upstream-repo/` files/lines (`vae/vae_model.py:77–105, 288–347`, `utils/simulator_trainer.py:79–116, 118–178`, `train.py`) and clearly documents Round 1 benchmark extensions. |
| `upstream-repo/` exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` == `dd0a476d490a1ae3dbfd346e9ce57820014ff907`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive upstream code on critical path | PASS | `environment/vae/vae_model.py` (`VAE_ResidualBlock`, `MiniDecoderMSE`) and `environment/utils/frontal.py` (`LEAD_IDX`, `interlead_constraint_loss`) are copied verbatim from `upstream-repo`; `environment/utils/simulator_trainer.py` preserves the exact DDPM clean-latent decoding path. All 6 immutable files match SHA-256 digests in both `PUBLIC-HANDOFF.md` and `tests/run_verifier.py`, and Role B's `final_ctrl2_bypass` confirms `standalone-bypass == 0.0` via forward pre-hook on `MiniDecoderMSE`. |

---

## 2. Day-1 Anonymity & Hygiene Audit

- **Zero Provenance / Identity Leaks**: Case-insensitive regex audit across the entire task directory (`tasks/bme-161-iclr-se-diff-simulator-and-experie/`: `instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **zero matches** for paper title/abbreviations (`SE-Diff`), authors, venue (`ICLR`), arXiv/bioRxiv/DOI IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), or task IDs (`bme-161`, `bme26`). Zero symlinks inside `tasks/`.
- **Public Surface Integrity**: Every SHA-256 digest in `PUBLIC-HANDOFF.md` matches the corresponding file in `tasks/bme-161-iclr-se-diff-simulator-and-experie/` byte-for-byte.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]` section, no task-root `README.md`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**:
  - **12-Lead Cardiac Electrophysiology Forward Plant (`utils/plant.py`)**: 5-landmark (P, Q, R, S, T) phase-wrapped Gaussian-derivative drive in mV/s integrated through a 500 Hz unit-decay ODE via `scipy.signal.lfilter` and projected from 8 independent physiological sources (I, II, V1–V6) to 12 leads via Einthoven/Goldberger matrix `M`.
  - **Causal Longitudinal Acquisition & Inverse Calibration (`utils/calibration.py`)**: Five-visit sequential state tracking with correlated 4-mode physiological evolution (`x_t = x_{t-1} + load @ z + sd * e` over electrical axis, respiratory, recovery, and activation modes), unknown $S_3$ limb terminal permutations, Wilson Central Terminal (WCT) chest reference bias, drifting causal IIR low-pass (`p`) and high-pass (`hp`) front-end filters, per-beat orthogonal trigger jitter, stationary AR(1) colored noise, abrupt step + burst motion artifacts, and 2–3 full precordial outages plus single-sign dropouts.
  - **Differentiable Physics-Informed Diffusion Supervision (`utils/simulator_trainer.py`)**: Exact PyTorch autograd propagation through upstream `MiniDecoderMSE` to `noise_estim` for dynamical ODE residuals, 6-lead frontal-plane Einthoven/Goldberger parent-coupling residuals (via upstream `utils/frontal.py`), and 16-pair log-FFT spectral residuals (`log(0.05 + |rfft|)` bins 1..24).
- **Container, Resource & Oracle Integrity**:
  - `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, preserves default `root` user, pins single-threaded numeric libs (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), and runs 100% offline deterministically (`A -> B -> A` replay within `1e-12`).
  - Harbor oracle combined peak RSS is **`1,849.08 MiB`** (`<= 3,072 MiB` / 3 GiB limit); runtime is **`106.87 s`** (`5.61x` margin under `600 s`).
  - Inspected `solution/solve.sh`, `solution/inverse.py`, and `solution/loss.py` in full: pure NumPy/SciPy/PyTorch causal information filter + exact autograd losses, zero `/tests/` access, zero cheating. No leftover temporary Docker images.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Non-Triviality & Zero Recipe Leak**: Joint non-convex inverse problem combining discrete $S_3$ limb-swap identification, nonlinear timing/width/jitter/pole estimation, AR(1)-whitened nuisance/step/burst rejection, and full $95 \times 95$ posterior covariance propagation across visits to reconstruct completely disconnected chest leads via spatial `load @ load.T` coupling. `CONTRACT.md` specifies all physics, acquisition equations, bounds, interfaces, metrics, and SLA ceilings unambiguously without leaking the solver algorithm.
- **Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)**:
  1. **Independent Invariant Audit of All 980 Hidden Visits**: Executed an offline read-only validation of `tests/workloads.py` across all 192 regime subjects + 4 extreme-corner boundary subjects (980 visits total) inside `bmebench-base-neuro-signal:arm64`: **0 contract invariant violations** across `u` (distinct, zero-sum, 5 neg/5 pos), `phase` (zero at sample 100, rate in `[45, 105]` bpm), `jitter` (`|j| <= 0.08`, orthogonal to `[1, u]`), filter poles (`p in [0.22, 0.72]`, `|p - dial| <= 0.115`, `hp in (0, 1)`), `rho in (0, 1)`, `sigma > 0`, enrollment bounds, physical `eta` bounds, `|V_true| <= 5 mV`, and missingness rules (`>= 4`/sign at enrollment, `>= 3`/sign on limbs and 2–3 full chest outages on follow-up).
  2. **Acquisition Chain Equations (`tests/workloads.py:55–64, 152–174`)**: Verified exact limb potential permutation `I' = l - r`, `II' = f - r`, WCT bias subtraction `V_j - bias[j,0] I' - bias[j,1] II'`, causal zero-state IIR recursions `L` (`[1-p]/[1,-p]`) and `H` (`[1,-1]/[1,-hp]`), and exact stationary AR(1) covariance `sigma^2 rho^|i-j|`.
  3. **Training Probe & Guidance Zero-Baseline (`tests/run_verifier.py:72–198`)**: Verified decoded-state `F = drive - h[..., :-1]`, non-projected Einthoven/Goldberger parent combinations, 16-pair `log(0.05 + |rfft|)` bins `1..24`, `2e-8 + 2e-7 * |ref|` scalar & 3-gradient checks, `Gzero` with `A = B = 0` (`F = -h[..., :-1]` and constant `log(0.05)` clean spectrum), and `MiniDecoderMSE` pre-hook checking `x0_pred` to `1e-12`.
  4. **SLA Ceilings & Boundary Stress**: All 30 `CEILINGS` in `tests/workloads.py` match `CONTRACT.md` identically. All 30 oracle continuous metrics have **`+15.65%` to `+35.47%`** headroom (`>= 15%` everywhere; minimum `+15.65%` on `Motion dropout:Voltage`). The 4 extreme-corner boundary subjects obey 100% of `CONTRACT.md` invariants and use generous stability ceilings (`12.0 uV`, `16.0 uV`, `5.5%`, where oracle has `+58.9%` to `+73.7%` headroom).
- **Verified Round-1 Discrimination Matrix (`authoring/.../b-controls/outputs/final_*`)**:
  - `nop` (Harbor): `reward = 0.0` (`3/40` pass, 8/8 families fail)
  - `final_ctrl2_bypass` (decoder bypass): `reward = 0.0` (`3/40` pass, 8/8 families fail)
  - `final_ctrl3_decoupled` (unwhitened OLS): `reward = 0.0` (`7/40` pass, 6/8 families fail, Pooled Voltage `144.06 uV`)
  - `final_ctrl4a_strong_huber` (perm + bias + p-search + Huber IRLS + diag prior): `reward = 0.0` (`7/40` pass, 6/8 families fail, Pooled Voltage `44.12 uV`, Outage `67.85 uV`)
  - `final_ctrl4b_ar1_diag` (ultra-strong baseline implementing every acquisition-chain mechanism + diagonal marginal Kalman only, omitting off-diagonal spatial/posterior covariances): `reward = 0.0` (`8/40` pass, 6/8 families fail — all 4 regimes + pooled + boundary; Pooled Voltage `18.54 uV` vs `5.68`, Outage `45.55 uV` vs `7.60`, Guidance `4.45%` vs `2.42%`)
  - `final_ctrl5_r0_winner` (Round-0 winning `gpt-6.2-sol` submission): `reward = 0.0` (`7/40` pass, 6/8 families fail; Pooled Voltage `160.04 uV`, Outage `235.98 uV`, Guidance `80.14%`)

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Both native Harbor 0.28.0 trials ran **after** the latest task file modification (`2026-12-30 12:42:08+08:00`) and share the exact `task_checksum` `8fdd1b5d2b2f472a5fea4fcae69cd458f86718511c5db11146ea8b9ab50a404f`:

- **Oracle** (`synth/b-verify-jobs/bme-161-iclr-se-diff-simulator-and-experie-oracle/bme-161-iclr-se-diff-simulator-a__yaZukjW`, finished `04:44:18Z` / `12:44:18+08:00`):
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward == 1.0`
  - `verifier/results.json`: **`40 / 40` passed** across all `8` hidden families (192 regime subjects + 4 boundary subjects = 980 visits), `elapsed_sec = 106.866 s`, `total_peak_rss_mib = 1849.08 MiB`.
- **Nop** (`synth/b-verify-jobs/bme-161-iclr-se-diff-simulator-and-experie-nop/bme-161-iclr-se-diff-simulator-a__CdELd7y`, finished `04:44:52Z` / `12:44:52+08:00`):
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward == 0.0`
  - `verifier/results.json`: **`3 / 40` passed** (`37` failed), `elapsed_sec = 9.231 s`, `total_peak_rss_mib = 1793.7 MiB`.

---

## 6. Final Decision

All iron-law 2025–2026 paper/repo grounding, anonymity, real-BME-systems authenticity, mathematical fairness, Round-1 discrimination (including R0-winner and ultra-strong diagonal-Kalman baseline failure), and native Harbor 0.28.0 receipt checks passed with zero defects. Approved as **`ready_for_luna`** (`score = 97`).
