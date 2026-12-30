# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-161-iclr-se-diff-simulator-and-experie`

- **Task ID**: `bme-161-iclr-se-diff-simulator-and-experie` (`T01_BSP`, stack `neuro-signal`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Real Defects Found**: **0**

---

## 1. Iron Law — 2025–2026 Paper & Official Upstream Repo Grounding

| Check | Status | Evidence |
|---|---|---|
| `pub_year in (2025, 2026)` | PASS | `seed_spec.json`: `pub_year = 2026`, venue `ICLR` (arXiv:2511.09895v2). |
| `paper.txt` exists & `>= 14,000` chars | PASS | `authoring/.../paper.txt` exists (81,585 bytes), SHA-256 `7ac2d2b7943686169ca15fdecd71b0db937d2c716c1b038f653516cbb9853c68`, matches `PROVENANCE.md` and paper text. |
| `paper.pdf` exists & valid PDF | PASS | `authoring/.../paper.pdf` is a valid PDF 1.7 document (22 pages), title/authors match `seed_spec.json`, SHA-256 `7e9e292e86d9cb2bcf872b120959c933a5c0b4a4778d8a9d97bbf1cea275b161`. |
| `PROVENANCE.md` section-to-code mapping | PASS | Maps Paper §§2.1–2.2, 3.1–3.3, 3.5, Appendices B, C, F (with equation numbers) to exact files/lines in `upstream-repo/` (`vae/vae_model.py:77-105, 288-347`, `utils/simulator_trainer.py:79-116, 118-178`, `train.py`) and clearly documents benchmark scope & extensions. |
| `upstream-repo/` exact `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` == `dd0a476d490a1ae3dbfd346e9ce57820014ff907`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive upstream code on critical path | PASS | `environment/vae/vae_model.py` (`VAE_ResidualBlock`, `MiniDecoderMSE`) and `environment/utils/frontal.py` (`LEAD_IDX`, `interlead_constraint_loss`) are copied verbatim from `upstream-repo`; `environment/utils/simulator_trainer.py` preserves the exact DDPM `x0_pred` clean-latent decoding path. Role B verified `ctrl2_standalone_bypass == 0.0` (forward hook on `MiniDecoderMSE` catches bypass) and all 6 immutable files match SHA-256 digests. |

---

## 2. Day-1 Anonymity & Hygiene Check

- **Zero Provenance / Identity Leaks**: Case-insensitive regex audit across all files in `tasks/bme-161-iclr-se-diff-simulator-and-experie/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`) returned **zero matches** for paper title/abbreviations (`se-diff`), authors, venue (`ICLR`), arXiv/bioRxiv/DOI IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, or domestic mirror URLs.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, no `[verifier.environment]` block, and no task-root `README.md`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Computation**:
  - Coupled 12-lead dynamical ECG forward model (`utils/plant.py`): phase-locked 5-landmark (P, Q, R, S, T) Gaussian-derivative drive in mV/s integrated through a 1-second decay ODE at 500 Hz via `scipy.signal.lfilter` and projected from 8 independent physiological sources (I, II, V1–V6) to 12 leads via Einthoven/Goldberger matrix `M`.
  - Realistic acquisition-artifact inverse calibration (`utils/calibration.py`): joint nonlinear recovery of morphology `(c, d, w, A, B)` and unobserved orthogonal trigger phase jitter under missing leads (`NaN`), per-trace baseline offset + linear drift, heteroscedastic stationary AR(1) colored noise, and abrupt persistent step + onset white-noise burst contamination.
  - Differentiable diffusion-guidance supervision (`utils/simulator_trainer.py`): exact PyTorch autograd propagation of dynamical ODE residuals, 6-lead frontal-plane Einthoven/Goldberger parent-coupling residuals (through upstream `utils/frontal.py`), and 16-pair log-FFT spectral residuals through upstream `MiniDecoderMSE` to `noise_estim`.
- **Container & Runtime Compliance**:
  - `environment/Dockerfile` uses authorized base image `bmebench-base-neuro-signal:arm64`, keeps default `root` user, pins 1 numerical thread (`OMP/OPENBLAS/MKL_NUM_THREADS=1`), and runs 100% offline deterministically (`cross-order repeatability max_abs_diff = 0.000e+00`).
  - Combined peak RSS in Harbor oracle run is **1,833.89 MiB** (`<= 3,072 MiB` limit).
  - `solution/solve.sh`, `solution/inverse.py`, and `solution/loss.py` were inspected in full: pure NumPy/SciPy/PyTorch, zero `/tests/` access, zero cheating.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Non-Triviality & Anti-Leak**:
  - The inverse problem is non-convex (coupled timing/width/jitter + bilinear 8-source amplitude recovery under colored noise, drift, missing leads, and non-Gaussian step+burst outliers).
  - `environment/CONTRACT.md` specifies the physical forward model, acquisition noise/artifact model, interfaces, admissibility constraints, training-loss formulas, and SLA limits completely without leaking the oracle algorithm.
- **Direct Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)**:
  1. **Frontal residual (`tests/run_verifier.py:86-93` vs `CONTRACT.md`)**: Independently computes `F = plant.drive(eta, u, phase) - h[:, :, :-1]` and compares `D[:, 0:6]` to `(FII-FIII, FI+FIII, FII-FI, -0.5*(FI+FII), 0.5*(FI-FIII), 0.5*(FII+FIII))` using decoded parent states even if decoded leads violate `M`. Exact match with `CONTRACT.md` and upstream `utils/frontal.py`.
  2. **Spectral residual & per-subject spectral error (`tests/run_verifier.py:97-104, 158-160`)**: Unnormalized 300-point `rfft` after trace mean subtraction, bins `1:25` (`1..24` inclusive, up to 40 Hz), `log(0.05 + |FFT|)`, averaged over all `4 x 4 = 16` pairs for loss `L3` and over corresponding 4 query beats for per-subject RMS error. Exact match.
  3. **Atrial/Late windows & Guidance zero-baseline (`tests/run_verifier.py:299-321`)**: Atrial slice `:65` (samples `0..64`), Late slice `150:` (samples `150..299`), `G = grad(L1 + L2 + 10*L3, noise_estim)`, and `Gzero` sets `(A, B) = (0, 0)` while retaining decoded voltage decay `-h[:, :, :-1]` in `F`. Exact match.
  4. **Hidden workload invariants (`tests/workloads.py`)**: Enforces all `CONTRACT.md` invariants by runtime `assert` (centered `u` with 5 neg/5 pos, `phase[:, 100] == 0`, HR in `[45, 105]` bpm, `|jitter| <= 0.16` orthogonal to `[1, u]`, nominal center/width/shift bounds, `>= 3` finite traces per sign per lead, exact stationary AR(1) covariance `sigma^2 * rho^|i-j|`, and max 1 persistent step + optional onset burst).
- **Oracle Headroom & Discrimination**:
  - Pooled oracle headroom across all 6 continuous metrics is **`22.03%–28.40%`** (`>= 15%`), and worst per-regime headroom across all 12 regimes × 6 metrics is **`19.87%`** (`limb_lead_heavy_dropout` guidance `1.6508 / 2.06`), with `29.66%–31.32%` on the other 5 worst-regime metrics.
  - Verified all 5 wrong-control receipts under `authoring/.../b-controls/outputs/`:
    - `ctrl1_nop`: `reward = 0.0` (`17/42` pass, 12/12 regimes failed)
    - `ctrl2_standalone_bypass`: `reward = 0.0` (`16/42` pass, fails `integrity_decoder_hook_antibypass`)
    - `ctrl3_decoupled_naive`: `reward = 0.0` (`29/42` pass, 12/12 regimes failed)
    - `ctrl4a_strong_competent_ols_huber`: `reward = 0.0` (`29/42` pass, 12/12 regimes failed; pooled voltage `16.37 uV` vs `7.2`)
    - `ctrl4b_strong_competent_ar1_huber` (inspected source: full AR(1) whitening + Einthoven `M` + `1/sigma` + QR drift + orthogonal jitter + Huber `soft_l1`): `reward = 0.0` (`30/42` pass, 11/12 regimes failed; fails all 6 pooled SLAs, e.g. voltage `10.54 uV` vs `7.2`, guidance `2.24%` vs `1.8%`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Both native Harbor 0.28.0 trials were executed after the latest file modification in `tasks/bme-161-iclr-se-diff-simulator-and-experie/` (`2026-12-30 11:07:24+08:00`) and share the exact `task_checksum` `bd3a39ed90885f6bb143965f0dff546397949e613cfa4c16203c043bf25cb5e6`:

- **Oracle** (`bme-161-iclr-se-diff-simulator-a__7Rh4Af5`, started `03:12:59Z`):
  - `verifier/reward.txt` == `1.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward == 1.0`
  - `verifier/results.json`: `42 / 42` passed across `14` families (288 hidden subjects), `runtime_sec = 24.295 s` (`24.7x` headroom under `600 s` timeout), `combined_peak_rss_mib = 1833.89 MiB`.
- **Nop** (`bme-161-iclr-se-diff-simulator-a__odVLcjp`, started `03:13:44Z`):
  - `verifier/reward.txt` == `0.0`
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward == 0.0`
  - `verifier/results.json`: `17 / 42` passed (`25` failed), `runtime_sec = 4.643 s`.

---

## 6. Final Decision

All iron-law paper/repo grounding, anonymity, real-BME-systems authenticity, mathematical fairness, discrimination, and Harbor 0.28.0 receipt checks passed with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
