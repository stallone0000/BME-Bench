# Role C Independent Quality, Real-BME-Systems & Anonymity Audit

**Task ID**: `bme-181-ieeetbme-eegdm-learning-eeg-repres`  
**Theme / Stack**: `T01_BSP` / `neuro-signal`  
**Verdict**: **`ready_for_luna`**  
**Audit Score**: **98 / 100**  
**Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification — PASS
- **Publication Year & Full Text**: `seed_spec.json` records `pub_year: 2026` (IEEE TBME, DOI `10.1109/tbme.2026.3740193`, arXiv `2508.20705v5`).
  - `authoring/.../paper.pdf`: Valid PDF 1.7 document, 14 pages, 962,831 bytes, title and author metadata verified against `seed_spec.json` and `PROVENANCE.md`.
  - `authoring/.../paper.txt`: Exists on disk at **67,535 bytes** (`>= 14,000` chars).
- **Provenance Mapping (`PROVENANCE.md`)**: Explicitly maps paper sections, figures, tables, and equations (`III-A`, `Fig 1`, `Table I`, `IV-B`, `III-B`, `III-C1 Eqs 1–6`, `III-C2`, `III-C3`, `IV-A–D`, `Tables II–IX`, `supplement A–E`) to concrete files and line ranges in `upstream-repo/`. All 9 referenced upstream files were verified on disk (`preprocessing/preprocessing_tueg_for_pretraining.py`, `preprocessing/preprocessing_tuev.py`, `train.py`, `model.py`, `Augmentation.py`, `EEG_Encoder_ViT.py`, `diffusion/gaussian_diffusion.py`, `diffusion/__init__.py`, `generation/generate_synthetic_data.py`).
- **Official Upstream Repo & Critical-Path Integration**:
  - `authoring/.../upstream-repo/` exists with exact `HEAD` commit `905f73db82d447555aba4e50eabba7496c169df9` (`https://github.com/wangsc18/eegdm`).
  - `environment/model.py` integrates upstream `PCAEmbedder` (`pca_encoder`, `inv_pca_decoder`), and `environment/gaussian_diffusion.py` integrates upstream `GaussianDiffusion` (`_extract_into_tensor`, `ModelMeanType`, `ModelVarType`, `LossType`, `q_mean_variance`, `q_sample`, `q_posterior_mean_variance`, `p_mean_variance`, `_predict_xstart_from_eps`).
  - Execution runs through two isolated persistent worker processes (`worker.py source` and `worker.py target`) with frozen `engine.reverse` calling `GaussianDiffusion.p_mean_variance(..., clip_denoised=False)`. Frozen file and `# BEGIN SUBMISSION` prefix SHA-256 hashes in `tests/run_verifier.py` were verified byte-for-byte against `environment/*`, and Role B's `02_standalone_bypass` control fails immediately (`0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit — PASS
- Scanned the entire `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/` tree (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
  - **Zero** paper title, author names (`Shaocong Wang`, `Tong Liu`, `Yihan Li`, `Ming Li`, `Kairui Wen`, `Pei Yang`, `Wenqi Ji`, `Minjing Yu`, `Yong-Jin Liu`), venue (`IEEE`, `TBME`), DOI (`10.1109`, `3740193`), arXiv ID (`2508.20705`), acronym (`EEGDM`), dataset names (`TUEG`, `TUEV`, `TUAB`, `SEEDVII`, `CLDrive`, `SHUMI`, `DMER`), or GitHub/GitLab URLs.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **Zero** symlinks or hidden files in `tasks/bme-181-ieeetbme-eegdm-learning-eeg-repres/`.
  - All 9 public payload SHA-256 digests match `PUBLIC-HANDOFF.md` byte-for-byte.
  - `task.toml` has `author_name = "BME-Bench"`, `gpus = 0`, and no `[verifier.environment]`.

---

## 3. Real-BME-Systems Authenticity & Container Audit — PASS
- **Authentic BME Computation**: Solves multichannel 200 Hz EEG conditional latent diffusion denoising and calibrated posterior inference across 8 average-referenced scalp electrodes, 200-sample (1 s) non-overlapping patches, physiological delta/theta/alpha/beta + sharp-spike bases, coupled dual-clock HSMM neural-state / lead-configuration dynamics, irregular-gap AR(1) colored sensor noise, shared rank-4 ocular/myogenic artifact covariance, asymmetric inter-view propagation delays, bridged lead mixing, and upstream `GaussianDiffusion` reverse denoising. Not an offline JSONL puzzle or black-box `model.fit()` wrapper.
- **Container & Resource Hygiene (`environment/Dockerfile`)**:
  - Uses authorized base image `bmebench-base-neuro-signal:arm64`.
  - Preserves default `root` user.
  - Pins single-threaded deterministic execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`).
  - Runs 100% offline deterministically; combined peak RSS is `1724.75 MiB` (`1.68 GiB <= 3.0 GiB`).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit — PASS
- **Non-Triviality & Zero Recipe Leak**: `CONTRACT.md` specifies the physical generative model, coordinates, hard invariants, and scoring rules cleanly without leaking closed-form inference recipes (no Woodbury rank-4 marginalization derivation, no irregular-gap AR(1) innovation whitening formula, no 400-state sparse HSMM forward-backward smoothing or sufficient-statistic packing scheme).
- **Solution Cleanliness**: `solution/solve.sh` truncates `model.py` and `gaussian_diffusion.py` at `# BEGIN SUBMISSION` and appends `encoder.inc` and `denoiser.inc`; neither file reads `/tests/`, uses side-channel I/O, or cheats.
- **Competent Baseline Rejection (`b-controls/controls_summary.json`)**:
  - `01_nop`: `8/101` passed -> **`0.0`**
  - `02_standalone_bypass`: `4/5` passed (aborted on `F01`) -> **`0.0`**
  - `03_decoupled_static` (exact per-patch AR(1)+Woodbury, static HSMM): `111/125` passed, fails `F05` (`spectrum=0.1786 > 0.177`) & `F06` (`timing=1.7625 >> 0.119`, 12/12 regimes) -> **`0.0`**
  - `04_strong_competent_white_noise` (full coupled 400-state HSMM + Woodbury + exact `S,L,H` passing 24/24 susceptibility checks, `rho=0` white noise): `90/125` passed, fails **all 6 pooled metrics** (`F05` 19 fails, `F06` 16 fails) -> **`0.0`**
  - `05_strong_competent_indep_clocks` (full exact AR(1) + Woodbury + HSMM + exact `S,L,H` passing 24/24 susceptibility checks, independent clocks): `118/125` passed, fails `F06` (`timing=0.1849 > 0.119`, 6/12 individual regimes) -> **`0.0`**
- **Fair Oracle Headroom**: All 6 pooled continuous metrics sit in **+16.21% to +20.00%** (`>= 15%`), and all 6 max-regime metrics sit in **+17.70% to +34.02%** (`>= 15%`). No host-load microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts — PASS
Directly inspected Role B's native Harbor 0.28.0 trial outputs under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

| Run | Trial Directory | `reward.txt` | `exception_info` | Checks Passed | Runtime | Peak Combined RSS |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| **Harbor `oracle`** | `bme-181-ieeetbme-eegdm-learning-eeg-repres-oracle/bme-181-ieeetbme-eegdm-learning__NLqBkeS` | **`1.0`** | `null` | **125 / 125** (7/7 families) | `65.323 s` | `1724.75 MiB` |
| **Harbor `nop`** | `bme-181-ieeetbme-eegdm-learning-eeg-repres-nop/bme-181-ieeetbme-eegdm-learning__X3wLtJV` | **`0.0`** | `null` | **8 / 101** (`93` failed) | `45.282 s` | `1717.70 MiB` |

Oracle pooled / max-regime metrics from `verifier/results.json`:
- `voltage`: `2.83478 <= 3.50` (`+19.01%`) | max regime `3.36310 <= 4.90` (`+31.37%`)
- `detail`: `0.37866 <= 0.467` (`+18.92%`) | max regime `0.44958 <= 0.619` (`+27.37%`)
- `noise`: `0.00520 <= 0.00626` (`+16.87%`) | max regime `0.00693 <= 0.00842` (`+17.70%`)
- `spectrum`: `0.14160 <= 0.177` (`+20.00%`) | max regime `0.17472 <= 0.239` (`+26.89%`)
- `uncertainty`: `2.85369 <= 3.45` (`+17.28%`) | max regime `3.06594 <= 3.96` (`+22.58%`)
- `timing`: `0.09971 <= 0.119` (`+16.21%`) | max regime `0.11481 <= 0.174` (`+34.02%`)

---

## 6. Ground-Truth Spot-Check of Hidden Assertions vs. `CONTRACT.md` — PASS
1. **Exponential-Family Perturbation Susceptibility (`tests/run_verifier.py:392-441`)**:
   - Perturbs interior patch `i` by `x± = x ± 0.0001 F v` with unit `v` (`F^T F = I_D`), shifting the Gaussian target natural parameter `eta[i]` by `±0.0001 * sqrt(q)/(1-q) * v`. Verifies `r[j] = ((1-q)/sqrt(q)) * (m+[j] - m-[j]) / 0.0002` against `L[i-1]v`, `S[i]v`, and `L[i]^T v` within `0.0002`, plus extra-prediction span/H invariants. Mathematically exact cumulant identity matching `CONTRACT.md`.
2. **Coupled Dual-Clock Simultaneous Expiry & Countdown Conservation (`tests/regimes.py:217-229`, `tests/run_verifier.py:203-206`)**:
   - Confirmed both clocks sample new labels and durations conditioned on the **old** opposite labels (`oa`, `ob`) on simultaneous expiry, and `H[p,i,j] <= H[p+1,i-1,j-1] + 1e-8` matches `CONTRACT.md` exactly.
3. **Unnormalized 200-Point DFT Spectral Loss & Pairwise Matrix Uncertainty Score (`tests/regimes.py:486-506`)**:
   - Confirmed `np.fft.rfft(W, axis=-1)` with bands `[1,4)`, `[4,8)`, `[8,13)`, `[13,31)` Hz normalized by `20000.0` inside `log1p`, and `np.linalg.eigh(G, UPLO="L")` with `w = sqrt(evals + 0.01)` and `mean(w + (e^2 + 0.01)/w)` over adjacent patch pairs match `CONTRACT.md` and ceilings verbatim.

---

## Final Decision
All authenticity, paper/repo provenance, anonymity, fairness, competent-baseline failure, and Harbor 0.28.0 receipt checks pass with **zero defects**. Approved as **`ready_for_luna`** (`score: 98`).
