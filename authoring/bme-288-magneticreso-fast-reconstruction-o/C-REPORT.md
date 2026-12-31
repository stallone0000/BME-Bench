# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-288-magneticreso-fast-reconstruction-o`

**Verdict**: `ready_for_luna`  
**Score**: `96 / 100`  
**Real Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (PASS)
- **Publication Metadata (`seed_spec.json`)**:
  - Title: *Fast Reconstruction of Motion-Corrupted Data With Mobile-GRAPPA: Motion and δB0 Inhomogeneity Correction Leveraging Efficient GRAPPA*
  - Venue / Year: *Magnetic Resonance in Medicine*, `pub_year = 2026` (`in {2025, 2026}`), DOI `10.1002/mrm.70575`, arXiv `2511.06257`.
  - Official Repo: `https://github.com/linym20/mobile-grappa`, `head_sha = fc7a9ea75406b60ba80b85e26e443c977249fb45`.
- **On-Disk Artifacts**:
  - `authoring/bme-288-magneticreso-fast-reconstruction-o/paper.pdf`: Valid PDF 1.7, 20 pages, title/author metadata verified via `pdfinfo`.
  - `authoring/bme-288-magneticreso-fast-reconstruction-o/paper.txt`: `65,039` bytes (`>= 14,000` chars).
  - `authoring/bme-288-magneticreso-fast-reconstruction-o/upstream-repo/`: Verified `git rev-parse HEAD == fc7a9ea75406b60ba80b85e26e443c977249fb45`.
  - `PROVENANCE.md`: Maps manuscript sections/equations/figures (§2.1 Eqs 1–6 Fig 1A through §§3–5) to concrete upstream repo modules (`mr_recon/imperfections/motion.py`, `mgrappa/gridding.py`, `mgrappa/datasets.py`, `mgrappa/grogify.py`, `mgrappa/implicit_grog.py`, `mr_recon/recons.py`, `mr_recon/algs.py`) and clearly documents CPU slice-scale adaptations.
- **Substantive Source-Code Integration on Critical Execution Path**:
  - `/workspace/engine.py` directly integrates upstream `mgrappa/gridding.py` (`gridding_params`, `_readout_offsets`, `choose_source_target`, `grid_data`), `mgrappa/implicit_grog.py` (`KernelBank`), and `mr_recon/algs.py` (`conjugate_gradient`).
  - `/workspace/datasets.py` adapts `mgrappa/datasets.py` (`onetime_img_dataset` + `onetime_gb_resize_dataset`) into `Calibration.pairs`.
  - `/workspace/grogify.py` exposes `calibrate(scan)` calling `Calibration.estimate()`.
  - `tests/verify_suite.py` enforces byte-for-byte SHA-256 integrity of `engine.py` (`485b2656...`) and `worker.py` (`f9b2270c...`), probes `grogify.calibrate` to prove genuine execution of `datasets.Calibration.estimate`, and runs `engine.grid_data(engine.KernelBank(), ...)` and `engine.reconstruct(...)` across all 42 hidden scans. Role B proved `ctrl2_standalone_bypass == 0.0`.

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Case-insensitive regex scan across all 13 files in `tasks/bme-288-magneticreso-fast-reconstruction-o/` for paper title, method name (`mobile-grappa`, `mgrappa`), all 8 author names, venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), and task ID (`bme-288`): **0 matches (`CLEAN_ZERO_MATCHES`)**.
- `task.toml`: `author_name = "BME-Bench"`, `category = "T02_BIIP_TECH"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.
- No extraneous files, archives, `__pycache__`, or task-root `README.md` exist in the task directory.

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)
- **Authentic Biomedical Engineering Computation**: Multicoil 2D gradient-echo MRI motion + $\delta B_0$ off-resonance local k-space kernel calibration and complex CG-SENSE reconstruction:
  - Shot-dependent rigid in-plane rotation/translation (non-Cartesian rotated k-space trajectories + pose-pulled-back 8-channel complex sensitivity maps) coupled with spatially varying off-resonance $\delta B_0$ fields (low-order background + localized susceptibility lobes).
  - Multi-echo complex navigator inference under unknown pixelwise amplitude/common phase, full-circle sparse echo phase outliers, circular complex Gaussian noise, and pixel/patch dropout.
  - 5-tap multichannel local k-space operator calibration (`bank[i, l, o, j, c]`) with exact duplicate-tap boundary noise correlation propagation and fixed complex CG-SENSE reconstruction (`(A^H A + 0.025 I) x = A^H D`).
- **Dockerfile & Runtime Discipline**:
  - `environment/Dockerfile` uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default root user, sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, and runs 100% offline deterministically.
  - Peak memory during Harbor oracle verification: `606.95 MiB` (`48.38 MiB` worker + `558.57 MiB` verifier) `<< 3072 MiB` (`3 GiB`).

## 4. Anti-Shortcut, Fairness & Discrimination Audit (PASS)
- **No Recipe Leakage / Non-Trivial Coupled Inverse Problem**: `CONTRACT.md` specifies only array conventions, physics forward model, fixed reconstruction operator, physical bounds, and metric ceilings—zero closed-form solver recipe is leaked. The problem couples outlier-robust spatial-circular $\delta B_0$ field recovery with scout-aware multichannel k-space interpolation/denoising under correlated boundary taps.
- **Oracle Cleanliness**: `solution/solve.sh` is a clean 92-line NumPy implementation (`datasets.py` + `grogify.py`) with zero `/tests/` access, zero network/external file access, and deterministic execution.
- **Wrong-Control Discrimination (Verified via Role B `b-controls/out/`)**:
  - `ctrl1_nop`: `0.0` (`2/70` checks).
  - `ctrl2_standalone_bypass`: `0.0` (`58/111`, fails `antibypass_calibration_path` + 4/5 pooled + 48/60 regime SLAs).
  - `ctrl3_decoupled_no_b0`: `0.0` (`58/111`, fails 4/5 pooled + 48/60 regime SLAs).
  - `ctrl4_strong_competent` (bug-free 4-of-5 robust B0 + IRLS exact-grid sparse biharmonic interpolation + duplicate-tap-aware diagonal `|scout|^2` Tikhonov kernel): `0.0` (`81/111`, fails 4/5 pooled axes — `field=1.2213`, `multicoil=0.1536`, `image=0.1118`, `noise_gain=1.2493` — and `26/60` regime SLAs across the 12 regimes).
  - `ctrl5_coherent_naive_b0` (coherent scout kernel + non-outlier-robust matched-filter B0): `0.0` (`66/111`, fails 5/5 pooled axes and `40/60` regime SLAs).
- **Fair Oracle Headroom (`>= 15%` across all 5 continuous axes)**:
  - Field: `23.76%` pooled (`0.38351 <= 0.503`), `27.45%` worst-regime (`0.45706 <= 0.630`).
  - Multicoil: `22.52%` pooled (`0.08368 <= 0.108`), `22.58%` worst-regime (`0.10143 <= 0.131`).
  - Image: `31.29%` pooled (`0.06596 <= 0.096`), `38.06%` worst-regime (`0.07929 <= 0.128`).
  - Detail: `42.79%` pooled (`0.13558 <= 0.237`), `51.11%` worst-regime (`0.16037 <= 0.328`).
  - Noise gain: `24.12%` pooled (`0.85740 <= 1.130`), `35.29%` worst-regime (`0.99011 <= 1.530`).

## 5. Native Harbor 0.28.0 Receipts Verification (PASS — No Re-Run Needed)
- **Oracle Receipt** (`synth/b-verify-jobs/bme-288-magneticreso-fast-reconstruction-o-oracle/bme-288-magneticreso-fast-recons__ToKaf2h`):
  - `verifier/reward.txt = 1.0`, `result.json`: `exception_info = null`, `reward_valid = true`, `task_checksum = 3dd2717c8c6d8296c754bb0f2566cf77af6049a6524accfc3e39ae19f2fd3db2`.
  - `verifier/results.json`: `111 / 111` passed (`0` failed) across all 12 regimes (42 scans), 3 integrity checks, 1 resource check, 60 regime SLAs, and 5 pooled SLAs; `elapsed_sec = 51.899 s` (`11.6×` below `600 s` timeout), `total_peak_mib = 606.95 MiB`.
- **Nop Receipt** (`synth/b-verify-jobs/bme-288-magneticreso-fast-reconstruction-o-nop/bme-288-magneticreso-fast-recons__2pEwiom`):
  - `verifier/reward.txt = 0.0`, `result.json`: `exception_info = null`, `reward_valid = true`, identical `task_checksum`.
  - `verifier/results.json`: `2 / 70` passed (`68` failed), `elapsed_sec = 0.409 s`.
- **Freshness**: All task files predate the Harbor oracle/nop runs (`tests/workloads.py` last modified `18:11:57+0800`; Harbor oracle ran `18:12:00`–`18:13:13+0800`).

## 6. Ground-Truth Spot-Checks Against `CONTRACT.md` (PASS)
1. **Coordinate, Forward Physics & Centered Orthonormal FFT Sign Conventions**: Verified `workloads.py` `make_grid` (`((q-N/2)/N, (p-N/2)/N)`), float64 unrounded `k_true` forward sum `exp(2pi i (te F - k·r)) / N` before float32 `engine.geometry` export, clean target `T` at rounded `targets`, `datasets.Calibration.pairs` phase signs, and `engine.reconstruct` centered orthonormal `fft2`/`ifft2` all agree identically with `CONTRACT.md`.
2. **Duplicate-Tap Boundary Noise Gain**: Verified `verify_suite.py:compute_noise_gain` collapses duplicate boundary taps `h(i, j) = clip(i + j - 2, 0, N - 1)` before computing `v[i, l] = sum_{o,h,c} |B[i,l,o,h,c]|^2 / C`, enforcing `sqrt(max(v)) <= 4.0` per scan and `sqrt(mean(v))` for the noise-gain metric, matching `CONTRACT.md` and `engine.py:choose_source_target`.
3. **Gradient Operator `D`, Field Mask `M`, and 12-Regime Aggregation**: Verified `grad_2d` computes `img - np.roll(img, 1, axis=-2/-1)` (current minus previous circular shift), `field_err` evaluates RMS over all shots and `|X| > 0.08`, and `verify_suite.py` enforces exact unrounded inclusive upper bounds (`<=`) on all 60 regime means and 5 unweighted 12-regime pooled means, plus matching SHA-256 hashes for `engine.py` and `worker.py`.
