# Role C Independent Quality, Real-BME-Systems & Anonymity Audit — `bme-186-miccai-melon-multimodal-mixture-of`

- **Audit Verdict**: `ready_for_luna`
- **Audit Score**: `96 / 100`
- **Defects**: `0`
- **Theme / Stack**: `T08_BSWS` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)
- **Publication Year**: `2025` (`seed_spec.json`: MICCAI 2025, `arXiv:2503.11695v1`, 10 Mar 2025).
- **Full-Text Paper Artifacts**:
  - `authoring/bme-186-miccai-melon-multimodal-mixture-of/paper.txt`: exists on disk, **28,505 bytes** (`>= 14,000` chars).
  - `authoring/bme-186-miccai-melon-multimodal-mixture-of/paper.pdf`: exists on disk, valid **PDF 1.5, 6 pages**.
- **Official Upstream Repository**:
  - `authoring/bme-186-miccai-melon-multimodal-mixture-of/upstream-repo/` exists with verified `git rev-parse HEAD == f21dfa3428dccd36c216652dc40b157644a2a9d0` matching `seed_spec.json`.
  - All referenced upstream source files exist on disk (`data/preprocess.py`, `melon/model/mixture_of_experts/modeling_time_moe.py`, `melon/model/model.py`).
- **Provenance Mapping & Critical-Path Source Integration**:
  - `PROVENANCE.md` maps §2.1 / Fig. 1a, §2.2 Eq. (1)–(2) / Fig. 1b, and §3–§4 directly to upstream files and traces delivered workspace modules:
    - `environment/experts.py` extracts `InputEmbedding`, `RMSNorm`, `TemporalBlock`, and `SparseExpertsLayer` from `modeling_time_moe.py`.
    - `environment/readout.py` adapts the dual-view additive fusion, multihead cross-window attention, and four independent sigmoid heads from `melon/model/model.py` (`Temporal`, `Spectrum`, `Fusion`).
    - `environment/preprocess.py` adapts the triaxial magnitude, signed x-elevation, dominant FFT cadence, and 20 Hz Tukey log-power spectrogram pipeline from `data/preprocess.py` (including faithful reproduction of the starter bugs in sampling interval, float32 casting, unclipped arcsin, and unpadded final window).
  - Runtime instrumentation + SHA-256 verification in `tests/verify_monitor.py` enforce that `preprocess.restore`, `preprocess.compute_window_features`, `preprocess.create_spectrogram`, and unmodified frozen `readout.Fusion` execute on the critical path; `ctrl2_bypass` failed with `reward = 0.0` (`3/23`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check (PASS)
- Exhaustive case-insensitive regex grep across `tasks/bme-186-miccai-melon-multimodal-mixture-of/` (excluding standard GPLv3 `COPYING`) confirmed:
  - **Zero** paper title, author surnames, venue (`MICCAI`), `MELON`, `TimeMoe`, `ICU`, `delirium`, DOI, arXiv/bioRxiv ID, or GitHub/GitLab URL leaks in `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**`.
  - **Zero** HTTP/HTTPS URLs anywhere outside `COPYING`.
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- `task.toml` specifies `author_name = "BME-Bench"`, no `[verifier.environment]`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)
- **Authentic Biomedical Signal Processing & MoE Inference**: Requires solving coupled triaxial wrist actigraphy restoration on a vibrating critical-care bed—piecewise-linear time-varying 12-channel mechanical transfer cancellation (current + 2 lags + instantaneous nonlinear `R*|R|/0.1` across 7 knots), unflagged clustered electronic transient rejection (`0.08–0.48 g`), 1–5 sample packet-loss recovery, quiet/active adaptive denoising preserving sub-0.002 g quiet floors and active limb dynamics, exact float64 temporal/spectral view generation, and frozen whole-shift sparse+shared MoE / cross-attention inference.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, caps BLAS/OMP/Torch to 2 threads, sets `CUDA_VISIBLE_DEVICES=""`, and requires zero network access.
  - Peak verifier RSS is `779.2 MiB` (well within `<= 3072 MiB`).
  - `solution/solve.sh` only copies `/solution/{preprocess,model}.py` into `/workspace` (no `/tests/` reads or shortcuts).

---

## 4. Anti-Shortcut, Fairness, Headroom & Baseline Discrimination (PASS)
- **Anti-Shortcut & Non-Leakage**: Not a self-fuzzable exact-output or convex KKT puzzle. `CONTRACT.md` specifies the physical signal model, array definitions, tolerances, and acceptance limits cleanly without leaking the oracle's algorithmic recipe (second-difference redescending IRLS + colored motion-covariance GLS refit + iterative Schur-complement outlier downdating + overlapping tapered GP smoothing).
- **Strong Baseline Discrimination (Verified in `b-controls/out_*/`)**:
  - `ctrl1_nop`: `0.0` (`3/23` total, `0/12` regimes, `0/6` means).
  - `ctrl2_bypass`: `0.0` (`3/23` total, `0/12` regimes, `0/6` means).
  - `ctrl3_naive`: `0.0` (`5/23` total, `0/12` regimes, `0/6` means).
  - `ctrl4_strong_baseline` (full 84-param piecewise-linear 12-ch Huber IRLS + Hampel + natural cubic spline + 4.5 Hz Butterworth): `0.0` (`6/23` total, `0/12` regimes, `1/6` means).
  - `ctrl5_pwconst_wiener` (12-ch piecewise-constant per-minute IRLS + glitch rejection + adaptive STFT Wiener denoiser): `0.0` (`6/23` total, `0/12` regimes, `1/6` means).
- **Fair Oracle Headroom**: Every continuous SLA has **`>= 28.02%` mean headroom** (`28.02%–50.00%`) and **`>= 20.24%` individual headroom** (`20.24%–57.30%`), comfortably above the `>= 15%` threshold, with zero flaky host-load microbenchmarks.

---

## 5. Ground-Truth Spot-Check (`tests/verify_monitor.py` vs `CONTRACT.md`) (PASS)
1. **Windowed Temporal Features (`ref_A`)**: Verified `M = N // 600`, slice `[600*j, min(600*j + 1200, N))`, `vm = sqrt(x^2+y^2+z^2)`, `arcsin(clip(x/vm, -1, 1))` in degrees, `ddof=1`, unwindowed `rfft` of mean-subtracted `vm` with DC zeroed, Nyquist included, lowest index on ties, `0.0` for constant `vm`, and `TOL_A = 1e-7`. Exact match to `CONTRACT.md`.
2. **Log-Power Spectrogram (`ref_D`)**: Verified arithmetic mean across x, y, z in float64, `scipy.signal.spectrogram(..., fs=20, window=("tukey", 0.25), nperseg=64, noverlap=32, nfft=64, detrend="constant", scaling="spectrum", mode="psd")`, `10 * log10(Sxx + 1e-10)`, 19 right-padding columns at `-100.0 dB` on the final 600-sample window, and `TOL_D = 1e-5`. Exact match to `CONTRACT.md`.
3. **Transfer Basis, Metrics, Ceilings & Frozen Integrity**: Verified 7-knot linear hat basis (`make_basis(N, 1200)` including virtual endpoint `N`), 12-channel lag/nonlinear matrix (`R[t], R[t-1], R[t-2], R*|R|/0.1`), exact metric masks (`env < 0.05`, consecutive pairs `env > 0.85`, `loss_mask`), exact column scaling `(0.005, 0.005, 0.3, 0.3, 5.0)`, exact `-75 dB` clipping, all 12 mean/individual ceilings, exact SHA-256 digests of `environment/experts.py` (`fc681668...`) and `environment/readout.py` (`dbeacc4e...`), `Fusion.state_dict()` immutability, and post-shift determinism (`<= 1e-12`). Exact match to `CONTRACT.md`.

---

## 6. Native Harbor 0.28.0 Receipts Verification (PASS)
All files in `tasks/bme-186-miccai-melon-multimodal-mixture-of/` predate the Harbor completion timestamp (`2026-12-30 13:34:16 +0800`), confirming receipts match the current task snapshot verbatim. `tests/test.sh` and `solution/solve.sh` both carry `+x`.

| Run | Trial ID | `reward.txt` | `exception_info` | Checks Passed | Elapsed | Peak RSS |
|---|---|---:|---|---:|---:|---:|
| **Oracle** | `bme-186-miccai-melon-multimodal__j32Hjs7` | `1.0` | `null` | `23 / 23` (all 8 families) | `20.22 s` (`29.7×` timeout margin) | `779.2 MiB` |
| **Nop** | `bme-186-miccai-melon-multimodal__gEH4tXR` | `0.0` | `null` | `3 / 23` | `3.29 s` | `614.07 MiB` |

No redundant Harbor re-run was needed. Task is approved as **`ready_for_luna`**.
