# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-275-aaai-rhythmmamba-fast-lightweight`

- **Task ID**: `bme-275-aaai-rhythmmamba-fast-lightweight` (`T01_BSP`, stack `neuro-signal`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: `0`

---

## 1. Strict Full-Text 2025–2026 Paper & Official Upstream Repo Grounding
- **Paper verification**: `seed_spec.json` records `pub_year = 2025` (*RhythmMamba: Fast, Lightweight, and Accurate Remote Physiological Measurement*, AAAI 2025, arXiv:2404.06483v2, 24 Feb 2025).
  - `authoring/.../paper.txt` exists on disk (**50,634 bytes**, well above the 14,000-char minimum) and matches the paper's full text, authors, and date.
  - `authoring/.../paper.pdf` exists on disk (**1,170,805 bytes**, valid `%PDF-1.5` header).
- **Official upstream repo verification**: `authoring/.../upstream-repo/` exists with exact verified `HEAD` commit `1533ad21cb4ae0d31e9dbb9afb0b1eefbed54aed` (matching `seed_spec.json` and `PROVENANCE.md`).
- **Source-to-task code mapping (`PROVENANCE.md`)**: Every cited upstream file exists on disk and was directly verified against the task's fixed stages:
  - `neural_methods/model/RhythmMamba.py` (`Fusion_Stem.forward`, `Attention_mask.forward`, `Block_mamba.forward`, `Frequencydomain_FFN.forward`) -> faithfully ported to `environment/stem.py` (`FusionStem`, `AttentionMask`, `encode`, `pool`) and `environment/predictor.py` (`Block`, `SpectralLayer`, `process`).
  - `setup/mamba/mamba_ssm/ops/selective_scan_interface.py` (`selective_scan_ref`) & `mamba_simple.py` -> faithfully specialized to the real diagonal one-state scan in `environment/predictor.py` (`selective_scan_ref`).
- **Critical-path enforcement**: The verifier executes its own trusted copy of the fixed stages (`tests/fixed_ref.py`) and enforces exact byte-length + SHA-256 prefix matching up to `# --- editable extension ---` on `/workspace/stem.py` (`1924` bytes, `f7a8ba84...`) and `/workspace/predictor.py` (`2271` bytes, `c99d69e5...`). Bypassing the immutable prefix (`ctrl2_bypass`) fails immediately (`reward = 0.0`).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit
- **Full-tree scan of `tasks/bme-275-aaai-rhythmmamba-fast-lightweight/`**: Regex audit across all files in `instruction.md`, `task.toml`, `environment/`, `solution/`, and `tests/` for paper title, author surnames/given names, venue (`AAAI`), arXiv/bioRxiv/DOI IDs, GitHub/GitLab URLs, dataset names (`PURE`, `UBFC`, `VIPL`, `MMPD`), local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, and domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) yielded **0 genuine leaks** (only substring `"guo"` inside `np.ascontiguousarray` in `tests/`).
- **Manifest & config hygiene**:
  - All 7 public files match `PUBLIC-HANDOFF.md` SHA-256 digests 100%.
  - `task.toml` has `author_name = "BME-Bench"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and **no** `[verifier.environment]`.
  - License/attribution notices (`NOTICE-MIT.txt`, `LICENSE-scan.txt`) remain strictly in `authoring/`, outside the blinded task tree.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene
- **Authentic BME computation**: Coupled two-stage offline remote photoplethysmography (rPPG) optical-depth inverse reconstruction and physiological multi-harmonic blood-volume + instantaneous heart-rate recovery embedded within the ported RhythmMamba stem/pooling/multi-history-scan/spectral architecture.
- **Physical & physiological fidelity**: Beer-Lambert log-reflectance absorption sign convention, nonpulsatile reference strips under spatially varying drifting illumination (brightness, tint, green-biased in-band tracker), coupled skin motion with tile-dependent chromatic coupling, slow colour drift and quadratic shading, multi-cell occlusions, signal-dependent shot+read noise with 14-bit quantization on `[0.035, 0.99]`, and nonstationary physiological HR/morphology dynamics.
- **Container hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread BLAS/OMP/MKL/Torch limits and `PYTHONDONTWRITEBYTECODE=1`, and copies only `*.py` and `CONTRACT.md`. Runs 100% offline, CPU-only, deterministic (`atol=1e-10` under reverse-order re-evaluation), within **247.5 MiB** total RSS (vs. 3,072 MiB limit) and **34.07 s** runtime (vs. 600 s timeout).

---

## 4. Anti-Shortcut, Fairness & Wrong-Control Audit
- **No shortcut / no recipe leak**: `CONTRACT.md` specifies the physical observation domain, interface contracts, timing conventions, and exact scoring definitions without leaking closed-form algorithmic recipes (such as errors-in-variables reference bias correction, out-of-band transfer identification, alternating robust IRLS, or banded-spline Gauss-Newton phase-amplitude demodulation).
- **Clean oracle (`solution/solve.sh`)**: Appends only `/solution/stem.py` and `/solution/predictor.py` below the editable marker; never accesses `/tests/` or verifier internals.
- **Independent wrong-control discrimination (`authoring/.../b-controls/control_results.json`)**:
  - `ctrl1_nop`: `reward = 0.0` (6/22 passed; fails all 12 regimes)
  - `ctrl2_bypass`: `reward = 0.0` (1/2 passed; caught by `immutable_prefix_stem` SHA-256 check)
  - `ctrl3_naive`: `reward = 0.0` (9/22 passed; fails all 12 regimes)
  - `ctrl4_strong_baseline`: `reward = 0.0` (9/22 passed; fails all 12 regimes despite exact fixed-stage inversion, regularized strip+tile regression, MAD gating, and STFT+Viterbi HR)
  - `ctrl5_ultra_competent`: `reward = 0.0` (16/22 passed; fails 5 hidden regimes + pooled despite adding sliding-window 3-harmonic phase-tracked waveform synthesis)
- **Oracle headroom verification (recomputed from Harbor `verifier/results.json`)**:
  - `waveform`: pooled `0.14101 / 0.265` (**46.8%**), worst regime `0.24421 / 0.328` (**25.5%**, `low_snr_dark_skin_weak_pulse`)
  - `slope`: pooled `0.18006 / 0.340` (**47.0%**), worst regime `0.32126 / 0.421` (**23.7%**, `low_snr_dark_skin_weak_pulse`)
  - `amplitude`: pooled `0.05097 / 0.103` (**50.5%**), worst regime `0.10367 / 0.126` (**17.7%**, `low_snr_dark_skin_weak_pulse`)
  - `rate`: pooled `0.90676 / 2.100` (**56.8%**), worst regime `1.30233 / 2.710` (**51.9%**, `low_snr_dark_skin_weak_pulse`)
  - `rate_change`: pooled `1.34991 / 3.180` (**57.5%**), worst regime `1.81588 / 4.040` (**55.1%**, `low_snr_dark_skin_weak_pulse`)
  - Every continuous metric (all 5 pooled and all 60 per-regime SLAs) has `>= 17.7%` oracle headroom, cleanly above the `>= 15%` fairness bar, with zero flaky host-load microbenchmarks.

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)
- **Oracle trial** (`synth/b-verify-jobs/bme-275-aaai-rhythmmamba-fast-lightweight-oracle/bme-275-aaai-rhythmmamba-fast-li__AdZQaEg`):
  - `verifier/reward.txt == 1.0`, `result.json` has `exception_info: null`, `reward_valid: true`, `task_checksum = ee317fef43ff76ac87e3e5ef3027f5b526dcf5872f4cecf2d71c8d0620faaa1f`.
  - `verifier/results.json`: `22 / 22` cases passed (`12` regimes × `56` clips = `672` clips, `2` boundary probes, prefix integrity, worker startup, determinism/statelessness, no side-channel files, 3 GiB memory budget), `elapsed_sec = 34.067`, `total_rss_mib = 247.47`.
- **Nop trial** (`synth/b-verify-jobs/bme-275-aaai-rhythmmamba-fast-lightweight-nop/bme-275-aaai-rhythmmamba-fast-li__zusioaB`):
  - `verifier/reward.txt == 0.0`, `result.json` has `exception_info: null`, `reward_valid: true`, identical `task_checksum = ee317fef43ff76ac87e3e5ef3027f5b526dcf5872f4cecf2d71c8d0620faaa1f`.
  - `verifier/results.json`: `6 / 22` cases passed (`16` failed).
- **Receipt freshness**: All files under `tasks/bme-275-aaai-rhythmmamba-fast-lightweight/` predate the Harbor oracle `result.json` timestamp (`77.2 s` prior); no post-verification drift.

---

## 6. Ground-Truth Spot-Checks (`tests/` vs. `CONTRACT.md`)
1. **Metric definitions (`tests/evaluate.py:165-197` vs. `CONTRACT.md` Evaluation)**: Confirmed exact `[60:660]` (600-frame) margin discard, separate centering and population std (`ddof=0`) normalization, zero-variance guard, `RMS(a-b)`, `RMS(D(a-b))/RMS(D(b))`, 45-sample unit-stride RMS envelope `E(x)` (556 windows via exact prefix sums), `mean(|e|)`, 30-frame rate-change error `mean(|e[30:]-e[:-30]|)` (570 diffs), equal-weight 56-clip regime means, equal-weight 12-regime pooled mean, and unrounded float64 `<=` ceilings matching `CONTRACT.md` verbatim.
2. **Observation physics & timing (`tests/simulator.py` vs. `CONTRACT.md` Observation domain)**: Confirmed trapezoidal phase advance `0.5*(hr[:-1]+hr[1:])/1800.0`, instantaneous HR strictly inside `[47, 148]` (including boundary probes at `47.0` and `148.0`), negative log-reflectance absorption sign (`-alpha_G * ... * true_wave`), clipping to `[0.035, 0.99]`, and 14-bit ties-to-even quantization (`np.rint(lin_clipped * 16383.0) / 16383.0`).
3. **Isolation & fixed-stage fidelity (`tests/worker.py`, `tests/fixed_ref.py` vs. `CONTRACT.md` Integration)**: Confirmed persistent `python3 -I` isolated workers with stripped `PYTHONPATH`, separate empty working directories, strict dtype/shape/finiteness/bounds validation across all 720 frames, and byte-exact prefix + implementation match between `tests/fixed_ref.py` and `environment/{stem,predictor}.py`.
