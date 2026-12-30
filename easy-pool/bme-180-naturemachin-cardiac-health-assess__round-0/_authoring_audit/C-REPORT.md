# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-180-naturemachin-cardiac-health-assess`

**Verdict**: **`ready_for_luna`**  
**Audit Score**: **96 / 100**  
**Defects**: **0**  
**Theme / Stack**: `T08_BSWS` / `neuro-signal` (`linux/arm64`, CPU-only)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Verification

- **Publication Year & Venue (`seed_spec.json`)**: `pub_year = 2026` (*Nature Machine Intelligence* 8(2), 220–233, 2026; preprint `arXiv:2507.01045v1`, 23 Jun 2025) — **PASS** (`pub_year in (2025, 2026)`).
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-180-naturemachin-cardiac-health-assess/paper.txt` (symlink to prefetched full text): **61,199 chars** (1,911 lines, well above the `>= 14,000` char requirement) — **PASS**.
  - `authoring/bme-180-naturemachin-cardiac-health-assess/paper.pdf` (symlink to prefetched PDF): valid **PDF 1.7, 15 pages, 3,898,852 bytes** verified via `pdfinfo` — **PASS**.
- **Provenance Mapping (`PROVENANCE.md`)**: Maps concrete paper sections, figures, and tables (Introduction Figs 1–2, Pretraining pp. 3–4 & Fig 8, Varied ECG/PPG modalities pp. 7–8 Fig 4 Table 2, Vital Sign Measurement pp. 6–7 Fig 3c Table 1, Cross-modality reconstruction p. 11 Table 3a,b, Manual feature extractors pp. 8–11 Figs 6–7) directly to upstream repository files and line ranges (`network/model.py:64-82, 96-106, 109-347, 355-453, 405-479, 493-513, 515-552`, `utils/preprocess.py`, `utils/extract_ecg_feature.py`, `utils/extract_ppg_feature.py`, `tutorial/finetune_tutorial.ipynb`) and explicitly documents adaptations and scope boundaries — **PASS**.
- **Official Upstream Repository (`upstream-repo/`)**:
  - `git rev-parse HEAD` confirms exact commit `a699d8909541a4ac1a629bebd5e13148df70b60b`, matching `seed_spec.json` and `PROVENANCE.md` — **PASS**.
  - **Substantive Source-Code Integration on Critical Path**:
    - `environment/network/backbone.py` preserves `FeedForward`, `Attention` (including the exact pair-mask mechanism `dots_mask = rearrange(mask, 'b i -> b 1 i 1') * rearrange(mask, 'b j -> b 1 1 j')`), `Transformer`, and `Encoder` (adapted from `CSFM` in `upstream-repo/network/model.py`) with 56,149 frozen `float32` parameters in `network/receiver.npy`.
    - `environment/network/model.py` preserves `ChannelWiseLinear` verbatim from `upstream-repo/network/model.py:493-513` in the immutable 35-line prefix; `DenseHead` subclasses `ChannelWiseLinear` and computes `wearable = super().forward(...)` on the critical execution path.
    - Verified non-bypassable via `tests/verify.py` (`sha256_*`, `model_prefix_35_lines`, `anti_bypass_tokens_dependency`, `anti_bypass_receiver_weight_dependency`) and Role B's `ctrl2_bypass` (`standalone-bypass == 0.0`, 28/95 checks passed, 14 failed families) — **PASS**.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Text & Code Scan (`tasks/bme-180-naturemachin-cardiac-health-assess/`)**:
  - Exhaustive case-insensitive regex scans across `instruction.md`, `task.toml`, `environment/**`, `solution/**`, and `tests/**` returned **0 matches** for:
    - Paper title, authors (`Xiao Gu`, `Wei Tang`, `Clifton`, `Ribeiro`, `Schwab`, `Branson`, etc.), venue (`Nature Machine Intelligence`), DOI (`10.1038/s42256-026-01180-5`), arXiv ID (`2507.01045`), model name (`CSFM`), GitHub/GitLab URLs, or any `http(s)://` URL.
    - Local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal group (`labdata`), `/data/shared`, domestic mirrors (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`), or task IDs (`bme-180`, `bme26`).
- **Binary Artifact Audit (`environment/network/receiver.npy`)**:
  - Standard NumPy v1.0 header: `{'descr': '<f4', 'fortran_order': False, 'shape': (56149,), }`, total size `224,724` bytes (`10 + 118 + 56149 * 4`), no pickled objects, no embedded metadata — **PASS**.
- **Metadata (`task.toml`)**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T08_BSWS"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0` — **PASS**.

---

## 3. Real-BME-Systems Authenticity Gate

- **Container & Runtime (`environment/Dockerfile`)**:
  - Uses authorized base image `bmebench-base-neuro-signal:arm64`.
  - Keeps default root user, sets single-threaded BLAS/OMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), copies local workspace only — **100% offline & deterministic**.
  - Peak RSS: `572.51 MiB` (oracle) / `<= 610.9 MiB` (all controls), well below the `3072 MiB` (`3 GiB`) RAM cap.
- **Authentic Biomedical Engineering Computation**:
  - Executes a genuine multimodal PyTorch patch-transformer encoder + channel-wise linear readout on wearable ECG (1–3 leads from `{I, II, V2, V5}`) + optical PPG (`channel 12`) under masked packet erasure.
  - Solves a real 12-lead ECG inverse reconstruction problem grounded in 3D torso cardiac dipole lead-field geometry, exact Einthoven & Goldberger limb identities, two conduction morphologies, continuous effort manifolds, fractional trigger timing shifts, QRS duration warping, independent repolarization (T-wave) shifts, optical pulse arrival jitter, subject/beat gain biases, slow baseline wander, 50/60 Hz mains pickup, electrode contact transients, and burst packet loss.
  - Not a JSONL stdin/stdout puzzle and not a generic black-box `model.fit()` wrapper — **PASS**.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-Shortcut & Non-Leakage**:
  - Non-convex multimodal physiological inverse problem evaluated over 12 acquisition regimes × 24 independent subjects × 48 beats (`13,824` query beats).
  - `environment/CONTRACT.md` specifies all physical/temporal conventions, bounds, hard identities, and scoring formulas clearly without leaking algorithmic recipes (e.g., Schur-complement IRLS, Legendre drift basis, Cauchy branch scoring).
  - `solution/solve.sh` and `solution/estimator.py` do not read `/tests/`, preserve the immutable 35-line prefix of `network/model.py`, and implement a legitimate coupled Gauss-Newton / IRLS registration solver.
- **Direct Ground-Truth Spot-Checks (`tests/verify.py` & `tests/generator.py` vs `environment/CONTRACT.md`)**:
  1. **Metric Formulas & Exact Slice Boundaries** (`verify.py:136-156` vs `CONTRACT.md` Scoring table):
     - Waveform: `mean(abs(e)) * 1000` over `[0, 200)` (`<= 11.85` pooled / `16.00` regime) — exact match.
     - QRS slope: `mean(abs(e[:, :, 41:106] - e[:, :, 40:105])) * 1000` covering `j in [40, 105)` (`<= 5.12` / `8.45`) — exact match.
     - QRS excursion: `mean(abs(R(X) - R(Y))) * 1000` with `R` on `[40, 106)` (`<= 37.35` / `39.30`) — exact match.
     - ST level: `mean(abs(mean(e[:, :, 102:116]) - mean(e[:, :, 4:14]))) * 1000` (`<= 15.75` / `18.35`) — exact match.
     - T level: `mean(abs(mean(e[:, :, 116:188]) - mean(e[:, :, 4:14]))) * 1000` (`<= 7.20` / `8.40`) — exact match.
     - Float64 arithmetic, uniform subject/regime/pooled averaging, inclusive `<=` comparisons — exact match.
  2. **Physical Invariants & Generator Bounds** (`generator.py` & `verify.py:103-133` vs `CONTRACT.md`):
     - Limb identities (`III = II - I`, `aVR = -(I+II)/2`, `aVL = I - II/2`, `aVF = II - I/2`) hold to machine precision in generated targets and are verified to `<= 1e-5 mV`; amplitude bound `[-4, 4] mV` matches `CONTRACT.md`.
     - All 12 `REGIME_SPECS` honor exact contract bounds: electrical channel subsets of size 1–3 from `{0, 1, 7, 10}` plus PPG (`12`) in arbitrary order; `|delta_t| <= 10.0`, `s_qrs in [0.75, 1.25]`, `|delta_T| <= 12.0`, `|delta_ppg| <= 6.0`, `a_beat in [0.95, 1.05]`, subject gains within `[0.80, 1.20]`, lost packets zeroed strictly before `encode()`.
  3. **Invariance & Anti-Bypass Probes** (`verify.py:303-407`):
     - Beat-order equivariance (`<= 2e-3 mV`), channel-order invariance (`<= 2e-3 mV`), input immutability, determinism (`<= 1e-6`), cross-call independence (`<= 1e-6`), stdout cleanliness, edge cases (`B=1`, all-ECG-lost beat, zero input), and dual anti-bypass checks (`tokens` sensitivity and zeroed `ChannelWiseLinear` weight sensitivity `> 0.02 mV`) all align strictly with `CONTRACT.md`.
- **Competent Baseline Discrimination (`b-controls/`)**:
  - `nop`: `0.0` (5/7).
  - `ctrl2_bypass` (`standalone-bypass`): `0.0` (28/95, fails anti-bypass + all 12 regimes).
  - `ctrl3_decoupled_ridge`: `0.0` (29/95, fails all 12 regimes).
  - `ctrl4_strong_competent` (167-line ECG+PPG, 25-pt cubic spline, quadratic detrend, 2-pass median gain, parabolic sub-sample shift): `0.0` (45/95, fails all 12 regimes + pooled SLA; pooled waveform `18.97` vs `11.85`, slope `6.94` vs `5.12`, exc `40.63` vs `37.35`, ST `22.20` vs `15.75`, T `16.47` vs `7.20`).
  - `ctrl5_ecg_only_l2_warp` (179-line ECG-only L2 warped-manifold solver with `s_qrs`, `delta_T`, 2-pass gain, quadratic detrend): `0.0` (39/95, fails all 12 regimes + pooled SLA; pooled waveform `21.80`, slope `7.03`, exc `58.28`, ST `34.38`, T `23.61`).
  - Both `ctrl4` and `ctrl5` are genuinely competent baselines and fail `0.0` across all 12 hidden regimes (`>= 3` required) — **PASS**.

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Inspected directly under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/` (all task files predate the Harbor runs; zero post-run drift):

- **Oracle (`bme-180-naturemachin-cardiac-health-assess-oracle/bme-180-naturemachin-cardiac-hea__nCCKjkA`)**:
  - `verifier/reward.txt`: **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 1.0`, `n_errored_trials: 0`
  - `verifier/results.json`: **`95 / 95` checks passed** across all **16 families** (`integrity` 6/6, `interface_and_invariants` 10/10, `regime_00`..`regime_11` 6/6 each, `pooled_sla` 5/5, `resource_budget` 2/2).
  - Runtime: `15.855 s` (`37.8×` below `600 s` timeout), peak RSS: `572.51 MiB` (`< 3072 MiB`).
  - Pooled oracle headroom: Waveform `47.4%` (`6.24 <= 11.85`), QRS slope `32.6%` (`3.45 <= 5.12`), QRS excursion `49.7%` (`18.77 <= 37.35`), ST level `61.3%` (`6.09 <= 15.75`), T level `39.2%` (`4.38 <= 7.20`). Worst-regime headroom: `40.4%–59.6%` (all far above `>= 15%`).
- **Nop (`bme-180-naturemachin-cardiac-health-assess-nop/bme-180-naturemachin-cardiac-hea__ft7kPDc`)**:
  - `verifier/reward.txt`: **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `5 / 7` checks passed (`smoke_py` fails with `NotImplementedError` as expected; `interface_and_invariants/suite_exception` fails).

---

## Final Decision

All mandatory iron-law, anonymity, real-BME-systems authenticity, fairness/anti-shortcut, competent-baseline discrimination, and native Harbor 0.28.0 receipt checks passed with **0 defects** and **score 96/100**. Approved as **`ready_for_luna`**.
