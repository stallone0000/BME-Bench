# Role C Independent Engineering, Real-Systems & Anonymity Audit

- **Task ID**: `bme-319-ieeetnsre-psg-mae-robust-multitask`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (`bmebench-base-neuro-signal:arm64`, CPU-only offline)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100** (0 real defects)

---

## 1. Full-Text 2025–2026 Paper + Official Repo Grounding (PASS)

- **Seed & Paper Metadata**: `seed_spec.json` specifies `pub_year = 2025`, venue `IEEE TNSRE`, DOI `10.1109/tnsre.2025.3645353`, arXiv:2504.13229v1, repo `https://github.com/yfw-scut/psg-mae`, `head_sha = babb9652db490cdc2d6416e9dd84cb752776398b`.
- **Full-Text Artifacts on Disk**:
  - `authoring/.../paper.txt`: Exists (symlink to prefetched full text), **52,191 bytes** (`>= 14,000` chars), matches paper title, authors, abstract, and sections.
  - `authoring/.../paper.pdf`: Exists (symlink to prefetched PDF), **2,239,348 bytes**, valid `%PDF-1.5` document.
  - `authoring/.../PROVENANCE.md`: Concrete crosswalk mapping Paper Sections I, III.A–D, IV.A–C, V.A–C, Figs. 2–4, Eqs. (1)–(20), and Tables I–IV to exact upstream files (`data/PSG_dataset.py`, `pre-train.py`, `model/PSG_Encoder.py`, `model/PSG_Decoder.py`, `model/losses.py`, `model/utils.py`, `model/Classification_Head.py`).
- **Official Repo & Critical-Path Source Integration**:
  - `authoring/.../upstream-repo/` exists and `git rev-parse HEAD` resolves to exact `babb9652db490cdc2d6416e9dd84cb752776398b`.
  - Direct `diff -u` confirms `environment/model/PSG_Encoder.py`, `environment/model/PSG_Decoder.py`, `environment/model/losses.py`, and `environment/model/masks.py` are directly adapted from `upstream-repo/PSG_MAE/model/*.py` and `data/PSG_dataset.py` (with Chinese comments cleanly stripped and the fixed DCT-240 synthesis matrix / `detail=True` triplet output cleanly integrated on the live inference and scoring path).
  - Bypass protection confirmed: `ctrl2_standalone_bypass` fails `reward = 0.0` (`3/17` pass) via frozen-file/prefix SHA-256 verification and `PSG_Encoder.forward` bytecode + `encode` call-count enforcement.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- **Automated Full-Directory Scan**: Case-insensitive grep across the entire `tasks/bme-319-ieeetnsre-psg-mae-robust-multitask/` tree returned **zero matches** for:
  - Local usernames/hostnames/paths/mirrors (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - Paper/author/venue/URL leaks (`yifei`, `qi liu`, `fuli min`, `honghao`, `scut`, `2504.13229`, `3645353`, `10.1109`, `tnsre`, `github.com`, `gitlab.com`, `arxiv`, `biorxiv`, `psg-mae`, `psg_mae`, `robust multitask sleep`).
- **Manual Inspection**: Read `instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/smoke.py`, and all `environment/model/*.py` files in full. Zero provenance leaks, zero Chinese comments, zero external URLs.
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`, `verifier.timeout_sec = 600.0`.

---

## 3. Real-BME-Systems Authenticity & Container Compliance (PASS)

- **Authentic Biomedical Inverse Problem**: Recovers clean 5-channel 100 Hz 30 s polysomnography (C4 EEG, C3 EEG, left EOG, chin EMG, nasal airflow) from a two-bank complementary switched acquisition recorder corrupted by bank-common non-causal 12-tap FIR (`lags -3..+8`), per-channel signed couplings, post-FIR positive bank-common time-varying sensitivity `g_a(t)`, and white sensor noise (`0.04–0.10`), evaluated directly through the real upstream `PSG_Encoder` → `PSG_Decoder` → `loss_recon_val`, `sim_loss`, `loss_cont` pipeline plus a clinical airflow-attenuation reversal safeguard. Neither a JSONL stdin/stdout puzzle nor a generic `model.fit()` wrapper.
- **Container & Offline Determinism**:
  - `environment/Dockerfile` uses authorized base image `FROM bmebench-base-neuro-signal:arm64`, preserves default `root` user, caps BLAS/OMP/Torch threads to 2, and runs 100% offline.
  - Peak working memory verified at **815.29 MiB** (`<= 3072 MiB` / 3 GiB budget); oracle runtime **51.405 s** (`11.7x` headroom under 600 s verifier timeout); determinism `max_abs_diff = 0.0`.
- **Oracle Integrity (`solution/solve.sh` + `solution/encoder.inc`)**: Patches only `PSG_Encoder.encode` (preserving the 2,487-byte prefix), reads zero verifier/test paths, and implements physiological spectral prewhitening + alternating bank-common rank-1 FIR and curvature-penalized banded-Cholesky sensitivity tracking.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate (PASS)

- **No Algorithm Leakage**: `CONTRACT.md` specifies the physical forward sensor model, fixed DCT-240 decoder, and exact scoring definitions/limits without leaking any closed-form solver recipe (no mention of DCT-GLS prewhitening, banded Cholesky splines, ALS rank-1 factorization, or airflow-seeded FIR initialization).
- **100% Contract Fairness & Headroom**:
  - Every metric, tie-break, precision rule, integrity constraint, and threshold in `tests/run_verifier.py` is explicitly specified in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle achieves **19.51%–34.16%** pooled headroom and **21.81%–33.21%** max-regime headroom across all 5 continuous SLAs (all `>= 15%`), `0 / 7,308` airflow reversals, and zero flaky timing microbenchmarks.
- **Verified Wrong-Control Discrimination (7/7 Fail `0.0`)**:
  - Confirmed raw receipts in `authoring/.../b-controls/results/*/results.json` and `reward.txt` for all 7 controls across all 12 hidden regimes (`B = 144`):
    1. `ctrl1_nop`: `reward = 0.0` (`4/17`)
    2. `ctrl2_standalone_bypass`: `reward = 0.0` (`3/17`, blocked by anti-monkey-patch guard)
    3. `ctrl3_decoupled_static`: `reward = 0.0` (`4/17`)
    4. `ctrl4a_strong_joint_unwhitened` (competent joint FIR + rank-1 + Huber-TV gain + Wiener, unwhitened): `reward = 0.0` (`4/17`, pooled Neural `0.02875` vs `0.00569`)
    5. `ctrl4b_strong_static_joint_whitened` (exact DCT-GLS + joint FIR + Wiener, static gain): `reward = 0.0` (`4/17`, pooled Neural `0.19386`)
    6. `ctrl4c_strong_patch_adapt_wiener` (per-channel DCT-whitened + patch-wise gain + Wiener): `reward = 0.0` (`4/17`, pooled Neural `0.13695`)
    7. `ctrl4d_strong_per_channel_whitened_smooth` (per-channel exact spectral weights + 12-tap FIR + cubic-spline smooth gain): `reward = 0.0` (`4/17`; passes Flow `0.00267` but fails Neural `0.01504`, Chin `0.08557`, Shape `0.13067`, Contrast `0.12068`)

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks (PASS)

### Verified Native Harbor Receipts (No Redundant Re-Run Needed)
- **Oracle** (`synth/b-verify-jobs/bme-319-ieeetnsre-psg-mae-robust-multitask-oracle/bme-319-ieeetnsre-psg-mae-robust__uprM7mr`):
  - `verifier/reward.txt` = `1.0`
  - `result.json` `exception_info` = `null`, `n_errored_trials` = `0`
  - `verifier/results.json`: `17 / 17` pass across all 8 families (`F0`–`F7`, 12 regimes `R01`–`R12` at `B = 144`), `elapsed_sec = 51.405`, `peak_rss_mib = 815.29`, `total_airflow_reversals = 0 / 7308`, `determinism_max_abs_diff = 0.0`, `epoch_independence_max_abs_diff = 0.0`.
- **Nop** (`synth/b-verify-jobs/bme-319-ieeetnsre-psg-mae-robust-multitask-nop/bme-319-ieeetnsre-psg-mae-robust__YHJohSd`):
  - `verifier/reward.txt` = `0.0`
  - `result.json` `exception_info` = `null`, `n_errored_trials` = `0`
  - `verifier/results.json`: `4 / 17` pass (`13` fail: all 12 regimes + pooled SLA), `elapsed_sec = 21.454`, `peak_rss_mib = 765.24`, `total_airflow_reversals = 1299 / 7308`.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md`)
1. **Frozen SHA-256 & Encoder Prefix**: Recomputed SHA-256 for `model/__init__.py`, `model/masks.py`, `model/losses.py`, `model/PSG_Decoder.py`, and `model/PSG_Encoder.py[:2487]` (ending exactly at `def encode(self, patches, mask, witness):`). All 5 digests match `tests/run_verifier.py` constants byte-for-byte.
2. **Non-Causal FIR Lag Sign & Boundary Zero-Padding**: Checked `_apply_fir` in `tests/hidden_generator.py` (`MIN_LAG = -3`, `MAX_LAG = 8`, `d = k - 3`): `d > 0` puts `w[:-d]` into `u[d:]` (`u[t] += h[d] * w[t - d]`), `d < 0` puts `w[-d:]` into `u[:d]` (`u[t] += h[d] * w[t - d]`), zero outside `[0, 2999]`. Matches `CONTRACT.md` ("Lag d refers to witness sample t−d, zero outside the epoch") and `solution/encoder.inc` design matrix exactly.
3. **Contrast Metric (`loss_cont`)**: Checked `model/losses.py` (`F.pairwise_distance` with default `p=2, eps=1e-6`, `F.relu(pos_dist - neg_dist + 0.5)`, `(B, 10, 9)` via `detail=True`) and `tests/run_verifier.py` (`(H_R - H_T).abs().mean()`). Matches `CONTRACT.md` verbatim.
4. **Airflow Safeguard & Precision Rules**: Checked `tests/run_verifier.py` lines 177–190: computes `float64` uncentered RMS per 300-sample patch, selects `true_rms <= 0.25` vs `>= 0.90`, and rejects `pred_rms[low] >= pred_rms[high]` (ties fail). Pooled limits, per-regime limits, `float64` Neural mean, and `float64` regime pooling match `CONTRACT.md` identically.

---

## Final Decision

All mandatory Role C audit gates pass with zero defects (`score = 96`). Approved as **`ready_for_luna`**.
