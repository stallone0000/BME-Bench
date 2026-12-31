# Role C Independent Engineering, Real-BME-Systems & Anonymity Audit Report

- **Task ID**: `bme-301-ieeejbhi-eegdm-label-efficient-eeg`
- **Theme / Stack**: `T01_BSP` / `neuro-signal` (CPU, `bmebench-base-neuro-signal:arm64`)
- **Decision**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Grounding Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json`: `pub_year = 2026`, IEEE JBHI (`DOI 10.1109/jbhi.2026.3737616`), arXiv v5 (`2508.14086v5`). |
| Local `paper.pdf` valid PDF on disk | **PASS** | Valid PDF 1.7, 12 pages, 1,826,793 bytes, SHA-256 `d734aeb75d736a0e3cb503de697cf1396457efbfa62d0af247e2ce52fdc21c45`. |
| Local `paper.txt` >= 14,000 chars | **PASS** | 73,463 bytes (1,869 lines), SHA-256 `9c0924c53851b619ba072526d2db9d2049b4c7444ead4da33a2f8c2d1062a456`. |
| `PROVENANCE.md` section/equation -> repo map | **PASS** | Maps Sections III-A.1 (Eqs. 1–4), III-A.2 (Eqs. 5a,b–8, Fig. 2), III-B.1–3 (Eq. 9, Figs. 3–4), IV-A–C, and V-B/C directly to `model/diffusion_model_pl.py`, `model/s4standalone.py`, `model/diffusion_model.py`, `model/util.py`, `src/util.py`, `model/classifier.py`, `src/caching.py`, and `src/pretrain.py`. |
| Local `upstream-repo/` & exact `head_sha` | **PASS** | Verified `git rev-parse HEAD` = `003b5a2a016b2f02788ea5693d8b7cd00b6bd969` (`https://github.com/jhpuah/eegdm`), matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive source-code integration on critical path | **PASS** | AST comparison confirmed direct vendoring of `Wavenet`/`WavenetBlock` (`model/diffusion_model.py`), `SSMKernelDiag`/`FFTConv`/`log_vandermonde_naive`/`dplr`/`ssm` (`model/kernel.py` from `model/s4standalone.py`), `LatentActivityExtractor`/`LatentActivityReducer` (`model/classifier.py`), and `calc_diffusion_step_embedding` + `div_100_staged_mu_law`/`staged_mu_law`/`mu_law` (`model/util.py` from `model/util.py` and `src/util.py`), loaded with 6,849 pretrained weights in `environment/weights.json`. Role B's `ctrl2_bypass` (ignoring `tokens`) scored `0.0` (failed `anti_bypass_token_sensitivity` and 12/12 regimes). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

Audited every file under `tasks/bme-301-ieeejbhi-eegdm-label-efficient-eeg/` (`instruction.md`, `task.toml`, `environment/**`, `solution/solve.sh`, `tests/**`; no task-root `README.md` present):

- **Paper / Repo Identity Leaks**: **ZERO** matches for paper title, author names (`Puah`, `Goh`, `Zhang`, `Ye`, `Chan`, `Lim`, `Fong`, `Woon`, `Guan`), venue (`JBHI`, `IEEE`), DOI (`10.1109`), arXiv/bioRxiv/medRxiv IDs (`2508.14086`), GitHub/GitLab URLs (`jhpuah`, `eegdm`), or clinical benchmark dataset names (`TUEV`, `CHB-MIT`, `IIIC`).
- **Host / Local / Mirror Leaks**: **ZERO** matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`task.toml` Compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T01_BSP"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, and no `[verifier.environment]` block.

---

## 3. Real-BME-Systems Authenticity & Container Compliance

- **Authentic Biomedical Engineering Computation**: Genuine multi-lead EEG inverse problem and discharge waveform reconstruction operating on frozen bidirectional diagonal state-space (`S4D`-`Wavenet`) diffusion-pretrained latent gate features (`(B, 3, 250, 2, 8, 8)`), requiring nonlinear channel-conditioned latent inversion, spatial unmixing under lead drift / partial contact loss / ocular / recurring cardiac pulse / EMG / electrode-pop contamination, and multi-scale sub-pool-phase spike-and-slow-wave deconvolution at 200 Hz. Not an offline JSONL puzzle and not a generic black-box `model.fit()` wrapper.
- **Dockerfile & Runtime**: `environment/Dockerfile` uses authorized `FROM bmebench-base-neuro-signal:arm64`, keeps default root user, sets 2-thread env vars (`OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`), executes 100% offline deterministically on CPU, peaks at `793.28 MiB` (`0.77 GiB <= 3 GiB`), and completes full 12-regime verification in `70.235 s` (`<= 600 s`, `8.54x` margin).
- **Reference Solution Integrity**: Inspected `solution/solve.sh` in full. Modifies only `model/classifier.py` below `    # Downstream extension` and `model/decoder.py`; never touches `/tests/`, external files, or network; fits its latent inverter purely from synthetic probe voltages passed through `Encoder()` with fixed seed `192`.

---

## 4. Anti-Shortcut, Fairness & Baseline Discrimination Audit

- **No Shortcut / No Recipe Leak**: `CONTRACT.md` defines API, array coordinates, physical conventions, acquisition phenomenology, and exact scoring metrics without leaking algorithm steps, hyperparameters, or closed-form recipes.
- **100% Fairness & Headroom**: Every enforced check in `tests/run_verifier.py` and `tests/phantom_suite.py` (frozen file hashes, `model/classifier.py` pre-marker integrity, read-only input/encoder immutability, determinism & cross-subject independence, output shape/dtype/finiteness, `±130 µV` and `±65 µV/sample` caps, all 5 mean and per-regime ceilings with equality passing) is explicitly stated in `instruction.md` + `environment/CONTRACT.md`.
  - Oracle mean headrooms: `21.78%` (`slope`) to `34.99%` (`slow_component`).
  - Oracle worst per-regime headroom: `19.30%` (`lost_deflection` on `R08_contact_loss`). All exceed the `>= 15%` fair-headroom requirement.
  - Zero flaky host-load microbenchmarks.
- **Wrong-Control Discrimination (Verified via JSON Receipts in `authoring/.../b-controls/`)**:
  - `ctrl1_nop`: `4/6` cases passed, `reward = 0.0`.
  - `ctrl2_bypass` (ignores `tokens`): `11/28` passed, fails `anti_bypass_token_sensitivity` and `12/12` regimes, `reward = 0.0`.
  - `ctrl3_naive`: `11/28` passed, fails `12/12` regimes, `reward = 0.0`.
  - `ctrl4_strong_baseline` (multi-layer ridge+logit inverter + cross-epoch LCMV beamformer + prototype Wiener gating): `12/28` passed, fails `11/12` regimes and all `5/5` means, `reward = 0.0`.
  - `ctrl5_ultra_strong` (quadratic 50 Hz inverter + spectral alpha attenuation + contact-loss/jump quality weights + 4-step Huber IRLS + AR(1) whitening + 4-phase 11-scale matched filter; lacks cross-epoch pulse subspace & slow-wave residual fit): `21/28` passed, fails `4/12` regimes (`R04`, `R10`, `R11`, `R12`) and `3/5` means, `reward = 0.0`.

---

## 5. Native Harbor 0.28.0 Receipts & Ground-Truth Spot-Checks

### Verified Role B Harbor 0.28.0 Artifacts
- **Oracle Job** (`synth/b-verify-jobs/bme-301-ieeejbhi-eegdm-label-efficient-eeg-oracle/bme-301-ieeejbhi-eegdm-label-eff__A937HNa`):
  - `verifier/reward.txt`: `1.0`
  - `result.json`: `verifier_result.rewards.reward = 1.0`, `exception_info = null`, `reward_valid = true`, `n_errors = 0`.
  - `verifier/results.json`: `28/28` passed across all 16 families (12 hidden regimes × 8 subjects × 16 epochs = 1,536 epochs), `elapsed_sec = 70.235`, `encode_sec = 42.902`, `infer_sec = 15.009`, `peak_rss_mib = 793.28`, `max_abs_uv = 112.0`, `max_abs_diff_uv = 37.792`.
- **Nop Job** (`synth/b-verify-jobs/bme-301-ieeejbhi-eegdm-label-efficient-eeg-nop/bme-301-ieeejbhi-eegdm-label-eff__5zVFp7Y`):
  - `verifier/reward.txt`: `0.0`
  - `result.json`: `verifier_result.rewards.reward = 0.0`, `exception_info = null`, `reward_valid = true`, `n_errors = 0`.
  - `verifier/results.json`: `4/6` passed (failed `interface_b1_probe` and `anti_bypass_token_sensitivity`), `elapsed_sec = 0.568`.

### Direct Ground-Truth Spot-Checks (`tests/` vs `CONTRACT.md` & `environment/`)
1. **Centered 21-sample slow-component operator `S`** (`tests/phantom_suite.py`): `np.cumsum(np.pad(P64, ((0,0),(0,0),(11,10))), axis=-1)` followed by `(cs[..., 21:] - cs[..., :-21]) / 21.0` evaluates `(1/21) * sum_{m=n-10}^{n+10} P_zero_padded[m]` for every `n in 0..999` — exact match to `CONTRACT.md`, zero off-by-one error.
2. **Clamping operator `K`, forward difference `D`, and weak-epoch mask `W`** (`tests/phantom_suite.py`): `K = np.clip(P64, np.minimum(0, Y64), np.maximum(0, Y64))`, `D(P) = P[..., 1:] - P[..., :-1]`, and `W = (max_abs > 0.0) & (max_abs <= 52.0)` match `CONTRACT.md` definitions verbatim; equality passes on all ceilings and bounds.
3. **Bidirectional kernel reverse-offset convention** (`environment/model/kernel.py` line 424): `k = F.pad(k0, (0, L)) + F.pad(k1.flip(-1), (L, 0))` under `2L`-point circular FFT places forward index 0 at lag 0 (current sample) and reverse index 0 at lag `-1` (next sample), exactly matching `CONTRACT.md`.
4. **Frozen file & classifier prefix SHA-256 hashes** (`tests/run_verifier.py`): Independently recomputed all 6 frozen file SHA-256 digests (`encoder.py`, `weights.json`, `model/__init__.py`, `model/diffusion_model.py`, `model/kernel.py`, `model/util.py`) plus the pre-marker prefix SHA-256 of `model/classifier.py`; all 7 match `run_verifier.py` byte-for-byte.

---

## Final Verdict

All hard-reject gates pass with zero defects (`score = 96`). Approved as **`ready_for_luna`**.
