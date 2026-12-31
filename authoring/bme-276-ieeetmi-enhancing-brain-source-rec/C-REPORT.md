# BME-Bench v1.0 — Role C Independent Engineering, Real-Systems & Anonymity Audit Report

**Task ID:** `bme-276-ieeetmi-enhancing-brain-source-rec`  
**Theme / Stack:** `T07_NRE` / `neuro-signal`  
**Verdict:** `ready_for_luna`  
**Score:** **96 / 100**  
**Defects:** `0`

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification

- **Seed Metadata (`seed_spec.json`):** `pub_year = 2026` (valid in `{2025, 2026}`), IEEE TMI, DOI `10.1109/tmi.2025.3594724`, preprint `2411.00143v2`.
- **Full-Text Paper Assets:**
  - `authoring/.../paper.txt`: Present (symlink to prefetched), **67,979 chars** (68,633 bytes), well above the `>= 14,000` char requirement.
  - `authoring/.../paper.pdf`: Present (symlink to prefetched), **8,894,633 bytes**, verified valid PDF 1.7 (`%PDF-1.7`, 13 pages).
- **Provenance Mapping (`PROVENANCE.md`):** Maps 7 concrete paper sections/equations/figures (`II-A (1)`, `III-A (2) Fig. 1 Appendix A`, `III-B Fig. 2 (3)`, `III-C (4) V-F V-G`, `IV-B (5)–(6) Fig. 3`, `IV-C (7)–(12) V-A to V-D`, `Appendix B Fig. 11 V-E VI-A`) to concrete upstream repo files (`conditioning/EEG_forward_model.py`, `conditioning/utils.py`, `networks/unet.py`, `supervised_model.py`, `utils/data_utils.py`, `utils/metrics.py`, `evaluation_script.py`, `utils/things_eeg.py`, and nominal/alternate BEM lead-field arrays).
- **Official Upstream Checkout (`upstream-repo/`):** Exists with clean working tree and exact `HEAD` SHA `4545f5f50ab4e74ed6a87ea297cb952b88c0aead`, matching `seed_spec.json` and `PROVENANCE.md`.
- **Substantive Upstream Code Integration on Critical Path:**
  - `environment/EEG_forward_model.py` directly adapts upstream `mkfilt_eloreta_v2` (vectorized as `inverse_filter`) and `EEGforward` (`forward_specific`, `pseudo_inv_specific`, `vector_to_volume`, `volume_to_vector` on the 15³ lattice with `(0,1,0,1,0,1)` high-side padding to 16³).
  - `environment/unet.py` retains upstream `QKVAttention` verbatim from `networks/unet.py` lines 395–424 alongside `SpatialBlock` on the mandatory two-stage execution path (`pseudo_inv_specific -> condition -> SpatialBlock -> volume_to_vector`).
  - `tests/head0.npz` (`(2, 61, 599, 3)` float32 lead fields, `xyz`, `ijk`) and `tests/head1.npz` (`(2, 61, 531, 3)` float32 lead fields, `xyz`, `ijk`) are extracted directly from the upstream anatomical head BEM models.
  - `standalone-bypass` control verified at `reward = 0.0` (caught by `two_stage_pipeline_and_anti_bypass` and failing all 12 sessions).

**Gate 1 Verdict:** PASS.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Agent-Visible Files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/EEG_forward_model.py`, `environment/unet.py`, `environment/smoke.py`):**
  - Full case-insensitive regex grep across all agent-visible files returned **0 matches** for paper title, author surnames (`Morik`, `Hashemi`, `Müller`/`Muller`, `Haufe`, `Nakajima`), venue (`IEEE TMI`), DOI (`10.1109`), arXiv/bioRxiv IDs (`2411.00143`), GitHub/GitLab URLs (`3d-piunet`), HTTP/HTTPS URLs, or upstream dataset/method identifiers (`eloreta`, `fsaverage`, `OAS004`).
- **Entire Task Tree (`tasks/bme-276-ieeetmi-enhancing-brain-source-rec/`):**
  - Full case-insensitive grep returned **0 matches** for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
- **Metadata & Packaging Hygiene:**
  - `tests/head0.npz` and `tests/head1.npz` contain only pure numeric arrays (`fields.npy`, `xyz.npy`, `ijk.npy`) with normalized zip timestamps `(1980, 1, 1, 0, 0, 0)`.
  - Required BSD-3 and MIT license notices are preserved in `tests/NOTICE` (outside the agent image).
  - `task.toml` specifies `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T07_NRE"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, and contains **no** `[verifier.environment]` block.

**Gate 2 (Anonymity) Verdict:** PASS (`anonymity_clean: true`).

---

## 3. Real-BME-Systems Authenticity Audit

- **Domain & Physics Authenticity:** Genuine volumetric 3D EEG brain source reconstruction over real 14 mm rotated-lattice anatomical BEM lead fields (`M = 50–61` electrodes, `N = 531–599` active cortical/subcortical voxels, free 3D dipole orientation). Solving the benchmark requires coupled biomedical inverse physics across each 448-event session:
  1. Exact voltage recovery through the nominal eLORETA block-weight inverse operator $P$;
  2. Robust rejection of isolated signed electrode contact transients (up to 65% of events, 1–4 electrodes, $2$–$8\times$ clean std);
  3. Joint session-wide blind calibration of positive amplifier gains $g$ and tissue conductivity interpolation $\lambda \in [0, 1]$ between nominal and alternate BEM lead fields;
  4. Adaptation to session-level spatial width distribution shifts (`10–30 mm`) and rotated/permuted volumetric storage lattices (`ijk` decoupled from head-frame `xyz`);
  5. Uncertainty-aware Bayesian spatial current reconstruction balancing diffuse linear smearing against sharp MAP peak/width bias across 5 simultaneous metrics.
- **Container & Runtime Hygiene:**
  - `environment/Dockerfile` builds from authorized `bmebench-base-neuro-signal:arm64`, keeps the default `root` user, enforces `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2`, runs 100% offline deterministically on CPU, and peaks at **1636.53 MiB** combined RSS (`worker = 1480.21 MiB`, `grader = 156.32 MiB`) — well within the `<= 3072 MiB` budget.
- **Oracle Integrity (`solution/solve.sh`):** Cleanly appends `EEG_forward_model.inc` and `unet.inc` below `# EDIT BELOW`; does not read `/tests/` or cheat; uses `QKVAttention` from `unet.py` for chunked posterior pooling.

**Gate 3 (Real-Systems Authenticity) Verdict:** PASS (`real_systems_verified: true`).

---

## 4. Anti-Shortcut, Fairness & Discrimination Controls Audit

- **No Shortcut / No Recipe Leak:** The inverse problem is non-convex (blind $(g, \lambda)$ + heavy-tailed outliers + latent $(c, \sigma, u)$ posterior integration), not self-fuzzable or self-certifiable KKT. `CONTRACT.md` specifies exact interfaces, physical conventions, observation model, and evaluation equations without leaking algorithm recipes.
- **Fair Oracle Headroom:** Across all 65 continuous metric gates (5 pooled + 12 sessions × 5 axes), oracle headroom is **24.70%–61.82%** (minimum `24.70%` on `B5_h1_high_noise_hetero` `Field`, pooled `25.66%–27.40%`, Band A min `30.93%`), comfortably exceeding `>= 15%`. Zero host-load microbenchmarks.
- **Verified Role B Discrimination Controls (`authoring/.../b-controls/`):**
  1. `nop`: `reward = 0.0` (`0/2` passed, aborted at static contract check).
  2. `standalone-bypass`: `reward = 0.0` (`6/20` passed, `8/8` families failed including `two_stage_pipeline_and_anti_bypass` and all 12 sessions).
  3. `decoupled-static`: `reward = 0.0` (`7/20` passed, `7/8` families failed; fails all 12 sessions + pooled).
  4. `strong-competent-baseline` (exact $P$ inversion + 2-step robust Huber gain + dense 15-width Gaussian MAP search + per-event IRLS, fixed $\lambda=0.5$): `reward = 0.0` (`10/20` passed, **7/8 families failed** across 9/12 sessions + pooled).
  5. `strong-mmse-fixed-lambda` (full Bayesian MMSE posterior expectation over 11 widths × $N$ voxels + 3-step robust gain + IRLS, fixed $\lambda=0.5$): `reward = 0.0` (`17/20` passed, **2/8 families failed**: `A3_h0_high_cond_gain`, `A4_h1_extreme_cond_gain`, `pooled_12_session_sla`), proving joint conductivity estimation is strictly load-bearing.

---

## 5. Verification of Role B Native Harbor 0.28.0 Receipts

All files in `tasks/bme-276-ieeetmi-enhancing-brain-source-rec/` have latest mtime `2026-12-31T08:28:17.71Z`, strictly preceding both Harbor trials, and both trials share identical `task_checksum = bbec24ba388085df31c776d8d3153a760d74b3c44a50eab1127f0cc177f875aa`:

| Trial | Directory | `reward.txt` | `exception_info` | `reward_valid` | Cases Passed | Runtime |
|---|---|---:|---|---|---:|---:|
| **Oracle** | `bme-276-ieeetmi-enhancing-brain-source-rec-oracle/bme-276-ieeetmi-enhancing-brain__Vnokait` | **1.0** | `null` | `true` | **20 / 20** (`8/8` families) | `22.234 s` verify (`20.405 s` worker) |
| **Nop** | `bme-276-ieeetmi-enhancing-brain-source-rec-nop/bme-276-ieeetmi-enhancing-brain__RERkFEQ` | **0.0** | `null` | `true` | **0 / 2** (static contract fail) | `0.0 s` verify |

---

## 6. Ground-Truth Spot-Check (`tests/` vs `CONTRACT.md`)

1. **Prefix/Suffix Integrity Digests (`run_verifier.py` `STARTER_SPEC` vs `environment/*.py`):** Independently recomputed SHA-256 digests through `# EDIT BELOW\n` for both `EEG_forward_model.py` and `unet.py`; both prefix and suffix hashes match `STARTER_SPEC` identically.
2. **Exact Metric Formulas (`run_verifier.py` `_evaluate_session_metrics` vs `CONTRACT.md`):**
   - `Direction`: $\sum_i p_i \sqrt{\max(0, 2 - 2 X_i \cdot Y_i / (a_i \max(b_i, 10^{-12})))}$ matches `CONTRACT.md` exactly.
   - `Transport`: 7 exact projection axes normalized to unit vectors, ascending sort on `xyz @ d`, exact cumulative mass difference integrated over `np.diff(z[order])`, averaged over 7 directions — matches `CONTRACT.md` verbatim.
   - `Current`, `Peak`, `Field`, hard bounds (`finite` and $0.05 \le \|Y\|_F \le 4.0$), and all 15 `LIMITS` entries (`Pooled`, `Band A (7)`, `Band B (5)`) match `CONTRACT.md` to every digit with inclusive `<=` in `float64`.
3. **Physical Generative Bounds & Rotated Lattice (`run_verifier.py` `SESSION_SPECS` + `_transform_ijk` vs `CONTRACT.md`):**
   - Every hidden session strictly obeys `B=448`, `M in [50, 61]`, `N in {531, 599} ⊂ [500, 650]`, `sigma in [10, 30] mm`, `||X||_F in [0.6, 1.6] nA·m`, `lam in [0, 1]`, `log g in [-0.5, 0.5]` before mean-1 normalization, `nl_ev in [0.06, 0.46] ⊂ [0.05, 0.50]`, minority transients (`1..4` channels), and proper 3D `ijk` rotations (`rot_a`, `rot_b`) staying inside `[0, 14]` while preserving head-frame `xyz` and component order.
4. **Anti-Bypass Instrumentation (`worker_exec.py`):** Non-invasively checks 1-to-1 two-stage wiring, catches trivial pass-throughs without false positives on genuine Stage 1/Stage 2 implementations, checks immutability of fixed `EEGforward` methods, checks zero stdout on both Python `sys.stdout` and OS fd 1, and checks determinism + cross-session independence via a trailing rerun of session 0 (`max_abs_diff = 0.0 <= 1e-7`).

---

## Final Decision

Zero defects identified. All authenticity, provenance, anonymity, fairness, discrimination, and Harbor 0.28.0 receipt checks pass decisively. **Approved as `ready_for_luna` (score 96/100).**
