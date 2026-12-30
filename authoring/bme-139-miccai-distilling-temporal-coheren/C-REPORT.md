# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1)

**Task ID:** `bme-139-miccai-distilling-temporal-coheren` (`T03_MIC`, stack: `imaging-gpu` / offline deterministic CPU execution)  
**Verdict:** `ready_for_luna`  
**Audit Score:** `96 / 100`  
**Defects:** `0`

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification (Iron Law)

| Check | Status | Evidence |
|---|---|---|
| Publication year in `(2025, 2026)` | **PASS** | `seed_spec.json` (`pub_year: 2026`, MICCAI 2026, `arXiv:2606.31198v1`, 30 June 2026). |
| `paper.pdf` exists & valid PDF | **PASS** | `authoring/.../paper.pdf` -> valid PDF v1.7, 11 pages. |
| `paper.txt` exists & `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` -> `31,524` bytes (`824` lines). |
| `upstream-repo/` exists & exact `head_sha` | **PASS** | `git rev-parse HEAD` == `70c2a742619b805201c9a4640ceae51fe48cbf4a`, matching `seed_spec.json`. |
| `PROVENANCE.md` concrete execution map | **PASS** | Maps paper §§1–2, 3.1–3.2, 3.3 Eqs 1–2, 3.4 Fig 3 Eqs 3–4, 3.5 Eq 5, §§4.1–4.3 directly to `vid_main_flip_kd_proto_ddp.py`, `src/utils/losses.py`, `src/utils/ultrasound_flow.py`, `src/utils/util.py`, `src/dataloader/temporal_dataset_ddp.py`, and `vid_infer_single_patient.py`. |
| Substantive upstream source-code integration on critical path | **PASS** | Direct diff against `upstream-repo/` confirms verbatim critical-path operators in `environment/src/utils/losses.py` (`BCEDiceLoss`), `environment/src/utils/util.py` (`_warp_with_flow`, `warp_image_with_flow`, `warp_feature_with_flow`), `environment/src/engine.py` (`knowledge_distillation_loss`, `masked_avg_pool`, `get_adaptive_threshold`, `pair_losses` with `noc_mask` and foreground/background prototype cosine similarity + complementary area weighting), and `environment/src/utils/ultrasound_flow.py` (`preprocess_ultrasound_for_flow`, `median_filter_flow`, `compute_farneback_flow`). Immutable SHA-256 enforcement blocks bypass (`c2_standalone_bypass = 0.0`). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

- **Agent-visible & full task directory regex audit (`tasks/bme-139-miccai-distilling-temporal-coheren/`)**:
  - Zero matches for paper title, author names, affiliations, venue (`MICCAI`), arXiv/bioRxiv/DOI/GitHub/GitLab URLs, repo identifiers (`dtc-trus`, `dydevelop`, `2606.31198`), or clinical dataset names (`TRUS-V`, `SUN-SEG`).
  - Zero matches for local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - No `README.md` in task root; no extraneous URLs or emails anywhere in `tasks/`.
- **`task.toml` compliance**:
  - `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`.
  - No `[verifier.environment]` block.
  - `[environment]` enforces `network_mode = "no-network"`, `cpus = 2`, `memory_mb = 4096`, `storage_mb = 8192`, `gpus = 0`.
- **Manifest integrity**:
  - All 13 SHA-256 digests in `PUBLIC-HANDOFF.md` match `tasks/bme-139-miccai-distilling-temporal-coheren/` verbatim.
  - All 8 starter hashes in `tests/sources.sha256` match `environment/src/**` verbatim.
  - All 5 frozen verifier hashes in `b-r1-freeze.sha256` match `tests/**` verbatim.

---

## 3. Real-BME-Systems Authenticity & Infrastructure Gate

- **Authorized base image & container hygiene (`environment/Dockerfile`)**:
  - Uses `FROM bmebench-base-imaging-gpu:arm64`, retains default root user, sets single-threaded numeric library env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`), and copies only `CONTRACT.md`, `smoke.py`, and `src/`.
- **Authentic biomedical engineering computation**:
  - Models a realistic 25 Hz strictly causal intraoperative transrectal ultrasound (TRUS) video calibration subsystem: 3D elevation speckle decorrelation, evolving concave/bilobar prostate cross-section material SDFs, diffeomorphic non-rigid pelvic biomechanics (posterior probe-tip indentation + lateral bulging + periprostatic fascial sliding), probe-stationary near-field ring-down clutter, deep moving acoustic shadows, exterior double-echo reverberations, abrupt mid-sweep acoustic coupling shifts, and single-frame 24-channel acoustic-envelope-gated residual distillation into a frozen 2D segmenter.
  - Not a JSONL stdin/stdout puzzle and not a black-box `model.fit()` wrapper.
- **Offline determinism & memory budget**:
  - Executes 100% offline (`network_mode = "no-network"`).
  - Determinism & case-independence audit verified `df = 0.00e+00, ds = 0.00e+00`.
  - Peak verifier + worker RSS is `1552.02 MiB` (well within the `3072 MiB` budget).

---

## 4. Anti-Shortcut, Fairness, Headroom & Baseline Discrimination Audit

- **Anti-shortcut & no recipe leakage**:
  - `CONTRACT.md` specifies the physical signal model, array/coordinate conventions, strict causality rules, fixed upstream `src/engine.py` operator, and grading barriers/ceilings without leaking closed-form solver recipes (no mention of cubic B-splines, Huber-IRLS, EM clutter estimation, or circular DP contour tracing).
  - `solution/solve.sh` only updates `src/utils/ultrasound_flow.py` and `src/train.py` cleanly; neither `solution/registration.py` nor `solution/repair.py` reads `/tests/` or accesses external state (`_GRID_CACHE` in `registration.py` caches only shape-keyed constant B-spline basis matrices).
- **Wrong-control & Round-0 regression discrimination (`authoring/.../b-controls/r1/control_results.json`)**:
  - `c1_nop`: `reward = 0.0` (`15/124` passed).
  - `c2_standalone_bypass`: `reward = 0.0` (`0/2`, blocked immediately by immutable SHA-256 snapshot check).
  - `c3_decoupled_naive`: `reward = 0.0` (`50/124` passed).
  - `c4_strong_baseline` (causal quadratic IRLS flow + 12-ch RLS + SDF EWMA): `reward = 0.0` (`110/124` passed; fails 5/6 pooled SLAs, 6/6 regime SLAs, and 3 barriers).
  - `c5_round0_winner` (Round 0 non-causal full-sweep polynomial + bidirectional smoothing): `reward = 0.0` (`59/124` passed; fails all `12/12` causality audits, all `12/12` SLAs, and 41 barriers).
  - `c6_very_strong_24ch` (causal quadratic IRLS flow + 24-ch acoustic-gated RLS + SDF EWMA without B-spline/capsule DP): `reward = 0.0` (`117/124` passed; fails Motion, Strain, Supervision, and Regime Flicker across 12 regimes).
- **Fair oracle headroom (`>= 15%` across all 12 pooled and worst-regime continuous metrics)**:
  - Motion: `+16.53%` pooled (`0.126035 <= 0.151`), `+28.75%` worst regime (`0.135378 <= 0.190`).
  - Strain: `+16.22%` pooled (`0.016336 <= 0.0195`), `+19.38%` worst regime (`0.023703 <= 0.0294`).
  - Supervision: `+31.44%` pooled (`0.026739 <= 0.0390`), `+38.00%` worst regime (`0.031622 <= 0.0510`).
  - Overlap: `+60.12%` pooled (`0.006301 <= 0.0158`), `+52.52%` worst regime (`0.010255 <= 0.0216`).
  - Flicker: `+37.59%` pooled (`0.026838 <= 0.0430`), `+26.95%` worst regime (`0.037986 <= 0.0520`).
  - Tail: `+59.37%` pooled (`0.061763 <= 0.152`), `+51.41%` worst regime (`0.098154 <= 0.202`).

---

## 5. Role B Native Harbor 0.28.0 Receipts Verification

Verified directly on disk (timestamps confirm both Harbor trials completed after `b-r1-freeze.sha256` was sealed):

- **Oracle (`bme-139-miccai-distilling-temporal-coheren-oracle/bme-139-miccai-distilling-tempor__7FUQ2pM`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`, `verifier_result.rewards.reward: 1.0`
  - `verifier/results.json`: `124 / 124` checks passed (`2` integrity, `96` per-case barriers across `12` regimes, `12` causality audits, `1` determinism/independence, `1` RSS budget, `6` pooled SLAs, `6` every-regime SLAs), `elapsed_sec = 102.657 s` (`5.84x` margin vs `600 s` timeout), `peak_rss_mib = 1552.02 MiB`.
- **Nop (`bme-139-miccai-distilling-temporal-coheren-nop/bme-139-miccai-distilling-tempor__vSv474z`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`, `verifier_result.rewards.reward: 0.0`
  - `verifier/results.json`: `15 / 124` passed (`109` failed), `elapsed_sec = 50.583 s`, `peak_rss_mib = 1498.07 MiB`.

---

## 6. Ground-Truth Spot-Check (`tests/verify.py` & `tests/phantom.py` vs `CONTRACT.md`)

1. **Backward Displacement Sign, `np.gradient`, and Diffeomorphic Jacobian (`verify.py:254-260`, `phantom.py:536-541`, `util.py:40`)**:
   - `np.gradient(flow, axis=(2, 3))` unpacks `(df_dy, df_dx)` for `(T-1, 2, H, W)`, matching `ux, uy = df_dx[:, 0], df_dy[:, 0]`, `vx, vy = df_dx[:, 1], df_dy[:, 1]`, and `det(J) = (1 - ux)(1 - vy) - uy * vx in [0.55, 1.55]`. Backward pull `(x - u, y - v)` with `align_corners=True` matches `CONTRACT.md` and `src/utils/util.py`.
2. **4-Connected Betti Invariance & Volume/Overlap Barriers (`verify.py:231-242, 313-334`)**:
   - `check_betti` uses strict 4-connectivity `[[0,1,0],[1,1,1],[0,1,0]]` for both `beta_0` on `M` and `beta_1` (interior `~M` components not touching rows `0, -1` or cols `0, -1`), matching `CONTRACT.md`. Volume conservation `<= 0.10` and single-frame overlap `<= 0.065` match verbatim.
3. **Six Continuous Metrics, Tail Quantile & Phantom Signal Consistency (`verify.py:263-351`, `phantom.py:497-696`)**:
   - All 6 metric definitions, bands (`Z >= -5` on cal frames `1..11`, `-3 <= Z <= 3` on cal `0..11` / dep `1..9` / dep `0..9`), `ceil(0.95 * (N - 1))` tail index, `float32` warps + `float64` reductions, and all 12 ceilings match `CONTRACT.md` exactly. Phantom `teacher` / `restored` 24-channel acoustic-gated error basis with random orthogonal channel mixing `Q` and flip-asymmetric scaling `alpha_flip in [0.55, 1.45]` matches `CONTRACT.md` exactly.
4. **Strict Causality Audits (`verify.py:536-592`)**:
   - Audits all 12 regimes under both future-frame donor perturbation (including `c = 0` on regimes 0 and 5) and prefix truncation `[:c + 1]` against `CAUSALITY_TOL = 1e-5`, matching `CONTRACT.md` verbatim.

---

## Final Decision

All mandatory iron-law, authenticity, anonymity, fairness, headroom, baseline-discrimination, and native Harbor 0.28.0 receipt checks pass with **0 defects**. Approving `ready_for_luna`.
