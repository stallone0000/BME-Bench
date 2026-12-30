# Role C Independent Engineering, Real-Systems & Anonymity Audit Report

**Task ID**: `bme-147-ieeetbme-integrating-machine-learn` (`T09_BRB`, `physics-robotics`)  
**Verdict**: `ready_for_luna`  
**Audit Score**: `96 / 100` (0 defects)

---

## 1. Full-Text 2025–2026 Paper & Official Repo Grounding (PASS)

- **Metadata (`seed_spec.json`)**: `pub_year = 2026` (IEEE TBME, DOI `10.1109/tbme.2026.3691975`; Dec 2025 bioRxiv preprint), `repo_url = https://github.com/utahmobl/opencap-processing-grf`, `head_sha = 6369b19d9b53fa357befe651401af25b8350622d`.
- **Full-Text Artifacts on Disk**:
  - `authoring/bme-147-ieeetbme-integrating-machine-learn/paper.txt`: exists, **55,159 chars** (`>= 14,000` chars).
  - `authoring/bme-147-ieeetbme-integrating-machine-learn/paper.pdf`: exists, valid **PDF 1.7, 9 pages** (590 KB).
- **Upstream Repository Verification**:
  - `authoring/bme-147-ieeetbme-integrating-machine-learn/upstream-repo/` verified at exact `HEAD = 6369b19d9b53fa357befe651401af25b8350622d`.
  - Verified raw tensor storage blobs inside `environment/gait_dynamics/models/cop_mlp_ar.pt`: all **6/6** neural weight/bias tensors match `upstream-repo/OpenSimPipeline/ForGaitDynamics/cop_mlp_ar.pt` byte-for-byte by SHA-256 (the 4 additional tensors in the workspace checkpoint are the converted normalization/reference vectors `mu_X`, `std_X`, `HEEL_X_AVG`, `HEEL_Y_AVG` so `torch.load(..., weights_only=True)` loads safely without arbitrary pickle execution).
- **Provenance Mapping (`PROVENANCE.md`)**: Concrete mapping from Paper Sections II-A–III-E, Fig. 1, and Tables 1–3 to upstream files (`FootContactOptimizer.py`, `COP_Predictor.py`, `cop_mlp_ar.pt`, `RajogopalArmless_Generic.osim`, `mainOpenSimAD.py`, `muscleModelOpenSimAD.py`, `computeJointLoading.py`) and their adapted execution-path modules in `gait_dynamics/`.
- **Critical-Path Integration**: Verified live call-count and weight-equality instrumentation in `tests/evaluate_hidden.py`, and Role B's `control2_standalone_bypass` scored `0.0` (`3/31`, caught by `F7`).

---

## 2. Day-1 Anonymity & Zero Provenance / Infra Leak Audit (PASS)

- **Agent-Visible Provenance Sweep** (`instruction.md`, `task.toml`, `environment/**`; no task-root `README.md`):
  - **ZERO** leaks of paper title, author names, venue, DOI, arXiv/bioRxiv IDs, or GitHub/GitLab URLs.
  - `environment/NOTICE` contains an anonymized Apache 2.0 copyright/modification notice with no author names, repository name, paper title, venue, DOI, or URL.
- **Entire Task Directory Local/Infra Sweep** (`tasks/bme-147-ieeetbme-integrating-machine-learn/`):
  - **ZERO** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared` paths, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`).
  - **ZERO** `.pyc`, `__pycache__`, or `.git` artifacts.
- **Configuration (`task.toml`)**: `author_name = "BME-Bench"`, no `[verifier.environment]` block, `cpus = 2`, `memory_mb = 4096`, `verifier.timeout_sec = 900.0`.

---

## 3. Real-BME-Systems Authenticity & Container Audit (PASS)

- **Authentic Biomedical Engineering Computation**: Full 4-stage 23-DOF 3D musculoskeletal gait dynamics pipeline grounded in the upstream codebase:
  1. Stage 1 (`foot_contact_optimizer.py`): PyTorch L-BFGS vertical drift trajectory optimization on `.trc` markers (`FootPositionOptimizer`);
  2. Stage 2 (`cop_predictor.py`): Autoregressive neural `MLP_AR` stance COP prediction using the frozen upstream weights (`models/cop_mlp_ar.pt`);
  3. Stage 3 (`direct_collocation/hybrid_tracker.py` + `multibody_rnea.py`): Coupled CasADi/IPOPT direct-collocation tracking over 23-DOF recursive Newton–Euler inverse dynamics parsed from `models/gait23_musculoskeletal.osim` with 12-sphere smooth Hunt–Crossley foot-ground contact;
  4. Stage 4 (`joint_loading.py` + `direct_collocation/muscle_model.py`): 18-group lower-limb static muscle recruitment using `DeGrooteFregly2016MuscleModel` Hill-type force-length-velocity curves to compute compressive ankle/knee/hip JCFs and medial knee contact force (MCF).
- **Container & Runtime Hygiene (`environment/Dockerfile`)**:
  - Uses authorized `bmebench-base-physics-robotics:arm64` base image.
  - Keeps default `root` user and sets deterministic single-threaded BLAS/OpenMP/PyTorch env vars plus `PYTHONDONTWRITEBYTECODE=1`.
  - CPU-only, 100% offline, deterministic (`max_abs_diff = 0.0` between API and CLI), peak RSS `0.824 GiB <= 3.0 GiB`.
- **Immutable Asset Integrity**: All 4 immutable workspace assets (`gait23_musculoskeletal.osim`, `cop_mlp_ar.pt`, `multibody_rnea.py`, `muscle_model.py`) match the SHA-256 digests enforced by `tests/evaluate_hidden.py`.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No Algorithm Recipe Leaks**: `CONTRACT.md` defines only I/O schemas, unit/coordinate/sign conventions, hard physical invariants, exact metric definitions, and dual-lock thresholds — explicitly noting no prescribed estimator, filter, or internal padding.
- **No Cheating in Oracle (`solution/solve.sh`)**: Grep and inspection confirmed zero references to `/tests/`, `fixtures/`, `gt.npz`, `manifest.json`, or hidden regime IDs.
- **Ground-Truth & Verifier Spot-Checks (`tests/evaluate_hidden.py` vs `environment/CONTRACT.md`)**:
  1. **Pooled Metric Rounding & Thresholds** (`evaluate_hidden.py:554-568, 678-693` vs `CONTRACT.md` §6.2): Per-regime worst-case ceilings compare unrounded values with strict `>` failure (equality passes); each regime metric is then rounded via `round(v, 5)`, averaged equally across all 16 regimes, and rounded via `round(float(np.mean(vals)), 5)` before `<= ceil` check. Exact 1:1 match.
  2. **Treadmill Belt Velocity Sign & Precedence** (`evaluate_hidden.py:432` vs `CONTRACT.md` §2.1): Spot-checked `reg05_treadmill_fast_rot_l` (`heading_deg = 62.0`, `treadmill_speed_mps = 1.010834`, `treadmill_belt_velocity_xz = [0.474558, -0.892514] = [v cos 62°, -v sin 62°]`). Verifier passes `treadmill_belt_velocity_xz` directly to `eval_dynamics_numpy` on treadmill trials and `(0.0, 0.0)` on overground trials. Exact 1:1 match.
  3. **Eroded Interior Swing Mask, Loaded-Stance COP Mask & Muscle Equilibrium RMS** (`evaluate_hidden.py:300-310, 495-535` vs `CONTRACT.md` §5.5–5.6, §6.1): `interior_swing_mask` tests `Fy_true < 2.0 N` across `[max(0, k-2), min(M, k+3))` with empty-mask mean `0.0` and ceiling `35.0 N`; `cop_mask` uses `Fy_true > 0.15 * BW` with exact documented fallback; static muscle equilibrium RMS spans the 6 lower-limb DOFs over `Fy_true > 25.0 N` with ceiling `8.0 Nm`. Exact 1:1 match.
  4. **Anti-Bypass `DeGrooteFregly2016MuscleModel` Count** (`evaluate_hidden.py:242` vs `CONTRACT.md` §1.2): Verifier requires `>= 18 * M` calls per trial, directly matching `CONTRACT.md` §1.2 ("across all 18 lower-limb muscle groups per frame"), and verifies `MLP_AR.forward` against exact `cop_mlp_ar.pt` weights while permitting legitimate model caching.
- **Oracle Headroom & Discrimination**:
  - Oracle achieves `>= 20.0%` headroom across every binding pooled SLA (min `+22.8%` on `moment_10dof_mae_bwht`, `+24.6%` on `grf_3d_mae_bw`) and every per-regime worst-case ceiling (min `+20.0%` on `kam_peak_err_bwht`, `+20.9%` on `mcf_peak_err_bw`), exceeding the `>= 15%` fairness requirement with zero host-load microbenchmarks (`11.32x` timeout margin).
  - Role B's `b-controls/controls_summary.json` confirms all 4 wrong controls score `0.0`: `nop` (`2/31`), `standalone-bypass` (`3/31`), `decoupled-naive` (`4/31`), and `strong-competent-baseline` (`13/31`, failing 10/16 regimes across 4 families `F2–F5` and 8/11 pooled SLAs across 5 competing axes).

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Directly inspected Role B's Harbor 0.28.0 output artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:

- **Oracle (`bme-147-ieeetbme-integrating-machine-learn-oracle` / `bme-147-ieeetbme-integrating-mac__y6a8ghi`)**:
  - `verifier/reward.txt`: `1.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: `31 / 31` PASS across all 8 families (`16/16` hidden regimes, `4/4` integrity/anti-bypass/CLI/memory, `11/11` pooled SLAs), `runtime_sec = 79.491 s`, `peak_rss_gib = 0.8239 GiB`.
- **Nop (`bme-147-ieeetbme-integrating-machine-learn-nop` / `bme-147-ieeetbme-integrating-mac__2DM6cki`)**:
  - `verifier/reward.txt`: `0.0`
  - `result.json` (job & trial): `exception_info: null`, `n_errors: 0`
  - `verifier/results.json`: `2 / 31` PASS (`29` FAIL), `runtime_sec = 4.892 s`, `peak_rss_gib = 0.6133 GiB`.

---

## Final Decision

All hard-reject gates, authenticity checks, anonymity sweeps, fairness spot-checks, and native Harbor 0.28.0 receipts pass with zero defects. Approved as **`ready_for_luna`** (`score = 96`).
