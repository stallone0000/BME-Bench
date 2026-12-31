# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 1) — `bme-272-icra-advancing-dense-endoscopic-re`

- **Task ID**: `bme-272-icra-advancing-dense-endoscopic-re` (`T03_MIC`, stack `imaging-gpu`, Round 1)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **97 / 100**
- **Real Defects**: **0**

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repo Verification (PASS)

- **Seed & full-text artifacts**:
  - [`seed_spec.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/seed_spec.json): `pub_year = 2025` (valid 2025–2026 ICRA paper).
  - [`paper.pdf`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/paper.pdf): valid PDF v1.5, 8 pages, 2,279,775 bytes (resolves cleanly to prefetched seed).
  - [`paper.txt`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/paper.txt): 40,531 bytes (`>= 14,000` chars).
  - [`PROVENANCE.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/PROVENANCE.md): maps concrete paper sections/equations (III-A Eq. 1–5, III-B Eq. 6–9, III-C Eq. 10, III-D Eq. 11–13, III-E Eq. 14, IV-A–D & Tables I–V) directly to upstream repo files (`utils/point_utils.py`, `utils/recon_helpers.py`, `utils/slam_helpers.py`, `utils/slam_external.py`, `scripts/main.py`, `utils/keyframe_selection.py`, `utils/eval_helpers.py`, `datasets/gradslam_datasets/c3vd.py`, `scripts/calc_metrics.py`) and clearly distinguishes upstream extracts from Round 1 benchmark extensions.
- **Official upstream repo & critical-path integration**:
  - [`upstream-repo/`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/upstream-repo): verified exact `git rev-parse HEAD == fcc08963016db97a98ccc41532c296e9f00e86d6`, matching `seed_spec.json`.
  - Substantive upstream code runs directly on the critical execution and scoring path: [`environment/geometry.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/geometry.py) (identical to [`tests/trusted_pipeline/geometry.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/trusted_pipeline/geometry.py)) executes CPU-adapted `setup_camera`, `depths_to_points`, `depth_to_normal`, `get_pointcloud`, `build_rotation`, and `transform_to_frame` via [`environment/renderer.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/renderer.py) (`lift`, `render`) and [`environment/engine.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/engine.py). Starter [`environment/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/tracking.py) (`get_loss`) and [`environment/mapping.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/mapping.py) (`initialize_params`) adapt the upstream projective residual and surfel-map initializer, and the oracle calls both.
  - Standalone-bypass control (`c2_bypass`) fails with `reward = 0.0` (`17/30` checks).

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit (PASS)

- Automated regex scan across [`tasks/bme-272-icra-advancing-dense-endoscopic-re/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re) confirmed:
  - **Zero** paper title, author names, venue (`ICRA`), DOI, arXiv/bioRxiv ID (`2501.19319`), GitHub/GitLab URL (`lastbasket/endo-2dtam`), or `C3VD` dataset references in any agent-visible file (`instruction.md`, `task.toml`, `environment/**`).
  - **Zero** local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostnames (`spark-7873`), internal groups (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`) anywhere in `tasks/bme-272-icra-advancing-dense-endoscopic-re/`.
  - [`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/task.toml) has `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T03_MIC"`, `gpus = 0`, and no `[verifier.environment]` block.
  - All 10 public file SHA-256 digests match [`PUBLIC-HANDOFF.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/PUBLIC-HANDOFF.md) and [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py) byte-for-byte.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene (PASS)

- **Authentic BME computation**: Solves coupled 6-DoF mid-scan endoscopic tracking, quadratic rolling-shutter readout with reversal ($q_i(s) = s a_i + s^2 b_i$), degree-2 inverse-depth stereo calibration drift, abruptly switching per-channel white balance + spatially quadratic log-illumination + scalar black level, moving wet-tissue specular glints, clustered stereo outliers, and dense canonical surface reconstruction scored via withheld novel-view oriented-disc rendering (`renderer.render`). Genuinely grounded in surgical endoscopic 3D reconstruction physics and upstream surfel/2DGS geometry operators—not a stdin/stdout JSONL puzzle or generic `model.fit()` wrapper.
- **Dockerfile & runtime hygiene**:
  - [`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/Dockerfile) uses authorized `FROM bmebench-base-imaging-gpu:arm64`, keeps default `root` user, pins 2 CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `NVIDIA_VISIBLE_DEVICES=void`), and runs 100% offline.
  - Combined peak memory on Harbor oracle: `558.8 MiB` (worker) + `583.3 MiB` (grader) = `1142.1 MiB <= 3072 MiB` (3 GiB budget).
  - Determinism & isolation: reversed-order 4-burst replay in a second unprivileged `nobody` worker achieved `0.00e+00` max diff (`<= 1e-6`).
  - Anti-tamper isolation: [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/test.sh) enforces `chmod 700 /tests` and `trap cleanup EXIT`; [`tests/worker_harness.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/worker_harness.py) verifies SHA-256 input immutability and runtime anti-monkey-patching on `engine`, `renderer`, and all 6 `geometry` operators over binary pipe FDs.

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check (PASS)

- **No recipe leakage**: [`environment/CONTRACT.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/CONTRACT.md) clearly defines the acquisition physics, coordinate frames, interface, virtual inspection operator, and scoring limits without leaking the closed-form solver recipe (no Gauss-Newton parameterization, coarse-to-fine schedule, IRLS weighting, or surface smoothing weights).
- **Direct spot-check of 3 tricky hidden assertions against `CONTRACT.md`**:
  1. *Rolling-shutter readout kinematics & speed bound*: `CONTRACT.md` defines $s = 2y/(H-1) - 1$, $q_i(s) = s a_i + s^2 b_i$, physical center $-R_i^\top(t_i + q_i(s))$, $|a| \le 1.0$, $|b| \le 0.53$, submission $|q\text{-coeff}| \le 2$, $\|a_i + 2 s b_i\|_2 \le 4$ at $s = \pm 1$, and readout error as the mean of $\|q_i(s) - q_i^*(s)\|_2$ across all $H$ integer rows in frames `1..6`. Verified exact 1:1 match in [`tests/synth_endoscope.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/synth_endoscope.py#L242-L245) (`_intersect_rays`), [`tests/synth_endoscope.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/synth_endoscope.py#L697-L698), and [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py#L295-L301) / [`score_burst`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py#L351-L354).
  2. *Virtual inspection operator & image metrics*: `CONTRACT.md` specifies crop `[6:H-6, 6:W-6]`, `mass >= 0.1`, float32 lifting (`renderer.lift`), float64 intersection/aggregation (`renderer.render`), depth RMSE, normal MAE in degrees with `clip(..., -1, 1)`, and 3-channel color RMSE. Verified exact 1:1 match in [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py#L337-L350) and [`environment/renderer.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/renderer.py#L18-L54).
  3. *Pooled/per-regime SLAs, early-stop bound & physical bounds*: All 12 unrounded ceilings in `POOLED_LIMITS` and `REGIME_LIMITS` ([`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py#L44-L60)) match `CONTRACT.md` verbatim. Conservative early stop only fires after `>= 4` completed regimes when `sum(completed) / 6 > pooled_limit`. All synthetic intrinsics (`fx in [50,60]`, `fy/fx in [0.98,1.02]`, `cx/cy` within `±1.5 px`), depth bounds (`(19.5, 63.5)` inside `(18, 65)`), translation bounds (`<= 8.2` / prior `<= 9.5` inside `[-10, 10]`), and query pose bounds (`±0.88 mm`, `< 2.55 deg`) strictly obey `CONTRACT.md`.
- **Oracle solution audit**: [`solution/solve.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/solve.sh), [`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py), and [`solution/mapping.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/mapping.py) are clean, general, offline, deterministic, and never touch `/tests/` or hardcode seeds.
- **Wrong-control & Round-0 winner discrimination** (verified directly in [`authoring/.../b-controls-r1/results/`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/b-controls-r1/results)):
  - `c1_nop`: `reward = 0.0` (`6/20`, `8.54 s`)
  - `c2_bypass`: `reward = 0.0` (`17/30`, `20.51 s`, `0/1` regimes)
  - `c3_naive` (depth-only ICP + median fusion): `reward = 0.0` (`17/31`, `35.57 s`, `0/4` regimes)
  - `c4_r0_winner` (archived Round-0 `gpt-6.2-sol medium` winner from [`HARBOR-SOL62M-R0.json`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/HARBOR-SOL62M-R0.json)): `reward = 0.0` (`17/31`, `327.05 s`, `0/4` regimes)
  - `c5_strong_linear_rs` (strong coupled RGB-D + quad disp + spatial illum + linear RS $b_i = 0$): `reward = 0.0` (`17/31`, `62.67 s`, `0/4` regimes)
  - `c6_strong_no_spatial_illum` (strong coupled RGB-D + quad disp + quad RS + uniform lamp): `reward = 0.0` (`17/31`, `65.51 s`, `0/4` regimes)

---

## 5. Verified Native Harbor 0.28.0 Receipts (PASS)

Both native Harbor 0.28.0 runs were inspected directly and confirmed strictly newer (`2026-12-31 18:06:17 +0800`) than all task files (latest edit `18:03:47 +0800`):

- **Harbor `oracle`** ([`result.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-oracle/bme-272-icra-advancing-dense-end__FeqfNui/result.json), [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-oracle/bme-272-icra-advancing-dense-end__FeqfNui/verifier/results.json)):
  - `verifier/reward.txt == 1.0`, `exception_info: null`, `reward_valid: true`.
  - Full hidden suite passed **`30/30`** (`F01` 11/11, `F02` 3/3, `F03` 1/1, `F04` 3/3, `F05` 6/6, `F06` 6/6).
  - `elapsed_sec = 101.401 s` (`5.33×` margin vs `540 s` inner deadline; `5.92×` vs `600 s` verifier timeout).
  - Fair headroom (`>= 15%` everywhere): pooled `+17.96%` to `+23.01%`, worst-regime `+16.24%` to `+20.93%` on blind unseen seed `2026123201`.
- **Harbor `nop`** ([`result.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-nop/bme-272-icra-advancing-dense-end__o4QiN38/result.json), [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-nop/bme-272-icra-advancing-dense-end__o4QiN38/verifier/results.json)):
  - `verifier/reward.txt == 0.0`, `exception_info: null`, `reward_valid: true`.
  - Properly rejects untouched starters (`6/20` passed, `elapsed_sec = 6.076 s`).

---

## 6. Final Decision

All hard-reject gates pass with zero real defects and strong multi-regime discrimination. Approved as **`ready_for_luna`** (score **97/100**).
