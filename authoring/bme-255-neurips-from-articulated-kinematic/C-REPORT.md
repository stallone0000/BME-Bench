# Role C Independent Engineering, Real-Systems & Anonymity Audit — `bme-255-neurips-from-articulated-kinematic` (Round 1)

## Verdict: **APPROVE (`ready_for_luna`) — Score: 96 / 100**

Zero real defects found across paper/repository grounding, Day-1 anonymity, real-BME-systems authenticity, anti-shortcut rigor, contract-to-verifier fairness, and native Harbor 0.28.0 receipts.

---

## 1. Strict 2025–2026 Full-Text Paper & Official Repository Verification

- **Paper metadata (`seed_spec.json` & `PROVENANCE.md`)**:
  - Title: *From Articulated Kinematics to Routed Visual Control for Action-Conditioned Surgical Video Generation*
  - Venue / Year: NeurIPS **2026** (`pub_year = 2026`, arXiv:2605.08712v3).
  - Full-text `paper.txt`: exists at `authoring/bme-255-neurips-from-articulated-kinematic/paper.txt` (symlink to prefetched asset), **149,219 chars / 150,648 bytes** (`>= 14,000` threshold) containing full paper text.
  - Full `paper.pdf`: exists and verified via `pdfinfo` as a valid, unencrypted **41-page** PDF matching the paper title and authors.
- **Official upstream repository (`upstream-repo/`)**:
  - Exists at `authoring/bme-255-neurips-from-articulated-kinematic/upstream-repo` (symlink to prefetched repo), remote `https://github.com/arlo0o/kvlr`.
  - Verified exact local Git `HEAD` = `3e6730dde8ef0e5a02736f47628e75f7cf5bef17` matching `seed_spec.json` and `PROVENANCE.md`.
- **Concrete Paper → Repo → Task mapping**:
  - `PROVENANCE.md` maps §3.2 Eq. 1 / Appendix C.3 Eqs. 25–29 directly to `KVLR/utils/action_utils.py` lines 338–577 (`_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `build_camera_intrinsic`), plus §4/D.2–D.6 and §5/C.1 Eqs. 22–24.
  - Direct source inspection confirmed `tasks/.../environment/action_utils.py` genuinely integrates and adapts `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, and `build_camera_intrinsic` on the critical scoring path (`fields()`), protected by an immutable 9,339-byte prefix (`SHA-256 = cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739`) up to `# === TRACKING EXTENSION ===\n`.
  - Role B verified `ctrl2a_prefix_tamper = 0.0` and `ctrl2b_encoder_bypass = 0.0`.

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

Exhaustive regex and manual audit across all 13 files in `tasks/bme-255-neurips-from-articulated-kinematic/` (`instruction.md`, `task.toml`, `environment/**`, `solution/**`, `tests/**`):
- **Paper/author/venue/URL leaks**: **0 hits** (checked paper title phrases, all 13 authors, `NeurIPS`, `arXiv`, `2605.08712`, `kvlr`, `arlo0o`, `github.com`, `gitlab.com`, `doi`, `huggingface`).
- **Local/host/mirror leaks**: **0 hits** (checked `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`, `modelscope`).
- **`environment/LICENSE`**: confirmed clean unmodified Apache-2.0 boilerplate (`[yyyy] [name of copyright owner]`).
- **`task.toml`**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T09_BRB"`, no `[verifier.environment]` section, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`.

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic surgical robotics / kinematics pipeline**: Recovers a 9-DOF articulated needle-driver trajectory `(X, Y, Z, rotvec_3, a, l, r)` from noisy stereo camera tracks and dual-bus instrument telemetry under asynchronous single-camera queue bursts, independent per-camera jaw tip `3↔4` swaps (including visibility), separate wrist/distal integer lags `Lw, Ld ∈ [-3, 3]`, signed 3×3 distal cable cross-coupling `M`, shared-row discontinuities, occlusions, and gross outliers, then evaluates through the real upstream 30 Hz perspective-differential velocity, 3D acceleration, and multi-plane OpenCV skeleton rasterization operators (`fields()`).
- **Container & runtime hygiene**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, pins `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, runs 100% offline on CPU (`gpus = 0`, no GPU compose needed).
  - Oracle peak RSS is `80,776 KiB` (`78.9 MiB`, 2.6% of the 3 GiB cap); verifier elapsed time is `42.239 s` (`8.8%` of 480 s wall budget, `7.0%` of 600 s Harbor timeout).
  - Determinism verified across all 6 reverse-order regime repeats (`max_abs_diff = 0.0 <= 1e-12`).

---

## 4. Anti-Shortcut, Fairness & Ground-Truth Spot-Check

- **Anti-shortcut**: Non-convex joint stereo/kinematic/timing/association/calibration inverse problem; not self-fuzzable and not a trivial convex KKT check. `CONTRACT.md` defines geometry, sensor physics, bounds, probe protocols, metrics, and ceilings cleanly without leaking any closed-form solver recipe.
- **Solution integrity**: `solution/solve.sh` strictly preserves everything up to `# === TRACKING EXTENSION ===` and appends `solution/tracker.py` (160 lines of clean NumPy/SciPy iterative robust banded Gauss-Newton + Schur-complement distal calibration). Zero `/tests` inspection, zero I/O, zero cheating.
- **Direct ground-truth spot-checks (`CONTRACT.md` vs `tests/ref_ops.py`, `tests/suite_gen.py`, `tests/verifier.py`)**:
  1. **Operator equivalence**: AST comparison confirmed all 8 operators (`landmarks`, `stereo`, `compute_skeleton_3d`, `project_3d_to_2d`, `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `build_camera_intrinsic`, `fields`) in `tests/ref_ops.py` are semantically identical to `environment/action_utils.py`, and the immutable prefix byte length (`9339`) and SHA-256 match exactly.
  2. **Encoder timing & distal coupling (`suite_gen.py` lines 167–236)**: `w_idx = j - 3 - Lw + 6`, `d_idx = j - 3 - Ld + 6` align row `j` to `j - 3 - Lw` / `j - 3 - Ld` with `Q = q_full[6:6+T]`; distal bus computes `u_j + (u_j - u_0) @ M.T` with `|M_ab| <= 0.205 < 0.21`; shared-row persistent jumps apply simultaneously to both wrist and distal buses (`0.45–1.65 mm`, `0.022–0.088 rad`), matching `CONTRACT.md` verbatim.
  3. **Optical defects & paired sensor probes (`suite_gen.py` lines 239–388, 491–539; `verifier.py` lines 432–477)**: Mutually exclusive camera queue bursts `d(t,c) ∈ {1,2,3}` (including `t - d < 0`), visibility dropouts applied prior to independent per-camera `3↔4` swaps, optical `+3.5 mm` shift requiring `>= 1.5 mm` mean shift, and encoder `±4.5 exp(-0.5((j-3-20)/3)^2)` perturbation during `t=12..27` outage requiring `>= 2.0 mm` mean separation over `t=16..23` (`16:24`) all match `CONTRACT.md` verbatim.
  4. **Scoring & ceilings (`ref_ops.py` lines 23–25, 315–362)**: Semantic Part Dice (`1 - 2|S∩A|/(|S|+|A|)`), Depth (`1000 * mean(|Δd|)` over `F`), Joint (`mean(|Δr|)` over `J = wrist ∪ jaws`), Velocity (Euclidean 3-norm over `F`), Acceleration (abs diff over `F`) with float32→float64 promotion and exact pooled (`[0.0151, 0.1065, 0.00536, 0.00256, 0.00115]`) and per-regime (`[0.01795, 0.118, 0.00622, 0.00304, 0.00139]`) ceilings match `CONTRACT.md` verbatim.
- **Wrong-control discrimination (cross-verified directly against `b-controls/r1/results/*.json`)**:
  - `ctrl1_nop = 0.0` (6/53), `ctrl2a_prefix_tamper = 0.0` (2/3), `ctrl2b_encoder_bypass = 0.0` (21/58), `ctrl3_decoupled_naive = 0.0` (23/58).
  - Competent baselines & single-mechanism ablations all fail `0.0` across `>= 4` families: `ctrl4a_independent_strong_map = 0.0` (23/58, 7 failed families), `ctrl4b_strong_banded_no_delay_M = 0.0` (44/58, 6 failed families), `ctrl5_ablation_no_queue_delay = 0.0` (51/58, 4 failed families), `ctrl6_ablation_no_coupling_M = 0.0` (45/58, 7 failed families).
  - **Round-0 winning strategy (`ctrl7_r0_winner`)**: confirmed **`0.0`** (27/58, failing all 6 regimes + pooled; pooled Part `0.05531`, Depth `0.23459 mm`, Joint `0.03210 rad`, Velocity `0.00573`, Accel `0.00124`).

---

## 5. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run)

Inspected actual Harbor artifacts under `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **`bme-255-neurips-from-articulated-kinematic-oracle`** (`bme-255-neurips-from-articulated__gTTVTzr`):
  - Freshness: `result.json` mtime newer than every file in `tasks/bme-255-neurips-from-articulated-kinematic/`; `task_checksum = 948aa33ef53285055376fe07063b454b414e05e46d30a6adf74416a30906dbbf`.
  - `verifier/reward.txt` = **`1.0`**, `exception_info` = `null`, `reward_valid` = `true`.
  - `verifier/results.json`: **`58/58`** checks passed across all 12 families (648 scored clips + 3 boundary + 4 probe calls + 6 repeat calls = 661 calls), `elapsed_sec = 42.239`, `peak_rss_kib = 80776` (`78.9 MiB`).
  - **Oracle headroom**: min `+21.23%` (`rapid_transport.acceleration`), pooled `+24.59%` to `+31.98%` (exceeds `>= 15%` fairness bar on all 35 continuous checks).
- **`bme-255-neurips-from-articulated-kinematic-nop`** (`bme-255-neurips-from-articulated__qfnymjX`):
  - Freshness: `result.json` mtime newer than all task files; matching `task_checksum = 948aa33ef53285055376fe07063b454b414e05e46d30a6adf74416a30906dbbf`.
  - `verifier/reward.txt` = **`0.0`**, `exception_info` = `null`, `reward_valid` = `true`.
  - `verifier/results.json`: `6/53` checks passed, `elapsed_sec = 0.459`, clean fast-fail on `NotImplementedError`.

---

## 6. Score Breakdown (96 / 100)

| Dimension | Score | Notes |
|---|---:|---|
| 2025–2026 Paper + Official Repo Grounding | 25 / 25 | Verified NeurIPS 2026 full-text PDF/txt + exact Git SHA + critical-path `action_utils.py` integration |
| Day-1 Anonymity & Hygiene | 15 / 15 | Zero leaks across all 13 task files; clean `LICENSE` and `task.toml` |
| Real-BME-Systems Authenticity | 20 / 20 | Authentic articulated surgical kinematics & rasterized control-field physics on authorized ARM64 base |
| Fairness, Anti-Shortcut & Discrimination | 19 / 20 | 100% contract-verifier parity, `>= 21.2%` headroom, all 9 controls incl. R0 winner & ablations fail `0.0` |
| Native Harbor 0.28.0 Receipts & Runtime | 17 / 20 | Fresh `oracle=1.0` (42.2s, 78.9 MiB) & `nop=0.0` receipts, `exception_info=null`; slight deduction only for minor `needs_gpu=true` in upstream triage seed vs clean CPU execution (appropriately documented) |
| **Total** | **96 / 100** | **APPROVED → `ready_for_luna`** |
