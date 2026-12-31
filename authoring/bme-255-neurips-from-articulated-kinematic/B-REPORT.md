# Role B Blind Independent Verification Report — `bme-255-neurips-from-articulated-kinematic`

## 1. Blind Pre-Check & Authenticity Audit

All agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/action_utils.py`, `environment/smoke.py`, `environment/LICENSE`) and `PUBLIC-HANDOFF.md` were audited **before** inspecting `solution/` or any private authoring artifacts:

- **SHA-256 Integrity**: All 7 public files match `PUBLIC-HANDOFF.md` hashes identically.
- **Day-1 Anonymity & Zero Provenance Leaks**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`.
- **Container & Runtime Compliance**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), and passes `smoke.py`.
- **Real-BME-Systems Authenticity**: Confirmed genuine surgical-robotics articulated kinematics sensor-fusion task feeding directly into the upstream Apache-2.0 action-field renderer (`_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `build_camera_intrinsic`, `fields`) in `/workspace/action_utils.py`.
- **Contract Clarity**: `CONTRACT.md` defines exact 9-DOF geometry (`landmarks`, `stereo`), inclusive physical bounds, additive encoder error structure, integer clock lag `L in [-3, 3]`, optical gross error mechanisms, `fields`-based scoring over 12 regimes × 48 clips (`T = 76`), and exact pooled/per-regime ceilings with zero ambiguity.

## 2. Independent Hidden Verifier Architecture (`tasks/bme-255-neurips-from-articulated-kinematic/tests/`)

Designed strictly from `CONTRACT.md` and `environment/action_utils.py` prior to inspecting `solution/`:

- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/tests/test.sh): Harbor 0.28.0 main-container entry point (`chmod +x`), enforces 2-thread env caps, cleans temporary files via `trap cleanup EXIT`, and guarantees `/logs/verifier/results.json` and `/logs/verifier/reward.txt` even on candidate crash/timeout.
- [ref_ops.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/tests/ref_ops.py): Immutable verifier-owned copy of `landmarks`, `stereo`, `fields`, physical admissibility validation, exact `CONTRACT.md` metric evaluator, and SHA-256 prefix verifier (`PREFIX_LEN = 9338`, `PREFIX_SHA256 = 46ff8d536948f7322373d5ba9e3c62fbda6c326e05d5daba87620dc161909f3e`).
- [suite_gen.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/tests/suite_gen.py): Deterministic `SeedSequence`-seeded generator (`MASTER_SEED = 2026123109`) producing edge/boundary probes, anti-bypass sensor-coupling probes, and **12 adversarial surgical-kinematics regimes × 48 clips (`T = 76`, 576 clips, 8,640 scored frames)**.
- [grader.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-255-neurips-from-articulated-kinematic/tests/grader.py): Executes the submission inside a single isolated persistent child interpreter (`cwd=/workspace`, `/tests` excluded from `sys.path`, ground truth `Q` never exposed to child process, binary IPC over dedicated pipe FD), enforcing 480 s submission timeout and 3.0 GiB peak RSS budget.

### Hidden Test Families (83 Mandatory Checks Total)

| Family | Checks | Scope & Adversarial Stress |
|---|---:|---|
| `contract_integrity` | 6 | Prefix SHA-256 integrity, silent import, short-`T`/out-of-bounds-encoder/boundary-outage/oob-pixel edge cases, optical & encoder-outage anti-bypass sensor coupling, post-suite permuted determinism/statelessness (`<= 1e-12`), runtime (`<= 480s`) & peak RSS (`<= 3 GiB`) |
| `R01_nominal_manipulation` | 6 | 48 clips × `T=76`: smooth nonstationary suturing, random lag `L in [-3, 3]`, baseline bias/drift/read noise, mild dropouts/outliers |
| `R02_rapid_transport` | 6 | High-velocity/high-acceleration transport with brief corrections and nonzero lag `L != 0` |
| `R03_fine_jaw_closure` | 6 | Rapid correlated & independent jaw articulation, near-closure & jaw-swap bursts |
| `R04_jaw_label_swaps` | 6 | Sustained 50–66 frame jaw-tip label exchanges (`3 <-> 4` in both views incl. visibility) + encoder jumps |
| `R05_single_cam_displacement` | 6 | 2–3 sustained single-camera marker displacements (6–22 px, 10–24 frames) |
| `R06_isolated_burst_outliers` | 6 | Heavy isolated false detections (9% rate, 10–55 px) + 8% random dropouts |
| `R07_complete_optical_outage` | 6 | 1–2 complete all-NaN optical outage windows (6–12 frames) |
| `R08_monocular_partial_views` | 6 | 1–2 monocular single-camera blind windows (10–22 frames) + 14% marker dropout |
| `R09_occluded_jaws_and_shaft` | 6 | Sustained jaw-tip (12–24 frames) and shaft-proximal (10–20 frames) occlusions |
| `R10_encoder_persistent_jumps` | 6 | 2–4 multi-coordinate shared-instant persistent encoder jumps (0.5–2.2 mm / 0.015–0.065 rad) |
| `R11_high_drift_and_large_lag` | 6 | Elevated drift/bias, large lag `|L| in {2, 3}`, higher optical `sigma`, narrower stereo baseline |
| `R12_combined_adversarial_stress` | 6 | Simultaneous rapid motion, nonzero lag, jumps, outage, monocular view, jaw occlusion, jaw swap, single-cam displacement, burst outliers |
| `pooled_sla` | 5 | Exact pooled ceilings across all 12 regimes (`part <= 0.0143`, `depth <= 0.108`, `joint <= 0.00426`, `velocity <= 0.00449`, `acceleration <= 0.00261`) |

## 3. Discrimination Control Matrix (7 Wrong/Ablation Controls + 2 Independent Full Solvers)

All private controls are stored under `authoring/bme-255-neurips-from-articulated-kinematic/b-controls/` (never inside `tasks/`):

| Candidate | Pass / Total | Reward | Verify Time | Peak RSS | Pooled Part / Depth / Joint / Vel / Acc | Verdict |
|---|---:|---:|---:|---:|---|---|
| `ctrl1_nop` (starter `NotImplementedError`) | 3 / 83 | `0.0` | 0.43 s | 0.075 GiB | N/A (raises `NotImplementedError`) | **FAIL (expected)** |
| `ctrl2_standalone_bypass` (smoothed encoder, ignores stereo) | 16 / 83 | `0.0` | 23.31 s | 0.075 GiB | 0.4709 / 1.470 / 0.0328 / 0.0124 / 0.0080 | **FAIL (expected)** — fails sensor coupling + 12/12 regimes + 5/5 pooled |
| `ctrl3_decoupled_naive` (lag + Huber constant bias + SavGol) | 27 / 83 | `0.0` | 25.99 s | 0.110 GiB | 0.1190 / 1.129 / 0.0432 / 0.0066 / 0.0069 | **FAIL (expected)** — fails 12/12 regimes + 5/5 pooled |
| `ctrl4_strong_competent` (lag + joint drift/read/jerk smoother + Huber optical; no jump/swap/redescending) | 34 / 83 | `0.0` | 65.19 s | 0.080 GiB | 0.0437 / 0.280 / 0.0309 / 0.0057 / 0.0071 | **FAIL (expected)** — passes `contract_integrity` 6/6, fails 12/12 regimes + 5/5 pooled |
| `ctrl5_no_jaw_swap` (full MAP solver minus jaw-swap disambiguation) | 80 / 83 | `0.0` | 88.45 s | 0.080 GiB | 0.0135 / 0.084 / **0.0050** / 0.0023 / 0.0021 | **FAIL (expected)** — fails `R04_jaw_label_swaps` part (-53.8%) & joint (-264.8%) + pooled joint (-16.3%) |
| `ctrl6_no_jump_model` (full MAP solver minus encoder jump model) | 28 / 83 | `0.0` | 68.63 s | 0.080 GiB | 0.0419 / 0.291 / 0.0084 / 0.0059 / 0.0073 | **FAIL (expected)** — fails 12/12 regimes + 5/5 pooled |
| `ctrl7_prefix_tamper` (1-byte edit above extension marker) | 0 / 83 | `0.0` | 0.00 s | 0.000 GiB | Rejected before execution | **FAIL (expected)** |
| `blind_map_ref` (Role B independent MAP reference) | **83 / 83** | **`1.0`** | 82.89 s | 0.080 GiB | 0.0120 / 0.0816 / 0.00355 / 0.00233 / 0.00211 | **PASS** (+15.8% to +48.0% pooled HR; +17.1% to +53.0% worst-regime HR) |

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

Executed via `harbor run -e docker -p tasks/bme-255-neurips-from-articulated-kinematic` against the frozen hidden verifier:

- **Harbor `oracle`**: `reward = 1.0`, `83 / 83` checks passed, `0` exceptions, `oracle_verify_sec = 53.51 s` (`worker_sec = 53.34 s`, total job 80 s), `peak_rss = 0.0762 GiB`. Timeout headroom: `600.0 s / 53.51 s = 11.2x` (`>= 4x` satisfied).
- **Harbor `nop`**: `reward = 0.0`, `3 / 83` checks passed (`80` failed), `0` exceptions, `verify_sec = 0.44 s` (total job 18 s).

### Harbor `oracle` Exact Metrics & Headroom Table

| Metric | Pooled Value | Pooled Ceiling | Pooled Headroom | Worst-Regime Value | Regime Ceiling | Worst-Regime Headroom | Worst Regime |
|---|---:|---:|---:|---:|---:|---:|---|
| Part | 0.01100 | 0.01430 | **+23.1%** | 0.01298 | 0.01785 | **+27.3%** | `R07_complete_optical_outage` |
| Depth (mm) | 0.08427 | 0.10800 | **+22.0%** | 0.09610 | 0.13300 | **+27.7%** | `R07_complete_optical_outage` |
| Joint (rad) | 0.00340 | 0.00426 | **+20.1%** | 0.00439 | 0.00537 | **+18.3%** | `R11_high_drift_and_large_lag` |
| Velocity | 0.00214 | 0.00449 | **+52.4%** | 0.00240 | 0.00595 | **+59.7%** | `R11_high_drift_and_large_lag` |
| Acceleration | 0.00104 | 0.00261 | **+60.1%** | 0.00113 | 0.00328 | **+65.6%** | `R11_high_drift_and_large_lag` |

## 5. Verdict

**`ready_for_c`** — The blind independent verifier cleanly passes both Role A's Harbor `oracle` (`1.0`, 18.3%–65.6% fair headroom across all metrics, 20.1%–23.1% sweet spot on binding geometry/joint axes) and Role B's independent blind MAP reference (`1.0`), while decisively rejecting Harbor `nop` (`0.0`) and all 7 wrong/ablation/tamper controls (`0.0`), including a strong competent linear-Gaussian Huber trajectory smoother (`34/83`) and single-mechanism ablations. Temporary manual Docker image `bmebench-b-bme-255-neurips-from-articulated-kinematic:verify` was removed with zero orphaned containers left behind.
