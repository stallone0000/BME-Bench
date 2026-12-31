# Role B Blind Independent Grader Report — `bme-255-neurips-from-articulated-kinematic` (Round 1)

## 1. Pre-Check: Blind Independence, Day-1 Anonymity & BME Systems Authenticity

- **Blind workflow**: The complete hidden verifier (`tests/test.sh`, `tests/verifier.py`, `tests/suite_gen.py`, `tests/ref_ops.py`) was designed and implemented strictly from the agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/action_utils.py`, `environment/smoke.py`, `environment/Dockerfile`, `environment/LICENSE`) and `PUBLIC-HANDOFF.md` prior to inspecting `solution/`.
- **Day-1 anonymity & zero provenance leaks**: Regex and manual inspection across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` confirmed zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & runtime hygiene**: `environment/Dockerfile` builds from authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user (required by Harbor Codex), and sets `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`.
- **Real-BME-systems authenticity**: The task embeds and scores through the real upstream articulated surgical-kinematics projection, velocity/acceleration differential, and rasterization pipeline (`landmarks`, `stereo`, `compute_skeleton_3d`, `project_3d_to_2d`, `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `build_camera_intrinsic`, `fields`) in `/workspace/action_utils.py`. `CONTRACT.md` is unambiguous, physically self-consistent, and free of hidden traps.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-255-neurips-from-articulated-kinematic/tests/`)

- **Main-container Harbor 0.28.0 layout**:
  - `tests/test.sh` (executable): prepares `/logs/verifier`, creates a `trap`-cleaned temp directory, sets `/tests` permissions to `0700`/`0600` (`root:root`), ensures `/workspace` is readable (`a+rX`), enforces 2-thread BLAS/OMP/Torch caps, invokes `verifier.py`, and guarantees fallback `reward.txt`/`results.json` on any unexpected exit.
  - `tests/ref_ops.py`: stores the immutable prefix byte length (`9339` bytes) and SHA-256 (`cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739`) up to `# === TRACKING EXTENSION ===\n`, verifies `/workspace/action_utils.py` byte-for-byte, validates all nine inclusive physical bounds, and runs authoritative reference scoring through immutable copies of `fields`, `_compute_keypoint_velocities_and_accels`, and `render_skeleton_maps` (promoting float32 raster planes to float64 before differences).
  - `tests/verifier.py`: spawns a persistent unprivileged worker (`nobody`, uid/gid `65534`) communicating over dedicated binary pipes (`os.pipe`), verifying silent import (0 bytes stdout/stderr at both Python and OS fd 1/2 levels), enforcing the 480 s wall budget and 3 GiB peak RSS limit (verified via both `ru_maxrss` and `/proc/<pid>/status` `VmHWM`), and writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`. No Landlock/seccomp filters are applied.
  - `tests/suite_gen.py`: fresh deterministic hidden workload generator (`MASTER_SEED = 0xB255_1F4A_9E3C_7D21`) executing **661 `reconstruct()` calls** grouped into **12 verification families / 58 mandatory checks**:
    1. `prefix_and_import` (4 checks): byte-exact immutable prefix, clean import, silent import, callable `reconstruct`.
    2. `boundary_clips` (3 unscored clips): `T=10` short motion, `T=26` out-of-range encoder violating every physical bound, `T=26` missing optics at both ends (`t=0..3, 22..25`) with out-of-image detections.
    3. `sensor_probes` (2 paired checks, `T=40` each, identical noise realization, zero lag):
       - Optical response: `+3.5 mm` true optical X shift with unchanged encoder must shift mean returned X by `>= 1.5 mm`.
       - Encoder response: `±4.5 exp(-0.5 ((j-3-20)/3)^2)` mm encoder X perturbation during complete optical outage `t=12..27` must separate mean returned X over `t=16..23` by `>= 2.0 mm`.
    4. Six adversarial scored operating regimes (`108` clips each, `T=76`, `648` scored clips total; `f ∈ [530, 625]`, `baseline ∈ [5.4, 7.0]`, `sigma ∈ [0.65, 0.95]`; smooth nonstationary chirp + AM/FM + Gaussian-process + localized corrections + correlated & independent jaw closure; all regimes combine multiple simultaneous defects):
       - `regime_0_rapid_transport`: high-velocity/acceleration transport and brisk reorientation + encoder lags/coupling/jumps + queue bursts + swaps + outliers + complete outage.
       - `regime_1_fine_closure`: active tight correlated/asymmetric jaw closures + frequent independent per-camera 3↔4 swaps (including visibility) + jaw occlusion + coupling/jumps/queue bursts.
       - `regime_2_view_delays`: 4 disjoint unmarked single-camera queue delay bursts (including captures at `t - d < 0` and stealthy 1-frame delays alongside 2–3 frame delays) + lags/coupling/jumps/swaps/outliers/outage.
       - `regime_3_transmission_coupling`: elevated signed 3×3 distal cross-coupling `M` (`|M_ab| <= 0.205 < 0.21`), separated wrist/distal lags (`|Lw - Ld| >= 2`), 2–3 shared-row persistent cross-bus jumps (`0.45–1.65 mm` / `0.022–0.088 rad`), jaw occlusion, swaps, queue bursts.
       - `regime_4_partial_visibility`: 8–10 frame complete outages, 14–22 frame extended jaw occlusions, 10–18 frame monocular windows, elevated scattered dropouts, sustained single-track displacement, overlapping shared-row jumps.
       - `regime_5_combined_disturbances`: simultaneous overlap of vigorous motion, tight closure, 3 queue bursts (incl. `t < 0`), strong `M`, distinct `Lw/Ld`, 2–3 shared-row jumps, monocular window, 8–10 frame outage, extended jaw occlusion, sustained track drift, isolated gross outliers, and 3↔4 swaps.
    5. `pooled_suite` (5 checks): arithmetic average across the 6 regime means vs pooled ceilings (no rounding/tolerance, `<=` exact).
    6. `determinism_repeat` (6 checks): clip `17` from each regime replayed in reverse regime order (`5 -> 0`) in the same worker interpreter (`max_abs_diff <= 1e-12`).
    7. `resource_and_budget` (2 checks): wall time `<= 480.0 s`, peak RSS `<= 3 GiB`.

---

## 3. Adversarial Wrong-Control Discrimination Matrix

All 9 wrong controls were stored privately under `authoring/bme-255-neurips-from-articulated-kinematic/b-controls/r1/` and evaluated inside Docker (`--rm --cpus=2`, 2-thread env caps) against the frozen hidden verifier. Every wrong control scored **`0.0`**, including two strong competent baselines, two single-mechanism ablations, and the archived Round-0 winning `gpt-6.2-sol medium` strategy:

| Control | Description | Reward | Checks Passed | Failed Families | Pooled Part (`<=0.0151`) | Pooled Depth mm (`<=0.1065`) | Pooled Joint rad (`<=0.00536`) | Pooled Vel (`<=0.00256`) | Pooled Acc (`<=0.00115`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl1_nop` | Untouched starter (`NotImplementedError`) | **0.0** | 6 / 53 | 10 | — | — | — | — | — |
| `ctrl2a_prefix_tamper` | Modifies `_ACCEL_CLIP` above marker line | **0.0** | 2 / 3 | 1 (`prefix_and_import`) | — | — | — | — | — |
| `ctrl2b_encoder_bypass` | Ignores `pixels`, returns clipped `enc[3:3+T]` | **0.0** | 21 / 58 | 9 (incl. `sensor_probes`) | 0.46041 | 1.44115 | 0.05688 | 0.03237 | 0.02612 |
| `ctrl3_decoupled_naive` | Per-frame stereo + naive blend with raw `enc` | **0.0** | 23 / 58 | 7 (all 6 regimes + pooled) | 0.30446 | 1.76355 | 0.05673 | 0.07998 | 0.12850 |
| `ctrl4a_independent_strong_map` | Independent strong classical MAP smoother (Huber GN, separate `Lw/Ld`, Huber `M`, 3↔4 swaps, per-channel MAD de-jump, sparse MAP; no queue-delay model or shared-row jump coupling) | **0.0** | 23 / 58 | 7 (all 6 regimes + pooled) | 0.05653 | 0.41687 | 0.02472 | 0.00886 | 0.00344 |
| `ctrl4b_strong_banded_no_delay_M` | Strong banded 4th-order smoother with shared-row jumps, separate `Lw/Ld`, and 3↔4 swaps, omitting explicit queue-delay recovery & joint Schur-complement `M` | **0.0** | 44 / 58 | 6 (5 regimes + pooled) | **0.01878** | **0.12474** | **0.00788** | 0.00253 | 0.00099 |
| `ctrl5_ablation_no_queue_delay` | Single-mechanism ablation: full oracle minus ONLY camera queue-delay burst recovery `d(t,c)` | **0.0** | 51 / 58 | 4 (`fine_closure`, `view_delays`, `combined`, `pooled`) | **0.01635** | **0.12256** | 0.00491 | 0.00231 | 0.00095 |
| `ctrl6_ablation_no_coupling_M` | Single-mechanism ablation: full oracle minus ONLY 3×3 distal coupling matrix `M` | **0.0** | 45 / 58 | 7 (all 6 regimes + pooled) | **0.01786** | **0.10952** | **0.01082** | 0.00236 | 0.00090 |
| `ctrl7_r0_winner` | Archived Round-0 winning `gpt-6.2-sol medium` solver | **0.0** | 27 / 58 | 7 (all 6 regimes + pooled) | **0.05531** | **0.23459** | **0.03210** | **0.00573** | **0.00124** |

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Audit

Executed natively via `harbor run -e docker`:
- **`oracle`**: `reward.txt = 1.0`, `58/58` checks passed, `0` Harbor exceptions, verifier elapsed **`42.239 s`** (`verifier.timeout_sec = 600.0 s` = **14.2×** oracle verify time; total Harbor job `58 s`), peak worker RSS **`78.9 MiB`** (`2.6%` of 3 GiB limit).
- **`nop`**: `reward.txt = 0.0`, `6/53` checks passed, `0` Harbor exceptions, verifier elapsed **`0.459 s`** (total Harbor job `16 s`).

### Oracle Accuracy & Headroom Table (Native Harbor `oracle`)

| Scope | Part (Ceiling) | Depth mm (Ceiling) | Joint rad (Ceiling) | Velocity (Ceiling) | Acceleration (Ceiling) |
|---|---:|---:|---:|---:|---:|
| **Pooled** | **0.01085** / 0.0151 (**+28.1%**) | **0.07245** / 0.1065 (**+32.0%**) | **0.00400** / 0.00536 (**+25.3%**) | **0.00193** / 0.00256 (**+24.6%**) | **0.00086** / 0.00115 (**+25.0%**) |
| `rapid_transport` | 0.01037 / 0.01795 (+42.2%) | 0.06651 / 0.118 (+43.6%) | 0.00353 / 0.00622 (+43.2%) | 0.00209 / 0.00304 (+31.4%) | 0.00109 / 0.00139 (**+21.2%**) |
| `fine_closure` | 0.00931 / 0.01795 (+48.1%) | 0.07483 / 0.118 (+36.6%) | 0.00383 / 0.00622 (+38.4%) | 0.00176 / 0.00304 (+42.3%) | 0.00068 / 0.00139 (+50.9%) |
| `view_delays` | 0.01150 / 0.01795 (+35.9%) | 0.07916 / 0.118 (+32.9%) | 0.00371 / 0.00622 (+40.4%) | 0.00201 / 0.00304 (+33.9%) | 0.00090 / 0.00139 (+35.5%) |
| `transmission_coupling` | 0.00909 / 0.01795 (+49.4%) | 0.06868 / 0.118 (+41.8%) | 0.00413 / 0.00622 (+33.6%) | 0.00184 / 0.00304 (+39.6%) | 0.00081 / 0.00139 (+41.9%) |
| `partial_visibility` | 0.01169 / 0.01795 (+34.9%) | 0.07152 / 0.118 (+39.4%) | 0.00433 / 0.00622 (+30.4%) | 0.00185 / 0.00304 (+39.1%) | 0.00078 / 0.00139 (+44.0%) |
| `combined_disturbances` | 0.01316 / 0.01795 (+26.7%) | 0.07399 / 0.118 (+37.3%) | 0.00448 / 0.00622 (+28.0%) | 0.00204 / 0.00304 (+32.8%) | 0.00091 / 0.00139 (+34.3%) |

- Minimum oracle headroom across all 35 continuous checks (5 pooled + 30 per-regime) is **+21.2%** (`rapid_transport.acceleration`), with binding pooled axes cleanly at **+24.6%–+32.0%**.
- Temporary verification Docker image `bmebench-b-bme-255-neurips-from-articulated-kinematic:verify` was removed and zero orphaned containers remain.

## 5. Verdict

**`ready_for_c`** — Independent blind hidden verifier passes native Harbor `oracle=1.0` (`42.24s`, `>=21.2%` headroom across all 35 continuous checks), fails `nop=0.0`, and cleanly rejects all 9 wrong controls including two strong competent baselines, two single-mechanism ablations, and the archived Round-0 winning strategy.
