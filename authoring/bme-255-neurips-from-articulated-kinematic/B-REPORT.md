# Role B Independent Verifier & Discrimination Report — `bme-255-neurips-from-articulated-kinematic`

## 1. Blind Pre-Check & Authenticity Audit
- **Strict Blind Independence**: Designed, implemented, and froze `tasks/bme-255-neurips-from-articulated-kinematic/tests/` (`test.sh`, `ref_ops.py`, `workload.py`, `run_verifier.py`) strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/CONTRACT.md`, `environment/Dockerfile`, `environment/action_utils.py`, `environment/smoke.py`, `environment/LICENSE`) and `PUBLIC-HANDOFF.md` without inspecting `solution/`.
- **SHA-256 & Day-1 Anonymity Audit**: All 7 public file hashes matched `PUBLIC-HANDOFF.md` byte-for-byte. Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, internal path, or mirror leaks found.
- **Container & Base Image Check**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` and retains default root user for Harbor Codex compatibility.
- **Real-BME-Systems Authenticity**: Confirmed authentic surgical robotics articulated needle-driver tracking & replay problem built directly on the upstream Apache-2.0 surgical skeleton projection/velocity/acceleration/rendering pipeline (`landmarks`, `stereo`, `_compute_keypoint_velocities_and_accels`, `render_skeleton_maps`, `fields`). No contract ambiguities or undocumented tie-breaks detected.

## 2. Independent Hidden Verifier Architecture (`tests/`)
- `tests/test.sh`: Creates `/logs/verifier`, installs `trap cleanup EXIT`, sets `/tests` to mode `0700` (unreadable by the unprivileged `nobody` worker), sets deterministic 2-thread BLAS/OMP/Torch caps, executes `run_verifier.py`, and guarantees valid `results.json` and `reward.txt` (`1.0` iff 100% of all 46 mandatory checks pass, else `0.0`).
- `tests/ref_ops.py`: Verifies byte-for-byte prefix integrity of `/workspace/action_utils.py` up to `# === TRACKING EXTENSION ===\n` (`9339` bytes, SHA-256 `cbd61db15c9281db70f099b0f80adcf9fae436e90b0a91b67ec57b154ffe2739`), computes expected operator bytecode+defaults fingerprints, validates inclusive physical bounds on all frames `0..T-1`, and runs clean reference `fields(Q,f)`, `fields(X,f)`, `fields(X,f,Q)` scoring in float64 per `CONTRACT.md`.
- `tests/run_verifier.py`: Runs the candidate's `reconstruct` in an isolated unprivileged `nobody` worker subprocess over dedicated binary pipe FDs (`r_fd`/`w_fd`), capturing `stdout`/`stderr` on import (strictly 0 bytes), checking all 8 supplied operators and 6 module constants against shadowing/monkey-patching, enforcing the 480 s wall budget, peak RSS `<= 3 GiB`, and zero child processes.
- `tests/workload.py`: Deterministic hidden suite generator (`SeedSequence(2026123101/02/03)`) synthesizing nonstationary C2 trajectories (jittered cubic splines + chirped sinusoids + Gaussian-filtered variation + localized `tanh`/Gaussian corrective impulses + SO(3) body-rate integration + asymmetric/correlated jaw pinches) with all contracted optical and encoder disturbances:
  - Separate integer lags `Lw, Ld in [-3, 3]`, wrist-local lever arm `||h|| in [5, 10]` mm zeroed at `w(0)`, distal coupling `M` (`|M_ij| <= 0.21`) and distal-clock wrist-bend cable coupling `B` (`|B_ij| <= 0.19`), additive offsets (`~1 mm`, `~0.03 rad`), cumulative random drift (`~0.02 mm/step`, `~0.001 rad/step`), smaller independent read noise, and persistent multi-channel shared row-boundary jumps (`0.4–1.7 mm`, `0.02–0.09 rad`).
  - Unmarked camera queue bursts (1–3 frame delays for 6–12 deliveries, at most one head late at any `t`, including pre-`t=0` captures), heteroscedastic per-view 2D stabilization shifts (`0.85–1.45` px switching to `3.2–5.5` px for 9–17 frames, possibly overlapping), localization noise `sigma in [0.65, 0.95]` px, `f in [530, 625]` px, `baseline in [5.4, 7.0]` mm, independent per-camera sustained jaw label swaps (`3 <-> 4` including visibility), isolated false detections, sustained single-track displacements, scattered dropouts, 6–10 frame complete outages, extended jaw occlusions, and monocular windows.

### Hidden Verification Families (8 Families, 46 Mandatory Checks)
1. `F1_integrity_and_isolation` (8 checks): byte-exact prefix, clean import, silent import (`0B`), callable `reconstruct`, supplied operators/constants unmodified, peak RSS `<= 3 GiB`, wall budget `<= 480 s`, no child processes.
2. `F2_boundary_and_physical_validity` (7 checks): 3 boundary clips (`T=10` short motion, `T=26` out-of-range encoder, `T=26` end-gaps + out-of-image detections) + physical validity across all 576 scored clips (4 regimes).
3. `F3_sensor_response_and_determinism` (6 checks): optical `+3.5 mm` X response (`>= 1.5 mm`), encoder outage `±4.5 mm` Gaussian X bump response (`>= 2.0 mm` over `t=16..23`), and 4 reverse-order post-suite determinism repeats (`max_abs_diff <= 1e-12`).
4. `F4_regime_transport` (5 checks): 144 clips (`T=76`), rapid transport & reorientation.
5. `F5_regime_closure` (5 checks): 144 clips (`T=76`), asymmetric fine closure & strong cable coupling.
6. `F6_regime_queue` (5 checks): 144 clips (`T=76`), camera queueing & elevated vibration.
7. `F7_regime_combined` (5 checks): 144 clips (`T=76`), combined disturbances & longer occlusions.
8. `F8_pooled_sla` (5 checks): arithmetic mean across all 4 regimes vs pooled ceilings.

## 3. Wrong-Control Discrimination Matrix (Final Frozen Verifier)
All control scripts live privately under `authoring/bme-255-neurips-from-articulated-kinematic/b-controls/r2/`.

| Control | Description | Reward | Pass / Total | Elapsed | Failed Families |
|---|---|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace (`NotImplementedError`) | **0.0** | 8 / 46 | 6.38 s | F2, F3, F4, F5, F6, F7, F8 |
| `ctrl2a_operator_shadow` | Shadows `landmarks` after extension marker | **0.0** | 18 / 46 | 19.18 s | F1 (`supplied_operators_unmodified`), F2, F3, F4–F8 |
| `ctrl2b_encoder_bypass` | Encoder-only Savitzky-Golay bypass ignoring optics | **0.0** | 19 / 46 | 26.07 s | F2, F3 (`probe_optical_x_response`), F4–F8 |
| `ctrl3_decoupled_naive` | Per-frame triangulation + median offset + Savitzky-Golay | **0.0** | 20 / 46 | 26.77 s | F2, F4–F8 (all 25 SLA metrics) |
| `ctrl4_strong_competent` | Vectorized Huber-IRLS stereo + jaw-swap + lag search (`Lw, Ld`) + Huber lever `h` & `(M, B)` calibration + quadratic MAP smoother (omits stabilization shifts, queue bursts, shared jumps) | **0.0** | 21 / 46 | 38.89 s | F4, F5, F6, F7, F8 (all 25 SLA metrics fail 2.9×–9.0× over ceiling) |
| `ctrl5_r1_winner` | Archived Round-1 winning strategy | **0.0** | 21 / 46 | 176.16 s | F4, F5, F6, F7, F8 (all 25 SLA metrics fail 2.0×–26× over ceiling) |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom Table
- **Harbor `oracle`**: `reward = 1.0`, `46 / 46` pass, `0` Harbor exceptions, verifier elapsed **`48.054 s`** (`timeout_sec = 600.0 s` = **12.5×** verify time; wall budget `480 s` = **10.0×**), `peak_rss = 79.4 MiB <= 3072 MiB`, `max_abs_diff = 0.000e+00 <= 1e-12`, optical probe `+3.499776 mm >= 1.5 mm`, encoder outage probe `+6.758379 mm >= 2.0 mm`.
- **Harbor `nop`**: `reward = 0.0`, `8 / 46` pass, `0` Harbor exceptions, verifier elapsed **`6.790 s`**.
- **Continuous SLA Headroom**: **Minimum `22.81%`** (`pooled_acceleration`), **Maximum `40.24%`** (`combined_joint`) — every single one of the 25 binding SLA axes has fair `>= 15%` oracle headroom while cleanly rejecting both `ctrl4_strong_competent` and the archived Round-1 winner on every single metric.

| Metric | Ceiling | Harbor Oracle | Oracle Headroom | Ctrl4 (Strong Competent) | R1 Winner | Ctrl3 (Naive) |
|---|---:|---:|---:|---:|---:|---:|
| `transport_part` | 0.027500 | 0.019392 | 29.48% | 0.122410 | 0.375331 | 0.458295 |
| `transport_depth` | 0.112500 | 0.074230 | 34.02% | 0.619978 | 2.952280 | 3.339395 |
| `transport_joint` | 0.005630 | 0.003541 | 37.11% | 0.017748 | 0.066224 | 0.076907 |
| `transport_velocity` | 0.003470 | 0.002389 | 31.15% | 0.016222 | 0.026474 | 0.191891 |
| `transport_acceleration` | 0.001655 | 0.001267 | 23.45% | 0.009066 | 0.003157 | 0.310467 |
| `closure_part` | 0.026800 | 0.019084 | 28.79% | 0.089130 | 0.232977 | 0.355963 |
| `closure_depth` | 0.105700 | 0.075336 | 28.73% | 0.480547 | 1.794094 | 2.311995 |
| `closure_joint` | 0.005600 | 0.003929 | 29.83% | 0.016257 | 0.046846 | 0.083722 |
| `closure_velocity` | 0.002880 | 0.002002 | 30.48% | 0.012159 | 0.016799 | 0.151198 |
| `closure_acceleration` | 0.000995 | 0.000746 | 25.02% | 0.008998 | 0.002130 | 0.300360 |
| `queue_part` | 0.031200 | 0.022406 | 28.19% | 0.115884 | 0.264376 | 0.388981 |
| `queue_depth` | 0.115500 | 0.084175 | 27.12% | 0.719070 | 2.322601 | 3.881277 |
| `queue_joint` | 0.005630 | 0.004023 | 28.55% | 0.019494 | 0.051118 | 0.073519 |
| `queue_velocity` | 0.003150 | 0.002162 | 31.37% | 0.015426 | 0.018485 | 0.227316 |
| `queue_acceleration` | 0.001240 | 0.000914 | 26.30% | 0.008701 | 0.002350 | 0.381110 |
| `combined_part` | 0.033600 | 0.023630 | 29.67% | 0.132134 | 0.291600 | 0.433162 |
| `combined_depth` | 0.130500 | 0.086185 | 33.96% | 0.659167 | 2.413171 | 3.424973 |
| `combined_joint` | 0.007600 | 0.004541 | 40.24% | 0.022406 | 0.054844 | 0.085129 |
| `combined_velocity` | 0.003430 | 0.002299 | 32.96% | 0.018091 | 0.021818 | 0.189518 |
| `combined_acceleration` | 0.001330 | 0.001010 | 24.08% | 0.012518 | 0.002703 | 0.309086 |
| `pooled_part` | 0.029200 | 0.021128 | 27.64% | 0.114889 | 0.291071 | 0.409100 |
| `pooled_depth` | 0.113400 | 0.079981 | 29.47% | 0.619691 | 2.370537 | 3.239410 |
| `pooled_joint` | 0.005990 | 0.004009 | 33.08% | 0.018976 | 0.054758 | 0.079819 |
| `pooled_velocity` | 0.003160 | 0.002213 | 29.96% | 0.015474 | 0.020894 | 0.189981 |
| `pooled_acceleration` | 0.001275 | 0.000984 | 22.81% | 0.009821 | 0.002585 | 0.325255 |

## 5. Hygiene & Readiness
- Manual verification image `bmebench-b-bme-255-neurips-from-articulated-kinematic:verify` removed; zero orphaned containers.
- Verifier files in `tasks/bme-255-neurips-from-articulated-kinematic/tests/` contain zero archives, zero provenance leaks, and zero internet dependencies.
- Status: **`ready_for_c`**.
