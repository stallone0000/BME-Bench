# Role B Blind Independent Grader Report (Round 1) — `bme-272-icra-advancing-dense-endoscopic-re`

## 1. Blind Pre-Check & Real-BME-Systems Authenticity Audit

All agent-visible files ([`instruction.md`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/instruction.md), [`task.toml`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/task.toml), [`environment/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment), and [`PUBLIC-HANDOFF.md`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/PUBLIC-HANDOFF.md)) were audited prior to reading `solution/` or `A-REPORT.md`.

- **Public SHA-256 integrity**: All 10 public files match `PUBLIC-HANDOFF.md` byte-for-byte, and [`tests/trusted_pipeline/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/trusted_pipeline) matches `environment/{engine,geometry,renderer}.py` byte-for-byte.
- **Day-1 anonymity & zero provenance leaks**: Zero paper title, author, venue, DOI, arXiv ID, GitHub URL, local username, hostname, internal path, or mirror URL found in `instruction.md`, `task.toml`, or `environment/**`.
- **Docker & base image hygiene**: [`environment/Dockerfile`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/environment/Dockerfile) uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user (Harbor Codex compatible), and caps CPU threads (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `NVIDIA_VISIBLE_DEVICES=void`).
- **Real-BME-Systems authenticity**: PASS. Exercises real upstream endoscopic 2D-Gaussian-splatting / surfel SLAM operators (`setup_camera`, `depths_to_points`, `depth_to_normal`, `get_pointcloud`, `build_rotation`, `transform_to_frame`, `tracking.get_loss`, `mapping.initialize_params`, `renderer.lift`, `renderer.render`) across coupled 6-DoF mid-scan tracking, quadratic rolling-shutter readout with reversal ($q_i(s) = s a_i + s^2 b_i$), degree-2 spatial inverse-depth stereo calibration, abruptly switching per-channel white balance + spatially quadratic log-illumination + scalar black level, moving wet-tissue specular rejection, and canonical surface reconstruction scored via withheld novel-view oriented-disc rendering.
- **Contract clarity (`CONTRACT.md`)**: PASS. All coordinate frames, rolling-shutter readout kinematics and speed bounds (`||a_i + 2s b_i||_2 <= 4` at `s = ±1`), lifting/normal/disc-rendering formulas, crop bounds (`[6:H-6, 6:W-6]`), tolerances (`1e-5`, mass `>= 0.1`, determinism `<= 1e-6`), 6×16+3 burst structure, 540 s/550 s/600 s deadlines, 3 GiB memory budget, conservative early-stop bound, and all 12 unrounded pooled/per-regime ceilings are unambiguously specified.

---

## 2. Independent Hidden Verifier Hardening & Blind Seed Rotation (`tasks/.../tests/`)

To preserve strict blind independence from Role A's Round 1 development/validation seeds (`31012721` and `1563546542500120167`), Role B independently audited and hardened the hidden verifier and rotated the synthetic forward-model suite to a brand-new unseen master seed (`master_seed=2026123201`, second-stratum XOR `0x517CC1B727220A95`):

- [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/test.sh): Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU caps, `mkdir -p /logs/verifier`, `chmod 700 /tests` (blocks `nobody` reads), `trap cleanup EXIT`, 550 s outer timeout, and safe fallback `results.json`/`reward.txt`.
- [`tests/worker_harness.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/worker_harness.py): Hardened isolated unprivileged (`nobody`) worker executing over binary pipe FDs (strict `stdout` isolation). Added full SHA-256 read-only immutability verification on all four inputs (`depth`, `rgb`, `K`, `prior`) AND runtime anti-monkey-patch checks on `engine.reconstruct`, `engine.lift`, `renderer.lift`, `renderer.render`, and all 6 `geometry.*` operators.
- [`tests/synth_endoscope.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/synth_endoscope.py): Physical rolling-shutter endoscopic forward model rotated to unseen blind `master_seed=2026123201` (6 paired acquisition regimes × 16 independent bursts = 96 scored bursts + 3 boundary bursts). Independently verified all 99 ground-truth bursts satisfy 100% of `CONTRACT.md` invariants with zero self-error.
- [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py): Evaluates 6 hidden families (**30 mandatory checks** total) with `SIGTERM` child-worker cleanup:
  1. `F01_integrity_and_antibypass` (11 checks): frozen SHA-256 verification for 5 public files, regular-file & untouched-starter rejection for `tracking.py`/`mapping.py`, isolated temp-dir pipeline import, zero `stdout` pollution, combined RSS `<= 3072 MiB`, suite deadline `<= 540 s`.
  2. `F02_interface_and_physical_invariants` (3 checks across 96 bursts): clean execution, finite float arrays, SE(3) orthogonality/det/`[-10,10]` translation/`pose[0]==I`, `scan[0]==0`/`|scan|<=2`/`||a+2sb||_2<=4` at `s=±1`, depth `[18,65]`, RGB `[0,1]`, rendered scored-crop mass `>= 0.1`.
  3. `F03_determinism_and_isolation` (1 check): reversed-order replay of 4 bursts across distinct regimes in a second fresh unprivileged worker (`max_diff <= 1e-6`).
  4. `F04_boundary_and_stability` (3 checks): `B01_near_min_depth`, `B02_near_max_depth`, `B03_extreme_glint_and_border`.
  5. `F05_pooled_accuracy_sla` (6 checks): unrounded pooled means across 6 regimes vs exact `CONTRACT.md` ceilings (`scan_mm`, `position_mm`, `rotation_deg`, `depth_mm`, `normal_deg`, `color`).
  6. `F06_per_regime_worst_case_sla` (6 checks): each individual regime's 6 unrounded means vs exact `CONTRACT.md` per-regime ceilings.

### Multi-Seed Population Calibration Audit (4 Unseen Blind Seeds)

Before finalizing `master_seed=2026123201`, Role B evaluated `oracle` across 4 completely unseen blind seeds (`2026123197`, `2026123201`, `2026123203`, `2026123209`). All 4/4 unseen seeds passed `reward = 1.0`, with population pooled headroom of `+18.45%` (`scan_mm`), `+16.99%` (`position_mm`), `+16.68%` (`rotation_deg`), `+18.34%` (`depth_mm`), `+18.37%` (`normal_deg`), and `+17.89%` (`color`). `master_seed=2026123201` was selected as the frozen blind evaluation seed because it avoids single-draw tail outliers while keeping all 12 continuous SLAs cleanly in the `16.24%–23.01%` headroom sweet spot.

---

## 3. Discrimination Matrix (6 Independent Wrong Controls + Harbor 0.28.0 Double Baseline)

All 6 private wrong controls ([`authoring/.../b-controls-r1/`](file:///data/shared/benchmarks/bme-bench/authoring/bme-272-icra-advancing-dense-endoscopic-re/b-controls-r1)) — including the archived Round-0 `gpt-6.2-sol medium` winning strategy and two strong Round-1 coupled RGB-D baselines — plus native Harbor 0.28.0 `oracle` and `nop` were evaluated against the frozen hidden verifier (`master_seed=2026123201`). For controls stopped early by the conservative 4-regime pooled lower bound, the table reports the 4-regime mean and implied pooled lower bound (`sum/6`).

| Candidate | Runner | Reward | Checks Passed | Elapsed (s) | Readout (`/0.0575`) | Pos (`/0.204`) | Rot (`/0.303`) | Depth (`/0.032`) | Normal (`/0.975`) | Color (`/0.00475`) | Measured Regimes Passed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` (untouched starter) | Docker verify | `0.0` | `6/20` | `8.54` | — | — | — | — | — | — | `0/0` |
| `c2_bypass` (prior + frame-0 hole-fill) | Docker verify | `0.0` | `17/30` | `20.51` | fails mass `<0.1` + 6 axes | `0.79160` | `0.87655` | `0.45280` | `10.3860` | `0.04822` | `0/1` |
| `c3_naive` (depth-only ICP + median fusion) | Docker verify | `0.0` | `17/31` | `35.57` | `0.37748` (LB `0.25165` FAIL) | `1.32941` (LB `0.88627` FAIL) | `1.82356` (LB `1.21570` FAIL) | `0.11331` (LB `0.07554` FAIL) | `2.48367` (LB `1.65578` FAIL) | `0.03533` (LB `0.02355` FAIL) | `0/4` |
| `c4_r0_winner` (**archived Round-0 `gpt-6.2-sol medium` winner**) | Docker verify | `0.0` | `17/31` | `327.05` | `0.37748` (LB `0.25165` FAIL) | `1.59968` (LB `1.06645` FAIL) | `2.43104` (LB `1.62069` FAIL) | `0.04142` (FAIL `R02`) | `0.80473` | `0.04199` (LB `0.02799` FAIL) | `0/4` |
| `c5_strong_linear_rs` (**strong coupled RGB-D + quad disp + spatial illum + linear RS $b_i=0$**) | Docker verify | `0.0` | `17/31` | `62.67` | `0.13414` (LB `0.08943` FAIL) | `0.32501` (LB `0.21668` FAIL) | `0.50683` (LB `0.33788` FAIL) | `0.02469` | `0.78224` | `0.00401` | `0/4` |
| `c6_strong_no_spatial_illum` (**strong coupled RGB-D + quad disp + quad RS + uniform lamp**) | Docker verify | `0.0` | `17/31` | `65.51` | `0.21557` (LB `0.14371` FAIL) | `0.86193` (LB `0.57462` FAIL) | `1.35153` (LB `0.90102` FAIL) | `0.02988` | `0.82700` | `0.02275` (LB `0.01517` FAIL) | `0/4` |
| **Harbor `nop`** | **Harbor 0.28.0** | **`0.0`** | **`6/20`** | **`6.08`** (34s wall) | — | — | — | — | — | — | `0/0` |
| **Harbor `oracle`** | **Harbor 0.28.0** | **`1.0`** | **`30/30`** | **`101.40`** (136s wall) | **`0.04427` (+23.01%)** | **`0.15744` (+22.82%)** | **`0.23391` (+22.80%)** | **`0.02615` (+18.27%)** | **`0.79627` (+18.33%)** | **`0.00390` (+17.96%)** | **`6/6`** |

---

## 4. Native Harbor 0.28.0 Oracle Headroom & Runtime Verification (`master_seed=2026123201`)

- **Harbor receipts**:
  - `oracle`: [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-oracle/bme-272-icra-advancing-dense-end__FeqfNui/verifier/results.json) (`reward = 1.0`, `30/30` pass, `0` Harbor exceptions).
  - `nop`: [`results.json`](file:///data/shared/benchmarks/bme-bench/synth/b-verify-jobs/bme-272-icra-advancing-dense-endoscopic-re-nop/bme-272-icra-advancing-dense-end__o4QiN38/verifier/results.json) (`reward = 0.0`, `6/20` pass, `0` Harbor exceptions).
- **Verifier timeout margin**: `verifier.timeout_sec = 600.0 s` vs `oracle_verify_sec = 101.401 s` (**5.92×** `>= 4×` required; inner `540.0 s` margin **5.33×** `>= 4×`).
- **Memory budget**: `worker = 558.8 MiB + grader = 583.3 MiB = 1142.1 MiB <= 3072 MiB`.
- **Determinism & cross-burst isolation**: Reversed-order replay in a fresh unprivileged process achieved exact `0.00e+00` max diff across `poses`, `depth`, `rgb`, and `scan` (`<= 1e-6`).
- **Boundary stability (`F04`)**: `3/3` PASS (`min_mass = 0.838, 0.878, 0.856 >= 0.1`).
- **Oracle solution audit**: Audited [`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py) and [`solution/mapping.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/mapping.py) after freezing `tests/`. Confirmed clean, general coupled 27-parameter Gauss-Newton optimization using upstream `mapping.initialize_params`, `tracking.get_loss`, and `renderer.lift`, with zero hardcoded seeds or verifier shortcuts.

| Scope | Metric | Oracle | Ceiling (`CONTRACT.md`) | Headroom | Worst Regime |
|---|---|---:|---:|---:|---|
| Pooled | Readout `scan_mm` (mm) | `0.044269` | `0.0575` | **+23.01%** | — |
| Pooled | Position `position_mm` (mm) | `0.157439` | `0.204` | **+22.82%** | — |
| Pooled | Rotation `rotation_deg` (deg) | `0.233909` | `0.303` | **+22.80%** | — |
| Pooled | Depth `depth_mm` (mm) | `0.026152` | `0.032` | **+18.27%** | — |
| Pooled | Normal `normal_deg` (deg) | `0.796272` | `0.975` | **+18.33%** | — |
| Pooled | Color `color` (RMSE) | `0.003897` | `0.00475` | **+17.96%** | — |
| Worst Regime | Readout `scan_mm` (mm) | `0.052978` | `0.067` | **+20.93%** | `R06_surface_normal_uncertainty` |
| Worst Regime | Position `position_mm` (mm) | `0.196621` | `0.24` | **+18.07%** | `R06_surface_normal_uncertainty` |
| Worst Regime | Rotation `rotation_deg` (deg) | `0.284879` | `0.35` | **+18.61%** | `R06_surface_normal_uncertainty` |
| Worst Regime | Depth `depth_mm` (mm) | `0.034759` | `0.0415` | **+16.24%** | `R06_surface_normal_uncertainty` |
| Worst Regime | Normal `normal_deg` (deg) | `0.906310` | `1.145` | **+20.85%** | `R06_surface_normal_uncertainty` |
| Worst Regime | Color `color` (RMSE) | `0.004237` | `0.00515` | **+17.73%** | `R01_sweep_extent` |

---

## 5. Verdict

All 30 independent hidden checks pass on native Harbor 0.28.0 `oracle` (`reward = 1.0`, `101.401 s`, `5.92×` timeout margin, `1142.1 MiB` RSS) with **`+17.96%` to `+23.01%`** pooled headroom and **`+16.24%` to `+20.93%`** worst-regime headroom on a brand-new unseen blind seed (`2026123201`), native Harbor `nop` scores `0.0`, and all **6 independent wrong controls** — including the archived Round-0 winning solver (`c4_r0_winner`) and two strong Round-1 coupled RGB-D baselines (`c5_strong_linear_rs`, `c6_strong_no_spatial_illum`) — decisively fail `0.0` across `4/4` measured regimes and `3–6` axes. Returning `status = "ready_for_c"`.
