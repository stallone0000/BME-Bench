# Role B Blind Independent Grader Report — `bme-272-icra-advancing-dense-endoscopic-re`

## 1. Pre-Check & Authenticity Audit (Blind Phase)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited before designing the hidden verifier and without reading `solution/` or `A-REPORT.md`.

- **Public SHA-256 integrity**: All 10 files match `PUBLIC-HANDOFF.md` byte-for-byte.
- **Day-1 anonymity & zero provenance leaks**: Zero paper title, author, venue, DOI, arXiv ID, GitHub URL, local username, hostname, internal path, or mirror URL found across `instruction.md`, `task.toml`, and `environment/**`.
- **Docker & base image hygiene**: `environment/Dockerfile` uses the authorized `bmebench-base-imaging-gpu:arm64` image, keeps the default `root` user (Harbor Codex compatible), and sets CPU thread caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `NVIDIA_VISIBLE_DEVICES=void`).
- **Real-BME-Systems authenticity**: PASS. The task genuinely exercises upstream endoscopic surfel / 2D-Gaussian-splatting SLAM geometry and rendering operators (`geometry.py`, `renderer.py`, `engine.py`, `tracking.get_loss`, `mapping.initialize_params`) on coupled multi-view 6-DoF rigid tracking, time-varying spatial disparity calibration with field curvature, radiometric exposure/black-level calibration, moving specular highlight rejection, and dense canonical surface reconstruction evaluated via novel-view surfel rendering.
- **Contract clarity (`CONTRACT.md`)**: PASS. All coordinate frames, quaternion conventions, rendering formulas, physical invariants, crop boundaries (`[6:H-6, 6:W-6]`), tolerances (`1e-5`, mass `>= 0.1`), 12×7 burst structure, and unrounded pooled/per-regime ceilings are unambiguously documented.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

Built strictly from `CONTRACT.md` without reading `solution/`:

- [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/test.sh): Harbor main-container entrypoint (`chmod +x`), enforces 2-thread CPU caps, `mkdir -p /logs/verifier`, `chmod 700 /tests`, `trap cleanup EXIT`, 550 s timeout, and safe fallback JSON/reward emission.
- [`tests/trusted_pipeline/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/trusted_pipeline): Frozen trusted copies of `engine.py`, `geometry.py`, and `renderer.py`.
- [`tests/worker_harness.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/worker_harness.py): Runs candidate `tracking.py` and `mapping.py` in a fresh temporary directory as unprivileged user `nobody`, enforces read-only (`write=False`) inputs, verifies input immutability, communicates over dedicated binary pipe FDs so any stray candidate write to `stdout` is strictly caught, and reports peak RSS.
- [`tests/synth_endoscope.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/synth_endoscope.py): Independent physical forward model using analytic continuous folded mucosal patches `Z = F(X, Y)` (global curvature + smooth folds + protrusions), exact vectorized ray-surface intersection for all 7 views, band-limited vascular diffuse mucosal albedo on `[0.07, 0.86]`, physically moving wet-tissue coaxial Phong + droplet specular reflections with clipping, per-frame affine radiometric drift `(g_t, b_t)`, smooth degree-2 spatial disparity calibration drift `(1, u, v, r^2, u^2 - v^2, uv)` anchored at frame 0, white + spatially correlated stereo noise, clustered/sparse gross outliers, and missing stereo depths (`Z = 0`) with constructive guarantee of `>= 4` clean RGB views and `>= 3` valid depth views per scored pixel. Generates 12 distinct adversarial clinical/physical regimes × 7 independent bursts (84 bursts) + 3 boundary bursts in ~4.1 s.
- [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py): Executes 6 hidden families (34 total checks):
  1. `F01_integrity_and_antibypass` (10 checks): frozen pipeline SHA-256 verification, regular-file & untouched-starter rejection for `tracking.py` and `mapping.py`, isolated temp-dir import check, clean stdout check, total RSS `<= 3072 MiB` budget.
  2. `F02_interface_and_physical_invariants` (3 checks across all 84 bursts): finite floating output shapes, SE(3) orthogonality/det/`[-10,10]` translation/`pose[0]==I` within `1e-5`, depth in `[18,65]`, RGB in `[0,1]`, rendered scored-crop mass `>= 0.1`.
  3. `F03_determinism_and_isolation` (1 check): re-runs 4 bursts across distinct regimes in a second fresh unprivileged worker in reversed order (`max_diff <= 1e-6`).
  4. `F04_boundary_and_stability` (3 checks): near-minimum depth (`~22–25 mm`), near-maximum depth (`~54–57 mm`), extreme frame-0 border dropout + saturated glint cluster.
  5. `F05_pooled_accuracy_sla` (5 checks): pooled unrounded means across 12 regimes vs exact `CONTRACT.md` ceilings.
  6. `F06_per_regime_worst_case_sla` (12 checks): each individual regime's 5 unrounded means vs exact `CONTRACT.md` per-regime ceilings.

### 12 Adversarial Acquisition Regimes (7 Bursts Each = 84 Bursts)
`R01_nominal_sweep`, `R02_high_odometry_drift`, `R03_strong_disparity_bias`, `R04_severe_field_curvature`, `R05_heavy_specular_glints`, `R06_strong_radiometric_drift`, `R07_large_frame0_dropouts`, `R08_clustered_gross_outliers`, `R09_correlated_stereo_noise`, `R10_steep_folds_protrusions`, `R11_wide_motion_parallax`, `R12_combined_adversarial`.

---

## 3. Wrong Controls & Harbor 0.28.0 Double Baseline Results

All 4 private wrong controls (`authoring/.../b-controls/`) and native Harbor `oracle` / `nop` runs were executed against the frozen hidden verifier.

| Candidate | Runner | Reward | Checks Passed | Elapsed (s) | Pooled Pos (`/0.218`) | Pooled Rot (`/0.268`) | Pooled Depth (`/0.109`) | Pooled Norm (`/3.00`) | Pooled Color (`/0.0089`) | Regimes Passed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` (untouched starter) | Docker verify | `0.0` | `5/24` | `2.40` | — | — | — | — | — | `0/12` |
| `c2_bypass` (prior + frame-0 hole-fill) | Docker verify | `0.0` | `15/34` | `11.06` | `~0.84–1.49` | `~0.83–1.64` | `~0.41–0.43` | `~9.5–10.4` | `~0.041–0.069` | `0/12` |
| `c3_naive` (depth-only ICP + median fusion) | Docker verify | `0.0` | `19/34` | `16.57` | `0.9013` (FAIL) | `1.0375` (FAIL) | `0.1045` | `2.305` | `0.02329` (FAIL) | `0/12` |
| `c4_strong` (coupled RGB-D LM + affine rad + glints + global `c0`) | Docker verify | `0.0` | `20/34` | `51.53` | `0.3914` (FAIL) | `0.5546` (FAIL) | `0.0835` (`R04: 0.1415` FAIL) | `1.588` | `0.00644` | `0/12` |
| **Harbor `nop`** | Harbor 0.28.0 | **`0.0`** | `5/24` | `2.89` (24s wall) | — | — | — | — | — | `0/12` |
| **Harbor `oracle` (Role A `solution/`)** | Harbor 0.28.0 | **`0.0`** | **`25/34`** | **`33.56`** (64s wall) | **`0.2342` (FAIL, -7.4%)** | **`0.3191` (FAIL, -19.1%)** | `0.0507` (+53.5%) | `0.976` (+67.5%) | `0.00504` (+43.3%) | **`5/12`** |

Harbor reported **0 exceptions** on both `oracle` and `nop`. Memory stayed at `1131.9 MiB <= 3072 MiB`, determinism was bit-exact (`max_diff = 0.00e+00`), and all `F01–F04` checks passed (`17/17`).

---

## 4. Root-Cause Diagnosis: Why Role A's Oracle Failed (`needs_a_repair`)

After freezing and running the blind verifier, we audited `solution/tracking.py` and ran controlled ablations on the exact blind 84-burst suite. The failure is **NOT** due to an impossible verifier — a clean, general solver without Role A's phantom-specific overfits passes with large headroom (`+26%` to `+72%` pooled).

### Oracle vs Strong Baseline vs Ablations vs `CONTRACT.md` Ceilings

| Variant | Pooled Pos (`/0.218`) | Pooled Rot (`/0.268`) | Pooled Depth (`/0.109`) | Pooled Norm (`/3.00`) | Pooled Color (`/0.0089`) | Worst Pos (`/0.270`) | Worst Rot (`/0.310`) | Worst Depth (`/0.134`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c4_strong` (strong classical baseline) | `0.3914` | `0.5546` | `0.0835` | `1.588` | `0.00644` | `0.8750` | `1.1723` | `0.1415` |
| Role A `solution/` (unmodified) | **`0.2342`** | **`0.3191`** | `0.0507` | `0.976` | `0.00504` | **`0.3374`** | **`0.4544`** | `0.1028` |
| Ablation A: relax hardcoded color/chroma & pose prior | `0.1901` (+12.8%) | `0.2590` (+3.4%) | `0.0502` | `0.971` | `0.00505` | `0.2919` | `0.4021` | `0.1018` |
| Ablation B: Ablation A + complete 6-term quadratic disparity (`+ u^2-v^2`) + gain update | **`0.1461` (+33.0%)** | **`0.1961` (+26.8%)** | **`0.0370` (+66.1%)** | **`0.843` (+71.9%)** | **`0.00570` (+36.0%)** | **`0.2208` (+18.2%)** | `0.3222`* | **`0.0583` (+56.5%)** |

*\*Note on Ablation B `Worst Rot = 0.3222`: 11 of 12 regimes passed comfortably (including `R12_combined_adversarial` at `0.2007 mm / 0.2579 deg`); only a single burst (`R06[6]`, frame 6 with normal `1.97 mm` odometry error) overshot because `solution/tracking.py` applies unclamped Gauss-Newton steps (`inc = -np.linalg.solve(mat, rhs)`) with no Levenberg-Marquardt damping/trust-region step clamping.*

### Exact Defects in Role A `solution/tracking.py` to Repair in One Pass

1. **`ORACLE_OVERFIT_HARDCODED_COLOR_RANGE`** ([`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L46-L56), [`#L143`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L143)):
   - Hardcodes undocumented private-phantom tissue intensity/chroma bounds: `chrome >= 0.22 * gain`, `shade < 0.54`, `shade.clip(0.19, 0.52)`, and `ref < 0.508`.
   - `CONTRACT.md` specifies diffuse linear RGB on `[0, 1]` with no `[0.19, 0.508]` luminance ceiling or `R - B >= 0.22` chroma floor. On valid diffuse endoscopic tissue patches spanning `[0.07, 0.86]`, these constants discard ~15–28% of valid pixels and clip photometric gradients.
   - **Fix**: Replace hardcoded `[0.19, 0.52]` / `0.508` / `0.22` thresholds with data-driven saturation/specular rejection (e.g., upper-tail/asymmetric residual rejection or clipping near `1.0`) and full `[0, 1]` dynamic range (or 3-channel RGB residuals).
2. **`ORACLE_OVERFIT_TIGHT_PRIOR_REG`** ([`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L120)):
   - Hardcodes `reg = [0.48]*3 + [0.013]*3 + ...` (`sigma_t = 0.48 mm`, `sigma_rot = 0.74 deg`) pulling poses strongly back toward `prior`.
   - `CONTRACT.md` explicitly states *"odometry errors on the order of a millimeter and a degree"*. Under realistic `~1.5 mm / 1.6 deg` odometry drift (`R02_high_odometry_drift`), this tight prior biases the oracle to `0.337 mm / 0.454 deg` (relaxing `reg` cuts `R02` error nearly 3× to `0.116 mm / 0.149 deg`).
   - **Fix**: Relax pose prior regularization (`sigma_t >= 2.0 mm`, `sigma_rot >= 0.06 rad`) and add Levenberg-Marquardt damping or step clamping on `inc` so larger initial odometry offsets (~2 mm, ~2.5 deg, e.g. `R06[6]` frame 6) converge smoothly without Newton overshoot.
3. **`ORACLE_INCOMPLETE_DISPARITY_BASIS`** ([`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L12)):
   - `basis(u, v) = [1, u, v, u*u + v*v - 0.15, u*v]` omits the degree-2 anisotropic/astigmatic curvature term `u*u - v*v`, despite `CONTRACT.md` specifying *"time-dependent smooth calibration errors in disparity, including field curvature. These errors can change over the image and between frames."*
   - **Fix**: Use the complete 6-term degree-2 polynomial basis `[1, u, v, u^2 + v^2, u^2 - v^2, u*v]` (which drops `R04_severe_field_curvature` depth error from `0.1028 mm` to `0.0323 mm` and pooled pose error from `0.190 / 0.259` to `0.146 / 0.196`).
4. **`ORACLE_FROZEN_CHROMATIC_GAIN`** ([`solution/tracking.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L42-L46), [`#L152`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/solution/tracking.py#L152)):
   - Freezes `frame['gain']` to initial `median(R - B) / median(R0 - B0)` and folds photometric scale updates `params[5]` into `frame['offset']` instead of updating `frame['gain']`.
   - **Fix**: Properly update both `frame['gain']` and `frame['offset']` via robust affine radiometric estimation (and/or use 3-channel RGB alignment rather than grayscale-only).

### Reproducible Counterexample

Running native Harbor 0.28.0 `oracle` against the frozen blind verifier (`tests/test.sh`, `master_seed=20260729`) reproduces the failure deterministically in 33.56 s (64 s total wall time):
- `R02_high_odometry_drift`: `pos = 0.3374 mm > 0.270`, `rot = 0.4544 deg > 0.310`
- `R03_strong_disparity_bias`: `pos = 0.2715 mm > 0.270`, `rot = 0.3375 deg > 0.310`
- `R04_severe_field_curvature`: `rot = 0.3292 deg > 0.310`, `dep = 0.1028 mm`
- `R07`, `R08`, `R11`, `R12`: `rot = 0.315–0.354 deg > 0.310`
- Pooled: `pos = 0.2342 mm > 0.218`, `rot = 0.3191 deg > 0.268` (`reward = 0.0`).

---

## 5. Verdict

Returning `status = "needs_a_repair"` so Role A can repair the 4 overfits in `solution/tracking.py` (no change to `CONTRACT.md` or public files is required) and re-verify cleanly against both Role A's calibration suite and this blind independent hidden verifier.
