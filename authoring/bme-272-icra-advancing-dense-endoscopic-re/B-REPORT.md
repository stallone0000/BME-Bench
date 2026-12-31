# Role B Blind Independent Grader Report — `bme-272-icra-advancing-dense-endoscopic-re`

## 1. Pre-Check & Authenticity Audit (Blind Phase)

All agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) were audited prior to inspecting `solution/` or `A-REPORT.md`.

- **Public SHA-256 integrity**: All 10 public files match `PUBLIC-HANDOFF.md` byte-for-byte (`CONTRACT.md` digest `3a7c7047bec6...` matches `tests/run_grader.py`).
- **Day-1 anonymity & zero provenance leaks**: Zero paper title, author, venue, DOI, arXiv ID, GitHub URL, local username, hostname, internal path, or mirror URL found in `instruction.md`, `task.toml`, or `environment/**`.
- **Docker & base image hygiene**: `environment/Dockerfile` uses authorized `bmebench-base-imaging-gpu:arm64`, keeps default `root` user (Harbor Codex compatible), and sets 2-thread CPU caps (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`, `NVIDIA_VISIBLE_DEVICES=void`).
- **Real-BME-Systems authenticity**: PASS. Exercises real upstream endoscopic surfel / 2D-Gaussian-splatting SLAM camera, geometry, lifting, tracking-residual, initializer, and oriented-disc rendering operators (`geometry.py`, `renderer.py`, `engine.py`, `tracking.get_loss`, `mapping.initialize_params`) across coupled 6-DoF rigid tracking, degree-2 spatial disparity calibration, affine radiometry, moving wet-tissue specular rejection, and canonical surface reconstruction evaluated at unseen viewpoints.
- **Contract clarity (`CONTRACT.md`)**: PASS. All frames, quaternion conventions, lifting/normal/disc-rendering formulas, crop bounds (`[6:H-6, 6:W-6]`), tolerances (`1e-5`, mass `>= 0.1`, determinism `<= 1e-6`), 12×7+3 burst structure, 540 s/550 s timeout, 3 GiB memory budget, and unrounded pooled/per-regime ceilings are unambiguously specified.

---

## 2. Independent Hidden Verifier Architecture (`tasks/.../tests/`)

To guarantee strict blind independence after Role A's repair cycle (which used the prior round's seed `20260729` as development data), Role B rotated the hidden physical forward-model suite to a brand-new unseen master seed (`master_seed=2026123107`), generating 84 completely new scored bursts across 12 adversarial clinical/physical acquisition regimes plus 3 new boundary bursts.

- [`tests/test.sh`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/test.sh): Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces 2-thread CPU caps, `mkdir -p /logs/verifier`, `chmod 700 /tests`, `trap cleanup EXIT`, 550 s outer timeout, and safe fallback `results.json`/`reward.txt`.
- [`tests/trusted_pipeline/`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/trusted_pipeline): Byte-identical frozen copies of `engine.py`, `geometry.py`, and `renderer.py`.
- [`tests/worker_harness.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/worker_harness.py): Executes candidate `tracking.py` and `mapping.py` in a clean temp directory as unprivileged user `nobody`, enforces `write=False` read-only inputs with SHA-256 mutation checks, communicates over dedicated binary pipe FDs to detect any stray `stdout` writes, and tracks peak RSS.
- [`tests/synth_endoscope.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/synth_endoscope.py): Independent physical forward model (`master_seed=2026123107`) covering 12 distinct adversarial clinical/physical regimes (`R01_nominal_sweep` through `R12_combined_adversarial`, 7 bursts each = 84 bursts) plus 3 boundary bursts (`B01_near_min_depth`, `B02_near_max_depth`, `B03_extreme_glint_and_border`).
- [`tests/run_grader.py`](file:///data/shared/benchmarks/bme-bench/tasks/bme-272-icra-advancing-dense-endoscopic-re/tests/run_grader.py): Evaluates 6 hidden families (34 mandatory checks total):
  1. `F01_integrity_and_antibypass` (10 checks): frozen pipeline SHA-256 verification, regular-file & untouched-starter rejection for `tracking.py` and `mapping.py`, isolated temp-dir import verification, clean `stdout`, total RSS `<= 3072 MiB`.
  2. `F02_interface_and_physical_invariants` (3 checks across all 84 bursts): finite floating arrays, SE(3) orthogonality/det/`[-10,10]` translation/`pose[0]==I` within `1e-5`, depth in `[18,65]`, RGB in `[0,1]`, rendered scored-crop mass `>= 0.1`.
  3. `F03_determinism_and_isolation` (1 check): re-runs 4 bursts across distinct regimes in a second fresh unprivileged worker in reversed order (`max_diff <= 1e-6`).
  4. `F04_boundary_and_stability` (3 checks): near-min depth, near-max depth, extreme glint + frame-0 border dropout.
  5. `F05_pooled_accuracy_sla` (5 checks): unrounded pooled means across 12 regimes vs exact `CONTRACT.md` ceilings.
  6. `F06_per_regime_worst_case_sla` (12 checks): each individual regime's 5 unrounded means vs exact `CONTRACT.md` per-regime ceilings.

---

## 3. Discrimination Matrix (6 Independent Wrong Controls + Harbor 0.28.0 Double Baseline)

All 6 private wrong controls (`authoring/.../b-controls/` and `b-controls-v2/`) and native Harbor 0.28.0 `oracle` / `nop` runs were evaluated against the frozen hidden verifier (`master_seed=2026123107`).

| Candidate | Runner | Reward | Checks Passed | Elapsed (s) | Pooled Pos (`/0.141`) | Pooled Rot (`/0.186`) | Pooled Depth (`/0.0468`) | Pooled Norm (`/1.055`) | Pooled Color (`/0.00515`) | Regimes Passed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_nop` (untouched starter) | Docker verify | `0.0` | `5/24` | `6.61` | — | — | — | — | — | `0/12` |
| `c2_bypass` (prior + frame-0 hole-fill) | Docker verify | `0.0` | `15/34` | `17.05` | — (fails mass/bounds) | — | — | — | — | `0/12` |
| `c3_naive` (depth-only ICP + median fusion) | Docker verify | `0.0` | `17/34` | `19.82` | `0.91723` (FAIL) | `1.10450` (FAIL) | `0.11384` (FAIL) | `2.32710` (FAIL) | `0.02421` (FAIL) | `0/12` |
| `c4_strong` (coupled RGB-D LM + affine rad + glints + global `c0`) | Docker verify | `0.0` | `17/34` | `41.91` | `0.39303` (FAIL) | `0.54436` (FAIL) | `0.08713` (FAIL) | `1.55034` (FAIL) | `0.00622` (FAIL) | `0/12` |
| `c5_strong_linear` (multiscale RGB-D LM + affine rad + glints + planar `[1,u,v]`) | Docker verify | `0.0` | `17/34` | `38.22` | `0.55304` (FAIL) | `1.03733` (FAIL) | `0.07886` (FAIL) | `1.61098` (FAIL) | `0.00650` (FAIL) | `0/12` |
| `c6_planar_ablation` (tangent-plane multiscale solver omitting quadratic field curvature) | Docker verify | `0.0` | `23/34` | `44.63` | `0.19969` (FAIL) | `0.26364` (FAIL) | `0.07752` (FAIL) | `1.12130` (FAIL) | `0.00407` | `5/12` (7 FAIL) |
| **Harbor `nop`** | **Harbor 0.28.0** | **`0.0`** | **`5/24`** | **`3.15`** (24s wall) | — | — | — | — | — | `0/12` |
| **Harbor `oracle` (repaired `solution/`)** | **Harbor 0.28.0** | **`1.0`** | **`34/34`** | **`25.48`** (47s wall) | **`0.11422` (+19.00%)** | **`0.14850` (+20.16%)** | **`0.03780` (+19.23%)** | **`0.82344` (+21.95%)** | **`0.00397` (+22.93%)** | **`12/12`** |

---

## 4. Harbor 0.28.0 Oracle Headroom & Runtime Verification (`master_seed=2026123107`)

- **Harbor exceptions**: `0` on `oracle`, `0` on `nop`.
- **Verifier timeout margin**: `verifier.timeout_sec = 600.0 s` vs `oracle_verify_sec = 25.48 s` (`23.5× >= 4×` required).
- **Memory budget**: `worker = 554.1 MiB + grader = 578.0 MiB = 1132.1 MiB <= 3072 MiB`.
- **Determinism & order isolation**: Reversed-order replay in a fresh unprivileged process achieved exact `0.00e+00` max diff across poses, depth, and RGB (`<= 1e-6`).
- **Boundary stability (`F04`)**: `3/3` PASS (`min_mass` = `0.895`, `0.874`, `0.901` vs `>= 0.1`).
- **Oracle solution audit**: Confirmed Role A cleanly resolved all 4 prior-round defects (removed hardcoded phantom color/chroma gates, relaxed pose prior + added step damping/coarse alignment, completed 6-term quadratic disparity basis, jointly updated exposure gain and black level) without hardcoding any hidden-verifier parameters or seeds.

| Scope | Metric | Oracle | Ceiling (`CONTRACT.md`) | Headroom | Worst Regime |
|---|---|---:|---:|---:|---|
| Pooled | Position (mm) | `0.114215` | `0.141` | **+19.00%** | — |
| Pooled | Rotation (deg) | `0.148503` | `0.186` | **+20.16%** | — |
| Pooled | Depth (mm) | `0.037800` | `0.0468` | **+19.23%** | — |
| Pooled | Normal (deg) | `0.823443` | `1.055` | **+21.95%** | — |
| Pooled | Color (RMSE) | `0.003969` | `0.00515` | **+22.93%** | — |
| Worst Regime | Position (mm) | `0.155263` | `0.208` | **+25.35%** | `R03_strong_disparity_bias` |
| Worst Regime | Rotation (deg) | `0.193996` | `0.27` | **+28.15%** | `R03_strong_disparity_bias` |
| Worst Regime | Depth (mm) | `0.059737` | `0.073` | **+18.17%** | `R10_steep_folds_protrusions` |
| Worst Regime | Normal (deg) | `1.083212` | `1.35` | **+19.76%** | `R09_correlated_stereo_noise` |
| Worst Regime | Color (RMSE) | `0.004449` | `0.0066` | **+32.60%** | `R09_correlated_stereo_noise` |

---

## 5. Verdict

All 34 independent hidden checks pass on native Harbor 0.28.0 `oracle` (`reward = 1.0`) with `19.0%–22.9%` pooled headroom and `18.2%–32.6%` worst-regime headroom on an unseen blind seed (`2026123107`), native Harbor `nop` scores `0.0`, and all 6 independent wrong controls (including strong coupled RGB-D and planar-disparity baselines) fail `0.0`. Returning `status = "ready_for_c"`.
