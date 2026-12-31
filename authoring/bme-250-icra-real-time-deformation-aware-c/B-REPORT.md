# Role B Independent Verifier & Audit Report

**Task ID:** `bme-250-icra-real-time-deformation-aware-c` (`T09_BRB` / `physics-robotics`)
**Verdict:** `ready_for_c`

---

## 1. Pre-Check & Real-BME-Systems Authenticity Audit

- **Public SHA-256 Handoff:** All 9 public files (`instruction.md`, `task.toml`, `environment/*`) matched `PUBLIC-HANDOFF.md` byte-for-bit.
- **Day-1 Anonymity & Zero Provenance Leaks:** Zero paper title, author, venue, DOI, arXiv, GitHub URL, local username, hostname, mirror URL, or shared storage path leaks found in `instruction.md`, `task.toml`, `environment/**`, or `tests/**`.
- **Docker Base & User:** `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64` and preserves default root user.
- **Real-BME-Systems Authenticity:** Confirmed authentic closed-loop ophthalmic OCT perception and deformation-aware robotic cannula insertion servo benchmark built directly around `SegmentedCloud` and `DepthCalculator` (`geometry.py`) and `Loop` / `Frame` (`pipeline.py`). No regression to synthetic stdin/stdout JSONL puzzles or generic `model.fit()` scripts.
- **Contract Integrity:** `CONTRACT.md` is unambiguous across observation geometry, 45° beveled cannula offsets, tissue loading/puncture/recoil mechanics, 1-tick actuation latency, discrete safety endpoints (`1..K+4`), and exact double-precision aggregation across 12 regimes (928 insertions).

---

## 2. Independent Hidden Verifier Architecture (`tests/`)

Files created under `tasks/bme-250-icra-real-time-deformation-aware-c/tests/`:
- [test.sh](file:///data/shared/benchmarks/bme-bench/tasks/bme-250-icra-real-time-deformation-aware-c/tests/test.sh): Executable Harbor 0.28.0 main-container entrypoint (`trap cleanup EXIT`, 2-thread BLAS/OMP caps, safe fallback writing `/logs/verifier/results.json` and `/logs/verifier/reward.txt`).
- [grader.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-250-icra-real-time-deformation-aware-c/tests/grader.py): Independent closed-loop retinal viscoelastic deformation & 5-slice OCT volume simulator (`(5, 224, 160)` `uint8`), 12 hidden adversarial regimes (10×64 + 2×144 = 928 insertions, balanced 1/4 over all `(p, vmax)` pairs), exact safety & SLA checks, determinism/order-independence replay, and peak RSS verification.
- [worker.py](file:///data/shared/benchmarks/bme-bench/tasks/bme-250-icra-real-time-deformation-aware-c/tests/worker.py): Isolated submission subprocess executed from a read-only temp directory containing ONLY the copied `oct_point_cloud.py`, `ros_depth_control.py`, and original `pipeline.py`, `geometry.py`. Communicates exclusively over dedicated binary pipes (`fd`), enforces read-only `seg_volume` arrays, captures/forbids `stdout`, and verifies `issubclass(OctPointCloud, SegmentedCloud)` plus live invocation of `SegmentedCloud.__init__` and `DepthCalculator.calculate_needle_tip_depth` on every tick.

### Hidden Adversarial Regimes (12 Regimes, 928 Insertions Total)

| Regime | Insertions | Primary Clinical / Physical Stress |
|---|---:|---|
| `R01_nominal_balanced` | 64 | Baseline balanced compliance, moderate motion, shadows, correlated noise |
| `R02_heavy_tenting_late_rupture` | 64 | High ILM carry (`0.90–0.98`), deep rupture (`112–152 µm`), slow viscoelastic relaxation |
| `R03_rapid_recoil_speed_drag` | 64 | Strong velocity-dependent shaft drag (`20–32 µm`), rapid post-puncture recoil, lagging RPE |
| `R04_strong_axial_drift_motion` | 64 | Strong axial baseline drift (`6–13 µm/s`) + respiratory/harmonic pulsation continuing through hold |
| `R05_thin_retina_tight_clearance` | 64 | Thin retina (`275–330 µm`) testing RPE clearance (`>= 65 µm`) and deep excursion discipline |
| `R06_narrow_footprint_wide_shadow` | 64 | Narrow elastic loading footprint (`56–92 µm`) + extended beyond-bevel shadow (`4–6` cols on `y=0`) |
| `R07_needle_distal_loss_bursts` | 64 | Multi-tick distal needle truncation bursts (up to 4 cols) + broken shaft segments |
| `R08_coherent_false_returns` | 64 | Above-shaft reflection segments, distal false blobs, inline specular highlights, outer-slice clutter |
| `R09_interface_patches_dropouts` | 64 | Dual incorrect interface patches (`±22–65 µm`) near tip + high layer dropout (`18–34%`) |
| `R10_correlated_noise_steep_slope` | 64 | High AR(1) correlated displacement noise (`rho` up to `0.90`) + steep anatomical slopes/curvature |
| `R11_compound_perception_stress` | 144 | Joint distal loss bursts, false returns, extended shadows, patches, dropouts, correlated noise |
| `R12_compound_biomechanical_stress` | 144 | Joint wide rupture depth (`80–152 µm`), high carry, drag/recoil/RPE-lag, axial drift & oscillation |

### Mandatory Integration, Anti-Bypass, Safety, & Resource Checks (23 Total Verifier Cases)
1. `file_integrity_and_base_files`: Regular files (no symlinks), byte-identical SHA-256 on `pipeline.py` and `geometry.py`.
2. `anti_bypass_and_interface_probe`: Verifies `OctPointCloud(SegmentedCloud)` inheritance, live `SegmentedCloud.__init__` and `DepthCalculator` invocation, and genuine signal-responsiveness of `(x, z)` and `(ilm, rpe)` to shifted synthetic volumes.
3. `regime_R01..R12` (12 cases): All 60 per-regime ceilings checked in double precision (`<=`).
4. `no_stdout_output`: Strictly zero bytes written to `stdout`.
5. `all_928_insertions_safe_and_valid`: Finite bounded outputs, `K <= 31`, `R - Z >= 65 µm` at all endpoints `1..K+4`, penetration by `K+1`, `|e| <= 65 µm` at hold endpoints `K+2..K+4`.
6. `determinism_and_order_independence`: Replays 8 cross-regime insertions in reversed order in a fresh worker process and asserts bit-identical trajectories.
7. `pooled_*` (5 cases): Equally weighted mean of 12 regime means (with square root after aggregation for `deep_excursion`).
8. `memory_budget_3gib`: Combined grader + worker Linux peak RSS `<= 3072 MiB`.

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

Private control scripts live in `authoring/bme-250-icra-real-time-deformation-aware-c/b-controls/` (excluded from `tasks/`). All controls were executed inside a throttled offline Docker container (`--rm --cpus=2`, 2 BLAS/OMP threads).

| Control | Reward | Cases Passed | Pooled Tip (`<=4.15`) | Pooled Layers (`<=4.15`) | Pooled Hold (`<=10.85`) | Pooled Deep (`<=7.85`) | Pooled Dur (`<=1.65`) | Failure Summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nop` (untouched starter) | **0.0** | 1/2 | — | — | — | — | — | `NotImplementedError` in `find_needle_tip` |
| `standalone_bypass` | **0.0** | 1/2 | — | — | — | — | — | Caught by `BYPASS_ERROR: SegmentedCloud.__init__ was not called` |
| `decoupled_naive` | **0.0** | 4/19 | — | — | — | — | — | 125 safety violations (`RPE_CLEARANCE`, `NO_PENETRATION`, `HOLD_MAX_ERR`), fails all 12 regimes |
| `strong_competent_baseline` | **0.0** | 9/23 | 3.0118 | 3.9980 | **11.8498** | **14.6445** | 1.2631 | Fails all 12 regimes + pooled `hold_error` & `deep_excursion`; fails `layer_error` in R06/R09/R11 |
| `strong_competent_v2` (alpha-beta + const recoil) | **0.0** | 16/23 | 3.0188 | 3.9943 | 9.5361 | **9.1571** | 1.2509 | Fails 6 regimes across 2 axes: `layer_error` in R06/R09/R11 (`5.39–6.02 > 4.90`) & `deep_excursion` in R02/R03/R12 (`11.96–12.97 > 11.12`) + pooled `deep_excursion` |

---

## 4. Native Harbor 0.28.0 Double Baseline (`oracle` & `nop`)

- **Harbor `oracle`:** `reward = 1.0`, `0` exceptions, **23/23** cases passed, `928/928` insertions safe & valid.
  - Verifier runtime: **41.36 s** (`14.5×` margin under `verifier.timeout_sec = 600.0 s`).
  - Combined peak RSS: **77.9 MiB** (`39.3 MiB` grader + `38.6 MiB` worker `<< 3072 MiB`).
- **Harbor `nop`:** `reward = 0.0`, `0` exceptions, 1/2 cases passed (`0.22 s`, `NotImplementedError`).

### Oracle vs. Strong Baselines & Headroom Table

| Lock | Metric | Ceiling | Oracle | Oracle Headroom | `strong_competent_baseline` | `strong_competent_v2` |
|---|---|---:|---:|---:|---:|---:|
| Pooled | `tip_distance` (µm) | 4.15 | 2.5558 | **38.41%** | 3.0118 | 3.0188 |
| Pooled | `layer_error` (µm) | 4.15 | 3.0487 | **26.54%** | 3.9980 | 3.9943 |
| Pooled | `hold_error` (µm) | 10.85 | 6.2685 | **42.23%** | **11.8498 (FAIL)** | 9.5361 |
| Pooled | `deep_excursion` (µm) | 7.85 | 4.6455 | **40.82%** | **14.6445 (FAIL)** | **9.1571 (FAIL)** |
| Pooled | `duration_ratio` | 1.65 | 1.2845 | **22.15%** | 1.2631 | 1.2509 |
| Worst Regime | `tip_distance` (µm) | 5.78 | 3.9053 (`R11`) | **32.43%** | 3.6247 (`R11`) | 3.6391 (`R11`) |
| Worst Regime | `layer_error` (µm) | 4.90 | 3.9117 (`R06`) | **20.17%** | **6.0285 (`R06`, FAIL)** | **6.0246 (`R06`, FAIL)** |
| Worst Regime | `hold_error` (µm) | 12.65 | 8.1637 (`R04`) | **35.46%** | **15.2633 (`R02`, FAIL)** | 11.9342 (`R02`) |
| Worst Regime | `deep_excursion` (µm) | 11.12 | 6.4395 (`R12`) | **42.09%** | **18.1345 (`R12`, FAIL)** | **12.9666 (`R12`, FAIL)** |
| Worst Regime | `duration_ratio` | 1.73 | 1.3035 (`R02`) | **24.65%** | 1.2918 (`R02`) | 1.2869 (`R05`) |

All 5 pooled ceilings and all 60 per-regime ceilings achieve `>= 20.17%` fair oracle headroom while rejecting all 5 wrong controls (including two strong classical/alpha-beta baselines).
