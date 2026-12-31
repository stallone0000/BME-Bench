# Role B Independent Verification Report — `bme-252-iclr-care3r-contact-aware-feed-for`

## 1. Pre-Check: Blind Independence, Anonymity & Authenticity

- **Strict Blind Construction**: Designed, implemented, and tested the complete hidden verifier (`phantom_gen.py`, `evaluate.py`, `test.sh`) and 4 initial wrong controls strictly from `instruction.md`, `task.toml`, `environment/**`, and `PUBLIC-HANDOFF.md` before inspecting `solution/` or Role A's authoring records.
- **Day-1 Anonymity & Provenance Hygiene**: Audited `instruction.md`, `task.toml`, `environment/**`, and our final `tests/**` via regex scan — zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Docker Base & User Compliance**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default root user, sets 2-thread BLAS/OMP/Torch caps, and copies only public Python modules and `CONTRACT.md`.
- **Real-BME-Systems Authenticity**: Verified `environment/prepare.py` directly preserves the authentic upstream endoscopic contact-clearance triangulation subsystem (`bilinear`, `unproject`, masked two-ring SVD tissue plane fit, ray-plane intersection, law-of-cosines discriminant, root feasibility, and conditioned weighted median from `care3r/data/prepare_esd_contact.py`), adapted to a calibrated `(80, 96)` CPU crop with zero loss of geometric fidelity.
- **Contract Consistency**: Confirmed all coordinate conventions, bilinear occupancy rules, SVD plane orientation, gap sign/projection formula, metric definitions, and per-frame bounds in `CONTRACT.md` are unambiguous and mutually consistent.

---

## 2. Independent Hidden Verifier Architecture (`tasks/bme-252-iclr-care3r-contact-aware-feed-for/tests/`)

Harbor 0.28.0 copies `tests/` into `/tests/` inside the `main` container after agent exit and executes `/tests/test.sh`.

- **`tests/test.sh`**: Creates `/logs/verifier`, cleans up temporary files via `trap cleanup EXIT`, enforces 2-thread limits (`OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `TORCH_NUM_THREADS=2`), runs `python3 -I /tests/evaluate.py`, and guarantees valid `results.json` and `reward.txt` even on candidate crash/timeout.
- **`tests/phantom_gen.py`**: Independent deterministic generator (`base_seed=20261231`, `np.random.default_rng`) synthesizing **12 distinct adversarial clinical/physical regimes × 14 clips/regime = 168 clips** (`T = 64` frames at 25 Hz, `10,752` scored frames), with:
  - Smooth world-frame quadratic tissue patches transformed algebraically into moving tip-centered `(x, y)` coordinates,
  - Independent blade trajectory, tapered rasterized mask (`s_mask_start in [0, 0.03]`), unknown per-clip exponential tip bend `lam in [0.095, 0.155]` with positive/negative bend amplitudes `A(t)`,
  - Repeated touch/lift/return clearance trajectories with exact `0.0` contacts, rich `(0, 0.5]` near-hover frames, sharp touch/release velocity kinks, and `>= 1.5 mm` clearances in every clip,
  - Per-frame random permutation of the 8 tissue landmark columns (strictly testing non-identity across frames),
  - Separate smooth drifting axial offset on the surgical knife, distal stereo depth loss, moving patchy tissue mismatches, sparse pixel faults, correlated smooth + frame-level tissue offset/tilt errors, drifting side-camera scale with noisy gauge, gross range outliers, and contiguous side-camera outages.
- **`tests/evaluate.py`**: Independent float64 verifier checking **83 mandatory cases**:
  - **Integrity & Anti-Bypass (5 checks)**: Byte-for-byte SHA-256 check on the 4,581-byte fixed prefix of `/workspace/prepare.py`, anti-monkey-patch check confirming fixed functions (`bilinear`, `unproject`, `distance_targets`, `reconstruct`) originate inside lines `< 119` of `prepare.py`, dynamic call-count instrumentation verifying `prepare.reconstruct` executes `prepare.restore` (1×), `prepare.distance_targets` (64×), and `fusion.profile` (1×) per clip, zero stdout emission, read-only input immutability (SHA-256 before/after), and determinism + statelessness under swapped clip ordering (`max_abs_diff <= 1e-9`).
  - **Per-Frame Physical & Safety Bounds (12 regime checks across 10,752 frames)**: `b0 in [15, 60]`, `|b1..b5| <= 10`, `z_k in [10, 65]`, `|z_{k+1} - z_k| <= 4`, `projection >= 0.35`, `gap in [-1e-7, 6.0]`, exact contact `gap <= 1.04 mm`, and `clean_gap >= 1.5 -> gap > 0.5 mm`, evaluated by an independent float64 SVD ring-plane implementation.
  - **Quantitative SLAs (65 checks)**: All 5 pooled ceilings and all `12 × 5 = 60` per-regime ceilings from `CONTRACT.md`.
  - **Resource Budget (1 check)**: Peak RSS (`VmHWM`) `<= 3072 MiB`.

### 12 Adversarial Hidden Regimes

| Regime | Physical / Clinical Stress |
|---|---|
| `R01_nominal_touch_lift` | Nominal ESD dissection with repeated touch/lift cycles and mixed stereo/side noise |
| `R02_steep_tilt_ambiguity` | Steep tissue slopes (26–42°) creating severe two-root (`+` vs `-`) side-camera ambiguity near contact |
| `R03_strong_curvature_dome` | Strong quadratic mucosal dome/saddle curvature penalizing planar tissue models |
| `R04_contiguous_side_outage` | Two extended contiguous side-camera outages (6–8 frames each) spanning contact/hover transitions |
| `R05_gauge_drift_and_noise` | Large drifting side-camera scale with noisy gauge readings and outages |
| `R06_gross_range_corruptions` | 20% gross range outliers + per-frame landmark index permutations |
| `R07_instrument_offset_drift` | Large independent drifting axial stereo offset on the surgical knife (`1.2–1.8 mm`) |
| `R08_severe_distal_loss` | Strong positive/negative exponential tip bend with 42% distal depth loss (`s < 0.15–0.24`) |
| `R09_tissue_patchy_and_correlated` | Heavy moving patchy tissue mismatches (4–6 blobs), 25% dropout, and correlated offset/tilt drift |
| `R10_heavy_occlusion_and_second_tool` | Second surgical instrument (`mask==2`) and ignored corners (`mask==10`) occluding tissue and landmarks |
| `R11_rapid_kinks_and_bounces` | Rapid repeated touch-and-release cycles with sharp velocity kinks |
| `R12_combined_adversarial_stress` | Multi-hazard combined stress across tilt, curvature, drift, distal loss, outages, and second-tool occlusion |

---

## 3. Discrimination Control Matrix (5 Independent Wrong Controls)

All 5 private wrong controls (stored outside `tasks/` in `authoring/.../b-controls/`) were executed against the frozen hidden verifier inside `bmebench-base-physics-robotics:arm64` (`--rm --cpus=2`, 2-thread limits):

| Candidate / Control | Reward | Pass / Total | Near (≤0.079) | Far (≤0.071) | Shape (≤0.048) | Normal (≤0.650) | Motion (≤0.061) | Failed Families | Runtime (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Oracle (Harbor 0.28.0)** | **1.0** | **83 / 83** | **0.05683** | **0.05916** | **0.03907** | **0.51440** | **0.04716** | **0** | **35.87** | **75.54** |
| `ctrl1_nop` (Harbor `nop`) | 0.0 | 6 / 83 | 1.89943 | 1.63833 | 2.80156 | 28.15345 | 1.13329 | 13 / 15 | 28.25 | 48.10 |
| `ctrl2_bypass` (redefines `reconstruct` below marker) | 0.0 | 0 / 2 | — | — | — | — | — | fatal (prefix/redef) | 0.01 | 32.95 |
| `ctrl3_decoupled_naive` (per-frame quad, raw gauge, `+` root `d_perp_frame`, linear raw blade) | 0.0 | 6 / 83 | 2.09739 | 0.40319 | 0.52860 | 0.93755 | 1.11178 | 13 / 15 | 128.54 | 48.54 |
| `ctrl4_strong_competent` (Huber quad + SavGol, smoothed gauge, 2-branch 3D Huber gap, const offset, quadratic blade) | 0.0 | 35 / 83 | 0.13717 | 0.12368 | 0.14047 | 0.57812 | 0.08268 | 13 / 15 | 268.34 | 111.98 |
| `ctrl5_exp_blade_strong` (Huber quad + SavGol, smoothed gauge, 2-branch 3D Cauchy gap, fixed `lam=0.125` exp blade, median-filtered drifting knife offset, SavGol gap) | 0.0 | 49 / 83 | 0.10902 | 0.09411 | 0.08758 | 0.57812 | 0.06806 | 13 / 15 | 178.89 | 112.25 |

Both strong competent baselines (`ctrl4_strong_competent` and `ctrl5_exp_blade_strong`) pass all integrity/determinism/memory checks and `Normal`, yet decisively fail `0.0` overall across **4 competing pooled axes (`Near`, `Far`, `Shape`, `Motion`) and all 12 hidden regimes**.

---

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom

- **Harbor `oracle` job**: `bme-252-iclr-care3r-contact-aware-feed-for-oracle` -> `reward = 1.0`, `0` exceptions, total Harbor wall time `53 s`, verifier runtime `35.873 s` (`16.7×` below `600 s` timeout), peak RSS `75.54 MiB` (`40.7×` below `3072 MiB`).
- **Harbor `nop` job**: `bme-252-iclr-care3r-contact-aware-feed-for-nop` -> `reward = 0.0`, `0` exceptions, total Harbor wall time `49 s`, verifier runtime `28.245 s`.

### Oracle Headroom Table (Every Continuous SLA >= 16.68%)

| Scope | Axis | Ceiling | Oracle | Headroom | Worst Regime |
|---|---|---:|---:|---:|---|
| Pooled | Near (mm) | 0.079 | 0.05683 | **28.07%** | — |
| Pooled | Far (mm) | 0.071 | 0.05916 | **16.68%** | — |
| Pooled | Shape (mm) | 0.048 | 0.03907 | **18.60%** | — |
| Pooled | Normal (deg) | 0.650 | 0.51440 | **20.86%** | — |
| Pooled | Motion (mm/frame) | 0.061 | 0.04716 | **22.69%** | — |
| Worst regime | Near (mm) | 0.099 | 0.06702 | **32.30%** | `R06_gross_range_corruptions` |
| Worst regime | Far (mm) | 0.089 | 0.07084 | **20.41%** | `R04_contiguous_side_outage` |
| Worst regime | Shape (mm) | 0.063 | 0.04986 | **20.86%** | `R12_combined_adversarial_stress` |
| Worst regime | Normal (deg) | 0.710 | 0.56641 | **20.22%** | `R12_combined_adversarial_stress` |
| Worst regime | Motion (mm/frame) | 0.077 | 0.05855 | **23.96%** | `R12_combined_adversarial_stress` |

### Harbor Oracle Per-Regime Breakdown

| Regime | Near | Far | Shape | Normal | Motion | Max Contact Gap (≤1.04) | Min Clear Gap (>0.5) | Min Proj (≥0.35) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R01_nominal_touch_lift` | 0.05690 | 0.05441 | 0.03851 | 0.49894 | 0.04073 | 0.2925 | 1.4580 | 0.8205 |
| `R02_steep_tilt_ambiguity` | 0.03896 | 0.05084 | 0.03530 | 0.43278 | 0.03928 | 0.1727 | 1.4797 | 0.7108 |
| `R03_strong_curvature_dome` | 0.04926 | 0.06042 | 0.03475 | 0.50590 | 0.04392 | 0.2610 | 1.4617 | 0.6765 |
| `R04_contiguous_side_outage` | 0.05693 | 0.07084 | 0.03255 | 0.53820 | 0.04834 | 0.2384 | 1.4479 | 0.7803 |
| `R05_gauge_drift_and_noise` | 0.06232 | 0.05341 | 0.04193 | 0.49989 | 0.04551 | 0.3487 | 1.3598 | 0.7799 |
| `R06_gross_range_corruptions` | 0.06702 | 0.06475 | 0.04078 | 0.49924 | 0.04942 | 0.3336 | 1.4409 | 0.7674 |
| `R07_instrument_offset_drift` | 0.05910 | 0.06104 | 0.03894 | 0.50777 | 0.04395 | 0.2984 | 1.3770 | 0.7591 |
| `R08_severe_distal_loss` | 0.05914 | 0.05820 | 0.04756 | 0.54882 | 0.04700 | 0.2031 | 1.4939 | 0.7791 |
| `R09_tissue_patchy_and_correlated` | 0.05535 | 0.05714 | 0.03392 | 0.53842 | 0.04537 | 0.2984 | 1.4191 | 0.7778 |
| `R10_heavy_occlusion_and_second_tool` | 0.05936 | 0.06024 | 0.03545 | 0.53996 | 0.04581 | 0.1836 | 1.4277 | 0.8213 |
| `R11_rapid_kinks_and_bounces` | 0.06054 | 0.05904 | 0.03933 | 0.49653 | 0.05804 | 0.2696 | 1.4519 | 0.7454 |
| `R12_combined_adversarial_stress` | 0.05706 | 0.05955 | 0.04986 | 0.56641 | 0.05855 | 0.2451 | 1.4284 | 0.6738 |

---

## 5. Verdict

**`ready_for_c`**: The task is authentic to the real upstream biomedical geometry pipeline, strictly anonymous, verified by a completely independent 12-regime / 168-clip hidden verifier with anti-bypass and determinism gates, passes native Harbor 0.28.0 `oracle = 1.0` (`35.87 s`, `>= 16.68%` headroom on every continuous SLA) and `nop = 0.0` with `0` exceptions, and decisively rejects all 5 independent wrong controls including two strong competent baselines.
