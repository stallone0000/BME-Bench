# Role B Blind Independent Verification Report — `bme-280-medicalphysi-quantification-of-hea`

## 1. Pre-Check & Real-BME-Systems Audit
- **Blind Independence**: All hidden verifier files (`tests/test.sh`, `tests/grader.py`, `tests/generator.py`, `tests/ref_metrics.py`) were designed, implemented, calibrated, and frozen strictly from agent-visible files (`instruction.md`, `task.toml`, `environment/**`, `PUBLIC-HANDOFF.md`) without reading `solution/` or any Role A authoring internals.
- **Day-1 Anonymity & Zero Provenance Leaks**: Scanned `instruction.md`, `task.toml`, `environment/**` (excluding unmodified GPLv3 `LICENSE.txt`), and all new `tests/**` files. Zero leaks of paper titles, authors, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs.
- **Container & Base Image**: `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default `root` user, and sets `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.
- **Real-BME-Systems Authenticity**: Authentic adaptive radiotherapy geometry & longitudinal tracking pipeline. Upstream GPLv3 functions in `helpers.py` (`get_contour_z_spacing`, `trim_contours_to_match_z`, `get_min_mandible_slice`, `trim_contours_to_match_zs_neck`, `get_dist_mask_body`, `get_distances_of_points_from_cloud`, `get_distances_from_contours`, `measure`) and `get_slopes.py` (`get_domain_from_keys`, `get_patient_slope_for_num_fx`) compute clinical PTV clearance, 8-sector thermoplastic mask looseness gap, neck cross-sectional area percentage change, and longitudinal area trend directly from recovered planning-frame skin contours.
- **Contract Clarity**: `CONTRACT.md` is unambiguous and matches `environment/helpers.py`, `environment/pipeline.py`, and `environment/get_slopes.py` (`ref_metrics.features` matches `pipeline.features` to `0.00e+00` max absolute difference across test phantoms).

## 2. Independent Hidden Verifier Architecture (`tasks/bme-280-medicalphysi-quantification-of-hea/tests/`)
- **Files**:
  - `tests/test.sh`: Executable entrypoint (`mkdir -p /logs/verifier`, `trap cleanup EXIT`, CPU thread env pinning, crash-safe fallback writing `results.json` and `reward.txt`).
  - `tests/ref_metrics.py`: Verifier-owned copy of the fixed measurement logic and SHA-256 verification (`9763bd467ccd0f0a5d2568e11e80107c299b40092fb53215b9c073ed4f1a69bf`, 3951 bytes) of starter `helpers.py`.
  - `tests/generator.py`: Independent 12-regime forward CBCT simulator (`BASE_SEED = 73910000`) implementing exact ray-polygon intersection after residual xy setup translation (`|dx|, |dy| <= 2.5 mm`), non-interpenetrating yielding thermoplastic shell (`r_shell_in = max(mask + shell_off, r_scan)`), exact Gaussian PSF convolution (`erfc`), smooth local gain/shading/plastic/blur variations, multi-frequency concentric ring artifacts as a function of absolute scanner radius `s = plan + offset`, localized oscillatory streaks, ~100 HU noise, correlated bony landmark outliers, missing sectors & scattered NaN rays, plus 4 dedicated boundary stress cases.
  - `tests/grader.py`: Isolated suffix-only worker runner (`PYTHONPATH=$TMPDIR`, `cwd=$TMPDIR`, excluding `/workspace` and `/tests`), read-only NumPy inputs (`writeable = False`), pre/post bytecode anti-monkey-patch check on all 10 upstream functions, bit-for-bit determinism & zero-statefulness replay check, peak RSS monitoring (`<= 3072 MiB`), and full 12-regime × 12-course (144 courses) + 4 boundary course evaluation (30 gated verifier cases total).

### Hidden Regimes (12 Regimes × 12 Courses = 144 Courses + 4 Boundary Cases)
1. `R01_baseline_diffuse`: Gradual diffuse tissue loss, mild posture motion, moderate concentric rings, nominal mask gap.
2. `R02_tight_contact_shell`: Tight mask (`0.4–1.5 mm`) + transient swelling producing extensive skin-shell contact and high plastic contrast.
3. `R03_severe_concentric_rings`: Strong 4–6 frequency superposed absolute-radius concentric rings (`210–310 HU` RMS, peaks comparable to polymer signal).
4. `R04_focal_deep_regression`: Narrow localized nodal regression (`5.5–8.8 mm` focal + diffuse, up to `10.8 mm` inward) inducing PTV protrusion (`C(Y) < 0`).
5. `R05_large_setup_and_bone_outliers`: Large xy setup shifts (`1.35–2.45 mm/axis`) on highly elliptical necks + 6–8/24 correlated bone landmark outliers (`3.5–6.0 mm` bias).
6. `R06_heavy_missing_fov`: Wide truncated-FOV missing sectors (1–2 wedges of 4–7 angles) + 4.5% scattered missing rays.
7. `R07_oscillatory_streaks_and_shading`: Frequent localized oscillatory streaks (`260–440 HU`) + elevated gain/shading drift.
8. `R08_high_blur_low_snr`: Broad radial PSF (`sigma = 1.15–1.38 mm`) + elevated noise (`105–122 HU`).
9. `R09_transient_swelling_reversal`: Non-monotonic early swelling (`+2.8–4.8 mm`) followed by late shrinkage + pronounced scan-specific posture shifts.
10. `R10_variable_plastic_and_thick_shell`: Thick shell (`2.2–2.8 mm`), heterogeneous `plastic` (`0.45–0.82`, local uncertainty `0.075`), and larger smooth shell-seating offsets.
11. `R11_combined_contact_rings_focal`: Simultaneous strong concentric rings, tight contact shell, narrow focal regression, streaks, and large setup shifts.
12. `R12_extreme_grid_and_multi_stress`: Full `(Z=16..22, A=64..88)` grid sweep under combined rings, missing sectors, focal/diffuse shrinkage, swelling, and correlated bone outliers.
- Plus `boundary_and_edge_cases` (`B01_min_grid_zero_shift`, `B02_max_grid_max_shift`, `B03_deep_protrusion_focal`, `B04_tight_contact_rings_stress`) and `integrity_and_interface` (starter prefix hash, suffix nonempty, isolated import & anti-monkey-patch, determinism & statelessness, memory budget, suite completion).

## 3. Private Wrong-Control Discrimination Matrix (`authoring/.../b-controls/`)
All 5 private wrong controls were evaluated inside Docker (`--rm --cpus=2`, pinned 2 threads) against the frozen hidden verifier and cleanly scored **`0.0`** with zero grader crashes:

| Control | Description | Pass / Total | Reward | Pooled Skin (<=0.172) | Pooled Detail (<=0.068) | Pooled Target (<=0.179) | Pooled Mask (<=0.172) | Pooled Area (<=0.188) | Pooled Trend (<=0.188) | Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `control1_nop` | Untouched starter workspace | 1 / 2 | **0.0** | — | — | — | — | — | — | Fails `integrity_suffix_nonempty` |
| `control2a_standalone_bypass` | Imports external `/workspace/_bypass_ext.py` | 3 / 5 | **0.0** | — | — | — | — | — | — | Blocked by isolated suffix-only worker (`ModuleNotFoundError`) |
| `control2b_monkeypatch` | Redefines `helpers.measure` in suffix | 3 / 5 | **0.0** | — | — | — | — | — | — | Blocked by upstream bytecode check (`RuntimeError`) |
| `control3_decoupled_naive` | -500 HU threshold + mean bone + linear shift + 1D smooth | 8 / 30 | **0.0** | 1.5267 | 0.3935 | 1.4783 | 2.4478 | 3.2964 | 3.0997 | Fails 12/12 regimes, 6/6 pooled, 3/4 boundary, `max|D|=18.33 mm` |
| `control4_strong_competent_baseline` | Bug-free robust IRLS bone + shell-aware Huber Gauss-Newton + exact inverse ray-polygon + ST inpainting (omits absolute-radius ring separation) | 12 / 30 | **0.0** | 0.3322 | 0.1756 | 0.3256 | 0.4553 | 0.2620 | 0.2800 | Fails **12/12 regimes** and **6/6 pooled SLAs** |

## 4. Native Harbor 0.28.0 Double Baseline Verification
Executed via native `harbor run -e docker`:
- **`oracle` job** (`bme-280-medicalphysi-quantification-of-hea-oracle`):
  - **Reward**: **`1.0`** (`30 / 30` cases passed, `0` Harbor exceptions)
  - **Verifier runtime**: **`25.567 s`** (`verifier.timeout_sec = 600.0 s` = **23.5×** oracle verify time, exceeding `>= 4×`)
  - **Peak worker RSS**: **`204.77 MiB`** (`<= 3072 MiB` budget)
- **`nop` job** (`bme-280-medicalphysi-quantification-of-hea-nop`):
  - **Reward**: **`0.0`** (`1 / 2` cases passed, `0` Harbor exceptions)

### Oracle vs Strong Baseline vs Contract Limits & Headroom
| Metric | Contract Pooled Limit | Oracle (Harbor) | Oracle Pooled Headroom | Worst Regime Oracle (vs Regime Limit) | Worst Regime Headroom | Strong Competent Baseline |
|---|---:|---:|---:|---:|---:|---:|
| Skin (mm) | 0.172 | **0.0979** | 43.09% | 0.1258 (`R02`, lim 0.202) | 37.73% | 0.3322 (FAIL) |
| Detail (mm) | 0.068 | **0.0393** | 42.25% | 0.0483 (`R11`, lim 0.084) | 42.49% | 0.1756 (FAIL) |
| Target (mm) | 0.179 | **0.1005** | 43.85% | 0.1319 (`R02`, lim 0.209) | 36.91% | 0.3256 (FAIL) |
| Mask (mm) | 0.172 | **0.1123** | 34.71% | 0.1528 (`R11`, lim 0.204) | 25.08% | 0.4553 (FAIL) |
| Area (pp) | 0.188 | **0.1331** | 29.20% | 0.1719 (`R02`, lim 0.220) | **21.87%** | 0.2620 (FAIL) |
| Trend (pp) | 0.188 | **0.1142** | 39.26% | 0.1671 (`R10`, lim 0.260) | 35.72% | 0.2800 (FAIL) |
| Max `|D|` (mm) | 4.500 | **1.3987** | 68.92% | — | — | 4.0305 |
| Max Protrusion Underestimate (mm) | 3.500 | **1.3987** | 60.04% | — | — | 1.9483 |

## 5. Hygiene & Readiness Verdict
- Manual verification Docker image `bmebench-b-bme-280-medicalphysi-quantification-of-hea:verify` removed; zero orphaned containers remain.
- All private wrong-control artifacts remain strictly inside `authoring/bme-280-medicalphysi-quantification-of-hea/b-controls/`.
- **Status**: **`ready_for_c`**.
