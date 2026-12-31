# Role C Independent Engineering, Real-Systems & Anonymity Audit Report — `bme-280-medicalphysi-quantification-of-hea` (Round 1)

- **Task ID**: `bme-280-medicalphysi-quantification-of-hea`
- **Theme / Stack**: `T10_TDST` / `physics-robotics` (ARM64 CPU-only)
- **Round**: 1
- **Audit Verdict**: **`ready_for_luna`**
- **Audit Score**: **96 / 100**
- **Defects Found**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper + Official Repo Verification (Iron Law #1)

| Check | Status | Evidence |
|---|---|---|
| Publication Year `in (2025, 2026)` | **PASS** | `seed_spec.json` (`pub_year: 2026`, DOI `10.1002/acm2.70465`, *Journal of Applied Clinical Medical Physics* 27(1), e70465; 2025 arXiv preprint `2507.13630v1`). |
| `paper.pdf` Valid PDF on Disk | **PASS** | `authoring/.../paper.pdf` resolves to a valid 26-page PDF 1.7 document matching title and authors. |
| `paper.txt` `>= 14,000` chars | **PASS** | `authoring/.../paper.txt` exists on disk with **77,777 bytes** (`>= 14,000`). |
| `PROVENANCE.md` Section-to-Repo Mapping | **PASS** | Maps paper sections II.C, II.C.1, II.D.1–6, II.E.1–2, II.F, III, IV, Fig 2A–B, Fig 4, Table 1, and Tables D–F concretely to upstream `scripts/treatment_mask_contouring.py`, `scripts/helpers.py`, `scripts/pipeline_body_3D_distances.py`, `scripts/pipeline_treatment_mask_distances.py`, `scripts/pipeline_PTV_distances.py`, `scripts/pipeline_neck_volume_area.py`, and `scripts/get_slopes.py`, and clearly documents Round 1 benchmark extensions. |
| `upstream-repo/` Exact `head_sha` | **PASS** | `git -C authoring/.../upstream-repo rev-parse HEAD` = `0a713611d45b26b6a870a9d952e42c3a951edaa7`, matching `seed_spec.json` and `PROVENANCE.md`. |
| Substantive Upstream Source Integration on Critical Path | **PASS** | `environment/helpers.py` embeds 7 upstream GPL-3.0 functions (`get_contour_z_spacing`, `trim_contours_to_match_z`, `get_min_mandible_slice`, `trim_contours_to_match_zs_neck`, `get_dist_mask_body`, `get_distances_of_points_from_cloud`, `get_distances_from_contours`) adapted to polar contour arrays, and `environment/get_slopes.py` embeds upstream `get_domain_from_keys` and `get_patient_slope_for_num_fx`. Starter byte integrity + bytecode/signature integrity are strictly enforced in `tests/run_verifier.py` and `tests/isolated_worker.py` (`control2a_standalone_bypass == 0.0`, `control2b_monkeypatch_bypass == 0.0`), and independent scoring cross-checks to `8.882e-16` against upstream functions. |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Check

| Check | Status | Evidence |
|---|---|---|
| Paper/Author/Venue/DOI/arXiv/Repo URL Leaks | **PASS** | Case-insensitive recursive regex scan across all files under `tasks/bme-280-medicalphysi-quantification-of-hea/` returned **0 matches** for authors, paper title, journal/venue, DOI, arXiv/bioRxiv IDs, GitHub/GitLab URLs, or institutions. Non-license URL scan returned `ZERO_NON_LICENSE_URLS` (only standard unmodified FSF GPL-3.0 boilerplate in `environment/LICENSE.txt`). |
| Local Usernames / Hostnames / Internal Paths / Mirrors | **PASS** | **0 matches** for `zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, `pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`. |
| Symlinks / Archives / Extra Files | **PASS** | **0 symlinks** and **0 archives** in `tasks/bme-280-medicalphysi-quantification-of-hea/`. All 10 task file SHA-256 digests match `PUBLIC-HANDOFF.md`, and `tests/starter_{helpers,pipeline,get_slopes}.py` are byte-identical to `environment/{helpers,pipeline,get_slopes}.py`. |
| `task.toml` Compliance | **PASS** | `author_name = "BME-Bench"`, `category = "T10_TDST"`, `difficulty = "hard"`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`, `verifier.timeout_sec = 1140.0`, `agent.timeout_sec = 3600.0`, and **no `[verifier.environment]`** block. |

---

## 3. Real-BME-Systems Authenticity Gate

- **Authentic Biomedical Engineering Physics/Imaging Computation**: The task models causal longitudinal adaptive radiotherapy neck contour tracking from serial cone-beam CT (CBCT) polar radial profiles. Each visit requires single-scan causal surface recovery in planning coordinates before future scans arrive, jointly resolving:
  1. Slice-dependent affine-z bending and yaw twist setup motion (`dx(z), dy(z), phi(z)`) from 24 noisy bony landmarks with correlated multi-mm outlier mismatches, plus exact non-linear ray–polygon back-projection.
  2. Eccentric, affinely z-tilted CBCT reconstruction-axis concentric ring artifacts (3–4 superposed frequencies, 210–305 HU RMS) drifting independently of patient pose between acquisitions.
  3. Yielding perforated thermoplastic mask contact coupled with finite Gaussian PSF blurring, local HU gain/shading, localized oscillatory streaks, and ~100 HU noise.
  4. Missing FOV sectors and scattered ray dropouts under multi-mechanism anatomical evolution (diffuse weight loss, sharp focal nodal regression causing bilateral PTV protrusion, transient edema swelling, and scan-specific sway).
  5. Downstream radiotherapy metrics grounded in the upstream pipeline: 3D signed bilateral PTV clearance with missed-protrusion tail penalty, 8-sector nominal mask-to-skin maximum gap, mandible-referenced enclosed neck polygon area change, and prefix least-squares longitudinal area trend from fraction 5 onward.
- **Container & Runtime Budget**:
  - `environment/Dockerfile` uses authorized `bmebench-base-physics-robotics:arm64`, keeps default root user, sets thread caps (`OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`), runs 100% offline on CPU, and stays well within RAM budget (**200.52 MiB** peak worker RSS vs `<= 3072 MiB` cap).

---

## 4. Anti-Shortcut, Fairness & Discrimination Audit

- **Not Self-Fuzzable / No Recipe Leak**: `CONTRACT.md` defines the geometry, streaming protocol, physical forward context (statistical descriptions only), exact metric formulas, and acceptance thresholds without leaking solver recipes (no RANSAC/IRLS, circular-array beamforming, contact-vs-gap Gauss-Newton deblending, or biharmonic regularization hints).
- **100% Fairness & Headroom**: Every tested requirement, coordinate convention, hard invariant, metric formula, and threshold in `tests/` matches `instruction.md` + `environment/CONTRACT.md` exactly. Oracle headroom exceeds the `>= 15%` requirement on every single axis (pooled: **+23.84% to +48.78%**; worst regime: **+16.61% to +45.06%**). Zero flaky wall-clock microbenchmarks (`elapsed = 109.23 s` vs `1080 s` suite budget and `1140 s` verifier timeout = `10.44x` margin).
- **Discrimination Controls (`authoring/.../b-controls/results/`)**: Verified on disk:
  - `control1_nop`: **0.0** (0/1, rejected at empty-suffix integrity check)
  - `control2a_standalone_bypass`: **0.0** (1/2, fails in isolated temp dir)
  - `control2b_monkeypatch_bypass`: **0.0** (1/2, fails pre-run bytecode integrity check)
  - `control3_decoupled_naive`: **0.0** (8/50, fails all 6 regimes and all 6 pooled axes)
  - `control4_strong_competent_baseline`: **0.0** (28/50; genuine classical pipeline with 6-DOF RANSAC+IRLS affine-z pose, 2D mid-slab eccentric ring removal, fixed-mask PSF deblending, exact inverse polygon registration, and causal EWMA smoothing — passes all 8 interface/edge/determinism/budget checks, fails all 6 hidden regimes and 4/6 pooled axes: `skin=0.3641`, `detail=0.0617`, `target=0.2710`, `mask=0.1721`)
  - `control5_r0_winner` (Round 0 `gpt-6.2-sol medium` winning strategy): **0.0** (8/50; fails all 6 hidden regimes and all 6 pooled axes: `skin=1.2648`, `detail=0.2108`, `target=0.8876`, `mask=0.6937`, `area=0.4293`, `trend=0.4341`)
- **`solution/solve.sh` Cleanliness**: Pure `numpy`/`scipy`/`numba` appended to `/workspace/helpers.py`; zero `/tests/` reads, zero I/O/subprocesses, zero global mutable state (`np.random.default_rng(405)` re-seeded per call; exact `0.0` determinism diff across intervening courses).

---

## 5. Verified Role B Native Harbor 0.28.0 Receipts

Verified directly from `/data/shared/benchmarks/bme-bench/synth/b-verify-jobs/`:
- **Freshness & Checksum Match**: All task files were finalized by `2026-12-31 18:25:11 +08:00` (`10:25:11Z`), prior to both Harbor runs (`10:32:26Z–10:35:12Z`). Both trials share identical `task_checksum`: `d9850cea284e4e7a7b42f12deb1d4327a92e0cbd40277fb248da26f292932cc5`.
- **Oracle Trial (`bme-280-medicalphysi-quantificat__aJskGsW`)**:
  - `verifier/reward.txt` = **`1.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: **`50 / 50`** checks passed across all 6 hidden regimes (288 courses = 1440 scans) + 4 edge courses + 1 determinism repeat (25 scans) = **1465 scan calls**; `elapsed_sec = 109.23 s`, `max_scan_sec = 1.4306 s`, `peak_rss_mib = 200.52 MiB`, `determinism max_abs_diff = 0.0`, `upstream_metric_equivalence max_diff = 8.882e-16`.
  - Pooled oracle means (headroom): `skin=0.21433 (+25.06%)`, `detail=0.03793 (+23.84%)`, `target=0.17040 (+27.18%)`, `mask=0.09144 (+39.04%)`, `area=0.08809 (+48.78%)`, `trend=0.09170 (+47.30%)`.
  - Worst-regime oracle means (headroom): `skin=0.25683 (+16.61%, shell_contact)`, `detail=0.03994 (+25.35%, combined_stress)`, `target=0.19830 (+23.14%, combined_stress)`, `mask=0.10582 (+34.68%, focal_loss)`, `area=0.10988 (+45.06%, combined_stress)`, `trend=0.12022 (+43.03%, shell_contact)`.
- **Nop Trial (`bme-280-medicalphysi-quantificat__fBuTi5T`)**:
  - `verifier/reward.txt` = **`0.0`**
  - `result.json`: `exception_info: null`, `reward_valid: true`
  - `verifier/results.json`: **`0 / 1`** passed (`submission_starter_integrity`: `empty suffix in /workspace/helpers.py`).

---

## 6. Ground-Truth Spot-Check of Tricky Hidden Assertions (`tests/` vs `CONTRACT.md`)

1. **Signed 3D Bilateral PTV Clearance & Missed-Protrusion Tail (`tests/hidden_metrics.py`)**:
   - Confirmed slice trimming `4:z-4` keeps planes `4..Z-5` inclusive, matching `CONTRACT.md` and upstream `helpers.trim_contours_to_match_z` strict `3*spacing_z` exclusion.
   - Confirmed `|cos θ| > 0.60` bilateral mask, 3D `cKDTree` over all retained skin vertices across all angles, same-ray radial sign (`+1` inside/contact, `-1` if `target > skin`), `M = max(0, min(C(R),0) - min(C(Y),0))`, `Tail` over largest `ceil(N/20)` entries with multiplicity across the full course, and `0.50 mean(E) + 0.35 Tail(E) + 0.15 Tail(M)`. Exact match to `CONTRACT.md`.
2. **Mandible-Referenced Neck Area, 8-Sector Mask Gap & Prefix Slope Trends (`tests/hidden_metrics.py`)**:
   - Confirmed `jaw_i` selection matches `helpers.get_min_mandible_slice`, neck range `3:jaw_i` keeps planes `3..jaw_i-1` inclusive, 8 consecutive `A/8`-angle blocks starting at `j=0` query full-azimuth neck skin `cKDTree`, polygon area uses closed straight-edge shoelace formula, and prefix OLS slope trend `B = F Σ(f - mean(f)) P_f / Σ(f - mean(f))²` includes `(0,0)` across all acquired endpoints `F >= 5`. Independently verified against upstream `helpers.measure` and `get_slopes.get_patient_slope_for_num_fx` to `8.882e-16`.
3. **Physical Forward Bounds & Suite Accounting (`tests/hidden_gen.py` & `tests/run_verifier.py`)**:
   - Confirmed grid bounds `Z in [16, 22]`, `A in {64, 72, 80, 88}`, setup motion strictly within `CONTRACT.md` caps (`|dx0|,|dy0| <= 1.85 mm`, bend `<= 1.85 mm`, `|phi0| <= 0.061 rad`, `|dphi| <= 0.026 rad`), eccentric tilted ring axis (`c0 <= 4.0 mm`, `dc <= 1.65 mm`, periods `3.34–11.86 mm`, RMS `210–305 HU`), 288 scored courses (1440 scans) + 4 edge + 1 exact determinism repeat (25 scans) = **1465 scan calls**, and all 6 pooled/regime acceptance thresholds match `CONTRACT.md` identically.

---

## 7. Final Decision

All mandatory Iron Law, anonymity, real-BME-systems authenticity, anti-shortcut, fairness, Round 1 discrimination (strong competent baseline + Round 0 winner rejection), and native Harbor 0.28.0 receipt checks pass with **0 defects** and **score = 96 / 100**. Approved as **`ready_for_luna`**.
