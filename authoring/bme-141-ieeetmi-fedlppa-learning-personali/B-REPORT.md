# Role B Verification Report — `bme-141-ieeetmi-fedlppa-learning-personali`

## 1. Blind Pre-Check & Authenticity Audit
- **Day-1 Anonymity & Provenance Hygiene**: Verified all agent-visible files (`instruction.md`, `task.toml`, `environment/Dockerfile`, `environment/CONTRACT.md`, `environment/context.py`, `environment/decoder.py`, `environment/smoke.py`) against SHA-256 digests in `PUBLIC-HANDOFF.md` and scanned for paper titles, author names, venues, DOIs, repository links, local usernames/hostnames, and internal paths. Zero leaks found in either `environment/` or our independent `tests/`.
- **Container & Base Image**: `environment/Dockerfile` uses `bmebench-base-imaging-gpu:arm64`, keeps default root user, sets single-threaded numerical env vars (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and runs deterministically offline on CPU (`gpus = 0`).
- **Real-BME-Systems Authenticity**: Confirmed genuine biomedical imaging & federated personalization system grounded in the upstream dual-head attention/personalization operators (`ConvBlock`, `SpatialAttentionBlock`, `ChannelAttentionBlock`, `AffinityAttention`, prompt-similarity `broadcast`, `personalize`, `proposal`). Contract `CONTRACT.md` is mathematically unambiguous, with strictly convex box-constrained calibration objective `F(G)` and exact geometric, weak-label, and quantitative scoring definitions.

## 2. Independent Hidden Verifier Architecture (`tests/`)
Implemented from scratch strictly from `CONTRACT.md` before inspecting `solution/`:
- `tests/test.sh`: Harbor 0.28.0 main-container entrypoint (`chmod +x`), enforces single-threaded CPU execution, manages temporary cleanup via `trap cleanup EXIT`, handles candidate crashes cleanly, and writes `/logs/verifier/results.json` and `/logs/verifier/reward.txt`.
- `tests/hidden_gen.py`: Deterministic generator for 12 adversarial clinical/physical acquisition regimes (2 independent 5-site federations × 8 eyes/site = 80 eyes/regime, 960 scored eyes across 120 site batches) plus 4 targeted boundary/invariant stress cases, calling `context.features` and `context.broadcast` freshly.
- `tests/verify.py`: Evaluates 8 verification families (51 mandatory checks total), passing read-only input arrays (`flags.writeable = False`) to `calibrate(case)` and `refine(case, W)`:
  - `F1_integrity_interface` (3 checks): byte-identical `context.py` SHA-256, `decoder.py` presence, callable `calibrate`/`refine` returning finite `float64` `np.ndarray`s.
  - `F2_boundary_invariants` (4 checks): small non-standard shape `(N=1, A=16, R=32)`, minimal single-observation `L=1` with active `[0, 1]` gate bounds, degenerate `local == remote` with exact `0.5` pseudo-label tie-break (`W* = 0.60`), and tight bracketing weak labels with active `2.0 px` nesting floor and `[1, R-1]` edge bounds.
  - `F3_determinism_statelessness` (2 checks): exact repeatability (`<= 1e-11`) after serving an intervening different site batch, and eye-permutation equivariance.
  - `F4_calibration_kkt` (12 checks): gate bounds `W in [0, 1]` and projected-gradient KKT residual `max |W - clip(W - grad F(W), 0, 1)| <= 1e-5` across all 120 scored batches.
  - `F5_hard_geometry` (12 checks): `1 <= P <= R-1`, `P_disc >= P_cup + 2.0`, `P >= r + 0.05` on interior marks, `P <= r - 0.05` on exterior marks (tolerance `1e-8`) across all 120 scored batches.
  - `F6_regime_accuracy` (12 checks): all 5 per-regime SLA ceilings checked independently across 12 distinct clinical/physical regimes:
    1. `R01_baseline_clean` (baseline multicenter)
    2. `R02_peripapillary_crescent` (bright peripapillary crescent ~4 px outside disc)
    3. `R03_sector_attenuation` (severe angular illumination attenuation wedge)
    4. `R04_vessel_spectral_mix` (heavy dark curved vessels + ill-conditioned 3×3 mixing `cond 5.0–7.2`)
    5. `R05_high_defocus_blur` (wide optical PSF blur `sigma = 1.95, 2.45`)
    6. `R06_background_drift_texture` (strong smooth 2D additive fields + correlated texture)
    7. `R07_registration_distortion` (large shared 1st/2nd-harmonic scanner shift + unequal blur)
    8. `R08_glaucomatous_cup_notch` (focal cup notches + thin neuroretinal rim near 2.0 px floor)
    9. `R09_sparse_points_bad_remote` (sparse point labels + heavily drifted remote broadcast)
    10. `R10_strokes_bad_local` (partial stroke labels + corrupted disagreeing local heads)
    11. `R11_crescent_plus_attenuation` (compound crescent + overlapping sector attenuation)
    12. `R12_full_multicenter_stress` (compound ill-conditioned mixing + vessels + crescent + blur + distortion + thin rim/notches)
  - `F7_pooled_sla` (5 checks): pooled unweighted mean across all 12 regimes and worst-regime maximum against `CONTRACT.md` ceilings.
  - `F8_resource_budget` (1 check): peak RSS (`VmHWM` / `ru_maxrss`) `<= 3 GiB`.

## 3. Wrong-Control Discrimination Matrix (`authoring/.../b-controls/`)
All 5 independent wrong controls (4 mandatory + 1 additional per-eye 2D coupled stress control) fail with `reward = 0.0`:

| Control | Description | Pass / Total | Reward | Pooled Disc Dice (`<=0.00240`) | Pooled Cup Dice (`<=0.00465`) | Pooled Tail (`<=0.225`) | Pooled Rim (`<=0.120`) | Pooled Disp (`<=1.685`) | Key Failed Families |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctrl1_nop` | Untouched starter workspace | 7 / 51 | `0.0` | 0.03207 | 0.04898 | 2.4620 | 1.0777 | 0.0000 | F2 (4/4), F4 (12/12), F5 (12/12), F6 (12/12), F7 (4/5) |
| `ctrl2_bypass` | Constant `W=0.6`, ignores `mixing` & calibration, raw channel threshold | 7 / 51 | `0.0` | 0.01409 | 0.04394 | 2.3586 | 1.5343 | 1.8523 | F2 (3/4), F4 (12/12), F5 (12/12), F6 (12/12), F7 (5/5) |
| `ctrl3_decoupled_naive` | Exact `calibrate` + unmix + radial gradient peak + boxcar smooth + constraint projection | 36 / 51 | `0.0` | 0.00349 | 0.00675 | 0.3441 | 0.2343 | 1.3190 | F6 (11/12 regimes), F7 (4/5 SLAs) |
| `ctrl4_strong_baseline` | Exact `calibrate` + unmix + per-ray erf/linear-bg Gauss-Newton + circular Tikhonov + exact constraint projection (no crescent/gain/cross-eye coupling) | 36 / 51 | `0.0` | 0.00359 | 0.00561 | 0.3081 | 0.2028 | 1.3170 | F6 (11/12 regimes), F7 (4/5 SLAs: Disc -49.7%, Cup -20.6%, Tail -36.9%, Rim -69.0%) |
| `blind_ref_solver` (Control 5) | Exact `calibrate` + unmix + 2D smooth gain/field/crescent + per-eye coupled Gauss-Newton + exact constraint projection (no cross-eye site-feature/shared-registration pooling) | 43 / 51 | `0.0` | 0.00242 | 0.00449 | 0.2478 | 0.1576 | 1.3092 | F6 (5/12 regimes), F7 (3/5 SLAs: Disc -0.65%, Tail -10.1%, Rim -31.3%) |

## 4. Native Harbor 0.28.0 Double Baseline & Oracle Headroom
Executed via native `harbor run -e docker`:
- **Harbor `oracle`**: `reward.txt = 1.0`, `51 / 51` checks passed, `0` Harbor exceptions, verifier elapsed time `14.49 s` (`verifier.timeout_sec = 600.0 s` gives `41.4x` safety margin), peak RSS `597.85 MiB` (`<= 3072 MiB`).
- **Harbor `nop`**: `reward.txt = 0.0`, `7 / 51` checks passed (`44` failed), `0` Harbor exceptions, verifier elapsed time `3.81 s`.

| Metric | Oracle Pooled | Pooled Limit | Pooled Headroom | Oracle Worst Regime | Regime Limit | Regime Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Disc Dice loss | 0.00184 | 0.00240 | **+23.39%** | 0.00230 (`R11`) | 0.00312 | **+26.34%** |
| Cup Dice loss | 0.00294 | 0.00465 | **+36.75%** | 0.00355 (`R07`) | 0.00673 | **+47.22%** |
| Boundary tail (px) | 0.15416 | 0.22500 | **+31.48%** | 0.18116 (`R11`) | 0.30100 | **+39.81%** |
| Rim error (px) | 0.08664 | 0.12000 | **+27.80%** | 0.09910 (`R11`) | 0.16000 | **+38.06%** |
| Displacement (px) | 1.30487 | 1.68500 | **+22.56%** | 1.41984 (`R07`) | 1.76000 | **+19.33%** |

## 5. Verdict
`ready_for_c`: Independent blind verifier passes Harbor `oracle = 1.0` with `>= 19%` headroom on every pooled and per-regime continuous metric, rejects Harbor `nop = 0.0` and all 5 independent wrong controls (including strong classical and per-eye 2D baselines), and meets all runtime, memory, and Docker hygiene requirements.
