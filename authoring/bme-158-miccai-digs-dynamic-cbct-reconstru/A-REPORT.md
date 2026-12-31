# Round 4 engineering and calibration report

## What changed

Round 3 resolved the earlier spatial-template leak, but its reference fit left enough error that the upgraded 96-epoch archived solver cleared every limit. This repair adds an independent localization measurement to the synthetic QA phantom. The public contract now defines the two detector frames, exact clock, dropout, truncation and outlier law. One arm gives a single noisy 2D feature observation at a time. There are no simultaneous pairs, 3D reference coordinates, phase labels, tumor labels or held-out observations. The feature readout is an instrument simulation, not a claim about clinical availability. All scans retain the original primary beam, panel physics, tissue motion, hidden numerical targets and six metrics.

The strictly chronological panel estimator performs gauge consensus, lag inversion, defect interpolation, spatial unmixing, dose-history recovery, spectral inversion and overlapping cosine-patch denoising. The offline stage sees the same calibrated panels and signed flex. It obtains initial 3D feature positions by robust projection-plane intersection. Weighted missing-data SVD and a regularized temporal spline projection seed three factors. A first-stage bundle adjustment updates the unknown positions, spatial lattice and temporal coefficients, initially fitting the best observed mode. The remaining modes then resolve shear and faster components. The weak-factor penalties depend only on factor magnitudes, curvature and the scan. No patient direction, anatomical control values or simulation function enters the fit.

The reference ranks a ramp-filtered cone backprojection to initialize 6,200 Gaussian centers. Each scan has 175 joint updates with three measured views per update. Gradients from the supplied CUDA renderer update centers, anisotropic scales, rotations, peak attenuation and both motion grids. The objective includes measured feature estimates, image residuals and a compression barrier. The installer reuses the spatial interpolation scratch stream without retaining subject tensors. Graph capture covers the differentiable material transform and feature optimization. Actual image fitting and independent grading call the native extension. The volume evaluator uses the same FFD with transported covariance and reciprocal determinant density. Independent truth comes from inverse material warping and trilinear cone ray integration.

## Verification

All paths below are relative to `a-controls/r4`. The Docker wrapper records image ID, inputs, times, raw console and verifier JSON. Every manual run limits CPU count and the four numerical thread settings to two. The runtime uses one GPU, disabled networking and a 4096 MiB container. All rewards are binary. The anonymous smoke passed. No Harbor run is implied by these Docker measurements.

Independent subject offset **632934622** was drawn after the release freeze. All twelve subject seeds changed. The physical protocol families, programmed breathing waveforms, geometry and scoring stay fixed. The seeds change anatomy, tag sampling and errors, start angles, timing jitter where enabled, flux, readout noise and defects. This measures generalization within these protocols.

| Run | Pass | Reward | Verifier s | 1200 s / elapsed | Worker RSS GiB | CUDA worker / evaluator GiB | Combined GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev1 | 19/19 | 1.0 | 73.91 | 16.24× | 1.912 | 0.230 / 0.220 | 2.142 |
| dev2 | 19/19 | 1.0 | 60.51 | 19.83× | 1.911 | 0.230 / 0.220 | 2.141 |
| unseen1 | 19/19 | 1.0 | 70.99 | 16.90× | 1.911 | 0.230 / 0.220 | 2.142 |
| unseen2 | 19/19 | 1.0 | 87.85 | 13.66× | 1.912 | 0.230 / 0.220 | 2.142 |

## Six binding axes

Each cell shows pooled / worst normalized scan headroom. Both use 100 × (1 − error / applicable limit). The verifier divides each scan by its own protocol limit before taking the largest ratio. The audit recomputes all 48 margins before rounding.

| Metric | Mean limit | dev1 | dev2 | unseen1 | unseen2 |
| --- | --- | --- | --- | --- | --- |
| vol_rmse_e3 | 0.6 | 19.53% / 20.07% | 19.53% / 20.07% | 20.61% / 20.31% | 20.61% / 20.31% |
| moving_dssim | 0.0425 | 19.53% / 20.48% | 19.53% / 20.47% | 19.44% / 20.49% | 19.44% / 20.49% |
| heldout_proj_nrmse_pct | 0.6 | 20.27% / 18.84% | 20.27% / 18.85% | 19.98% / 17.96% | 19.98% / 17.96% |
| tracking_mm | 0.233 | 20.69% / 22.55% | 20.69% / 22.55% | 21.68% / 18.87% | 21.68% / 18.87% |
| preview_peak5 | 0.00957 | 19.80% / 16.94% | 19.80% / 16.94% | 20.82% / 22.24% | 20.82% / 22.24% |
| jac_det_mae | 0.00645 | 18.48% / 16.87% | 18.48% / 16.87% | 18.19% / 20.35% | 18.19% / 20.35% |

### Absolute errors and controls

| Metric | Dev mean | Unseen mean | Feature IRLS mean | B counterexample mean | B scans over limit |
| --- | --- | --- | --- | --- | --- |
| vol_rmse_e3 | 0.4828131 | 0.4763325 | 0.624666 | 0.6292705 | 6 |
| moving_dssim | 0.03419887 | 0.03423841 | 0.05783074 | 0.06047589 | 11 |
| heldout_proj_nrmse_pct | 0.4783647 | 0.480104 | 1.043366 | 1.277656 | 11 |
| tracking_mm | 0.1847853 | 0.1824951 | 1.057362 | 0.9951551 | 12 |
| preview_peak5 | 0.007675098 | 0.007577754 | 0.007675098 | 0.008542697 | 0 |
| jac_det_mae | 0.005258168 | 0.005277057 | 0.02197402 | 0.01895327 | 12 |

## Integration, safety and repeatability

The four runs passed the float64 FFD reference, directional autograd, two covariance paths, dynamic opacity and VJP tests, interleaved causal replay, all per-scan checks, pooled lock, repeatability and resource limits. The categorical gates are exact requirements. The margin band applies to the six continuous quality metrics.

| Check | Observed over four runs | Requirement |
| --- | --- | --- |
| Cloud size | 6200 | 100–8000 |
| CUDA calls with nonidentity K per fit | 525 | ≥1 plus nonzero dynamic backward |
| Live/CLI max image and shift difference | 0.0 | ≤1e-5 |
| Max hook FD relative error | 3.227e-06 | ≤0.005 |
| Max zero-lattice residual | 0.0 | ≤1e-5 |
| Mixed query max error | 1.192e-07 | ≤1e-5 |
| Max gauge offset (mm) | 2.361e-07 | ≤0.25 |
| Determinant range | 0.65898–1.38015 | 0.30–2.50 with zero folds |
| rep_mono_diff | 0 | ≤1e-05 |
| rep_shift_diff | 0 | ≤1e-05 |
| mean_disp_change_world | 3.22e-07 | ≤0.008 |
| mean_det_change | 9.7854e-07 | ≤0.012 |
| full_vol_rmse_e3_t037 | 0.0013609 | ≤0.65 |
| Longest scan (seconds) | 6.06 | ≤180 |

Repeatability is physical within the declared tolerances. Parallel floating point reductions can change low bits. The combined memory column follows the contract, worker high-water RSS plus the larger PyTorch allocation peak. It is not whole-machine or container residency.

## Discrimination

| Control | Pass | Reward | Failed scans | Mechanism |
| --- | --- | --- | --- | --- |
| nop | 1/19 | 0.0 | 12 | Untouched starter |
| bypass | 5/19 | 0.0 | 12 | No native dynamic fit or continuous FFD pipeline |
| static | 5/19 | 0.0 | 12 | Basic calibration and static reconstruction, rejected live |
| archive | 4/19 | 0.0 | 12 | Original winner fails live and dynamic density checks |
| strong | 8/19 | 0.0 | 10 | Rank-three feature regression with robust per-tag IRLS, regularized spatial spline projection, then full differentiable dynamic image fit |
| Exact B ctrl6, regraded | 6/19 | 0.0 | 12 | Archived 96-epoch solver with mass correction and bilateral panel |

The feature-aware control uses all channels, the same denoiser and the same image refinement budget. Its initial 3D regressions are independent across features and use a fixed robust temporal subspace before spatial fitting. It must pass live acquisition and execute native backward on every scan.

| Scan | IRLS axes over ceiling | B ctrl6 axes over ceiling |
| --- | --- | --- |
| scan_01_resp_amp_mod | tracking_mm | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_02_resp_transient_drift | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | tracking_mm, jac_det_mae |
| scan_03_hysteresis_cardiac | none | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_04_bilateral_3mode_shear | tracking_mm | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_05_halffan_resp_drift | tracking_mm, jac_det_mae | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_06_halffan_hysteresis_flex | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_07_shortscan_240deg_sparse | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_08_shortscan_232deg_cardiac | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_09_lowdose_heavy_lag_stripes | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_10_lowdose_spectral_jumps | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_11_shifted_origin_high_shear | tracking_mm, jac_det_mae | vol_rmse_e3, moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |
| scan_12_sparse40_large_excursion | none | moving_dssim, heldout_proj_nrmse_pct, tracking_mm, jac_det_mae |


### Exact counterexample and independent controls

The private `ctrl6` sources match all four files in Role B’s reproducer byte for byte. They include the archived spline operator and 96-epoch reconstruction, the mass-conserving adapter and the independent bilateral detector. The old-limit Docker reproduction is in `results/ctrl6`. It took 1178.93 seconds and scored **1.0 under those old limits**. It completed all 19 checks, so rejection under the release limits does not rely on a timeout, schema error or skipped offline fit.

The measurement run started before the new ceilings were frozen. The control does not use either new tag array. `cross.log` confirms exact equality of every original input and truth array, 32 per scan, across the full 12-scan suite. No new live ceiling excludes this control. The release image then applied the final verifier’s actual `scan_limit` function and mean limits to both sets of raw measurements in `rescore.sh`. Both scored **0.0**, with at least two errors over the limit in **12/12 scans across all six families**. The fresh control means in contract order were 0.629343, 0.060474, 1.277859%, 0.995162 mm, 0.008543 and 0.018956. All except the preview exceeded their pooled limits. See `ctrl6-scored.json`, `b-regrade.json` and `evidence.py`. The other five controls ran end to end against the final verifier.

### Orientation check and calibration history

A separate test rotated a measured scan by 90 degrees and reversed the axial coordinate, transforming the cameras, masks, gauge readings and feature coordinates. Relative errors after transforming the predictions back were 0.75% for displacement and 1.08% for the displacement gradient on 1,000 independently drawn points at 17 times. These observations test the absence of a fixed anatomical anchor. They do not prove exact equivariance of discrete optimization. See `symmetry.py` and `symmetry.log`.

The reference installer and final simulator were unchanged throughout threshold calibration. The first development cohort and separate calibration cohort provided initial limits. Earlier draws all scored 19/19 but did not satisfy the requested engineering margin band. They were retained and explicitly counted as calibration data before drawing new independent subjects.

| Archive | Seed offset | Why the limits changed |
|---|---:|---|
| initial | 1790187347 | Worst preview and determinant margins of 26.16% and 27.48% were too wide. |
| second | 445058711 | Worst half-fan tracking margin of 2.94% and determinant margin of 10.20% were too narrow. Preview reached 24.10%. |
| third | 315306653 | Sparse short-arc tracking margin was 9.93%. Worst determinant margin was 26.87%. |

The release accounts for truncated observations and coarser sampling. For short arcs the per-scan tracking allowance scales with mean normalized time between exposures, relative to 47 intervals. This is a continuous rule on the public timestamp count. The other limits use the public geometry and lag flags. No hidden case ID or subject seed selects a ceiling. The reference reads only public measurements. The final post-freeze draw was used for confirmation twice. The reported headroom applies to these tested cohorts, with no claim of identical margins for every possible future subject.
