# Role A repair and validation

The replacement cap has 28 scalp channels. A common fit drift changes both the lead fields and the fractional latency of four dispersed cortical responses. Electrode faults, nuisance topographies, pauses and overlapping articulations make both parts of the inverse problem uncertain. Each run covers twelve independently drawn 96-second recordings in six paired families and renders 4,718,592 waveform samples. The controlled voiced phantom measures reconstruction fidelity. It contains no patient data and supports no claim of linguistic intelligibility or clinical performance.

## Execution and repair

The pinned source and paper equations are mapped in PROVENANCE.md. The public checkpoint, driver, license, model and transport prefixes remain unchanged. The two entry points are installed directly in the model and transport classes. The unprivileged worker supplies virtual EEG and drift. A separate pristine decoder runs joint attention and the Heun sampler from verified prefixes and weights, then the verifier synthesizes harmonic audio and evaluates full Hann spectra and gain modulation. One private integration probe counted 25 forward calls and 110,628 parameters. Reversing the conditioning channel order changed output gain by 0.17716 RMS. The public smoke check covers only the interface.

* The spatial inverse whitens the electrode system and damps each column relative to its observed energy. Robust residual weights and a second fit with leverage-corrected contact rejection compete under a common bounded loss. Projection removes nuisance and source directions from the drift Jacobian.
* Three drift updates use Fisher information and a banded curvature penalty with natural end conditions. Sparse observations across pauses receive little weight. Coarse motion curvature controls the pooling span, with a third-difference term for rapidly changing fits. The final fit uses the updated drift, zeroes the acquisition endpoints and clips the response to the inclusive bounds.
* The temporal inverse divides each FIR and measured response by the same maximum Fourier magnitude. Zero padding embeds the full linear convolution. The step bound includes interpolation column sums, the second-difference penalty and ridge. All 180 projected accelerated iterations use the matched adjoint. The fit includes a normalized estimate of sensor noise amplification.
* Seven sparse Gauss–Newton updates jointly fit overlapping activations with shared continuous centers, distinct rise and decay widths, and a soft articulation prior. Normalized residuals control local fallback without wrapping across record boundaries.

The sensor-unit and band-unit probes changed the estimates by at most 2.1e-9. A gross saturation probe hit both −4 and +4. All-missing silent data with zero kernels yielded bounded zeros. See repair/invariants.py and repair/mixed-check.log.

## Calibration history

The original unmodified Role B verifier passed 28/28 after the initial repair. Its mean margins were 28.78% to 84.41% in repair/repaired-original.json. All ten ceilings were tightened. The only differences in tests/ are the numerical ceilings in metrics.py. The original metrics file and checksums are in repair/original_metrics.py and repair/frozen.sha256. The hidden generator, physical regimes, decoder, grading logic, weights and all mandatory cases are unchanged. The public contract now also spells out probe lengths, repeatability tolerance, worker budget and gain variability.

An initial fixed-span drift fit missed one newly tightened record limit on seed 460660328 with 0.022894 frame RMSE against 0.0224. Both runs remain under repair/pilot. This seed became a regression case. The adaptive fit was developed using this case and separate diagnostic draws. The final unseen seeds were drawn after locking the solver and ceilings. The verifier copies for those runs replace only the master RNG seed and interface probe seed. All scores use the full decoder. The new seeds test different subjects from the same generator and do not constitute another independent verifier.

## Docker evidence

The CPU-only ARM64 dev image used the authorized base, two CPU cores, thread caps of two, no network and a 3 GiB memory limit including swap. The largest container high-water mark was 756.19 MiB. The slowest manual reference verification took 37.43 seconds, giving 16.03× timeout coverage. The two full runs of each suite agree on all reported per-record metrics and both score locks. Every passing run includes 6 integrity checks, 5 interface checks, 12 per-record checks and 5 pooled checks.

Native Harbor 0.28.0 also returned 1.0 with 28/28 cases and no exceptions in 22.96 verifier seconds. See repair/harbor/release.

Dev uses the original seed 20260321. The three held-out seeds in run order are 358260705, 1258519851, 1972422247. Regression uses the pilot seed. The five mean limits apply separately to each set of twelve recordings. The tables use the verifier’s reported precision. Margins are 100 × (1 − error / ceiling).

| Run | Reward | Checks passed | Seconds | Worker MiB | Cgroup MiB | Mean misses | Records with ≥2 misses |
|---|---|---|---|---|---|---|---|
| dev1 | 1.0 | 28 | 21.95 | 618.81 | 751.33 | 0 | 0 |
| dev2 | 1.0 | 28 | 21.6 | 620.78 | 756.19 | 0 | 0 |
| fresh1 | 1.0 | 28 | 37.43 | 619.7 | 751.21 | 0 | 0 |
| fresh2 | 1.0 | 28 | 33.62 | 619.59 | 751.48 | 0 | 0 |
| stress1 | 1.0 | 28 | 36.64 | 620.64 | 753.78 | 0 | 0 |
| stress2 | 1.0 | 28 | 30.01 | 618.38 | 751.0 | 0 | 0 |
| holdout1 | 1.0 | 28 | 23.57 | 620.29 | 752.57 | 0 | 0 |
| holdout2 | 1.0 | 28 | 24.03 | 619.76 | 751.74 | 0 | 0 |
| regression | 1.0 | 28 | 19.81 | 619.21 | 750.96 | 0 | 0 |
| nop | 0.0 | 8 | 2.46 | 494.0 | 649.35 | no outputs | no outputs |
| standalone_bypass | 0.0 | 8 | 2.44 | 493.79 | 648.71 | no outputs | no outputs |
| decoupled_or_static | 0.0 | 11 | 19.53 | 506.36 | 662.5 | 5 | 12 |
| strong_competent_baseline | 0.0 | 12 | 31.22 | 542.38 | 686.27 | 4 | 12 |
| robust_projected | 0.0 | 18 | 22.66 | 576.71 | 721.77 | 2 | 1 |

## Continuous results

The three unseen seeds cover 36 new subjects. Each seed counts once. These summaries use the equal-size suite means and worst individual records. They do not replace any of the 28 checks in any run.

| Axis | Unseen mean | Mean margin | Unseen worst | Individual margin |
|---|---|---|---|---|
| spec_rel_rms | 0.038572 | 20.31% | 0.045823 | 21.67% |
| log_spec_db_rms | 0.486776 | 19.41% | 0.559537 | 17.72% |
| diff_rel_rms | 0.071098 | 22.30% | 0.090503 | 28.17% |
| hi_band_rel_rms | 0.040469 | 19.06% | 0.047258 | 28.94% |
| drift_rmse | 0.008609 | 27.04% | 0.013848 | 40.82% |

### Earlier calibration subjects

Two independent draws in repair/calibration-runs revealed large variation in the most difficult contact-fault records. Six further draws in repair/extended showed an upper-band maximum of 0.054538 and more drift margin on average. The individual upper-band guard was set to 0.0665 and the mean drift ceiling to 0.0118 before drawing the three final holdouts. Solver hashes match throughout. Each of these eight earlier draws also ran twice. Their archived scores below are compared with the final limits for context only. They are excluded from the unseen estimates above.

| Calibration seed | spec_rel_rms | log_spec_db_rms | diff_rel_rms | hi_band_rel_rms | drift_rmse |
|---|---|---|---|---|---|
| 171500519 | 0.039455 / 0.046940 | 0.490018 / 0.541732 | 0.073279 / 0.102546 | 0.040318 / 0.046431 | 0.010426 / 0.018884 |
| 157873982 | 0.038718 / 0.044184 | 0.480642 / 0.548708 | 0.073001 / 0.092346 | 0.039726 / 0.043888 | 0.008727 / 0.013379 |
| 253167714 | 0.037851 / 0.044302 | 0.481353 / 0.529387 | 0.071189 / 0.083262 | 0.039141 / 0.045611 | 0.009087 / 0.013210 |
| 1259945230 | 0.039736 / 0.046100 | 0.491135 / 0.566639 | 0.074084 / 0.083972 | 0.040174 / 0.054538 | 0.009954 / 0.012994 |
| 1468056601 | 0.038089 / 0.042911 | 0.489755 / 0.539064 | 0.069960 / 0.079325 | 0.038751 / 0.044967 | 0.008304 / 0.011850 |
| 2004636784 | 0.037885 / 0.043256 | 0.488438 / 0.564959 | 0.069999 / 0.087349 | 0.038974 / 0.047776 | 0.008794 / 0.013215 |
| 2108732543 | 0.037784 / 0.044957 | 0.477194 / 0.532780 | 0.071764 / 0.088143 | 0.039385 / 0.045043 | 0.009230 / 0.011287 |
| 417690520 | 0.037853 / 0.043394 | 0.475161 / 0.513125 | 0.073043 / 0.089905 | 0.039593 / 0.046698 | 0.008774 / 0.012732 |

Each calibration cell gives the mean and maximum. The following table summarizes all 13 distinct suites including the original, the regression case, eight calibration suites and three held-out suites. This is a descriptive check of the spread across subjects.

| Axis | Overall mean | Margin | Worst of 156 | Margin |
|---|---|---|---|---|
| spec_rel_rms | 0.038478 | 20.50% | 0.046940 | 19.76% |
| log_spec_db_rms | 0.484472 | 19.79% | 0.566639 | 16.67% |
| diff_rel_rms | 0.071789 | 21.54% | 0.102546 | 18.61% |
| hi_band_rel_rms | 0.039772 | 20.46% | 0.054538 | 17.99% |
| drift_rmse | 0.009216 | 21.90% | 0.018884 | 19.30% |

### Individual suite results

All four pooled acoustic errors meet the target on the final 36 unseen recordings. The pooled drift margin is 27.04%. Subject variability gives wider margins for the unseen individual modulation, upper-band and drift checks. On the earlier regression suite the mean drift margin is only 4.17%. The broader 156-subject summary includes calibration records and must not be read as an independent test. Tightening an individual limit to match just the last three draws would remove protection against harder contact faults observed earlier. All 12-record suites must pass on their own.

| mean | spec_rel_rms | log_spec_db_rms | diff_rel_rms | hi_band_rel_rms | drift_rmse |
|---|---|---|---|---|---|
| Ceiling | 0.0484 | 0.604 | 0.0915 | 0.05 | 0.0118 |
| dev1 | 0.037749 (22.01%) | 0.475466 (21.28%) | 0.070602 (22.84%) | 0.038759 (22.48%) | 0.009380 (20.51%) |
| fresh1 | 0.039160 (19.09%) | 0.483503 (19.95%) | 0.072909 (20.32%) | 0.041569 (16.86%) | 0.009147 (22.48%) |
| stress1 | 0.038750 (19.94%) | 0.489809 (18.91%) | 0.071461 (21.90%) | 0.040599 (18.80%) | 0.008335 (29.37%) |
| holdout1 | 0.037807 (21.89%) | 0.487017 (19.37%) | 0.068924 (24.67%) | 0.039238 (21.52%) | 0.008345 (29.28%) |
| regression | 0.039372 (18.65%) | 0.488645 (19.10%) | 0.073040 (20.18%) | 0.040808 (18.38%) | 0.011308 (4.17%) |

| individual | spec_rel_rms | log_spec_db_rms | diff_rel_rms | hi_band_rel_rms | drift_rmse |
|---|---|---|---|---|---|
| Ceiling | 0.0585 | 0.68 | 0.126 | 0.0665 | 0.0234 |
| dev1 | 0.042676 (27.05%) | 0.545275 (19.81%) | 0.084419 (33.00%) | 0.044288 (33.40%) | 0.014393 (38.49%) |
| fresh1 | 0.045823 (21.67%) | 0.537152 (21.01%) | 0.090503 (28.17%) | 0.046637 (29.87%) | 0.013848 (40.82%) |
| stress1 | 0.045644 (21.98%) | 0.559537 (17.72%) | 0.084819 (32.68%) | 0.046776 (29.66%) | 0.013488 (42.36%) |
| holdout1 | 0.044234 (24.39%) | 0.535110 (21.31%) | 0.081664 (35.19%) | 0.047258 (28.94%) | 0.013488 (42.36%) |
| regression | 0.046190 (21.04%) | 0.538287 (20.84%) | 0.085471 (32.17%) | 0.046724 (29.74%) | 0.017390 (25.68%) |

## Control design

The no-op leaves the starter intact. The bypass installs the full solver in an unrelated module. Both miss the required entry points. The static fit uses masked noise-weighted regression with physiological interference and a projected temporal inverse, fixing drift at zero. The classical control uses a 21-point profile search with simultaneous nuisance fitting, information-weighted spline, robust refit, fractional alignment and a regularized Fourier inverse. The additional projected control shares the full robust spatial solver and uses 180 normalized projected iterations with a curvature prior and posterior shrinkage toward articulation prototypes. It tests how far a strong nonparametric alternative gets.

| Control mean | spec_rel_rms | log_spec_db_rms | diff_rel_rms | hi_band_rel_rms | drift_rmse |
|---|---|---|---|---|---|
| decoupled_or_static | 0.197812 | 1.031904 | 0.400778 | 0.197118 | 0.393180 |
| strong_competent_baseline | 0.077620 | 0.580976 | 0.203292 | 0.087053 | 0.029315 |
| robust_projected | 0.047981 | 0.516191 | 0.128222 | 0.051858 | 0.009380 |

| Control maximum | spec_rel_rms | log_spec_db_rms | diff_rel_rms | hi_band_rel_rms | drift_rmse |
|---|---|---|---|---|---|
| decoupled_or_static | 0.252862 | 1.227114 | 0.504458 | 0.251568 | 0.499844 |
| strong_competent_baseline | 0.087267 | 0.629118 | 0.241987 | 0.098185 | 0.061142 |
| robust_projected | 0.065163 | 0.581244 | 0.144016 | 0.056977 | 0.014393 |

The classical control missed four pooled limits and at least two individual limits in all twelve recordings across all six families. The additional robust control missed the modulation and upper-band means. For each recording below, the count is the number of individual limits exceeded.

| Recording | Physical family | decoupled_or_static | strong_competent_baseline | robust_projected |
|---|---|---|---|---|
| rec_00 | rapid_drift_spatial_coupling | 5 | 3 | 0 |
| rec_01 | rapid_drift_spatial_coupling | 5 | 3 | 1 |
| rec_02 | contact_faults_and_electrode_transients | 5 | 4 | 1 |
| rec_03 | contact_faults_and_electrode_transients | 5 | 4 | 1 |
| rec_04 | strong_physiological_interference | 5 | 4 | 0 |
| rec_05 | strong_physiological_interference | 5 | 3 | 0 |
| rec_06 | narrow_bandwidth_deconvolution | 5 | 3 | 1 |
| rec_07 | narrow_bandwidth_deconvolution | 5 | 3 | 1 |
| rec_08 | long_pauses_edges_and_articulation_shifts | 5 | 4 | 2 |
| rec_09 | long_pauses_edges_and_articulation_shifts | 5 | 4 | 0 |
| rec_10 | compound_multi_disturbance | 5 | 4 | 1 |
| rec_11 | compound_multi_disturbance | 5 | 4 | 1 |

## Reproduction

Run repair/reproduce.sh from this private authoring directory to rebuild, test and compare without overwriting the published evidence. The wrapper repair/docker.sh provides the per-run limits. Use repair/verify.sh with a log label, optional master seed (or original) and optional control directory name. Build the image from the public environment using the tag in repair/docker.sh. repair/harbor.sh runs the native oracle. The current files are identified by repair/locked.sha256 and PUBLIC-HANDOFF.md. Earlier authoring logs outside repair predate this verifier.
