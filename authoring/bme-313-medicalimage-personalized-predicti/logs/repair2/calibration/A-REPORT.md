# Role A repair and verification

## Scope and execution

Role B observed three failed pooled checks on a new 288-subject draw. The released oracle and verifier retain every subject, the blind shuffle, all 12 regimes, the same probe and all 91 checks. Only the two numeric tables and a diagnostic digest changed in grade.py. The digest covers the submitted float64 parameters and all three frames in evaluation order. It has no effect on reward. The public contract now also spells out the switched-rate probe, frame roundoff and structural mask conventions.

The single-snapshot inverse problem uses the paper's normalized-time finite-difference prediction path. The supplied Gaussian initial condition runs at each evolution. Six calls to PDE.pde3d assemble directional flux weights from the product rule, with zero exterior faces. Each internal face uses the same conductance at both ends before dividing by local tissue fraction. Simultaneous Euler updates recompute growth from the old density and sample steps 32, 40 and 48. The stability bound (6 × 19 / 6.25 + 14) / 40 < 1 keeps the update in range. An independently written forward solver reconstructs all three frames and scores the clean states. PROVENANCE.md maps these operations to the upstream code and paper. The forecasts are synthetic research endpoints.

The two original spatial losses select a starting scale among nine candidates and enter both final cutoff fits. Between these steps the inverse solver fits 17 parameters with damped Gauss–Newton updates. It aligns weakly weighted metabolic data with the structural images before fitting the full signal, including the depth and power of uptake suppression, blur, subvoxel displacement, gain and background. Both observed clipping endpoints use the marginal Gaussian tail probabilities. Missing samples have no weight. A conditional fit estimates tracer noise.

This revision uses robust Bernoulli deviance for the two noisy structural labels during joint fitting. Its analytic derivative weights uncertain rim observations while limiting the influence of isolated flips. Trial gain gradients are projected onto the physical norm ball and the remaining free increments are solved conditionally. The fit uses marginal likelihoods and approximates structural noise with a logistic transition. Spatial correlations and shared structural noise remain present in the phantoms. The solver does not know the group, seed or latent subject parameters.

## Calibration

B's original metrics, the revised fit on the identical scans, and the three additional calibration seeds informed the fixed limits. Broad blur and gain made the maximum 24-subject spread error more variable than its pooled mean. Under the earlier limits the revised estimator still failed spread and infiltration on the development cohort. The revised estimator improves localization, early density and visibility on that cohort. Spread and infiltration are slightly higher, so the repair also accounts for statistical variation in the limits.

| Metric | Old pooled | B reported | New pooled | Dev loss | Dev margin | Old group | New group | Dev worst | Worst margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spread_balance | 0.044 | 0.04725 | 0.0579 | 0.0488792 | 15.58% | 0.0755 | 0.101 | 0.0711326 | 29.57% |
| origin | 0.0985 | 0.1021 | 0.123 | 0.0939559 | 23.61% | 0.145 | 0.155 | 0.1110442 | 28.36% |
| early_density | 0.0258 | 0.02396 | 0.0295 | 0.0232569 | 21.16% | 0.0366 | 0.04 | 0.0296059 | 25.99% |
| visibility | 0.00888 | 0.00814 | 0.0098 | 0.0077891 | 20.52% | 0.0133 | 0.013 | 0.0104139 | 19.89% |
| infiltration | 0.0059 | 0.005955 | 0.0074 | 0.0059959 | 18.97% | 0.00962 | 0.0118 | 0.0086465 | 26.72% |

Calibration runs used the old scoring table. The next table applies the published ceilings to the recorded raw means for comparison only. These are separate from release evidence.

| Seed | Spread | Origin mm | Early | Visibility | Infiltration | Max group ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 313202698 | 0.0491519 | 0.0969467 | 0.0232678 | 0.0077777 | 0.0057326 | 0.80987 |
| 313202699 | 0.0462386 | 0.0986831 | 0.0228861 | 0.0077630 | 0.0059108 | 0.80416 |
| 313202700 | 0.0513518 | 0.0977370 | 0.0241724 | 0.0075352 | 0.0061116 | 0.84872 |

## Release verification

Each draw has 288 subjects from B's independent generator with the same 12 acquisition and anatomy regimes. The stress launcher changes only the master seed in a transient copy. The fixed probe and interface fixture do not enter cohort scores. Each run starts in a fresh offline ARM64 Docker container, two CPU cores, four thread settings of two, 3 GiB memory limit and no GPU. BLAS uses a scoped one-thread limit for the small linear solves.

All mandatory checks must pass on each draw separately. Margins are 100 × (1 − measured loss / ceiling). The group margin takes the maximum of all 60 ratios within each draw.

| Seed | Spread | Origin | Early | Visibility | Infiltration | Group lock | Binding group and axis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 15.58% | 23.61% | 21.16% | 20.52% | 18.97% | 19.89% | G06_heavy_tail_struct_noise / visibility |
| 313202705 | 18.04% | 25.23% | 23.06% | 21.19% | 21.10% | 25.24% | G12_combined_multi_artifact / early_density |
| 313202704 | 23.92% | 23.44% | 19.83% | 21.94% | 19.00% | 18.24% | G05_high_blur_gain_bg / infiltration |

Raw pooled and maximum group values are in contract order. Different axes can attain their maximum in different groups.

| Seed | Statistic | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | Pooled | 0.0488792 | 0.0939559 | 0.0232569 | 0.0077891 | 0.0059959 |
| 2026123101 | Group maxima | 0.0711326 | 0.1110442 | 0.0296059 | 0.0104139 | 0.0086465 |
| 313202705 | Pooled | 0.0474542 | 0.0919700 | 0.0226971 | 0.0077234 | 0.0058388 |
| 313202705 | Group maxima | 0.0655326 | 0.1063650 | 0.0299050 | 0.0091684 | 0.0086936 |
| 313202704 | Pooled | 0.0440475 | 0.0941703 | 0.0236492 | 0.0076497 | 0.0059941 |
| 313202704 | Group maxima | 0.0825303 | 0.1065469 | 0.0326066 | 0.0089352 | 0.0096476 |

### Repeatability, resources and integrity

| Seed | Checks A, B | Seconds A, B | Peak RSS MiB | Peak cgroup MiB | Max replay error | Prediction SHA-256 shared by both runs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 91/91, 91/91 | 22.426, 34.847 | 265.31 | 188.2 | 3.33e-16 | 8a58ebc718f7bdc95fb183d68b478bb544251d4867950afb6dc8dac9dccd73f5 |
| 313202705 | 91/91, 91/91 | 22.152, 29.405 | 264.68 | 187.4 | 3.33e-16 | cb0d2b667b7fd9fb4c0cb2d3eca7c5bf617c945510157e3acd662e62e6750664 |
| 313202704 | 91/91, 91/91 | 27.855, 26.562 | 264.86 | 188.4 | 3.33e-16 | 86153388a00a64114105c6d91238e25ba2070a9851de88ba1618ee920cebb55b |

Every draw passed 4 integrity checks, 8 interface and perturbation checks, 12 subject-validity checks covering 288/288 subjects, 60 group ceilings, 5 pooled ceilings and 2 resource checks. All hook and argument mutation failure counts were zero. The next table gives the development probe measurements.

| Check | Status | Detail |
| --- | --- | --- |
| glioma_prefix_intact | Pass | ok |
| losses_prefix_intact | Pass | ok |
| scan_unchanged | Pass | ok |
| import_workspace_modules | Pass | ok |
| smoke_interface_5x5x5 | Pass | ok |
| probe_baseline_interface_and_hooks | Pass | ok replay_err=1.67e-16 counts={'ic': 107, 'pde3d': 6, 'fseg1loss': 19, 'fseg2loss': 18} |
| probe_forecast_replay_switched_rates | Pass | delta_frames=2.750e-01 replay_err=2.22e-16 mutated=False err=None |
| probe_sensitivity_ic | Pass | d_theta=7.053e-01 d_frames=3.613e-02 counts={'ic': 112, 'pde3d': 6, 'fseg1loss': 19, 'fseg2loss': 18} |
| probe_sensitivity_pde3d | Pass | d_theta=3.082e+00 d_frames=8.630e-04 counts={'ic': 106, 'pde3d': 6, 'fseg1loss': 19, 'fseg2loss': 18} |
| probe_sensitivity_fseg1loss | Pass | d_theta=1.653e-02 d_frames=7.704e-05 counts={'ic': 112, 'pde3d': 6, 'fseg1loss': 18, 'fseg2loss': 18} |
| probe_sensitivity_fseg2loss | Pass | d_theta=1.835e-02 d_frames=7.704e-05 counts={'ic': 112, 'pde3d': 6, 'fseg1loss': 19, 'fseg2loss': 18} |
| determinism_and_order_invariance | Pass | max_dtheta=0.00e+00 max_dframes=0.00e+00 |

The auxiliary Docker audit checks both tail deviances against independent log-CDF and log-survival evaluations, verifies the shift, blur and replay, and finite-differences all 17 columns of the joint residual on one example per audited cohort.

~~~text
Interface OK
Tobit max abs error 5.684341886080802e-14 Jacobian 6.168778554638266e-08
shift error 8.881784197001252e-16
2026123101 central fraction 0.9166666666666666 support meanP stdP valid sigma [0.27474048 0.34561317 0.05274516 0.71464821 0.50061553] [0.53102653 0.79171113 0.29173671 0.97970012 1.03209297]
max relative Jacobian column error 0.00013165366498559236
313202705 central fraction 0.9166666666666666 support meanP stdP valid sigma [0.27312572 0.33147397 0.05060624 0.72202999 0.50101889] [0.54302191 0.80391961 0.30298606 0.98131488 1.0381202 ]
max relative Jacobian column error 0.00013409679930500434
~~~

### Native Harbor 0.28.0

| Agent | Reward | Checks | Exceptions | Verifier seconds | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 0 | 0.008 | 58.99 |
| oracle | 1.0 | 91/91 | 0 | 32.573 | 263.66 |

The Harbor oracle prediction digest matched the manual development runs. The 600 s timeout gives 17.22× the slowest measured oracle time.

## Wrong controls

All controls use the same Docker image and verifier. The untouched starter stops at the missing implementation. The standalone control implements six-face replay independently and searches nine physical scales by mask mismatch. The isolated probe detects zero upstream calls. Both runs stop early. The static control uses the genuine model and both structural losses with fixed cutoffs and no tracer fit. The strong control fits 16 parameters with two starts, exact two-sided marginal Tobit terms, fitted tracer noise, translation, blur, gain, background and depletion depth. It fixes the exponent at 4. It passes all integrity, probe, replay and resource checks. Failure is entirely quantitative.

| Control | Reward | Passed/checked | Failed | s | RSS MiB | Pooled misses | Regimes missing ≥2 axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 7 | 0.004 | 59.05 | Unreached | Unreached |
| standalone_bypass | 0.0 | 7/13 | 6 | 0.026 | 59.42 | Unreached | Unreached |
| decoupled_or_static | 0.0 | 26/91 | 65 | 4.445 | 236.62 | 5 | 12 |
| strong_competent_baseline | 0.0 | 65/91 | 26 | 43.366 | 265.02 | 5 | 5 |

| Pooled loss | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- |
| decoupled_or_static | 0.3728464 | 0.9340084 | 0.1678701 | 0.0655539 | 0.0623640 |
| strong_competent_baseline | 0.1130431 | 0.1795883 | 0.0568793 | 0.0129720 | 0.0147304 |
| Ceiling | 0.0579 | 0.123 | 0.0295 | 0.0098 | 0.0074 |

| Group | spread_balance | origin | early_density | visibility | infiltration | Strong misses |
| --- | --- | --- | --- | --- | --- | --- |
| G01_baseline_smooth | 0.0495995 | 0.0823354 | 0.0214034 | 0.0066036 | 0.0055957 | None |
| G02_severe_necrotic_void | 0.0426148 | 0.1047384 | 0.0262769 | 0.0080629 | 0.0069082 | spread_balance, origin, early_density, visibility, infiltration |
| G03_steep_nonlinear_saturation | 0.0442945 | 0.0795473 | 0.0194205 | 0.0069782 | 0.0043826 | spread_balance, origin, early_density, visibility, infiltration |
| G04_large_scanner_shift | 0.0367536 | 0.0880374 | 0.0200650 | 0.0081021 | 0.0055856 | spread_balance, early_density, infiltration |
| G05_high_blur_gain_bg | 0.0711326 | 0.1018475 | 0.0259641 | 0.0073302 | 0.0082146 | None |
| G06_heavy_tail_struct_noise | 0.0525479 | 0.1072272 | 0.0253882 | 0.0104139 | 0.0077042 | early_density |
| G07_plane_and_voxel_missingness | 0.0522679 | 0.0821046 | 0.0226723 | 0.0073570 | 0.0049912 | spread_balance, early_density, infiltration |
| G08_cavity_barrier_asymmetry | 0.0386882 | 0.0833755 | 0.0192537 | 0.0068946 | 0.0047062 | None |
| G09_abrupt_wm_gm_interface | 0.0348618 | 0.0913852 | 0.0226241 | 0.0071143 | 0.0038467 | None |
| G10_extreme_spread_balance | 0.0516930 | 0.0896372 | 0.0267987 | 0.0066592 | 0.0058420 | early_density |
| G11_low_high_P_and_peripheral | 0.0431281 | 0.1061912 | 0.0196101 | 0.0075949 | 0.0055275 | origin, early_density |
| G12_combined_multi_artifact | 0.0689680 | 0.1110442 | 0.0296059 | 0.0103580 | 0.0086465 | early_density |

The table shows oracle group means and strong-control failure axes. Full unrounded measurements for all controls and all draws are in logs/repair2. Reward uses the raw float64 means.

## Sampling variation and reproducibility

The first pass used 0.0608 and 0.090 for spread. The pooled margins on draws 313202701, 313202702 and 313202704 were above 24%, while high blur and gain on 313202704 left only 8.30% on the group lock. All passed both times, with matching predictions. These draws and 313202703 became calibration evidence. We tightened the pooled spread, early and infiltration limits, and the group origin limit. We gave the high-variance spread and infiltration group means more room and slightly increased the pooled localization allowance. Predictions are identical under both tables. Below are the original measurements rescored under the final limits.

| Calibration seed | Spread | Origin | Early | Visibility | Infiltration | Group lock |
| --- | --- | --- | --- | --- | --- | --- |
| 313202701 | 23.11% | 17.35% | 22.21% | 18.54% | 23.18% | 22.25% |
| 313202702 | 21.88% | 22.88% | 23.43% | 23.77% | 20.82% | 20.94% |
| 313202703 | 19.68% | 20.48% | 20.60% | 19.47% | 20.59% | 19.28% |
| 313202704 | 23.92% | 23.44% | 19.83% | 21.94% | 19.00% | 18.24% |

Seed 313202705 was reserved until after the final contract, tests, solution and private launcher were frozen. Seed 313202704 is the repeated regression check. Neither the fixtures nor the score depend on oracle outputs. The 15–24% target concerns observed pooled axes and the binding group lock. Finite cohorts vary. For example, the earlier calibration seed 313202700 has a spread margin of 11.31% with the final table. No uniform claim over arbitrary draws or different mixtures within the individual measurement bounds is justified.

The task image tag is bmebench-a-bme-313-medicalimage-personalized-predicti:dev. Rebuild from environment/ and use the private scripts below from this directory with a fresh output directory for Harbor. The freeze manifests cover the released files, the launcher and the four private controls. Anonymity checks and public hashes are in PUBLIC-HANDOFF.md.

~~~sh
./check dev1 dev2 hold1 hold2
./stress-check 313202704
./check nop standalone_bypass decoupled_or_static strong_competent_baseline
./diagnostics
./harbor-check
python3 -B finish.py
~~~
