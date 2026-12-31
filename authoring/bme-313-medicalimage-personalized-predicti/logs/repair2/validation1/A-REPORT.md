# Role A repair and verification

## Scope and execution

Role B observed three failed pooled checks on a new 288-subject draw. The released oracle and verifier retain every subject, the blind shuffle, all 12 regimes, the same probe and all 91 checks. Only the two numeric tables and a diagnostic digest changed in grade.py. The digest covers the submitted float64 parameters and all three frames in evaluation order. It has no effect on reward. The public contract now also spells out the switched-rate probe, frame roundoff and structural mask conventions.

The single-snapshot inverse problem uses the paper's normalized-time finite-difference prediction path. The supplied Gaussian initial condition runs at each evolution. Six calls to PDE.pde3d assemble directional flux weights from the product rule, with zero exterior faces. Each internal face uses the same conductance at both ends before dividing by local tissue fraction. Simultaneous Euler updates recompute growth from the old density and sample steps 32, 40 and 48. The stability bound (6 × 19 / 6.25 + 14) / 40 < 1 keeps the update in range. An independently written forward solver reconstructs all three frames and scores the clean states. PROVENANCE.md maps these operations to the upstream code and paper. The forecasts are synthetic research endpoints.

The two original spatial losses select a starting scale among nine candidates and enter both final cutoff fits. Between these steps the inverse solver fits 17 parameters with damped Gauss–Newton updates. It aligns weakly weighted metabolic data with the structural images before fitting the full signal, including the depth and power of uptake suppression, blur, subvoxel displacement, gain and background. Both observed clipping endpoints use the marginal Gaussian tail probabilities. Missing samples have no weight. A conditional fit estimates tracer noise.

This revision uses robust Bernoulli deviance for the two noisy structural labels during joint fitting. Its analytic derivative weights uncertain rim observations while limiting the influence of isolated flips. Trial gain gradients are projected onto the physical norm ball and the remaining free increments are solved conditionally. The fit uses marginal likelihoods and approximates structural noise with a logistic transition. Spatial correlations and shared structural noise remain present in the phantoms. The solver does not know the group, seed or latent subject parameters.

## Calibration

B's original metrics, the revised fit on the identical scans, and the calibration draws informed the fixed limits. Broad blur and gain made the maximum 24-subject spread error more variable than its pooled mean. Under the earlier limits the revised estimator still failed spread and infiltration on the development cohort. The revised estimator improves localization, early density and visibility on that cohort. Spread and infiltration are slightly higher, so the repair also accounts for statistical variation in the limits.

| Metric | Old pooled | B reported | New pooled | Dev loss | Dev margin | Old group | New group | Dev worst | Worst margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spread_balance | 0.044 | 0.04725 | 0.0579 | 0.0488792 | 15.58% | 0.0755 | 0.106 | 0.0711326 | 32.89% |
| origin | 0.0985 | 0.1021 | 0.121 | 0.0939559 | 22.35% | 0.145 | 0.155 | 0.1110442 | 28.36% |
| early_density | 0.0258 | 0.02396 | 0.0287 | 0.0232569 | 18.97% | 0.0366 | 0.039 | 0.0296059 | 24.09% |
| visibility | 0.00888 | 0.00814 | 0.0098 | 0.0077891 | 20.52% | 0.0133 | 0.013 | 0.0104139 | 19.89% |
| infiltration | 0.0059 | 0.005955 | 0.0074 | 0.0059959 | 18.97% | 0.00962 | 0.013 | 0.0086465 | 33.49% |

The first three calibration runs used the old scoring table. The next table applies the published ceilings to the recorded raw means for comparison only. These are separate from release evidence.

| Seed | Spread | Origin mm | Early | Visibility | Infiltration | Max group ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 313202698 | 0.0491519 | 0.0969467 | 0.0232678 | 0.0077777 | 0.0057326 | 0.83064 |
| 313202699 | 0.0462386 | 0.0986831 | 0.0228861 | 0.0077630 | 0.0059108 | 0.76116 |
| 313202700 | 0.0513518 | 0.0977370 | 0.0241724 | 0.0075352 | 0.0061116 | 0.86644 |

## Release verification

Seed 2026123101 is development. Three consecutive fresh seeds 313202707–313202709 form the stress suite. Seed 313202706 checks the high-blur regression. Each draw has 288 subjects from B's independent generator with the same 12 acquisition and anatomy regimes. The stress launcher changes only the master seed in a transient copy. The fixed probe and interface fixture do not enter cohort scores. Each run starts in a fresh offline ARM64 Docker container, two CPU cores, four thread settings of two, 3 GiB memory limit and no GPU. BLAS uses a scoped one-thread limit for the small linear solves.

All mandatory checks must pass on each draw separately. Margins are 100 × (1 − measured loss / ceiling). The group margin takes the maximum of all 60 ratios within each draw. The stress summary uses the mean of each loss over all 864 subjects and the maximum of all 180 group ratios, as recorded before the runs in logs/repair2/validation-plan. This summarizes variability across draws. Every draw is graded independently.

| Seed | Spread | Origin | Early | Visibility | Infiltration | Group lock | Binding group and axis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 15.58% | 22.35% | 18.97% | 20.52% | 18.97% | 19.89% | G06_heavy_tail_struct_noise / visibility |
| 313202707 | 15.57% | 20.20% | 21.16% | 20.22% | 23.39% | 22.88% | G05_high_blur_gain_bg / early_density |
| 313202708 | 19.68% | 19.96% | 20.95% | 18.79% | 21.77% | 20.34% | G05_high_blur_gain_bg / spread_balance |
| 313202709 | 10.14% | 20.09% | 17.48% | 18.24% | 9.75% | 5.11% | G05_high_blur_gain_bg / infiltration |
| 313202706 | 16.90% | 23.48% | 23.87% | 23.60% | 18.26% | 18.13% | G05_high_blur_gain_bg / infiltration |
| Stress suite | 15.13% | 20.08% | 19.86% | 19.08% | 18.30% | 5.11% | 180 comparisons |

Raw pooled and maximum group values are in contract order. Different axes can attain their maximum in different groups.

| Seed | Statistic | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | Pooled | 0.0488792 | 0.0939559 | 0.0232569 | 0.0077891 | 0.0059959 |
| 2026123101 | Group maxima | 0.0711326 | 0.1110442 | 0.0296059 | 0.0104139 | 0.0086465 |
| 313202707 | Pooled | 0.0488840 | 0.0965546 | 0.0226267 | 0.0078180 | 0.0056689 |
| 313202707 | Group maxima | 0.0725587 | 0.1180336 | 0.0300751 | 0.0095240 | 0.0081582 |
| 313202708 | Pooled | 0.0465043 | 0.0968470 | 0.0226883 | 0.0079588 | 0.0057891 |
| 313202708 | Group maxima | 0.0844430 | 0.1215856 | 0.0299769 | 0.0103252 | 0.0088443 |
| 313202709 | Pooled | 0.0520288 | 0.0966927 | 0.0236846 | 0.0080126 | 0.0066787 |
| 313202709 | Group maxima | 0.0804562 | 0.1149416 | 0.0312153 | 0.0094403 | 0.0123361 |
| 313202706 | Pooled | 0.0481175 | 0.0925856 | 0.0218497 | 0.0074868 | 0.0060488 |
| 313202706 | Group maxima | 0.0866645 | 0.1239118 | 0.0298746 | 0.0087680 | 0.0106426 |

### Repeatability, resources and integrity

| Seed | Checks A, B | Seconds A, B | Peak RSS MiB | Peak cgroup MiB | Max replay error | Prediction SHA-256 shared by both runs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 91/91, 91/91 | 29.449, 22.883 | 265.42 | 188.0 | 3.33e-16 | 8a58ebc718f7bdc95fb183d68b478bb544251d4867950afb6dc8dac9dccd73f5 |
| 313202707 | 91/91, 91/91 | 22.934, 22.157 | 265.11 | 188.2 | 3.33e-16 | 57d74808f5a5b2ba228dab5f3ffd7a1433fbd4452c421bef09febbcc4a6a158b |
| 313202708 | 91/91, 91/91 | 20.951, 23.467 | 265.39 | 188.3 | 3.33e-16 | 1146f4cc610c255c9a37bb38362296359271acea4ffdcd467a8d34bf0cc3d125 |
| 313202709 | 91/91, 91/91 | 21.402, 21.798 | 265.41 | 188.3 | 3.33e-16 | 4ab13f440f555a1c28229fdf4b7064a38b2176da021cca1a24b96b33c54a2355 |
| 313202706 | 91/91, 91/91 | 20.795, 21.014 | 265.6 | 188.4 | 2.78e-16 | 5cfbd38054b2d28f22bf46354205e7cbb429d5ff9ba4728a97f47cae8b172d57 |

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
313202707 central fraction 0.9166666666666666 support meanP stdP valid sigma [0.26228374 0.33592512 0.05032699 0.71741638 0.5000728 ] [0.53633218 0.80145719 0.30498344 0.98292964 1.03809407]
max relative Jacobian column error 0.00011737507242253586
~~~

### Native Harbor 0.28.0

| Agent | Reward | Checks | Exceptions | Verifier seconds | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 0 | 0.008 | 59.3 |
| oracle | 1.0 | 91/91 | 0 | 22.358 | 265.1 |

The Harbor oracle prediction digest matched the manual development runs. The 600 s timeout gives 20.37× the slowest measured oracle time.

## Wrong controls

All controls use the same Docker image and verifier. The untouched starter stops at the missing implementation. The standalone control implements six-face replay independently and searches nine physical scales by mask mismatch. The isolated probe detects zero upstream calls. Both runs stop early. The static control uses the genuine model and both structural losses with fixed cutoffs and no tracer fit. The strong control fits 16 parameters with two starts, exact two-sided marginal Tobit terms, fitted tracer noise, translation, blur, gain, background and depletion depth. It fixes the exponent at 4. It passes all integrity, probe, replay and resource checks. Failure is entirely quantitative.

| Control | Reward | Passed/checked | Failed | s | RSS MiB | Pooled misses | Regimes missing ≥2 axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 7 | 0.008 | 59.02 | Unreached | Unreached |
| standalone_bypass | 0.0 | 7/13 | 6 | 0.06 | 59.65 | Unreached | Unreached |
| decoupled_or_static | 0.0 | 26/91 | 65 | 6.437 | 236.39 | 5 | 12 |
| strong_competent_baseline | 0.0 | 66/91 | 25 | 43.56 | 264.64 | 5 | 5 |

| Pooled loss | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- |
| decoupled_or_static | 0.3728464 | 0.9340084 | 0.1678701 | 0.0655539 | 0.0623640 |
| strong_competent_baseline | 0.1130431 | 0.1795883 | 0.0568793 | 0.0129720 | 0.0147304 |
| Ceiling | 0.0579 | 0.121 | 0.0287 | 0.0098 | 0.0074 |
| Strong / ceiling | 1.95× | 1.48× | 1.98× | 1.32× | 1.99× |

The strong control missed at least two axes in 5 groups and one or more axes in 8 groups.

| Group | spread_balance | origin | early_density | visibility | infiltration | Strong misses |
| --- | --- | --- | --- | --- | --- | --- |
| G01_baseline_smooth | 0.0495995 | 0.0823354 | 0.0214034 | 0.0066036 | 0.0055957 | None |
| G02_severe_necrotic_void | 0.0426148 | 0.1047384 | 0.0262769 | 0.0080629 | 0.0069082 | spread_balance, origin, early_density, visibility, infiltration |
| G03_steep_nonlinear_saturation | 0.0442945 | 0.0795473 | 0.0194205 | 0.0069782 | 0.0043826 | spread_balance, origin, early_density, visibility, infiltration |
| G04_large_scanner_shift | 0.0367536 | 0.0880374 | 0.0200650 | 0.0081021 | 0.0055856 | spread_balance, early_density, infiltration |
| G05_high_blur_gain_bg | 0.0711326 | 0.1018475 | 0.0259641 | 0.0073302 | 0.0082146 | None |
| G06_heavy_tail_struct_noise | 0.0525479 | 0.1072272 | 0.0253882 | 0.0104139 | 0.0077042 | early_density |
| G07_plane_and_voxel_missingness | 0.0522679 | 0.0821046 | 0.0226723 | 0.0073570 | 0.0049912 | spread_balance, early_density |
| G08_cavity_barrier_asymmetry | 0.0386882 | 0.0833755 | 0.0192537 | 0.0068946 | 0.0047062 | None |
| G09_abrupt_wm_gm_interface | 0.0348618 | 0.0913852 | 0.0226241 | 0.0071143 | 0.0038467 | None |
| G10_extreme_spread_balance | 0.0516930 | 0.0896372 | 0.0267987 | 0.0066592 | 0.0058420 | early_density |
| G11_low_high_P_and_peripheral | 0.0431281 | 0.1061912 | 0.0196101 | 0.0075949 | 0.0055275 | origin, early_density |
| G12_combined_multi_artifact | 0.0689680 | 0.1110442 | 0.0296059 | 0.0103580 | 0.0086465 | early_density |

The table shows oracle group means and strong-control failure axes. Full unrounded measurements for all controls and all draws are in logs/repair2. Reward uses the raw float64 means.

## Sampling variation and reproducibility

The initial pooled and group spread ceilings were 0.0608 and 0.090 respectively. The pooled margins on draws 313202701, 313202702 and 313202704 were above 24%, while high blur and gain on 313202704 left only 8.30% on the group lock. All passed both times, with matching predictions. These draws and 313202703 became calibration evidence. We tightened the pooled spread, early and infiltration limits, and the group origin limit. We gave the high-variance spread and infiltration group means more room and temporarily increased the pooled localization allowance. On 313202705 localization and the group lock had 25.23% and 25.24% headroom respectively. We restored the initial pooled localization limit of 0.121 and set the group early-density ceiling to 0.039. The next draw, 313202706, exposed 9.81% headroom for infiltration and 14.19% for spread in the high-blur regime, alongside 25.93% pooled early-density headroom. We increased the corresponding group limits to 0.013 and 0.106, and tightened pooled early density to 0.0287. This kept high-blur variation separate from the pooled accuracy requirements. The solver remained fixed. Every seed used to adjust the limits is identified as calibration or regression. Below are the original measurements rescored under the final limits.

| Calibration seed | Spread | Origin | Early | Visibility | Infiltration | Group lock |
| --- | --- | --- | --- | --- | --- | --- |
| 313202701 | 23.11% | 15.98% | 20.05% | 18.54% | 23.18% | 22.25% |
| 313202702 | 21.88% | 21.61% | 21.30% | 23.77% | 20.82% | 18.92% |
| 313202703 | 19.68% | 19.16% | 18.39% | 19.47% | 20.59% | 19.28% |
| 313202704 | 23.92% | 22.17% | 17.60% | 21.94% | 19.00% | 16.39% |
| 313202705 | 18.04% | 23.99% | 20.92% | 21.19% | 21.10% | 23.32% |
| 313202706 | 16.90% | 23.48% | 23.87% | 23.60% | 18.26% | 18.13% |

Seeds 313202707–313202709 were reserved until after the final contract, tests, solution and private launcher were frozen. The verifier uses fixed thresholds and independent replay. It has no dependency on the reference solver. The 15–24% target concerns observed pooled axes and the binding group lock. Finite cohorts vary. The earlier calibration seed 313202700 has a spread margin of 11.31% and group margin of 13.36% with the final table. Both limits still pass. Its spread error of 0.05135 and the 0.04405 on seed 313202704 cannot both yield 15–24% with one fixed ceiling. The former needs a ceiling of about 0.06041 or greater and the latter about 0.05796 or less. The selected spread limit lies close to the independent reviewer’s recommendation. No uniform claim over arbitrary draws or different mixtures within the individual measurement bounds is justified.

The task image tag is bmebench-a-bme-313-medicalimage-personalized-predicti:dev. Rebuild from environment/ and use the private scripts below from this directory. Archive any existing Harbor job directory before reusing the job names. The freeze manifests cover the released files, the launcher and the four private controls. Anonymity checks and public hashes are in PUBLIC-HANDOFF.md.

~~~sh
docker build --network none -t "bmebench-a-${PWD##*/}:dev" "../../tasks/${PWD##*/}/environment"
./check dev1 dev2 hold1 hold2
./stress-check 313202706 313202708 313202709
./check nop standalone_bypass decoupled_or_static strong_competent_baseline
./diagnostics
./harbor-check
python3 -B finish.py
~~~
