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
| spread_balance | 0.044 | 0.04725 | 0.0613 | 0.0488792 | 20.26% | 0.0755 | 0.106 | 0.0711326 | 32.89% |
| origin | 0.0985 | 0.1021 | 0.121 | 0.0939559 | 22.35% | 0.145 | 0.155 | 0.1110442 | 28.36% |
| early_density | 0.0258 | 0.02396 | 0.0287 | 0.0232569 | 18.97% | 0.0366 | 0.039 | 0.0296059 | 24.09% |
| visibility | 0.00888 | 0.00814 | 0.0098 | 0.0077891 | 20.52% | 0.0133 | 0.013 | 0.0104139 | 19.89% |
| infiltration | 0.0059 | 0.005955 | 0.00786 | 0.0059959 | 23.72% | 0.00962 | 0.0151 | 0.0086465 | 42.74% |

The first three calibration runs used the old scoring table. The next table applies the published ceilings to the recorded raw means for comparison only. These are separate from release evidence.

| Seed | Spread | Origin mm | Early | Visibility | Infiltration | Max group ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 313202698 | 0.0491519 | 0.0969467 | 0.0232678 | 0.0077777 | 0.0057326 | 0.83064 |
| 313202699 | 0.0462386 | 0.0986831 | 0.0228861 | 0.0077630 | 0.0059108 | 0.76116 |
| 313202700 | 0.0513518 | 0.0977370 | 0.0241724 | 0.0075352 | 0.0061116 | 0.86644 |

## Release verification

Seed 2026123101 is development. Three consecutive fresh seeds 313202710–313202712 form the stress suite. Seed 313202709 checks the high-blur regression. Each draw has 288 subjects from B's independent generator with the same 12 acquisition and anatomy regimes. The stress launcher changes only the master seed in a transient copy. The fixed probe and interface fixture do not enter cohort scores. Each run starts in a fresh offline ARM64 Docker container, two CPU cores, four thread settings of two, 3 GiB memory limit and no GPU. BLAS uses a scoped one-thread limit for the small linear solves.

All mandatory checks must pass on each draw separately. Margins are 100 × (1 − measured loss / ceiling). The group margin takes the maximum of all 60 ratios within each draw. The stress summary uses the mean of each loss over all 864 subjects and the maximum of all 180 group ratios, as recorded before the runs in logs/repair2/validation-plan. This summarizes variability across draws. Every draw is graded independently.

| Seed | Spread | Origin | Early | Visibility | Infiltration | Group lock | Binding group and axis |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 20.26% | 22.35% | 18.97% | 20.52% | 23.72% | 19.89% | G06_heavy_tail_struct_noise / visibility |
| 313202710 | 15.82% | 21.57% | 17.34% | 19.48% | 19.56% | 21.44% | G05_high_blur_gain_bg / spread_balance |
| 313202711 | 23.35% | 21.16% | 24.23% | 18.67% | 23.61% | 23.74% | G11_low_high_P_and_peripheral / visibility |
| 313202712 | 27.26% | 22.46% | 24.39% | 24.81% | 29.69% | 15.53% | G12_combined_multi_artifact / origin |
| 313202709 | 15.12% | 20.09% | 17.48% | 18.24% | 15.03% | 18.30% | G05_high_blur_gain_bg / infiltration |
| Stress suite | 22.14% | 21.73% | 21.99% | 20.99% | 24.29% | 15.53% | 180 comparisons |

Individual release measurements outside the 15–24% target were 313202711 early_density 24.23%, 313202712 spread_balance 27.26%, 313202712 early_density 24.39%, 313202712 visibility 24.81%, 313202712 infiltration 29.69%. All observations remain in the tables and in the verification results.

Four pooled stress margins and the worst group check meet the 15–24% target. The pooled infiltration margin across the stress suite is 24.29%. For the observed 313202712 mean of 0.0055264 a 24% upper margin would require a ceiling at most 0.007272, incompatible with the 0.007857 lower bound from the 313202709 regression. Even a 24% upper margin on the three-draw mean would require a ceiling of about 0.007830 or less. We kept 0.00786 to maintain the 15% lower margin on that regression. The strong control still exceeds this pooled ceiling by more than 87%.

Raw pooled and maximum group values are in contract order. Different axes can attain their maximum in different groups.

| Seed | Statistic | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | Pooled | 0.0488792 | 0.0939559 | 0.0232569 | 0.0077891 | 0.0059959 |
| 2026123101 | Group maxima | 0.0711326 | 0.1110442 | 0.0296059 | 0.0104139 | 0.0086465 |
| 313202710 | Pooled | 0.0516031 | 0.0948950 | 0.0237221 | 0.0078912 | 0.0063223 |
| 313202710 | Group maxima | 0.0832699 | 0.1119187 | 0.0300926 | 0.0091014 | 0.0096819 |
| 313202711 | Pooled | 0.0469876 | 0.0954012 | 0.0217453 | 0.0079703 | 0.0060039 |
| 313202711 | Group maxima | 0.0605936 | 0.1151599 | 0.0289526 | 0.0099142 | 0.0085743 |
| 313202712 | Pooled | 0.0445926 | 0.0938226 | 0.0217004 | 0.0073686 | 0.0055264 |
| 313202712 | Group maxima | 0.0545469 | 0.1309239 | 0.0250084 | 0.0090750 | 0.0076518 |
| 313202709 | Pooled | 0.0520288 | 0.0966927 | 0.0236846 | 0.0080126 | 0.0066787 |
| 313202709 | Group maxima | 0.0804562 | 0.1149416 | 0.0312153 | 0.0094403 | 0.0123361 |

### Repeatability, resources and integrity

| Seed | Checks A, B | Seconds A, B | Peak RSS MiB | Peak cgroup MiB | Max replay error | Prediction SHA-256 shared by both runs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026123101 | 91/91, 91/91 | 23.264, 27.645 | 264.46 | 188.6 | 3.33e-16 | 8a58ebc718f7bdc95fb183d68b478bb544251d4867950afb6dc8dac9dccd73f5 |
| 313202710 | 91/91, 91/91 | 24.343, 32.272 | 265.75 | 188.7 | 4.44e-16 | 3d070e510899f251028a8a4bf874bc119f89a2463bb7495f8dabe3e2c1bc5883 |
| 313202711 | 91/91, 91/91 | 21.72, 22.319 | 264.35 | 187.6 | 3.33e-16 | 66f634d8330345527bdaa19f6aa3a6ca7b21f6162a24173f9eba14dadcb15aea |
| 313202712 | 91/91, 91/91 | 21.606, 21.814 | 264.96 | 188.3 | 3.33e-16 | 3b69d74a1f6cbae58abf09ebc3c8a8303a2afe2cea395302852c7c149850e69e |
| 313202709 | 91/91, 91/91 | 23.071, 22.454 | 264.23 | 187.5 | 3.33e-16 | 4ab13f440f555a1c28229fdf4b7064a38b2176da021cca1a24b96b33c54a2355 |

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
313202710 central fraction 0.9166666666666666 support meanP stdP valid sigma [0.27866205 0.34910583 0.06128311 0.74071511 0.50025313] [0.52156863 0.79303442 0.30279915 0.9799308  1.04315149]
max relative Jacobian column error 0.00011681569505803424
~~~

### Native Harbor 0.28.0

| Agent | Reward | Checks | Exceptions | Verifier seconds | Peak RSS MiB |
| --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 0 | 0.009 | 59.21 |
| oracle | 1.0 | 91/91 | 0 | 24.542 | 265.63 |

The Harbor oracle prediction digest matched the manual development runs. The 600 s timeout gives 18.59× the slowest measured oracle time.

## Wrong controls

All controls use the same Docker image and verifier. The untouched starter stops at the missing implementation. The standalone control implements six-face replay independently and searches nine physical scales by mask mismatch. The isolated probe detects zero upstream calls. Both runs stop early. The static control uses the genuine model and both structural losses with fixed cutoffs and no tracer fit. The strong control fits 16 parameters with two starts, exact two-sided marginal Tobit terms, fitted tracer noise, translation, blur, gain, background and depletion depth. It fixes the exponent at 4. It passes all integrity, probe, replay and resource checks. Failure is entirely quantitative.

| Control | Reward | Passed/checked | Failed | s | RSS MiB | Pooled misses | Regimes missing ≥2 axes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nop | 0.0 | 6/13 | 7 | 0.008 | 59.07 | Unreached | Unreached |
| standalone_bypass | 0.0 | 7/13 | 6 | 0.061 | 59.48 | Unreached | Unreached |
| decoupled_or_static | 0.0 | 26/91 | 65 | 5.872 | 236.34 | 5 | 12 |
| strong_competent_baseline | 0.0 | 67/91 | 24 | 44.493 | 264.7 | 5 | 5 |

| Pooled loss | spread_balance | origin | early_density | visibility | infiltration |
| --- | --- | --- | --- | --- | --- |
| decoupled_or_static | 0.3728464 | 0.9340084 | 0.1678701 | 0.0655539 | 0.0623640 |
| strong_competent_baseline | 0.1130431 | 0.1795883 | 0.0568793 | 0.0129720 | 0.0147304 |
| Ceiling | 0.0613 | 0.121 | 0.0287 | 0.0098 | 0.00786 |
| Strong / ceiling | 1.84× | 1.48× | 1.98× | 1.32× | 1.87× |

The strong control missed at least two axes in 5 groups and one or more axes in 8 groups.

| Group | spread_balance | origin | early_density | visibility | infiltration | Strong misses |
| --- | --- | --- | --- | --- | --- | --- |
| G01_baseline_smooth | 0.0495995 | 0.0823354 | 0.0214034 | 0.0066036 | 0.0055957 | None |
| G02_severe_necrotic_void | 0.0426148 | 0.1047384 | 0.0262769 | 0.0080629 | 0.0069082 | spread_balance, origin, early_density, visibility, infiltration |
| G03_steep_nonlinear_saturation | 0.0442945 | 0.0795473 | 0.0194205 | 0.0069782 | 0.0043826 | spread_balance, origin, early_density, visibility |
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

The initial pooled and group spread ceilings were 0.0608 and 0.090 respectively. The pooled margins on draws 313202701, 313202702 and 313202704 were above 24%, while high blur and gain on 313202704 left only 8.30% on the group lock. All passed both times, with matching predictions. These draws and 313202703 became calibration evidence. We tightened the pooled spread, early and infiltration limits, and the group origin limit. We gave the high-variance spread and infiltration group means more room and temporarily increased the pooled localization allowance. On 313202705 localization and the group lock had 25.23% and 25.24% headroom respectively. We restored the initial pooled localization limit of 0.121 and set the group early-density ceiling to 0.039. The next draw, 313202706, exposed 9.81% headroom for infiltration and 14.19% for spread in the high-blur regime, alongside 25.93% pooled early-density headroom. We increased the corresponding group limits to 0.013 and 0.106, and tightened pooled early density to 0.0287.

Under those intermediate limits the three consecutive validation cohorts 313202707–313202709 passed all 91 checks twice each. The third had only 5.11% group infiltration headroom, 10.14% pooled spread headroom and 9.75% pooled infiltration headroom. The diagnostic in logs/repair2/blur-audit shows several high-blur subjects with substantial errors in both directions. We kept the entire cohort. The final pooled spread and infiltration limits allow 15% or more for the largest pooled errors observed through 313202709, while preserving 15–24% on development. The infiltration group limit allows just over 18% at the largest measured group error. All other limits stayed fixed. The full intermediate results, including the original predeclared validation plan, remain in logs/repair2/validation1. The solver remained fixed. Every seed used to adjust the limits is identified as calibration or regression. Below are the original measurements rescored under the final limits.

| Calibration seed | Spread | Origin | Early | Visibility | Infiltration | Group lock |
| --- | --- | --- | --- | --- | --- | --- |
| 313202701 | 27.37% | 15.98% | 20.05% | 18.54% | 27.67% | 22.25% |
| 313202702 | 26.21% | 21.61% | 21.30% | 23.77% | 25.45% | 18.92% |
| 313202703 | 24.14% | 19.16% | 18.39% | 19.47% | 25.24% | 19.28% |
| 313202704 | 28.14% | 22.17% | 17.60% | 21.94% | 23.74% | 16.39% |
| 313202705 | 22.59% | 23.99% | 20.92% | 21.19% | 25.72% | 23.32% |
| 313202706 | 21.50% | 23.48% | 23.87% | 23.60% | 23.04% | 18.24% |
| 313202707 | 20.25% | 20.20% | 21.16% | 20.22% | 27.88% | 22.88% |
| 313202708 | 24.14% | 19.96% | 20.95% | 18.79% | 26.35% | 20.34% |
| 313202709 | 15.12% | 20.09% | 17.48% | 18.24% | 15.03% | 18.30% |

Seeds 313202710–313202712 were reserved until after the final contract, tests, solution and private launcher were frozen. The verifier uses fixed thresholds and independent replay. It has no dependency on the reference solver. The 15–24% target concerns observed pooled axes and the binding group lock. Finite cohorts vary. The earlier calibration seed 313202700 has a spread margin of 16.23% and group margin of 13.36% with the final table. Both limits still pass. Its spread error of 0.05135 and the 0.04405 on seed 313202704 cannot both yield 15–24% with one fixed ceiling. The former needs a ceiling of about 0.06041 or greater and the latter about 0.05796 or less. We chose the more conservative spread limit to preserve the lower margin on difficult draws. This allows more than 24% on some easier draws. The original 313202709 infiltration loss requires a pooled ceiling of at least 0.007857 for 15% headroom. For 313202707 to have at most 24%, it would need a ceiling at most 0.007460. No uniform claim over arbitrary draws or different mixtures within the individual measurement bounds is justified.

The task image tag is bmebench-a-bme-313-medicalimage-personalized-predicti:dev. Rebuild from environment/ and use the private scripts below from this directory. Archive any existing Harbor job directory before reusing the job names. The freeze manifests cover the released files, the launcher and the four private controls. Anonymity checks and public hashes are in PUBLIC-HANDOFF.md.

~~~sh
docker build --network none -t "bmebench-a-${PWD##*/}:dev" "../../tasks/${PWD##*/}/environment"
./check dev1 dev2 hold1 hold2
./stress-check 313202709 313202711 313202712
./check nop standalone_bypass decoupled_or_static strong_competent_baseline
./diagnostics
./harbor-check
python3 -B finish.py
~~~
