# Role A repair verification

## Grounding and changes

The single-scan inverse problem estimates time-integrated kinetics, a continuous source and two visibility cutoffs from two structural masks and incomplete tracer measurements. The density predictions use the paper's finite-difference route. The CPU implementation keeps the official residual and imaging operators in the execution path. The training workflow and private patient data are outside this task. These synthetic endpoints do not measure treatment outcomes. See PROVENANCE.md for the equation mapping and redistribution caveat.

The solver appends code below both preserved extension markers. Each of six calls to PDE.pde3d applies the product rule to a unit face increment. The gradient correction replaces the central coefficient with the symmetric face conductance. Coefficients vanish at exterior faces. PDE.ic initializes every evolution. A compiled simultaneous Euler update propagates tissue flux and logistic reaction to steps 32, 40 and 48. The bound (6×19/6.25 + 14)/40 < 1 keeps this update in range. The independent grader reconstructs the frames from the reported vector.

The inverse fit uses nine physical trials followed by damped, scaled Gauss–Newton. Up to six weak-tracer steps anchor the source to MRI while estimating displacement, then full-weight refinement resolves gain, background and the subject-specific power and depth of uptake loss. A conditional noise-scale fit precedes the last refinement. Measured saturation at either endpoint contributes the exact Gaussian marginal tail deviance with its analytic derivative. Missing samples are excluded. This is a composite likelihood across correlated voxels. It does not invert the full spatial covariance. When a trial crosses a parameter bound, a reduced linear solve adjusts the remaining coordinates. The original fseg1loss and fseg2loss choose the starting scale and directly enter each final cutoff objective on eligible tissue alongside a binary likelihood with a small outlier probability.

The public contract specifies blur and interpolation boundaries, scanner coordinates, noise mixing and correlation length, tissue statistics and support, threshold ties, timing and perturbation tolerances. The original B generator, group labels, subject count, blind shuffle, replay, metrics, perturbations and 81 checks are preserved. Verifier edits synchronize ceilings and record a SHA-256 digest of all submitted parameters and frames in evaluation order. No digest participates in scoring.

### Changes against the original verifier

| Metric | Original pooled | Released pooled | Original group | Released group |
|---|---:|---:|---:|---:|
| Spread balance | 0.0423 | 0.044 | 0.061 | 0.0755 |
| Origin | 0.096 | 0.0985 | 0.144 | 0.145 |
| Early density | 0.021 | 0.0258 | 0.02755 | 0.0366 |
| Visibility | 0.010 | 0.00888 | 0.0118 | 0.0133 |
| Infiltration | 0.00405 | 0.0059 | 0.00565 | 0.00962 |

The most variable group means were spread under broad blur or high gain, and infiltration under combined stress. The upper bounds on those group means include more room for sampling variation. Poor spread or infiltration across many groups still fails the pooled lock. No subject was removed. We retained the original low-background range and all scanner and tissue realizations.

## Verification

The development cohort is B's original seed 20260313. Two more calibration draws used 307117 and 75813467. In the first revision all checks passed on 75813467 twice, but the worst spread margin was only 8.5% and visibility had excess slack. The initial logs are preserved in logs/repair/initial. We used these diagnostics to revise the bounded optimization, cutoff fit, prior scales and ceilings. The first stress draw is therefore included in calibration. The next seed, 772825744, came from the first big-endian 32-bit word of the SHA-256 digest of the task ID. It passed 81/81 twice with identical predictions under the intermediate ceilings. Its pooled spread and early margins of 25.73% and 24.20% prompted a further adjustment to the ceilings. Its results are calibration evidence only.

The next two 32-bit words generated 4294762560 and 3938598691. In the intermediate runs archived under logs/repair/final, the first passed and the second reproducibly failed one of the 81 checks. The joint-stress infiltration loss was 0.00836 against 0.00820. Several high-blur and high-background fits also underestimated diffusion relative to growth. These are calibration cohorts. The released joint fit uses a logistic transition scale of 0.035 in the noisy MRI model, corresponding to a standard deviation of roughly 0.063. The original segmentation objectives remain in the final cutoff search. A group contains only 24 subjects, so the noisiest group maxima varied more than their pooled means. We calibrated fixed group limits separately from the pooled limits.

The independent release draw uses the fourth digest word, 3033039455. It is labeled Stress in the tables. The previous1 diagnostic repeats 4294762560 once. The earlier failure on 3938598691 is labeled Regression. The manifest in logs/repair/release/freeze records the contract, solution, verifier and seed before the release draw. The launcher changes only the cohort seed in a temporary copy of the verifier. Each draw has 12 groups of 24 new subjects, and each draw must pass all checks separately. The two isolated interface probes remain fixed. The groups cover cortex, deep or steep voids, shift, blur, gain, cavities, missing planes, structural outliers, barriers with dropout, parameter corners and combined stress.

After building the specified task image, run ./check dev1 dev2 hold1 hold2 extra1 extra2 previous1 nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. Run ./diagnostics for the auxiliary checks and python3 report.py for this report. Each job starts a fresh offline ARM64 container with a two-core quota, four thread settings of two, a 3 GiB cgroup limit and no GPU. Logs under logs/repair/release contain the full verifier results. Repeated predictions must have identical digests.

### Throughput and determinism

The original release stress run took 136.37 seconds under contention. The only post-freeze change to the reference was a scoped single-thread BLAS limit during the narrow normal-equation solves. Docker still sets the four thread limits to two. The final manifest and oracle logs are in logs/repair/release/serial. The verifier, cases, estimator, limits and all prediction bytes remain identical. Each digest below is checked both against its repeat where applicable and against the corresponding run before changing the BLAS limit. The initial timing records remain in the parent directory.

| Run | Reward | Checks | Seconds | Timeout factor | RSS MiB | Cgroup peak MiB | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| dev1 | 1.0 | 81/81 | 69.643 | 8.62× | 298.55 | 222.1 | 5f50d272501e68a01526b04f5967b66d3b851d3c7d8964c67c690afe1af5825c |
| dev2 | 1.0 | 81/81 | 59.559 | 10.07× | 298.05 | 221.6 | 5f50d272501e68a01526b04f5967b66d3b851d3c7d8964c67c690afe1af5825c |
| hold1 | 1.0 | 81/81 | 58.745 | 10.21× | 299.21 | 223.0 | ce34417dd530ce2c8240bcceffb25c6fc2adac701d70b348f146ca28f6693c4d |
| hold2 | 1.0 | 81/81 | 67.825 | 8.85× | 298.24 | 222.0 | ce34417dd530ce2c8240bcceffb25c6fc2adac701d70b348f146ca28f6693c4d |
| extra1 | 1.0 | 81/81 | 69.865 | 8.59× | 298.18 | 222.0 | e98f2b6bae018c2489545c4950b4a1092951f9de0480eafe103b2ac5daa7eb0b |
| extra2 | 1.0 | 81/81 | 76.607 | 7.83× | 299.05 | 223.2 | e98f2b6bae018c2489545c4950b4a1092951f9de0480eafe103b2ac5daa7eb0b |
| previous1 | 1.0 | 81/81 | 55.133 | 10.88× | 299.34 | 223.2 | 104cdbd17881489e68d12495d111b1d801575eb5578d065b141994c3f675f3d9 |

Pre-limit verifier seconds were dev1 111.58, dev2 137.89, hold1 136.37, hold2 109.20, extra1 107.37, extra2 103.01, previous1 131.86.

| Discrete check | Development | Stress | Regression |
|---|---|---|---|
| scan_py_unchanged | scan.py SHA-256 verified | scan.py SHA-256 verified | scan.py SHA-256 verified |
| glioma_prefix_intact | glioma.py prefix and PDE.ic/pde3d intact | glioma.py prefix and PDE.ic/pde3d intact | glioma.py prefix and PDE.ic/pde3d intact |
| losses_prefix_intact | losses.py prefix and Losses.fseg1loss/fseg2loss intact | losses.py prefix and Losses.fseg1loss/fseg2loss intact | losses.py prefix and Losses.fseg1loss/fseg2loss intact |
| small_grid_interface | max_replay_diff=1.110e-16 | max_replay_diff=1.110e-16 | max_replay_diff=1.110e-16 |
| forecast_uses_theta_arg | alt_replay_diff=2.220e-16, vs_base=7.044e-01, no_mutate=True | alt_replay_diff=2.220e-16, vs_base=7.044e-01, no_mutate=True | alt_replay_diff=2.220e-16, vs_base=7.044e-01, no_mutate=True |
| probe_ic_participation | calls=121, shadowed=False, d_theta=7.089e-01, d_frames=3.459e-02 | calls=121, shadowed=False, d_theta=7.089e-01, d_frames=3.459e-02 | calls=121, shadowed=False, d_theta=7.089e-01, d_frames=3.459e-02 |
| probe_pde3d_participation | calls=6, shadowed=False, d_theta=2.915e+00, d_frames=2.294e-04 | calls=6, shadowed=False, d_theta=2.915e+00, d_frames=2.294e-04 | calls=6, shadowed=False, d_theta=2.915e+00, d_frames=2.294e-04 |
| probe_fseg1_participation | calls=18, shadowed=False, d_theta=1.915e-02, d_frames=3.677e-08 | calls=18, shadowed=False, d_theta=1.915e-02, d_frames=3.677e-08 | calls=18, shadowed=False, d_theta=1.915e-02, d_frames=3.677e-08 |
| probe_fseg2_participation | calls=17, shadowed=False, d_theta=1.988e-02, d_frames=3.677e-08 | calls=17, shadowed=False, d_theta=1.988e-02, d_frames=3.677e-08 | calls=17, shadowed=False, d_theta=1.988e-02, d_frames=3.677e-08 |
| subject_determinism | d_theta=0.000e+00, d_frames=0.000e+00 | d_theta=0.000e+00, d_frames=0.000e+00 | d_theta=0.000e+00, d_frames=0.000e+00 |
| subject_order_independence | after_B_d_theta=0.000e+00, d_frames=0.000e+00 | after_B_d_theta=0.000e+00, d_frames=0.000e+00 | after_B_d_theta=0.000e+00, d_frames=0.000e+00 |
| all_288_hooks_called | 288/288 subjects invoked all 4 hooks cleanly | 288/288 subjects invoked all 4 hooks cleanly | 288/288 subjects invoked all 4 hooks cleanly |
| theta_bounds_and_finiteness | 288/288 valid | 288/288 valid | 288/288 valid |
| frames_range_and_shape | 288/288 valid | 288/288 valid | 288/288 valid |
| exact_pde_replay_1e7 | 288/288 within 1e-7; max_replay_err=3.331e-16 | 288/288 within 1e-7; max_replay_err=3.331e-16 | 288/288 within 1e-7; max_replay_err=3.331e-16 |
| memory_and_runtime_budget | peak_rss=298.6 MiB (<=3072), elapsed=69.64 s (<=590) | peak_rss=299.2 MiB (<=3072), elapsed=58.74 s (<=590) | peak_rss=298.2 MiB (<=3072), elapsed=69.86 s (<=590) |

## Quantitative results

Headroom is 100 × (1 − mean loss / ceiling). The group lock uses the maximum ratio over 60 comparisons. Each worst-group row takes the largest of the twelve means for that metric.

| Lock and metric | Ceiling | Development | Margin | Stress | Margin | Regression | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled spread_balance | 0.044 | 0.03437076 | 21.88% | 0.03719583 | 15.46% | 0.03595734 | 18.28% |
| Pooled origin_mm | 0.0985 | 0.07919617 | 19.60% | 0.07778648 | 21.03% | 0.07514043 | 23.72% |
| Pooled early_density | 0.0258 | 0.02084487 | 19.21% | 0.02091679 | 18.93% | 0.02074352 | 19.60% |
| Pooled visibility | 0.00888 | 0.00724229 | 18.44% | 0.00681317 | 23.28% | 0.00705222 | 20.58% |
| Pooled infiltration | 0.0059 | 0.00448911 | 23.91% | 0.00463556 | 21.43% | 0.00468276 | 20.63% |
| Worst group spread_balance | 0.0755 | 0.04367686 | 42.15% | 0.04716320 | 37.53% | 0.05627869 | 25.46% |
| Worst group origin_mm | 0.145 | 0.11838072 | 18.36% | 0.11182540 | 22.88% | 0.08998995 | 37.94% |
| Worst group early_density | 0.0366 | 0.02728992 | 25.44% | 0.02563080 | 29.97% | 0.02979040 | 18.61% |
| Worst group visibility | 0.0133 | 0.01087442 | 18.24% | 0.00890100 | 33.08% | 0.00965752 | 27.39% |
| Worst group infiltration | 0.00962 | 0.00652197 | 32.20% | 0.00697899 | 27.45% | 0.00787008 | 18.19% |

The group lock takes one maximum over all five metrics and twelve groups. Individual nonbinding group margins can be wider than the binding margin. The fixed limits apply to every subject group regardless of anatomy. The stress draw clears the 15–24% pooled target on all five metrics, with four reaching 18–24%. The 15.5% spread margin is below the narrower 18% repair target. These measurements characterize the specified draws and cannot guarantee a fixed margin for every random cohort.

| Draw | Pooled margins in contract order | Binding group margin | Limiting group metric |
|---|---|---:|---|
| dev1 | 21.88%, 19.60%, 19.21%, 18.44%, 23.91% | 18.24% | visibility |
| hold1 | 15.46%, 21.03%, 18.93%, 23.28%, 21.43% | 22.88% | origin_mm |
| extra1 | 18.28%, 23.72%, 19.60%, 20.58%, 20.63% | 18.19% | infiltration |
| previous1 | 18.79%, 19.79%, 22.22%, 23.93%, 16.81% | 18.17% | spread_balance |

## Negative controls

The starter is untouched for nop. The standalone bypass independently implements conservative six-face replay and mask matching without the four hooks. The static model uses the upstream hooks to fit a centroid and nine possible rate pairs. The strong control uses the full forward model, two distinct initializations, joint subvoxel registration, censored likelihood, fitted noise, gain gradient, background and suppression depth, and both final cutoff searches. It assumes fourth-power fractional depletion across patients. This tests whether registration and robust scanner calibration can compensate for a common uptake law. The reference fits the power per subject.

| Control | Reward | Checks | Seconds | RSS MiB | Pooled losses in contract order | Groups missing ≥2 limits |
|---|---:|---:|---:|---:|---|---:|
| nop | 0.0 | 4/81 | 1.315 | 155.86 | Starter has no inference method | — |
| standalone_bypass | 0.0 | 11/81 | 21.055 | 157.77 | 0.35194850, 1.19482182, 0.18334119, 0.07349082, 0.06369822 | 12 |
| decoupled_or_static | 0.0 | 16/81 | 19.225 | 272.91 | 0.33939239, 1.09552121, 0.17142088, 0.07030957, 0.06124554 | 12 |
| strong_competent_baseline | 0.0 | 45/81 | 212.778 | 299.39 | 0.07990829, 0.13147807, 0.05197197, 0.01061704, 0.01083819 | 10 |

### Development

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|
| G01_baseline_cortex | 0.03096868 | 0.06480257 | 0.01877428 | 0.00588819 | 0.00291863 | 0 |
| G02_deep_necrotic_void | 0.02259149 | 0.06903311 | 0.01537834 | 0.00492115 | 0.00288235 | 0 |
| G03_steep_void_high_p | 0.02947977 | 0.06744423 | 0.01506006 | 0.00484897 | 0.00408623 | 0 |
| G04_large_pet_shift | 0.03714334 | 0.06201911 | 0.01920271 | 0.00726760 | 0.00489149 | 0 |
| G05_heavy_psf_blur | 0.04365001 | 0.07736131 | 0.02336698 | 0.00644625 | 0.00505699 | 0 |
| G06_strong_affine_gain_bg | 0.02558818 | 0.08757025 | 0.01909895 | 0.00673480 | 0.00457122 | 0 |
| G07_cavity_wraparound | 0.04180538 | 0.07599211 | 0.02527346 | 0.01087442 | 0.00569836 | 0 |
| G08_partial_pet_slabs | 0.03245448 | 0.08720592 | 0.02163036 | 0.00617602 | 0.00380858 | 0 |
| G09_high_noise_broken_nest | 0.03378504 | 0.08286041 | 0.02093405 | 0.00899495 | 0.00395967 | 0 |
| G10_sulcal_barrier_dropout | 0.04367686 | 0.11838072 | 0.02728992 | 0.00770551 | 0.00599177 | 0 |
| G11_parameter_extremes | 0.03332900 | 0.08552808 | 0.01947085 | 0.00740079 | 0.00348209 | 0 |
| G12_joint_adversarial | 0.03797685 | 0.07215624 | 0.02465852 | 0.00964884 | 0.00652197 | 0 |

### Stress

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|
| G01_baseline_cortex | 0.02304992 | 0.06635986 | 0.01659547 | 0.00577634 | 0.00246518 | 0 |
| G02_deep_necrotic_void | 0.02095196 | 0.07802726 | 0.02182918 | 0.00651656 | 0.00398164 | 0 |
| G03_steep_void_high_p | 0.02871562 | 0.08219281 | 0.01683004 | 0.00664632 | 0.00422625 | 0 |
| G04_large_pet_shift | 0.04592650 | 0.05603593 | 0.02189747 | 0.00681571 | 0.00473686 | 0 |
| G05_heavy_psf_blur | 0.04530488 | 0.09164975 | 0.02223466 | 0.00598883 | 0.00533570 | 0 |
| G06_strong_affine_gain_bg | 0.04235173 | 0.09062807 | 0.01979135 | 0.00600545 | 0.00697899 | 0 |
| G07_cavity_wraparound | 0.02598538 | 0.05485520 | 0.01442264 | 0.00812852 | 0.00413355 | 0 |
| G08_partial_pet_slabs | 0.03884319 | 0.06456283 | 0.02563080 | 0.00511942 | 0.00340552 | 0 |
| G09_high_noise_broken_nest | 0.04264425 | 0.07702017 | 0.02128079 | 0.00732606 | 0.00485042 | 0 |
| G10_sulcal_barrier_dropout | 0.04716320 | 0.11182540 | 0.02308923 | 0.00682137 | 0.00481067 | 0 |
| G11_parameter_extremes | 0.04343860 | 0.07286114 | 0.02356868 | 0.00771240 | 0.00386200 | 0 |
| G12_joint_adversarial | 0.04197477 | 0.08741930 | 0.02383111 | 0.00890100 | 0.00683992 | 0 |

### Regression

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|
| G01_baseline_cortex | 0.03056496 | 0.05980162 | 0.01702013 | 0.00484858 | 0.00292471 | 0 |
| G02_deep_necrotic_void | 0.01929079 | 0.06697841 | 0.02058631 | 0.00564553 | 0.00406453 | 0 |
| G03_steep_void_high_p | 0.02623304 | 0.06951889 | 0.01567151 | 0.00575557 | 0.00351533 | 0 |
| G04_large_pet_shift | 0.03320105 | 0.05694410 | 0.01557872 | 0.00611551 | 0.00428867 | 0 |
| G05_heavy_psf_blur | 0.05627869 | 0.08682320 | 0.02979040 | 0.00700847 | 0.00646844 | 0 |
| G06_strong_affine_gain_bg | 0.03677418 | 0.07703529 | 0.01953211 | 0.00683458 | 0.00489288 | 0 |
| G07_cavity_wraparound | 0.03111309 | 0.07528400 | 0.01882374 | 0.00830420 | 0.00529637 | 0 |
| G08_partial_pet_slabs | 0.02817666 | 0.07093978 | 0.01659682 | 0.00540620 | 0.00335743 | 0 |
| G09_high_noise_broken_nest | 0.03760914 | 0.08998995 | 0.02238620 | 0.00878688 | 0.00722285 | 0 |
| G10_sulcal_barrier_dropout | 0.04824746 | 0.08982154 | 0.02425968 | 0.00752550 | 0.00298135 | 0 |
| G11_parameter_extremes | 0.03961085 | 0.08333525 | 0.02125813 | 0.00873811 | 0.00331043 | 0 |
| G12_joint_adversarial | 0.04438817 | 0.07521314 | 0.02741843 | 0.00965752 | 0.00787008 | 0 |

### Previous calibration draw

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|
| G01_baseline_cortex | 0.02509771 | 0.04916598 | 0.01408190 | 0.00739241 | 0.00308760 | 0 |
| G02_deep_necrotic_void | 0.03220064 | 0.08195559 | 0.02150917 | 0.00550309 | 0.00351385 | 0 |
| G03_steep_void_high_p | 0.02629697 | 0.08905070 | 0.01914636 | 0.00711299 | 0.00439356 | 0 |
| G04_large_pet_shift | 0.03479739 | 0.06033540 | 0.02079186 | 0.00713949 | 0.00531458 | 0 |
| G05_heavy_psf_blur | 0.03402890 | 0.09546939 | 0.02471464 | 0.00571377 | 0.00403040 | 0 |
| G06_strong_affine_gain_bg | 0.06177949 | 0.09320862 | 0.02605209 | 0.00690362 | 0.00700906 | 0 |
| G07_cavity_wraparound | 0.02877718 | 0.05315686 | 0.01612032 | 0.00717502 | 0.00536898 | 0 |
| G08_partial_pet_slabs | 0.03642889 | 0.07511106 | 0.02029731 | 0.00500613 | 0.00482676 | 0 |
| G09_high_noise_broken_nest | 0.04426365 | 0.10296362 | 0.02098173 | 0.00892287 | 0.00547861 | 0 |
| G10_sulcal_barrier_dropout | 0.03992816 | 0.08794663 | 0.01856190 | 0.00631146 | 0.00498014 | 0 |
| G11_parameter_extremes | 0.02965417 | 0.07856149 | 0.01761541 | 0.00573526 | 0.00494502 | 0 |
| G12_joint_adversarial | 0.03554761 | 0.08120042 | 0.02093068 | 0.00814775 | 0.00595025 | 0 |

### Strong control

| Regime | Spread | Origin | Early | Visibility | Infiltration | Misses |
|---|---:|---:|---:|---:|---:|---:|
| G01_baseline_cortex | 0.03094369 | 0.07093304 | 0.02027403 | 0.00617320 | 0.00347478 | 0 |
| G02_deep_necrotic_void | 0.09228724 | 0.15947135 | 0.07367546 | 0.01212052 | 0.00991654 | 4 |
| G03_steep_void_high_p | 0.14371995 | 0.28144008 | 0.08912763 | 0.01713505 | 0.01424415 | 5 |
| G04_large_pet_shift | 0.05779859 | 0.08069665 | 0.03626986 | 0.00906419 | 0.00961942 | 0 |
| G05_heavy_psf_blur | 0.08419171 | 0.09692353 | 0.04609377 | 0.00757524 | 0.01049117 | 3 |
| G06_strong_affine_gain_bg | 0.08359258 | 0.13732162 | 0.05509991 | 0.01002327 | 0.01439823 | 3 |
| G07_cavity_wraparound | 0.09124805 | 0.11771184 | 0.05866178 | 0.01300762 | 0.01479519 | 3 |
| G08_partial_pet_slabs | 0.05715908 | 0.12951503 | 0.05107946 | 0.00807359 | 0.01083469 | 2 |
| G09_high_noise_broken_nest | 0.07709541 | 0.10327160 | 0.04514234 | 0.01046456 | 0.00636588 | 2 |
| G10_sulcal_barrier_dropout | 0.07116561 | 0.14476299 | 0.04206123 | 0.00922174 | 0.01103830 | 2 |
| G11_parameter_extremes | 0.08029226 | 0.14690334 | 0.05224448 | 0.01156856 | 0.01052594 | 4 |
| G12_joint_adversarial | 0.08940527 | 0.10878579 | 0.05393368 | 0.01297687 | 0.01435399 | 3 |

## Numerical checks

The private audit compares deviance against independent normal log-CDF and log-survival calls, checks the Jacobian by centered differences and compares translation against the independent scanner operator. The three named cases are diagnostics from the original B cohort.

```text
Interface OK
Tobit max abs error 5.684341886080802e-14 Jacobian 6.168778554638266e-08
shift error 6.217248937900877e-15
G01_baseline_cortex_s15 D 6.912131704006945 7.339465734957946 SB 0.07233650269582625 ORG 0.04917263486809652 INF 0.0093782563390066
G03_steep_void_high_p_s00 D 7.998749954968741 8.301036155756123 SB 0.0444145637272388 ORG 0.05769688709151119 INF 0.005653475224476222
G05_heavy_psf_blur_s06 D 10.39340011351397 10.367485759937011 SB 0.010476607810200544 ORG 0.11983885961683671 INF 0.0026925148088314485
central fraction 0.9722222222222222
20260313 support meanP stdP valid sigma [0.2733564  0.38093038 0.04747952 0.76470588 0.45016255] [0.56908881 0.75530786 0.26335347 1.         1.0400385 ]
central fraction 0.96875
3033039455 support meanP stdP valid sigma [0.26920415 0.40238779 0.04580543 0.76470588 0.45175945] [0.57001153 0.74908901 0.26583729 1.         1.03684926]
central fraction 0.9722222222222222
3938598691 support meanP stdP valid sigma [0.25720877 0.37460723 0.04211904 0.76470588 0.45031825] [0.57001153 0.74308249 0.26312368 1.         1.04540213]
central fraction 0.9756944444444444
4294762560 support meanP stdP valid sigma [0.26966551 0.35721583 0.04693778 0.76470588 0.45082084] [0.57577855 0.74261269 0.26560147 1.         1.04879924]
```

### Additional low-background test

The auxiliary sweep uses a white-dominant tissue mixture with mean P near 0.75, blur in [0.45,0.65], background in [0.02,0.05] and seed 313741. This separately generated diagnostic is outside the scored cohorts.

24 low-background subjects, losses in contract order [0.01828578 0.060826   0.01387287 0.00548975 0.00270927]
