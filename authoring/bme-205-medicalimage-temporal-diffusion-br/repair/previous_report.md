# Role A repair evidence

## System and scope

The executable problem inverts the paper's angiographic synthesis engine. The starter keeps the actual tree traversal and time-dependent contrast classes in bolus_simulation.py and the calibrated subtraction operator in inference.py. The solution installer replaces only the two extension regions. Each sequence goes through predict_sequence, estimate and the supplied transport fit. At the recovered state, render calls propagate, both tree sweeps and GammaVariate.sample, projects the concentrations, resamples both layers and computes the boosted positive contrast residual. The verifier checks the protected source prefixes, probes the forward operators, intercepts the fit callable and independently renders the returned physical state. The verifier and candidate share a Python process. Its API checks do not provide a security sandbox.

Each of 12 regimes contains five 24-frame studies on an 80 × 80 detector. Each tree has 106 nodes and 15 branch factors. The independent phantom generator integrates subvoxel ownership through depth before detector blur, including overlapping branches and missing terminal response. Accuracy depends on shared travel times, the last arrival controlling dispersion, and consistent motion across both high and low contrast frames. All studies are synthetic. This tests transport and continuous contrast extraction without training the paper's neural network or making any clinical claim.

## Repairs

* Both motion models include a free intercept. Anatomy deformation includes the respiratory fundamental and its second harmonic. Translation retains the fundamental. Frame-specific image curvature and detector variance determine how strongly a displacement is pulled toward its phase estimate. The final registration uses the full bilinear gradients with nearest-edge extension and a robust scatter fit. Only the broad scatter component is temporally smoothed.
* Device detection votes over the full half-circle and several curvature hypotheses. The fit estimates subpixel center, curvature, thickness, attenuation and finite support. It alternates subtraction of overlapping devices with vessel and scatter refinement. Splitting along-line samples over adjacent bins prevents half-pixel ties from erasing axis-aligned shadows.
* Joint kinetic and shift updates eliminate the frame translation blocks from the normal equations. Alternative last-arriving leaves are tested against the shared dispersion constraint. Rechecking absolute translation on cleaned radiographs limits drift during washout. No test data, seed, regime or truth is available to the estimator through its inputs.
* The public contract makes the nuisance variation and verification tolerances explicit. Only the ceiling constants changed in the independent verifier. No regime, input, metric, physical limit or integrity check was removed.

## Docker verification

The CPU implementation runs offline on native ARM64 using the authorized imaging base with no GPU slot. Each manual run uses the private docker wrapper with two CPUs, thread caps of two, no network, automatic removal and a 3 GiB memory limit. The oracle limits BLAS to one thread inside its small solves. A development trial under concurrent host load took 124.55 s before this change. Times below include generation and scoring. They do not affect the accuracy score. The timeout is 600 s.

Build environment with the assigned dev tag, then run ./gates from this directory. The native check is ./harbor_gate. Use a fresh jobs directory for a rerun. Execute python3 report.py to validate the logs and regenerate this report. The development entry point is tests/test.sh. For stress, run invokes the same evaluate.main with only the master seed changed from 20260517 to 794985795. The separate 26309841 stream was used for development.

An earlier stress run at 816490721 exposed weak tracking at integer boundaries. That stream became a regression test. A second run at 493862014 exposed slow convergence on early contrast. Continuing the kinetic solve while its predictions are still changing reduced the affected distal error from 0.1742 to 0.0391. Another early-contrast view on 940631825 exposed a subpixel tracking error during a jump. Searching the full shift box with interpolated template energy reduced its temporal error from 0.2612 to 0.0412. These findings were addressed before drawing 794985795. The first pass on that seed cleared the preliminary limits. It was subsequently used for scatter smoothing validation and ceiling calibration.

The independent confirmation stream 183184188 was drawn after freezing the final solver and preliminary limits. It passed all 79 checks on first use. Development headroom for pooled distal enhancement was then only 13.64%. Four ceilings were recalibrated using the observed variation, with no further solver changes. Every final ceiling is tighter than the corresponding original Role B ceiling. On the original study set, anatomy RMSE fell from 2.5195 to 0.09405 and R04 distal error fell from 0.2100 to 0.02758. Confirmation measures generalization of the frozen algorithm. The preliminary and final measurements are retained in repair/preliminary/ and repair/ respectively. All runs use the same generation and scoring code. The frozen solution hashes are in repair/solution.sha256. Each pair reproduced all 300 per-study scores exactly.

| Run | Checks | Reward | Seconds | Timeout multiple | RSS MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 79/79 | 1.0 | 62.318 | 9.63× | 403.08 | 379.86 |
| dev2 | 79/79 | 1.0 | 53.134 | 11.29× | 402.17 | 379.58 |
| stress1 | 79/79 | 1.0 | 51.405 | 11.67× | 404.59 | 384.38 |
| stress2 | 79/79 | 1.0 | 56.791 | 10.57× | 405.36 | 382.37 |
| confirmation1 | 79/79 | 1.0 | 55.132 | 10.88× | 401.49 | 377.14 |
| confirmation2 | 79/79 | 1.0 | 57.838 | 10.37× | 400.74 | 374.75 |
| nop | 6/79 | 0.0 | 6.398 | 93.78× | 303.11 | 289.08 |
| standalone_bypass | 6/79 | 0.0 | 46.407 | 12.93× | 407.39 | 384.60 |
| decoupled_or_static | 69/79 | 0.0 | 15.269 | 39.30× | 385.53 | 363.91 |
| strong_competent_baseline | 69/79 | 0.0 | 66.994 | 8.96× | 410.32 | 388.45 |

## Continuous gates

Headroom is 100 × (1 − measured error / ceiling). Each worst score is the maximum of the twelve regime means. The verifier uses unrounded values. Both the development and fresh confirmation runs stay within 18–24% on all ten gates. The additional calibration stream has 27.36% on its worst distal gate. Its pooled distal error remains binding at 23.99%. The per-regime table below distinguishes the streams.

| Axis | Gate | Limit | Dev | Margin | Stress | Margin | Confirmation | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| anatomy_rmse | pooled | 0.121 | 0.0940476 | 22.27% | 0.0937137 | 22.55% | 0.0961885 | 20.51% |
| anatomy_rmse | worst | 0.169 | 0.1320943 | 21.84% | 0.1322401 | 21.75% | 0.1373376 | 18.74% |
| vessel_density | pooled | 0.0212 | 0.0168627 | 20.46% | 0.0172127 | 18.81% | 0.0170011 | 19.81% |
| vessel_density | worst | 0.0275 | 0.0217836 | 20.79% | 0.0223174 | 18.85% | 0.0212094 | 22.87% |
| temporal_change | pooled | 0.0565 | 0.0433743 | 23.23% | 0.0442561 | 21.67% | 0.0448703 | 20.58% |
| temporal_change | worst | 0.074 | 0.0563660 | 23.83% | 0.0604658 | 18.29% | 0.0604822 | 18.27% |
| distal_enhancement | pooled | 0.04003 | 0.0328176 | 18.02% | 0.0304262 | 23.99% | 0.0316196 | 21.01% |
| distal_enhancement | worst | 0.057 | 0.0465939 | 18.26% | 0.0414022 | 27.36% | 0.0460279 | 19.25% |
| mask_dice_loss | pooled | 0.01265 | 0.0099125 | 21.64% | 0.0101048 | 20.12% | 0.0101495 | 19.77% |
| mask_dice_loss | worst | 0.0172 | 0.0131688 | 23.44% | 0.0135389 | 21.29% | 0.0136391 | 20.70% |

## Mandatory checks

For each oracle run the five protected-code checks, three API and determinism checks, sixty study checks, ten score checks and one memory check all passed. Inputs remained unchanged. State bounds are inclusive with no tolerance. Child arrivals are strictly ordered. Concentrations have the specified 1e-10 upper allowance. Determinism and independent render agreement use 1e-9 maximum absolute error. The protected operators have a 1e-12 comparison tolerance. These checks are binary.

## Control results

The starter raises its original exception. The standalone control runs the numerical solver through its own transport module and returns valid state, bypassing the supplied fit. The decoupled control estimates motion of the anatomy but uses a stationary vessel layer and nominal kinetics. The strong control uses robust multiscale registration, free offsets, both respiratory harmonics, Huber weighting, template alignment, subpixel translation with phase and abrupt-shift handling, analytic travel-time derivatives and coupled regularized normal equations in two passes. It treats hardware as outliers. Neither numerical control fails a structural requirement.

| Control | Anatomy | Density | Temporal | Distal | Dice loss |
|---|---:|---:|---:|---:|---:|
| nop | Unscored | Unscored | Unscored | Unscored | Unscored |
| standalone_bypass | Unscored | Unscored | Unscored | Unscored | Unscored |
| decoupled_or_static | 0.250699 / 0.425115 | 0.701569 / 0.825436 | 0.911168 / 0.998476 | 0.391371 / 0.591458 | 0.468957 / 0.603200 |
| strong_competent_baseline | 0.232831 / 0.407700 | 0.077906 / 0.127464 | 0.148532 / 0.229164 | 0.146618 / 0.228978 | 0.037042 / 0.056368 |

Each cell gives pooled / worst error. The strong control exceeded at least two worst limits in 12 of 12 regimes. The following counts use each regime mean against the fixed worst ceilings. The minimum number of exceeded limits was three.


### Development

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Exceeded |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_balanced | 0.084060 | 0.014192 | 0.040238 | 0.029647 | 0.009243 | 0 |
| R02_high_quantum_noise | 0.132094 | 0.021784 | 0.056366 | 0.046594 | 0.013169 | 0 |
| R03_strong_scatter_drift | 0.093038 | 0.016039 | 0.040124 | 0.029607 | 0.009251 | 0 |
| R04_crossing_devices | 0.092087 | 0.012154 | 0.032226 | 0.027579 | 0.006442 | 0 |
| R05_large_anatomy_warp | 0.090248 | 0.015784 | 0.039790 | 0.031569 | 0.008350 | 0 |
| R06_abrupt_vessel_jumps | 0.087334 | 0.015621 | 0.035143 | 0.029782 | 0.009196 | 0 |
| R07_focal_stenosis_asymmetric | 0.085798 | 0.016037 | 0.042954 | 0.030168 | 0.009329 | 0 |
| R08_heavy_projection_overlap | 0.087396 | 0.021434 | 0.052597 | 0.035182 | 0.012305 | 0 |
| R09_high_dispersion_unobserved_peak | 0.088568 | 0.013075 | 0.041391 | 0.022797 | 0.007942 | 0 |
| R10_early_contrast_no_blank | 0.089057 | 0.017299 | 0.043681 | 0.033243 | 0.009866 | 0 |
| R11_invisible_distal_leaves | 0.087045 | 0.018899 | 0.048853 | 0.039626 | 0.011801 | 0 |
| R12_combined_clinical_stress | 0.111846 | 0.020035 | 0.047128 | 0.038019 | 0.012055 | 0 |

### Stress

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Exceeded |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_balanced | 0.088569 | 0.013845 | 0.035432 | 0.031791 | 0.008515 | 0 |
| R02_high_quantum_noise | 0.132240 | 0.020659 | 0.060466 | 0.040188 | 0.013539 | 0 |
| R03_strong_scatter_drift | 0.087376 | 0.013209 | 0.037960 | 0.028772 | 0.008082 | 0 |
| R04_crossing_devices | 0.090691 | 0.015619 | 0.041643 | 0.029433 | 0.009067 | 0 |
| R05_large_anatomy_warp | 0.092277 | 0.016255 | 0.044314 | 0.027851 | 0.010458 | 0 |
| R06_abrupt_vessel_jumps | 0.090936 | 0.015379 | 0.035789 | 0.020950 | 0.008316 | 0 |
| R07_focal_stenosis_asymmetric | 0.084271 | 0.015769 | 0.037137 | 0.031640 | 0.009393 | 0 |
| R08_heavy_projection_overlap | 0.088118 | 0.018358 | 0.046491 | 0.029844 | 0.009260 | 0 |
| R09_high_dispersion_unobserved_peak | 0.085573 | 0.015801 | 0.045821 | 0.018890 | 0.010790 | 0 |
| R10_early_contrast_no_blank | 0.085726 | 0.018606 | 0.044723 | 0.025798 | 0.009695 | 0 |
| R11_invisible_distal_leaves | 0.089810 | 0.020734 | 0.053607 | 0.041402 | 0.011015 | 0 |
| R12_combined_clinical_stress | 0.108975 | 0.022317 | 0.047689 | 0.038555 | 0.013128 | 0 |

### Confirmation

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Exceeded |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_balanced | 0.085792 | 0.015158 | 0.043558 | 0.031588 | 0.009904 | 0 |
| R02_high_quantum_noise | 0.137338 | 0.021209 | 0.060482 | 0.046028 | 0.013639 | 0 |
| R03_strong_scatter_drift | 0.089423 | 0.019071 | 0.048716 | 0.039859 | 0.013005 | 0 |
| R04_crossing_devices | 0.095749 | 0.014757 | 0.043566 | 0.024474 | 0.008795 | 0 |
| R05_large_anatomy_warp | 0.096936 | 0.015468 | 0.041053 | 0.028220 | 0.008841 | 0 |
| R06_abrupt_vessel_jumps | 0.090834 | 0.015374 | 0.031625 | 0.025502 | 0.008888 | 0 |
| R07_focal_stenosis_asymmetric | 0.086271 | 0.017784 | 0.042408 | 0.030807 | 0.011260 | 0 |
| R08_heavy_projection_overlap | 0.088001 | 0.016952 | 0.049054 | 0.033894 | 0.009451 | 0 |
| R09_high_dispersion_unobserved_peak | 0.092172 | 0.016069 | 0.046741 | 0.031303 | 0.009060 | 0 |
| R10_early_contrast_no_blank | 0.090651 | 0.015819 | 0.038114 | 0.024324 | 0.007972 | 0 |
| R11_invisible_distal_leaves | 0.087224 | 0.015698 | 0.043124 | 0.032500 | 0.009439 | 0 |
| R12_combined_clinical_stress | 0.113871 | 0.020654 | 0.050004 | 0.030936 | 0.011541 | 0 |

### Strong control

| Regime | Anatomy | Density | Temporal | Distal | Dice loss | Exceeded |
|---|---:|---:|---:|---:|---:|---:|
| R01_nominal_balanced | 0.191908 | 0.050122 | 0.114238 | 0.124712 | 0.026721 | 5 |
| R02_high_quantum_noise | 0.233974 | 0.118531 | 0.196112 | 0.172459 | 0.056368 | 5 |
| R03_strong_scatter_drift | 0.168742 | 0.089139 | 0.179459 | 0.202011 | 0.036819 | 4 |
| R04_crossing_devices | 0.292843 | 0.107114 | 0.227257 | 0.199762 | 0.053043 | 5 |
| R05_large_anatomy_warp | 0.255001 | 0.091245 | 0.164640 | 0.147768 | 0.040845 | 5 |
| R06_abrupt_vessel_jumps | 0.209278 | 0.057676 | 0.097873 | 0.065627 | 0.028291 | 5 |
| R07_focal_stenosis_asymmetric | 0.190964 | 0.045148 | 0.088727 | 0.088968 | 0.023892 | 5 |
| R08_heavy_projection_overlap | 0.216732 | 0.064754 | 0.135429 | 0.112491 | 0.031432 | 5 |
| R09_high_dispersion_unobserved_peak | 0.204222 | 0.029005 | 0.064645 | 0.088903 | 0.016188 | 3 |
| R10_early_contrast_no_blank | 0.214908 | 0.085145 | 0.164312 | 0.228978 | 0.039096 | 5 |
| R11_invisible_distal_leaves | 0.207698 | 0.069524 | 0.120527 | 0.112601 | 0.035446 | 5 |
| R12_combined_clinical_stress | 0.407700 | 0.127464 | 0.229164 | 0.215138 | 0.056357 | 5 |

## Independent checks

The private physics audit compares both protected renders and the vectorized transport with ground truth at the generating state on 180 studies including the early-contrast regression stream. The separate device test sweeps 24 angles and four perpendicular standard deviations from 0.60 to 1.75 pixels, with straight full-span and curved partial-span examples in noise and a background gradient. The last five study rows give the regression seed, regime number, zero-based study index and five errors in table order.

```text
20260517 60 max absolute errors B V U inverse-U [0.00000000e+00 0.00000000e+00 0.00000000e+00 1.99840144e-15]
493862014 60 max absolute errors B V U inverse-U [0.00000000e+00 0.00000000e+00 0.00000000e+00 2.10942375e-15]
794985795 60 max absolute errors B V U inverse-U [0.00000000e+00 0.00000000e+00 0.00000000e+00 1.99840144e-15]
DC and two harmonics, max absolute error 1.9984014443252818e-15
0.06 px off-phase jitter recovery slope 0.9254479932881964
288 shadows, relative L2 median, p95, max [0.05612423 0.08156828 0.10236724]
max by width [0.07787704 0.07220169 0.08208809 0.10236724]
26309841 4 3 0.100317 0.018794 0.049372 0.025269 0.008580
816490721 4 0 0.091438 0.014894 0.037935 0.015754 0.011116
816490721 3 2 0.079615 0.015332 0.046129 0.027028 0.009661
493862014 10 2 0.109771 0.020490 0.048920 0.037743 0.011288
940631825 10 2 0.087494 0.015112 0.040662 0.019593 0.011134
Harbor 0.28.0 oracle reward 1.0 passed 79 / 79 seconds 60.066 RSS MiB 402.86
Harbor 0.28.0 nop reward 0.0 passed 6 / 79 seconds 2.704 RSS MiB 303.82
```
