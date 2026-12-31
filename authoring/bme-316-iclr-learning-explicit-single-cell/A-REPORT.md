# Round 0 validation

## Engineering scope

The task is a controlled inverse problem for destructive single-cell measurements. Each panel contains 30,720 individual five-dimensional observations in 192 microcultures. Independent aliquots of each entry distribution evolve under a local maturity-dependent generator. Four changing PC coordinates couple to all five PCs, including a conserved direction. Entry distributions correlate with maturity. A shared commitment transition and slower drift vary between panels. No cell identifiers survive between visits. Additive plate effects, displaced whole aliquots and within-sample contamination confound the trajectories. The 12 settings vary these effects, excitation and maturity coverage. This is synthetic PC-space validation. There is no claim of biological causal discovery or performance on clinical data.

The model file supplies the working upstream decoder and the editable encoder. The worker receives only the five observation arrays for one panel at a time and sends back generators. The scorer verifies the frozen source digest and runs the original batched matrix exponential and derivative operator on both submissions and truth. Its signed expression-space lift uses the original projection and source multiplication. The original Laplace MMD² kernel scores late distributions. An independent SciPy calculation of all five scores agreed within 6.94e-17 absolute on a perturbed panel (crosscheck.log). This test also checked exact recovery and rejection of invalid inputs. No external weights, network or hardware accelerator are required.

The private solution uses adaptive robust centroids and a profiled common transition fit. It jointly refines latent initial populations, plate offsets, background coefficients and the location and width of commitment using robust reweighting and exponential tangent updates. The single inferred generator must account for every metric. Weak estimates can suppress excess at the cost of missing contributions. Smoothing can improve bulk estimates while flattening transition velocities. Exponential propagation makes late distributions sensitive to small biases.

## Verification

All trials use the authorized ARM64 base and the task dev tag with network disabled, a 3 GiB cgroup, two CPUs, all four thread settings at 2, automatic removal and no GPU. The image needs no installs. Harbor 0.28.0 parsed task.toml. The test harness runs in the main container. The public smoke is a single shape and invariant check. The dev and holdout suites use independent seed roots 481592 and 769402173 respectively, each with 12 × 32 panels. The holdout changes only that root after calibration. No hidden targets or synthesis parameters are provided to the encoder. Both pairs of runs reproduced all 60 regime metrics exactly as printed in full precision.

| Run | Reward | Verifier wall s | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|
| oracle2 | 1.0 | 59.157 | 626.37 | 10.14× |
| oracle3 | 1.0 | 48.337 | 624.54 | 12.41× |
| unseen1 | 1.0 | 57.282 | 626.82 | 10.47× |
| unseen2 | 1.0 | 64.450 | 624.02 | 9.31× |
| nop | 0.0 | 32.587 | 622.12 | 18.41× |
| standalone_bypass | 0.0 | 27.452 | 621.14 | 21.86× |
| decoupled_or_static | 0.0 | 31.840 | 623.77 | 18.84× |
| strong_competent_baseline | 0.0 | 86.482 | 652.75 | 6.94× |

Slowest oracle verification took 64.450 s with 9.31× timeout headroom. Maximum oracle container peak was 626.82 MiB. Wall times include Python startup. The verifier has no host speed scoring term.

## Acceptance margins

Headroom is 100 × (limit − error) / limit. For a common per-regime ceiling the binding error is the largest of the 12 means. Each regime must also pass separately. Printed values are rounded for display only.

| Lock | Axis | Limit | Dev error | Margin | Holdout error | Margin |
|---|---|---:|---:|---:|---:|---:|
| pool | Early W1 | 0.0254 | 0.0205161313 | 19.23% | 0.020424636 | 19.59% |
| pool | Late MMD² | 0.00313 | 0.00252582401 | 19.30% | 0.00248329411 | 20.66% |
| pool | Transition velocity | 0.01755 | 0.0141464302 | 19.39% | 0.0136767588 | 22.07% |
| pool | Excess | 0.001215 | 0.000975909783 | 19.68% | 0.000960076906 | 20.98% |
| pool | Missing | 0.00117 | 0.000947174127 | 19.04% | 0.000950359488 | 18.77% |
| worst | Early W1 | 0.02905 | 0.0235791783 | 18.83% | 0.0237793893 | 18.14% |
| worst | Late MMD² | 0.00354 | 0.00279737623 | 20.98% | 0.002900682 | 18.06% |
| worst | Transition velocity | 0.0217 | 0.0173252144 | 20.16% | 0.0165573199 | 23.70% |
| worst | Excess | 0.001405 | 0.00111326949 | 20.76% | 0.00111888052 | 20.36% |
| worst | Missing | 0.00135 | 0.00109379231 | 18.98% | 0.00106502312 | 21.11% |

Both suites passed every discrete gate on both runs. Each run checked 384 float64 arrays of shape (16,5,5), including 6,144 finite generators, exact zero first rows and per-generator Frobenius norm ≤ 2. All 60 regime comparisons and five pooled comparisons passed. There is no partial credit.

## Negative controls

The untouched starter emits zero operators. The bypass provides the full alternative solver as a separately importable module, runs the smoke against it, and leaves the integrated path untouched. The static estimator fits a global generator with plate fixed effects and six robust reweighting steps. The competent baseline uses robust cell locations, cubic B-spline regularization across maturity, all visits in integral matching, iterative plate calibration, reweighted multi-time latent state smoothing with matrix exponentials, and ten trajectory residual corrections. Each control completed the entire verifier. Exact pooled errors are in metric order.

| Control | Early | Late | Velocity | Excess | Missing | Failed pooled axes | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.3921960183506796 | 0.19284729100872167 | 0.21922741450834868 | 0.0 | 0.024272703312182828 | 4 | 12 | 0.0 |
| standalone_bypass | 0.3921960183506796 | 0.19284729100872167 | 0.21922741450834868 | 0.0 | 0.024272703312182828 | 4 | 12 | 0.0 |
| decoupled_or_static | 0.2786235673399582 | 0.12707641208212314 | 0.17540918111195805 | 0.008428490560252288 | 0.01502089705183953 | 5 | 12 | 0.0 |
| strong_competent_baseline | 0.03755309094781744 | 0.006087193601352934 | 0.03688815585629166 | 0.0016426318165164335 | 0.0021088871462762032 | 5 | 12 | 0.0 |

For both oracle columns, utilization is the maximum of the five regime errors divided by their respective ceilings. Any value above one fails. The final column gives every axis whose ceiling the strong baseline exceeded.

| Regime | Dev utilization | Holdout utilization | Strong baseline failures |
|---|---:|---:|---|
| 0 Moderate dispersion | 0.65094 | 0.63952 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 1 Large plate effects | 0.70511 | 0.70046 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 2 Cell contamination | 0.70307 | 0.70008 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 3 Aliquot displacement | 0.71631 | 0.73135 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 4 Abrupt commitment | 0.79840 | 0.78165 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 5 Maturity imbalance | 0.78316 | 0.72322 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 6 Weakly excited PC axis | 0.67305 | 0.63821 | Late MMD², Missing |
| 7 Assay noise | 0.77963 | 0.75497 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 8 Broad transition and high scatter | 0.81168 | 0.81940 | Early W1, Late MMD², Excess, Missing |
| 9 Sharp switch with plate drift | 0.67032 | 0.67076 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 10 Compression and aliquot faults | 0.68085 | 0.68328 | Early W1, Late MMD², Transition velocity, Excess, Missing |
| 11 Skew with mixed contamination | 0.78180 | 0.75092 | Early W1, Late MMD², Transition velocity, Excess, Missing |

Full precision regime traces are in the named run logs. To reproduce, build the specified dev tag from the task environment, then run check.sh with oracle2 oracle3 unseen1 unseen2 nop standalone_bypass decoupled_or_static strong_competent_baseline. The private unseen directory contains the seed-only variant. The tests establish discrimination against these controls. No actual blind frontier-agent solve was measured here.
