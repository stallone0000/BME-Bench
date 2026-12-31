# Role A verification

## Scope and grounding

This is a CPU-only deployment extension of the stage-four controller. The released checkpoint is small. Retraining the full curriculum would exceed the verification budget. The task addresses the paper's encoder-to-anatomy gap in the assisted walking experiments. It uses neither clinical records nor physical hardware. See PROVENANCE.md for the source map and distribution attribution.

The cleaned upstream hardware controller keeps its two state frames, three output frames, mirrored side indices and symmetric inference. The 10,818 float32 parameters were extracted in layer order, with biases after each matrix. On 500 consecutive frames the maximum absolute difference against the original checkpoint's PyTorch step was 2.0862e-7. The 100 bilateral angle pairs are the right and left flexion channels from the segmented stride. Mean-centered harmonics provide the unloaded motion. Each case integrates a two-hip impedance load, changing unloading response, motor queue, strap lag and sensor error. The optical fitting interval and 6 Nm pilot precede the 10 or 15 Nm closed loop. The bench uses these stages for fitting and evaluation.

The grader checks fixed asset and upstream prefix hashes, then runs independent clean and estimated-state actors. The clean actor controls the pilot and provides the fidelity reference. The estimated-state actor bounds corrections on every tick. The worker imports only the integrated controller and receives one current sample at a time. Anatomical states after fitting remain in the parent. The assistance loss is the completed square of the normalized power and magnitude objective with the soft saturation wall retained. Braking extends signed power to an adverse velocity interval. Variation measures motor request changes. Both sides and all scored samples contribute. Limits apply on pooled losses and independently in each regime.

## Reference

The solution fits a two-channel encoder and strap model to optical measurements by profiling the pole and solving linear least squares. It propagates a coupled impedance response and tracks bilateral phase, cadence and acceleration, amplitude, offset and compliance with robust nonlinear filtering. It rolls the actual actor forward through the queued response and shapes the bounded command for tracking, power alignment and slew. The contract publishes the physical prior, sensor envelope and actuator semantics. Neither time courses nor fit parameters are supplied to the controller.

## CPU verification

The private check.sh script uses the required development tag, no network, two CPUs, two numerical threads, automatic container removal and a 3 GiB cgroup limit. It runs solution/solve.sh and smoke.py before each reference test. A separate fresh suite changes only the seed in a read-only mounted grader. Each regime draws independent initial phase, limb, sensor, noise, slip, glitch and dropout realizations. Dev seed 827139 and independent seed 35107943. All 60 individual losses matched exactly between repeated runs on each suite.

| run | reward | suite seconds | peak cgroup MiB |
|---|---:|---:|---:|
| nop | 0.0 | early exit | 32.45 |
| standalone_bypass | 0.0 | early exit | 32.55 |
| decoupled_or_static | 0.0 | 5.572 | 32.98 |
| strong_competent_baseline | 0.0 | 13.406 | 53.45 |
| oracle1 | 1.0 | 17.474 | 33.71 |
| oracle2 | 1.0 | 25.143 | 33.83 |
| fresh1 | 1.0 | 32.858 | 33.98 |
| fresh2 | 1.0 | 25.643 | 33.84 |

Slowest reference 32.858 s. The 600 s verifier allowance gives 18.3× headroom. No GPU allocation. Raw Docker logs in checks/.

## Quantitative gates

Headroom is 100 × (ceiling − measured) / ceiling. For the individual lock the reported value is the maximum trial loss separately on each axis.

| lock | loss | ceiling | dev | dev margin | fresh | fresh margin |
|---|---|---:|---:|---:|---:|---:|
| pool | Anatomical error | 0.0151 | 0.01221184 | 19.13% | 0.01240116 | 17.87% |
| pool | Actor fidelity | 0.134 | 0.10923790 | 18.48% | 0.10783918 | 19.52% |
| pool | Braking reserve | 0.0027 | 0.00214307 | 20.63% | 0.00221378 | 18.01% |
| pool | Assistance loss | 0.00975 | 0.00797170 | 18.24% | 0.00774898 | 20.52% |
| pool | Request variation | 0.107 | 0.08671344 | 18.96% | 0.08646013 | 19.20% |
| worst | Anatomical error | 0.0165 | 0.01343338 | 18.59% | 0.01334708 | 19.11% |
| worst | Actor fidelity | 0.16 | 0.12942629 | 19.11% | 0.12481784 | 21.99% |
| worst | Braking reserve | 0.00395 | 0.00311433 | 21.16% | 0.00311481 | 21.14% |
| worst | Assistance loss | 0.01285 | 0.01043795 | 18.77% | 0.01062599 | 17.31% |
| worst | Request variation | 0.1235 | 0.10039785 | 18.71% | 0.09924196 | 19.64% |

Both suites passed the binary checks on all 15,600 frames per run including calibration. Fixed assets, integrated interface, finite shapes, absolute angle and rate, request magnitude, actor correction and active slew all held. These hard invariants are pass/fail. Any single violation fails the run.

## Controls

The unchanged starter and the separate complete predictor in controller.py both fail at the first unimplemented extension. The static controller zeroes passive bias, smooths available observations and slew-limits the nominal command. The strong controller shares the full calibrated strap fit. It uses a robust constant-acceleration Kalman tracker, a regularized nonlinear multi-output gait predictor trained on 4,500 deterministic synthetic stride windows, recurrent actor forecasts and a finite-horizon motor least squares controller with rate cost and command bounds. Both integrated controls run to completion.

| control | pooled losses in contract order | failed pooled axes | individual violations by axis | trials missing ≥2 |
|---|---|---:|---|---:|
| decoupled_or_static | 0.08004473, 0.29666337, 0.03640410, 0.02921688, 0.09207280 | 4 | 12, 12, 12, 12, 0 | 12 |
| strong_competent_baseline | 0.05163436, 0.19124564, 0.00978605, 0.01314341, 0.13239144 | 5 | 12, 10, 12, 9, 11 | 12 |

The strong control fails on performance with valid outputs. This demonstrates discrimination against the measured controls. Frontier agent pass rates remain unmeasured.
