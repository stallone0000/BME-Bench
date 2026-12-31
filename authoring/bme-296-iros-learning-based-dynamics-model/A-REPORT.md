# Role A verification

## Engineering scope

The manufactured bench has 288 serial three-section assemblies divided among 12 physical profiles. The independent NumPy plant integrates velocity lag, tendon excursion, three memory bands, an additional sliding stop, load-sensitive cross-section transmission, nonlinear strain and damped second-order bending. Its rigid transforms integrate three untwisted constant-curvature sections in SI-derived millimetre units. Optical noise affects calibration and controller feedback. All scores use noiseless plant geometry. This is a synthetic interventional robotics test, with benchmark-specific engineering limits and no clinical validation.

Each profile combines routing and material variations with a changing payload and a different motion bandwidth. Profile order in the private tables follows the rows of `tests/phantom.py`.

| Group | Dominant physical challenge |
|---|---|
| 1 | Low drag, stiff recovery, slow sweep |
| 2 | Strong friction, slower recovery |
| 3 | Inertial response under a substantial load |
| 4 | Strong mechanical coupling across sections |
| 5 | Heavy and rapidly varying loading |
| 6 | Compliant, lightly damped sections |
| 7 | Fast scan on a stiff backbone |
| 8 | High drag combined with routing interactions |
| 9 | Slow loaded reversal with momentum |
| 10 | Strongest routing perturbation with high load |
| 11 | Highest reference bandwidth with friction |
| 12 | Simultaneous high inertia, load and speed |

## Execution evidence

The image includes the actual upstream NormedGruCell, recurrent residual dynamics and policy constraint source. The locked Session drives all three. Every measured warm-up and predicted step calls the gated cell. The held-out prediction runs feed the estimated bends back 48 times. The constrained output of Policy.recur_forward is the only action source for all 120 closed-loop intervals. No task path accepts a replacement executable. Prefix digests protect the compulsory source. The two editable tails implement session-specific estimation and feedback. A separate process advances the hidden plant and computes the five axes from binary arrays. No hidden dynamics parameters or future observed states are passed into the session. This separates ordinary implementations from grading code but is not a hostile-code sandbox.

The private `crosscheck.py` comparison on 1,000 bends and 64 drive transitions agreed to 2.28e−13 in the pose fields and 8.89e−16 in factory memory. Public smoke checks only the interface. The private notice and paper-to-source map are stored beside this report.

## Reference and calibration

A regularized multi-output fit estimates increment coefficients for each assembly. The model projects the three recurrent cable banks to section coordinates, includes lagged bends and load interactions, and models nonlinear strain in local bending coordinates. Control uses a differentiable 45-step rollout with residual state feedback. A quadratic approximation around the straight arm conditions a limited-memory quasi-Newton solve. Pose, speed changes, effort, slew, stroke and saturation terms interact in that solve. The first 30 commands execute before any new readings. There is no stochastic neural training.

Early calibration showed excessive strokes with weak regularization. The current conditioning and penalties fixed those excursions. A three-trace preliminary holdout at seed 835147829 exposed forecast tail errors. Removing a correlated saturating basis reduced prediction RMS across three diagnostic seeds. The final benchmark uses twelve held-out traces per assembly to make profile measurements more stable. The development seed is 1591037. The first stress suite draws new assemblies, traces, measurements, payloads and paths using seed 582417609. It uses the same twelve physical profile definitions. `fresh.py` replaces only the seed in the verifier for those runs. A second stress suite uses seed 712458305 after the final safety rule was fixed. Run it with `bash blind.sh oracle blind`. Its original peak error bound of 11.9805 mm exceeded the 11 mm tool limit. Both stress suites are now regression tests. The final controller performs a second restricted optimization with an explicit clearance penalty for risky plans. No threshold was relaxed to address the breach. The final independent holdout uses seed 613349176, first evaluated after this change. Run it with `bash holdout.sh oracle holdout`.

The final frame interlock uses the worst displacement bound for a rigid instrument point within 100 mm of the tip. A rotation by angle A displaces a point at radius r by at most 2r sin(A/2). Translational miss adds by the triangle inequality. This one physical clearance budget addresses simultaneous angular and translational excursions. The separate position and angular RMS objectives still apply. The 11 mm value and 100 mm radius are phantom design choices.

## Interpretation

All five pooled metrics are binding. Each metric also has a ceiling in every regime. No single high-error regime can be offset by a good one. The absolute interlocks apply to individual commands and frames. Relative headroom is 100 × (1 − measured / limit). Hard safety constraints and individual regime ceilings are guardrails. Exact format, finite output, speed, zero-net-extension and source integrity are binary requirements. There is no timing term in the reward.

All recorded runs use the prescribed CPU image, `--rm`, two CPUs, the four thread limits, a 3 GiB memory cap and disabled networking. Rebuild using the prescribed development tag, then run `./run.sh oracle`, `./run.sh oracle fresh`, or `./run.sh CONTROL` from this directory. The runner captures the final reward and cgroup peak after the verifier.

Across all four suites the five pooled RMS margins range from 17.28% through 23.40%. Individual guardrails have different margins. In particular the corrected regression case reaches 10.723 mm against the absolute 11 mm envelope. The independent holdout reaches 3.197 mm travel and 3.384 mm/s command change. These are single-sample safety tests, outside the five pooled calibration targets.

### Pooled RMS on the independent holdout

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.58 | 0.469660 | 19.02% | 0.461928 | 20.36% |
| Forecast degrees | 0.076 | 0.061857 | 18.61% | 0.061357 | 19.27% |
| Track mm | 1.74 | 1.332899 | 23.40% | 1.412539 | 18.82% |
| Track degrees | 0.326 | 0.259116 | 20.52% | 0.266728 | 18.18% |
| Change mm/s | 0.342 | 0.274584 | 19.71% | 0.280524 | 17.98% |

### Largest regime RMS on the independent holdout

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.735 | 0.594875 | 19.06% | 0.562042 | 23.53% |
| Forecast degrees | 0.097 | 0.079819 | 17.71% | 0.075253 | 22.42% |
| Track mm | 2.14 | 1.562097 | 27.00% | 1.730372 | 19.14% |
| Track degrees | 0.41 | 0.324854 | 20.77% | 0.342068 | 16.57% |
| Change mm/s | 0.415 | 0.326090 | 21.42% | 0.327923 | 20.98% |

### Absolute interlocks on the independent holdout

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Travel mm | 3.75 | 2.888885 | 22.96% | 3.196603 | 14.76% |
| Tool envelope mm | 11 | 8.195531 | 25.50% | 9.230801 | 16.08% |
| Change mm/s | 3.95 | 3.299069 | 16.48% | 3.383855 | 14.33% |

### Pooled RMS on the first regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.58 | 0.469660 | 19.02% | 0.467910 | 19.33% |
| Forecast degrees | 0.076 | 0.061857 | 18.61% | 0.061112 | 19.59% |
| Track mm | 1.74 | 1.332899 | 23.40% | 1.439254 | 17.28% |
| Track degrees | 0.326 | 0.259116 | 20.52% | 0.267854 | 17.84% |
| Change mm/s | 0.342 | 0.274584 | 19.71% | 0.281687 | 17.64% |

### Largest regime RMS on the first regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.735 | 0.594875 | 19.06% | 0.613796 | 16.49% |
| Forecast degrees | 0.097 | 0.079819 | 17.71% | 0.075961 | 21.69% |
| Track mm | 2.14 | 1.562097 | 27.00% | 1.823586 | 14.79% |
| Track degrees | 0.41 | 0.324854 | 20.77% | 0.314467 | 23.30% |
| Change mm/s | 0.415 | 0.326090 | 21.42% | 0.332590 | 19.86% |

### Absolute interlocks on the first regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Travel mm | 3.75 | 2.888885 | 22.96% | 2.985337 | 20.39% |
| Tool envelope mm | 11 | 8.195531 | 25.50% | 8.393594 | 23.69% |
| Change mm/s | 3.95 | 3.299069 | 16.48% | 3.277065 | 17.04% |

### Pooled RMS on the second regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.58 | 0.469660 | 19.02% | 0.466045 | 19.65% |
| Forecast degrees | 0.076 | 0.061857 | 18.61% | 0.060906 | 19.86% |
| Track mm | 1.74 | 1.332899 | 23.40% | 1.351005 | 22.36% |
| Track degrees | 0.326 | 0.259116 | 20.52% | 0.260481 | 20.10% |
| Change mm/s | 0.342 | 0.274584 | 19.71% | 0.274757 | 19.66% |

### Largest regime RMS on the second regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Forecast mm | 0.735 | 0.594875 | 19.06% | 0.591067 | 19.58% |
| Forecast degrees | 0.097 | 0.079819 | 17.71% | 0.078329 | 19.25% |
| Track mm | 2.14 | 1.562097 | 27.00% | 1.599701 | 25.25% |
| Track degrees | 0.41 | 0.324854 | 20.77% | 0.320050 | 21.94% |
| Change mm/s | 0.415 | 0.326090 | 21.42% | 0.335070 | 19.26% |

### Absolute interlocks on the second regression suite

| Measure | Limit | Development | Margin | Comparison | Margin |
|---|---:|---:|---:|---:|---:|
| Travel mm | 3.75 | 2.888885 | 22.96% | 2.869559 | 23.48% |
| Tool envelope mm | 11 | 8.195531 | 25.50% | 10.723059 | 2.52% |
| Change mm/s | 3.95 | 3.299069 | 16.48% | 3.531327 | 10.60% |

### Repetition and resource evidence

| Run | Reward | Verify seconds | 600 s ratio | Cgroup peak MiB |
|---|---:|---:|---:|---:|
| dev1 | 1.0 | 29.348 | 20.44× | 1419.14 |
| dev2 | 1.0 | 27.673 | 21.68× | 1413.83 |
| fresh1 | 1.0 | 36.544 | 16.42× | 1396.30 |
| fresh2 | 1.0 | 24.605 | 24.39× | 1411.68 |
| blind1 | 1.0 | 33.260 | 18.04× | 1419.57 |
| blind2 | 1.0 | 24.716 | 24.28× | 1410.97 |
| holdout1 | 1.0 | 28.421 | 21.11× | 1419.13 |
| holdout2 | 1.0 | 22.773 | 26.35× | 1411.11 |
| nop | 0.0 | 2.993 | 200.45× | 1054.05 |
| standalone_bypass | 0.0 | 3.540 | 169.48× | 1054.51 |
| decoupled_or_static | 0.0 | 4.274 | 140.38× | 1054.76 |
| strong_competent_baseline | 0.0 | 19.628 | 30.57× | 1684.58 |

The two runs within each suite match exactly across the 60 regime RMS values, five pooled RMS values, three recorded peaks and reward. Every oracle run passes the protected source, finite array, predicted component, speed, trio balance and peak checks. The clock measures verification including simulation, imports, calibration and planning. Cgroup peaks cover the whole container.

### Controls on development data

| Control | Forecast mm | Forecast ° | Track mm | Track ° | Change | Regimes failing ≥2 | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| nop | 39.016546 | 5.106360 | 26.359017 | 3.415883 | 0.000000 | 12/12 | 0.0 |
| standalone_bypass | 39.016546 | 5.106360 | 26.359017 | 3.415883 | 0.000000 | 12/12 | 0.0 |
| decoupled_or_static | 16.879159 | 2.212916 | 16.855758 | 2.232034 | 0.712436 | 12/12 | 0.0 |
| strong_competent_baseline | 1.487753 | 0.197426 | 1.467733 | 0.267968 | 0.264718 | 12/12 | 0.0 |

The untouched hooks produce no bend increments or commands. The bypass adds a self-contained calibrated tip controller with no integration and so cannot change those scores. The static model fits a spool-to-bend map and uses a straight-arm pseudoinverse. The strong control uses load-scheduled regularized vector autoregression with both bend lags, velocity, encoder nonlinearities, all recurrent bands, nonlinear tendon features and a coupled differentiable preview optimizer with 36 iterations. The reference uses 32 plus up to 12 for high-risk plans.

| Regime | Strong forecast mm | Strong forecast ° | Strong track mm | Strong track ° | Strong change | RMS violations |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.204011 | 0.169142 | 0.989644 | 0.172611 | 0.168785 | 2 |
| 2 | 1.353322 | 0.175045 | 1.534142 | 0.285641 | 0.264128 | 2 |
| 3 | 1.640366 | 0.219547 | 1.400598 | 0.246239 | 0.222124 | 2 |
| 4 | 1.322182 | 0.178671 | 1.219410 | 0.212015 | 0.240986 | 2 |
| 5 | 1.399667 | 0.200153 | 1.522317 | 0.305885 | 0.287135 | 2 |
| 6 | 1.689901 | 0.222323 | 1.486491 | 0.237728 | 0.247490 | 2 |
| 7 | 1.284070 | 0.167001 | 1.133972 | 0.242699 | 0.259004 | 2 |
| 8 | 1.504383 | 0.200922 | 1.729035 | 0.292888 | 0.296220 | 2 |
| 9 | 1.558289 | 0.188531 | 1.597451 | 0.276244 | 0.240892 | 2 |
| 10 | 1.775594 | 0.242483 | 1.614765 | 0.281266 | 0.298136 | 2 |
| 11 | 1.323302 | 0.166051 | 1.579238 | 0.307391 | 0.296886 | 2 |
| 12 | 1.667886 | 0.220650 | 1.616603 | 0.316285 | 0.318842 | 2 |

Full-precision results are in the eight run records and four control logs beside this report. The baseline test measures discrimination against implemented controls only. No live frontier model trial was performed.
