# Role A engineering report

## System

The task repairs an offline wearable recorder. Three triaxial accelerometer and gyroscope sites supply synchronized lower-back samples and two separately buffered foot streams. A distinct lab trial provides participant-specific calibration. Every field record is 20.48 s and every lab trial 15.36 s. No label from the field trial reaches the numerical worker through the data interface.

The phantom uses alternating, asymmetric steps with variable periods and smooth double-support weight transfer, a modulated vertical force with heel impacts, and weight-normalized bilateral reactions. Projected load distribution and whole-body dynamics drive lateral pelvic acceleration, sway and delayed vertical motion. Swing excursion derivatives, pitch, braking and ground contact drive the foot channels. The recorder applies orientation and specific force conversion, jitter and correlated timing faults, mounting resonance, missing packets and impulsive interference. This is a reduced-order phantom, with phenomenological dynamics and no clinical validation. It makes no claim to be an inverse dynamics gold standard.

The development seed is 810374. Two additional calibration cohorts were kept separate from source training and solver development. The first (390612701) passed before adjusting the clock ceiling from 1.31 to 1.34 and the transfer ceiling from 8.29 to 8.15. The second (62104214) passed with 14.90% pooled total-force headroom. To maintain the required margin, the final pooled total-force limit moved from 1.86 to 1.89 %BW. All earlier passes stand. No estimator parameters changed. A third replication (81204673) passed with 13.01% clock headroom. For the final release the pooled clock tolerance went from 0.925 to 0.95 ticks and the worst-regime tolerance from 1.34 to 1.343 ticks. A further independent cohort (12409761) was generated only after locking the complete contract. The solver has seen no tuning on any of these additional cohorts. Each suite has 12 profiles with 12 independently simulated subjects per profile. The zero-based rows represent varied normal pace, slow prolonged stance, rapid short transfer, marked asymmetry, cadence modulation with buffer errors, low excursion, high motion noise, high timing drift, packet dropout, slow gait with loose mounting, hurried irregular steps and asymmetric shuffling with combined faults. Each profile includes changing speed and both signal and transport noise. A preliminary six-subject pilot showed excess variability of worst-regime results. The final design doubles the cohort in every regime and uses a new independent seed for validation.

## Critical path

The image is built from the requested ARM64 base in the environment directory with no installations. The verifier snapshots the instrument files, checks frozen bytes against its own manifest and checks that both function regions changed. It runs the public pipeline as a separate unprivileged numerical worker. The outer verifier computes all limits from independently held ground truth and checks the raw returned maps again. Harbor itself runs as root. Only the two submitted function regions are mutable. The model file is byte-identical to the upstream architecture. The quaternion, standardization, window start, slicing and overlap operators are extracted from the virtual sensor and gait inference scripts. See PROVENANCE.md for line references. Both lab and field walks pass through them. Each trial runs 43 field and 32 calibration windows through the frozen model. The public checkpoint is generated once offline with train.py and the training branch of tests/phantom.py. The grader has no optimization loop for model weights.

The oracle estimates smooth clock trajectories with a covariance model and robust block weighting. Those times directly determine the rotated sensor channels on the common grid and hence the learned force prior. Subject-specific inverse filters estimate total load and weight shift. The prior and estimated shift locate transfers, which also anchor a phase-dependent harmonic fit for total force under strap vibration. A forward response estimated from the calibration plate maps candidate load transfers to three pelvic channels. A bounded local nonlinear fit balances these observations against the learned prior while varying timing and duration. Complementary load shares conserve total force. This couples timing, latent support and loading dynamics. Overly aggressive smoothing can suppress real impact loading, while tracking a noisy foot clock or accepting every beacon can shift the transition between limbs.

## Reproduction

Harbor 0.28.0 parsed task.toml with two CPUs, zero GPUs, no verifier environment override and a 600 s verifier timeout. The exact dev tag is bmebench-a-bme-283-ieeetnsre-deep-learning-based-esti:dev. Build from the environment directory, then use run.sh with arguments oracle dev or oracle holdout, or a control name followed by dev. The private holdout directory differs from tests only by the seed. Arguments unseen, blind and replication reproduce the earlier calibration cohorts. Runs use Docker with automatic removal, no network, 3 GiB memory and swap total, two CPUs and all four requested thread environment variables set to two. Peak readings come from the cgroup, sampled after numerical worker exit. Duration includes simulation, process launch, CPU inference and grading. The tests ran directly in Docker. No frontier model trial was performed.

## Interpretation of headroom

All five binding pooled errors are in the requested 15–24% band in both development and final independent validation. The maxima on the independent validation profiles are less stable. Three of the five per-regime guardrails also fall in that band. The clock and total-force guardrails pass with smaller margins on this additional seed, most visibly on combined asymmetric faults (clock) and rapid walking (total). These two secondary margins are a limitation for blind review. The holdout did not enter any tuning. It is important to distinguish this observation from the fully calibrated margins on the earlier cohorts. No time or memory penalty is used for fine-grained ranking.

## Oracle results

Margins are unused fractions of upper limits, 100 × (limit − error) / limit. Values below are rounded for presentation. The verifier uses full precision.

| Limit | Ceiling | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|
| Pool Clock | 0.950000 | 0.760302 | 19.97% | 0.802636 | 15.51% |
| Pool Bilateral | 1.730000 | 1.422543 | 17.77% | 1.398454 | 19.16% |
| Pool Total | 1.890000 | 1.531997 | 18.94% | 1.558286 | 17.55% |
| Pool Transfer | 5.520000 | 4.553882 | 17.50% | 4.401000 | 20.27% |
| Pool Rate | 0.622000 | 0.512444 | 17.61% | 0.503918 | 18.98% |
| Worst regime Clock | 1.343000 | 1.021092 | 23.97% | 1.228297 | 8.54% |
| Worst regime Bilateral | 2.270000 | 1.890288 | 16.73% | 1.835689 | 19.13% |
| Worst regime Total | 2.490000 | 2.091031 | 16.02% | 2.316240 | 6.98% |
| Worst regime Transfer | 8.150000 | 6.837188 | 16.11% | 6.611385 | 18.88% |
| Worst regime Rate | 0.890000 | 0.734072 | 17.52% | 0.728563 | 18.14% |

| Pass | Reward | Seconds | MiB peak | Timeout multiple | Min foot BW | Min total BW | Max total BW |
|---|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 53.909000 | 617.710000 | 11.130000 | 0.000000 | 0.682125 | 1.231971 |
| dev2 | 1.0 | 39.391000 | 617.800000 | 15.230000 | 0.000000 | 0.682125 | 1.231971 |
| holdout1 | 1.0 | 55.954000 | 617.420000 | 10.720000 | 0.000000 | 0.660221 | 1.239464 |
| holdout2 | 1.0 | 26.084000 | 617.510000 | 23.000000 | 0.000000 | 0.660221 | 1.239464 |
| replication1 | 1.0 | 59.624000 | 618.000000 | 10.060000 | 0.000000 | 0.682542 | 1.240843 |
| replication2 | 1.0 | 22.927000 | 617.470000 | 26.170000 | 0.000000 | 0.682542 | 1.240843 |

All six passes met the two-hook integration gate, shapes, finiteness, clock offset and slope checks, per-frame nonnegativity tolerance and 0.45–1.65 BW total envelope. These are Boolean checks with no percentage margin. The digest covers both complete time maps and reconstructed force outputs in trial order. Each pair was bitwise identical.

Development pair `e3bd873a8c2c04300d874455e41dc2c7f48ca934fcde408b0dbfade7bd0c5b4c`

Independent pair `bae0328651353c104efad5a8b4eaf250b251f0e34d4d65cba31653f6db240a96`

Calibration replication pair 25fd17205773b4ccdfe10d46b08c3a973e8b5df0ce5daf85e09b11ef561ce212

## Negative controls

| Control | Reward | Clock | Bilateral | Total | Transfer | Rate | Failed pools | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | — |
| standalone_bypass | 0.0 | — | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 1.368433 | 2.636064 | 3.851429 | 7.470018 | 1.078742 | 5 | 9 |
| strong_competent_baseline | 0.0 | 1.108345 | 2.168410 | 2.856280 | 5.743437 | 0.709588 | 5 | 5 |

The untouched workspace passes smoke. A separate executable estimator rotates pelvic data and estimates loading from vertical acceleration and lateral balance but leaves the integration points untouched. Both are rejected before scoring. The static control uses per-device median lag, the actual frozen estimator and a bounded contact gate. The strong implementation uses iteratively reweighted curvature smoothing, banded solves with bounded extrapolation, robust sensor despiking, participant-specific lagged multichannel ridge estimation of total and share, nonlinear prior features, zero-phase filtering and constrained load redistribution. Both integrated controls met structural and force bounds. Their failures were quantitative.

### Strong baseline

| Regime | Clock | Bilateral | Total | Transfer | Rate | Exceeded caps |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.543263 | 1.463239 | 1.955382 | 4.013349 | 0.531443 | 0 |
| 1 | 0.630098 | 1.413861 | 1.810300 | 3.539729 | 0.390274 | 0 |
| 2 | 1.367474 | 2.576586 | 3.012329 | 8.093778 | 0.966755 | 4 |
| 3 | 0.562174 | 1.442102 | 1.876712 | 3.755847 | 0.467384 | 0 |
| 4 | 1.421804 | 1.701196 | 1.703968 | 6.083868 | 0.573377 | 1 |
| 5 | 0.558630 | 1.919649 | 2.564486 | 4.623301 | 0.554081 | 1 |
| 6 | 1.549765 | 3.037642 | 3.886280 | 8.312432 | 1.020873 | 5 |
| 7 | 0.816329 | 1.560271 | 1.981912 | 4.205941 | 0.530838 | 0 |
| 8 | 1.476497 | 1.631853 | 1.992650 | 4.744260 | 0.551033 | 1 |
| 9 | 1.479245 | 3.019789 | 4.658757 | 6.411761 | 0.886145 | 3 |
| 10 | 1.312858 | 2.580399 | 3.032111 | 7.753617 | 0.903389 | 3 |
| 11 | 1.582003 | 3.674334 | 5.800470 | 7.383358 | 1.139459 | 4 |

### Development oracle

| Regime | Clock | Bilateral | Total | Transfer | Rate | Exceeded caps |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.466792 | 1.186815 | 1.349308 | 3.941403 | 0.489599 | 0 |
| 1 | 0.474496 | 1.182255 | 1.220856 | 3.353933 | 0.340916 | 0 |
| 2 | 0.922769 | 1.563750 | 2.091031 | 4.767570 | 0.716144 | 0 |
| 3 | 0.480518 | 1.211307 | 1.369432 | 3.653200 | 0.440002 | 0 |
| 4 | 1.021092 | 1.207851 | 1.422411 | 3.954071 | 0.452159 | 0 |
| 5 | 0.444099 | 1.370624 | 1.193038 | 4.219278 | 0.389631 | 0 |
| 6 | 0.869345 | 1.890288 | 1.980276 | 6.837188 | 0.734072 | 0 |
| 7 | 0.640627 | 1.211674 | 1.386509 | 3.853386 | 0.472456 | 0 |
| 8 | 0.848784 | 1.269576 | 1.354931 | 3.918791 | 0.465910 | 0 |
| 9 | 0.960700 | 1.439004 | 1.397836 | 4.220948 | 0.400067 | 0 |
| 10 | 0.973320 | 1.747373 | 1.918771 | 5.873520 | 0.699064 | 0 |
| 11 | 1.021088 | 1.789993 | 1.699563 | 6.053300 | 0.549304 | 0 |

### Independent oracle

| Regime | Clock | Bilateral | Total | Transfer | Rate | Exceeded caps |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.458808 | 1.185791 | 1.329417 | 4.034024 | 0.527653 | 0 |
| 1 | 0.470761 | 1.102310 | 1.153834 | 3.090200 | 0.310653 | 0 |
| 2 | 0.889605 | 1.660869 | 2.316240 | 4.814393 | 0.702616 | 0 |
| 3 | 0.489492 | 1.266713 | 1.493568 | 3.898017 | 0.416646 | 0 |
| 4 | 1.140334 | 1.165822 | 1.332982 | 3.829695 | 0.450420 | 0 |
| 5 | 0.468856 | 1.291803 | 1.107873 | 4.025286 | 0.356905 | 0 |
| 6 | 0.900627 | 1.835689 | 1.870083 | 6.611385 | 0.698269 | 0 |
| 7 | 0.628939 | 1.168463 | 1.352610 | 3.836282 | 0.457685 | 0 |
| 8 | 0.843099 | 1.185105 | 1.541678 | 3.413135 | 0.434874 | 0 |
| 9 | 1.079344 | 1.550637 | 1.585808 | 4.460816 | 0.459283 | 0 |
| 10 | 1.033467 | 1.740554 | 1.972291 | 5.670476 | 0.728563 | 0 |
| 11 | 1.228297 | 1.627697 | 1.643048 | 5.128290 | 0.503455 | 0 |

## Additional calibration checks

Each prior cohort passed twice with matching digests. The rounds directory holds the first two pairs. The final directory holds replication and all final verification runs. The margins below apply final published limits to the recorded values.

| Cohort | Axis | Mean | Pool margin | Max | Cap margin |
|---|---|---:|---:|---:|---:|
| unseen | Clock | 0.763069 | 19.68% | 1.138375 | 15.24% |
| unseen | Bilateral | 1.403892 | 18.85% | 1.798463 | 20.77% |
| unseen | Total | 1.564792 | 17.21% | 2.048782 | 17.72% |
| unseen | Transfer | 4.423363 | 19.87% | 6.228203 | 23.58% |
| unseen | Rate | 0.507178 | 18.46% | 0.708356 | 20.41% |
| blind | Clock | 0.778341 | 18.07% | 1.066430 | 20.59% |
| blind | Bilateral | 1.409475 | 18.53% | 1.794647 | 20.94% |
| blind | Total | 1.582908 | 16.25% | 1.953420 | 21.55% |
| blind | Transfer | 4.404198 | 20.21% | 6.856895 | 15.87% |
| blind | Rate | 0.504838 | 18.84% | 0.730749 | 17.89% |
| replication | Clock | 0.804674 | 15.30% | 1.141278 | 15.02% |
| replication | Bilateral | 1.408721 | 18.57% | 1.812491 | 20.15% |
| replication | Total | 1.543432 | 18.34% | 1.951461 | 21.63% |
| replication | Transfer | 4.455402 | 19.29% | 6.730283 | 17.42% |
| replication | Rate | 0.508303 | 18.28% | 0.706435 | 20.63% |

The standalone module was also called independently on one phantom walk and produced a finite 2048 × 2 array. See bypass_check.log. Its integration failure is independent of accuracy.
