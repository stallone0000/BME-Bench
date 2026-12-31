# Round 0 engineering report

## Scope and fit

This is a CPU-only masked EEG restoration task inside the supplied PyTorch implementation. The published evaluation of learned downstream representations would require external data and extensive pretraining. The central signal and representation operators run from fixed calibration on the shared ARM64 base. No external weights, network or GPU are required. The phantom and compressed backup extend the research setting to archive recovery. They do not validate a medical device or reproduce the reported clinical accuracies. See PROVENANCE.md for evidence and the license caveat.

The 19 electrodes form five anatomical regions in the original pretraining topology. Each ten-second case mixes 32 oriented dipoles in an idealized homogeneous conductor. The spatial gain is proportional to the projection of source orientation on the displacement divided by cubed distance. It is centered and normalized by column. Source spectra, burst envelopes, common average reference and pre-reference ADC noise yield correlated data with time-varying power. The backup transmits 16 of 200 final coefficients per channel-second. It has Gaussian noise plus rare gross errors. Masks persist across patches and disproportionately affect one part of the montage. The independent run changes every draw of source innovations, ADC noise, packet noise and impulse locations and amplitudes while holding the ten calibrated instruments and lead-loss schedules fixed. Calibration pilots used seeds 9462 and 357921. After setting limits we used 78145093 for independent testing.

| Regime | Focus | Hz | Dropout bias | Missing per second |
|---|---|---:|---|---:|
| 0 | O1 | 10 | posterior | 11 |
| 1 | C3 | 21 | left | 12 |
| 2 | Fz | 3 | anterior | 11 |
| 3 | Cz | 13 | bilateral lateral | 12 |
| 4 | T4 | 7 | right | 12 |
| 5 | F7 | 31 | anterior | 12 |
| 6 | Pz | 6 | posterior | 12 |
| 7 | T3 | 16 | left | 13 |
| 8 | O2 | 2 | right | 12 |
| 9 | C4 | 39 | bilateral lateral | 12 |

## Critical execution path

The extraction retains the convolutional and spectral embedding, depthwise position encoding, multi-resolution temporal and spatial banks, cyclic regional representative mask, pooled regional descriptor, both grouped attention operators, feedforward residuals and projection. Recovery needs the actual nonlinear measurement. The archive side builds it from the pristine module with separate indexing logic in tests/reference.py, including unpadded time groups. The worker only receives measurements and conformance probes. The verifier checks forward and input-adjoint responses for four clip lengths, requires module calls during every recovery and independently regenerates the complete output packet. Clean waveform and backup targets remain in the verifier process. Tests run under the ordinary Harbor trust model, without an adversarial OS security boundary.

The reference fixes ordering of masks and outputs, temporal plane layout and invalid padding keys. It computes the conditional mean in the innovation domain with a matrix-free conjugate gradient solve and the visible common-average noise precision. The second stage uses the conditional covariance as an inverse-Hessian initialization inside a limited-memory quasi-Newton method, retaining dual innovations and primal displacements. Its robust objective uses derivatives through the two full encoder blocks. Every update is confined to the zero-sum missing-lead subspace. Direct selection preserves measured samples exactly. Dynamic detail, spectral magnitudes and bipolar contrasts penalize smooth interpolation. Overfitting the corrupted projection compromises the intact backup and waveform measurements.

## Oracle measurements

Harbor 0.28.0 accepted Task.is_valid_dir and Task construction. Manual runs used the required dev tag and the private run wrapper with two CPU quota, all four two-thread environment settings, no network, no GPU and 3 GiB memory and swap total. Internal PyTorch intra-op concurrency is one for predictable operation under contention. Only the public smoke fixture changed between the first and second measured runs, to ensure a gap at each time in its two-second example. The graded code and data are identical between repeats. The 600 s timeout is a guard. No timing rankings are used.

| Suite and run | Reward | Verify seconds | Timeout factor | Peak cgroup MiB |
|---|---:|---:|---:|---:|
| dev 1 | 1.0 | 78.941 | 7.60× | 760.76 |
| dev 2 | 1.0 | 80.003 | 7.50× | 761.94 |
| unseen 1 | 1.0 | 69.488 | 8.63× | 760.10 |
| unseen 2 | 1.0 | 86.151 | 6.96× | 761.39 |

An independent NumPy test recomputed the five metrics using label-based chains and an explicit complex Fourier matrix (a-controls/metric_check.py). All values agreed at relative tolerance 1e-11. Each repeated suite produced identical per-recording metrics. Headroom is 100 × (limit − error) / limit. W, S and B are normalized energy errors. D and Z are relative RMS errors. A and B below denote cap groups {0,2,3,6,8} and {1,4,5,7,9} for ceilings that differ between groups. Maxima use every applicable case.

| Axis | Scope | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|
| W | mean | 0.1300 | 0.103672 | 20.25% | 0.106986 | 17.70% |
| W | max A | 0.1190 | 0.092205 | 22.52% | 0.099081 | 16.74% |
| W | max B | 0.1900 | 0.152976 | 19.49% | 0.154399 | 18.74% |
| D | mean | 0.6660 | 0.532939 | 19.98% | 0.531731 | 20.16% |
| D | max | 0.7600 | 0.604579 | 20.45% | 0.606868 | 20.15% |
| S | mean | 0.0845 | 0.067487 | 20.13% | 0.069610 | 17.62% |
| S | max | 0.1130 | 0.088283 | 21.87% | 0.090846 | 19.61% |
| B | mean | 0.1440 | 0.114548 | 20.45% | 0.115878 | 19.53% |
| B | max A | 0.1310 | 0.103701 | 20.84% | 0.108410 | 17.24% |
| B | max B | 0.2090 | 0.165543 | 20.79% | 0.170779 | 18.29% |
| Z | mean | 0.0500 | 0.040426 | 19.15% | 0.039195 | 21.61% |
| Z | max | 0.0630 | 0.048376 | 23.21% | 0.048360 | 23.24% |

All four runs passed the four forward and adjoint checks at relative tolerance 3e-5 with exact zero masked derivatives. All ten recordings per run passed shape, float32, finite values, call-path coverage, exact visible data, absolute amplitude ≤ 1, absolute reference drift ≤ 1e-6 and packet agreement ≤ 3e-5. These are hard invariants with no percentage slack target. Per-recording rows and resource counters are retained in the matching private log files.

## Negative controls

Each control starts in a clean container. The first two are rejected before quantitative grading. The bypass executes a separate inverse solver and leaves the original encoder unchanged. The decoupled solver repairs the full encoder and uses a global Gaussian conditional estimate with sensor reference correction, without using the backup in recovery. The strong solver takes that same conditional estimate, models the residual spectrum from all calibrated bands with an ADC floor, and fits the corrupted packet through the repaired network with a heavy-tailed loss, a Gaussian innovation penalty and 80-iteration strong-Wolfe L-BFGS. It preserves visible data and the reference constraint. The principal difference from the oracle is its stationary marginal approximation for the innovation covariance.

| Control | Reward | Mean W / D / S / B / Z | Failed pooled axes or gate | Regimes failing ≥2 axes |
|---|---:|---|---|---:|
| nop | 0.0 | — | encoder mismatch | — |
| standalone_bypass | 0.0 | — | encoder mismatch | — |
| decoupled_or_static | 0.0 | 0.227398 / 0.620715 / 0.136950 / 0.242036 / 0.253608 | WSBZ | 10 |
| strong_competent_baseline | 0.0 | 0.163869 / 0.584900 / 0.105438 / 0.182121 / 0.047663 | WSB | 8 |

| Regime | Strong W / D / S / B / Z | Exceeded ceilings |
|---|---|---|
| 0 | 0.136118 / 0.572349 / 0.066745 / 0.144893 / 0.040925 | WB |
| 1 | 0.231521 / 0.593499 / 0.133161 / 0.248114 / 0.063149 | WSBZ |
| 2 | 0.101500 / 0.606492 / 0.100721 / 0.126055 / 0.039058 | none |
| 3 | 0.134160 / 0.551032 / 0.074899 / 0.152585 / 0.034911 | WB |
| 4 | 0.189860 / 0.651645 / 0.118322 / 0.220932 / 0.060523 | SB |
| 5 | 0.224453 / 0.566638 / 0.135931 / 0.255450 / 0.057778 | WSB |
| 6 | 0.143116 / 0.575855 / 0.095672 / 0.143432 / 0.038782 | WB |
| 7 | 0.199292 / 0.576765 / 0.092327 / 0.226839 / 0.054333 | WB |
| 8 | 0.116963 / 0.644301 / 0.116540 / 0.138970 / 0.041472 | SB |
| 9 | 0.161709 / 0.510426 / 0.120065 / 0.163941 / 0.045700 | S |

The strong baseline spent 121.19 seconds in verification under load. It completed within the 600 s guard and failed on accuracy. The 120 s execution target applies to the oracle. The control results establish discrimination against these implementations only. A blind frontier-agent trial remains for independent review.

To repeat from this private directory, run `./run build`, then `./accept dev.1 dev.2 unseen.1 unseen.2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The alternate harness changes only the fixture seed in a disposable verifier copy. Run `./scan` for the public hash list and `python3 make_report.py` for consistency assertions and the final report. Remove the dev tag after testing.
