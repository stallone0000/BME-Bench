# Independent verification of optical vital-sign recovery

**Needs Role A repair.** The native oracle failed 8 of 75 checks. Four pooled errors, four regime decisions and three individual records failed. The regime decisions include their center checks. Require a revised estimator or an explicit revision to the published acquisition and scoring contract before promotion. Keep the fixed seeds and include both low perfusion and high read noise in the repair evaluation.

## Public review and blind design

All nine public hashes matched the handoff. Manual review found no identifying metadata, local paths or external URLs. The image inherits root from the authorized physics-robotics arm64 base. The published ending-frame clock increments resolve the phase convention. No remaining scoring tie-break was needed. Evaluation is offline and CPU-only. No causal or malformed-input requirements apply to these finite, complete records.

The previous tests were moved aside unread. The four new files were hashed in b-controls/frozen.sha256 before oracle access. The post-freeze upstream comparison confirmed the low-rank expert computation and gated bank. The verifier checks source hashes, observes the driver, query, bank, three gates and three experts, checks the calibrated observation against the independently synthesized input, then observes recovery and measurement. Nonzero reference channels and queries exercise calibration. A separate process keeps clean targets and scores outside the candidate worker. This checks the integration path within the shared container and does not provide a security boundary against malicious root code.

Each regime has five seeded, permuted grids. The generator integrates both clocks, generates three pulse harmonics, varies envelope, drift and oxygen level, and adds spatial illumination, tinted shading, Gaussian read noise and tracking errors. Before acceptance it checks usable row counts and runs, gain drift, RMS bounds, the minimum singular value after gray and affine projection on every distinct regular mask, and coherent residual power. Crest labels use the clean samples and quadratic refinement. Full scores use the prescribed trims and half-open windows.

The 75 checks comprise 60 record decisions on center maxima, 12 joint regime decisions, pooled accuracy, exact repeatability and memory. Invalid returns or execution errors stop evaluation with a failure. The shell initializes failure evidence before starting the 570-second timeout. Fresh temporary files are removed on exit. Memory uses the main container cgroup peak, which can include earlier activity in that container. No GPU is allocated.

## Native Harbor 0.28.0 results

| Agent | Reward | Pass | Fail | Harbor verify seconds | Trial seconds | Exceptions |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 67 | 8 | 10.512476 | 24.013538 | 0 |
| nop | 0.0 | 0 | 1 | 4.623458 | 17.817371 | 0 |

The 600-second timeout allows 57.08 times the oracle verification interval. Peak memory was 454,971,392 bytes, below 3 GiB. Exact repetition passed. The independent offline replay in b-controls/audit_frozen.py removed the raw nuisance channels and used the supplied torch loss plus separately calculated directional distances and track errors. All 60 records agreed with Harbor to within 1.1e-12 absolute error. This rules out calibration inversion and score arithmetic as explanations for the failures.

## Quantitative margins

Headroom is 100 × (limit − observed) / limit. Negative values exceed the maximum. The required minimum is 15%. Values below are for display only. The full precision native evidence is under synth/b-verify-jobs in the task's oracle and nop job directories.

| Scope | Axis | Limit | Oracle | Headroom | Strong control |
|---|---|---:|---:|---:|---:|
| Pooled | wave | 0.00076 | 0.001028611871 | -35.34% | 0.003171079417 |
| Pooled | optical | 0.047 | 0.04710294866 | -0.22% | 0.07995972589 |
| Pooled | crest | 1.48 | 1.688625358 | -14.10% | 3.968554814 |
| Pooled | hr | 0.042 | 0.04593695625 | -9.37% | 0.08390826317 |
| Pooled | rr | 0.085 | 0.07874472672 | 7.36% | 0.06101832511 |
| Pooled | sat | 0.47 | 0.3971351691 | 15.50% | 0.4479692521 |
| Worst mean | wave | 0.00128 | 0.001994811692 | -55.84% | 0.006120784549 |
| Worst mean | optical | 0.058 | 0.06564473993 | -13.18% | 0.112099998 |
| Worst mean | crest | 2.6 | 2.97879091 | -14.57% | 5.137165323 |
| Worst mean | hr | 0.057 | 0.07104320473 | -24.64% | 0.1204367407 |
| Worst mean | rr | 0.095 | 0.1093029215 | -15.06% | 0.08429628265 |
| Worst mean | sat | 0.7 | 0.6239940218 | 10.86% | 0.8650865423 |
| Worst center | hr | 0.26 | 0.2719699201 | -4.60% | 0.3966982932 |
| Worst center | rr | 0.58 | 0.4675274169 | 19.39% | 0.3927345765 |
| Worst center | sat | 2.16 | 2.353375697 | -8.95% | 2.830507773 |

## Oracle regimes

| Regime | Wave | Optical | Crest ms | HR | RR | Saturation | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| slow_pulse | 0.00094944502 | 0.047518154 | 1.8539955 | 0.046544161 | 0.06896623 | 0.52371875 | Fail |
| rapid_pulse | 0.00068735968 | 0.040114596 | 0.9533597 | 0.037294662 | 0.059334813 | 0.38381705 | Pass |
| slow_breath | 0.00069075063 | 0.038935074 | 1.4844513 | 0.032923272 | 0.078232839 | 0.24561917 | Pass |
| rapid_breath | 0.00097568707 | 0.046417277 | 1.3587787 | 0.043374611 | 0.059008613 | 0.40768029 | Pass |
| low_perfusion | 0.0012787593 | 0.052379553 | 2.5205102 | 0.048712945 | 0.1078188 | 0.51949114 | Fail |
| read_noise | 0.0019948117 | 0.06564474 | 2.9787909 | 0.071043205 | 0.10930292 | 0.62399402 | Fail |
| colored_shade | 0.00091775136 | 0.045433751 | 1.5297384 | 0.046002503 | 0.084603986 | 0.44727212 | Pass |
| persistent_motion | 0.00098779664 | 0.046260605 | 1.5613958 | 0.038870786 | 0.082244671 | 0.34259155 | Pass |
| tracking_loss | 0.00072998564 | 0.041967717 | 1.1384883 | 0.033472232 | 0.067999201 | 0.37232255 | Pass |
| rate_swing | 0.00087879934 | 0.043821993 | 1.4017968 | 0.04757624 | 0.081871605 | 0.33681727 | Pass |
| desaturation | 0.00063637096 | 0.038560118 | 1.2323046 | 0.04439695 | 0.064057552 | 0.25819025 | Pass |
| combined | 0.0016158252 | 0.058181806 | 2.2498941 | 0.06103191 | 0.081495486 | 0.30410788 | Fail |

Slow pulse record 1 missed saturation by 2.278944 points. Read noise records 0 and 2 missed HR by 0.271970 and 0.263000 bpm. Record 2 also missed saturation by 2.353376 points. Record numbers start at zero. The worst regime means for all six axes occurred under read noise.

## Private discrimination controls

| Control | Reward | Pass | Fail | Total | Failed regimes |
|---|---:|---:|---:|---:|---:|
| nop | 0.0 | 0 | 1 | 1 | Stopped |
| standalone-bypass | 0.0 | 0 | 1 | 1 | Stopped |
| static | 0.0 | 2 | 73 | 75 | 12 |
| strong-competent-baseline | 0.0 | 50 | 25 | 75 | 11 |

The starter raises at recovery. The compilable standalone median estimator replaces the driver and fails source integrity. Static reconstruction projects out each affine color field independently and applies a fixed bandpass. The strong control uses orthogonal color contrasts, nine robust spatial fits with local reliability, interpolation across dropouts, spectral carrier tracking, three-harmonic demodulation, fractional peaks, a cubic cardiac clock, joint modulation spectra and calibrated saturation. It passed pooled breathing and saturation, failed four other pooled axes, and completed the repeat and memory checks.

The control builder, Docker runner and individual log directories are under b-controls. The supplied task contained no identified earlier-round winning submission. The earlier phase convention report concerned contract repair.
