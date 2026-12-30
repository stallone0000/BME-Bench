# Blind verification of the dual-camera monitor

**Return to Role A.** The reference implementation failed 11 regime limits across glare and combined corruption. All pooled means passed. The NIR outage also left less than 15% margin on both rate measures. No workloads, thresholds or scoring rules were changed after unblinding.

## Public audit and design

The ten public hashes match the handoff. Text and printable binary checks found no identifying provenance or infrastructure strings. The license links to its generic license site. The specified ARM64 neuro-signal image inherits root. The calibrated CPU dual-stream reader executes differential normalization, 3-D convolutions, spectral fusion and bidirectional state scans. The response is scored directly. The contract permits rate estimation from the pulse alone. It specifies offline data and no malformed dictionary behavior, so tests cover missing observations and malformed returns without imposing causality or extra input rules.

The prior tests were moved unopened to previous.kgCAVL/tests. The new suite was hashed in b-controls/frozen.sha256 before solution access. Each regime uses three independent NumPy draws keyed by 948712, regime index and replicate. The generator integrates two sub-0.45 Hz rate oscillations and a trend, applies zero-mean transit delays, shared respiratory and regional gains, and two weaker harmonics. Separate normalized shutters act on density. In-band lighting, heteroscedastic noise, moving highlights and impulsive errors precede masking. Gaps include entire beds and frames. The table below lists all regimes.

The scorer validates ASTs, scan bytes and calibration digest, then starts a persistent isolated Python worker. It supplies fresh measurements and independently recomputes both responses with stock code. It checks typed arrays, finite bounds, variance, preserved inputs and instrument state, and exact nonconsecutive replay. The 151 checks comprise 48 clip validations, 96 regime limits, six pooled limits and one execution and integrity gate. Unreached checks fail. Each clip has equal weight. One failure vetoes reward. A process group monitor samples worker and child proportional memory at 100 ms intervals against 3 GiB. This excludes the trusted scorer and can miss brief spikes. Shared root in the main container limits isolation against deliberate tampering.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verifier seconds | Exceptions | Worker peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 140 | 11 | 36.719354 | 0 | 518060 |
| nop | 0.0 | 0 | 151 | 2.924503 | 0 | 347635 |

The 600 s timeout covers 16.34 times oracle verification. Native logs are under synth/b-verify-jobs with the task ID and agent suffix. Run b-controls/native.sh from the repository root to reproduce both jobs.

## Oracle errors

Each column reports a mean over three clips or the full pool. The two rate columns use bpm. The verifier compares unrounded values.

| Regime | Pulse | Increment | Contrast | Response | Rate | Change |
|---|---:|---:|---:|---:|---:|---:|
| steady-light | 0.0005535706715 | 0.0006693548715 | 0.0006467836071 | 1.889339366e-06 | 0.00284761229 | 0.004535803638 |
| slow-rise | 0.001112694932 | 0.001681004304 | 0.001690858759 | 2.701684082e-06 | 0.005136644338 | 0.008256414588 |
| fast-fall | 0.0009241205894 | 0.001141771393 | 0.0009025692856 | 5.613586156e-06 | 0.004604489858 | 0.007254499126 |
| sprint | 0.0007212663234 | 0.000854728437 | 0.0008074357397 | 9.307019564e-07 | 0.005639711089 | 0.009084883441 |
| deceleration | 0.0009997669132 | 0.001522510034 | 0.001346805872 | 1.057101129e-05 | 0.007492743937 | 0.01102087661 |
| acceleration | 0.002128857015 | 0.003270423462 | 0.003314835928 | 3.696939906e-05 | 0.01544193462 | 0.02316692179 |
| shutter-drift | 0.001255718382 | 0.00161804435 | 0.001332012438 | 1.093648182e-05 | 0.006914748052 | 0.01076734817 |
| glare | **0.004141227703** | **0.005145237875** | **0.00747913622** | **0.0001261370904** | **0.02176554355** | **0.03294958642** |
| low-light | 0.001060258358 | 0.00145740311 | 0.001456323612 | 3.795382321e-06 | 0.005719688455 | 0.00873145286 |
| nir-loss | 0.002070790264 | 0.002710684295 | 0.003301862859 | 1.430711594e-05 | 0.02017635656 | 0.03219786635 |
| rgb-loss | 0.001282218566 | 0.0017494908 | 0.001693672371 | 1.118460348e-05 | 0.01120187144 | 0.01767461905 |
| bed-gap | 0.0008759323661 | 0.001283385642 | 0.001207944358 | 5.002848175e-06 | 0.004243555911 | 0.006536802086 |
| sync-gap | 0.0005429268729 | 0.0006514912482 | 0.0006379031024 | 9.366492095e-07 | 0.004669777259 | 0.007098763959 |
| chromatic-drift | 0.001449992938 | 0.002137711518 | 0.002092449602 | 1.832327194e-05 | 0.01110798347 | 0.0171047346 |
| edge-loss | 0.001272557306 | 0.001572952902 | 0.001472936242 | 6.41057384e-06 | 0.01342513202 | 0.0219011247 |
| mixed | **0.003576902435** | **0.004838479738** | **0.005819923039** | 2.849312385e-05 | **0.0263706731** | **0.04015074952** |
| pooled | 0.001498050102 | 0.002019042124 | 0.002200215815 | 1.776267893e-05 | 0.01042240412 | 0.01615202793 |

Margin is 100 × (1 − mean error / ceiling). The largest regime mean gives the minimum regime margin on each axis.

| Axis | Pooled limit | Pooled margin | Worst regime | Regime limit | Minimum margin |
|---|---:|---:|---|---:|---:|
| pulse | 0.00225 | 33.42% | glare | 0.00275 | -50.59% |
| increment | 0.0034 | 40.62% | glare | 0.0046 | -11.85% |
| contrast | 0.00415 | 46.98% | glare | 0.0055 | -35.98% |
| response | 3.3e-05 | 46.17% | glare | 9.8e-05 | -28.71% |
| rate | 0.016 | 34.86% | mixed | 0.0215 | -22.65% |
| change | 0.023 | 29.77% | mixed | 0.0325 | -23.54% |

## Private controls

Run bash b-controls/replay.sh nop standalone-bypass naive strong-competent-baseline cubic polynomial from this authoring directory. The archived classical implementation uses robust camera regression, inverse-variance shutter fusion, third differences and local harmonic chirps. Cubic adds phase curvature and spline interpolation. Polynomial uses a global degree-12 Legendre phase and profiles smooth harmonic envelopes across all beds. The naive estimator uses green medians and a constant rate. The standalone spectral reader violates the protected AST. The untouched starter fails pulse variance.

| Control | Reward | Pass | Fail | Regimes missing limits | Pooled rate | Pooled change |
|---|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | 0 | 151 | unreached | unreached | unreached |
| standalone-bypass | 0.0 | 0 | 151 | unreached | unreached | unreached |
| naive | 0.0 | 49 | 102 | 16 | 36.74603961 | 4.043661919 |
| strong-competent-baseline | 0.0 | 52 | 99 | 16 | 1.142385636 | 1.298314939 |
| cubic | 0.0 | 52 | 99 | 16 | 0.2399155637 | 0.322254001 |
| polynomial | 0.0 | 52 | 99 | 16 | 0.7970957298 | 0.4959613788 |

## Post-freeze diagnostic

A separate disposable container ran b-controls/diagnostic.sh with five initial Huber reweighting steps before the reference spatial rejection rule. This diagnostic leaves the submitted solution and verifier untouched and does not count as a native oracle result.

Diagnostic reward 1.0 with 151/151 checks passing. The highest fraction of a ceiling across all 102 means was 43.8835%.
