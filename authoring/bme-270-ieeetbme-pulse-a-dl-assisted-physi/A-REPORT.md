# Role A verification record

## Study design

The task is repeat-beat inverse electrocardiography at 1 kHz. Each regime has ten whole beats with 192 body leads and 490 epicardial nodes. The verifier uses 17 experimental canine pacing traces, the aligned sock geometry and eight boundary-element operators from the pinned repository. The image contains no hidden input files. On each call the solver receives the historical beat, nominal matrix, coordinates and current measurement only.

The target is a new phantom, generated from the measured beat with heterogeneous conduction delay, localized slowing, time-varying distortion and amplitude and shape changes. The simulated torso contribution of lung conductivity varies during the beat. The measured channels then receive independent noise, drift and intermittent bursts. The reference and target share the same site. Generalization here tests independent follow-up draws from the same preparation library, not unseen patients.

## Execution path

The private proof.py verifies AST equality of DFBlock, normalize_by_axis and denormalize after dropping docstrings. The inference loop is adapted from test_model. Three real analytical solves per beat mean 360 solves per verification. The first two produce the only contemporaneous input to the prior. The third reconciles it with conditioned measurements. The driver and fixed module prefixes are checked against independent SHA-256 digests. A separate process holds ground truth, forces the fixed driver and evaluates its numeric arrays. This is an integration check, not a security sandbox.

The network weights are absent upstream. The open prior extension replaces the original neural core with a deterministic empirical waveform model. The oracle fits slow offsets from quiet ends, suppresses outliers using the lead subspace, then estimates global dilation and spatially smooth delay, gain and curvature in observable modes. It uses coarse and fine nonlinear optimization with analytic gradients. The prior is learned from the supplied recording and current measurements, without access to the hidden deformation fields. Linear interpolation and a smooth central timing basis differ from the phantom's cubic resampling and compact parabolic distortion. The final forward loss is evaluated against the clean time-varying simulation.

Under-regularization amplifies measurement artifacts and steepens derivatives. Over-smoothing blurs activation, and copying the historical beat misses the new front. The voltage, spatial map, temporal slope, activation and torso tests respond differently to these errors. The bounds on voltage and reference are simulator invariants only.

## Calibration and independent verification

An initial six-record pilot per regime passed on seed 7310983 but its smallest margin was 7.8%. Ten records per regime were adopted to stabilize the estimates. This seed became calibration data. A subsequent check on 3946372 exposed a large sensor residual in the mixed regime. Spatial CC loss was 0.03036 against 0.027. That draw also moved to calibration. The final pipeline adjusts clipping for leverage and increases robust iterations. On that calibration draw the mixed regime’s mean temporal error fell from 0.22511 to 0.20296, and forward error fell from 0.03493 to 0.02842. Both comparisons use unchanged error definitions. The final spatial score uses the upstream normalized map distance to measure errors in Euclidean units, avoiding quadratic sensitivity to a small number of distorted frames. The 120-record development seed is 1452801. The final independent seed is 1136320579 (first 32 bits of SHA-256 of followup-unseen-v3). Each draw uses a separate generator per regime and record. In both suites the two runs were identical at full reported precision, including all 60 regime values. Headroom is 100 times (limit − measured) divided by limit. Worst denotes the largest regime mean, separately by loss. Rounding is for display only.

| Loss | Lock | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Temporal RE | pooled | 0.197 | 0.1550649 | 21.29% | 0.1578072 | 19.89% |
| Temporal RE | worst | 0.2395 | 0.1823441 | 23.86% | 0.2001779 | 16.42% |
| Spatial map distance | pooled | 0.188 | 0.1496613 | 20.39% | 0.1498077 | 20.32% |
| Spatial map distance | worst | 0.231 | 0.1834860 | 20.57% | 0.1898750 | 17.80% |
| Slope RE | pooled | 0.479 | 0.3761679 | 21.47% | 0.3843955 | 19.75% |
| Slope RE | worst | 0.554 | 0.4332136 | 21.80% | 0.4469726 | 19.32% |
| Activation MAE (ms) | pooled | 0.978 | 0.7678741 | 21.48% | 0.7957483 | 18.64% |
| Activation MAE (ms) | worst | 1.253 | 1.0634694 | 15.13% | 1.0610204 | 15.32% |
| Forward RE | pooled | 0.0263 | 0.0209270 | 20.43% | 0.0209317 | 20.41% |
| Forward RE | worst | 0.0359 | 0.0296143 | 17.51% | 0.0284943 | 20.63% |

All 120 of 120 records in each run passed schema, finite-value, 100 mV absolute ceiling and 1e−8 mV reference checks. The two suites passed 60 of 60 regime inequalities and five of five pooled inequalities each. Structural and discrete checks have no percentage cushion.

| Run | Reward | Docker wall seconds | Cgroup peak MiB | 600 s multiple |
|---|---:|---:|---:|---:|
| final1 | 1.0 | 89.59 | 430.6 | 6.70× |
| final2 | 1.0 | 84.87 | 426.2 | 7.07× |
| hold1 | 1.0 | 90.25 | 424.3 | 6.65× |
| hold2 | 1.0 | 82.14 | 423.9 | 7.30× |

## Controls

All controls ran in clean copies of the development image with the production verifier. Values are ordered as temporal, spatial, slope, activation and forward. Regime counts use the separate worst-regime ceilings.

| Control | Reward | Pooled losses or first failure | Regimes over any ceiling | Over at least two |
|---|---:|---|---:|---:|
| nop | 0.0 | ValueError: voltage or reference violation | — | — |
| standalone_bypass | 0.0 | ValueError: changed fixed code in engine.py | — | — |
| decoupled_or_static | 0.0 | 0.503750 / 0.478602 / 1.093862 / 4.478844 / 0.047067 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.227974 / 0.224660 / 0.574465 / 1.365255 / 0.022849 | 10 | 6 |

The starter passes its intermediate estimate unchanged. The standalone program applies independent regularized inversion about the historical beat. It runs the smoke test successfully, then fails the fixed-driver check. The static prior and strong control use the same robust signal conditioning as the oracle. The strongest control adds three-start robust global registration followed by five scales of joint Gauss-Newton delay and amplitude fitting with spatial covariance, regularization and step selection. Its code exploits the known operator and reference. It has no access to labels.

| Regime | Strong control means | Failed worst ceilings |
|---|---|---|
| 1. Mixed timing | 0.233495 / 0.218655 / 0.603447 / 1.542041 / 0.018823 | Slope RE, Activation MAE (ms) |
| 2. Low SNR | 0.206417 / 0.195556 / 0.530965 / 0.995714 / 0.024176 | none |
| 3. Burst clusters | 0.231181 / 0.253846 / 0.644345 / 1.610204 / 0.025151 | Spatial map distance, Slope RE, Activation MAE (ms) |
| 4. Drift | 0.242680 / 0.237545 / 0.618440 / 1.460816 / 0.027701 | Temporal RE, Spatial map distance, Slope RE, Activation MAE (ms) |
| 5. Conductor mismatch | 0.213108 / 0.203478 / 0.522658 / 1.214082 / 0.021581 | none |
| 6. Regional delays | 0.221714 / 0.214922 / 0.566401 / 1.329592 / 0.020904 | Slope RE, Activation MAE (ms) |
| 7. Gain dispersion | 0.228734 / 0.211033 / 0.516945 / 1.286327 / 0.019398 | Activation MAE (ms) |
| 8. Time compression | 0.235264 / 0.222366 / 0.577659 / 1.219388 / 0.021772 | Slope RE |
| 9. Focal slowing | 0.193123 / 0.203880 / 0.515759 / 1.253673 / 0.018632 | Activation MAE (ms) |
| 10. Phase curvature | 0.258185 / 0.266997 / 0.642011 / 1.706327 / 0.023653 | Temporal RE, Spatial map distance, Slope RE, Activation MAE (ms) |
| 11. Shape variation | 0.223405 / 0.225657 / 0.544379 / 1.394286 / 0.020997 | Activation MAE (ms) |
| 12. Combined stress | 0.248379 / 0.241986 / 0.610571 / 1.370612 / 0.031401 | Temporal RE, Spatial map distance, Slope RE, Activation MAE (ms) |

## Reproduction

Build environment with the tag `bmebench-a-bme-270-ieeetbme-pulse-a-dl-assisted-physi:dev`. Run the private run.sh with mode oracle and a log stem for the production verifier or additionally supply the independent seed to invoke the same evaluator on new draws. Use a control name as mode for negative tests. Log files record the complete score vectors and cgroup memory peak. Timing includes container setup, installation and teardown. The independent runs call evaluate(seed) in grade.py using independent.py, with the same scoring and fixed-code checks as the production shell. The harness uses two allocated CPUs, no network, no GPU and a hard 3 GiB memory cap. BLAS libraries use one numerical thread internally to avoid small-matrix contention. Harbor parsed the task and the project anonymity scan passed. See PUBLIC-HANDOFF.md for the public file manifest. No frontier agent trial was performed in this role.
