# Role B independent verification

**Needs Role A repair.** The oracle misses seven mandatory limits in two regimes. Both native runs completed with zero Harbor exceptions. All four independent controls earned zero.

## Public audit and independence

The ten SHA-256 values matched the handoff. The public files and printable calibration strings revealed no requested provenance or host identifiers. The license contains a generic license link. The arm64 neuro-signal base has an empty Docker user setting and the Dockerfile inherits root. The reader combines differential normalization, dual 3D convolution streams, cross-modal fusion and bidirectional sequence processing with a real calibration. The contract gives explicit formulas and aggregation rules. No blocking ambiguity was found.

I moved the earlier tests unread to b-original-tests. The independent suite was hashed in b-freeze.sha256 before opening the solution. After a worker exit race in a control, I amended only resource monitoring to count descendant RSS and handle process exits, recorded b-final.sha256 and repeated the runs. The signals, grading formulas and cutoffs stayed frozen.

## Workloads and execution

The 12 rows below each contain three clips seeded by [471133, regime index, clip index]. The imposed phase integrates an affine rate with sinusoidal modulation. Four mean-zero delays shift the waveform. Each region has its own harmonics and varying gain. Separate normalized shutter matrices act before adding camera-specific light, heterogeneous noise, glints and sparse sensor errors in log density. Stressors include slow and fast beats, opposite rate ramps, moving reflections, timing skew, low light, full-frame outages including endpoints, visible fading, infrared noise drift and regional dropout.

The harness checks syntax outside both editable bodies, scan bytes and calibration digest. A persistent unprivileged worker receives fresh arrays and returns fixed-size binary results. A separate trusted process evaluates both responses. Input mutation, instrument state, malformed outputs, finite ranges, regional variance and replay consistency are checked. The contract defines no behavior for malformed input dictionaries, so no invalid scans are scored. Resource checks sample combined RSS every 100 ms, which can miss brief spikes and double-count shared pages. A shell timeout leaves a failing result. Clips count as interface checks. Each of the 78 quantitative checks counts separately. Early failures stop evaluation.

## Harbor 0.28.0 on Docker

| Agent | Reward | Passed | Failed | Total | Verify seconds | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 110 | 7 | 117 | 19.658802 | 1288052 |
| nop | 0.0 | 2 | 1 | 3 | 2.061967 | 1074800 |

The 600 s verifier budget is 30.52 times the measured oracle duration. Native results are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. The public TOML omits an explicit network policy. No verifier step uses the network. Independent controls and scoring replay ran with Docker networking disabled.

## Independent controls

| Control | Reward | Passed | Failed | Total | Mechanism |
|---|---:|---:|---:|---:|---|
| nop | 0.0 | 2 | 1 | 3 | Starter pulse has zero variance |
| standalone-bypass | 0.0 | 0 | 1 | 1 | Standalone sinusoid replaces protected loader code |
| static | 0.0 | 48 | 69 | 117 | Regional green medians with fixed 75 bpm |
| strong | 0.0 | 80 | 37 | 117 | Robust camera regressions, regularized shutter inversion and local three-harmonic chirp fitting |

The strong control failed 11 regimes plus pooled grading. Its sole passing regime was asynchronous. No previous-round winner was supplied. Reproduction scripts and raw results are in b-controls.

## Oracle and strong control

Cells give oracle / strong control. The two rightmost axes use bpm. Values are rounded for display only.

| Regime | Pulse | Increment | Contrast | Response | Rate | Change |
|---|---:|---:|---:|---:|---:|---:|
| reference | 0.033094 / 0.066153 | 0.047722 / 0.151403 | 0.059532 / 0.136533 | 0.017488 / 0.164159 | 0.324009 / 0.568916 | 0.488178 / 0.566279 |
| slow | 0.048120 / 0.121080 | 0.075383 / 0.236096 | 0.106453 / 0.334286 | 0.020416 / 0.261403 | 0.233578 / 0.655870 | 0.374171 / 0.715374 |
| rapid | 0.076573 / 0.276535 | 0.152264 / 0.421370 | 0.080366 / 0.390974 | 0.017552 / 0.161683 | 0.349106 / 0.915877 | 0.516988 / 0.803711 |
| deceleration | 0.064055 / 0.192641 | 0.101557 / 0.301772 | 0.097361 / 0.385607 | 0.022535 / 0.149397 | 0.452450 / 1.030535 | 0.651977 / 0.963684 |
| acceleration | 0.056560 / 0.179351 | 0.089969 / 0.257715 | 0.087254 / 0.363590 | 0.013122 / 0.197740 | 0.328180 / 0.968921 | 0.493310 / 0.747780 |
| specular | 0.255464 / 1.686315 | 0.334166 / 1.028938 | 0.493824 / 3.841349 | 0.244914 / 0.734383 | 2.480979 / 29.017630 | 3.396962 / 5.120874 |
| asynchronous | 0.058351 / 0.178316 | 0.104619 / 0.296810 | 0.083780 / 0.349305 | 0.015184 / 0.093982 | 0.356260 / 0.896068 | 0.532296 / 0.894544 |
| low_light | 0.087085 / 0.331188 | 0.125360 / 0.366336 | 0.150084 / 0.742915 | 0.026160 / 0.319708 | 0.473790 / 0.795679 | 0.654389 / 0.771407 |
| interrupted | 0.056151 / 0.151057 | 0.088696 / 0.238057 | 0.090975 / 0.330074 | 0.053484 / 0.124204 | 0.308486 / 0.655704 | 0.530973 / 0.587482 |
| visible_fade | 0.069727 / 0.273246 | 0.112093 / 0.332956 | 0.091992 / 0.523957 | 0.146539 / 0.297962 | 0.472726 / 0.819075 | 0.653392 / 0.831427 |
| infrared_drift | 0.084462 / 0.651692 | 0.148981 / 0.489788 | 0.111669 / 1.174775 | 0.024772 / 0.303046 | 0.528859 / 0.886252 | 0.798554 / 0.867253 |
| mixed | 0.077370 / 0.674859 | 0.119675 / 0.522538 | 0.126700 / 1.556882 | 0.014858 / 0.285910 | 0.458682 / 1.410256 | 0.615002 / 1.586106 |
| pooled | 0.080584 / 0.398536 | 0.125040 / 0.386981 | 0.131666 / 0.844187 | 0.051419 / 0.257798 | 0.563925 / 3.218399 | 0.808849 / 1.204660 |

Headroom equals 100 × (1 − error / ceiling). The worst local margin for each axis bounds all twelve regimes.

| Axis | Pooled ceiling | Pooled margin | Worst regime | Local ceiling | Local margin |
|---|---:|---:|---|---:|---:|
| pulse | 0.14 | 42.44% | specular | 0.186 | -37.35% |
| increment | 0.202 | 38.10% | specular | 0.299 | -11.76% |
| contrast | 0.295 | 55.37% | specular | 0.46 | -7.35% |
| response | 0.059 | 12.85% | specular | 0.115 | -112.97% |
| rate | 1.17 | 51.80% | specular | 2.16 | -14.86% |
| change | 1.59 | 49.13% | specular | 2.77 | -22.63% |

## Repair findings

- specular pulse error 0.2554644054 exceeds 0.186
- specular increment error 0.3341660946 exceeds 0.299
- specular contrast error 0.4938235795 exceeds 0.46
- specular response error 0.2449137757 exceeds 0.115
- specular rate error 2.4809785385 exceeds 2.16
- specular change error 3.3969619585 exceeds 2.77
- visible_fade response error 0.1465394566 exceeds 0.115
- Pooled response headroom 12.8498% is below 15%

A separate direct replay recomputed all six errors for each affected clip using an explicit contrast projection and NumPy correlation. All 36 values matched within 1e-10. The reflection moves a radius-four patch across the registered surface. Visible fade triples nominal visible noise near mid-clip. Both perturbations follow the stated model. Role A should improve coherent reflection rejection and response preservation during visible fade, then rerun the frozen suite before promotion.
