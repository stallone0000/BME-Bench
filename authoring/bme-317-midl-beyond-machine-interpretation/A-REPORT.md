# Round 0 engineering report

## Fit and integration

The selected branch uses the paper’s paired diagnosis correction mechanism. One trial generates 1,728 independent ten-second ECGs across twelve sites with 648 support and 1,080 query reports. A variable frontal vector drives six limb potentials satisfying the limb identities. The chest progression, late forces, atrial waves, repolarization, beat amplitude, width and vector rotation vary. Contamination is applied after synthesis. Machine annotations use biased angular and duration measurements and morphology errors. Expert references are simulated nominal phenotypes. The time marks are given. There are no patient records or clinical validation claims.

The original lines 55–93 in NegCLIP/ecg_data_detail.py and 47–67 in NegCLIP/ecg_loss_detail.py were compared verbatim with the corresponding task modules. The worker executes the original filter and normalization chain on every input. Each restored beat contributes to both physical checks and the site encoder. The scorer loads the hash-checked original loss body separately, groups canonical statements by field and optimizes a small regularized projection on the support set for each site and field. Both directional terms and the machine-only penalty enter the gradient. The two fields use disjoint three-statement vocabularies. This replaces large-scale neural training with a deterministic CPU readout. See PROVENANCE.md for the exact scope.

The oracle estimates baseline anchors around variable rhythm, restores physical units, suppresses spatial noise in a robust template, fits beat-specific dilation, rotation, amplitude and timing by iteratively reweighted regression, and enforces limb geometry. Its descriptors preserve frontal direction and terminal precordial polarity. Excess smoothing damages QRS slopes, while weak filtering contaminates low-amplitude waves. Collapsing to a common beat discards the changes the score measures. Directional information is needed to protect report credit.

## Measurement

Harbor 0.28.0 loaded the task configuration. The tagged ARM64 image was built locally, with two CPUs, no network, no GPU and a 3 GiB cgroup limit on each manual run. The script run records shell time for test.sh and cgroup memory. The single smoke batch returned shapes (2,9,12,156), (2,4), (2,40) under the oracle. All evidence files are under evidence/. The fresh suite changed only the seed from 8062571 to 395671123 after thresholds were fixed. All signal and label draws were regenerated. No thresholds were retuned.

| Run | Reward | Full verifier s | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|
| dev-1 | 1.0 | 24.002 | 939.73 | 25.0× |
| dev-2 | 1.0 | 30.492 | 941.31 | 19.7× |
| 395671123-1 | 1.0 | 25.225 | 941.24 | 23.8× |
| 395671123-2 | 1.0 | 22.626 | 940.75 | 26.5× |

Each repeated run reproduced every printed site value and pooled value exactly. The first three axes are ceilings, the final two floors. Margins use the signed distance into the passing region divided by the threshold. Site margins use the limiting site independently per axis.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | QRS | 0.079 | 0.0640590 | 18.91% | 0.0640558 | 18.92% |
| Pooled | Surrounding waves | 0.133 | 0.1077744 | 18.97% | 0.1079419 | 18.84% |
| Pooled | Slope | 0.104 | 0.0837535 | 19.47% | 0.0835738 | 19.64% |
| Pooled | Correction | 0.780 | 0.9282769 | 19.01% | 0.9309957 | 19.36% |
| Pooled | Confirmation | 0.805 | 0.9602811 | 19.29% | 0.9612353 | 19.41% |
| Worst site | QRS | 0.095 | 0.0742062 | 21.89% | 0.0724731 | 23.71% |
| Worst site | Surrounding waves | 0.152 | 0.1207925 | 20.53% | 0.1215898 | 20.01% |
| Worst site | Slope | 0.120 | 0.0936030 | 22.00% | 0.0950944 | 20.75% |
| Worst site | Correction | 0.735 | 0.8924849 | 21.43% | 0.8896163 | 21.04% |
| Worst site | Confirmation | 0.790 | 0.9453577 | 19.67% | 0.9448029 | 19.60% |

| Discrete gate | Required | Dev each | Fresh each |
|---|---|---|---|
| Source integrity | 4/4 | pass | pass |
| Both hooks, valid shapes, finite bounds and all four limb equalities | zero violations | 0 | 0 |
| Site locks | 60/60 | 60 | 60 |
| Pooled locks | 5/5 | 5 | 5 |

## Negative controls

The untouched and standalone controls leave required hooks unimplemented. Static filtering uses band limitation and a limb projection. The competent baseline adds robust diastolic detrending, detection of lost samples, iterative robust centering, eigenvalue shrinkage of beat residuals and region-specific smoothing. Both have the oracle descriptors. The extra spectral ablation keeps the oracle restoration and uses standardized magnitude, range and band energy features. This isolates the effect of losing signed morphology.

| Control | Reward | QRS | Surround | Slope | Correct | Confirm | Sites failing any | Sites failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | hook failed | — | — | — | — | — | — |
| standalone_bypass | 0.0 | hook failed | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 0.2455237 F | 0.6728433 F | 0.2019612 F | 0.9215457 P | 0.9559984 P | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.1010564 F | 0.1776527 F | 0.1647786 F | 0.9263324 P | 0.9596444 P | 12 | 11 |
| spectral_ablation | 0.0 | 0.0640590 P | 0.1077744 P | 0.0837535 P | 0.7421863 F | 0.7713715 F | 11 | 2 |

P and F denote pooled pass and fail. The strong baseline missed the following site limits.

| Index | Site emphasis | Failed axes |
|---:|---|---|
| 0 | Respiratory drift | QRS, Surrounding waves, Slope |
| 1 | Muscle bursts | QRS, Surrounding waves, Slope |
| 2 | Contact interruption | Surrounding waves, Slope |
| 3 | Displacement transients | Surrounding waves, Slope |
| 4 | Beat modulation | Slope |
| 5 | Line pickup | QRS, Surrounding waves, Slope |
| 6 | Gain dispersion | QRS, Surrounding waves, Slope |
| 7 | Wander and muscle | QRS, Surrounding waves, Slope |
| 8 | Intermittent loss and modulation | QRS, Surrounding waves, Slope |
| 9 | Interference and motion | QRS, Surrounding waves, Slope |
| 10 | Muscle and gain | QRS, Surrounding waves, Slope |
| 11 | Mixed stress | QRS, Surrounding waves, Slope |

The contract fixes sample origin, window endpoints, filter implementation, support split, label conventions, aggregation weights and inclusive comparisons. Scores use probabilities without ranking ties. No interpolation, latency convention or causal lookahead is implicit. The experiments measure these controls and the two generated suites only. No frontier agent trial was conducted.
