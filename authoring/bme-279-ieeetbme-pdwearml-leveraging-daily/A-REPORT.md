# Round 0 engineering report

## Scope and integration

The challenge extends wrist accelerometry feature extraction for brief supervised daily tasks. The output is an observable in SI units. Hidden data are mechanical simulations of overlapping motion and tremor sources, with no hospital data, labels, trained weights or network dependency. This is an engineering test of recovering a latent signal before feature-based assessment. It establishes no diagnostic validity or clinical accuracy. See PROVENANCE.md for the paper and commit.

The actual execution chain is runner.process → FeatureExtractWithProcess1 → featureExtract → ActivityCombLoader.merge_horizontal → reconstruct. The four-channel magnitude and standardized filter path retains physical scale. Disjoint activity clocks are fused by one aligned feature row per task. The three 4-column blocks determine reliability in the reference solution. Original bandpass functions, autocorrelation and spectral density code run during inference or evaluation. The reader recomputes the features separately on the clean source and candidate. It scores every full window and gives the terminal window equal weight. The release adapts the watch and research paths to one rate-aware kernel. It does not require replicating the original classifier or relying on a synthetic mapping to a clinical stage.

Both editable modules are checked against starter digests. Fixed runner and kernel digests must match. The grader passes sensor arrays to a separate Python process, with labels and scoring in the parent. Student stdout carries only fixed-size float64 samples. An extra standalone entry point never receives observations. This is an integration guard in the shared Harbor container, not an adversarial security boundary.

## Coupled inference

Reference separation estimates task vibration axes from robust overtone covariance and local frame polarization. It fits a source plane in the crowded tremor band per activity. The least constrained joint direction of their normals supplies a subject axis. Spatial rejection uses this axis to recover amplitude after nuisance projection. A joint frequency vote weighted by horizontal time features then drives a soft, noise-dependent time-frequency mask, overlap-add synthesis and vector range limiting. The amplitude gate trades quiet leakage against sensitivity at onset and the frequency mask trades shape against interference. A strong low-frequency motion axis is unreliable under tilt. Switching the control to the overtone alone still leaves estimation bias and transition errors.

There are 512 independent subject triplets per suite, 1,536 recordings and 41,472 overlapping windows, balanced by sampling rate and nominal source amplitude. The 16 regimes in generator order are ordinary sway, accelerated cadence drift, contact loading, strong mechanical line, off-axis vibration, broadband noise, frequency wander, low duty cycle, repeated shocks, directional wobble, low and high carrier, and four combined regimes with noise plus off-axis coupling, rapid cadence changes, weak vibration or large axis drift. Task-specific rotations of gravity, voluntary harmonics, mechanical overtones and damped contacts are simulated prior to quantization. The reference is available by construction from an independent latent component. The model assumes one dominant tremor direction and is deliberately more identifiable than unrestricted wrist recordings.

## Reproducibility

Harbor's installed Task parser validated the task. Direct ARM64 Docker checks used two CPUs, all four thread caps at two, no network or GPU, 3 GiB memory and swap-total limits, and automatic removal. Each run began from the starter image, with the solution or control and tests mounted read-only. The reward came from tests/test.sh. Each pair produced identical per-regime scores at logged precision. Independent scalar checks at both rates matched all 27 RMS windows, lag sums and explicit periodograms within 1e-12. Nonfinite and overrange signals were rejected. On a perfect reconstruction the quiet metric still measures the small real signal present in quiet windows. Development uses seed 871042. The validation pair fresh1 and fresh2 uses seed 345025791. The additional blind pair fresh3 and fresh4 uses seed 698710331. In each case only the root seed changes. All subjects are regenerated. Early simulations with 12 regimes were used for development. Four combined regimes were added to challenge the overtone-aware variant. An initial 16-regime calibration pass on seed 57481309 passed, but the worst waveform and amplitude margins were below 15%. The validation pair also passed but showed larger local variation for amplitude and periodicity than expected. We kept the five pooled thresholds from validation, combined regional active and quiet errors into one constraint, and allowed a slightly higher regional periodicity error in the four compound stress cases. The reconstruction algorithm remained frozen across calibration, validation and blind evaluation. The second independent seed was first used after locking the rubric.

| Run | Reward | Verifier seconds | 600 s / elapsed | Peak cgroup MiB |
|---|---:|---:|---:|---:|
| oracle1 | 1.0 | 79.698 | 7.5× | 173.8 |
| oracle2 | 1.0 | 66.157 | 9.1× | 174.2 |
| fresh1 | 1.0 | 85.935 | 7.0× | 174.2 |
| fresh2 | 1.0 | 61.110 | 9.8× | 174.1 |
| fresh3 | 1.0 | 79.520 | 7.5× | 174.1 |
| fresh4 | 1.0 | 59.883 | 10.0× | 174.1 |

Headroom is 100 × (ceiling − error) / ceiling. Local rows use the largest error in the applicable regimes. For periodicity we show separate maxima for the 12 single and four combined stress regimes. The tighter normalized margin of those two rows is the effective worst-case periodicity margin. All entries are m/s² before conversion to percentages. The hard range, shape, finiteness, integration and complete-coverage checks are binary and all passed in each reference run.

| Lock | Ceiling | Dev | Margin | Validation | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled E | 0.0494 | 0.04009292 | 18.84% | 0.04075898 | 17.49% | 0.03970334 | 19.63% |
| Pooled Q | 0.0157 | 0.01277609 | 18.62% | 0.01197069 | 23.75% | 0.01186781 | 24.41% |
| Pooled A | 0.0317 | 0.02589815 | 18.30% | 0.02679302 | 15.48% | 0.02526968 | 20.28% |
| Pooled C | 0.0250 | 0.02037699 | 18.49% | 0.02079819 | 16.81% | 0.01983197 | 20.67% |
| Pooled P | 0.0363 | 0.02952684 | 18.66% | 0.02996171 | 17.46% | 0.02892058 | 20.33% |
| Worst E | 0.0725 | 0.05569953 | 23.17% | 0.06136235 | 15.36% | 0.05992326 | 17.35% |
| Worst A + 0.3 Q | 0.0500 | 0.04088620 | 18.23% | 0.04210267 | 15.79% | 0.04026909 | 19.46% |
| Worst C single | 0.0344 | 0.02842232 | 17.38% | 0.02531376 | 26.41% | 0.02359613 | 31.41% |
| Worst C combined | 0.0365 | 0.02722337 | 25.42% | 0.03075351 | 15.74% | 0.02924572 | 19.87% |
| Worst P | 0.0500 | 0.04107529 | 17.85% | 0.04234822 | 15.30% | 0.04074372 | 18.51% |

The blind trial has four pooled errors inside the 15–24% target. The quiet row is 0.41 percentage points above that band. The single-stressor periodicity row is nonbinding on blind and validation subjects. The combined-stressor row binds the worst periodicity error on both. The smallest periodicity margin across the two groups is 17.38% for development, 15.74% for validation and 19.87% for the final blind set. No pooled error or effective worst-case metric has more than 28% slack. The individual margins are included to distinguish the separate regimes from the binding checks.

## Negative controls

The static control filters each activity independently. The strong control uses robust motion and fast-band covariance estimates, weighted local principal directions, joint spatial inference, a subject spectral prior, dynamic programming with quadratic frequency continuity cost, adaptive gain, inverse synthesis and range limiting. The extra control uses the same tracker with the vibration overtone as the directional reference. Both use the full three-activity interface. Failure counts in the last column require two distinct dimensions in the same regime. The joint amplitude and leakage limit counts once.

| Control | Reward | Pooled E / Q / A / C / P | Any local failure | Multiple dimensions |
|---|---:|---|---:|---:|
| nop | 0.0 | Integration rejected | — | — |
| standalone_bypass | 0.0 | Integration rejected | — | — |
| decoupled_or_static | 0.0 | 0.286142 / 0.328809 / 0.143970 / 0.150192 / 0.247921 | 16 | 16 |
| strong_competent_baseline | 0.0 | 0.130869 / 0.090591 / 0.080258 / 0.075410 / 0.098427 | 16 | 16 |
| overtone_tracker | 0.0 | 0.047997 / 0.018789 / 0.036799 / 0.028593 / 0.037877 | 4 | 4 |

* strong_competent_baseline exceeds multiple local bounds in zero-based regimes 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15.
* overtone_tracker exceeds multiple local bounds in zero-based regimes 4, 5, 12, 15.

Raw evidence is in release/*.log. The private run script sets the resource flags. Build the exact task dev tag from environment/, then use reproduce from the benchmark root with the run names in the tables. For fresh1 and fresh2 set SUITE to the absolute validation directory. For fresh3 and fresh4 use the external directory. The audit script produces PUBLIC-HANDOFF.md. No external agent trial was run. Control failures establish mechanical discrimination only.
