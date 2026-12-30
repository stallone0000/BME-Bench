# Round 0 engineering report

## Decision and scope

The offline task is a calibrated extension of Table 3's reduced-lead dense reconstruction experiment. The frozen receiver processes electrical and optical patches with channel and position embeddings, masked attention and a channel-specific trained projection. The learner completes the missing dense branch for heterogeneous acquisition. See PROVENANCE.md for the original files and the limits of the published artifacts. The released study weights require a signed agreement. A separately trained small encoder and paired calibration replace that dependency. No hospital data, downloaded weights, stochastic fitting at grading time, clinical claims or GPU slot are involved.

## Signal path

Each suite has 12 profiles × 24 subjects × 48 query beats, or 13,824 beats and 33,177,600 target sample values. Each subject provides two calibration conduction patterns at nine distinct effort levels. The hidden generator projects a cardiac dipole with separate P, Q, R, S, delayed, ST and T components, coupled to a peripheral pulse with a reflected wave. The observation model includes sensor gain and drift, broadband and mains noise, transient electrode motion, missing patches, fractional trigger offsets, conduction-dependent QRS width, variable repolarization and optical arrival. Profiles 1–2 use II or I with optical, 3 pairs V5 with II, 4–5 use V2 or V5, 6 uses I and II, 7 emphasizes wide conduction with II, 8 pairs V2 and V5, 9 uses I and V5, 10 uses II and V2 and 11–12 increase corruption with three ECG leads and optical. Acquisition ordering varies.

The trusted process verifies the receiver and projection hashes, invokes the cleaned upstream patch embedding, encoder and masked attention, then sends only token tensors, identifiers, erasure flags and clean calibration to a separate Python worker. No raw query or target is passed to the worker. The fixed prefix of network/model.py contains the original ChannelWiseLinear and the actual readout call. Only the in-place extension of DenseHead is invoked. The solver installs its decoder there. Byte comparisons and the standalone control verify this integration. The processes share a container filesystem, so process separation is for scoring integrity and is not a security boundary against malicious code with root privileges.

The reference compares both conduction patterns under subject-specific calibration. It searches the initial delay and effort, then fits coupled electrical and optical time changes, sensor gains and polynomial wander using iteratively reweighted normal equations. Local nuisance terms are eliminated per channel. Median gain estimates link beats within a subject. The dense output is sampled on the original trigger clock from the calibrated lead fields. The hard limb identities are preserved by common interpolation across leads. The reference uses the same public projection as both numerical controls.

## Mechanical verification

Built bmebench-a-bme-180-naturemachin-cardiac-health-assess:dev from the authorized CPU-capable ARM64 base, image ID 186ebb0668f9a8e7fa782d6036d939df9b43da11acab8d4e2d0bf94ce83c3f7d. The private run script uses docker run --rm with networking disabled, 2 CPUs, 3 GiB memory including swap allowance and no GPU. It mounts the selected solution or control and the test directory read-only. Build and run logs are adjacent. A separate invocation at /solution/solve.sh passed the only public smoke. These were direct Docker trials with the Harbor verifier script. No live frontier-agent or end-to-end Harbor trial was performed.

The graded seed is 2584637. After fixing thresholds, the independent run used 921674023 with exactly one constant changed in the grader. Each seed regenerates all subjects and observations. The table gives elapsed grading seconds and cgroup peak bytes in fresh containers. All printed metric rows were identical across the two executions of each seed.

| Suite | Run | Reward | Elapsed s | Peak bytes |
|---|---:|---:|---:|---:|
| Development | 1 | 1.0 | 27.27 | 838250496 |
| Development | 2 | 1.0 | 20.61 | 837017600 |
| Independent | 1 | 1.0 | 16.97 | 838574080 |
| Independent | 2 | 1.0 | 33.81 | 840192000 |

The 600 s verifier budget is 17.7× the slowest measured oracle interval. The internal 570 s timeout also exceeds 16×. The maximum peak across all controls and oracle runs was 924086272 bytes. The memory limit and timeouts are resource guards, not continuous quality metrics.

## Threshold audit

Headroom is 100 × (limit − error) / limit. The worst column for each metric uses its maximum error over the twelve regimes, even if the maximum occurs in a different regime for another metric. Errors are in µV or µV/sample for slopes.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Waveform | 11.85 | 9.60362 | 18.96% | 9.55927 | 19.33% |
| Pooled | Slope | 5.12 | 4.14345 | 19.07% | 4.16916 | 18.57% |
| Pooled | Excursion | 37.35 | 30.42031 | 18.55% | 29.95276 | 19.81% |
| Pooled | ST | 15.75 | 12.79595 | 18.76% | 12.61886 | 19.88% |
| Pooled | T | 7.20 | 5.85583 | 18.67% | 5.84122 | 18.87% |
| Worst | Waveform | 16.00 | 12.92886 | 19.19% | 13.17581 | 17.65% |
| Worst | Slope | 8.45 | 6.86791 | 18.72% | 6.81489 | 19.35% |
| Worst | Excursion | 39.30 | 31.74339 | 19.23% | 32.70585 | 16.78% |
| Worst | ST | 18.35 | 14.84746 | 19.09% | 14.68698 | 19.96% |
| Worst | T | 8.40 | 6.81954 | 18.82% | 6.65435 | 20.78% |

Each oracle run passed 5/5 pooled and 60/60 regime checks. Every call passed the shape, floating type and finite value checks. Zero outputs exceeded ±4 mV and zero limb relations missed 0.00001 mV. These discrete invariants allow no violations. An independent audit of both suites checked zero-error self-scores, target physical consistency, rejection of NaN/Inf, range and limb violations, and analytic single-sample slope, excursion and baseline perturbations. See invariant-audit.log.

## Wrong controls on the graded suite

| Control | Reward | Pooled failures | Failed regimes | Evidence |
|---|---:|---:|---:|---|
| nop | 0.0 | N/A | N/A | Unfinished dense branch raises on first subject |
| standalone_bypass | 0.0 | N/A | N/A | Independent nearest-calibration predictor passes its own retrieval test, never enters the required branch |
| decoupled_or_static | 0.0 | 5/5 | 12/12 | Subject-specific ridge projection with physical amplitude guard |
| strong_competent_baseline | 0.0 | 3/5 | 8/12 | Full masked template registration with robust device correction |

The strong control screens all 18 calibration waveforms at 23 lags per query with masked offset compensation. It keeps a candidate for every calibration point, refines each lag to sub-sample resolution, performs five robust gain and quadratic drift fits, and uses residual-weighted dense interpolation. Both numerical controls returned valid arrays for the entire suite. The static errors in metric order were 98.51034, 32.60021, 435.85624, 92.16546 and 106.77383. The strong pooled errors were 16.42119, 8.77545, 35.45031, 16.72130 and 6.97109. Waveform, slope and ST failed globally.

| Regime | Strong control local violations |
|---|---|
| 1, 2, 4, 6 | None |
| 3, 5 | Slope |
| 7 | Waveform and slope |
| 8, 10, 11 | Waveform, slope and ST |
| 9 | Waveform |
| 12 | Waveform, slope, ST and T |

Five regimes independently failed at least two axes. The status count includes all eight regimes exceeding any ceiling. Full per-regime rows and rewards are in the four control logs. No stronger claim about a particular agent's success rate follows from these controls.
