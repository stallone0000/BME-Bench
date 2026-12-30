# Role A validation record

**Ready for independent review.** This task couples reconstruction of intermittent multimodal telemetry with conditional generation of the target waveform. The solver must return a probabilistic signal estimate and a reproducible bank of target paths. Reward is binary. The result below establishes control separation on a reproducible test suite. It makes no claim about an unrun agent trial.

## System and source integration

The frozen inference core uses the upstream four-slot encoders, time and noise embeddings, masked transformer, residual gates, skip sum and borrowed decoder. See PROVENANCE.md for the source crosswalk and compact training adaptation. The original external patient checkpoint is unnecessary. The 409,868-byte parameter stream was fitted once on simulated pulse and ECG epochs using the authoring GPU. Verification and solving run entirely on CPU. The deployment image contains no fit procedure, patient records, external downloads or source archive.

Each route has 1,024 independent episodes of 16 beats. Each beat is one 64 Hz, 64-sample synchronized acquisition. Each suite therefore contains 196,608 beats. The phantom varies QRS morphology, arterial and optical transit, amplitude and reflected-wave timing. For restoration the original signal in a 26-sample interval is withheld. For translation the complete target lead is withheld. Per-device noise spectra, contact attenuation, shifts, pressure/optical gain, burst severity, sensor subsets and two-beat memory differ across the 12 deployments. The scoring axes cover lead intensity, slope, probe-aligned generation, actual held-out target and distributional error. The first two penalize temporal averaging that erases large slopes. The paired and energy measures penalize committing to an unsupported hypothesis. The physical target tests the resulting synthesis against the uncorrupted waveform.

The reference evaluates the colored Gaussian mixture on contact/morphology transitions, including the previous buffer under the receiving exposure. It marginalizes persistent presets, dwell age and contact modes with a scaled two-sided probability computation. Shared factors and block structure keep batches small. The modified Engine handles all modality sets and the conditional reverse path with six native level changes. The final distribution of generated waveforms is the submitted mass over the submitted candidate bank. A separate verifier replays the frozen network, with its own mask, weight loader and algebraically independent reverse-step expression. Grading uses those validated paths and the hidden clean signals. The operator therefore contributes to numerical correctness, the pressure envelope and three continuous scores. No matching of code text, arbitrary class markers or training loops is used.

## Reproduction

The final image was built with `bash check.sh build`, strictly tagged `bmebench-a-bme-173-naturemachin-versatile-cardiovascu:dev`. The linux/arm64 base ID was `sha256:8fa0b02daefc76e297edcd866801b02dc23d1f52b1651b5d57f515abac3df1b4`. Run `bash verify.sh`, `bash controls.sh`, and `bash crosscheck.sh` in the private directory. Each run uses a fresh auto-removed Docker container with networking off, 2 CPUs and 3 GiB with no extra swap. Tests and answer directories are mounted read only for this harness. The Harbor in-container entry is tests/test.sh. Direct Docker validation used the same scripts and reward file. No Harbor agent trial was run.

The 512-episode pilot revealed 13.87% worst-case slack on an independent route. Final calibration doubled the episode count. The final thresholds were rounded to five decimals from 1.238 times the full dev errors (double.log), frozen before the separate holdout. Dev seed 356291 and fresh seed 80471441 share calibrated instruments, atlas and probe bank. They independently draw presets, morphology and contact histories, burst indicators and continuous sensor noise. The only change under fresh/ is the generation seed in verify.py. This is an independent episode test on the specified deployments, not a test of new instrument families.

## Oracle results

Times come from the verifier's monotonic clock including simulation, submission subprocess, replay and scoring. Peak is the whole container cgroup memory. Metrics matched to all nine reported decimals within each repeated pair.

| Run | Reward | Inference s | Verify s | Peak MiB | 600 s / verify |
| --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 31.18 | 40.87 | 927.7 | 14.68× |
| dev2 | 1.0 | 25.69 | 33.51 | 927.3 | 17.91× |
| fresh1 | 1.0 | 25.05 | 32.08 | 934.5 | 18.70× |
| fresh2 | 1.0 | 30.26 | 38.07 | 932.5 | 15.76× |

Headroom is 100 × (limit − observed) / limit. Pooled metrics are equal-weight means of the twelve route scores.

| Axis | Limit | Dev | Dev % | Fresh | Fresh % |
| --- | --- | --- | --- | --- | --- |
| Lead | 0.13742 | 0.111004841 | 19.22 | 0.110884075 | 19.31 |
| Slope | 0.07953 | 0.064242554 | 19.22 | 0.064063802 | 19.45 |
| Paired | 0.14544 | 0.117480563 | 19.22 | 0.117133271 | 19.46 |
| Target | 0.23198 | 0.187381732 | 19.23 | 0.186379094 | 19.66 |
| Energy | 0.06323 | 0.051073652 | 19.23 | 0.050818521 | 19.63 |

Each entry below gives dev / holdout headroom in percent. All 60 deployment limits must hold simultaneously in addition to the five pooled limits.

| Route | Lead | Slope | Paired | Target | Energy |
| --- | --- | --- | --- | --- | --- |
| P→E | 19.22 / 20.54 | 19.22 / 20.78 | 19.23 / 20.00 | 19.22 / 19.20 | 19.22 / 20.66 |
| E→P | 19.23 / 19.14 | 19.22 / 19.34 | 19.23 / 18.95 | 19.22 / 20.06 | 19.23 / 18.71 |
| PE→B | 19.22 / 20.90 | 19.22 / 20.85 | 19.22 / 21.19 | 19.22 / 20.93 | 19.23 / 23.37 |
| B→E | 19.22 / 18.89 | 19.22 / 17.95 | 19.23 / 18.58 | 19.22 / 19.44 | 19.23 / 17.63 |
| BE→P | 19.23 / 17.39 | 19.23 / 17.83 | 19.22 / 17.67 | 19.22 / 18.80 | 19.22 / 16.35 |
| E→B | 19.22 / 20.40 | 19.23 / 20.37 | 19.22 / 21.07 | 19.22 / 20.05 | 19.23 / 21.84 |
| PE→E | 19.23 / 19.81 | 19.21 / 19.84 | 19.22 / 18.82 | 19.22 / 19.32 | 19.23 / 18.89 |
| B→B | 19.22 / 20.76 | 19.23 / 19.94 | 19.22 / 20.66 | 19.22 / 19.49 | 19.22 / 20.31 |
| PBE→P | 19.22 / 17.72 | 19.23 / 18.39 | 19.23 / 18.11 | 19.22 / 19.02 | 19.23 / 17.56 |
| PBE→B | 19.22 / 19.70 | 19.23 / 19.75 | 19.22 / 19.63 | 19.22 / 19.61 | 19.22 / 18.91 |
| P→P | 19.23 / 18.57 | 19.22 / 18.96 | 19.23 / 18.73 | 19.23 / 19.59 | 19.23 / 19.29 |
| PBE→E | 19.23 / 17.12 | 19.22 / 16.89 | 19.22 / 16.82 | 19.22 / 19.85 | 19.23 / 16.09 |

Discrete checks require zero violations. Percentage headroom does not apply to these checks.

| Invariant | Dev 1 and 2 | Fresh 1 and 2 |
| --- | --- | --- |
| Immutable network and weights | pass | pass |
| Shape, floating type and finite values | pass | pass |
| Simplex range and row-sum tolerance | pass | pass |
| Initial probes and all six updates within 3e-5 | pass | pass |
| Observed sample lock by construction | pass | pass |
| All decoded pressure samples in [25,230] mmHg | pass | pass |

## Mechanical controls

The four private controls are in a-controls/. Nop leaves the installed Engine untouched. The separate CLI uses a complete implementation outside the installed engine and passes an independent schema check. Both fail at the unimplemented imported entry point. The static decoder integrates sensors, recorder preset and noise classes for each beat in isolation. The strong decoder solves the full joint maximum-probability path problem by dynamic programming with exact exposure, previous-window memory, switch hazards, gain, delay, burst mixture and persistent calibration. It uses the same correct frozen network and path implementation as the oracle. Its predictions represent one most probable complete history. This is a legitimate sequence estimator, but uncertain alternatives matter under these losses.

The independent small-instance check (crosscheck.py, crosscheck.log) exhaustively sums and maximizes complete histories for single-lead and three-lead windows. Maximum absolute probability errors were 1.56e−15 and 1.14e−14 or less, respectively. Both optimal paths agreed. The solved public smoke also passed.

| Control | Reward | Failed pooled axes | Routes failing any | Routes failing ≥2 |
| --- | --- | --- | --- | --- |
| nop | 0.0 | entry failure | not scored | not scored |
| standalone_bypass | 0.0 | entry failure | not scored | not scored |
| decoupled_or_static | 0.0 | Lead, Slope, Paired, Energy | 12 | 12 |
| strong_competent_baseline | 0.0 | Lead, Slope, Paired, Energy | 12 | 11 |

| Pooled control | Lead | Slope | Paired | Target | Energy |
| --- | --- | --- | --- | --- | --- |
| decoupled_or_static | 0.165429663 | 0.094182580 | 0.168305238 | 0.224086064 | 0.095457327 |
| strong_competent_baseline | 0.140078902 | 0.081306141 | 0.149102111 | 0.208115455 | 0.083578537 |

| Route | Static misses | Joint path misses |
| --- | --- | --- |
| P→E | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| E→P | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| PE→B | Lead, Slope, Paired, Target, Energy | Slope, Paired, Energy |
| B→E | Lead, Slope, Paired, Target, Energy | Lead, Slope, Paired, Energy |
| BE→P | Lead, Slope, Paired, Target, Energy | Lead, Slope, Energy |
| E→B | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| PE→E | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| B→B | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| PBE→P | Lead, Slope, Paired, Target, Energy | Lead, Slope, Energy |
| PBE→B | Lead, Slope, Paired, Target, Energy | Lead, Slope, Paired, Energy |
| P→P | Lead, Slope, Paired, Energy | Lead, Slope, Paired, Energy |
| PBE→E | Lead, Slope, Paired, Energy | Energy |

The strong baseline failed at least two metrics on 11 routes and at least one on all twelve. The status field counts routes with two or more misses. See the per-run logs for all raw values. Only synthetic signals were assessed.
