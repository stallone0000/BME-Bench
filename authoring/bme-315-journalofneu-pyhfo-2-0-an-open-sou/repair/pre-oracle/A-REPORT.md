# Round 0 engineering and discrimination record

## Scope and integration

A synthetic intracranial depth-contact review task. The underlying article and pinned tree are mapped in PROVENANCE.md. Academic local use only, subject to the source license. No publication, remote push, clinical inference or distribution performed. This is a first authoring pass. There was no B or C report.

The verified fixed code constructs the original Chebyshev II SOS filter and applies it in both directions with the reversal adapted to the last axis for batches. Every record passes through the retained native HFOThresholdDetector.detect_channel with robust moving energy, gap merging, duration filtering and peak rejection. This determines membership and time origin. The detector and feature modules are both extended in place. Hash checks pin acquisition and require both extensions. The parent loads only fixed source prefixes. The separate pipeline process gets raw and band arrays and writes a numeric result. The optional upstream spectrum helper is available for experimentation. Neither interface checking nor spectrum calculation alone earns credit. These checks establish integration for this benchmark and do not sandbox an adversarial root user.

Each suite has 12 × 1920 attempted 384 ms records at 2 kHz. The retained 256 ms clips carry coherent field pickup, line harmonics, nonstationary colored and muscle noise, spatially varying focal generators, sharp transients and competing resonance. The source waveform must be separated from spike content before estimating spike probability. Conditional errors include every true packet even after a negative call. No input discloses the center, field gains, envelope width or chirp. Separate error ceilings prevent a pooled gain from covering a failed regime. Hard output constraints apply even on rejected clips.

The CPU reference estimates background line interference on flanks, searches a chirped analytic bank, then iterates a joint complex-gain, envelope and phase fit. It compares projected contact fields with focal and damped models, checks spatial phase consistency, removes the packet and evaluates whitened sharp-wave templates. Early pilots showed sensitivity to high-amplitude transients. The final contract groups that regime with the other high-interference records, uses a common worst-case miss score and balanced call-error ceiling, and keeps independent positive and negative probability locks. Pilot seeds including 7491863, 26158019 and 9104281 were excluded from the final unseen check.

## Docker evidence

Native ARM64 CPU using the specified development tag, two cores and two threads per listed library, network disabled, 3 GiB container limit. No GPU request or weights. Rebuild from environment then use the private run script with a log basename and control name or oracle plus optional seed. The independent verifier differs only by the seed literal. Harbor 0.28.0 parsed the final task configuration. Verification used direct Docker invocations. The timing column covers the suite, generation, file transfers, inference subprocesses and scoring. Peak is the container cgroup memory. Both repetitions give identical full-precision pooled and per-regime metrics within each suite.

| Log | Seed | Retained | Seconds | 600 s factor | Peak MiB | Reward |
|---|---:|---:|---:|---:|---:|---:|
| check1 | 317405 | 22456 | 43.057 | 13.9× | 769.6 | 1.0 |
| check2 | 317405 | 22456 | 49.762 | 12.1× | 783.1 | 1.0 |
| verify1 | 3908257 | 22388 | 42.183 | 14.2× | 789.8 | 1.0 |
| verify2 | 3908257 | 22388 | 48.364 | 12.4× | 754.7 | 1.0 |

## Limits and margins

Headroom is 100 × (ceiling − observed) / ceiling. Local rows use the worst observed regime subject to each distinct ceiling. The miss and balanced decision limits are common to all 12 regimes. The five pooled metrics are row-weighted separately on their specified populations. Structural validity, source amplitude, finite values, support, integration and time limits all passed on every run.

| Gate | Axis | Ceiling | Dev | Margin | Calibration replay | Margin |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Miss | 0.282 | 0.227597 | 19.29% | 0.228011 | 19.15% |
| Pooled | Artifact | 0.199 | 0.160819 | 19.19% | 0.157849 | 20.68% |
| Pooled | Spike | 0.355 | 0.292160 | 17.70% | 0.287947 | 18.89% |
| Pooled | Boundary | 0.154 | 0.126239 | 18.03% | 0.125790 | 18.32% |
| Pooled | Source | 0.288 | 0.236457 | 17.90% | 0.236199 | 17.99% |
| Standard max | Artifact | 0.185 | 0.143332 | 22.52% | 0.149187 | 19.36% |
| Standard max | Spike | 0.347 | 0.283146 | 18.40% | 0.276091 | 20.43% |
| Standard max | Boundary | 0.164 | 0.134418 | 18.04% | 0.138373 | 15.63% |
| Standard max | Source | 0.314 | 0.258668 | 17.62% | 0.258089 | 17.81% |
| All max | Miss | 0.425 | 0.345704 | 18.66% | 0.339212 | 20.19% |
| Stress max | Artifact | 0.281 | 0.228293 | 18.76% | 0.215150 | 23.43% |
| Stress max | Spike | 0.519 | 0.423116 | 18.47% | 0.415414 | 19.96% |
| Stress max | Boundary | 0.199 | 0.168631 | 15.26% | 0.167292 | 15.93% |
| Stress max | Source | 0.362 | 0.296077 | 18.21% | 0.301027 | 16.84% |
| All max | Balanced | 0.122 | 0.100716 | 17.45% | 0.094272 | 22.73% |

## Controls

Order of pooled errors is miss / artifact / spike / boundary / source. The standalone script installs a separate analytic estimator without editing either required module. The static detector uses single-contact peak statistics, raw swing, fixed support and a tapered trace. The strong control uses spatial cancellation, two window scales, seven chirp slopes, sub-bin interpolation, adaptive coherent envelope moments, complex spatial regression, asymmetry, residual multiscale spike detection and probabilistic decisions.

| Control | Reward | Pooled values or reason | Regimes failing any local gate | Regimes failing at least two |
|---|---:|---|---:|---:|
| nop | 0.0 | Unchanged detector detected before scoring | — | — |
| standalone_bypass | 0.0 | Unchanged detector detected before scoring | — | — |
| decoupled_or_static | 0.0 | 0.21843 / 0.87861 / 0.42230 / 0.28764 / 0.63149 | 12 | 12 |
| strong_competent_baseline | 0.0 | 0.29959 / 0.31186 / 0.39337 / 0.16145 / 0.28924 | 12 | 8 |

All four controls passed the interface smoke. The status count uses regimes with at least two failed local axes. The following table reports the strong control against the same local gates as the reference. Full precision values for every run are in the corresponding logs.

| Index | Primary stress | Strong control failed local axes |
|---|---|---|
| 0 | Mixed pickup | Artifact, Spike |
| 1 | Weak focal generator | Artifact, Spike, Boundary |
| 2 | Line harmonics | Artifact, Spike, Balanced |
| 3 | Common transient | Artifact |
| 4 | Sharp deflection | Artifact |
| 5 | Rapid sweep | Artifact, Spike |
| 6 | Wide focal field | Artifact |
| 7 | Muscle | Artifact, Balanced |
| 8 | Drifting colored background | Artifact, Spike, Balanced |
| 9 | Weak reversal and interference | Artifact, Boundary, Balanced |
| 10 | Mixed sweep and line | Artifact |
| 11 | Combined high load | Artifact, Balanced |

These are mechanical controls. No frontier agent was run. No claims about clinical performance follow from these synthetic tests.

## Additional check before final tightening

The unchanged estimator also passed twice on a separate suite with seed 9104281 (holdout1 and holdout2). The stress interval ceiling was tightened from 0.205 to 0.199 after that check. The first evaluation on seed 3908257 used this ceiling. Its stress artifact and common balanced rate margins exceeded 24%, so their ceilings were then tightened from 0.288 and 0.129 to 0.281 and 0.122, respectively. The estimator and all five pooled ceilings were frozen throughout these checks. The table reports both complete replays with the stricter grader. Applying the final ceilings to these saved full-precision results gives the following margins. Seed 3908257 was unseen by the estimator and used for local ceiling calibration only.

- Pooled in table order, 18.78%, 20.61%, 19.16%, 19.82%, 18.91%
- Standard excluding common miss limit in table order, 21.88%, 18.50%, 20.33%, 19.50%
- Stress including worst miss in table order, 19.16%, 21.64%, 22.19%, 23.91%, 21.13%
- Worst balanced rate in table order, 19.08%

## Final independent challenge after all thresholds were locked

Two additional fresh Docker runs with seed 61247313 used the exact final ceilings. No oracle or threshold adjustment followed this challenge. The held-out verifier is byte-identical except for the seed. The earlier development and local calibration tables above are kept separately.

- reserved1.log ran in 40.619 s (14.8× timeout headroom), peaked at 766.7 MiB and earned 1.0.
- reserved2.log ran in 46.004 s (13.0× timeout headroom), peaked at 777.5 MiB and earned 1.0.

| Scope | Axis | Limit | Observed | Margin |
|---|---|---:|---:|---:|
| Pooled | Miss | 0.282 | 0.221564 | 21.43% |
| Pooled | Artifact | 0.199 | 0.158969 | 20.12% |
| Pooled | Spike | 0.355 | 0.285929 | 19.46% |
| Pooled | Boundary | 0.154 | 0.120461 | 21.78% |
| Pooled | Source | 0.288 | 0.230769 | 19.87% |
| Standard max | Artifact | 0.185 | 0.144811 | 21.72% |
| Standard max | Spike | 0.347 | 0.274034 | 21.03% |
| Standard max | Boundary | 0.164 | 0.133224 | 18.77% |
| Standard max | Source | 0.314 | 0.257120 | 18.11% |
| All max | Miss | 0.425 | 0.350069 | 17.63% |
| Stress max | Artifact | 0.281 | 0.224339 | 20.16% |
| Stress max | Spike | 0.519 | 0.410294 | 20.95% |
| Stress max | Boundary | 0.199 | 0.156614 | 21.30% |
| Stress max | Source | 0.362 | 0.292074 | 19.32% |
| All max | Balanced | 0.122 | 0.095385 | 21.82% |
