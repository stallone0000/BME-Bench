# Role A validation

## Engineering scope

The task covers a 28-channel EEG replacement cap driving an existing neural acoustic decoder. Four latent band responses are dispersed by signed impulse responses and delayed by the same changing cap state that modifies spatial mixing. Spatial interference, missing observations and episodic contact errors confound both. At 32 Hz the suite contains 12 independent 96-second records and 4,718,592 synthesized 4096 Hz audio samples. The controlled voiced excitation tests spectral and temporal reconstruction without a natural-language or intelligibility claim.

The two missing methods sit in the actual model and sampler. The worker must provide bounded float64 sensor responses, drift and virtual EEG. A separate verifier reconstructs the frozen model from hashed source prefixes, driver and numeric checkpoint. The score uses its generated gains and waveform, never a solver-provided audio file. The unchanged MIT notice identifies the organization only. See PROVENANCE.md for the exact source correspondence.

The private 256-frame probe logged 25 model evaluations per generation, spanning 12 corrected intervals and a final prediction. With the correct virtual EEG, gain RMS error was 0.005565. Reversing channel order gave 0.205048. Reversing initial noise changed the output by 0.000590 RMS. Using only one interval changed it by 0.003683 RMS. The 110,628-parameter model is fitted once on synthetic calibration pairs. Verification is deterministic CPU inference. See probe.log and train.log.

## Reference and controls

The reference uses robust weighted regression over a changing lead field, profiles nuisance and source directions out of drift estimation and feeds the estimated drift into a time-varying response inverse. A projected accelerated estimate initializes simultaneous multiband pulse refinement. A banded normal system captures overlapping responses, with soft template constraints and local fallback where the shape prior breaks down.

The strong baseline shares the entire robust spatial solver with the reference. It uses 55 accelerated projected iterations with a matched adjoint, curvature, amplitude and sparsity penalties, followed by posterior shrinkage toward calibrated vowel rays. The static control estimates nominal sources with masked noise weighting and performs a regularized temporal inverse at zero drift. The bypass installs the full reference as an unrelated module. It and the no-op both leave the required entry points missing.

## Mechanical results

Harbor 0.28.0 parsed task.toml. Native ARM64 Docker, no network, 2 CPU quota, four thread environment limits of 2, memory and memory-plus-swap both 3 GiB, no GPU. No runtime training. The seed GPU preference was waived under the CPU exception. The exact image and invocations are in build.log, run.sh and replicate.sh. The fresh stress suite uses three independent subjects per regime. The 12-record replicates change only the development generator seed 8193 to 2183825924, 2064982828 and 313197049 respectively. Each replicate must also pass both locks independently. All stress seeds were drawn after the last threshold change. The two runs per suite have identical per-case score vectors. Peak is the container cgroup high-water mark. Time includes record generation, worker import, inference and scoring.

| Run | Reward | Seconds | Peak MiB | Failed mean axes | Records failing any ceiling | Records failing at least two |
|---|---:|---:|---:|---:|---:|---:|
| dev1 | 1.0 | 34.81 | 507.19 | 0 | 0 | 0 |
| dev2 | 1.0 | 33.48 | 504.69 | 0 | 0 | 0 |
| fresh1 | 1.0 | 31.41 | 504.75 | 0 | 0 | 0 |
| fresh2 | 1.0 | 44.58 | 505.03 | 0 | 0 | 0 |
| holdout1 | 1.0 | 37.47 | 507.06 | 0 | 0 | 0 |
| holdout2 | 1.0 | 42.03 | 505.99 | 0 | 0 | 0 |
| fresh3 | 1.0 | 42.90 | 505.41 | 0 | 0 | 0 |
| fresh4 | 1.0 | 39.86 | 504.71 | 0 | 0 | 0 |
| nop | 0.0 | — | 426.74 | entry point | — | — |
| standalone_bypass | 0.0 | — | 426.62 | entry point | — | — |
| decoupled_or_static | 0.0 | 34.32 | 480.14 | 5 | 12 | 12 |
| strong_competent_baseline | 0.0 | 36.60 | 477.11 | 4 | 9 | 4 |

The 600 s verifier budget provides 13.46× the longest measured reference verification. All eight reference runs passed all 12 shape, finiteness, range and frozen-asset checks. Discrete gates have no fractional slack.

## Continuous errors

Headroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum across records separately for each axis. The fresh column uses the mean and maximum over all 36 stress records. The three replicates are broken out below. All comparisons use full precision.

| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin | Static | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| pool | spectral convergence | 0.09 | 0.0733875 | 18.46% | 0.0735383 | 18.29% | 0.5271410 | 0.1108357 |
| pool | log distance (dB) | 0.668 | 0.5498735 | 17.68% | 0.5442092 | 18.53% | 2.4274196 | 0.7087862 |
| pool | modulation | 0.155 | 0.1253897 | 19.10% | 0.1264338 | 18.43% | 0.9644296 | 0.2522897 |
| pool | upper bands | 0.098 | 0.0786348 | 19.76% | 0.0797188 | 18.65% | 0.5846017 | 0.1279904 |
| pool | drift (frames) | 0.08 | 0.0651134 | 18.61% | 0.0664289 | 16.96% | 0.5970464 | 0.0651134 |
| worst | spectral convergence | 0.122 | 0.0993598 | 18.56% | 0.0987269 | 19.08% | 0.6802232 | 0.1309075 |
| worst | log distance (dB) | 0.75 | 0.6146916 | 18.04% | 0.6213672 | 17.15% | 2.9815757 | 0.7964523 |
| worst | modulation | 0.229 | 0.1793402 | 21.69% | 0.1819472 | 20.55% | 1.2320189 | 0.3029224 |
| worst | upper bands | 0.137 | 0.1157358 | 15.52% | 0.1080658 | 21.12% | 0.7922791 | 0.1467997 |
| worst | drift (frames) | 0.13 | 0.1018601 | 21.65% | 0.1042602 | 19.80% | 0.6230127 | 0.1018601 |

### Independent stress replicates

| Lock | Axis | First | Margin | Second | Margin | Third | Margin |
|---|---|---:|---:|---:|---:|---:|---:|
| pool | spectral convergence | 0.0740969 | 17.67% | 0.0728868 | 19.01% | 0.0736311 | 18.19% |
| pool | log distance (dB) | 0.5474750 | 18.04% | 0.5380369 | 19.46% | 0.5471157 | 18.10% |
| pool | modulation | 0.1280146 | 17.41% | 0.1256262 | 18.95% | 0.1256606 | 18.93% |
| pool | upper bands | 0.0820567 | 16.27% | 0.0779084 | 20.50% | 0.0791912 | 19.19% |
| pool | drift (frames) | 0.0666636 | 16.67% | 0.0662326 | 17.21% | 0.0663904 | 17.01% |
| worst | spectral convergence | 0.0873172 | 28.43% | 0.0987269 | 19.08% | 0.0938369 | 23.08% |
| worst | log distance (dB) | 0.6026208 | 19.65% | 0.6037687 | 19.50% | 0.6213672 | 17.15% |
| worst | modulation | 0.1697433 | 25.88% | 0.1819472 | 20.55% | 0.1740077 | 24.01% |
| worst | upper bands | 0.1019114 | 25.61% | 0.0975811 | 28.77% | 0.1080658 | 21.12% |
| worst | drift (frames) | 0.1002161 | 22.91% | 0.0927663 | 28.64% | 0.1042602 | 19.80% |

### Calibration history

The reference and frozen weights did not change during threshold calibration. Initial independent draws revealed that a modulation ceiling of 0.215 left 11.9% in one trial. A later 0.228 gave 25.0% on an easier draw. A 0.224 trial with a different draw also exposed drift variation. The final limits account for the spread of subject difficulty, including the harder drift and overlapping speech records. Preliminary results are kept in preflight, second and third. They are excluded from the blind stress column. The public specification and verifier were synchronized before drawing any of the final seeds. After the first two replicates gave relatively low worst upper-band errors, a third independent replicate was added to test the variability without further changes to the task. All three are included, including individual easier maxima. No replicate may use another to offset a failing recording.

The contract audit checked frame zero, positive drift delay, endpoints, interpolation, mask semantics, eight-frame grouping, phase, exact Hann and FFT bins, difference boundaries, normalization, inclusive gates and offline independence. A separate direct synthesis and full complex FFT calculation agreed with the verifier to within 2e-16. Signal checks are in audit_signal.py and signal.log.

## Strong baseline by regime

| Index | Dominant stress | Failed individual ceilings |
|---|---|---|
| 0 | mixed reference | modulation |
| 1 | spatial collinearity | modulation |
| 2 | broad response | modulation, upper bands |
| 3 | rapid drift | none |
| 4 | high sensor noise | modulation |
| 5 | contact bursts | none |
| 6 | ocular interference | modulation |
| 7 | lead loss | modulation |
| 8 | fast articulation | modulation, upper bands |
| 9 | long pauses | none |
| 10 | mixed faults and collinearity | spectral convergence, log distance (dB), modulation, upper bands |
| 11 | compound drift, dropout and dispersion | spectral convergence, log distance (dB), modulation, upper bands |

Complete per-record scores and raw resource readings are retained in the individual run logs. No frontier agent trial was conducted. The controls establish mechanical discrimination only.
