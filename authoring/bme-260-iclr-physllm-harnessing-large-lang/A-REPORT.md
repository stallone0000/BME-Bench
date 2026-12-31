# Role A verification

## Scope and integration

The target is waveform-level rPPG recovery under changing interference. This is an extension at the input and output of the complete independently specified Algorithm 1. No foundation model, face data, GPU, network, weight file or training is required. The seed's GPU flag described the full model. This task measures the signal subsystem only. It makes no claims of clinical validation, language performance or replication of the paper's dataset scores. See PROVENANCE.md for source lineage and implementation differences.

Eight synchronized regional traces share a latent, nonstationary pulsatile blood volume signal with changing reflected harmonics and breathing-related modulation. Pan, tilt and light have separate noisy instruments, unknown color and delay couplings, periodic interference and broadband components. Gain drift, local baseline variation, independent noise and tracking failures interact. Each of 12 conditions contains 40 independent 40 s records at 30 Hz. This gives 576,000 frame targets and 33,120 local rate targets per suite. Conditions vary several factors together.

The grade process hashes both fixed source prefixes, loads the checked PulseSeries implementation and invokes the recovery and readout extensions in separate processes. Only the submitted waveform passes through the frozen CPU transform into the readout. The solution also uses the upstream sparse detrending operator. Results must be finite native float64 arrays, length 1200 and 69, with absolute mean and population scale error at most 1e-6 on the waveform, peak at most 6, rate in [40,180] and adjacent steps at most 24. All four reference runs passed all hard checks. The worker protocol isolates normal inputs. It is not a security sandbox for hostile root code.

Independent operator checks in check_operator.py cover flat, constant, boundary impulse and random rows. Reversing batch order gave exact agreement and independent scalar filtering agreed to 2.67e-15 maximum absolute error. Both starter and solved smoke tests passed. The contract pins the time origin, endpoint convention, inclusive latent rate indices, half-open envelope windows, standardization, transfer function edges, no lag search and exact comparisons. There is no implicit spectral peak or tie convention.

## Reference

The reconstruction alternates robust global and local motion fits, patch reliability estimation and gain alignment with a regularized cardiac phase and envelope fit. A harmonic spectral path initializes phase. Banded curvature penalties, partially pooled reflected-wave coefficients and iterative phase updates separate changing morphology from short corruption. The second stage detrends the transformed waveform, tracks a harmonic ridge, demodulates phase and fits local harmonics at shared rate boundaries. This couples motion cancellation, shape preservation and rate dynamics. A narrow filter loses reflected energy and respiratory modulation. A broad passband retains artifacts that corrupt derivatives and local phase.

## Oracle results

Headroom is 100 × (ceiling − loss) / ceiling. Worst denotes the maximum of the 12 condition means separately for each axis. All figures below are rounded for display only. During calibration, a rate cap had excess slack and a later draw exposed too little slope margin. Condition limits were balanced across those draws before the final independent seed was run. The oracle was unchanged. A third calibration draw passed with 24.76% margin on the worst rate check at 1.44 bpm. The final comparison tightens that one cap to 1.42 bpm. Both runs of each suite and all controls are rescored from their full precision matrices with the final limits. The dev and fresh pairs below run directly under the released limits. The final fresh seed was drawn after the thresholds were frozen.

| Level | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | Waveform | 0.159 | 0.129758 | 18.39% | 0.129322 | 18.67% |
| pooled | Pulse slope | 0.185 | 0.150941 | 18.41% | 0.150549 | 18.62% |
| pooled | Amplitude | 0.0776 | 0.063701 | 17.91% | 0.063361 | 18.35% |
| pooled | Rate | 1.23 | 0.998013 | 18.86% | 1.000646 | 18.65% |
| pooled | Rate change | 1.18 | 0.964757 | 18.24% | 0.967884 | 17.98% |
| worst | Waveform | 0.186 | 0.148470 | 20.18% | 0.152241 | 18.15% |
| worst | Pulse slope | 0.215 | 0.168736 | 21.52% | 0.176818 | 17.76% |
| worst | Amplitude | 0.091 | 0.072224 | 20.63% | 0.075237 | 17.32% |
| worst | Rate | 1.42 | 1.187915 | 16.34% | 1.161286 | 18.22% |
| worst | Rate change | 1.407 | 1.120837 | 20.34% | 1.174429 | 16.53% |

Run pairs have exactly identical unrounded condition matrices. The internal timer covers generation, both workers and transform through scoring. Peak is cgroup memory.peak for the entire container. GPU allocation is zero.

| Run | Seed | Seconds | 600 s / measured | Peak GiB | Reward |
|---|---:|---:|---:|---:|---:|
| dev1 | 20260305 | 50.15 | 11.96× | 0.879 | 1.0 |
| dev2 | 20260305 | 45.94 | 13.06× | 0.880 | 1.0 |
| fresh1 | 353017843 | 51.39 | 11.67× | 0.879 | 1.0 |
| fresh2 | 353017843 | 39.51 | 15.19× | 0.879 | 1.0 |

## Mechanical negative controls

The untouched starter uses a mean and local periodogram. The bypass writes a separate motion-regression estimator and spectral readout, leaving the actual entry points untouched. The static control installs global reference regression, median spatial pooling, bandpass filtering and a single full-record rate. The strong control fits overlapping Huber-weighted lagged motion regressions with ridge regularization, robust variance-weighted spatial fusion, harmonic Viterbi masks and overlap-add reconstruction. It then tracks a second spectral path and refines local phase with an analytic signal. All four returned well-formed outputs. Their failures were measured on the dev data.

| Control | Waveform | Slope | Amplitude | Rate | Rate change | Pooled misses | Conditions missing ≥2 caps | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.946065 | 1.207579 | 0.205483 | 16.242056 | 5.647098 | 5 | 12 | 0.0 |
| standalone_bypass | 0.946065 | 1.207579 | 0.205483 | 16.242056 | 5.647098 | 5 | 12 | 0.0 |
| decoupled_or_static | 0.386743 | 0.520266 | 0.114781 | 9.835964 | 2.146741 | 5 | 12 | 0.0 |
| strong_competent_baseline | 0.297782 | 0.351268 | 0.138828 | 1.582843 | 1.545407 | 5 | 12 | 0.0 |

### Strong control by condition

| Condition | Waveform | Slope | Amplitude | Rate | Rate change | Failed axes |
|---|---:|---:|---:|---:|---:|---|
| lamp | 0.334986 | 0.395420 | 0.149925 | 1.826070 | 1.953651 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| turn | 0.259028 | 0.289807 | 0.127953 | 1.372734 | 1.314787 | Waveform, Pulse slope, Amplitude |
| exercise | 0.247767 | 0.298490 | 0.125173 | 1.158027 | 1.048630 | Waveform, Pulse slope, Amplitude |
| dim | 0.342437 | 0.435834 | 0.147922 | 1.851643 | 1.868303 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| crossing | 0.302686 | 0.332235 | 0.146325 | 1.680189 | 1.617077 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| colored | 0.254953 | 0.309557 | 0.116692 | 1.307743 | 1.194739 | Waveform, Pulse slope, Amplitude |
| slow | 0.340426 | 0.443185 | 0.140762 | 1.884695 | 2.084192 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| cover | 0.302272 | 0.345707 | 0.140915 | 1.661883 | 1.526978 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| speech | 0.259154 | 0.319324 | 0.116733 | 1.274191 | 1.360184 | Waveform, Pulse slope, Amplitude |
| recovery | 0.280640 | 0.315723 | 0.140469 | 1.424658 | 1.303520 | Waveform, Pulse slope, Amplitude, Rate |
| reflection | 0.344793 | 0.388057 | 0.153210 | 1.939249 | 1.927458 | Waveform, Pulse slope, Amplitude, Rate, Rate change |
| cadence | 0.304245 | 0.341879 | 0.159859 | 1.613037 | 1.345359 | Waveform, Pulse slope, Amplitude, Rate |

## Additional calibration checks

The following independent draws informed cap selection. All three pairs passed twice. Their underlying condition means were also rechecked at the final thresholds. The fresh suite above was reserved until after this calibration.

| Seed | Level | Waveform | Slope | Amplitude | Rate | Rate change |
|---|---|---:|---:|---:|---:|---:|
| 517390642 | pooled | 0.130629 | 0.152209 | 0.062840 | 1.002859 | 0.971406 |
| 517390642 | worst | 0.152797 | 0.174696 | 0.073210 | 1.132357 | 1.157838 |
| 864971205 | pooled | 0.130461 | 0.151138 | 0.064497 | 0.989534 | 0.962636 |
| 864971205 | worst | 0.155257 | 0.180963 | 0.074393 | 1.185192 | 1.169569 |
| 942317612 | pooled | 0.129140 | 0.150169 | 0.062641 | 0.985299 | 0.953072 |
| 942317612 | worst | 0.141903 | 0.167227 | 0.070312 | 1.083401 | 1.127804 |

## Reproduction

Harbor 0.28.0 loaded the task with its local Task parser. Verification used the requested ARM64 Docker image directly. From the benchmark root, build the task environment as `bmebench-a-bme-260-iclr-physllm-harnessing-large-lang:dev`. Run `authoring/bme-260-iclr-physllm-harnessing-large-lang/bench.sh oracle` for the shipped test script, or append `353017843 40` for the independent grade entry point. Replace oracle with any control directory name for the installed controls. The script uses two CPUs, two threads per specified library, disabled networking, a 3 GiB memory and swap limit, read-only verifier and solution mounts and automatic removal. Evidence is in evidence/release and evidence. This is a mechanical comparison, with no live frontier-agent trial.
