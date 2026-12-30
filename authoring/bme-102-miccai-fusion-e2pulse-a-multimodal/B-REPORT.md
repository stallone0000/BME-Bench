# Independent verification of pulse calibration

I rechecked the public surface against the handoff and verified all six previous verifier hashes before the B1 repair. The solution remained unopened. Only worker.py and grade.py changed. The refreshed hashes are in b-controls/frozen.sha256. Seeds, acquisition, decoder, metrics, limits and public files are unchanged.

The anonymous public files contain no identifying source or host strings. The binary is a contiguous parameter stream consumed to EOF. The authorized arm64 imaging base inherits root. The task explicitly requires CPU execution with two cores and zero GPUs. Both original train_utils classes participate, including the dataset window normalization, paired convolutional branches, attention and skip connections. The independent decoder reads the supplied parameters. This is simulated sensor calibration with a frozen model. No clinical efficacy is inferred.

## Workload and checks

Each of twelve regimes contributes five records with equal weight. The 60 integrity cases check finite real vectors, offset bounds, decoder amplitude, slew and peak counts. Six errors each have twelve regime checks and one pooled check. Source integrity and exact same-process replay bring the total to 140. Each hook attempt now returns a fixed-size frame with a separate error field. An ordinary exception in demixing, conditioning or conversion leaves the next record and replay runnable. The parent rejects missing predictions before decoding, fails replay if either copy is invalid and records null for every mean with missing data. No mean excludes a failed record. Fatal process or source failures still fail closed. Every check is mandatory.

The generator uses varying Gaussian pulse components, beat intervals, respiratory modulation and alternating amplitude. Clean traces were screened with the public decoder before freeze to avoid excessive intrinsic distortion. No candidate predictions were used to select seeds. The acquisition model adds two nuisance fields, signed spatial responses, heteroscedastic noise, overlapping coherent bursts, quantization, dropouts and asynchronous recovery. It uses nearest-edge optical filtering, fractional interpolation and five moving clock knots. All records are in contract. Malformed-output probes separately exercised extra dimensions, NaNs and complex values.

The root parent validates the protected source and parameter hashes and compares existing class operations by syntax tree. An unprivileged worker calls both methods on fresh arrays, returning fixed-size float64 data. Only the parent scores the traces. Tests and results are root-only during execution. Cleanup removes temporary input and output. The worker has a 570 s deadline. Group RSS is sampled every 40 ms against 3 GiB, so short spikes could escape detection and shared pages may be counted twice. Direct Docker controls additionally use a 3 GiB cgroup. No VRAM is needed.

## Native Harbor 0.28.0 with Docker

| Agent | Reward | Exceptions | Verify seconds | Trial seconds | Peak sampled worker MiB | Passed | Trial suffix |
|---|---:|---:|---:|---:|---:|---:|---|
| oracle | 1.0 | 0 | 6.325713 | 22.752533 | 588.42 | 140/140 | W5kKSNL |
| nop | 0.0 | 0 | 2.864472 | 19.114557 | 510.16 | 1/140 | k445bYj |

The 600 s allocation covers 94.85 times oracle verification. All oracle cases matched the initial run exactly. Native evidence is under synth/b-verify-jobs/bme-102-miccai-fusion-e2pulse-a-multimodal-{oracle,nop}. The native rerun log is b-controls/harbor.log.

## Discrimination

The four required controls and a fifth archived winner ran in fresh network-disabled containers. The control implementations were retained from the previous independent B run. The bypass writes a standalone estimator and saved prediction. Static demixes and interpolates without clock correction. Strong uses iteratively reweighted spatial regression, bounded robust registration and six sparse joint fits with a third-difference penalty. The previous multiscale winner uses five differencing spans and two successive robust losses for registration. The starter and bypass each raise NotImplementedError on all 60 demix calls and the replay. Only source integrity passes. All 78 means are unavailable for these two controls, indicated by dashes in the comparison. In a separate fault injection, the second condition call of the strong control raised ValueError. The affected record and 12 dependent means failed. All other 127 checks matched the unmodified strong control exactly (b-controls/partial.sh).

| Run | Reward | Pass | Fail | Failed regimes | Failed pooled axes |
|---|---:|---:|---:|---:|---|
| oracle | 1.0 | 140 | 0 | 0 | none |
| nop | 0.0 | 1 | 139 | 12 | wave, slope, spectrum, timing, registration, rebound |
| standalone-bypass | 0.0 | 1 | 139 | 12 | wave, slope, spectrum, timing, registration, rebound |
| static | 0.0 | 65 | 75 | 12 | wave, slope, spectrum, timing, registration, rebound |
| strong | 0.0 | 121 | 19 | 7 | wave, slope, registration |
| multiscale | 0.0 | 125 | 15 | 5 | wave, slope |

## Oracle margins

Margins are 100 × (limit − error) / limit. The worst group on each axis determines the minimum regime margin. Offset bounds are an inclusive input and output domain.

| Axis | Mean | Limit | Margin | Worst regime | Mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|
| wave | 0.107843660 | 0.182 | 40.75% | mixed | 0.138177050 | 0.237 | 41.70% |
| slope | 0.037116668 | 0.0635 | 41.55% | mixed | 0.043258419 | 0.082 | 47.25% |
| spectrum | 0.032766097 | 0.0425 | 22.90% | mixed | 0.036592940 | 0.0465 | 21.31% |
| timing | 0.210350921 | 1.075 | 80.43% | saturation_edge | 0.333333333 | 2.0 | 83.33% |
| registration | 0.272160135 | 0.797 | 65.85% | cheek_motion | 0.508949258 | 1.25 | 59.28% |
| rebound | 0.015588066 | 0.0257 | 39.35% | mixed | 0.018183219 | 0.032 | 43.18% |
| amplitude | — | — | — | worst record | 2.472496960 | 3.1 | 20.24% |
| slew | — | — | — | worst record | 0.519352685 | 0.71 | 26.85% |
| peak count difference | — | — | — | worst record | 0.000000000 | 1 | 100.00% |

## Pooled comparison

| Run | Waveform | Slope | Spectrum | Timing ms | Registration ms | Rebound |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.107843660 | 0.037116668 | 0.032766097 | 0.210350921 | 0.272160135 | 0.015588066 |
| nop | — | — | — | — | — | — |
| standalone-bypass | — | — | — | — | — | — |
| static | 2.202355852 | 0.218085802 | 0.092476994 | 6.733834724 | 37.170846510 | 0.036078762 |
| strong | 0.256385992 | 0.065791074 | 0.038426692 | 0.582868018 | 1.357516951 | 0.018296624 |
| multiscale | 0.255791063 | 0.064876202 | 0.038376280 | 0.485888126 | 0.728774645 | 0.018156548 |

## Oracle acquisition regimes

| Run | Waveform | Slope | Spectrum | Timing ms | Registration ms | Rebound |
|---|---:|---:|---:|---:|---:|---:|
| tachycardia | 0.093211029 | 0.034732047 | 0.031118453 | 0.133333333 | 0.187642604 | 0.014493470 |
| slow | 0.101065553 | 0.032225388 | 0.035716194 | 0.000000000 | 0.223727714 | 0.015095950 |
| alternans | 0.089718894 | 0.037170321 | 0.031785812 | 0.303030303 | 0.186050007 | 0.016144885 |
| clock_reversal | 0.110213394 | 0.039547808 | 0.031834765 | 0.289855072 | 0.238863315 | 0.016925993 |
| saturation_edge | 0.099981080 | 0.035325780 | 0.032038571 | 0.333333333 | 0.247925568 | 0.013438406 |
| low_light | 0.109193637 | 0.036100005 | 0.032372976 | 0.000000000 | 0.419048606 | 0.015536885 |
| wrist_motion | 0.123039443 | 0.040627716 | 0.032889032 | 0.303030303 | 0.323728587 | 0.012810244 |
| cheek_motion | 0.138166950 | 0.039889958 | 0.032608739 | 0.289855072 | 0.508949258 | 0.016122435 |
| lost_rise | 0.093317257 | 0.034797161 | 0.031515692 | 0.158730159 | 0.271348339 | 0.016499801 |
| lost_rebound | 0.092656450 | 0.034584533 | 0.030667520 | 0.289855072 | 0.168584043 | 0.015646124 |
| respiratory | 0.105383181 | 0.037140883 | 0.034052470 | 0.289855072 | 0.216527562 | 0.016159379 |
| mixed | 0.138177050 | 0.043258419 | 0.036592940 | 0.133333333 | 0.273526018 | 0.018183219 |
