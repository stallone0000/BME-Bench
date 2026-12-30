# Independent optical reconstruction verification

## Native Harbor 0.28.0

| Agent | Trial | Reward | Verification s | Worker s | Sampled KiB | Exceptions |
|---|---|---:|---:|---:|---:|---:|
| oracle | bme-120-ieeejbhi-codephys-robust__dFTkEgv | 1.0 | 8.800038 | 6.3147 | 1111904 | 0 |
| nop | bme-120-ieeejbhi-codephys-robust__wL2MUdW | 0.0 | 7.988736 | 3.4164 | 1055848 | 0 |

The 600 s timeout is 68.18 times the oracle verification time. Both trials scored 36 clips and all 209 numerical checks. Oracle passed 214/214. Nop passed 77 and failed 137. Its per-case results matched the independent Docker replay exactly. Both jobs used the main CPU container. The private script independent.jO4aRW/native.sh reproduces them from the repository root.

## B1 repair

The original starter raised NotImplementedError before returning a prediction. The replacement centers green intensity per tile, fills missing values with zero after centering, assigns a uniform tissue gain of six and averages tissue traces. The smoke test now runs unchanged. Protected copies, public hashes and the verifier freeze were refreshed before native replay. The private control installer now replaces marked bodies. The parent records clips_scored after completing the numerical loop. No seeds, limits, model weights or scoring formulas changed. Invalid submissions still stop at the failing check.

## Independence and integration

All nine public hashes matched. Manual review and byte scans found no identifying strings. The authorized ARM64 neuro-signal image inherits root. The contract specifies the temporal endpoints, first-index ties, population normalization, arithmetic means and inclusive limits. I found no scoring ambiguity. I moved the old tests unread to independent.jO4aRW/previous and froze the replacement in independent.jO4aRW/frozen.sha256 before oracle access. The private provenance record subsequently confirmed the upstream spatial gate and quantized encoder and decoder.

The isolated worker loads both submitted source files directly, with immutable measurement buffers and a calibration check. The parent checks SHA-256 outside the allowed bodies and on the fixed files, regenerates every clip, and independently evaluates the spatial convolution, sigmoid, codebook, decoder and seven FFT windows. Only numeric buffers cross the pipe. Failure to complete the interface stops scoring. A 500 s deadline and a sampled 3 GiB aggregate RSS limit cover inference. Sampling can miss brief spikes or double-count shared pages. The verifier is designed for interface enforcement and is not a security sandbox against container root.

## Hidden workloads

Three clips per family contribute equally to the 36-clip pooled means. Each family has twelve individual extrema checks and five mean limits. Five pooled limits and five integration and inference checks give 214 mandatory checks. No invalid acquisitions are required. A separate negative control returns incorrect array shapes.

The seeded targets use varying pulse phase, harmonics and respiratory modulation. Before freezing, I screened intrinsic codec errors on clean and perturbed targets using only the public instrument. The generator combines baseline reflectance, achromatic motion, quadratic illumination, local drift, per-tile reflected color, causal sensor persistence, intensity mixing, signal-dependent noise and 12-bit rounding. Dropout occurs after persistence. The profiles cover respiratory modulation, slow and rapid rhythms, acceleration, changing persistence, mixed quadratic light, coherent color motion, passive patch shadows, saturating glare, weak tissue, burst loss and combined stress.

## Discrimination

| Control | Pass | Fail | Reward | Failed families including pooled and interface |
|---|---:|---:|---:|---|
| nop | 77 | 137 | 0.0 | chirp, color_motion, combined, dropout, glare, mixed_light, persistence, pooled, rapid, reference_shadow, respiration, slow, weak_tiles |
| standalone | 2 | 1 | 0.0 | execution |
| static | 65 | 149 | 0.0 | chirp, color_motion, combined, dropout, glare, mixed_light, persistence, pooled, rapid, reference_shadow, respiration, slow, weak_tiles |
| strong | 198 | 16 | 0.0 | color_motion, combined, glare, pooled, reference_shadow, respiration, slow, weak_tiles |
| bad | 4 | 1 | 0.0 | execution |
| winner | 194 | 20 | 0.0 | color_motion, combined, dropout, glare, pooled, reference_shadow, respiration, slow |
| robust | 211 | 3 | 0.0 | combined, glare, pooled |
| author_control | 160 | 54 | 0.0 | chirp, color_motion, combined, dropout, glare, mixed_light, persistence, pooled, rapid, reference_shadow, respiration, slow, weak_tiles |
| archive | 214 | 0 | 1.0 | none |

The four required controls are the starter, a compilable standalone green-channel replacement, a constant-map green-channel implementation, and an independent classical estimator. The latter separates optical directions, masks reflections, projects out slow cosine modes, alternates reference-field regression with color removal and rank-one fitting, inverts persistence and smooths the waveform. The archived 49/49 winning classical strategy is winner. Robust is the subsequent B control. Author_control is the supplied classical comparison. Archive is a separate pre-repair full oracle with the same specialized timing search as the current oracle. It also passed this suite. These fixtures therefore do not reproduce the previous oracle's curvature failure.

From the repository root build the environment under the specified verification tag and run the scripts in b-controls/current with Bash. Use run.sh with arguments nop standalone static strong bad winner robust, then author.sh and archive.sh. Full case values are in each control's results.json. For a specific counterexample, inspect glare/0/peak_map in strong/results.json. Its target seed is 211 with exposure key (12289, 8, 0).

## Measured errors

Regime and individual rows take the maximum for each method independently. Headroom uses the ceiling as denominator. Values below are unrounded Python float representations. Full per-case records remain in the Harbor verifier directory and control logs.

| Scope | Error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|
| pooled | map | 0.04642499822877945 | 0.08321741133513924 | 0.076 | 38.914% |
| pooled | rate | 0.06865079365079364 | 0.13452380952380955 | 0.12 | 42.791% |
| pooled | slope | 0.1579858336276615 | 0.1789248438179921 | 0.228 | 30.708% |
| pooled | tokens | 0.0914155117178092 | 0.15305619588751576 | 0.165 | 44.597% |
| pooled | wave | 0.07677199247463445 | 0.10245491825284438 | 0.117 | 34.383% |
| regime | map | 0.05675974027376663 | 0.24845053707108303 | 0.132 | 57.000% |
| regime | rate | 0.08571428571428573 | 0.21904761904761907 | 0.171 | 49.875% |
| regime | slope | 0.17887562759484107 | 0.21106049037754346 | 0.25 | 28.450% |
| regime | tokens | 0.11685467182933267 | 0.18620488361822088 | 0.186 | 37.175% |
| regime | wave | 0.0858602604641822 | 0.14250388723325275 | 0.131 | 34.458% |
| individual | amplitude | 1.8588003654995515 | 2.0304909676209766 | 2.4 | 22.550% |
| individual | peak_map | 0.28322089619300517 | 1.575149056758022 | 0.55 | 48.505% |
| individual | peak_rate | 0.3 | 0.5 | 0.5 | 40.000% |
| individual | step | 1.1975864931521947 | 1.0443132405360622 | 1.92 | 37.626% |
